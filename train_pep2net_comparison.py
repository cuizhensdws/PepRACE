"""Official Pep2Net v1.2.0 model/loss on the project's locked benchmark splits."""
import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import EsmTokenizer, get_cosine_schedule_with_warmup
from run_baselines import ROOT, load_dataset, dump, metrics

VENDOR=ROOT/'vendor/pep2net'
sys.path.insert(0,str(VENDOR))
spec=importlib.util.spec_from_file_location('pep2net_official_task',VENDOR/'Task.py')
official=importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
from models.Pep2Net_Model import EsmForMultiLabelSequenceClassification, set_seed


def collate(batch):
    sequences,labels,ids=zip(*batch)
    return list(sequences),torch.tensor(np.stack(labels),dtype=torch.float32),np.array(ids)


def tokenize(tokenizer,sequences,device):
    batch=tokenizer(sequences,return_tensors='pt',padding=True,truncation=False)
    if batch['input_ids'].shape[1]>1026:raise ValueError('Input beyond ESM context')
    return {k:v.to(device) for k,v in batch.items()}


def evaluate(model,loader,tokenizer,device):
    model.eval();ys=[];ps=[];ids=[]
    with torch.inference_mode():
        for sequences,y,i in loader:
            batch=tokenize(tokenizer,sequences,device)
            logits,_,_=model(**batch)
            ys.append(y.numpy());ps.append(logits.sigmoid().cpu().numpy());ids.extend(i.tolist())
    return np.array(ids),np.concatenate(ys),np.concatenate(ps)


def train(name,args):
    torch.set_num_threads(4);set_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device!='cuda' and not args.allow_cpu:raise RuntimeError('CUDA unavailable; use --allow-cpu explicitly')
    seqs,y,labels,_,_=load_dataset(name)
    split=json.loads((ROOT/'results'/name/f'{args.protocol}_split.json').read_text(encoding='utf8'))
    if split.get('sequence_order_sha256')!=hashlib.sha256('\n'.join(seqs).encode()).hexdigest():
        raise ValueError('Locked split sequence hash mismatch')
    out=ROOT/'results'/name/f'pep2net_{args.protocol}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=ROOT/'checkpoints/esm2_t12_35M_UR50D'
    config={'dataset':name,'protocol':args.protocol,'seed':args.seed,'epochs_max':args.epochs,
            'early_stop_patience':args.patience,'batch_size':16,'learning_rate':5e-5,'weight_decay':0.35,
            'rdrop_alpha':0.5,'supcon_lambda':0.05,'supcon_T':0.15,'p_span_drop':0.15,'p_blosum_sub':0.01,
            'ema_decay':0.999,'warmup_fraction':0.06,'device':device,'torch':torch.__version__,
            'upstream_tag':'v1.2.0','labels':labels,'selection':'validation aiming+coverage+sample_jaccard @0.5',
            'model_file_sha256':hashlib.sha256((VENDOR/'models/Pep2Net_Model.py').read_bytes()).hexdigest(),
            'task_file_sha256':hashlib.sha256((VENDOR/'Task.py').read_bytes()).hexdigest(),
            'split_file_sha256':hashlib.sha256((ROOT/'results'/name/f'{args.protocol}_split.json').read_bytes()).hexdigest(),
            'adaptations':['locked splits','dynamic padding without truncation','skip train-set evaluation',
                           'early stopping on validation score','microbatch long sequences to bound attention memory'],
            'precision':'FP32','model_source':json.loads((checkpoint/'source.json').read_text(encoding='utf8'))}
    cfgpath=out/'config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text(encoding='utf8'))!=config:
        raise ValueError('Existing run configuration differs')
    dump(cfgpath,config)
    tokenizer=EsmTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model=EsmForMultiLabelSequenceClassification(str(checkpoint),num_labels=len(labels),
                fusion_dim=256,contrastive_dim=256,tokenizer=tokenizer).to(device)
    loaders={}
    generator=torch.Generator().manual_seed(args.seed)
    for part in ['train','validation','test']:
        data=[(seqs[i],y[i],i) for i in split[part]]
        loaders[part]=DataLoader(data,batch_size=16,shuffle=part=='train',collate_fn=collate,
                                 generator=generator if part=='train' else None,num_workers=0)
    optimizer=torch.optim.AdamW(official.build_param_groups(model,5e-5,0.35))
    steps=len(loaders['train'])*args.epochs
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,int(steps*0.06)),steps)
    weights=official.calculate_class_balanced_weights_from_matrix(y[split['train']]).to(device)
    ema=official.EMA(model,decay=0.999)
    best=-float('inf');best_epoch=0;start_epoch=0;history=[]
    resume=out/'resume.pt'
    if resume.exists():
        # Preserve CPU AdamW step counters; a global CUDA map adds per-parameter syncs.
        state=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);ema.shadow={k:v.to(device) for k,v in state['ema'].items()};best=state['best']
        best_epoch=state['best_epoch'];start_epoch=state['epoch'];history=state['history']
        random.setstate(state['random']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_rng'].cpu())
        generator.set_state(state['loader_rng'].cpu())
        if device=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    if (out/'metrics.json').exists():
        print(name,'completed previously',flush=True);return
    start=time.perf_counter()
    for epoch in range(start_epoch,args.epochs):
        model.train();loss_sum=0.;epoch_start=time.perf_counter()
        for step,(sequences,target,_) in enumerate(loaders['train']):
            optimizer.zero_grad()
            # Preserve effective batch16. Very long sequences use smaller microbatches.
            micro=max(1,min(16,int(16*(100/(max(map(len,sequences))+2))**2)))
            batch_loss=0.
            for offset in range(0,len(sequences),micro):
                ss=sequences[offset:offset+micro];yy=target[offset:offset+micro].to(device)
                original=tokenize(tokenizer,ss,device)
                aug=tokenize(tokenizer,[official.blosum_substitute(s,0.01) for s in ss],device)
                masked=official.span_drop(original['input_ids'],original['attention_mask'],tokenizer.mask_token_id,5,0.15)
                l1,z1,e1,_=model(**aug,labels=yy,cb_weights=weights)
                l2,z2,e2,_=model(input_ids=masked,attention_mask=original['attention_mask'],labels=yy,cb_weights=weights)
                loss=0.5*(l1+l2)+0.5*official.symmetric_bernoulli_kl(z1.sigmoid(),z2.sigmoid())
                zz=torch.stack([e1,e2],dim=1).reshape(-1,e1.size(-1))
                yl=yy.unsqueeze(1).expand(-1,2,-1).reshape(-1,yy.size(-1))
                loss=loss+0.05*official.supcon_multilabel(zz,yl,T=0.15)
                if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                (loss*(len(ss)/len(sequences))).backward();batch_loss+=loss.item()*len(ss)/len(sequences)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();scheduler.step();ema.update(model);loss_sum+=batch_loss
            if step%100==0:
                print(name,'epoch',epoch+1,'step',step,'/',len(loaders['train']),'loss',round(batch_loss,5),flush=True)
        ema.apply_to(model)
        _,vy,vp=evaluate(model,loaders['validation'],tokenizer,device)
        aiming,coverage,jaccard,_,_=official.evaluate_multilabel((vp>=0.5).astype(int),vy)
        score=float(aiming+coverage+jaccard)
        val=metrics(vy,vp,np.full(len(labels),0.5),labels)
        if score>best:
            best=score;best_epoch=epoch+1;torch.save(model.state_dict(),out/'best.pt')
        ema.restore(model)
        item={'epoch':epoch+1,'loss':loss_sum/len(loaders['train']),'validation_score':score,
              'validation_macro_ap':val['macro_average_precision'],'validation_jaccard':float(jaccard),
              'best_epoch':best_epoch,'seconds':time.perf_counter()-epoch_start}
        history.append(item);dump(out/'history.json',history);print(name,item,flush=True)
        dump(out/'status.json',{'state':'training','completed_epochs':epoch+1,'best_epoch':best_epoch,
                               'best_validation_score':best,'elapsed_seconds_this_process':time.perf_counter()-start})
        if (epoch+1)%5==0 or epoch+1==args.epochs or epoch+1-best_epoch>=args.patience:
            state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                   'ema':ema.shadow,'best':best,'best_epoch':best_epoch,'epoch':epoch+1,'history':history,
                   'random':random.getstate(),'numpy':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                   'loader_rng':generator.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else []}
            torch.save(state,resume)
        if epoch+1-best_epoch>=args.patience:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    _,vy,vp=evaluate(model,loaders['validation'],tokenizer,device)
    ids,ty,tp=evaluate(model,loaders['test'],tokenizer,device)
    thresholds=np.full(len(labels),0.5)
    from sklearn.metrics import matthews_corrcoef
    for k in range(len(labels)):
        if len(np.unique(vy[:,k]))==2:
            thresholds[k]=max(np.arange(0.05,0.96,0.05),key=lambda t:matthews_corrcoef(vy[:,k],vp[:,k]>=t))
    report={'model':'Pep2Net_v1.2.0_retrained','dataset':name,'protocol':args.protocol,
            'seed':args.seed,'completed_epochs':len(history),'best_epoch':best_epoch,'best_validation_score':best,
            'fixed_threshold':metrics(ty,tp,np.full(len(labels),0.5),labels),
            'validation_threshold':metrics(ty,tp,thresholds,labels)}
    dump(out/'metrics.json',report)
    np.savez_compressed(out/'predictions.npz',ids=ids,y_true=ty,y_prob=tp,thresholds=thresholds)
    dump(out/'status.json',{'state':'complete','completed_epochs':len(history),'best_epoch':best_epoch})
    print('COMPLETED',name,report['fixed_threshold']['macro_average_precision'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=['MFBP','MFTP'])
    parser.add_argument('--protocol',default='original_clean',choices=['original_clean','edit90_group'])
    parser.add_argument('--epochs',type=int,default=100);parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--allow-cpu',action='store_true')
    args=parser.parse_args()
    for name in args.datasets:train(name,args)
