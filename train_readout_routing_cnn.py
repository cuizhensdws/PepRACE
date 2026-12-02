"""Validation-only incremental routing on the complete position-plus-statistic CNN parent."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from run_baselines import ROOT,AA,load_dataset,dump,metrics
from evaluate_pep2net_comparison import common_metrics

VOCAB={a:i+1 for i,a in enumerate(AA)}


def collate(batch):
    sequences,ys,ids=zip(*batch)
    lengths=torch.tensor(list(map(len,sequences)),dtype=torch.long)
    x=torch.zeros(len(batch),max(5,int(lengths.max())),dtype=torch.long)
    for i,s in enumerate(sequences):
        x[i,:len(s)]=torch.tensor([VOCAB[a] for a in s])
    return x,lengths,torch.tensor(np.stack(ys),dtype=torch.float32),np.array(ids)


from readout_routing_cnn import ReadoutRoutingCNN as MultiScaleCNN


def evaluate(model,loader,device):
    model.eval();ids=[];ys=[];ps=[]
    with torch.inference_mode():
        for x,lengths,y,i in loader:
            p=model(x.to(device),lengths.to(device)).sigmoid().cpu().numpy()
            ids.extend(i.tolist());ys.append(y.numpy());ps.append(p)
    return np.array(ids),np.concatenate(ys),np.concatenate(ps)


def train(name,args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    seqs,y,labels,_,_=load_dataset(name)
    splitpath=ROOT/'results'/name/f'{args.protocol}_split.json'
    split=json.loads(splitpath.read_text(encoding='utf8'))
    assert split['sequence_order_sha256']==hashlib.sha256('\n'.join(seqs).encode()).hexdigest()
    output_root = getattr(args, 'output_root', ROOT/'results')
    out = output_root/name/f'cnn_readout_routing_{args.variant}_{args.protocol}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    config={'model':'CNN_combined_readout_plus_routing','parent_readout':'complete combined: max plus learned mean, soft-response proportion and 2/4-bin maxima','combined_parent_sha256':hashlib.sha256((ROOT/'position_stats_cnn.py').read_bytes()).hexdigest(),'incremental_module_sha256':hashlib.sha256((ROOT/'readout_routing_cnn.py').read_bytes()).hexdigest(),'variant':args.variant,'scales':[1,2,4] if args.variant=='multiscale' else [1,1,1],'lowpass':'binomial [1,2,1]/4 before each stride2; zero extension; mask before next level','windows':'three overlapping half-length windows starting at relative 0,0.25,0.5; 8 linearly interpolated values per window','routed_shape':'B,C,3scales,3positions,8within-window','fusion':'complete parent combined readout plus channelwise route-mixing/max residual','mixer_parameters':4608,'initialization':'zero route mixer; preserves parent weights and CPU RNG stream','module_sha256':hashlib.sha256((ROOT/'scale_position_routing_cnn.py').read_bytes()).hexdigest(),'baseline_source_sha256':hashlib.sha256((ROOT/'train_multiscale_cnn.py').read_bytes()).hexdigest(),'pretrained':False,'dataset':name,
        'labels':labels,'seed':args.seed,'protocol':args.protocol,'embedding_dim':64,'channels_per_kernel':128,
        'kernels':[2,3,4,5],'hidden_dim':128,'dropout':0.5,'loss':'unweighted BCEWithLogitsLoss',
        'optimizer':'AdamW','learning_rate':1e-3,'weight_decay':1e-4,'batch_size':64,'max_epochs':100,
        'early_stop_patience':15,'selection':'validation Accuracy = sample Jaccard @0.5; first maximum',
        'scheduler':'ReduceLROnPlateau, mode=max, factor=0.5, patience=5, min_lr=1e-5',
        'padding':'dynamic; only convolution windows entirely within real sequence are pooled',
        'truncated_sequences':0,'precision':'FP32','device':device,'torch':torch.__version__,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'split_sha256':hashlib.sha256(splitpath.read_bytes()).hexdigest()}
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text(encoding='utf8'))==config,'Existing configuration differs'
    dump(out/'config.json',config)
    if (out/'validation_metrics.json').exists():print(name,'already complete',flush=True);return
    model=MultiScaleCNN(len(labels),variant=args.variant).to(device)
    dump(out/'model_info.json',{'trainable_parameters':sum(p.numel() for p in model.parameters()),'vocabulary':VOCAB})
    generator=torch.Generator().manual_seed(args.seed)
    loaders={part:DataLoader([(seqs[i],y[i],i) for i in split[part]],batch_size=64,
        shuffle=part=='train',collate_fn=collate,num_workers=0,generator=generator if part=='train' else None)
        for part in ['train','validation']}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=0.5,patience=5,min_lr=1e-5)
    loss_fn=nn.BCEWithLogitsLoss();best=-1.;best_epoch=0;best_state=None;history=[];start_epoch=0
    resume=out/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        best=state['best'];best_epoch=state['best_epoch'];best_state=state['best_state'];history=state['history'];start_epoch=state['epoch']
        random.setstate(state['random']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_rng'])
        generator.set_state(state['loader_rng'])
        if device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    start=time.perf_counter()
    for epoch in range(start_epoch,100):
        ts=time.perf_counter();model.train();loss_sum=0.;n=0
        for x,lengths,yy,_ in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x.to(device),lengths.to(device)),yy.to(device))
            if not torch.isfinite(loss):raise ValueError('Non-finite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            loss_sum+=loss.item()*len(x);n+=len(x)
        _,vy,vp=evaluate(model,loaders['validation'],device)
        val=common_metrics(vy,vp);score=val['jaccard_sample']
        if score>best:
            best=score;best_epoch=epoch+1
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(best_state,out/'best.pt')
        scheduler.step(score)
        row={'epoch':epoch+1,'train_loss':loss_sum/n,'validation_accuracy':score,
             'validation_macro_ap':val['macro_ap'],'best_epoch':best_epoch,'lr':optimizer.param_groups[0]['lr'],
             'seconds':time.perf_counter()-ts}
        history.append(row);dump(out/'history.json',history);print(name,row,flush=True)
        state={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'best':best,'best_epoch':best_epoch,'best_state':best_state,'history':history,'random':random.getstate(),
            'numpy':np.random.get_state(),'torch_rng':torch.get_rng_state(),'loader_rng':generator.get_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else []}
        torch.save(state,resume)
        dump(out/'status.json',{'state':'training','completed_epochs':epoch+1,'best_epoch':best_epoch,'best_validation_accuracy':best})
        if epoch+1-best_epoch>=15:break
    model.load_state_dict(best_state)
    ids,vy,vp=evaluate(model,loaders['validation'],device)
    np.savez_compressed(out/'validation_predictions.npz',ids=ids,y_true=vy,y_prob=vp)
    clone=MultiScaleCNN(len(labels),variant=args.variant).to(device)
    clone.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    ii,yy,pp=evaluate(clone,loaders['validation'],device)
    assert np.array_equal(ii,ids) and np.array_equal(yy,vy)
    np.testing.assert_allclose(pp,vp,rtol=1e-6,atol=1e-6)
    result={'model':config['model'],'variant':args.variant,'dataset':name,'seed':args.seed,
            'best_epoch':best_epoch,'completed_epochs':len(history),'best_validation_accuracy':best,
            'seconds_this_process':time.perf_counter()-start,'validation_metrics':common_metrics(vy,vp),
            'reload_validation_probability_max_abs_error':float(np.abs(pp-vp).max())}
    assert best_epoch==history[int(np.argmax([h['validation_accuracy'] for h in history]))]['epoch']
    dump(out/'validation_metrics.json',result)
    dump(out/'status.json',{'state':'validation_complete','best_epoch':best_epoch,'completed_epochs':len(history),'test_evaluated':False})
    print('VALIDATION_COMPLETED',name,args.variant,best,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=['MFBP','MFTP'])
    parser.add_argument('--protocol',default='original_clean');parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--variants',nargs='+',choices=['single','multiscale'],default=['single','multiscale'])
    parser.add_argument('--output-root', type=Path, default=ROOT/'training_runs')
    args=parser.parse_args()
    for name in args.datasets:
        for variant in args.variants:
            args.variant=variant;train(name,args)
