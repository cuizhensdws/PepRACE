"""From-scratch amino-acid embedding + multi-scale TextCNN, no pretrained model."""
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


class MultiScaleCNN(nn.Module):
    def __init__(self,num_labels,embedding_dim=64,channels=128,hidden_dim=128,dropout=0.5):
        super().__init__()
        self.embedding=nn.Embedding(21,embedding_dim,padding_idx=0)
        self.kernels=(2,3,4,5)
        self.convs=nn.ModuleList([nn.Conv1d(embedding_dim,channels,k) for k in self.kernels])
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(channels*4,hidden_dim),
                                nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden_dim,num_labels))

    def forward(self,x,lengths):
        e=self.embedding(x).transpose(1,2)
        pooled=[]
        for k,conv in zip(self.kernels,self.convs):
            features=torch.relu(conv(e))
            valid=(lengths-k+1).clamp(min=0)
            positions=torch.arange(features.shape[-1],device=x.device)
            mask=positions[None,:]<valid[:,None]
            values=features.masked_fill(~mask[:,None,:],-torch.inf).amax(-1)
            # A sequence shorter than a kernel contributes a zero vector for that branch.
            pooled.append(torch.where(valid[:,None]>0,values,torch.zeros_like(values)))
        return self.head(torch.cat(pooled,dim=1))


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
    out=ROOT/'results'/name/f'cnn_{args.protocol}_seed{args.seed}';out.mkdir(parents=True,exist_ok=True)
    config={'model':'learned_embedding_multiscale_CNN','pretrained':False,'dataset':name,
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
    if (out/'metrics.json').exists():print(name,'already complete',flush=True);return
    model=MultiScaleCNN(len(labels)).to(device)
    dump(out/'model_info.json',{'trainable_parameters':sum(p.numel() for p in model.parameters()),'vocabulary':VOCAB})
    generator=torch.Generator().manual_seed(args.seed)
    loaders={part:DataLoader([(seqs[i],y[i],i) for i in split[part]],batch_size=64,
        shuffle=part=='train',collate_fn=collate,num_workers=0,generator=generator if part=='train' else None)
        for part in ['train','validation','test']}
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
    ids,ty,tp=evaluate(model,loaders['test'],device)
    pep=np.load(ROOT/'results'/name/f'pep2net_{args.protocol}_seed42/predictions.npz',allow_pickle=False)
    assert np.array_equal(ids,pep['ids']) and np.array_equal(ty,pep['y_true'])
    np.savez_compressed(out/'predictions.npz',ids=ids,y_true=ty,y_prob=tp,thresholds=np.full(len(labels),0.5))
    result={'model':config['model'],'dataset':name,'seed':args.seed,'best_epoch':best_epoch,'completed_epochs':len(history),
            'best_validation_accuracy':best,'seconds_this_process':time.perf_counter()-start,
            'common_metrics':common_metrics(ty,tp),'per_label_metrics':metrics(ty,tp,np.full(len(labels),0.5),labels)}
    dump(out/'metrics.json',result);dump(out/'status.json',{'state':'complete','best_epoch':best_epoch,'completed_epochs':len(history)})
    # Independently reload the saved weights, and verify complete test-set predictions.
    clone=MultiScaleCNN(len(labels)).to(device)
    clone.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    ii,yy,pp=evaluate(clone,loaders['test'],device)
    assert np.array_equal(ii,ids) and np.array_equal(yy,ty)
    np.testing.assert_allclose(pp,tp,rtol=1e-6,atol=1e-6)
    dump(out/'verification.json',{'reload_test_probability_max_abs_error':float(np.abs(pp-tp).max()),
        'test_ids_labels_equal_pep2net':True,'finite_probabilities':bool(np.isfinite(tp).all()),
        'best_epoch_equals_history_argmax':best_epoch==history[int(np.argmax([h['validation_accuracy'] for h in history]))]['epoch']})
    print('COMPLETED',name,result['common_metrics'],flush=True)


def report(args):
    lines=['# 第一个非预训练模型：Embedding + 多尺度 CNN','',
        '从头学习 64 维氨基酸 embedding；四个卷积核宽度 2/3/4/5，各 128 通道；有效窗口最大池化，拼接后经 128 维分类头输出。无 ESM、标签查询、标签图或理化特征。',
        '', '相同清洗后固定划分、种子 42，统一阈值 0.5。CNN 按验证 Accuracy（样本 Jaccard）选模，最多100轮、连续15轮未改善早停；标准未加权 BCE。Pep2Net 为已有官方代码重训结果，按其综合验证分数选模。训练配方不同，本轮比较完整方案。',
        '', '| 数据 | 方法 | Accuracy | Precision | Coverage | Absolute true | Absolute false | Micro-F1 | Macro-AP（补充） |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    records={}
    for name in args.datasets:
        base=ROOT/'results'/name
        cnn=json.loads((base/f'cnn_{args.protocol}_seed{args.seed}/metrics.json').read_text(encoding='utf8'))
        pep=np.load(base/f'pep2net_{args.protocol}_seed42/predictions.npz',allow_pickle=False)
        pm=common_metrics(pep['y_true'],pep['y_prob'])
        records[name]={'CNN':cnn,'Pep2Net_metrics':pm}
        for title,m in [('Embedding + CNN',cnn['common_metrics']),('Pep2Net 重训',pm)]:
            lines.append(f"| {name} | {title} | {m['jaccard_sample']:.4f} | {m['precision_sample']:.4f} | {m['coverage_sample']:.4f} | {m['absolute_true']:.4f} | {m['absolute_false']:.4f} | {m['f1_micro']:.4f} | {m['macro_ap']:.4f} |")
    lines+=['','训练与复核：']
    for name,d in records.items():
        c=d['CNN'];lines.append(f"- {name}：训练 {c['completed_epochs']} 轮，最佳第 {c['best_epoch']} 轮，验证 Accuracy={c['best_validation_accuracy']:.4f}；加载保存权重后重新预测完整测试集并核对。")
    lines+=['','本轮为预先固定配置的单种子初筛；无测试集调参。CNN 为约18万参数的从头训练模型，Pep2Net 包含预训练和端到端微调，不能将完整方案差异单独归因于某个模块。后续两个模型尚未训练。']
    dump(ROOT/'results/cnn_vs_pep2net.json',records)
    (ROOT/'第一个CNN模型_实测结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',default=['MFBP','MFTP'])
    parser.add_argument('--protocol',default='original_clean');parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    for name in args.datasets:train(name,args)
    report(args)
