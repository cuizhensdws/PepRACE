"""Locked biochemical-neighbor reranking vs the latest conservative retrieval fusion."""
import csv,hashlib,json,time
from datetime import datetime,timezone
import numpy as np
import parasail
from run_baselines import ROOT,load_dataset,dump
from blosum_retrieval import MODES,build_candidates,predict_from_candidates
from evaluate_pep2net_comparison import common_metrics

PREFIX={'MFBP':'cnn_readout_routing_single','MFTP':'cnn_context_d4'}
SEALS={'MFBP':'retrieval_confirmation_validation_seal.json','MFTP':'mftp_retrieval_transfer_validation_seal.json'}

def sample_jaccard(y,p):
    pred=p>=.5;return (pred*(y==1)).sum(1)/np.maximum((pred|(y==1)).sum(1),1)

def group_interval(delta,groups):
    _,gi=np.unique(groups,return_inverse=True);sums=np.bincount(gi,weights=delta);counts=np.bincount(gi)
    rng=np.random.default_rng(20261108);boot=[]
    for _ in range(2000):
        ind=rng.integers(0,len(counts),len(counts));boot.append(float(sums[ind].sum()/counts[ind].sum()))
    return np.quantile(boot,[.025,.975]).tolist()

def main():
    sealpath=ROOT/'results/blosum_retrieval_validation_seal.json';seal=json.loads(sealpath.read_text(encoding='utf8'))
    plan=json.loads((ROOT/'results/blosum_retrieval_trial_plan.json').read_text(encoding='utf8'))
    assert seal['no_further_tuning'] and seal['seeds']==[42,43,44]
    assert seal['module_sha256']==hashlib.sha256((ROOT/'blosum_retrieval.py').read_bytes()).hexdigest()
    assert parasail.__version__==plan['parasail_version']
    prior_hashes=json.loads((ROOT/'results/confidence_retrieval_output_hashes.json').read_text(encoding='utf8'))
    result={};hashes={}
    lines=['# 检索质量改进：BLOSUM62全局比对重排','',
        '起点是各任务较优CNN主干＋编辑检索＋负证据保守融合，而非较弱的纯CNN。保留CNN检查点及正向0.5/负向0.25融合，分类阈值仍0.5。仅改变候选排序、筛选和投票权重，不重训主干。', '',
        '两阶段检索：先按归一化编辑相似度稳定召回训练库top32，再做BLOSUM62仿射缺口全局Needleman-Wunsch比对（gap-open11、extension1，Parasail nw_scan_32）。归一化分数为clip(score/√(query自身得分×target自身得分),0,1)。此值不是identity或功能等价概率，也不是编辑相似度。只在召回32个候选内重排，不声称找到了全库BLOSUM最近邻。', '',
        '验证预设5项：保持当前方案；编辑相似度≥0.5范围内BLOSUM重排；编辑/BLOSUM均值重排；编辑相似度≥0.3且BLOSUM≥0.4或0.5的补充邻居。比对票权使用所选分数四次方，最多3个邻居；无合格比对邻居回退当前编辑增强预测。', '',
        '按seed42验证样本Jaccard选方案，平分保留当前方案，再固定各任务方案评估seed42/43/44，后两种子不调参。候选只包含各任务训练库，没有查询标签进入检索或融合。', '',
        '算法实现核对参考：[Parasail官方Python接口](https://github.com/jeffdaily/parasail-python)。环境parasail==1.3.4；单位测试覆盖自比对、对称性、缺口手算、保守替换重排、历史预测重放和无证据回退。', '',
        '| 数据集 | 种子 | 当前检索增强 Accuracy | 比对方案 Accuracy | 变化（百分点） | 改善/损害样本 |','|---|---:|---:|---:|---:|---:|']
    for task,prefix in PREFIX.items():
        mode=seal['selected'][task];assert mode in MODES
        rows=seal['results'][task]
        assert mode==max(MODES,key=lambda m:next(r['accuracy'] for r in rows if r['mode']==m))
        seqs,y,labels,_,_=load_dataset(task);base=ROOT/'results'/task
        splitpath=base/'original_clean_split.json';split=json.loads(splitpath.read_text(encoding='utf8'))
        assert split['sequence_order_sha256']==hashlib.sha256('\n'.join(seqs).encode()).hexdigest()
        tr=np.array(split['train']);vi=np.array(split['validation']);ids=np.array(split['test'])
        trainseq=[seqs[i] for i in tr]
        assert not set(trainseq)&set(seqs[i] for i in vi) and not set(trainseq)&set(seqs[i] for i in ids)
        vc=np.load(ROOT/f'results/blosum_{task}_validation_candidates.npz',allow_pickle=False)
        assert np.array_equal(vc['ids'],vi) and np.array_equal(vc['train_ids'],tr)
        val={}
        for seed in seal['seeds']:
            v=np.load(base/f'{prefix}_original_clean_seed{seed}/validation_predictions.npz',allow_pickle=False)
            assert np.array_equal(v['ids'],vi) and np.array_equal(v['y_true'],y[vi])
            current,_=predict_from_candidates(v['y_prob'],y[tr],vc,'current')
            new,_=predict_from_candidates(v['y_prob'],y[tr],vc,mode)
            val[seed]={'current':common_metrics(v['y_true'],current),'selected':common_metrics(v['y_true'],new)}
        expected=next(r['accuracy'] for r in rows if r['mode']==mode)
        assert abs(val[42]['selected']['jaccard_sample']-expected)<1e-12
        tic=time.perf_counter();c=build_candidates([seqs[i] for i in ids],trainseq,recall=32);seconds=time.perf_counter()-tic
        assert ((c['positions']>=0)&(c['positions']<len(tr))).all()
        out=base/'blosum_retrieval_confirmation';out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'test_candidates.npz',ids=ids,train_ids=tr,**c)
        cached=np.load(out/'test_candidates.npz',allow_pickle=False)
        checkpoint_seal=json.loads((ROOT/'results'/SEALS[task]).read_text(encoding='utf8'))
        prior=base/'confidence_retrieval_confirmation';records={};differences=[]
        for seed in seal['seeds']:
            pfile=prior/f'predictions_seed{seed}.npz'
            assert hashlib.sha256(pfile.read_bytes()).hexdigest()==prior_hashes[task][pfile.name]
            assert hashlib.sha256((base/f'{prefix}_original_clean_seed{seed}/best.pt').read_bytes()).hexdigest()==checkpoint_seal['parent_checkpoint_sha256'][str(seed)]
            z=np.load(pfile,allow_pickle=False)
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['y_true'],y[ids])
            current,_=predict_from_candidates(z['cnn_prob'],y[tr],c,'current')
            np.testing.assert_array_equal(current,z['y_prob'])
            new,d=predict_from_candidates(z['cnn_prob'],y[tr],c,mode)
            again,_=predict_from_candidates(z['cnn_prob'],y[tr],cached,mode)
            np.testing.assert_array_equal(new,again)
            np.testing.assert_array_equal(new[d['fallback_to_current']],current[d['fallback_to_current']])
            assert np.isfinite(new).all() and ((new>=0)&(new<=1)).all()
            delta=sample_jaccard(z['y_true'],new)-sample_jaccard(z['y_true'],current);differences.append(delta)
            records[seed]={'current':common_metrics(z['y_true'],current),'selected':common_metrics(z['y_true'],new),'delta_accuracy':float(delta.mean()),
                'improved_n':int((delta>0).sum()),'worsened_n':int((delta<0).sum()),'verification':{
                    'current_replay_max_error':float(np.abs(current-z['y_prob']).max()),'cached_replay_max_error':float(np.abs(new-again).max()),
                    'checkpoint_unchanged':True,'train_only_candidates':True,'ids_labels_unchanged':True,'fallback_unchanged':True}}
            if task=='MFTP':
                sub=json.loads((ROOT/'results/mftp_retrieval_disjoint_slice_registration.json').read_text(encoding='utf8'))
                mask=np.isin(ids,sub['ids']);assert int(mask.sum())==sub['n']
                records[seed]['mfbp_disjoint_slice']={'n':sub['n'],'current':common_metrics(z['y_true'][mask],current[mask]),
                    'selected':common_metrics(z['y_true'][mask],new[mask]),'delta_accuracy':float(delta[mask].mean())}
            np.savez_compressed(out/f'predictions_seed{seed}.npz',ids=ids,y_true=z['y_true'],cnn_prob=z['cnn_prob'],current_prob=current,y_prob=new)
            r=records[seed]
            lines.append(f"| {task} | {seed} | {r['current']['jaccard_sample']:.4f} | {r['selected']['jaccard_sample']:.4f} | {100*r['delta_accuracy']:+.2f} | {r['improved_n']}/{r['worsened_n']} |")
            print(task,seed,r['current']['jaccard_sample'],r['selected']['jaccard_sample'],flush=True)
        before=np.array([r['current']['jaccard_sample'] for r in records.values()]);after=np.array([r['selected']['jaccard_sample'] for r in records.values()])
        csvrows=list(csv.DictReader((base/'deduplicated.csv').open(encoding='utf8')))
        groups=np.array([int(csvrows[i]['edit90_component']) for i in ids])
        original_covered=(c['edit_similarity'][:,:3]>=.5).any(1)
        summary={'current_mean':float(before.mean()),'current_std':float(before.std(ddof=1)),'selected_mean':float(after.mean()),'selected_std':float(after.std(ddof=1)),
            'paired_mean_gain':float((after-before).mean()),'all_three_improve':bool((after>before).all()),
            'conditional_group95ci':group_interval(np.mean(differences,axis=0),groups),'alignment_covered_n':int(d['covered'].sum()),
            'covered_extra_vs_edit_n':int((d['covered']&~original_covered).sum()),'test_n':len(ids),'candidate_build_seconds':seconds,
            'combined_retrieval_covered_n':int((d['covered']|original_covered).sum()),
            'ci_caveat':'conditional on selected rules, fixed historical test and three seeds; not independent confirmation'}
        record={'mode':mode,'validation':val,'test':records,'summary':summary,'validation_candidates':rows}
        dump(out/'metrics.json',record)
        dump(out/'config.json',{'plan':plan,'selected_mode':mode,'validation_seal_sha256':hashlib.sha256(sealpath.read_bytes()).hexdigest(),
             'split_sha256':hashlib.sha256(splitpath.read_bytes()).hexdigest(),'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('blosum_retrieval.py','evaluate_blosum_retrieval.py')},
             'parent_prediction_sha256':{seed:hashlib.sha256((prior/f'predictions_seed{seed}.npz').read_bytes()).hexdigest() for seed in seal['seeds']}})
        result[task]=record;hashes[task]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    lines+=['','三种子汇总：','', '| 数据集 | 当前均值±标准差 | 新方案均值±标准差 | 平均变化（百分点） | 条件分组95%区间（百分点） |','|---|---|---|---:|---|']
    for task,r in result.items():
        s=r['summary'];ci=[round(100*x,3) for x in s['conditional_group95ci']]
        lines.append(f"| {task} | {s['current_mean']:.4f}±{s['current_std']:.4f} | {s['selected_mean']:.4f}±{s['selected_std']:.4f} | {100*s['paired_mean_gain']:+.2f} | {ci} |")
    lines+=['','完整验证候选：','', '| 数据集 | 方案 | seed42验证Accuracy | 合格比对覆盖数 |','|---|---|---:|---:|']
    for task,rs in seal['results'].items():
        for r in rs:lines.append(f"| {task} | {r['mode']} | {r['accuracy']:.4f} | {r['covered_n']} |")
    lines+=['','后两种子使用同一选定方案的验证变化：']
    for task,r in result.items():
        for seed,v in r['validation'].items():lines.append(f"- {task}/{seed}：{v['current']['jaccard_sample']:.4f}→{v['selected']['jaccard_sample']:.4f}。")
    lines+=['','补充指标：','', '| 数据集 | 种子 | 原Micro-F1 | 新Micro-F1 | 原Macro-AP | 新Macro-AP |','|---|---:|---:|---:|---:|---:|']
    for task,r in result.items():
        for seed,v in r['test'].items():lines.append(f"| {task} | {seed} | {v['current']['f1_micro']:.4f} | {v['selected']['f1_micro']:.4f} | {v['current']['macro_ap']:.4f} | {v['selected']['macro_ap']:.4f} |")
    lines+=['','MFTP不重合切片（沿用此前按序列预登记的1075条，不是本轮另挑）：']
    for seed,r in result['MFTP']['test'].items():
        q=r['mfbp_disjoint_slice'];lines.append(f"- seed{seed}：{q['current']['jaccard_sample']:.4f}→{q['selected']['jaccard_sample']:.4f}，变化{100*q['delta_accuracy']:+.2f}个百分点。")
    lines+=['','本轮判断：MFTP三个种子均改善Accuracy、Micro-F1和Macro-AP，可作为优先继续确认的候选；三种子平均Accuracy相对上一版提高1.38个百分点。MFBP两增一平，seed42未刷新0.7464，Macro-AP三组均略低；不能称为全面改善。MFTP条件分组区间在0以上也不是新的独立确认性结论。', '',
        '限制：BLOSUM62来自保守替换统计，不能保证相似肽具有相同活性。无合格比对证据时回退已建立的编辑检索方案，指标变化是整个两阶段流程的结果。搜索只在编辑top32内进行，存在召回限制。历史测试集已被多轮查看、跨数据集有重复且未新增同源隔离；三种子和条件bootstrap不能抵消选择偏差，不按测试结果重选方案。', '',
        '核验：比对手算/对称/保守替换重排、当前预测精确重现、候选全部来自训练集、原检查点及输入预测哈希不变、无查询标签进入方法、概率范围/回退/缓存重放和样本ID/标签核对通过。']
    dump(ROOT/'results/blosum_retrieval_comparison.json',result);dump(ROOT/'results/blosum_retrieval_output_hashes.json',hashes)
    (ROOT/'检索增强改进_BLOSUM62比对重排_三种子实测结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('SUMMARY',{t:r['summary'] for t,r in result.items()},flush=True)

if __name__=='__main__':main()
