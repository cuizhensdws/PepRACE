"""Separate validation registration/selection and locked three-seed evaluation."""
import argparse,hashlib,json
from datetime import datetime,timezone
import numpy as np
import parasail
from run_baselines import ROOT,load_dataset,dump
from expanded_alignment_retrieval import MODES,build_expanded,predict
from evaluate_blosum_retrieval import PREFIX,sample_jaccard,group_interval
from evaluate_pep2net_comparison import common_metrics

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def data(task):
    seq,y,_,_,_=load_dataset(task);base=ROOT/'results'/task
    split=read(base/'original_clean_split.json')
    assert split['sequence_order_sha256']==hashlib.sha256('\n'.join(seq).encode()).hexdigest()
    tr=np.array(split['train']);vi=np.array(split['validation']);te=np.array(split['test'])
    assert not set(seq[i] for i in tr)&set(seq[i] for i in np.r_[vi,te])
    return seq,y,base,tr,vi,te

PLAN=ROOT/'results/expanded_alignment_plan.json'
SEAL=ROOT/'results/expanded_alignment_validation_seal.json'
SOURCES=('expanded_alignment_retrieval.py','blosum_retrieval.py','confidence_retrieval_fusion.py','run_expanded_alignment_trial.py')

def screen():
    parent=read(ROOT/'results/blosum_retrieval_validation_seal.json')['selected']
    plan={'modes':list(MODES),'recall':128,'baseline_recall':32,'parent_modes':parent,'seeds':[42,43,44],
          'selection':'seed42 validation sample Jaccard@0.5, first mode wins ties; no test selection',
          'local_alignment':'parasail sw_trace_scan_32 BLOSUM62 gap11/1; global nw_scan_32 same parameters',
          'normalization':'clip(score/sqrt(query_self*target_self),0,1)',
          'local_rules':'edit>=.3, score>=.4, min(query,target coverage)>=.6 or .8, each aligned length>=5',
          'hybrid':'mean(local,global) score with coverage>=.6 and same other guards',
          'fusion':'top3 score^4, positive .5 / negative .25, absent local evidence falls back current32',
          'global128':'previous per-task selected global rule applied to edit top128',
          'candidate_source':'own task training only; stable edit top128, approximate BLOSUM recall',
          'parasail_version':parasail.__version__,'source_sha256':{s:sha(ROOT/s) for s in SOURCES},
          'parent_seal_sha256':sha(ROOT/'results/blosum_retrieval_validation_seal.json'),
          'utc':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read(PLAN)
        for k in plan:
            if k!='utc':assert old[k]==plan[k],k
    else:dump(PLAN,plan)
    results={};selected={}
    for task,prefix in PREFIX.items():
        seq,y,base,tr,vi,te=data(task)
        c=build_expanded([seq[i] for i in vi],[seq[i] for i in tr])
        np.savez_compressed(ROOT/f'results/expanded_{task}_validation_candidates.npz',ids=vi,train_ids=tr,**c)
        oldc=np.load(ROOT/f'results/blosum_{task}_validation_candidates.npz',allow_pickle=False)
        for k in ('positions','edit_similarity','blosum_similarity'):np.testing.assert_array_equal(c[k][:,:32],oldc[k])
        v=np.load(base/f'{prefix}_original_clean_seed42/validation_predictions.npz',allow_pickle=False)
        assert np.array_equal(v['ids'],vi) and np.array_equal(v['y_true'],y[vi])
        rows=[]
        for mode in MODES:
            p,d=predict(v['y_prob'],y[tr],c,mode,parent[task])
            rows.append({'mode':mode,'accuracy':common_metrics(y[vi],p)['jaccard_sample'],'covered_n':int(d['covered'].sum())})
        old=read(base/'blosum_retrieval_confirmation/metrics.json')
        assert abs(rows[0]['accuracy']-old['validation']['42']['selected']['jaccard_sample'])<1e-12
        selected[task]=max(MODES,key=lambda m:next(r['accuracy'] for r in rows if r['mode']==m))
        results[task]=rows;print(task,rows,'SELECTED',selected[task],flush=True)
    dump(SEAL,{'selected':selected,'results':results,'plan_sha256':sha(PLAN),'no_further_tuning':True,
         'sealed_before_test':True,'utc':datetime.now(timezone.utc).isoformat()})

def evaluate():
    import csv
    seal=read(SEAL);plan=read(PLAN)
    assert seal['plan_sha256']==sha(PLAN) and seal['no_further_tuning'] and seal['sealed_before_test']
    assert parasail.__version__==plan['parasail_version']
    for s,h in plan['source_sha256'].items():assert sha(ROOT/s)==h,s
    assert sha(ROOT/'results/blosum_retrieval_validation_seal.json')==plan['parent_seal_sha256']
    priorhash=read(ROOT/'results/blosum_retrieval_output_hashes.json')
    results={};hashes={}
    lines=['# 扩大召回与局部比对检索实验','',
        '固定较优CNN及已有BLOSUM62增强作为对照。只改训练库候选召回与比对证据，不重训。Accuracy为阈值0.5的样本Jaccard。', '',
        '先登记5种方案：原top32；top128全局重排；局部比对且双侧覆盖≥60%或80%；全局/局部均分且双侧覆盖≥60%。局部证据另要求两侧参与比对残基均≥5、编辑相似度≥0.3、归一化分数≥0.4。采用BLOSUM62、缺口11/1；局部Smith-Waterman，全局Needleman-Wunsch。归一化为score/两序列自身得分几何均值并截断到[0,1]，不是identity。最多3邻居，分数四次方票权；正/负证据融合系数0.5/0.25。局部证据不足回退完整上一版top32预测。全局128沿用上一版各任务筛选规则。', '',
        'seed42验证集选方案，平分保留当前方案，封存后评估三个种子。不按测试结果更换方案。候选限本任务训练库，编辑top128仍不是全库最优比对搜索。', '',
        '| 数据集 | 方案 | 验证Accuracy | 覆盖数 |','|---|---|---:|---:|']
    for task,rows in seal['results'].items():
        for r in rows:lines.append(f"| {task} | {r['mode']} | {r['accuracy']:.6f} | {r['covered_n']} |")
    lines+=['','| 数据集 | 种子 | 上版Accuracy | 本轮Accuracy | 变化百分点 |','|---|---:|---:|---:|---:|']
    for task,prefix in PREFIX.items():
        mode=seal['selected'][task];parent=plan['parent_modes'][task]
        assert mode==max(MODES,key=lambda m:next(r['accuracy'] for r in seal['results'][task] if r['mode']==m))
        seq,y,base,tr,vi,ids=data(task)
        c=build_expanded([seq[i] for i in ids],[seq[i] for i in tr])
        oldc=np.load(base/'blosum_retrieval_confirmation/test_candidates.npz',allow_pickle=False)
        assert np.array_equal(oldc['ids'],ids) and np.array_equal(oldc['train_ids'],tr)
        for k in ('positions','edit_similarity','blosum_similarity'):np.testing.assert_array_equal(c[k][:,:32],oldc[k])
        out=base/'expanded_alignment_confirmation';out.mkdir(exist_ok=True)
        np.savez_compressed(out/'test_candidates.npz',ids=ids,train_ids=tr,**c)
        cached=np.load(out/'test_candidates.npz',allow_pickle=False)
        vc=np.load(ROOT/f'results/expanded_{task}_validation_candidates.npz',allow_pickle=False)
        assert np.array_equal(vc['ids'],vi) and np.array_equal(vc['train_ids'],tr)
        records={};validation={};deltas=[]
        for seed in plan['seeds']:
            prior=base/f'blosum_retrieval_confirmation/predictions_seed{seed}.npz'
            assert sha(prior)==priorhash[task][prior.name]
            z=np.load(prior,allow_pickle=False)
            assert np.array_equal(z['ids'],ids) and np.array_equal(z['y_true'],y[ids])
            current,_=predict(z['cnn_prob'],y[tr],c,'current32',parent)
            np.testing.assert_array_equal(current,z['y_prob'])
            new,d=predict(z['cnn_prob'],y[tr],c,mode,parent)
            again,_=predict(z['cnn_prob'],y[tr],cached,mode,parent)
            np.testing.assert_array_equal(new,again)
            if mode.startswith(('local','hybrid')):np.testing.assert_array_equal(new[d['fallback_to_current']],current[d['fallback_to_current']])
            assert np.isfinite(new).all() and ((new>=0)&(new<=1)).all()
            delta=sample_jaccard(y[ids],new)-sample_jaccard(y[ids],current);deltas.append(delta)
            r={'current':common_metrics(y[ids],current),'selected':common_metrics(y[ids],new),'delta_accuracy':float(delta.mean()),
               'improved_n':int((delta>0).sum()),'worsened_n':int((delta<0).sum()),
               'verification':{'parent_hash_unchanged':True,'current_replay_exact':True,'cache_replay_exact':True,'train_only':True}}
            if task=='MFTP':
                sub=read(ROOT/'results/mftp_retrieval_disjoint_slice_registration.json');mask=np.isin(ids,sub['ids']);assert int(mask.sum())==sub['n']
                r['mfbp_disjoint_slice']={'n':int(mask.sum()),'current':common_metrics(y[ids][mask],current[mask]),'selected':common_metrics(y[ids][mask],new[mask]),'delta_accuracy':float(delta[mask].mean())}
            records[str(seed)]=r
            v=np.load(base/f'{prefix}_original_clean_seed{seed}/validation_predictions.npz',allow_pickle=False)
            assert np.array_equal(v['ids'],vi) and np.array_equal(v['y_true'],y[vi])
            vp,_=predict(v['y_prob'],y[tr],vc,mode,parent)
            validation[str(seed)]=common_metrics(y[vi],vp)
            np.savez_compressed(out/f'predictions_seed{seed}.npz',ids=ids,y_true=y[ids],cnn_prob=z['cnn_prob'],current_prob=current,y_prob=new)
            lines.append(f"| {task} | {seed} | {r['current']['jaccard_sample']:.6f} | {r['selected']['jaccard_sample']:.6f} | {100*r['delta_accuracy']:+.3f} |")
            print(task,mode,seed,r['current']['jaccard_sample'],r['selected']['jaccard_sample'],flush=True)
        expected=next(r['accuracy'] for r in seal['results'][task] if r['mode']==mode)
        assert abs(validation['42']['jaccard_sample']-expected)<1e-12
        before=np.array([r['current']['jaccard_sample'] for r in records.values()]);after=np.array([r['selected']['jaccard_sample'] for r in records.values()])
        csvrows=list(csv.DictReader((base/'deduplicated.csv').open(encoding='utf8')))
        groups=np.array([int(csvrows[i]['edit90_component']) for i in ids])
        summary={'current_mean':float(before.mean()),'selected_mean':float(after.mean()),'selected_std':float(after.std(ddof=1)),
                 'paired_mean_gain':float((after-before).mean()),'conditional_group95ci':group_interval(np.mean(deltas,axis=0),groups),
                 'covered_n':int(d['covered'].sum()),'test_n':len(ids)}
        r={'mode':mode,'test':records,'validation':validation,'summary':summary};results[task]=r
        dump(out/'metrics.json',r);dump(out/'config.json',{'plan':plan,'seal_sha256':sha(SEAL),'split_sha256':sha(base/'original_clean_split.json'),'parent_prediction_sha256':{s:sha(base/f'blosum_retrieval_confirmation/predictions_seed{s}.npz') for s in plan['seeds']}})
        hashes[task]={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    lines+=['','三种子平均：']
    for task,r in results.items():
        s=r['summary'];lines.append(f"- {task}：选择{r['mode']}；{s['current_mean']:.6f}→{s['selected_mean']:.6f}，{100*s['paired_mean_gain']:+.3f}个百分点；条件分组95%区间{[round(100*x,3) for x in s['conditional_group95ci']]}个百分点。")
    lines+=['','MFTP沿用预登记的1075条跨来源精确不重合切片：']
    for seed,r in results['MFTP']['test'].items():
        s=r['mfbp_disjoint_slice'];lines.append(f"- seed{seed}：{s['current']['jaccard_sample']:.6f}→{s['selected']['jaccard_sample']:.6f}。")
    lines+=['','完整Micro-F1、Macro-AP及核验记录见各任务metrics.json。本轮未重训，原检查点及原预测未改写，原top32候选/预测与缓存重放逐元素一致；所有新候选均限训练库。', '',
        '限制：历史测试集已被反复查看，这仍是探索性实验。三种子与条件区间不能替代新增数据或独立同源隔离评估。局部相似片段不能保证功能一致，覆盖限制只抑制短片段误匹配。切片只排除跨来源精确重复，不排除同源。']
    dump(ROOT/'results/expanded_alignment_comparison.json',results);dump(ROOT/'results/expanded_alignment_output_hashes.json',hashes)
    (ROOT/'检索增强改进_扩大召回与局部比对_三种子实测结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('SUMMARY',{t:r['summary'] for t,r in results.items()},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('screen','evaluate'))
    args=parser.parse_args();screen() if args.phase=='screen' else evaluate()
