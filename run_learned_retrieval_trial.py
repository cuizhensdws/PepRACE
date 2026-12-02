"""Grouped OOF retrieval calibration; screen then frozen evaluation."""
import argparse,csv,hashlib,json
from datetime import datetime,timezone
import joblib
import numpy as np
import sklearn,parasail
from sklearn.model_selection import GroupKFold
from run_baselines import ROOT,dump
from run_expanded_alignment_trial import data,read,sha
from learned_retrieval_calibration import MODES,candidates,features,RetrievalCalibrator,fuse
from expanded_alignment_retrieval import predict as old_predict
from evaluate_blosum_retrieval import PREFIX,sample_jaccard,group_interval
from evaluate_pep2net_comparison import common_metrics

PLAN=ROOT/'results/learned_retrieval_plan.json'
SEAL=ROOT/'results/learned_retrieval_validation_seal.json'
SOURCES=('learned_retrieval_calibration.py','run_learned_retrieval_trial.py','blosum_retrieval.py','expanded_alignment_retrieval.py','confidence_retrieval_fusion.py')
PARENT={'MFBP':'blosum_retrieval_confirmation','MFTP':'expanded_alignment_confirmation'}
PARENT_MODE={'MFBP':'current32','MFTP':'hybrid_cov060'}
def now():return datetime.now(timezone.utc).isoformat()
def old(cnn,y,c,task):return old_predict(cnn,y,c,PARENT_MODE[task],read(ROOT/'results/blosum_retrieval_validation_seal.json')['selected'][task])[0]

def screen():
    plan={'modes':list(MODES),'folds':5,'grouping':'GroupKFold on training edit90_component; each OOF index excludes entire query fold',
          'retrieval':'own training only, stable edit top32, 3 views(edit/global/local), top3 score^4 votes; same affine BLOSUM62 gaps11/1',
          'features':'3*L vote probabilities, 3*3 covered/top_score/count statistics; diagonal uses own-label vote, square and score interaction; full uses all labels and vote squares',
          'fit':'label-wise StandardScaler + LogisticRegression, train OOF covered samples only, no class weighting, max_iter1500',
          'regularization':{'diag_c01':.1,'full_c001':.01,'full_c01':.1,'full_c1':1.},
          'fusion':'calibrated q fused with raw CNN: alpha=.5 if q>=CNN else .25; no evidence -> prior best; threshold .5',
          'parent':PARENT,'parent_mode':PARENT_MODE,'seeds':[42,43,44],
          'selection':'seed42 validation sample Jaccard; first/current mode retained on ties, freeze before test',
          'sklearn_version':sklearn.__version__,'parasail_version':parasail.__version__,
          'source_sha256':{s:sha(ROOT/s) for s in SOURCES},'utc':now()}
    if PLAN.exists():
        p=read(PLAN)
        for k,v in plan.items():
            if k!='utc':assert p[k]==v,k
    else:dump(PLAN,plan)
    results={};selected={};models={};inputs={}
    for task,prefix in PREFIX.items():
        seq,y,base,tr,vi,_=data(task);out=base/'learned_retrieval_confirmation';out.mkdir(exist_ok=True)
        train=[seq[i] for i in tr]
        rows=list(csv.DictReader((base/'deduplicated.csv').open(encoding='utf8')))
        groups=np.array([int(rows[i]['edit90_component']) for i in tr])
        x=np.zeros((len(tr),3*y.shape[1]+9));covered=np.zeros(len(tr),bool);foldids=np.full(len(tr),-1);audit=[]
        for fold,(fit,held) in enumerate(GroupKFold(5).split(tr,groups=groups)):
            assert not set(groups[fit])&set(groups[held]) and not set(tr[fit])&set(tr[held])
            c=candidates([train[i] for i in held],[train[i] for i in fit])
            assert ((c['positions']>=0)&(c['positions']<len(fit))).all()
            x[held],covered[held]=features(c,y[tr[fit]]);foldids[held]=fold
            np.savez_compressed(out/f'oof_candidates_fold{fold}.npz',query_ids=tr[held],train_ids=tr[fit],**c)
            audit.append({'fold':fold,'fit_n':len(fit),'query_n':len(held),'groups_disjoint':True,'ids_disjoint':True})
            print(task,'OOF',fold,'covered',int(covered[held].sum()),'/',len(held),flush=True)
        assert (foldids>=0).all() and np.isfinite(x).all()
        np.savez_compressed(out/'oof_features.npz',ids=tr,x=x,covered=covered,fold_ids=foldids,y_true=y[tr])
        dump(out/'oof_audit.json',audit)
        vcpath=ROOT/f'results/expanded_{task}_validation_candidates.npz'
        vc=np.load(vcpath,allow_pickle=False)
        assert np.array_equal(vc['ids'],vi) and np.array_equal(vc['train_ids'],tr)
        vx,vcover=features(vc,y[tr])
        vpath=base/f'{prefix}_original_clean_seed42/validation_predictions.npz';v=np.load(vpath,allow_pickle=False)
        assert np.array_equal(v['ids'],vi) and np.array_equal(v['y_true'],y[vi])
        current=old(v['y_prob'],y[tr],vc,task)
        prior=read(base/PARENT[task]/'metrics.json')
        expected=prior['validation']['42'];expected=expected.get('selected',expected)
        assert abs(common_metrics(y[vi],current)['jaccard_sample']-expected['jaccard_sample'])<1e-12
        scores=[];models[task]={}
        for mode in MODES:
            if mode=='current':p=current
            else:
                model=RetrievalCalibrator(mode).fit(x,y[tr],covered)
                modelpath=out/f'{mode}.joblib';joblib.dump(model,modelpath)
                models[task][mode]=sha(modelpath)
                q=model.predict(vx);np.testing.assert_array_equal(q,joblib.load(modelpath).predict(vx))
                p=fuse(v['y_prob'],current,q,vcover)
            scores.append({'mode':mode,'accuracy':common_metrics(y[vi],p)['jaccard_sample']})
        selected[task]=max(MODES,key=lambda m:next(r['accuracy'] for r in scores if r['mode']==m));results[task]=scores
        inputs[task]={'split':sha(base/'original_clean_split.json'),'validation_candidates':sha(vcpath),
                      'validation_predictions':sha(vpath),'oof_features':sha(out/'oof_features.npz')}
        print(task,'VALIDATION',scores,'SELECTED',selected[task],flush=True)
    dump(SEAL,{'plan_sha256':sha(PLAN),'selected':selected,'results':results,'model_sha256':models,'input_sha256':inputs,
         'no_further_tuning':True,'sealed_before_test':True,'utc':now()})

def evaluate():
    plan=read(PLAN);seal=read(SEAL)
    assert seal['plan_sha256']==sha(PLAN) and seal['no_further_tuning'] and seal['sealed_before_test']
    for s,h in plan['source_sha256'].items():assert sha(ROOT/s)==h,s
    assert sklearn.__version__==plan['sklearn_version'] and parasail.__version__==plan['parasail_version']
    results={};hashes={}
    lines=['# 训练集交叉拟合：多视角检索概率校准','',
        '以MFBP上一版top32 BLOSUM、MFTP top128全局/局部融合为直接对照。CNN检查点不重训。Accuracy统一为样本Jaccard@0.5。', '',
        '每任务训练集依edit90_component做GroupKFold五折；查询整折不进入对应索引。编辑、全局和局部三种检索各取top3并以分数四次方投票，形成概率及相似度/覆盖特征。仅用训练折外特征与训练标签拟合逐标签逻辑回归校准器。对角方案只看对应标签，全特征方案也看其他标签的检索概率，以学习标签关系。训练时不读取验证或测试标签。校准器不使用CNN训练集内预测，避免CNN拟合偏差。', '',
        '预设当前、diag C=0.1、full C=0.01/0.1/1共五项，seed42验证选定后冻结；三个种子共享同一训练数据拟合的校准器，与各自CNN概率融合。正向融合0.5，负向0.25，无三视角合格邻居回退现有较优方案。全部新检索限编辑召回top32；对照MFTP保留自身top128，不降低对照。', '',
        '| 数据集 | 方案 | seed42验证Accuracy |','|---|---|---:|']
    for task,rows in seal['results'].items():
        for r in rows:lines.append(f"| {task} | {r['mode']} | {r['accuracy']:.6f} |")
    lines+=['','| 数据集 | 种子 | 对照Accuracy | 本轮Accuracy | 变化百分点 |','|---|---:|---:|---:|---:|']
    for task,prefix in PREFIX.items():
        seq,y,base,tr,vi,ids=data(task);out=base/'learned_retrieval_confirmation';prior=base/PARENT[task]
        mode=seal['selected'][task]
        assert mode==max(MODES,key=lambda m:next(r['accuracy'] for r in seal['results'][task] if r['mode']==m))
        assert sha(base/'original_clean_split.json')==seal['input_sha256'][task]['split']
        assert sha(out/'oof_features.npz')==seal['input_sha256'][task]['oof_features']
        cp=base/'expanded_alignment_confirmation/test_candidates.npz'
        expected_c=read(ROOT/'results/expanded_alignment_output_hashes.json')[task]['test_candidates.npz']
        assert sha(cp)==expected_c
        c=np.load(cp,allow_pickle=False);assert np.array_equal(c['ids'],ids) and np.array_equal(c['train_ids'],tr)
        x,cover=features(c,y[tr]);model=None
        if mode!='current':
            assert sha(out/f'{mode}.joblib')==seal['model_sha256'][task][mode]
            model=joblib.load(out/f'{mode}.joblib');q=model.predict(x)
            np.testing.assert_array_equal(q,model.predict(x))
        priorhash=read(ROOT/('results/blosum_retrieval_output_hashes.json' if task=='MFBP' else 'results/expanded_alignment_output_hashes.json'))[task]
        records={};deltas=[]
        for seed in plan['seeds']:
            path=prior/f'predictions_seed{seed}.npz';assert sha(path)==priorhash[path.name]
            z=np.load(path,allow_pickle=False);assert np.array_equal(z['ids'],ids) and np.array_equal(z['y_true'],y[ids])
            current=old(z['cnn_prob'],y[tr],c,task);np.testing.assert_array_equal(current,z['y_prob'])
            p=current if model is None else fuse(z['cnn_prob'],current,q,cover)
            np.testing.assert_array_equal(p[~cover],current[~cover]);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            delta=sample_jaccard(y[ids],p)-sample_jaccard(y[ids],current);deltas.append(delta)
            r={'current':common_metrics(y[ids],current),'selected':common_metrics(y[ids],p),'delta_accuracy':float(delta.mean()),
               'improved_n':int((delta>0).sum()),'worsened_n':int((delta<0).sum()),
               'verification':{'parent_hash_unchanged':True,'current_replay_exact':True,'uncovered_unchanged':True,'train_only_group_oof':True}}
            if task=='MFTP':
                sub=read(ROOT/'results/mftp_retrieval_disjoint_slice_registration.json');mask=np.isin(ids,sub['ids']);assert int(mask.sum())==sub['n']
                r['mfbp_disjoint_slice']={'n':int(mask.sum()),'current':common_metrics(y[ids][mask],current[mask]),'selected':common_metrics(y[ids][mask],p[mask]),'delta_accuracy':float(delta[mask].mean())}
            records[str(seed)]=r
            np.savez_compressed(out/f'predictions_seed{seed}.npz',ids=ids,y_true=y[ids],cnn_prob=z['cnn_prob'],current_prob=current,y_prob=p)
            lines.append(f"| {task} | {seed} | {r['current']['jaccard_sample']:.6f} | {r['selected']['jaccard_sample']:.6f} | {100*r['delta_accuracy']:+.3f} |")
            print(task,mode,seed,r['current']['jaccard_sample'],r['selected']['jaccard_sample'],flush=True)
        before=np.array([r['current']['jaccard_sample'] for r in records.values()]);after=np.array([r['selected']['jaccard_sample'] for r in records.values()])
        csvrows=list(csv.DictReader((base/'deduplicated.csv').open(encoding='utf8')));groups=np.array([int(csvrows[i]['edit90_component']) for i in ids])
        summary={'current_mean':float(before.mean()),'selected_mean':float(after.mean()),'selected_std':float(after.std(ddof=1)),
                 'paired_mean_gain':float((after-before).mean()),'conditional_group95ci':group_interval(np.mean(deltas,axis=0),groups),'covered_n':int(cover.sum()),'test_n':len(ids)}
        r={'mode':mode,'test':records,'summary':summary,'validation_candidates':seal['results'][task]};results[task]=r
        dump(out/'metrics.json',r);dump(out/'config.json',{'plan':plan,'seal_sha256':sha(SEAL),'parent_prediction_sha256':{s:sha(prior/f'predictions_seed{s}.npz') for s in plan['seeds']}})
        hashes[task]={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    lines+=['','三种子平均结果：']
    for task,r in results.items():
        s=r['summary'];lines.append(f"- {task}：选择{r['mode']}，{s['current_mean']:.6f}→{s['selected_mean']:.6f}，{100*s['paired_mean_gain']:+.3f}个百分点；条件分组区间{[round(100*v,3) for v in s['conditional_group95ci']]}个百分点。")
    lines+=['','| 数据集 | 种子 | 原Micro-F1 | 新Micro-F1 | 原Macro-AP | 新Macro-AP |','|---|---:|---:|---:|---:|---:|']
    for task,r in results.items():
        for seed,v in r['test'].items():lines.append(f"| {task} | {seed} | {v['current']['f1_micro']:.6f} | {v['selected']['f1_micro']:.6f} | {v['current']['macro_ap']:.6f} | {v['selected']['macro_ap']:.6f} |")
    lines+=['','MFTP预登记1075条不重合切片：']
    for seed,v in results['MFTP']['test'].items():
        s=v['mfbp_disjoint_slice'];lines.append(f"- seed{seed}：{s['current']['jaccard_sample']:.6f}→{s['selected']['jaccard_sample']:.6f}。")
    lines+=['','核验：五折训练索引与查询组/ID不交叉、训练候选来源、原预测哈希与逐元素重现、模型保存重载、无覆盖回退和概率范围检查通过。当前方案如由验证集保留，不另按测试分数挑失败候选。', '',
        '限制：训练内分组隔离用于生成校准特征，不等于新增独立同源隔离测试；训练内OOF库规模/近邻分布与最终全训练库不同。测试历史复用、跨来源相同序列及三种子数量限制仍在。条件区间不能替代独立确认。']
    dump(ROOT/'results/learned_retrieval_comparison.json',results);dump(ROOT/'results/learned_retrieval_output_hashes.json',hashes)
    (ROOT/'检索增强改进_交叉拟合检索校准_三种子实测结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('SUMMARY',{t:r['summary'] for t,r in results.items()},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('screen','evaluate'))
    args=parser.parse_args();screen() if args.phase=='screen' else evaluate()
