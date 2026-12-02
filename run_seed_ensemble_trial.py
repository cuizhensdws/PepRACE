"""Register ensemble rules, screen validation, freeze then evaluate once."""
import argparse,csv
import numpy as np
from run_baselines import ROOT,dump
from run_expanded_alignment_trial import data,read,sha
from run_learned_retrieval_trial import PARENT,old,now
from seed_ensemble_retrieval import MODES,combine
from evaluate_blosum_retrieval import PREFIX,SEALS,sample_jaccard,group_interval
from evaluate_pep2net_comparison import common_metrics

SEEDS=(42,43,44)
PLAN=ROOT/'results/seed_ensemble_plan.json';SEAL=ROOT/'results/seed_ensemble_validation_seal.json'
SOURCES=('seed_ensemble_retrieval.py','run_seed_ensemble_trial.py','blosum_retrieval.py','expanded_alignment_retrieval.py','confidence_retrieval_fusion.py')

def get_prob(task,base,prefix,y,tr,vi):
    vc=np.load(ROOT/f'results/expanded_{task}_validation_candidates.npz',allow_pickle=False)
    assert np.array_equal(vc['ids'],vi) and np.array_equal(vc['train_ids'],tr)
    cnn=[];enhanced=[];hashes={}
    for seed in SEEDS:
        ck=base/f'{prefix}_original_clean_seed{seed}/best.pt'
        assert sha(ck)==read(ROOT/'results'/SEALS[task])['parent_checkpoint_sha256'][str(seed)]
        p=base/f'{prefix}_original_clean_seed{seed}/validation_predictions.npz';z=np.load(p,allow_pickle=False)
        assert np.array_equal(z['ids'],vi) and np.array_equal(z['y_true'],y[vi])
        cnn.append(z['y_prob']);enhanced.append(old(z['y_prob'],y[tr],vc,task));hashes[str(seed)]={'checkpoint':sha(ck),'validation_prediction':sha(p)}
    return np.array(cnn),np.array(enhanced),vc,hashes

def predictions(cnn,enhanced,c,task,train_y,mode):
    if mode=='cnn_mean_then_retrieval':return old(cnn.mean(0),train_y,c,task)
    return combine(enhanced,mode)

def screen():
    plan={'modes':list(MODES),'seeds':list(SEEDS),'parent':PARENT,'weights':[1/3]*3,
          'selection':'same validation members; maximize sample Jaccard@.5; single42 wins ties; no seed subset selection',
          'rules':'average 3 enhanced probabilities; average 3 enhanced clipped logits; average raw CNN then original retrieval; single42 baseline',
          'cost':'three CNN forwards and checkpoints; shared train-only retrieval, no new training',
          'source_sha256':{s:sha(ROOT/s) for s in SOURCES},'utc':now()}
    if PLAN.exists():
        previous=read(PLAN)
        for k,v in plan.items():
            if k!='utc':assert previous[k]==v,k
    else:dump(PLAN,plan)
    results={};selected={};inputs={}
    for task,prefix in PREFIX.items():
        seq,y,base,tr,vi,_=data(task)
        cnn,enh,c,hashes=get_prob(task,base,prefix,y,tr,vi)
        rows=[]
        for mode in MODES:
            p=predictions(cnn,enh,c,task,y[tr],mode)
            rows.append({'mode':mode,'metrics':common_metrics(y[vi],p)})
        selected[task]=max(MODES,key=lambda m:next(r['metrics']['jaccard_sample'] for r in rows if r['mode']==m))
        out=base/'seed_ensemble_confirmation';out.mkdir(exist_ok=True)
        np.savez_compressed(out/'validation_predictions.npz',ids=vi,y_true=y[vi],single42_prob=enh[0],y_prob=predictions(cnn,enh,c,task,y[tr],selected[task]))
        results[task]=rows;inputs[task]={'parents':hashes,'split':sha(base/'original_clean_split.json'),
            'validation_candidates':sha(ROOT/f'results/expanded_{task}_validation_candidates.npz')}
        print(task,[(r['mode'],r['metrics']['jaccard_sample']) for r in rows],'SELECTED',selected[task],flush=True)
    dump(SEAL,{'plan_sha256':sha(PLAN),'selected':selected,'results':results,'inputs':inputs,'no_further_tuning':True,'sealed_before_test':True,'utc':now()})

def evaluate():
    plan=read(PLAN);seal=read(SEAL)
    assert seal['plan_sha256']==sha(PLAN) and seal['no_further_tuning'] and seal['sealed_before_test']
    for s,h in plan['source_sha256'].items():assert sha(ROOT/s)==h,s
    results={};hashes={}
    lines=['# 三种子CNN＋检索集成','',
        '固定三个已有CNN（seed42/43/44），等权集成。MFBP沿用top32 BLOSUM检索，MFTP沿用top128全局/局部融合。无ESM，无新增训练。Accuracy为样本Jaccard@0.5，不调分类阈值。', '',
        '预设四项：seed42现有单模型；增强后概率等权平均；增强后logit等权平均（概率裁剪1e-6）；先平均原CNN概率再执行现有检索。仅由同一验证集选规则，平分保留单模型，不挑种子子集；封存后只评估选中规则。', '',
        '这是三模型方法，约三倍CNN推理/检查点成本，不能把集成结果标成新单模型或三种子均值。检索候选及索引可共享。Pep2Net目前只有单模型参考，缺少相同预算的集成，不能将差异全归因于架构。', '',
        '| 数据集 | 方案 | 验证Accuracy |','|---|---|---:|']
    for task,rows in seal['results'].items():
        for r in rows:lines.append(f"| {task} | {r['mode']} | {r['metrics']['jaccard_sample']:.6f} |")
    lines+=['','| 数据集 | 选中方案 | 单模型42 | 单模型三种子均值 | 单模型三种子最高 | 集成Accuracy | 相对42变化百分点 |','|---|---|---:|---:|---:|---:|---:|']
    for task,prefix in PREFIX.items():
        seq,y,base,tr,vi,ids=data(task);out=base/'seed_ensemble_confirmation';mode=seal['selected'][task]
        assert mode==max(MODES,key=lambda m:next(r['metrics']['jaccard_sample'] for r in seal['results'][task] if r['mode']==m))
        _,_,_,current_hashes=get_prob(task,base,prefix,y,tr,vi)
        assert current_hashes==seal['inputs'][task]['parents'] and sha(base/'original_clean_split.json')==seal['inputs'][task]['split']
        assert sha(ROOT/f'results/expanded_{task}_validation_candidates.npz')==seal['inputs'][task]['validation_candidates']
        cp=base/'expanded_alignment_confirmation/test_candidates.npz'
        assert sha(cp)==read(ROOT/'results/expanded_alignment_output_hashes.json')[task]['test_candidates.npz']
        c=np.load(cp,allow_pickle=False);assert np.array_equal(c['ids'],ids) and np.array_equal(c['train_ids'],tr)
        priorhash=read(ROOT/('results/blosum_retrieval_output_hashes.json' if task=='MFBP' else 'results/expanded_alignment_output_hashes.json'))[task]
        cnn=[];enh=[];single={};inputs={}
        for seed in SEEDS:
            path=base/PARENT[task]/f'predictions_seed{seed}.npz';assert sha(path)==priorhash[path.name]
            z=np.load(path,allow_pickle=False);assert np.array_equal(z['ids'],ids) and np.array_equal(z['y_true'],y[ids])
            original=old(z['cnn_prob'],y[tr],c,task);np.testing.assert_array_equal(original,z['y_prob'])
            cnn.append(z['cnn_prob']);enh.append(original);single[str(seed)]=common_metrics(y[ids],original);inputs[str(seed)]=sha(path)
        cnn=np.array(cnn);enh=np.array(enh);p=predictions(cnn,enh,c,task,y[tr],mode)
        np.testing.assert_array_equal(p,predictions(cnn,enh,c,task,y[tr],mode))
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        new=common_metrics(y[ids],p);delta=sample_jaccard(y[ids],p)-sample_jaccard(y[ids],enh[0])
        rows=list(csv.DictReader((base/'deduplicated.csv').open(encoding='utf8')));groups=np.array([int(rows[i]['edit90_component']) for i in ids])
        singles=np.array([m['jaccard_sample'] for m in single.values()])
        record={'mode':mode,'single_models':single,'ensemble':new,'single_mean':float(singles.mean()),'single_max':float(singles.max()),
                'delta_vs_seed42':float(delta.mean()),'delta_vs_single_mean':float(new['jaccard_sample']-singles.mean()),
                'conditional_group95ci_vs42':group_interval(delta,groups),'improved_n':int((delta>0).sum()),'worsened_n':int((delta<0).sum()),
                'verification':{'checkpoint_and_parent_hashes_unchanged':True,'prior_replay_exact':True,'deterministic_replay':True,'train_only':True},
                'cost_cnn_models':1 if mode=='single42' else 3}
        if task=='MFTP':
            sub=read(ROOT/'results/mftp_retrieval_disjoint_slice_registration.json');mask=np.isin(ids,sub['ids']);assert int(mask.sum())==sub['n']
            record['mfbp_disjoint_slice']={'n':int(mask.sum()),'single42':common_metrics(y[ids][mask],enh[0][mask]),'ensemble':common_metrics(y[ids][mask],p[mask]),'delta_vs42':float(delta[mask].mean())}
        np.savez_compressed(out/'test_predictions.npz',ids=ids,y_true=y[ids],single_prob=enh,cnn_prob=cnn,y_prob=p)
        dump(out/'metrics.json',record);dump(out/'config.json',{'plan':plan,'seal_sha256':sha(SEAL),'parent_predictions_sha256':inputs})
        results[task]=record;hashes[task]={p.name:sha(p) for p in out.iterdir() if p.is_file()}
        lines.append(f"| {task} | {mode} | {single['42']['jaccard_sample']:.6f} | {singles.mean():.6f} | {singles.max():.6f} | {new['jaccard_sample']:.6f} | {100*delta.mean():+.3f} |")
        print(task,record,flush=True)
    lines+=['','| 数据集 | 单模型42 Micro-F1 | 集成Micro-F1 | 单模型42 Macro-AP | 集成Macro-AP |','|---|---:|---:|---:|---:|']
    for task,r in results.items():
        a=r['single_models']['42'];b=r['ensemble'];lines.append(f"| {task} | {a['f1_micro']:.6f} | {b['f1_micro']:.6f} | {a['macro_ap']:.6f} | {b['macro_ap']:.6f} |")
    lines+=['','条件edit90分组95%区间（相对单模型42，百分点）：']
    for task,r in results.items():lines.append(f"- {task}：{[round(100*x,3) for x in r['conditional_group95ci_vs42']]}。")
    s=results['MFTP']['mfbp_disjoint_slice'];lines+=['',f"MFTP预登记1075条不重合切片：{s['single42']['jaccard_sample']:.6f}→{s['ensemble']['jaccard_sample']:.6f}。", '',
        '限制：这是一组预先固定种子构成的集成，没有多组独立集成重复。单模型均值是参照，不是集成的随机种子均值。历史测试复用、跨来源重复与同源限制仍在，条件区间不能视为新的独立确认。']
    dump(ROOT/'results/seed_ensemble_comparison.json',results);dump(ROOT/'results/seed_ensemble_output_hashes.json',hashes)
    (ROOT/'检索增强改进_三种子概率集成_实测结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('screen','evaluate'))
    args=parser.parse_args();screen() if args.phase=='screen' else evaluate()
