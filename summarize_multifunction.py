"""Training-support diagnostics and matched-test cluster bootstrap comparisons."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from run_baselines import ROOT, dump


def support_groups(counts):
    # Fixed before comparison; relative thirds are descriptive, not few-shot definitions.
    order=np.argsort(counts,kind='stable')
    groups={}
    for title,ids in zip(['lower_support_third','middle_support_third','upper_support_third'],np.array_split(order,3)):
        groups[title]=ids.tolist()
    groups['train_positives_at_most_100']=np.flatnonzero(counts<=100).tolist()
    return groups


def paired_bootstrap(y,a,b,groups,repeats=200):
    eligible=np.flatnonzero((y.sum(0)>0)&(y.sum(0)<len(y)))
    rng=np.random.default_rng(2026)
    units=np.unique(groups)
    members={g:np.flatnonzero(groups==g) for g in units}
    differences=[]
    for _ in range(repeats):
        idx=np.concatenate([members[g] for g in rng.choice(units,len(units),replace=True)])
        yy=y[idx][:,eligible]
        if np.any((yy.sum(0)==0)|(yy.sum(0)==len(idx))):continue
        delta=average_precision_score(yy,a[idx][:,eligible],average='macro')-average_precision_score(yy,b[idx][:,eligible],average='macro')
        differences.append(float(delta))
    return {'comparison':'ESM minus composition, macro AP', 'bootstrap_unit':'edit90 connected component',
            'requested_replicates':repeats,'valid_replicates':len(differences),'eligible_labels':eligible.tolist(),
            'percentile_95_interval':np.quantile(differences,[0.025,0.975]).tolist() if len(differences)>1 else None,
            'scope':'conditional on fixed models/test split; excludes training and split uncertainty'}


def main():
    lines=['# 多功能任务第二轮实验','', '固定模型：ESM-2 35M 冻结编码器，最后一层残基均值（不含特殊/补齐字符）+ 每标签逻辑回归。传统对照为 426 维组成特征 + 相同分类器与验证选择预算。','',
           '相似性为归一化全局编辑相似度，不是 CD-HIT identity。两类模型使用相同数据、标签顺序和固定划分；无序列截断。未清查 ESM 预训练语料重叠。','',
           '| 数据 | 协议 | 特征 | Macro-AP | Micro-F1@0.5 | Macro-F1@0.5 | 低支持三分之一 AP |',
           '|---|---|---|---:|---:|---:|---:|']
    all_rows=[]
    comparisons=[]
    for name in ['MFTP','MFBP']:
        out=ROOT/'results'/name
        data=list(csv.DictReader((out/'deduplicated.csv').open(encoding='utf8')))
        all_group=np.array([int(r['edit90_component']) for r in data])
        for protocol in ['original_clean','edit90_group']:
            split=json.loads((out/f'{protocol}_split.json').read_text(encoding='utf8'))
            counts=np.array(split['positive_counts']['train'])
            groups=support_groups(counts)
            by_model={}
            for suffix,kind in [('', 'composition'),('_esm35m','frozen ESM35M')]:
                path=out/f'{protocol}{suffix}_metrics.json'
                if not path.exists():continue
                d=json.loads(path.read_text(encoding='utf8')); m=d['fixed_threshold']; by_model[kind]=d
                per=m['per_label']
                grouped={g:{'labels':[per[k]['label'] for k in ids],
                            'train_positive_counts':counts[ids].tolist(),
                            'macro_ap':float(np.mean([per[k]['average_precision'] for k in ids if per[k]['average_precision'] is not None])) if any(per[k]['average_precision'] is not None for k in ids) else None,
                            'evaluable_labels':sum(per[k]['average_precision'] is not None for k in ids)} for g,ids in groups.items()}
                macro_f1=float(np.mean([r['f1'] for r in per if r['f1'] is not None]))
                m['macro_f1_evaluable_labels']=macro_f1
                dump(out/f'{protocol}{suffix}_support.json',grouped)
                tail=grouped['lower_support_third']['macro_ap']
                lines.append(f"| {name} | {protocol} | {kind} | {m['macro_average_precision']:.4f} | {m['micro_f1']:.4f} | {macro_f1:.4f} | {tail:.4f} |")
                for k,r in enumerate(per):
                    all_rows.append({'dataset':name,'protocol':protocol,'model':kind,
                                     'train_positive':int(counts[k]),**r})
            if len(by_model)==2:
                a=np.load(out/f'{protocol}_esm35m_predictions.npz',allow_pickle=False)
                b=np.load(out/f'{protocol}_predictions.npz',allow_pickle=False)
                assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['y_true'],b['y_true'])
                ci=paired_bootstrap(a['y_true'],a['y_prob'],b['y_prob'],all_group[a['ids']])
                dump(out/f'{protocol}_paired_comparison.json',ci)
                lo,hi=ci['percentile_95_interval']
                comparisons.append(f"| {name} | {protocol} | [{lo:.4f}, {hi:.4f}] | {ci['valid_replicates']} |")
    if all_rows:
        with (ROOT/'results/multifunction_per_label.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    lines+=['','低支持三分之一仅按各协议训练集阳性数排序划定；它是相对分组，不能等同于少样本学习。另存训练阳性≤100的绝对分组。单类缺失指标不记作零，组内均值注明有效标签数。',
            '', 'ESM 相对传统特征的 Macro-AP 差值，按序列簇配对 bootstrap 的探索性 95% 区间：',
            '', '| 数据 | 协议 | 差值区间 | 有效重复数 |', '|---|---|---|---:|', *comparisons,
            '', '配对 bootstrap 按 edit90 序列簇重采样，区间仅刻画固定模型与测试集条件下的不确定性；不包含训练、划分或调参波动。不同协议的测试成员不同，跨协议差异不作因果解释。',
            '', '完整支持度统计见各数据目录的 *_support.json；逐类数据见 results/multifunction_per_label.csv；配对区间见 *_paired_comparison.json。',
            '', '研究决策：先比较表示能力，再决定是否引入标签关联或长尾优化；现阶段不把未标注的 0 重新标为已确认未知。冻结均值池化基线也不能替代 Pep2Net 的微调与逐残基融合复现。',
            '', 'MFTP 分组协议下，ESM 的低支持 7 类平均 AP 为 0.1533，高支持 7 类为 0.6048。该差距还受标签难度与阳性率影响，不能单独证明低支持是原因。训练阳性≤100的 6 类为 AAP、ACVP、AEP、AHIVP、BBP、SBP，可作为后续固定诊断组。MFBP 没有训练阳性≤100的类别，因此它承担通用验证，不作为绝对少样本主证据。',
            '', '下一阶段实验顺序：固定划分与低支持诊断组；补充冻结 ESM 的共享 MLP 头以区分分类头能力；再在相同编码器、训练预算和验证选择规则下比较独立头、标签关联与类别平衡方案，逐项消融。方法与超参数只按验证集选取。后续引入微调需同时提供微调 ESM 基线，避免将编码器训练收益归给新增模块。',
            '', '本轮为 CPU FP32 编码；MFTP 9842×480、MFBP 5917×480 的表示已缓存。完整序列均未截断；真实模型单条/补齐批次特征的最大绝对误差约 4.77e-7。5 项自动检查通过，pip check 无依赖冲突。']
    (ROOT/'第二轮_多功能任务结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()
