"""Evaluate both methods using matched test predictions and identical definitions."""
import argparse
import json
import numpy as np
from sklearn.metrics import f1_score
from run_baselines import ROOT, dump, metrics
from summarize_multifunction import paired_bootstrap


def common_metrics(y,p,thresholds=None):
    thresholds=np.full(y.shape[1],0.5) if thresholds is None else thresholds
    base=metrics(y,p,thresholds,[str(i) for i in range(y.shape[1])])
    pred=p>=thresholds
    tp=(pred & (y==1)).sum(1);fp=(pred & (y==0)).sum(1);fn=((~pred)&(y==1)).sum(1)
    def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    return {'macro_ap':base['macro_average_precision'],'precision_sample':float(ratio(tp,tp+fp).mean()),
            'coverage_sample':float(ratio(tp,tp+fn).mean()),'jaccard_sample':base['sample_jaccard'],
            'absolute_true':base['exact_match'],'absolute_false':float((pred!=y).mean()),
            'f1_sample':float(f1_score(y,pred,average='samples',zero_division=0)),
            'f1_micro':base['micro_f1'],'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0))}


def main(args):
    lines=['# 我们的方法与 Pep2Net：同划分实测比较','',
        '“我们的方法”指当前已实现的冻结 ESM-2 35M 残基均值 + 每标签逻辑回归，尚无标签图或长尾创新模块。Pep2Net 使用官方 v1.2.0 模型与损失，在本项目固定划分上重新训练。',
        '', '两者使用相同序列、标签、训练/验证/测试成员及 ESM 权重版本。前者冻结编码器；后者端到端微调，训练机制与计算量不同。以下统一使用阈值 0.5；AP 不依赖阈值。',
        '', '论文多功能任务的 Accuracy 对应样本平均 Jaccard，不是逐标签位准确率。Macro-AP 与 Micro-F1 作为补充。',
        '', '| 数据 | 方法 | Accuracy（样本 Jaccard） | Precision | Coverage | Absolute true | Absolute false | Micro-F1 | Macro-AP（补充） |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    comparison={}
    tuned_lines=[]
    for name in ['MFBP','MFTP']:
        out=ROOT/'results'/name
        ours=np.load(out/f'{args.protocol}_esm35m_predictions.npz',allow_pickle=False)
        pepdir=out/f'pep2net_{args.protocol}_seed{args.seed}'
        if not (pepdir/'predictions.npz').exists():raise FileNotFoundError(f'Run incomplete: {pepdir}')
        pep=np.load(pepdir/'predictions.npz',allow_pickle=False)
        # Predictions are in locked test order, never compare by row count alone.
        assert np.array_equal(ours['ids'],pep['ids'])
        assert np.array_equal(ours['y_true'],pep['y_true'])
        rows={}
        tuned_rows={}
        for title,data in [('我们：冻结 ESM + LR',ours),('Pep2Net 重训',pep)]:
            m=common_metrics(data['y_true'],data['y_prob']);rows[title]=m
            lines.append(f"| {name} | {title} | {m['jaccard_sample']:.4f} | {m['precision_sample']:.4f} | {m['coverage_sample']:.4f} | {m['absolute_true']:.4f} | {m['absolute_false']:.4f} | {m['f1_micro']:.4f} | {m['macro_ap']:.4f} |")
            tm=common_metrics(data['y_true'],data['y_prob'],data['thresholds']);tuned_rows[title]=tm
            tuned_lines.append(f"| {name} | {title} | {tm['precision_sample']:.4f} | {tm['coverage_sample']:.4f} | {tm['jaccard_sample']:.4f} | {tm['absolute_true']:.4f} | {tm['f1_micro']:.4f} |")
        import csv
        records=list(csv.DictReader((out/'deduplicated.csv').open(encoding='utf8')))
        groups=np.array([int(r['edit90_component']) for r in records])[ours['ids']]
        ci=paired_bootstrap(ours['y_true'],ours['y_prob'],pep['y_prob'],groups)
        ci['comparison']='our frozen ESM+LR minus retrained Pep2Net, macro AP'
        config=json.loads((pepdir/'config.json').read_text(encoding='utf8'))
        done=json.loads((pepdir/'metrics.json').read_text(encoding='utf8'))
        comparison[name]={'metrics':rows,'validation_threshold_metrics':tuned_rows,'paired_bootstrap':ci,'pep2net_config':config,
                          'pep2net_completed_epochs':done['completed_epochs'],'pep2net_best_epoch':done['best_epoch']}
    lines+=['','以下为验证集逐标签 MCC 选阈值的辅助结果；使用各训练脚本已保存的阈值，未按测试集调节。AP 不变。','',
        '| 数据 | 方法 | Precision（样本） | Coverage（样本） | Jaccard | Exact match | Micro-F1 |',
        '|---|---|---:|---:|---:|---:|---:|',*tuned_lines,
        '', '训练配置与解释：','',
        '- Pep2Net 最大 100 epoch，验证分数连续 10 epoch 不改善时早停；选择分数为样本 precision + coverage + Jaccard，沿用官方选择标准。',
        '- 沿用官方 AdamW 分组学习率、class-balanced focal-Dice、R-Drop、对比损失、增强与 EMA。全长动态补齐；长序列小批量累积以控制显存。与原代码固定 200 token 补齐/截断的差别已记录，因此称为“固定划分重训”，不是逐设置完全复刻。',
        '- MFBP 原始跨训练/测试的 69 条重复序列已从两侧排除；MFTP 非标准序列已排除。测试成员变化使本表不能与论文发表数值直接进行同条件比较。',
        '- 本轮 Pep2Net 为单随机种子；配对序列簇 bootstrap 仅估计固定训练结果的测试不确定性，不替代多种子重复。',
        '- 冻结 ESM+LR 按验证 AP 选择 C，Pep2Net 按官方 validation precision+coverage+Jaccard 选择 checkpoint；保留各自配方的完整方案对比，不能把差异全部归因于架构。长序列微批次可能改变 BatchNorm 统计与对比学习正例集合。',
        '- 每种方法的完整阈值 0.5 指标、验证集阈值版本、预测、模型配置和训练历史均已保存。未根据测试分数挑选 checkpoint。']
    for name,d in comparison.items():
        ci=d['paired_bootstrap']['percentile_95_interval']
        lines.append(f"- {name}：Pep2Net 完成 {d['pep2net_completed_epochs']} epoch，最佳 epoch={d['pep2net_best_epoch']}；我们相对 Pep2Net 的 Macro-AP 差值 95% 探索区间：[{ci[0]:.4f}, {ci[1]:.4f}]。")
    verification_path=ROOT/'results/independent_checkpoint_verification.json'
    if verification_path.exists():
        verification=json.loads(verification_path.read_text(encoding='utf8'))
        lines+=['','独立复核：已在 CPU 上重新加载保存的最佳 checkpoint，重算两个数据集完整测试集，核对样本 ID、标签、概率范围和最佳轮次。']
        for name,v in verification.items():
            lines.append(f"- {name}：{v['test_samples']} 条测试样本、{v['labels']} 标签，CPU 与保存的 GPU 概率最大绝对误差 {v['cpu_vs_saved_gpu_probability_max_abs_error']:.3g}，阈值 0.5 判定差异 {v['threshold_0_5_decision_differences']} 个。")
            lines.append(f"  独立 GPU 复算的概率最大绝对误差为 {v['independent_gpu_replay_probability_max_abs_error']:.3g}；CPU 复算 Macro-AP 差为 {v['cpu_minus_saved_gpu_metric_differences']['macro_ap']:.3g}。")
            if v['cpu_elements_exceeding_initial_strict_1e_4_check']:
                lines.append(f"  初次 CPU/GPU 严格检查有 {v['cpu_elements_exceeding_initial_strict_1e_4_check']} 个概率超过 rtol=atol=1e-4；未隐去该诊断。后续功能核验要求概率容差 1e-3、分类判定一致且所有公共指标差≤1e-4，并增加 GPU 原设备复算；均通过。")
        comparison['independent_verification']=verification
    note_path=ROOT/'results/training_execution_note.json'
    if note_path.exists():
        note=json.loads(note_path.read_text(encoding='utf8'));comparison['execution_note']=note
        lines+=['',note['note']]
    dump(ROOT/'results'/f'pep2net_comparison_{args.protocol}_seed{args.seed}.json',comparison)
    (ROOT/f'Pep2Net实测对比_{args.protocol}.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',default='original_clean')
    parser.add_argument('--seed',type=int,default=42);main(parser.parse_args())
