"""Tune a shared cutoff and small class-specific offsets for MFBP decisions."""
import argparse

import numpy as np
from scipy.special import logit

from evaluate_pep2net_comparison import common_metrics
from run_baselines import dump
from run_expanded_alignment_trial import read, sha
from run_jaccard_decoding import RESULTS, decode, source


TASK = 'MFBP'
FOCUS = ('absolute_true', 'f1_macro')
SEAL = RESULTS / 'balanced_decoding_validation_seal.json'
STEP_GRID = (0, -0.10, 0.10, -0.20, 0.20, -0.35, 0.35)
TOLERANCE = 0.002


def predict(p, offsets):
    logits = logit(np.clip(p.astype(float), 1e-12, 1 - 1e-12))
    scores = logits + np.asarray(offsets)
    decisions = scores >= 0
    missing = np.flatnonzero(~decisions.any(axis=1))
    # Leave fallback ranking on the original probabilities.
    decisions[missing, np.argmax(p[missing], axis=1)] = True
    return decisions


def decision_metrics(y, p, decisions, macro_ap):
    result = common_metrics(y, decisions)
    result['macro_ap'] = macro_ap
    return result


def signed_gap(metric, value, reference):
    return reference - value if metric == 'absolute_false' else value - reference


def screen():
    data, digest = source(TASK, 'validation')
    p, y = data['y_prob'], data['y_true']
    assert np.all(y.sum(axis=1) > 0)
    macro_ap = common_metrics(y, p)['macro_ap']
    base = decision_metrics(y, p, decode(p, ('nonempty', 0)), macro_ap)
    evaluated = {}

    def score(offsets):
        key = tuple(offsets)
        if key not in evaluated:
            evaluated[key] = decision_metrics(y, p, predict(p, key), macro_ap)
        values = evaluated[key]
        changes = {metric: signed_gap(metric, value, base[metric]) for metric, value in values.items()}
        focused = [changes[metric] for metric in FOCUS]
        worst_other = min(change for metric, change in changes.items() if metric not in FOCUS)
        return (worst_other >= -TOLERANCE, min(focused), sum(focused), min(changes.values()), -sum(abs(x) for x in key))

    zeros = np.zeros(p.shape[1])
    starts = [np.full_like(zeros, step) for step in STEP_GRID]
    best = zeros
    # Fit the per-label thresholds on validation only, starting from shared cutoffs.
    for offsets in starts:
        for _ in range(2):
            for j in range(len(offsets)):
                proposals = [offsets.copy() for _ in STEP_GRID]
                for proposal, step in zip(proposals, STEP_GRID):
                    proposal[j] = step
                offsets = max([offsets, *proposals], key=score)
        best = max((best, offsets), key=score)

    selected = evaluated[tuple(best)]
    dump(SEAL, {'source_sha256': sha(RESULTS.parent / 'run_balanced_decoding.py'),
                'validation_input_sha256': digest, 'offsets': best.tolist(), 'validation_original': base,
                'validation_selected': selected, 'evaluated_n': len(evaluated), 'grid': STEP_GRID,
                'focus': FOCUS, 'allowed_validation_drop_for_other_metrics': TOLERANCE})
    print('offsets', best.tolist(), 'validation', {m: (base[m], selected[m]) for m in FOCUS})


def evaluate():
    seal = read(SEAL)
    assert seal['source_sha256'] == sha(RESULTS.parent / 'run_balanced_decoding.py')
    data, digest = source(TASK, 'test')
    p, y = data['y_prob'], data['y_true']
    incumbent = read(RESULTS / 'jaccard_decoding_comparison.json')['tasks']
    assert incumbent[TASK]['test_input_sha256'] == digest
    reference = read(RESULTS / 'pep2net_jaccard_decoding_comparison.json')['tasks']
    pred = predict(p, seal['offsets'])
    candidate = decision_metrics(y, p, pred, common_metrics(y, p)['macro_ap'])
    results = {}
    for task in (TASK, 'MFTP'):
        prior = incumbent[task]['after']
        values = candidate if task == TASK else prior
        pep = reference[task]['after']
        gaps = {k: signed_gap(k, v, pep[k]) for k, v in values.items()}
        results[task] = {'prior': prior, 'candidate': values, 'pep2net': pep, 'signed_gap': gaps,
                         'all_strictly_better': all(x > 1e-12 for x in gaps.values())}
        print(task, results[task], flush=True)

    out = RESULTS / TASK / 'balanced_decoding'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'test_predictions.npz', **data, y_pred=pred)
    dump(RESULTS / 'balanced_decoding_comparison.json', {'validation_seal_sha256': sha(SEAL),
        'test_input_sha256': digest, 'tasks': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('screen', 'evaluate'))
    args = parser.parse_args()
    screen() if args.phase == 'screen' else evaluate()
