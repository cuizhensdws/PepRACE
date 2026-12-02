"""Evaluate label-set decisions from saved probabilities, with validation-only selection."""
import argparse
import csv

import numpy as np

from evaluate_blosum_retrieval import group_interval, sample_jaccard
from evaluate_pep2net_comparison import common_metrics
from run_baselines import ROOT, dump
from run_expanded_alignment_trial import read, sha


RESULTS = ROOT / 'results'
SEAL = RESULTS / 'jaccard_decoding_validation_seal.json'
TASKS = ('MFBP', 'MFTP')
OFFSETS = (0.0, -0.15, 0.15, -0.30, 0.30, -0.60, 0.60)
CANDIDATES = [('threshold', 0.0), ('nonempty', 0.0)] + [
    (method, offset)
    for method in ('threshold', 'expected_jaccard')
    for offset in OFFSETS
    if (method, offset) != ('threshold', 0.0)
]


def expected_jaccard_mask(p):
    """Exact expected Jaccard under independent Bernoulli labels, for every top-k."""
    order = np.argsort(-p, axis=1, kind='stable')
    ranked = np.take_along_axis(p, order, axis=1)
    n, labels = ranked.shape
    prefix = np.cumsum(ranked, axis=1)
    scores = np.zeros_like(ranked)
    # Suffix PMF starts with P(zero positives)=1 for the empty suffix.
    suffix = np.ones((n, 1))
    for k in range(labels, 0, -1):
        scores[:, k - 1] = prefix[:, k - 1] * (suffix / (k + np.arange(suffix.shape[1]))).sum(axis=1)
        prob = ranked[:, k - 1:k]
        suffix = np.pad(suffix * (1 - prob), ((0, 0), (0, 1))) + np.pad(suffix * prob, ((0, 0), (1, 0)))
    count = scores.argmax(axis=1) + 1
    pred = np.zeros_like(p, dtype=bool)
    np.put_along_axis(pred, order, np.arange(labels)[None, :] < count[:, None], axis=1)
    return pred


def decode(prob, rule):
    method, offset = rule
    if offset:
        # Offset log odds without changing labels' ordering or exact 0/1 endpoints.
        multiplier = np.exp(offset)
        prob = multiplier * prob / (1 - prob + multiplier * prob)
    if method == 'expected_jaccard':
        return expected_jaccard_mask(prob)
    pred = prob >= .5
    if method == 'nonempty':
        empty = np.flatnonzero(~pred.any(axis=1))
        pred[empty, np.argmax(prob[empty], axis=1)] = True
    return pred


def source(task, split):
    name = f'{split}_predictions.npz'
    path = RESULTS / task / 'seed_ensemble_confirmation' / name
    expected = read(RESULTS / 'seed_ensemble_output_hashes.json')[task][name]
    assert sha(path) == expected, path
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in ('ids', 'y_true', 'y_prob')}, expected


def screen():
    candidates = {}
    for task in TASKS:
        data, digest = source(task, 'validation')
        actual = data['y_true']
        prob = data['y_prob'].astype(float)
        rows = []
        for rule in CANDIDATES:
            score = float(sample_jaccard(actual, decode(prob, rule)).mean())
            rows.append({'rule': rule, 'accuracy': score})
        best = max(rows, key=lambda row: row['accuracy'])
        candidates[task] = {'validation_sha256': digest, 'selected': best, 'candidates': rows}
        print(task, 'validation', rows[0], 'selected', best, flush=True)
    dump(SEAL, {'source_sha256': sha(__file_path()), 'tasks': candidates})


def evaluate():
    seal = read(SEAL)
    assert seal['source_sha256'] == sha(__file_path())
    previous = read(RESULTS / 'seed_ensemble_comparison.json')
    results = {}
    for task in TASKS:
        selected = seal['tasks'][task]
        validation, digest = source(task, 'validation')
        assert digest == selected['validation_sha256']
        rule = selected['selected']['rule']
        replay = sample_jaccard(validation['y_true'], decode(validation['y_prob'].astype(float), rule)).mean()
        assert np.isclose(replay, selected['selected']['accuracy'], atol=1e-12, rtol=0)
        data, digest = source(task, 'test')
        y, p, ids = (data[key] for key in ('y_true', 'y_prob', 'ids'))
        pred = decode(p.astype(float), rule)
        before = common_metrics(y, p)
        assert np.isclose(before['jaccard_sample'], previous[task]['ensemble']['jaccard_sample'], atol=1e-12, rtol=0)
        after = common_metrics(y, pred.astype(float))
        # AP uses continuous scores, not the hard decisions.
        after['macro_ap'] = before['macro_ap']
        change = sample_jaccard(y, pred) - sample_jaccard(y, p)
        with (RESULTS / task / 'deduplicated.csv').open(encoding='utf8') as f:
            groups = np.array([int(row['edit90_component']) for row in csv.DictReader(f)])
        out = RESULTS / task / 'jaccard_decoding'
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / 'test_predictions.npz', **data, y_pred=pred)
        result = {'rule': rule, 'before': before, 'after': after, 'test_input_sha256': digest,
                  'delta_accuracy': float(change.mean()), 'group95ci': group_interval(change, groups[ids]),
                  'improved_n': int((change > 0).sum()), 'worsened_n': int((change < 0).sum()),
                  'label_count_before': float((p >= .5).sum(axis=1).mean()),
                  'label_count_after': float(pred.sum(axis=1).mean())}
        if task == 'MFTP':
            subset = read(RESULTS / 'mftp_retrieval_disjoint_slice_registration.json')
            keep = np.isin(ids, subset['ids'])
            assert int(keep.sum()) == subset['n']
            result['disjoint_slice_delta_accuracy'] = float(change[keep].mean())
        results[task] = result
        print(task, rule, before['jaccard_sample'], after['jaccard_sample'], result['group95ci'], flush=True)
    dump(RESULTS / 'jaccard_decoding_comparison.json', {'validation_seal_sha256': sha(SEAL), 'tasks': results})


def __file_path():
    return ROOT / 'run_jaccard_decoding.py'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('screen', 'evaluate'))
    args = parser.parse_args()
    if args.phase == 'screen':
        screen()
    else:
        evaluate()
