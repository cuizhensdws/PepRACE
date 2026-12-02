"""Decode five binary labels with a smoothed label-set prior from training only."""
import argparse
import csv
from itertools import product

import numpy as np
from scipy.special import logit, softmax

from evaluate_pep2net_comparison import common_metrics
from run_balanced_decoding import decision_metrics, signed_gap
from run_baselines import dump
from run_expanded_alignment_trial import read, sha
from run_jaccard_decoding import RESULTS, decode, source

TASK = 'MFBP'
BASE = RESULTS / TASK
SEAL = RESULTS / 'labelset_prior_validation_seal.json'
SCRIPT = RESULTS.parent / 'run_labelset_prior.py'
LABELS = ('ACP', 'ADP', 'AHP', 'AIP', 'AMP')
STATES = np.array(list(product((False, True), repeat=len(LABELS))))[1:]
SIZES = STATES.sum(axis=1)
OVERLAP = (STATES[:, None] & STATES[None, :]).sum(axis=-1)
UTILITY = OVERLAP / (SIZES[:, None] + SIZES[None, :] - OVERLAP)
BETAS = (.10, .25, .50, 1.0)
OFFSETS = (-.2, 0., .2)


def train_priors():
    split_path = BASE / 'original_clean_split.json'
    csv_path = BASE / 'deduplicated.csv'
    split = read(split_path)
    train_ids = set(split['train'])
    assert train_ids.isdisjoint(split['validation']) and train_ids.isdisjoint(split['test'])
    labels = {}
    with csv_path.open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            idx = int(row['id'])
            if idx in train_ids:
                labels[idx] = [int(row[label]) for label in LABELS]
    assert labels.keys() == train_ids
    y = np.array(list(labels.values()), dtype=bool)
    counts = (y[:, None] == STATES[None, :]).all(axis=-1).sum(axis=0)
    assert counts.sum() == len(y)
    marginal = (y.sum(axis=0) + .5) / (len(y) + 1)
    independent = softmax(STATES @ logit(marginal))
    # Smooth toward empirical independent-label marginals, with 32 pseudo-observations.
    smoothed = (counts + 32 * independent) / (len(y) + 32)
    count_dist = np.bincount(SIZES, weights=smoothed)
    baseline_count = np.bincount(SIZES, weights=independent)
    rules = {'joint': np.log(smoothed / independent),
             'cardinality': np.log(count_dist[SIZES] / baseline_count[SIZES])}
    return rules, {'split_sha256': sha(split_path), 'labels_sha256': sha(csv_path),
                   'train_n': len(y), 'observed_nonempty_sets': int((counts > 0).sum())}


def predict(prob, rule, priors):
    prior, strength, offset, objective = rule
    if prior == 'incumbent':
        return decode(prob, ('nonempty', 0))
    scores = (logit(np.clip(prob.astype(float), 1e-10, 1 - 1e-10)) + offset) @ STATES.T
    scores += strength * priors[prior]
    if objective == 'jaccard':
        scores = softmax(scores, axis=1) @ UTILITY
    return STATES[scores.argmax(axis=1)]


def measure(data, rule, priors):
    y, p = data['y_true'], data['y_prob']
    return decision_metrics(y, p, predict(p, rule, priors), common_metrics(y, p)['macro_ap'])


def screen():
    priors, proof = train_priors()
    data, digest = source(TASK, 'validation')
    incumbent = ('incumbent', 0, 0, 'map')
    baseline = measure(data, incumbent, priors)
    rows = [{'rule': incumbent, 'metrics': baseline}]
    for rule in product(priors, BETAS, OFFSETS, ('map', 'jaccard')):
        rows.append({'rule': rule, 'metrics': measure(data, rule, priors)})

    def score(row):
        delta = {k: signed_gap(k, v, baseline[k]) for k, v in row['metrics'].items()}
        focus = [delta['absolute_true'], delta['f1_macro']]
        return (min(delta.values()) >= -.002, min(focus), sum(focus), delta['jaccard_sample'])

    selected = max(rows, key=score)
    dump(SEAL, {'script_sha256': sha(SCRIPT), 'training': proof, 'validation_sha256': digest,
                'prior_coefficients': {k: v.tolist() for k, v in priors.items()},
                'selected': selected, 'candidates': rows})
    print('baseline', baseline, 'selected', selected, flush=True)


def evaluate():
    seal = read(SEAL)
    assert sha(SCRIPT) == seal['script_sha256']
    priors, proof = train_priors()
    assert proof == seal['training']
    for k, values in priors.items():
        np.testing.assert_array_equal(values, seal['prior_coefficients'][k])
    val, digest = source(TASK, 'validation')
    assert digest == seal['validation_sha256']
    selected = seal['selected']
    rule = selected['rule']
    assert measure(val, rule, priors) == selected['metrics']
    if rule[0] == 'incumbent':
        print('Validation retained the incumbent.', flush=True)
        return
    data, digest = source(TASK, 'test')
    original = read(RESULTS / 'jaccard_decoding_comparison.json')['tasks'][TASK]
    assert digest == original['test_input_sha256']
    incumbent = measure(data, ('incumbent', 0, 0, 'map'), priors)
    assert incumbent == original['after']
    values = measure(data, rule, priors)
    pep = read(RESULTS / 'pep2net_jaccard_decoding_comparison.json')['tasks'][TASK]['after']
    gaps = {k: signed_gap(k, v, pep[k]) for k, v in values.items()}
    out = BASE / 'labelset_prior'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'test_predictions.npz', **data, y_pred=predict(data['y_prob'], rule, priors))
    report = {'test_input_sha256': digest, 'seal_sha256': sha(SEAL), 'rule': rule, 'metrics': values,
              'incumbent': incumbent, 'pep2net': pep, 'gaps': gaps,
              'all_strictly_better': all(gap > 1e-12 for gap in gaps.values())}
    dump(RESULTS / 'labelset_prior_comparison.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('screen', 'evaluate'))
    args = parser.parse_args()
    screen() if args.phase == 'screen' else evaluate()
