"""Cross-fit regularized score corrections on the development split only."""
import csv
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from run_balanced_decoding import signed_gap
from run_baselines import dump
from run_expanded_alignment_trial import data, read, sha
from run_gru_complement import blend, decoding, measure
from run_jaccard_decoding import RESULTS, TASKS, source
from run_seed_ensemble_trial import PREFIX, get_prob


PENALTIES = (.02, .1, .5)
STRENGTHS = (.25, .50, 1.)


def logits(p):
    return logit(np.clip(p.astype(float), .001, .999))


def fit_residual(x, base, y, penalty):
    """Penalize the correction, with the frozen model logit as an offset."""
    def loss(beta):
        z = base + x @ beta
        value = np.mean(np.logaddexp(0, z) - y * z) + penalty * np.dot(beta, beta) / 2
        gradient = x.T @ (expit(z) - y) / len(y) + penalty * beta
        return value, gradient

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not fit.success:
        raise ArithmeticError(fit.message)
    return fit.x


def crossfit(main, auxiliary, y, groups, penalty, mode):
    result = np.full_like(main, np.nan)
    for fit, hold in GroupKFold(5).split(y, groups=groups):
        assert not np.intersect1d(groups[fit], groups[hold]).size
        for label in range(y.shape[1]):
            selected = slice(None) if mode == 'full' else slice(label, label + 1)
            raw = np.column_stack((main[:, selected], auxiliary[:, selected] - main[:, selected]))
            scaler = StandardScaler().fit(raw[fit])
            x = np.column_stack((np.ones(len(y)), scaler.transform(raw)))
            beta = fit_residual(x[fit], main[fit, label], y[fit, label], penalty)
            result[hold, label] = x[hold] @ beta
    assert np.isfinite(result).all()
    return result


def validation_inputs(task):
    _, y, directory, tr, vi, _ = data(task)
    val, digest = source(task, 'validation')
    np.testing.assert_array_equal(val['ids'], vi)
    np.testing.assert_array_equal(val['y_true'], y[vi])
    if task == 'MFBP':
        path = directory / 'transformer_label_query_original_clean_seed42/validation_predictions.npz'
        expected = read(path.parent/'validation_seal.json')['transformer_val_sha256']
    else:
        path = directory / 'backbone_search_original_clean_seed42/tcn_validation.npz'
        expected = read(path.parent/'validation_seal.json')['models']['tcn']['val_sha256']
    assert sha(path) == expected
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], vi)
        np.testing.assert_array_equal(saved['y_true'], y[vi])
        auxiliary = saved['y_prob']
    if task == 'MFBP':
        primary = val['y_prob']
    else:
        cnn, _, index, _ = get_prob(task, directory, PREFIX[task], y, tr, vi)
        primary = blend(task, cnn, auxiliary, .4, index, y[tr])
        expected_metrics = read(path.parent/'validation_seal.json')['selected']['metrics']
        assert measure(y[vi], primary, decoding(task)) == expected_metrics
    with (directory/'deduplicated.csv').open(encoding='utf8') as f:
        group_by_id = {int(row['id']): int(row['edit90_component']) for row in csv.DictReader(f)}
    groups = np.array([group_by_id[i] for i in vi])
    return primary, auxiliary, y[vi], groups, {'primary_validation_sha256': digest, 'auxiliary_sha256': expected}


def main():
    results = {}
    for task in TASKS:
        primary, auxiliary, y, groups, inputs = validation_inputs(task)
        decide = decoding(task)
        baseline = measure(y, primary, decide)
        candidates = [{'mode': 'incumbent', 'metrics': baseline}]
        for mode, penalty in product(('diagonal', 'full'), PENALTIES):
            correction = crossfit(logits(primary), logits(auxiliary), y, groups, penalty, mode)
            for strength in STRENGTHS:
                # Apply the correction on original odds to preserve exact endpoints.
                scale = np.exp(strength * correction)
                probability = primary * scale / (1 - primary + primary * scale)
                candidates.append({'mode': mode, 'penalty': penalty, 'strength': strength,
                                   'metrics': measure(y, probability, decide)})

        def rank(row):
            gaps = {k: signed_gap(k, v, baseline[k]) for k, v in row['metrics'].items()}
            protected = gaps['absolute_true'] >= 0 and min(gaps.values()) >= -.002
            return protected, min(gaps['jaccard_sample'], gaps['f1_macro']), sum(gaps.values())

        best = max(candidates, key=rank)
        highest_accuracy = max(candidates[1:], key=lambda row: row['metrics']['jaccard_sample'])
        highest_macro = max(candidates[1:], key=lambda row: row['metrics']['f1_macro'])
        results[task] = {'inputs': inputs, 'scope': 'development validation only',
                         'groups': len(set(groups)), 'candidates': candidates, 'selected': best,
                         'highest_accuracy_new': highest_accuracy, 'highest_macro_f1_new': highest_macro}
        for name, row in [('baseline', candidates[0]), ('selected', best),
                          ('highest new Accuracy', highest_accuracy), ('highest new macro-F1', highest_macro)]:
            print(task, name, row['mode'], *(round(row['metrics'][k], 6) for k in
                                           ('jaccard_sample', 'absolute_true', 'f1_macro')), flush=True)
    dump(RESULTS/'residual_calibration_development.json', results)


if __name__ == '__main__':
    main()
