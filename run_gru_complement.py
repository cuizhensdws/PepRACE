"""Train and validate a recurrent complement on both fixed benchmarks."""
import argparse

import numpy as np
import torch
from torch import nn

from evaluate_pep2net_comparison import common_metrics
from run_attention_backbone import device_and_seed, loader, pack, selection_key
from run_balanced_decoding import decision_metrics, signed_gap
from run_baselines import dump
from run_expanded_alignment_trial import data, read, sha
from run_jaccard_decoding import RESULTS, TASKS, decode, source
from run_labelset_prior import predict as prior_predict, train_priors
from run_learned_retrieval_trial import old
from run_seed_ensemble_trial import PREFIX, get_prob
from seed_ensemble_retrieval import combine
from train_readout_routing_cnn import VOCAB, evaluate as infer


SCRIPT = RESULTS.parent / 'run_gru_complement.py'
WEIGHTS = (0., .10, .25, .40)
EPOCHS = 30
PATIENCE = 8


class RecurrentComplement(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB) + 1, 48, padding_idx=0)
        self.forward_gru = nn.GRU(48, 48, batch_first=True)
        self.reverse_gru = nn.GRU(48, 48, batch_first=True)
        self.attention = nn.Linear(96, labels)
        self.norm = nn.LayerNorm(96)
        self.dropout = nn.Dropout(.25)
        self.head = nn.Parameter(torch.empty(labels, 96))
        self.bias = nn.Parameter(torch.zeros(labels))
        self.register_buffer('correction', torch.zeros(labels))
        nn.init.xavier_uniform_(self.head)

    def forward(self, tokens, lengths):
        positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        valid = positions < lengths[:, None]
        reverse = (lengths[:, None] - 1 - positions).clamp_min(0)
        embedding = self.dropout(self.embedding(tokens))
        rev_idx = reverse[..., None].expand_as(embedding)
        forward, _ = self.forward_gru(embedding)
        backward, _ = self.reverse_gru(embedding.gather(1, rev_idx))
        hidden = self.norm(torch.cat((forward, backward.gather(1, rev_idx)), dim=-1))
        attention = self.attention(hidden).masked_fill(~valid[..., None], -torch.inf).softmax(dim=1)
        pooled = attention.transpose(1, 2) @ hidden
        return (self.dropout(pooled) * self.head).sum(-1) + self.bias - self.correction


def run_dir(task):
    return RESULTS / task / 'gru_complement_original_clean_seed42'


def decoding(task):
    if task == 'MFBP':
        priors, _ = train_priors()
        rule = read(RESULTS / 'labelset_prior_validation_seal.json')['selected']['rule']
        return lambda p: prior_predict(p, rule, priors)
    rule = read(RESULTS / 'jaccard_decoding_validation_seal.json')['tasks'][task]['selected']['rule']
    return lambda p: decode(p, rule)


def measure(y, p, decide):
    return decision_metrics(y, p, decide(p), common_metrics(y, p)['macro_ap'])


def blend(task, cnn, recurrent, weight, candidates, train_y):
    mix = (1 - weight) * cnn + weight * recurrent[None]
    if task == 'MFBP':
        # Use the same average-then-retrieve order as the benchmark incumbent.
        mean = (1 - weight) * cnn.mean(axis=0) + weight * recurrent
        return old(mean, train_y, candidates, task)
    return combine([old(p, train_y, candidates, task) for p in mix], 'logit_mean')


def train(task):
    device = device_and_seed()
    seq, y, base, tr, vi, _ = data(task)
    out = run_dir(task)
    out.mkdir(exist_ok=True)
    decide = decoding(task)
    model = RecurrentComplement(y.shape[1]).to(device)
    positives = y[tr].sum(axis=0)
    weights = np.clip(np.sqrt((len(tr) - positives + 1) / (positives + 1)), 1, 2.5)
    pos = torch.as_tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=3)
    fit_loader = loader(seq, y, tr, shuffle=True)
    val_loader = loader(seq, y, vi)
    dump(out / 'plan.json', {'script_sha256': sha(SCRIPT), 'split_sha256': sha(base/'original_clean_split.json'),
        'seed': 42, 'epochs_max': EPOCHS, 'early_stopping': PATIENCE, 'positive_weights': weights.tolist(),
        'blend_weights': WEIGHTS, 'parameters': sum(p.numel() for p in model.parameters()),
        'selection': 'standalone validation average of sample Jaccard and Macro-F1, then validation-only blend selection'})
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for tokens, lengths, labels, _ in fit_loader:
            optimizer.zero_grad(set_to_none=True)
            raw_logits = model(tokens.to(device), lengths.to(device)) + model.correction
            loss = criterion(raw_logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ArithmeticError('nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        # Constant positive weights shift the optimum logit for each label.
        model.correction.copy_(pos.log())
        ids, actual, p = infer(model, val_loader, device)
        np.testing.assert_array_equal(ids, vi)
        np.testing.assert_array_equal(actual, y[vi])
        metrics = measure(actual, p, decide)
        score = np.mean([metrics['jaccard_sample'], metrics['f1_macro']])
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / 'best.pt')
            np.savez_compressed(out / 'validation_predictions.npz', **pack(ids, actual, p))
        scheduler.step(score)
        history.append({'epoch': epoch, 'metrics': metrics, 'best_epoch': best_epoch})
        if epoch == 1 or epoch % 5 == 0:
            print(task, epoch, 'validation', round(float(score), 4), 'best epoch', best_epoch, flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    dump(out / 'history.json', history)
    with np.load(out / 'validation_predictions.npz', allow_pickle=False) as saved:
        recurrent = saved['y_prob']
    cnn, _, candidates, _ = get_prob(task, base, PREFIX[task], y, tr, vi)
    original, validation_hash = source(task, 'validation')
    rows = []
    for w in WEIGHTS:
        p = blend(task, cnn, recurrent, w, candidates, y[tr])
        if not w:
            np.testing.assert_array_equal(p, original['y_prob'])
        rows.append({'weight': w, 'metrics': measure(y[vi], p, decide)})
    selected = max(rows, key=lambda row: selection_key(row, rows[0]['metrics']))
    dump(out / 'validation_seal.json', {'plan_sha256': sha(out/'plan.json'),
         'checkpoint_sha256': sha(out/'best.pt'), 'validation_sha256': validation_hash,
         'gru_validation_sha256': sha(out/'validation_predictions.npz'),
         'best_epoch': best_epoch, 'candidates': rows, 'selected': selected})
    print(task, 'selected weight', selected['weight'], flush=True)


def evaluate(task):
    out = run_dir(task)
    seal = read(out/'validation_seal.json')
    plan = read(out/'plan.json')
    assert seal['plan_sha256'] == sha(out/'plan.json') and plan['script_sha256'] == sha(SCRIPT)
    assert seal['checkpoint_sha256'] == sha(out/'best.pt')
    assert seal['gru_validation_sha256'] == sha(out/'validation_predictions.npz')
    device = device_and_seed()
    seq, y, base, tr, vi, te = data(task)
    decide = decoding(task)
    model = RecurrentComplement(y.shape[1]).to(device)
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True, map_location='cpu'))
    _, _, replay = infer(model, loader(seq, y, vi), device)
    with np.load(out/'validation_predictions.npz', allow_pickle=False) as z:
        np.testing.assert_allclose(replay, z['y_prob'], atol=1e-6, rtol=1e-5)
    ids, actual, p = infer(model, loader(seq, y, te), device)
    np.testing.assert_array_equal(ids, te)
    np.testing.assert_array_equal(actual, y[te])
    standalone = measure(actual, p, decide)
    np.savez_compressed(out/'test_predictions.npz', **pack(ids, actual, p))
    original, _ = source(task, 'test')
    np.testing.assert_array_equal(original['ids'], ids)
    np.testing.assert_array_equal(original['y_true'], actual)
    previous = measure(actual, original['y_prob'], decide)
    expected = (read(RESULTS/'labelset_prior_comparison.json')['metrics'] if task == 'MFBP' else
                read(RESULTS/'jaccard_decoding_comparison.json')['tasks'][task]['after'])
    assert previous == expected
    pep = read(RESULTS/'pep2net_jaccard_decoding_comparison.json')['tasks'][task]['after']
    result = {'prior': previous, 'standalone': standalone, 'pep2net': pep,
              'seal_sha256': sha(out/'validation_seal.json'), 'weight': seal['selected']['weight']}
    if result['weight']:
        cnn_path = base/'seed_ensemble_confirmation/test_predictions.npz'
        c_path = base/'expanded_alignment_confirmation/test_candidates.npz'
        assert sha(c_path) == read(RESULTS/'expanded_alignment_output_hashes.json')[task][c_path.name]
        with np.load(cnn_path, allow_pickle=False) as cnn, np.load(c_path, allow_pickle=False) as c:
            np.testing.assert_array_equal(c['ids'], ids)
            np.testing.assert_array_equal(c['train_ids'], tr)
            q = blend(task, cnn['cnn_prob'], p, result['weight'], c, y[tr])
        result['blend'] = measure(actual, q, decide)
        np.savez_compressed(out/'blend_test_predictions.npz', **pack(ids, actual, q), y_pred=decide(q))
    comparison = result.get('blend', previous)
    result['wins_vs_pep2net'] = sum(signed_gap(k, v, pep[k]) > 1e-12 for k, v in comparison.items())
    dump(out/'test_metrics.json', result)
    print(task, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'evaluate'))
    parser.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        (train if args.phase == 'train' else evaluate)(task)
