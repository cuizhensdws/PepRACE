"""Train two independent backbones and screen their complements on both benchmarks."""
import argparse
from itertools import product

import numpy as np
import torch
from torch import nn

from run_attention_backbone import device_and_seed, loader, pack, selection_key
from run_balanced_decoding import signed_gap
from run_baselines import dump
from run_expanded_alignment_trial import data, read, sha
from run_gru_complement import blend, decoding, measure
from run_jaccard_decoding import RESULTS, TASKS, source
from run_seed_ensemble_trial import PREFIX, get_prob
from train_readout_routing_cnn import VOCAB, evaluate as infer


SCRIPT = RESULTS.parent / 'run_backbone_search.py'
WIDTH = 64
MAX_EPOCHS = 45
PATIENCE = 10
WEIGHTS = (.10, .25, .40)


class ResidualTCN(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB) + 1, WIDTH, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(WIDTH, 2 * WIDTH, 5, padding=2 * d, dilation=d) for d in (1, 2, 4)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in self.convs])
        self.attention = nn.Linear(WIDTH, labels)
        self.dropout = nn.Dropout(.2)
        self.output = nn.Parameter(torch.empty(labels, 3 * WIDTH))
        self.bias = nn.Parameter(torch.zeros(labels))
        nn.init.xavier_uniform_(self.output)

    def forward(self, tokens, lengths):
        valid = (torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None])[..., None]
        x = self.embedding(tokens) * valid
        for conv, norm in zip(self.convs, self.norms):
            value, gate = conv(x.transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
            x = norm(x + self.dropout(torch.nn.functional.gelu(value) * gate.sigmoid())) * valid
        weights = self.attention(x).masked_fill(~valid, -torch.inf).softmax(dim=1)
        mean = x.sum(dim=1) / lengths[:, None]
        maximum = x.masked_fill(~valid, -torch.inf).amax(dim=1)
        pooled = torch.cat((weights.transpose(1, 2) @ x,
                            mean[:, None].expand(-1, len(self.bias), -1),
                            maximum[:, None].expand(-1, len(self.bias), -1)), dim=-1)
        return (self.dropout(pooled) * self.output).sum(dim=-1) + self.bias


class FragmentMLP(nn.Module):
    """Separate count features for 1-, 2- and 3-character fragments."""
    def __init__(self, labels):
        super().__init__()
        self.depths = (21, 441, 2048)
        self.projections = nn.ModuleList([nn.Linear(d, 96) for d in self.depths])
        self.mlp = nn.Sequential(nn.LayerNorm(289), nn.Dropout(.2), nn.Linear(289, 192),
                                 nn.GELU(), nn.LayerNorm(192), nn.Dropout(.3), nn.Linear(192, labels))

    def forward(self, tokens, lengths):
        hidden = []
        for n, (depth, layer) in enumerate(zip(self.depths, self.projections), start=1):
            windows = tokens.unfold(1, n, 1)
            code = windows[..., 0]
            for i in range(1, n):
                code = 21 * code + windows[..., i]
            # Stable multiplicative hashing mixes the 3-character code into a smaller vocabulary.
            if n == 3:
                code = ((code * 2654435761) & 0xffffffff) >> 21
            valid = (windows != 0).all(dim=-1)
            count = layer.weight.new_zeros((len(tokens), depth))
            count.scatter_add_(1, code, valid.to(count.dtype))
            freq = torch.sqrt(count / (lengths - n + 1).clamp_min(1)[:, None])
            hidden.append(layer(freq))
        return self.mlp(torch.cat([*hidden, lengths[:, None].log1p() / 5], dim=1))


MODELS = {'tcn': ResidualTCN, 'fragment_mlp': FragmentMLP}


def directory(task):
    return RESULTS / task / 'backbone_search_original_clean_seed42'


def key(metrics):
    return (metrics['jaccard_sample'] + metrics['f1_macro']) / 2


def fit(task, name, seq, y, tr, vi, decide, out):
    device = device_and_seed()
    model = MODELS[name](y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=4, factor=.5)
    loss_fn = nn.BCEWithLogitsLoss()
    training = loader(seq, y, tr, shuffle=True)
    validation = loader(seq, y, vi)
    best, best_epoch, history = -1., 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for x, lengths, labels, _ in training:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device), lengths.to(device))
            labels = labels.to(device)
            p = logits.sigmoid()
            tp = (p * labels).sum(dim=0)
            # Batch smoothing reduces noise for classes with few positives.
            soft_f1 = ((2 * tp + 1) / (p.sum(dim=0) + labels.sum(dim=0) + 2)).mean()
            loss = loss_fn(logits, labels) + .12 * (1 - soft_f1)
            if not torch.isfinite(loss):
                raise ArithmeticError('nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        ids, actual, p = infer(model, validation, device)
        np.testing.assert_array_equal(ids, vi)
        np.testing.assert_array_equal(actual, y[vi])
        metrics = measure(actual, p, decide)
        score = key(metrics)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / f'{name}.pt')
            np.savez_compressed(out / f'{name}_validation.npz', **pack(ids, actual, p))
        scheduler.step(score)
        history.append({'epoch': epoch, 'metrics': metrics, 'best_epoch': best_epoch})
        if epoch == 1 or epoch % 5 == 0:
            print(task, name, epoch, 'best epoch', best_epoch, 'best objective', round(best, 5), flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    dump(out / f'{name}_history.json', history)
    return {'best_epoch': best_epoch, 'parameters': sum(p.numel() for p in model.parameters()),
            'checkpoint_sha256': sha(out / f'{name}.pt'), 'val_sha256': sha(out / f'{name}_validation.npz')}


def train(task):
    seq, y, base, tr, vi, _ = data(task)
    out = directory(task)
    out.mkdir(exist_ok=True)
    decide = decoding(task)
    plan = {'code_sha256': sha(SCRIPT), 'seed': 42, 'epochs_max': MAX_EPOCHS, 'patience': PATIENCE,
            'weights': WEIGHTS, 'families': list(MODELS), 'loss': 'BCE + 0.12 * smoothed soft macro-F1 loss',
            'split_sha256': sha(base / 'original_clean_split.json'),
            'selection': 'mean validation Accuracy and Macro-F1 for checkpoint; protected validation blend selection'}
    dump(out / 'plan.json', plan)
    records = {name: fit(task, name, seq, y, tr, vi, decide, out) for name in MODELS}
    cnn, _, c, _ = get_prob(task, base, PREFIX[task], y, tr, vi)
    original, digest = source(task, 'validation')
    baseline = measure(y[vi], original['y_prob'], decide)
    rows = [{'models': [], 'weight': 0., 'metrics': baseline}]
    p = {}
    for name in MODELS:
        with np.load(out / f'{name}_validation.npz', allow_pickle=False) as z:
            p[name] = z['y_prob']
    families = [(name,) for name in MODELS] + [tuple(MODELS)]
    for names, w in product(families, WEIGHTS):
        candidate = blend(task, cnn, np.mean([p[n] for n in names], axis=0), w, c, y[tr])
        rows.append({'models': names, 'weight': w, 'metrics': measure(y[vi], candidate, decide)})
    selected = max(rows, key=lambda row: selection_key(row, baseline))
    dump(out / 'validation_seal.json', {'plan_sha256': sha(out/'plan.json'), 'validation_sha256': digest,
        'models': records, 'candidates': rows, 'selected': selected})
    print(task, 'selected', selected, flush=True)


def evaluate(task):
    device = device_and_seed()
    seq, y, base, tr, vi, te = data(task)
    out = directory(task)
    seal_path = out / 'validation_seal.json'
    seal = read(seal_path)
    plan = read(out / 'plan.json')
    assert sha(out/'plan.json') == seal['plan_sha256'] and sha(SCRIPT) == plan['code_sha256']
    assert sha(base/'original_clean_split.json') == plan['split_sha256']
    decide = decoding(task)
    selected = seal['selected']
    original, digest = source(task, 'test')
    np.testing.assert_array_equal(original['ids'], te)
    np.testing.assert_array_equal(original['y_true'], y[te])
    prior = measure(y[te], original['y_prob'], decide)
    result = {'prior': prior, 'selected': selected, 'standalone': {}, 'seal_sha256': sha(seal_path),
              'test_input_sha256': digest,
              'pep2net': read(RESULTS/'pep2net_jaccard_decoding_comparison.json')['tasks'][task]['after']}
    probs = {}
    for name, cls in MODELS.items():
        model = cls(y.shape[1]).to(device)
        checkpoint = out / f'{name}.pt'
        validate_path = out / f'{name}_validation.npz'
        assert sha(checkpoint) == seal['models'][name]['checkpoint_sha256']
        assert sha(validate_path) == seal['models'][name]['val_sha256']
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        _, _, validation = infer(model, loader(seq, y, vi), device)
        with np.load(validate_path, allow_pickle=False) as z:
            np.testing.assert_allclose(validation, z['y_prob'], atol=1e-6, rtol=1e-5)
        ids, actual, p = infer(model, loader(seq, y, te), device)
        np.testing.assert_array_equal(ids, te)
        np.testing.assert_array_equal(actual, y[te])
        probs[name] = p
        result['standalone'][name] = measure(actual, p, decide)
        np.savez_compressed(out / f'{name}_test.npz', **pack(ids, actual, p))
    if selected['weight']:
        cnn_path = base / 'seed_ensemble_confirmation/test_predictions.npz'
        index_path = base / 'expanded_alignment_confirmation/test_candidates.npz'
        assert sha(cnn_path) == digest
        assert sha(index_path) == read(RESULTS/'expanded_alignment_output_hashes.json')[task][index_path.name]
        with np.load(cnn_path, allow_pickle=False) as cnn, np.load(index_path, allow_pickle=False) as index:
            np.testing.assert_array_equal(index['ids'], te)
            np.testing.assert_array_equal(index['train_ids'], tr)
            p = blend(task, cnn['cnn_prob'], np.mean([probs[n] for n in selected['models']], axis=0),
                      selected['weight'], index, y[tr])
        result['blend'] = measure(y[te], p, decide)
        np.savez_compressed(out / 'blend_test.npz', **pack(te, y[te], p), y_pred=decide(p))
    score = result.get('blend', prior)
    result['pep2net_gaps'] = {k: signed_gap(k, v, result['pep2net'][k]) for k, v in score.items()}
    dump(out / 'test_metrics.json', result)
    print(task, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'evaluate'))
    parser.add_argument('--task', choices=TASKS)
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        (train if args.phase == 'train' else evaluate)(task)
