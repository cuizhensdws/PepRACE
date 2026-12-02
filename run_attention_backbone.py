"""Train a convolution-free Transformer and evaluate on the existing MFBP split."""
import argparse
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from run_baselines import dump
from run_expanded_alignment_trial import data, read, sha
from run_jaccard_decoding import RESULTS, source
from run_labelset_prior import measure, train_priors
from run_learned_retrieval_trial import now, old
from run_seed_ensemble_trial import PREFIX, get_prob
from run_balanced_decoding import signed_gap
from train_readout_routing_cnn import VOCAB, collate, evaluate as infer


TASK = 'MFBP'
OUT = RESULTS / TASK / 'transformer_label_query_original_clean_seed42'
SEAL = OUT / 'validation_seal.json'
SCRIPT = RESULTS.parent / 'run_attention_backbone.py'
SEED = 42
WEIGHTS = (0., .15, .30, .50)


class AttentionBackbone(nn.Module):
    def __init__(self, labels, width=64):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB) + 1, width, padding_idx=0)
        self.register_buffer('frequency', torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width)))
        layer = nn.TransformerEncoderLayer(width, 4, 128, .15, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(labels, width) / math.sqrt(width))
        self.pool = nn.MultiheadAttention(width, 4, dropout=.15, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(.2), nn.Linear(width, 1))
        self.bias = nn.Parameter(torch.zeros(labels))

    def forward(self, tokens, lengths):
        indices = torch.arange(tokens.shape[1], device=tokens.device)
        mask = indices[None, :] >= lengths[:, None]
        angles = indices[:, None] * self.frequency
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        hidden = self.encoder(self.embedding(tokens) + position, src_key_padding_mask=mask)
        queries = self.queries[None].expand(len(tokens), -1, -1)
        pooled, _ = self.pool(queries, hidden, hidden, key_padding_mask=mask, need_weights=False)
        return self.head(pooled).squeeze(-1) + self.bias


def device_and_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def loader(seq, y, ids, shuffle=False):
    return DataLoader([(seq[i], y[i], i) for i in ids], batch_size=64, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(SEED))


def pack(ids, y, p):
    return {'ids': ids, 'y_true': y, 'y_prob': p}


def selection_key(row, reference):
    m = row['metrics']
    changes = {k: signed_gap(k, v, reference[k]) for k, v in m.items()}
    protected = changes['absolute_true'] >= 0 and changes['jaccard_sample'] >= 0 and min(changes.values()) >= -.002
    return protected, changes['f1_macro'], changes['jaccard_sample'], -row['weight']


def train():
    device = device_and_seed()
    seq, y, base, tr, vi, _ = data(TASK)
    priors, prior_inputs = train_priors()
    prior_seal = RESULTS / 'labelset_prior_validation_seal.json'
    rule = read(prior_seal)['selected']['rule']
    model = AttentionBackbone(y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=4)
    criterion = nn.BCEWithLogitsLoss()
    training = loader(seq, y, tr, shuffle=True)
    validation = loader(seq, y, vi)
    OUT.mkdir(exist_ok=True)
    dump(OUT / 'plan.json', {'source_sha256': sha(SCRIPT), 'prior_sha256': sha(prior_seal),
        'train_inputs': prior_inputs, 'seed': SEED, 'epochs_max': 45, 'patience': 10,
        'parameters': sum(p.numel() for p in model.parameters()), 'weights': WEIGHTS,
        'architecture': 'two Transformer layers, sinusoidal position, class-query attention pooling',
        'checkpoint_selection': 'standalone validation sample Jaccard after incumbent decoding',
        'test_protocol': 'report standalone, report blend only if selected on validation',
        'utc': now(), 'device': device})
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, 46):
        model.train()
        for x, lengths, target, _ in training:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device), lengths.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise ArithmeticError('nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        ids, actual, p = infer(model, validation, device)
        assert np.array_equal(ids, vi) and np.array_equal(actual, y[vi])
        metrics = measure(pack(ids, actual, p), rule, priors)
        score = metrics['jaccard_sample']
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), OUT / 'best.pt')
            np.savez_compressed(OUT / 'validation_predictions.npz', **pack(ids, actual, p))
        scheduler.step(score)
        history.append({'epoch': epoch, 'metrics': metrics, 'best_epoch': best_epoch})
        dump(OUT / 'history.json', history)
        if epoch == 1 or epoch % 5 == 0:
            print('epoch', epoch, 'validation Accuracy', round(score, 5), 'best', round(best, 5), flush=True)
        if epoch - best_epoch >= 10:
            break

    val_path = OUT / 'validation_predictions.npz'
    with np.load(val_path, allow_pickle=False) as z:
        transformer = z['y_prob']
    cnn, _, neighbors, _ = get_prob(TASK, base, PREFIX[TASK], y, tr, vi)
    mean = cnn.mean(axis=0)
    baseline, digest = source(TASK, 'validation')
    candidates = []
    for w in WEIGHTS:
        p = old((1 - w) * mean + w * transformer, y[tr], neighbors, TASK)
        if w == 0:
            np.testing.assert_array_equal(p, baseline['y_prob'])
        candidates.append({'weight': w, 'metrics': measure(pack(vi, y[vi], p), rule, priors)})
    selected = max(candidates, key=lambda row: selection_key(row, candidates[0]['metrics']))
    dump(SEAL, {'plan_sha256': sha(OUT / 'plan.json'), 'validation_input_sha256': digest,
                'checkpoint_sha256': sha(OUT / 'best.pt'), 'transformer_val_sha256': sha(val_path),
                'best_epoch': best_epoch, 'candidates': candidates, 'selected': selected})
    print('selected', selected, flush=True)


def evaluate():
    seal = read(SEAL)
    plan = read(OUT / 'plan.json')
    prior_seal = RESULTS / 'labelset_prior_validation_seal.json'
    assert seal['plan_sha256'] == sha(OUT / 'plan.json')
    assert plan['source_sha256'] == sha(SCRIPT) and plan['prior_sha256'] == sha(prior_seal)
    assert seal['checkpoint_sha256'] == sha(OUT / 'best.pt')
    device = device_and_seed()
    seq, y, base, tr, vi, te = data(TASK)
    priors, prior_inputs = train_priors()
    assert prior_inputs == plan['train_inputs']
    rule = read(prior_seal)['selected']['rule']
    model = AttentionBackbone(y.shape[1]).to(device)
    model.load_state_dict(torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True))
    val_path = OUT / 'validation_predictions.npz'
    assert sha(val_path) == seal['transformer_val_sha256']
    _, _, replay = infer(model, loader(seq, y, vi), device)
    with np.load(val_path, allow_pickle=False) as z:
        np.testing.assert_allclose(replay, z['y_prob'], rtol=1e-5, atol=1e-6)
    ids, actual, p = infer(model, loader(seq, y, te), device)
    np.testing.assert_array_equal(ids, te)
    np.testing.assert_array_equal(actual, y[te])
    standalone = pack(ids, actual, p)
    np.savez_compressed(OUT / 'test_predictions.npz', **standalone)
    existing = read(RESULTS / 'labelset_prior_comparison.json')
    result = {'seal_sha256': sha(SEAL), 'standalone': measure(standalone, rule, priors),
              'prior': existing['metrics'], 'pep2net': existing['pep2net'], 'selected': seal['selected']}
    w = seal['selected']['weight']
    if w:
        cnn_path = base / 'seed_ensemble_confirmation/test_predictions.npz'
        c_path = base / 'expanded_alignment_confirmation/test_candidates.npz'
        assert sha(cnn_path) == read(RESULTS / 'seed_ensemble_output_hashes.json')[TASK][cnn_path.name]
        assert sha(c_path) == read(RESULTS / 'expanded_alignment_output_hashes.json')[TASK][c_path.name]
        with np.load(cnn_path, allow_pickle=False) as saved, np.load(c_path, allow_pickle=False) as c:
            np.testing.assert_array_equal(saved['ids'], te)
            np.testing.assert_array_equal(c['ids'], te)
            np.testing.assert_array_equal(c['train_ids'], tr)
            blend = old((1-w) * saved['cnn_prob'].mean(axis=0) + w * p, y[tr], c, TASK)
        scores = pack(te, actual, blend)
        np.savez_compressed(OUT / 'blend_test_predictions.npz', **scores)
        result['blend'] = measure(scores, rule, priors)
    dump(OUT / 'test_metrics.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'evaluate'))
    args = parser.parse_args()
    train() if args.phase == 'train' else evaluate()
