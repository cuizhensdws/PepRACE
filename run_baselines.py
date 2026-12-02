"""Reproducible sequence-label audit and composition baselines (no safety claims)."""
import argparse
import csv
import hashlib
import io
import json
import pickle
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from rapidfuzz.distance import Levenshtein
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, jaccard_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
AA = 'ACDEFGHIKLMNPQRSTVWY'
PEP2NET_BENCHMARK = Path('vendor/pep2net/data/peptide.csv')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


class NumpyDataOnly(pickle.Unpickler):
    """Whitelist only constructors needed by the upstream numeric label dictionary."""
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
                   ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
                   ('numpy._core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
                   ('numpy.core.multiarray', 'scalar'): np._core.multiarray.scalar,
                   ('numpy._core.multiarray', 'scalar'): np._core.multiarray.scalar}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported global: {module}.{name}')
        return allowed[module, name]


def upstream_dictionary(path):
    with path.open('rb') as f:
        version = np.lib.format.read_magic(f)
        if version != (1, 0):
            raise ValueError(f'Unexpected npy version {version}')
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != () or not dtype.hasobject:
            raise ValueError('Expected scalar object dictionary')
        result = NumpyDataOnly(f).load().item()
    if not isinstance(result, dict):
        raise ValueError('Expected dictionary')
    for seq, label in result.items():
        if not isinstance(seq, str) or not isinstance(label, np.ndarray):
            raise ValueError('Invalid record')
        if label.ndim != 1 or not np.isin(label, [0, 1]).all():
            raise ValueError('Invalid label vector')
    return result


def load_dataset(name):
    if name == 'pep2net':
        path = ROOT / PEP2NET_BENCHMARK
        rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
        labels = [k for k in rows[0] if k != 'sequence']
        records = [(r['sequence'], np.array([int(r[k]) for k in labels]), 'unsplit') for r in rows]
    else:
        labels = (['ACP', 'ADP', 'AHP', 'AIP', 'AMP'] if name == 'MFBP' else
                  ['AAP','ABP','ACP','ACVP','ADP','AEP','AFP','AHIVP','AHP','AIP',
                   'AMRSAP','APP','ATP','AVP','BBP','BIP','CPP','DPPIP','QSP','SBP','THP'])
        records = []
        for split in ['train', 'test']:
            path = ROOT / 'vendor/imfp/data' / name / f'{split}_data.npy'
            for seq, y in upstream_dictionary(path).items():
                if len(y) != len(labels):
                    raise ValueError('Label dimension mismatch')
                records.append((seq, y, split))
    groups = {}
    excluded = []
    for seq, y, split in records:
        seq = seq.strip().upper()
        if not seq or set(seq) - set(AA):
            excluded.append({'sequence':seq, 'source_split':split, 'invalid_symbols':sorted(set(seq)-set(AA))})
            continue
        if seq in groups:
            if not np.array_equal(groups[seq][0], y):
                raise ValueError(f'Conflicting labels: {seq}')
            groups[seq][1].add(split)
        else:
            groups[seq] = (y, {split})
    seqs = sorted(groups)
    y = np.stack([groups[s][0] for s in seqs])
    origin = [groups[s][1] for s in seqs]
    audit = {'raw_rows': len(records), 'excluded_noncanonical_records':excluded, 'unique_sequences': len(seqs), 'labels': labels,
             'positive_counts': dict(zip(labels, y.sum(0).tolist())),
             'all_zero': int((y.sum(1) == 0).sum()),
             'exact_train_test_overlap': sum({'train', 'test'} <= g for g in origin),
             'length_range': [min(map(len, seqs)), max(map(len, seqs))]}
    return seqs, y, labels, origin, audit


def features(seqs):
    """AAC(20), DPC(400), length, charged/aromatic/hydrophobic fractions."""
    index = {a: i for i, a in enumerate(AA)}
    x = np.zeros((len(seqs), 426), dtype=np.float64)
    for i, s in enumerate(seqs):
        for a in s:
            x[i, index[a]] += 1 / len(s)
        for a, b in zip(s, s[1:]):
            x[i, 20 + 20 * index[a] + index[b]] += 1 / max(1, len(s)-1)
        x[i, 420:] = [len(s), sum(a in 'KR' for a in s)/len(s),
                      sum(a in 'DE' for a in s)/len(s), sum(a in 'FWY' for a in s)/len(s),
                      sum(a in 'AVILMFWY' for a in s)/len(s),
                      (s.count('K')+s.count('R')-s.count('D')-s.count('E'))/len(s)]
    return x


def clusters(seqs, threshold=0.9):
    """Connected components under global normalized edit similarity, NOT CD-HIT identity."""
    parent = list(range(len(seqs)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    for i, a in enumerate(seqs):
        for j in range(i):
            b = seqs[j]
            if min(len(a), len(b)) / max(len(a), len(b)) + 1e-12 < threshold:
                continue
            sim = Levenshtein.normalized_similarity(a, b)
            if sim + 1e-12 >= threshold:
                parent[find(i)] = find(j)
                edges.append((i, j, sim))
    return np.array([find(i) for i in range(len(seqs))]), edges


def stratified(indices, y, fraction):
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
    a, b = next(splitter.split(np.zeros((len(indices), 1)), y[indices]))
    return indices[a], indices[b]


def partitions(protocol, y, origins, group):
    idx = np.arange(len(y))
    if protocol == 'original_clean':
        # Exclude overlapping sequences from BOTH sides, preserve the remaining official test.
        tr = np.array([i for i, o in enumerate(origins) if o == {'train'}])
        te = np.array([i for i, o in enumerate(origins) if o == {'test'}])
        tr, va = stratified(tr, y, 0.125)
    elif protocol == 'random':
        trva, te = stratified(idx, y, 0.2)
        tr, va = stratified(trva, y, 0.125)
    else:
        gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        trva, te = next(gs.split(idx, y, group))
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=43).split(
            trva, y[trva], group[trva]))
        tr, va = trva[a], trva[b]
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    if protocol == 'edit90_group':
        assert not (set(group[tr])&set(group[te]) or set(group[va])&set(group[te]) or set(group[tr])&set(group[va]))
    return tr, va, te


def metrics(y, p, thresholds, labels):
    pred = p >= thresholds
    result = []
    for k, label in enumerate(labels):
        valid = len(np.unique(y[:, k])) == 2
        result.append({'label': label, 'n_positive': int(y[:, k].sum()),
                       'prevalence': float(y[:, k].mean()),
                       'average_precision': float(average_precision_score(y[:, k], p[:, k])) if valid else None,
                       'roc_auc': float(roc_auc_score(y[:, k], p[:, k])) if valid else None,
                       'f1': float(f1_score(y[:, k], pred[:, k], zero_division=0)) if valid else None,
                       'mcc': float(matthews_corrcoef(y[:, k], pred[:, k])) if valid else None,
                       'threshold': float(thresholds[k])})
    valid = [r for r in result if r['average_precision'] is not None]
    return {'macro_average_precision': float(np.mean([r['average_precision'] for r in valid])) if valid else None,
            'n_evaluable_labels': len(valid), 'micro_f1': float(f1_score(y, pred, average='micro', zero_division=0)),
            'sample_jaccard': float(jaccard_score(y, pred, average='samples', zero_division=0)),
            'exact_match': float(np.all(y == pred, axis=1).mean()), 'per_label': result}


def run(name, protocols_override=None, feature_kind='composition'):
    seqs, y, labels, origins, audit = load_dataset(name)
    out = ROOT / 'results' / name
    out.mkdir(parents=True, exist_ok=True)
    print(name, 'audit', audit, flush=True)
    cache = out/'edit90_clusters.npz'
    seq_hash = hashlib.sha256('\n'.join(seqs).encode()).hexdigest()
    if cache.exists():
        cached = np.load(cache, allow_pickle=False)
        if str(cached['seq_hash']) != seq_hash:
            raise ValueError('Cluster cache sequence order mismatch')
        group, edges = cached['group'], cached['edges'].tolist()
        edges = [(int(i),int(j),float(s)) for i,j,s in edges]
    else:
        group, edges = clusters(seqs)
        np.savez_compressed(cache, seq_hash=seq_hash, group=group, edges=np.asarray(edges).reshape(-1,3))
    audit['edit90_components'] = len(set(group))
    audit['edit90_edges'] = len(edges)
    audit['largest_component'] = max(Counter(group).values())
    dump(out/'audit.json', audit)
    with (out/'deduplicated.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['id', 'sequence', 'edit90_component', *labels])
        w.writerows([i, s, int(group[i]), *y[i].tolist()] for i, s in enumerate(seqs))
    if feature_kind == 'composition':
        x = features(seqs)
    else:
        cached = np.load(ROOT/'features'/f'{name}_esm35m.npz', allow_pickle=False)
        if not np.array_equal(cached['sequences'],seqs):
            raise ValueError('Embedding sequence order mismatch')
        x = cached['embeddings']
    model_name = 'AAC_DPC_LogReg' if feature_kind=='composition' else 'frozen_ESM35M_LogReg'
    suffix = '' if feature_kind=='composition' else '_esm35m'
    protocols = protocols_override or (['random', 'edit90_group'] if name == 'pep2net' else ['original_clean'])
    for protocol in protocols:
        tr, va, te = partitions(protocol, y, origins, group)
        membership = {int(i): split for split, ids in [('train',tr),('validation',va),('test',te)] for i in ids}
        crossing = sum(membership.get(i) != membership.get(j) for i,j,_ in edges if i in membership and j in membership)
        split_file = out/f'{protocol}_split.json'
        if split_file.exists():
            existing = json.loads(split_file.read_text(encoding='utf8'))
            assert existing['train']==tr.tolist() and existing['validation']==va.tolist() and existing['test']==te.tolist()
        dump(split_file, {'seed':42, 'sequence_order_sha256':seq_hash, 'train':tr.tolist(), 'validation':va.tolist(), 'test':te.tolist(),
             'positive_counts': {s:y[ids].sum(0).tolist() for s,ids in [('train',tr),('validation',va),('test',te)]},
             'cross_partition_edit90_edges':crossing})
        pv = np.zeros((len(va), len(labels))); pt = np.zeros((len(te), len(labels)))
        thresholds = np.full(len(labels), 0.5); selected = []
        for k in range(len(labels)):
            if len(np.unique(y[tr,k])) < 2:
                pv[:,k] = pt[:,k] = y[tr,k].mean(); selected.append(None); continue
            best = None
            for c in [0.01, 0.1, 1.0]:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight='balanced', max_iter=2000, random_state=42))
                model.fit(x[tr], y[tr,k]); prob = model.predict_proba(x[va])[:,1]
                score = average_precision_score(y[va,k], prob) if len(np.unique(y[va,k]))==2 else 0
                if best is None or score > best[0]:
                    best = score, c, model, prob
            _, c, model, pv[:,k] = best
            pt[:,k] = model.predict_proba(x[te])[:,1]
            selected.append(c)
            if len(np.unique(y[va,k])) == 2:
                grid = np.arange(0.05, 0.96, 0.05)
                thresholds[k] = max(grid, key=lambda t: matthews_corrcoef(y[va,k], pv[:,k]>=t))
        report = {'dataset':name, 'protocol':protocol, 'model':model_name,
                  'label_semantics':'0 treated as benchmark negative; not experimentally verified inactivity',
                  'sizes':[len(tr),len(va),len(te)], 'selected_C':selected,
                  'fixed_threshold':metrics(y[te],pt,np.full(len(labels),0.5),labels),
                  'validation_threshold':metrics(y[te],pt,thresholds,labels)}
        dump(out/f'{protocol}{suffix}_metrics.json', report)
        np.savez_compressed(out/f'{protocol}{suffix}_predictions.npz', ids=te, y_true=y[te], y_prob=pt, thresholds=thresholds)
        print(name, protocol, 'macro AP', report['fixed_threshold']['macro_average_precision'], 'micro F1',report['fixed_threshold']['micro_f1'], flush=True)
    manifest = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT/'vendor').rglob('*') if p.is_file()}
    if name == 'pep2net':
        manifest[PEP2NET_BENCHMARK.as_posix()] = hashlib.sha256(
            (ROOT/PEP2NET_BENCHMARK).read_bytes()).hexdigest()
    dump(ROOT/'results/environment.json', {'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__, 'hashes':manifest})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--datasets', nargs='+', default=['MFBP','MFTP'])
    parser.add_argument('--protocols',nargs='+',choices=['original_clean','random','edit90_group'])
    parser.add_argument('--features',choices=['composition','esm35m'],default='composition')
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset,args.protocols,args.features)
