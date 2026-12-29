"""Paired distribution-shift comparisons for the one-qubit forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ('nominal', 'slow', 'fast', 'constant', 'jump')
SEEDS = (20262101, 20262102, 20262103)
CHANNELS = ('B', 'C')


def load_case(root, mode, seed):
    root = Path(root)
    source = root / f'{mode}_{seed}.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source, allow_pickle=False) as z:
        truth, shape, ids = (z[k].copy() for k in ('truth', 'shape', 'id'))
        predictions = {c: z[c].copy() for c in CHANNELS}
    if truth.shape != (120,) or shape.shape != (120,) or ids.shape != (120,):
        raise ValueError('invalid case sizes')
    if len(np.unique(ids)) != 120 or not np.isfinite(truth).all() or not np.isin(shape, range(6)).all():
        raise ValueError('invalid IDs, truth or shape')
    result = {'mode': mode, 'seed': seed, 'truth': truth, 'shape': shape}
    with np.load(root / f'll_{mode}_{seed}.npz', allow_pickle=False) as ll:
        if str(ll['input_sha256']) != digest or not np.array_equal(ll['id'], ids):
            raise ValueError('likelihood source hash or IDs mismatch')
        for c in CHANNELS:
            if predictions[c].shape != (120, 3):
                raise ValueError('expected three BiLSTM initializations')
            result[c] = {'bilstm': predictions[c]}
            for key, name in ((c, 'matched'), (f'alt_{c}', 'alternate'), (f'corrected_{c}', 'changed_prior')):
                value = ll[key].copy()
                if value.shape != (120,):
                    raise ValueError('expected one likelihood prediction per case')
                result[c][name] = value
            if not all(np.isfinite(v).all() for v in result[c].values()):
                raise ValueError('nonfinite prediction')
    return result


def scores(y, p):
    e = p-y[:, None] if p.ndim == 2 else p-y
    return {'mae': float(np.abs(e).mean()), 'bias': float(e.mean())}


def analyze(cases, draws=30000, seed=20262120, batch=256):
    mapping = {(case['mode'], case['seed']): case for case in cases}
    if len(mapping) != len(cases) or set(mapping) != {(m, s) for m in MODES for s in SEEDS}:
        raise ValueError('missing or duplicated mode/cohort')
    if draws < 1:
        raise ValueError('empty bootstrap')
    summary, comparisons, details = {}, {}, {}
    rng = np.random.default_rng(seed)
    for mode in MODES:
        rows = [mapping[(mode, s)] for s in SEEDS]
        summary[mode] = {}
        for c in CHANNELS:
            summary[mode][c] = {}
            for method in ('bilstm', 'matched', 'alternate', 'changed_prior'):
                per_cohort = [scores(r['truth'], r[c][method]) for r in rows]
                summary[mode][c][method] = {
                    'mae': float(np.mean([x['mae'] for x in per_cohort])),
                    'bias': float(np.mean([x['bias'] for x in per_cohort])),
                    'cohorts': per_cohort,
                }
            targets = ('matched', 'changed_prior') if mode == 'nominal' else ('matched',)
            for target in targets:
                name = f'{mode}_{c}_bilstm_minus_{target}'
                diffs = []
                boot = np.zeros(draws)
                for r in rows:
                    y = r['truth']
                    delta = np.abs(r[c]['bilstm']-y[:, None]).mean(axis=1)-np.abs(r[c][target]-y)
                    diffs.append(float(delta.mean()))
                    for form in np.unique(r['shape']):
                        vals = delta[r['shape'] == form]
                        for start in range(0, draws, batch):
                            count = min(batch, draws-start)
                            indices = rng.integers(0, len(vals), size=(count, len(vals)))
                            boot[start:start+count] += vals[indices].sum(axis=1)/360
                comparisons[name] = {
                    'estimate': float(np.mean(diffs)), 'cohort_deltas': diffs,
                    'ci95': np.quantile(boot, [.025, .975]).tolist(),
                    'ci_bonferroni_99_5833': np.quantile(boot, [.05/24, 1-.05/24]).tolist(),
                }
        if mode == 'nominal':
            for shape in range(6):
                details[str(shape)] = {}
                for c in CHANNELS:
                    details[str(shape)][c] = {}
                    for method in ('bilstm', 'matched', 'alternate', 'changed_prior'):
                        errors = []
                        for r in rows:
                            mask = r['shape'] == shape
                            p, y = r[c][method][mask], r['truth'][mask]
                            e = p-y[:, None] if p.ndim == 2 else p-y
                            errors.extend(np.abs(e).mean(axis=1) if e.ndim == 2 else np.abs(e))
                        if not errors:
                            raise ValueError('nominal shape missing')
                        details[str(shape)][c][method] = {'n': len(errors), 'mae': float(np.mean(errors))}
    return {'draws': draws, 'bootstrap_seed': seed, 'family_size': 12,
            'scores': summary, 'primary': comparisons, 'nominal_by_shape': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = [load_case(args.root, mode, seed) for mode in MODES for seed in SEEDS]
    with args.output.open('x') as out:
        json.dump(analyze(cases), out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
