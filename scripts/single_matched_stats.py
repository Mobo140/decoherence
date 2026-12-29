"""Paired, cohort-and-shape stratified analysis of matched single-qubit cases."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ('lstm_only', 'physics_feature', 'physics_lstm', 'slope', 'likelihood', 'likelihood_alt')
PRIMARY = ('interaction', 'B_likelihood_minus_feature', 'C_likelihood_minus_feature')


def metrics(truth, prediction):
    y = np.asarray(truth, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[0] != len(y) or not np.isfinite(p).all():
        raise ValueError('invalid predictions')
    e = p-y[:, None]
    total = np.sum((y-y.mean())**2)
    return dict(mae=float(np.mean(abs(e))), bias=float(np.mean(e)),
                c3=float(np.mean(3*np.maximum(e, 0)+np.maximum(-e, 0))),
                overestimate=float(np.mean(e>0)),
                r2=float(1-np.mean(np.sum(e**2, axis=0))/total) if total else None)


def analyze(cohorts, draws=30000, seed=20262041, batch=256):
    if not cohorts or draws < 1:
        raise ValueError('empty data or bootstrap')
    strata = []
    by_channel = {c: {a: [] for a in ARMS} for c in ('B', 'C')}
    seen = set()
    all_contrasts = []
    for cohort in cohorts:
        ids = np.asarray(cohort['id'])
        y = np.asarray(cohort['truth'], dtype=float)
        shape = np.asarray(cohort['shape'])
        tag = str(cohort['cohort'])
        if tag in seen or len(ids) != len(np.unique(ids)) or len(ids) != len(y) or len(shape) != len(y):
            raise ValueError('duplicate cohort or mismatched cases')
        seen.add(tag)
        if not len(y) or not np.isfinite(y).all() or not np.isin(shape, range(6)).all():
            raise ValueError('invalid truth or shape')
        errors = {}
        for c in ('B', 'C'):
            errors[c] = {}
            for arm in ARMS:
                pred = np.asarray(cohort[c][arm], dtype=float)
                if arm in ('lstm_only', 'physics_feature', 'physics_lstm') and pred.shape != (len(y), 3):
                    raise ValueError('three neural fits required')
                if arm in ('slope', 'likelihood', 'likelihood_alt') and pred.shape != (len(y),):
                    raise ValueError('one deterministic prediction per case required')
                by_channel[c][arm].append(metrics(y, pred))
                errors[c][arm] = np.mean(abs(pred-y[:,None]), axis=1) if pred.ndim == 2 else abs(pred-y)
        contrasts = {
            'interaction': (errors['B']['physics_feature']-errors['B']['lstm_only'])-(errors['C']['physics_feature']-errors['C']['lstm_only']),
            **{f'{c}_likelihood_minus_feature': errors[c]['likelihood']-errors[c]['physics_feature'] for c in ('B','C')},
        }
        for c in ('B','C'):
            for a,b in [('physics_feature','lstm_only'),('physics_lstm','physics_feature'),('likelihood','slope'),('likelihood','lstm_only'),('likelihood','physics_lstm'),('likelihood_alt','likelihood')]:
                contrasts[f'{c}_{a}_minus_{b}'] = errors[c][a]-errors[c][b]
        for a in ARMS:
            contrasts[f'B_minus_C_{a}'] = errors['B'][a]-errors['C'][a]
        all_contrasts.append(contrasts)
        for sh in np.unique(shape):
            strata.append((len(y), np.flatnonzero(shape==sh), contrasts))
    names = list(all_contrasts[0])
    if any(list(c) != names for c in all_contrasts):
        raise ValueError('inconsistent contrasts')
    n = sum(len(c['truth']) for c in cohorts)
    observed = np.array([sum(np.sum(c[name]) for c in all_contrasts)/n for name in names])
    rng = np.random.default_rng(seed)
    samples = np.zeros((draws, len(names)))
    for _, indices, contrasts in strata:
        data = np.column_stack([contrasts[name][indices] for name in names])
        for start in range(0, draws, batch):
            size = min(batch, draws-start)
            sample = rng.integers(0, len(indices), size=(size, len(indices)))
            samples[start:start+size] += data[sample].sum(axis=1)/n
    result = {}
    for j,name in enumerate(names):
        intervals = {'estimate': float(observed[j]), 'ci95': np.quantile(samples[:,j],[.025,.975]).tolist()}
        if name in PRIMARY:
            intervals['ci_bonferroni_98_333'] = np.quantile(samples[:,j],[.05/6,1-.05/6]).tolist()
        result[name] = intervals
    summary = {}
    for channel, arms in by_channel.items():
        summary[channel] = {}
        for arm, rows in arms.items():
            values = np.array([r['mae'] for r in rows])
            summary[channel][arm] = {'cohorts': rows, 'mae': float(values.mean()), 'mae_sd': float(values.std(ddof=1)) if len(values)>1 else None}
    return {'cohorts': len(cohorts), 'cases': n, 'draws': draws, 'seed': seed,
            'metrics': summary, 'contrasts': result}


def load_cohort(root, seed):
    root = Path(root)
    with np.load(root / f'test_{seed}.npz', allow_pickle=False) as z:
        ids, truth, shape = z['trajectory_id'].copy(), z['crossing'].copy(), z['shape_index'].copy()
        hashes = {
            c: hashlib.sha256(np.ascontiguousarray(z[f'counts_{c}']).tobytes()).hexdigest()
            for c in ('B', 'C')
        }
        if z['censored'].any() or len(ids) != 200 or np.any(z['times'] != 2):
            raise ValueError('invalid cohort, schedule or censoring')
    result = {'cohort': seed, 'id': ids, 'truth': truth, 'shape': shape}
    for c in ('B', 'C'):
        with np.load(root / f'predictions_{c}_{seed}.npz', allow_pickle=False) as z:
            if not np.array_equal(ids, z['trajectory_id']) or not np.array_equal(truth, z['crossing']):
                raise ValueError('prediction IDs or labels differ')
            result[c] = {a: z[a].copy() for a in ('lstm_only','physics_feature','physics_lstm')}
            result[c]['slope'] = z['physics'].copy()
    with np.load(root / f'likelihood_{seed}.npz', allow_pickle=False) as z:
        if not np.array_equal(ids, z['trajectory_id']):
            raise ValueError('likelihood IDs differ')
        if int(z['cohort_seed']) != seed:
            raise ValueError('likelihood cohort seed differs')
        for c in ('B', 'C'):
            if str(z[f'counts_{c}_sha256']) != hashes[c]:
                raise ValueError(f'likelihood {c} counts digest differs')
            result[c]['likelihood'] = z[f'likelihood_{c}'].copy()
            result[c]['likelihood_alt'] = z[f'likelihood_{c}_alt'].copy()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('duplicate cohort seed')
    cohorts = [load_cohort(args.root, seed) for seed in args.seeds]
    with args.output.open('x') as out:
        json.dump(analyze(cohorts), out, indent=2, allow_nan=False)
        out.write('\n')

if __name__ == '__main__':
    main()
