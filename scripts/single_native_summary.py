"""Verify native-cohort likelihood archives and summarize paired errors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def count_digest(counts: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest()


def summarize(source: Path, predictions: Path) -> dict:
    result = {}
    for scenario in 'ABC':
        rows = []
        for seed in range(20261390, 20261393):
            with np.load(source / f'test_inputs_{scenario}_{seed}.npz', allow_pickle=False) as data:
                windows = data['windows'][:, :, :3]
                counts = np.rint((windows + 1) * 500).astype(np.int16)
                if not np.allclose(windows, 2 * counts / 1000 - 1, atol=1e-6):
                    raise ValueError(f'{scenario} {seed}: invalid measurement grid')
                ids = data['trajectory_id'].copy()
                truth = data['crossing'].copy()
                censored = data['censored'].copy()
            if np.any(censored) or len(np.unique(ids)) != len(ids):
                raise ValueError(f'{scenario} {seed}: censoring or duplicate IDs')
            with np.load(predictions / f'{scenario}_{seed}.npz', allow_pickle=False) as pred:
                if int(pred['cohort_seed']) != seed or not np.array_equal(pred['trajectory_id'], ids):
                    raise ValueError(f'{scenario} {seed}: seed or ID mismatch')
                if str(pred[f'counts_{scenario}_sha256']) != count_digest(counts):
                    raise ValueError(f'{scenario} {seed}: input count hash mismatch')
                row = {'seed': seed, 'n': len(ids)}
                for suffix, label in [('', 'primary'), ('_alt', 'independent_bank')]:
                    value = pred[f'likelihood_{scenario}{suffix}']
                    ess = pred[f'ess_{scenario}{suffix}']
                    if value.shape != truth.shape or ess.shape != truth.shape or not np.isfinite(value).all() or not np.isfinite(ess).all() or np.any(ess < 1 - 1e-10):
                        raise ValueError(f'{scenario} {seed}: invalid likelihood predictions')
                    row[label] = {'mae': float(np.mean(np.abs(value-truth))),
                                  'ess_median': float(np.median(ess)),
                                  'ess_min': float(np.min(ess))}
                rows.append(row)
        n_total = sum(r['n'] for r in rows)
        result[scenario] = {'cohorts': rows, 'n': n_total,
                            'primary_mae': sum(r['n']*r['primary']['mae'] for r in rows)/n_total,
                            'independent_bank_mae': sum(r['n']*r['independent_bank']['mae'] for r in rows)/n_total}
    return {'status': 'verified', 'source': str(source), 'cohorts': result,
            'banks': [20262031, 20262032], 'shots_per_axis_time': 1000,
            'note': 'Retrospective fixed-window evaluation. No models are retrained.'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('experiments/results/single_qubit_initial_window_20261213'))
    parser.add_argument('--predictions', type=Path, default=Path('experiments/results/single_likelihood_native_20261220'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.source, args.predictions)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    for scenario, row in result['cohorts'].items():
        print(scenario, row['n'], row['primary_mae'], row['independent_bank_mae'])


if __name__ == '__main__':
    main()
