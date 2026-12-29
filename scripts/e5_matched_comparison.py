"""Recompute E5 with explicit trajectory identity and paired uncertainty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.paper1 import e5_inverse_baseline as e5
from src import reproducibility, studies
from src.evaluation import backtest, stats
from src.persistence.json_io import write_json

ROOT = Path('experiments/results/e5_matched_comparison_20261213')
SEEDS = (42, 43, 44)
FILES = ('experiments/paper1/e5_inverse_baseline.py', __file__,
         'src/data/windows.py', 'src/models/lstm.py', 'src/training/loop.py',
         'src/simulation/simulator.py')


def initialize(root):
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / 'protocol.json', dict(
        seeds=SEEDS, n_per=800, epochs=100, recon_epochs=80, fractions=e5.FRACTIONS,
        split=[.7, .1, .2], bootstrap=2000,
        observation='Exact ensemble observables: a numerical control, not a finite-shot benchmark.',
        comparison='Physics BiLSTM with time supervision versus MLP with true rate-coefficient supervision; both know t_obs.',
        pilot='20 separate trajectories, seed+100000; window duration fixed without development/test labels.',
        association='Every window uses its explicit source trajectory ID; never row modulo count.',
        output_bound='Both methods: [t_obs,max(t_obs,maximum training T2)].',
        fallback='Inverse solver failure: median training-window label; failures counted, no rows dropped.',
        limitations='Different architectures and objectives; no conclusion about all inverse methods or external-paper reproduction.',
        implementation_sha256={f: studies.digest(f) for f in FILES},
        environment=reproducibility.environment_info()))


def read(root):
    p = json.loads((root / 'protocol.json').read_text())
    for path, digest in p['implementation_sha256'].items():
        if studies.digest(path) != digest:
            raise ValueError(f'Implementation changed after protocol freeze: {path}')
    return p


def run(root, seed):
    p = read(root)
    out = root / str(seed)
    out.mkdir(exist_ok=False)
    def save(method, fraction, ds, predicted, failures):
        idx = backtest.test_indices(ds)
        np.savez_compressed(out / f'{fraction:.2f}_{method}.npz',
            actual=ds.t_decoh_abs[idx], predicted=predicted,
            trajectory_id=ds.trajectory_id[idx], t_obs=ds.t_obs[idx],
            train_trajectories=len(np.unique(ds.trajectory_id[ds.train_idx])),
            test_trajectories=len(np.unique(ds.trajectory_id[idx])), failures=failures)
    rows = e5.run(seed=seed, n_per=p['n_per'], n_epochs=p['epochs'],
                  recon_epochs=p['recon_epochs'], on_prediction=save)
    paired = []
    for f in p['fractions']:
        direct = np.load(out / f'{f:.2f}_direct_physics_lstm.npz')
        inverse = np.load(out / f'{f:.2f}_inverse_gamma_reconstruct.npz')
        for k in ('actual', 'trajectory_id', 't_obs'):
            np.testing.assert_array_equal(direct[k], inverse[k])
        delta = np.abs(direct['predicted'] - direct['actual']) - np.abs(inverse['predicted'] - inverse['actual'])
        resamples = stats.group_resample_indices(direct['trajectory_id'], p['bootstrap'], np.random.default_rng(seed))
        paired.append(dict(fraction=f, delta_mae_direct_minus_inverse=float(delta.mean()),
            ci95=stats.percentile_interval(np.array([delta[i].mean() for i in resamples])),
            n_test_trajectories=int(direct['test_trajectories']), n_test_windows=len(delta),
            inverse_fallbacks=int(inverse['failures'])))
    # AUROC does not exist for the inverse model; strict JSON uses null.
    rows = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
             for k, v in row.items()} for row in rows]
    write_json(out / 'results.json', dict(seed=seed, rows=rows, paired=paired))


def summarize(root):
    p = read(root)
    results = [json.loads((root / str(s) / 'results.json').read_text()) for s in p['seeds']]
    summary = []
    for f in p['fractions']:
        arms = {}
        for method in ('direct_physics_lstm', 'inverse_gamma_reconstruct'):
            rows = [r for result in results for r in result['rows']
                    if r['method'] == method and r['window_fraction'] == f]
            arms[method] = {m:dict(zip(('mean', 'sample_sd'), stats.mean_std([r[m] for r in rows])))
                            for m in ('mae', 'rmse', 'r2')}
        summary.append(dict(fraction=f, arms=arms,
            paired=[dict(seed=r['seed'], **next(x for x in r['paired'] if x['fraction']==f)) for r in results]))
    write_json(root / 'summary.json', dict(results=summary,
        uncertainty='SD across 3 independent physical/training seeds; paired 95% trajectory bootstrap conditional on fitted models, 2000 resamples, no multiplicity correction.'))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('init', 'run', 'summarize'))
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'init': initialize(args.out)
    elif args.stage == 'run': run(args.out, args.seed)
    else: summarize(args.out)


if __name__ == '__main__': main()
