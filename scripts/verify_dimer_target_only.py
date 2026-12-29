#!/usr/bin/env python3
"""Audit target-only dimer evidence, including a small count-only fit replay.

Archive hashes, seeded physical cases, nested budgets and all summaries are
checked. Only a fixed small subset of expensive nonlinear fits is repeated;
the report records their indices. The manifests are not digital signatures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from scripts.check_dimer_observability import generator, joint
from scripts.verify_joint_budget import archive, check_cases, close, compare_tree, counts, file_in, require, sha
from scripts.verify_shared_budget import paired_block_bootstrap, source_status
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_recalibrated import predict as calibrated_predict
from src.evaluation.dimer_target_only import cells, predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (153401,), 'final': (153411, 153412, 153413)}
PER_BIN = {'pilot': 4, 'final': 48}
METHODS = ('R20', 'T20', 'T9', 'R160', 'Known')
CONTRASTS = (('T20_minus_R20', 1, 0), ('T9_minus_R20', 2, 0),
             ('T9_minus_T20', 2, 1), ('R20_minus_R160', 0, 3))


def expected_cells():
    x, y, z = np.eye(3)
    u, v = (x+y)/np.sqrt(2), (-x+y)/np.sqrt(2)
    w = (u+z)/np.sqrt(2)
    axes = dict(X=x, Y=y, Z=z, U=u, V=v, W=w)
    short = (('XY', 0), ('YZ', 0), ('WV', 0), ('YZ', .5), ('ZX', .5),
             ('UV', 1), ('VZ', 1), ('XY', 1.5), ('ZX', 1.5))
    initial = ('XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV')
    long = tuple((name, t) for t in (0., 20.) for name in initial)
    return {name: [(axes[p[0]], axes[p[1]], t) for p, t in layout]
            for name, layout in (('short', short), ('two_time', long))}


def verify_orientations():
    for name, expected in expected_cells().items():
        actual = cells(name)
        require(len(expected) == len(actual), name+' cell count')
        for (a, b, t), (x, y, z) in zip(actual, expected):
            close(a, x, name+' first axis', atol=1e-14, rtol=0)
            close(b, y, name+' second axis', atol=1e-14, rtol=0)
            require(t == z and abs(np.dot(a, b)) < 1e-12, name+' axis/time')


def verify_dense(data):
    layouts = expected_cells()
    count = len(data['J'])
    for i in sorted(set((0, count//2, count-1))):
        rho = data['states'][i]
        j, k = float(data['J'][i]), float(data['k'][i])
        dissipator, hamiltonian = generator(j, k)
        for name, layout in layouts.items():
            dense = []
            cache = {t: expm((dissipator+hamiltonian)*t) for _, _, t in layout}
            for a, b, t in layout:
                evolved = (cache[t] @ rho.reshape(16, order='F')).reshape(4, 4, order='F')
                dense.append(joint(evolved, a, b))
            model = probabilities(name, rho[None], j, k)[0]
            close(model, dense, name+' dense probabilities', atol=1e-11, rtol=0)
        energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
        initial = coherence_coordinates(energy)
        target = 2*np.sum(np.abs(initial[:6]+1j*initial[6:]))/np.e
        perturb = rho - ENERGY_BASIS @ np.diag(np.diag(energy)) @ ENERGY_BASIS.conj().T
        def dense_coherence(t):
            evolved = (expm((dissipator+hamiltonian)*t) @ perturb.reshape(16, order='F')).reshape(4, 4, order='F')
            coord = coherence_coordinates(ENERGY_BASIS.conj().T @ evolved @ ENERGY_BASIS)
            return 2*np.sum(np.abs(coord[:6]+1j*coord[6:]))-target
        rate = dimer_rates(j, .1, .2, k)
        root = brentq(dense_coherence, 0, 2/rate.singlet_triplet, xtol=1e-9)
        close(data['truth'][i], root, 'dense threshold', atol=1e-7, rtol=1e-10)
        z = np.array([0., 0., 1.])
        for delay in (20., 160.):
            laws = reference_probabilities(j, k, delay)
            for index, t, state_index in ((0, .5, 1), (1, delay, 0)):
                state = np.zeros((4, 4), dtype=complex)
                state[state_index, state_index] = 1
                evolved = (expm((dissipator+hamiltonian)*t) @ state.reshape(16, order='F')).reshape(4, 4, order='F')
                close(laws[index], joint(evolved, z, z), 'dense reference law', atol=1e-11, rtol=0)


def verify_budgets(data):
    n = len(data['J'])
    for key, shape, shots in (
        ('counts_R20', (n, 7, 4), 3600),
        ('counts_T20', (n, 14, 4), [4127]*7+[4873]*7),
        ('counts_T9', (n, 9, 4), 7000),
        ('counts_R160', (n, 7, 4), 5400),
        ('counts_Known', (n, 7, 4), 9000),
        ('references_R20', (n, 2, 4), [3780, 34020]),
        ('references_R160', (n, 2, 4), [2520, 22680]),
    ):
        counts(data[key], shape, shots, key)
    r20, t20, r160, known = (data['counts_'+name] for name in ('R20', 'T20', 'R160', 'Known'))
    require(np.all(r20 <= t20[:, :7]) and np.all(t20[:, :7] <= r160)
            and np.all(r160 <= known), 'target counts are not nested')
    short_common = data['counts_T9'][:, :2]
    require(np.all(r160[:, [0, 2]] <= short_common)
            and np.all(short_common <= known[:, [0, 2]]), 'T9 initial counts not nested')
    require(np.all(data['references_R160'][:, 0] <= data['references_R20'][:, 0]),
            'short reference counts not nested')
    require(7*3600+3780+34020 == 63000 and 7*(4127+4873) == 63000
            and 9*7000 == 63000 and 7*5400+2520+22680 == 63000
            and 7*9000 == 63000, 'incorrect total budget')


def verify_forecasts(data, *, fit_indices):
    n = len(data['J'])
    for key in ('predictions', 'J_hat', 'k_hat', 'fallback', 'loss', 'converged'):
        require(data[key].shape == (n, 5), key+' shape')
    require(data['fallback'].dtype == data['converged'].dtype == np.bool_, 'flag dtype')
    for key in ('predictions', 'J_hat', 'k_hat'):
        require(np.all(np.isfinite(data[key])), key+' nonfinite')
    require(np.all(np.isnan(data['loss'][:, [0, 3, 4]])) and
            np.all(np.isfinite(data['loss'][:, [1, 2]])) and
            np.all(data['loss'][:, [1, 2]] >= 0), 'invalid loss or sentinel')
    require(np.all(data['converged'][:, [0, 3, 4]]), 'non-iterative convergence flag')
    require(np.all(data['predictions'] > 0), 'invalid forecast')
    require(np.all((data['J_hat'] >= .4) & (data['J_hat'] <= 1.2))
            and np.all((data['k_hat'] >= 0) & (data['k_hat'] <= 1)), 'generator estimate out of range')
    for column, name, delay in ((0, 'R20', 20), (3, 'R160', 160)):
        estimate = infer_generator(data['references_'+name], delay)
        close(data['J_hat'][:, column], estimate.J, name+' J', atol=1e-12)
        close(data['k_hat'][:, column], estimate.k, name+' k', atol=1e-12)
        fitted = calibrated_predict('seven', data['counts_'+name], estimate.J, estimate.k)
        close(data['predictions'][:, column], fitted.time, name+' forecast')
        require(np.array_equal(data['fallback'][:, column], fitted.fallback), name+' fallback')
    close(data['J_hat'][:, 4], data['J'], 'known J', atol=0, rtol=0)
    close(data['k_hat'][:, 4], data['k'], 'known k', atol=0, rtol=0)
    known = calibrated_predict('seven', data['counts_Known'], data['J'], data['k'])
    close(data['predictions'][:, 4], known.time, 'known forecast')
    require(np.array_equal(data['fallback'][:, 4], known.fallback), 'known fallback')
    for column, label, name in ((1, 'T20', 'two_time'), (2, 'T9', 'short')):
        for i in fit_indices:
            fit = predict(name, data['counts_'+label][i:i+1])
            for field, value in (('predictions', fit.time[0]), ('J_hat', fit.J[0]),
                                 ('k_hat', fit.k[0]), ('loss', fit.loss[0])):
                close(data[field][i, column], value, label+' fit '+field, atol=1e-8, rtol=1e-9)
            require(data['fallback'][i, column] == fit.fallback[0] and
                    data['converged'][i, column] == fit.converged[0], label+' fit flags')


def verify_summary(rows, summary):
    groups, per_seed = [], {}
    for seed, data in rows.items():
        error = data['predictions']-data['truth'][:, None]
        loss = np.abs(error)
        stats = {}
        for i, method in enumerate(METHODS):
            stats[method] = {
                'mae': float(loss[:, i].mean()), 'bias': float(error[:, i].mean()),
                'p90': float(np.quantile(loss[:, i], .9)),
                'fallbacks': int(data['fallback'][:, i].sum()),
                'J_boundary': int(np.sum((data['J_hat'][:, i] <= .4+1e-8)
                                         | (data['J_hat'][:, i] >= 1.2-1e-8))),
                'k_boundary': int(np.sum((data['k_hat'][:, i] <= 1e-8)
                                         | (data['k_hat'][:, i] >= 1-1e-8))),
                'nonconverged': int((~data['converged'][:, i]).sum())}
        compare_tree(stats, summary['per_seed'][str(seed)], 'per-seed metrics')
        per_seed[seed] = stats
        for j in range(3):
            for k in range(3):
                mask = (data['strata'][:, 0] == j) & (data['strata'][:, 1] == k)
                require(mask.any(), 'empty bootstrap stratum')
                groups.append(loss[mask])
    boot = paired_block_bootstrap(groups, draws=10000, seed=153419)
    for name, a, b in CONTRASTS:
        delta = boot[:, a]-boot[:, b]
        expected = {'estimate': float(np.mean([np.mean(x[:, a]-x[:, b]) for x in groups])),
                    'interval_95': np.quantile(delta, [.025, .975]).tolist(),
                    'interval_bonferroni_98_75': np.quantile(delta, [.00625, .99375]).tolist(),
                    'per_seed': {str(seed): float(stats[METHODS[a]]['mae']-stats[METHODS[b]]['mae'])
                                 for seed, stats in per_seed.items()}}
        compare_tree(expected, summary['contrasts'][name], 'contrast '+name)
    all_errors = np.concatenate([data['predictions']-data['truth'][:, None]
                                 for data in rows.values()])
    expected = {}
    for i, name in enumerate(METHODS):
        expected[name] = {'mae': float(np.abs(all_errors[:, i]).mean()),
                          'bias': float(all_errors[:, i].mean()),
                          'p90': float(np.quantile(np.abs(all_errors[:, i]), .9))}
        for field in ('fallbacks', 'J_boundary', 'k_boundary', 'nonconverged'):
            expected[name][field] = sum(stats[name][field] for stats in per_seed.values())
    compare_tree(expected, summary['methods'], 'aggregate metrics')
    compare_tree({'draws': 10000, 'seed': 153419, 'stratification': 'seed and J/k bin',
                  'simultaneous_family_size': 4}, summary['bootstrap'], 'bootstrap design')
    require(summary['primary'] == 'T20_minus_R20', 'primary contrast')


SOURCES = ('scripts/dimer_target_only_study.py', 'scripts/dimer_joint_budget.py',
           'src/evaluation/dimer_target_only.py', 'src/evaluation/dimer_generator.py',
           'src/evaluation/dimer_recalibrated.py', 'src/evaluation/dimer_measurements.py',
           'src/physics/dimer_modes.py')


def verify_phase(source, phase):
    from scripts.dimer_target_only_study import draw_counts
    from src.physics.kondo_bath import bath_rate

    source = Path(source)
    manifest = json.loads(file_in(source, 'manifest.json').read_text())
    expected = {'phase': phase, 'seeds': list(SEEDS[phase]), 'n_per_stratum_seed': PER_BIN[phase],
                'budget': 63000, 'methods': list(METHODS), 'outcome_order': ['++', '+-', '-+', '--'],
                'design': {'R20': [3600, 3780, 34020], 'T20': [4127, 4873], 'T9': [7000],
                           'R160': [5400, 2520, 22680], 'Known': [9000]},
                'shots_time': {'R20': .5*3780+20*34020, 'T20': 20*7*4873,
                               'T9': 7000*(.5*2+1*2+1.5*2),
                               'R160': .5*2520+160*22680, 'Known': 0},
                'delay_max': {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0},
                'truth': 'continuous relative l1 threshold', 'g': .1, 'theta': .2,
                'loss_nan': 'not applicable to R20, R160, Known', 'boundary_tolerance': 1e-8}
    for key, value in expected.items():
        compare_tree(value, manifest[key], 'manifest/'+key)
    names = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    require(set(manifest['raw_sha256']) == names, 'archive list')
    summary_path = file_in(source, 'summary.json')
    require(sha(summary_path) == manifest['summary_sha256'], 'summary hash')
    verify_orientations()
    seen, rows, selected = set(), {}, {}
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        data = archive(source, name, manifest['raw_sha256'][name])
        ids = check_cases(data, PER_BIN[phase], seed=seed)
        require(not ids.intersection(seen), 'overlapping states')
        seen.update(ids)
        verify_budgets(data)
        cases = {key: data[key] for key in ('J', 'k', 'states', 'strata', 'state_index')}
        regenerated = draw_counts(cases, seed)
        for key, value in regenerated.items():
            require(np.array_equal(data[key], value), key+' seeded counts mismatch')
        verify_dense(data)
        chosen = sorted(set((0, len(data['J'])//2)))
        verify_forecasts(data, fit_indices=chosen)
        selected[str(seed)] = chosen
        rows[seed] = data
    verify_summary(rows, json.loads(summary_path.read_text()))
    return {'status': 'passed', 'phase': phase, 'rows': sum(len(x['J']) for x in rows.values()),
            'repeated_fit_indices': selected,
            'sources': source_status(manifest['source_sha256'], manifest['bath_rate_source_sha256'], SOURCES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'final'), required=True)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be a new file')
    report = verify_phase(args.source, args.phase)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
