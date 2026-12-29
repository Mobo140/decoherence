#!/usr/bin/env python3
"""Read-only reconstruction of frozen crossing labels; output outside results.

Uses seeded physical parameters, not frozen targets, to build reference labels.
Differences from the stored labels include numerical ODE integration error.
This is sensitivity analysis of existing fits, not independent evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import j0

from src.blocks import runner, system
from src.blocks.cli import load_recipe
from src.data.scenarios import build_configs
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, coherence_decay, dimer_rates, threshold_time
from src.physics.dimer_exposure import integral_at, invert_exposure

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def ou_path(seed, index, s, tau, t_max=800.):
    """Regenerate the project's OU stream, recurrence and interpolation grid."""
    rng = runner._streams(seed, index)['channels']
    n = round(t_max/.01) + 1
    eta = rng.standard_normal(n)
    a = np.exp(-.01/tau)
    b = np.sqrt(1-a*a)
    # y[0] = b*eta[0] + zi = eta[0].
    x, _ = lfilter([b], [1., -a], eta, zi=[(1-b)*eta[0]])
    grid = np.linspace(0, t_max, n)
    factors = np.exp(s*x - s*s/2)
    integral = np.concatenate(([0.], np.cumsum(np.diff(grid)*(factors[:-1]+factors[1:])/2)))
    return grid, factors, integral


def interpolated_crossing(times, values, level):
    below = np.flatnonzero(values < level)
    if not len(below):
        return float(times[-1]), True
    i = int(below[0])
    if i == 0:
        return float(times[0]), False
    fraction = (values[i-1]-level)/(values[i-1]-values[i]+1e-12)
    return float(times[i-1] + np.clip(fraction, 0, 1)*(times[i]-times[i-1])), False


def kondo_one(seed, index, params):
    rng = runner._streams(seed, index)['initial']
    vec = rng.standard_normal(4) + 1j*rng.standard_normal(4)
    vec /= np.linalg.norm(vec)
    energy = ENERGY_BASIS.conj().T @ vec
    coords = coherence_coordinates(np.outer(energy, energy.conj()))
    rates = dimer_rates(params['J'], .1, .2, j0(params['kF_d'])**2)
    exposure = float(threshold_time(coords, rates))
    grid, factor, integral = ou_path(seed, index, params['ou_s'], params['ou_tau'])
    continuous, censored = invert_exposure(exposure, grid, factor, integral)
    times = np.linspace(0., 800., 801)
    # Locate the bracket from the exposure, then compute both true grid values.
    if censored or exposure == integral[-1]:
        same_grid, grid_censored = 800., True
    else:
        i = min(max(int(np.searchsorted(times, continuous, side='right')), 1), len(times)-1)
        pair = times[i-1:i+1]
        vals = coherence_decay(coords, rates, integral_at(pair, grid, factor, integral))
        same_grid, grid_censored = interpolated_crossing(pair, vals, coherence_decay(coords, rates, 0.)/np.e)
    ham = system.two_qubit(params['J'], 'XXZ').H.full()
    overlap = np.abs(ENERGY_BASIS.conj().T @ np.linalg.eigh(ham)[1])
    basis_error = max(np.max(np.abs(overlap.max(axis=0)-1)), np.max(np.abs(overlap.max(axis=1)-1)))
    return same_grid, continuous, grid_censored, censored, float(basis_error)


def bernstein_integral(coeffs, tmax, t):
    """Exact degree-five Bernstein antiderivative of a rate profile."""
    c = np.asarray(coeffs, dtype=float)
    cumulative = np.r_[0., np.cumsum(c)/(len(c))] * tmax
    u = np.asarray(t)/tmax
    # de Casteljau evaluation, vectorized over t.
    a = np.broadcast_to(cumulative, u.shape + cumulative.shape).copy()
    for _ in range(len(cumulative)-1):
        a = (1-u[..., None])*a[..., :-1] + u[..., None]*a[..., 1:]
    return a[..., 0]


def single_one(config, scenario, initial_coherence):
    tmax = config.t_max
    coeffs = config.dissipator.gamma_coeffs
    if coeffs is None:
        coeffs = (config.dissipator.gamma_const,)
    rate_factor = 2. if scenario == 'C' else .5
    times = np.linspace(0, tmax, round(tmax/config.dt)+1)
    exposures = rate_factor*bernstein_integral(coeffs, tmax, times)
    values = initial_coherence*np.exp(-exposures)
    if not np.isfinite(initial_coherence) or initial_coherence <= 0:
        raise ValueError('continuous relative coherence is undefined for zero or invalid initial value')
    # The archived grid convention switched to an absolute level for values
    # <= 1e-10; the continuous reference always uses a relative level.
    level = initial_coherence/np.e if initial_coherence > 1e-10 else 1/np.e
    grid, gc = interpolated_crossing(times, values, level)
    if exposures[-1] < 1:
        continuous, cc = float(tmax), True
    elif exposures[-1] == 1:
        continuous, cc = float(tmax), False
    else:
        continuous = brentq(
            lambda t: rate_factor*bernstein_integral(coeffs, tmax, t)-1,
            0, tmax, xtol=1e-12)
        cc = False
    return grid, continuous, gc, cc


def single_initial(seed, sid, index):
    physical_seed = int(np.random.SeedSequence(seed, spawn_key=(sid, index, 0)).generate_state(1)[0])
    rng = runner._streams(physical_seed, 0)['initial']
    v = rng.standard_normal(2) + 1j*rng.standard_normal(2)
    v /= np.linalg.norm(v)
    return float(2*abs(v[0]*v[1].conjugate()))


def stats(frozen, grid, continuous, frozen_censored, grid_censored,
          continuous_censored, ids=None):
    frozen, grid, continuous = map(np.asarray, (frozen, grid, continuous))
    diff = grid - frozen
    order = np.argsort(np.abs(diff))[::-1][:5]
    ids = np.arange(len(diff)) if ids is None else np.asarray(ids)
    lower, upper = np.quantile(frozen, [.1, .9])
    tails = {}
    for name, mask in [('lowest_decile', frozen <= lower),
                       ('highest_decile', frozen >= upper)]:
        tails[name] = {
            'n': int(mask.sum()), 'frozen_min': float(frozen[mask].min()),
            'frozen_max': float(frozen[mask].max()),
            'grid_abs_error_mean': float(np.mean(abs(diff[mask]))),
            'grid_abs_error_max': float(np.max(abs(diff[mask]))),
        }
    worst = [
        {'row': int(i), 'trajectory_id': int(ids[i]), 'frozen': float(frozen[i]),
         'grid': float(grid[i]), 'continuous': float(continuous[i]),
         'difference': float(diff[i])}
        for i in order
    ]
    return {
        'n': len(diff),
        'censored': {
            'frozen': int(np.sum(frozen_censored)),
            'grid': int(np.sum(grid_censored)),
            'continuous': int(np.sum(continuous_censored)),
            'grid_mismatch': int(np.count_nonzero(
                np.asarray(frozen_censored) != grid_censored)),
            'continuous_mismatch': int(np.count_nonzero(
                np.asarray(frozen_censored) != continuous_censored)),
        },
        'grid_minus_frozen': {
            'mean': float(np.mean(diff)), 'mae': float(np.mean(abs(diff))),
            'quantiles_abs': np.quantile(abs(diff), [0, .5, .9, .99, 1]).tolist(),
            'count_abs_gt_0.01': int(np.count_nonzero(abs(diff) > .01)),
            'worst': worst,
        },
        'frozen_label_decile_tails': tails,
        'continuous_minus_grid_abs_quantiles': np.quantile(
            abs(continuous - grid), [0, .5, .9, .99, 1]).tolist(),
    }


def sensitivity(root, suffix, design, targets, pairs):
    """Score only rows observed under every target, with verified metadata."""
    arms = sorted(set(sum(([a, b] for a, b in pairs), [])))
    scores = {key: {arm: [] for arm in arms} for key in ('frozen', 'grid', 'continuous')}
    coverage = {}
    for seed in design['test_seeds']:
        grid, continuous, grid_censored, continuous_censored, source = targets[seed]
        frozen_censored = source['censored'].astype(bool)
        finite = (np.isfinite(source['crossing']) & np.isfinite(grid)
                  & np.isfinite(continuous))
        mask = ~frozen_censored & ~grid_censored & ~continuous_censored & finite
        coverage[str(seed)] = {
            'n': int(len(mask)), 'paired_n': int(mask.sum()),
            'frozen_vs_grid_censor_mismatch': int(np.count_nonzero(frozen_censored != grid_censored)),
            'frozen_vs_continuous_censor_mismatch': int(np.count_nonzero(frozen_censored != continuous_censored)),
            'nonfinite_target_count': int(np.count_nonzero(~finite)),
        }
        if not np.any(mask):
            raise ValueError(f'no jointly observed targets for cohort {seed}')
        for model in design['model_seeds']:
            data = load(root / f'predictions{suffix}_{seed}_{model}.npz')
            for field in ('crossing', 'censored', 'times', 'trajectory_id'):
                if not np.array_equal(data[field], source[field]):
                    raise ValueError(f'prediction metadata mismatch for {field}: {seed}, {model}')
            for key, actual in [('frozen', source['crossing']), ('grid', grid),
                                ('continuous', continuous)]:
                for arm in arms:
                    scores[key][arm].append(float(np.mean(abs(data[arm][mask] - actual[mask]))))
    result = {'coverage': coverage, 'paired_n_total': sum(x['paired_n'] for x in coverage.values())}
    for key in scores:
        means = {arm: float(np.mean(values)) for arm, values in scores[key].items()}
        result[key] = {
            'mean_mae': means, 'ranking_best_first': sorted(arms, key=means.get),
            'matched_mean_mae_differences': {
                f'{a} - {b}': means[a] - means[b] for a, b in pairs},
        }
    return result


def audit_kondo(results):
    root = results / 'kondo_initial_size_20261213'
    design = json.loads((root / 'design.json').read_text())
    old = json.loads((results / 'kondo_schedule_check_20261213/design.json').read_text())
    recipe = load_recipe(root / 'recipe.json')
    development = load(root / 'development.npz')
    report = {'splits': {}}
    targets, all_dev = {}, []
    basis_error = 0.
    cohorts = ([(seed, 200) for seed in old['physical_seeds']]
               + [(design['development_seed'], design['n_additional_development'])]
               + [(seed, design['n_test_per_cohort']) for seed in design['test_seeds']])
    for seed, n in cohorts:
        params = runner.sample_params(recipe, n, seed)
        rows = np.asarray([kondo_one(seed, i, p) for i, p in enumerate(params)])
        basis_error = max(basis_error, float(rows[:, 4].max()))
        if seed in design['test_seeds']:
            data = load(root / f'test_inputs_{seed}.npz')
            report['splits'][f'test_{seed}'] = stats(
                data['crossing'], rows[:, 0], rows[:, 1], data['censored'],
                rows[:, 2].astype(bool), rows[:, 3].astype(bool))
            targets[seed] = (rows[:, 0], rows[:, 1], rows[:, 2].astype(bool),
                             rows[:, 3].astype(bool), data)
        else:
            all_dev.append(rows)
    rows = np.concatenate(all_dev)
    for name, idx in [('train', development['train_idx']),
                      ('validation', development['val_idx'])]:
        report['splits'][name] = stats(
            development['t_decoh_abs'][idx], rows[idx, 0], rows[idx, 1],
            development['censored'][idx], rows[idx, 2].astype(bool),
            rows[idx, 3].astype(bool), ids=idx)
    report['max_eigenbasis_phase_permutation_error'] = basis_error
    pairs = [('large3200', 'physics_large3200'), ('large3200', 'control480'),
             ('large3200', 'median_large3200')]
    report['sensitivity'] = sensitivity(root, '', design, targets, pairs)
    return report


def audit_single_qubit(results):
    root = results / 'single_qubit_initial_window_20261213'
    design = json.loads((root / 'design.json').read_text())
    report = {}
    cohorts = ([(design['development_seed'], design['n_development'])]
               + [(seed, design['n_test']) for seed in design['test_seeds']])
    for sid, scenario in enumerate(design['scenarios']):
        report[scenario] = {'splits': {}}
        targets = {}
        report[scenario]['absolute_fallback_initial_counts'] = {}
        for seed, n in cohorts:
            configs = build_configs(n, seed)[scenario]
            initial = np.asarray([single_initial(seed, sid, i) for i in range(n)])
            report[scenario]['absolute_fallback_initial_counts'][str(seed)] = int(
                np.count_nonzero(initial <= 1e-10))
            rows = np.asarray([
                single_one(config, scenario, initial[i])
                for i, config in enumerate(configs)
            ])
            if seed == design['development_seed']:
                data = load(root / f'development_{scenario}.npz')
                indices = [('train', data['train_idx']),
                           ('validation', data['val_idx'])]
                frozen = data['t_decoh_abs']
            else:
                data = load(root / f'test_inputs_{scenario}_{seed}.npz')
                indices = [(f'test_{seed}', np.arange(n))]
                frozen = data['crossing']
                targets[seed] = (rows[:, 0], rows[:, 1], rows[:, 2].astype(bool),
                             rows[:, 3].astype(bool), data)
            for name, idx in indices:
                report[scenario]['splits'][name] = stats(
                    frozen[idx], rows[idx, 0], rows[idx, 1], data['censored'][idx],
                    rows[idx, 2].astype(bool), rows[idx, 3].astype(bool), ids=idx)
        pairs = [('physics_feature', 'lstm_only'), ('physics_lstm', 'physics_feature')]
        pairs += [(arm, 'physics') for arm in
                  ('lstm_only', 'physics_feature', 'physics_lstm')]
        report[scenario]['sensitivity'] = sensitivity(
            root, '_' + scenario, design, targets, pairs)
    return report


def audit(results=RESULTS):
    return {
        'kondo': audit_kondo(results),
        'single_qubit': audit_single_qubit(results),
        'interpretation': ('Sensitivity analysis of frozen predictions against '
                           'reconstructed targets; not new independent evidence.'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(RESULTS.resolve()) or args.output.resolve().is_relative_to(args.results_root.resolve()):
        parser.error('output must be outside results root')
    args.output.write_text(json.dumps(audit(args.results_root), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
