#!/usr/bin/env python3
"""Prospective calibrated two-stage allocation challenge.

``--phase pilot|final --out NEW_DIR`` creates an exclusive output directory;
``--summarize DIR`` validates its raw archives and prints recomputed metrics.
The final phase is declared but is not run until the protocol is frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from scripts.dimer_budget import (J_VALUES, K_VALUES, estimate_times, rng_for,
                                  states_for, truths)
from src.evaluation.dimer_allocation import (choose_allocation, prior_allocation,
                                               uniform_pilot_counts)
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import dimer_rates

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (152701,), 'final': (152711, 152712, 152713)}
N_PER_STRATUM = {'pilot': 12, 'final': 96}
LIBRARY_SEED, LIBRARY_N = 152702, 512
BOOTSTRAP_SEED, BOOTSTRAP_N = 152719, 5000
BUDGETS = (63000, 6300)
DESIGNS = ('seven', 'nine')
POLICIES = ('adaptive', 'prior', 'uniform')
CONTRASTS = (('seven_adaptive', 'seven_prior'), ('seven_adaptive', 'seven_uniform'),
             ('seven_adaptive', 'nine_prior'), ('seven_adaptive', 'nine_uniform'),
             ('seven_adaptive', 'nine_adaptive'), ('nine_prior', 'nine_uniform'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uniform_totals(budget, cells):
    counts = np.full(cells, budget//cells, dtype=int)
    counts[:budget % cells] += 1
    return counts


def safe_plan(allocation, budget, pilot, prefix):
    """Guard optimizer results; report every fallback explicitly."""
    try:
        total = np.asarray(allocation.total_counts)
        status = str(allocation.status)
        if (status != 'optimized' and not status.startswith('uniform_fallback')):
            raise ValueError('invalid allocation status')
        if status.startswith('uniform_fallback') and not np.array_equal(
                total, uniform_totals(budget, len(pilot))):
            raise ValueError('fallback plan must be uniform')
        if (total.shape != pilot.shape or not np.isfinite(total).all()
                or np.any(total != np.rint(total)) or np.any(total < pilot)
                or total.sum() != budget):
            raise ValueError('invalid planned totals')
        return total.astype(int), status
    except (AttributeError, ValueError, TypeError) as exc:
        return uniform_totals(budget, len(pilot)), f'uniform_fallback: {prefix}: {exc}'


def adaptive_plan(measurement, rates, first_counts, budget):
    """Allocation sees first-stage counts and calibrated design only."""
    pilot = uniform_pilot_counts(measurement, budget)
    try:
        allocation = choose_allocation(measurement, rates, first_counts.copy(), budget)
        return safe_plan(allocation, budget, pilot, 'adaptive')
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return uniform_totals(budget, len(pilot)), f'uniform_fallback: adaptive: {exc}'


def training_library():
    states, targets, medians = [], [], []
    plans, statuses = {}, {}
    for design in DESIGNS:
        for budget in BUDGETS:
            plans[design, budget], statuses[design, budget] = [], []
    for j in range(3):
        for k in range(3):
            rho = states_for(LIBRARY_SEED, 1, j, k, LIBRARY_N, training=True)
            rates = dimer_rates(J_VALUES[j], .1, .2, K_VALUES[k])
            true = truths(rho, rates)
            states.append(rho)
            targets.append(true)
            medians.append(float(np.median(true)))
            for design in DESIGNS:
                measurement = build_measurement_map(rates, protocol_cells(design))
                for budget in BUDGETS:
                    pilot = uniform_pilot_counts(measurement, budget)
                    try:
                        allocation = prior_allocation(measurement, rates, rho, budget)
                        total, status = safe_plan(allocation, budget, pilot, 'prior')
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        total = uniform_totals(budget, len(pilot))
                        status = f'uniform_fallback: prior: {exc}'
                    plans[design, budget].append(total)
                    statuses[design, budget].append(status)
    result = {'states': np.asarray(states), 'truth': np.asarray(targets), 'median': np.asarray(medians),
              'strata': np.array([(j, k) for j in range(3) for k in range(3)], dtype=np.int8)}
    for design, budget in plans:
        result[f'plan_{design}_b{budget}'] = np.asarray(plans[design, budget])
        result[f'status_{design}_b{budget}'] = np.asarray(statuses[design, budget])
    return result


def draw_cells(probabilities, totals, rng):
    """Independent multinomial draws with an arbitrary per-cell allocation."""
    p = np.asarray(probabilities, dtype=float)
    totals = np.asarray(totals)
    if (p.ndim != 2 or p.shape[1] != 4 or totals.shape != (len(p),)
            or not np.isfinite(p).all() or np.any(p < -1e-10)
            or np.any(p > 1+1e-10) or not np.isfinite(totals).all()
            or np.any(totals < 0) or np.any(totals != np.rint(totals))):
        raise ValueError('invalid probabilities or per-cell shot totals')
    p = np.clip(p, 0, 1)
    row_sums = p.sum(axis=-1, keepdims=True)
    if np.any(row_sums <= 0) or not np.allclose(row_sums, 1, rtol=0, atol=1e-9):
        raise ValueError('probabilities must sum to one')
    p /= row_sums
    return np.asarray([rng.multinomial(int(n), row) for row, n in zip(p, totals)], dtype=np.uint32)


def estimate_pooled(measurement, rates, counts, median):
    """Use a per-case fallback so one failed fit cannot affect its neighbors."""
    result = np.full(len(counts), median, dtype=float)
    fallback = np.ones(len(counts), dtype=bool)
    for i, count in enumerate(counts):
        try:
            coordinates = measurement.estimate(count[None, ...], method='gls')
            value, flags = estimate_times(coordinates, rates, median)
            result[i], fallback[i] = value[0], flags[0]
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            pass
    return result, fallback


def sample_design(seed, j, k, rho, rates, design, budget, fixed_plan, fixed_status, median):
    """Draw one stage, select policies, then draw independent second stages."""
    measurement = build_measurement_map(rates, protocol_cells(design))
    n, cells = len(rho), len(measurement.cells)
    probabilities = measurement.probabilities(rho)
    pilot = uniform_pilot_counts(measurement, budget)
    di, bi = DESIGNS.index(design), BUDGETS.index(budget)
    rng = rng_for(seed, 41, j, k, di, bi)
    first = np.stack([draw_cells(p, pilot, rng) for p in probabilities])
    plans = np.empty((n, len(POLICIES), cells), dtype=np.int32)
    statuses = []
    for i in range(n):
        adaptive, status = adaptive_plan(measurement, rates, first[i], budget)
        plans[i, 0] = adaptive
        plans[i, 1] = fixed_plan
        plans[i, 2] = uniform_totals(budget, cells)
        statuses.append((status, fixed_status, 'uniform'))
    pooled = np.empty((n, len(POLICIES), cells, 4), dtype=np.uint32)
    prediction = np.empty((n, len(POLICIES)))
    fallback = np.empty((n, len(POLICIES)), dtype=bool)
    for policy in range(len(POLICIES)):
        rng = rng_for(seed, 42, j, k, di, bi, policy)
        second = np.stack([draw_cells(p, plan-pilot, rng)
                           for p, plan in zip(probabilities, plans[:, policy])])
        pooled[:, policy] = first + second
        prediction[:, policy], fallback[:, policy] = estimate_pooled(
            measurement, rates, pooled[:, policy], median)
    return {'stage1': first, 'pooled': pooled, 'plans': plans,
            'allocation_status': np.asarray(statuses), 'prediction': prediction,
            'forecast_fallback': fallback}


def generate_seed(seed, n, library):
    parts = {'states': [], 'truth': [], 'strata': [], 'state_index': []}
    for design in DESIGNS:
        for budget in BUDGETS:
            for field in ('stage1', 'pooled', 'plans', 'allocation_status', 'prediction', 'forecast_fallback'):
                parts[f'{field}_{design}_b{budget}'] = []
    for j in range(3):
        for k in range(3):
            stratum = j*3+k
            rho = states_for(seed, 1, j, k, n)
            rates = dimer_rates(J_VALUES[j], .1, .2, K_VALUES[k])
            parts['states'].append(rho)
            parts['truth'].append(truths(rho, rates))
            parts['strata'].append(np.tile([j, k], (n, 1)))
            parts['state_index'].append(np.arange(n))
            for design in DESIGNS:
                for budget in BUDGETS:
                    row = sample_design(seed, j, k, rho, rates, design, budget,
                        library[f'plan_{design}_b{budget}'][stratum],
                        library[f'status_{design}_b{budget}'][stratum], library['median'][stratum])
                    for field, value in row.items():
                        parts[f'{field}_{design}_b{budget}'].append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


def metric(truth, predicted):
    error = predicted-truth
    return {'n': len(error), 'mae': float(np.mean(abs(error))), 'bias': float(np.mean(error)),
            'absolute_error_p90': float(np.quantile(abs(error), .9))}


def stratified_bootstrap(strata, seed, n_resamples=BOOTSTRAP_N):
    rng = np.random.default_rng(seed)
    draw = np.zeros(n_resamples)
    for x in strata:
        indices = rng.integers(0, len(x), size=(n_resamples, len(x)))
        draw += np.mean(x[indices], axis=1)
    draw /= len(strata)
    return {'estimate': float(np.mean([x.mean() for x in strata])),
            'percentile_95': np.quantile(draw, [.025, .975]).tolist(),
            'resamples': n_resamples, 'unit': 'state', 'stratified_by': ['seed', 'J', 'k']}


def summarize(data_by_seed):
    result = {}
    for budget in BUDGETS:
        grid, errors, fallbacks, failures = {}, {}, {}, {}
        for design in DESIGNS:
            for policy in POLICIES:
                name = f'{design}_{policy}'
                errors[name], fallbacks[name], failures[name] = [], 0, 0
        for seed, data in data_by_seed.items():
            for j in range(3):
                for k in range(3):
                    ids = data['strata']
                    mask = (ids[:, 0] == j) & (ids[:, 1] == k)
                    truth = data['truth'][mask]
                    key = f'{seed}:J={J_VALUES[j]}:k={K_VALUES[k]}'
                    grid[key] = {}
                    for design in DESIGNS:
                        predictions = data[f'prediction_{design}_b{budget}'][mask]
                        fallback = data[f'forecast_fallback_{design}_b{budget}'][mask]
                        status = data[f'allocation_status_{design}_b{budget}'][mask]
                        for pi, policy in enumerate(POLICIES):
                            name = f'{design}_{policy}'
                            grid[key][name] = metric(truth, predictions[:, pi])
                            errors[name].append(abs(predictions[:, pi]-truth))
                            fallbacks[name] += int(fallback[:, pi].sum())
                            failures[name] += int(sum(str(x).startswith('uniform_fallback') for x in status[:, pi]))
        contrasts = {f'{a}_minus_{b}': stratified_bootstrap(
            [x-y for x, y in zip(errors[a], errors[b])], BOOTSTRAP_SEED)
            for a, b in CONTRASTS}
        aggregate = {}
        for name in errors:
            values = [entry[name] for entry in grid.values()]
            aggregate[name] = {'n': sum(v['n'] for v in values),
                               'mae': float(np.mean([v['mae'] for v in values])),
                               'bias': float(np.mean([v['bias'] for v in values])),
                               'absolute_error_p90': float(np.mean([v['absolute_error_p90'] for v in values])),
                               'forecast_fallbacks': fallbacks[name], 'allocation_fallbacks': failures[name]}
        result[str(budget)] = {'grid': grid, 'aggregate': aggregate,
            'aggregation': 'equal mean of seed/J/k stratum metrics; n and fallback counts are summed',
            'budget_role': 'primary' if budget == 63000 else 'stress',
            'primary': 'seven_adaptive_minus_seven_prior' if budget == 63000 else None,
            'stress_contrast': 'seven_adaptive_minus_seven_prior' if budget == 6300 else None,
            'contrasts': contrasts}
    return result


def run(phase, out):
    out.mkdir(parents=True, exist_ok=False)
    library = training_library()
    np.savez_compressed(out/'library.npz', **library)
    data = {}
    for seed in SEEDS[phase]:
        data[seed] = generate_seed(seed, N_PER_STRATUM[phase], library)
        np.savez_compressed(out/f'seed_{seed}.npz', **data[seed])
    archives = ['library.npz'] + [f'seed_{seed}.npz' for seed in SEEDS[phase]]
    sources = [Path('scripts/dimer_adaptive.py'), Path('scripts/dimer_budget.py'),
               Path('src/evaluation/dimer_allocation.py'), Path('src/evaluation/dimer_measurements.py'),
               Path('src/physics/dimer_modes.py')]
    manifest = {'phase': phase, 'seeds': SEEDS[phase], 'n_per_stratum': N_PER_STRATUM[phase],
        'J': J_VALUES, 'k': K_VALUES, 'g': .1, 'theta': .2,
        'ensemble': 'complex Ginibre 4x4 normalized Wishart Hilbert-Schmidt',
        'library_seed': LIBRARY_SEED, 'library_n_per_stratum': LIBRARY_N,
        'budgets': BUDGETS, 'primary_budget': 63000,
        'budget_roles': {'63000': 'primary', '6300': 'stress'},
        'designs': DESIGNS, 'policies': POLICIES,
        'stages': '20% uniformly allocated and shared by policies; independent second-stage streams',
        'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_resamples': BOOTSTRAP_N,
        'stream_tags': {'library_states': 10, 'study_states': 11, 'stage1': 41, 'stage2': 42},
        'source_sha256': {str(p): digest(ROOT/p) for p in sources},
        'raw_sha256': {name: digest(out/name) for name in archives},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'scope': 'Calibrated known J,k; fixed static seven and nine cells at t=0; equal-state paired policies.'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summarize(data), indent=2, allow_nan=False)+'\n')


def validated_arrays(out):
    manifest = json.loads((out/'manifest.json').read_text())
    phase = manifest['phase']
    if (phase not in SEEDS or tuple(manifest['seeds']) != SEEDS[phase]
            or manifest['n_per_stratum'] != N_PER_STRATUM[phase]
            or tuple(manifest['budgets']) != BUDGETS
            or manifest['primary_budget'] != 63000
            or manifest['budget_roles'] != {'63000': 'primary', '6300': 'stress'}):
        raise ValueError('unexpected study configuration')
    names = ['library.npz'] + [f'seed_{s}.npz' for s in SEEDS[phase]]
    if set(manifest['raw_sha256']) != set(names):
        raise ValueError('invalid archive names')
    for name in names:
        if digest(out/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'archive hash mismatch: {name}')
    with np.load(out/'library.npz', allow_pickle=False) as archive:
        library = {key: archive[key] for key in archive.files}
    strata = np.array([(j, k) for j in range(3) for k in range(3)])
    if (not np.array_equal(library['strata'], strata) or library['states'].shape != (9, LIBRARY_N, 4, 4)
            or library['truth'].shape != (9, LIBRARY_N) or not np.isfinite(library['truth']).all()
            or np.any(library['truth'] <= 0) or not np.isfinite(library['states']).all()
            or not np.array_equal(library['median'], np.median(library['truth'], axis=1))):
        raise ValueError('invalid independent library')
    rows = {}
    n = N_PER_STRATUM[phase]
    for seed in SEEDS[phase]:
        with np.load(out/f'seed_{seed}.npz', allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        if (not np.array_equal(data['strata'], np.repeat(strata, n, axis=0))
                or not np.array_equal(data['state_index'], np.tile(np.arange(n), 9))
                or data['states'].shape != (9*n, 4, 4) or not np.isfinite(data['states']).all()
                or data['truth'].shape != (9*n,)
                or not np.isfinite(data['truth']).all() or np.any(data['truth'] <= 0)):
            raise ValueError('invalid test states, labels or IDs')
        for design in DESIGNS:
            cells = len(protocol_cells(design))
            for budget in BUDGETS:
                suffix = f'{design}_b{budget}'
                first, pooled, plans = (data[f'{x}_{suffix}'] for x in ('stage1', 'pooled', 'plans'))
                status, pred, fallback = (data[f'{x}_{suffix}'] for x in ('allocation_status', 'prediction', 'forecast_fallback'))
                example_map = build_measurement_map(dimer_rates(.8, .1, .2, .5), protocol_cells(design))
                pilot = uniform_pilot_counts(example_map, budget)
                if (first.shape != (9*n, cells, 4) or pooled.shape != (9*n, 3, cells, 4)
                        or plans.shape != (9*n, 3, cells) or status.shape != (9*n, 3)
                        or pred.shape != (9*n, 3) or fallback.shape != (9*n, 3)
                        or fallback.dtype != bool or not np.isfinite(pred).all()
                        or not np.issubdtype(first.dtype, np.integer) or not np.issubdtype(pooled.dtype, np.integer)
                        or np.any(first < 0) or np.any(pooled < 0)
                        or not np.all(first.sum(-1) == pilot)
                        or np.any(pooled < first[:, None]) or not np.array_equal(pooled.sum(-1), plans)
                        or not np.issubdtype(plans.dtype, np.integer)
                        or np.any(plans < pilot) or not np.all(plans.sum(-1) == budget)):
                    raise ValueError(f'invalid stage counts or allocation: {seed}, {suffix}')
                adaptive_status = status[:, 0]
                valid_status = np.array([str(x) == 'optimized' or
                                         str(x).startswith('uniform_fallback')
                                         for x in adaptive_status])
                is_fallback = np.array([str(x).startswith('uniform_fallback')
                                        for x in adaptive_status])
                uniform = uniform_totals(budget, cells)
                if (not valid_status.all()
                        or np.any(plans[is_fallback, 0] != uniform)):
                    raise ValueError('invalid adaptive status or fallback plan')
                fixed = library[f'plan_{suffix}']
                fixed_status = library[f'status_{suffix}']
                if fixed.shape != (9, cells):
                    raise ValueError('invalid fixed plan shape')
                fallback_median = np.repeat(library['median'], n)[:, None]
                if np.any(fallback & (pred != fallback_median)):
                    raise ValueError('forecast fallback does not equal library median')
                if (fixed_status.shape != (9,)
                        or any(str(x) != 'optimized' and not str(x).startswith('uniform_fallback')
                               for x in fixed_status)
                        or any(str(fixed_status[i]).startswith('uniform_fallback')
                               and not np.array_equal(fixed[i], uniform) for i in range(9))
                        or not np.array_equal(status[:, 1], np.repeat(fixed_status, n))
                        or not np.all(status[:, 2] == 'uniform')):
                    raise ValueError('allocation status mismatch')
                if (fixed.shape != (9, cells) or not np.array_equal(plans[:, 1], np.repeat(fixed, n, axis=0))
                        or not np.all(plans[:, 2] == uniform_totals(budget, cells))):
                    raise ValueError('fixed policy mismatch')
        rows[seed] = data
    return manifest, library, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'final'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--summarize', type=Path)
    args = parser.parse_args()
    if args.summarize:
        if args.phase or args.out:
            parser.error('--summarize cannot be combined with --phase or --out')
        _, _, rows = validated_arrays(args.summarize)
        print(json.dumps(summarize(rows), indent=2, allow_nan=False))
    else:
        if not args.phase or not args.out:
            parser.error('--phase and --out are required')
        path = args.out.resolve()
        results = (ROOT/'experiments/results').resolve()
        allowed = (results/'dimer_readout_20261215').resolve()
        if path.is_relative_to(results) and not path.is_relative_to(allowed):
            parser.error('output must be outside legacy results')
        run(args.phase, args.out)


if __name__ == '__main__':
    main()
