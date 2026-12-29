#!/usr/bin/env python3
"""Calibrated dimer shot-budget pilot and final experiment.

Run ``python -m scripts.dimer_budget --phase pilot --out NEW_DIRECTORY``.
Summaries can be rebuilt with ``python -m scripts.dimer_budget --summarize DIR``.
All random streams use explicit, disjoint SeedSequence spawn keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells, pure_coordinates
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time

J_VALUES = (.4, .8, 1.2)
K_VALUES = (0., .5, 1.)
ENSEMBLES = ('pure', 'mixed')
DESIGNS = ('five', 'six', 'seven', 'nine', 'three')
BUDGETS = {'pilot': (6300,), 'final': (6300, 63000, 189000)}
SEEDS = {'pilot': (152601,), 'final': (152611, 152612, 152613)}
TRAIN_SEED = 152602
TRAIN_N = 2048
REPO = Path(__file__).resolve().parents[1]
METHODS = ('five_gls', 'five_linear', 'six_gls', 'six_linear', 'seven_gls', 'seven_linear', 'nine_gls', 'nine_linear', 'three_pure', 'control')


def rng_for(seed: int, *tags: int) -> np.random.Generator:
    """Independent keyed streams; tags identify purpose, stratum and design."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tags))


def states_for(seed: int, ensemble: int, ji: int, ki: int, n: int, *, training: bool = False) -> np.ndarray:
    rng = rng_for(seed, 10 if training else 11, ensemble, ji, ki)
    if ensemble == 0:
        v = rng.standard_normal((n, 4)) + 1j*rng.standard_normal((n, 4))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.einsum('ni,nj->nij', v, v.conj())
    z = rng.standard_normal((n, 4, 4)) + 1j*rng.standard_normal((n, 4, 4))
    rho = z @ z.swapaxes(-1, -2).conj()
    return rho / np.trace(rho, axis1=-2, axis2=-1)[:, None, None]


def coordinates(states: np.ndarray) -> np.ndarray:
    energy = ENERGY_BASIS.conj().T @ states @ ENERGY_BASIS
    return coherence_coordinates(energy)


def truths(states: np.ndarray, rates) -> np.ndarray:
    result = threshold_time(coordinates(states), rates)
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError('Undefined or invalid truth; no states may be excluded')
    return result


def estimate_times(coords: np.ndarray, rates, fallback: float) -> tuple[np.ndarray, np.ndarray]:
    """Use the training median when estimated coherences or roots are invalid."""
    good = np.all(np.isfinite(coords), axis=-1) & (np.max(np.abs(coords), axis=-1) > 1e-12)
    result = np.full(len(coords), fallback)
    if np.any(good):
        value = threshold_time(coords[good], rates)
        idx = np.flatnonzero(good)
        valid = np.isfinite(value) & (value > 0)
        result[idx[valid]] = value[valid]
        good[idx[~valid]] = False
    return result, ~good


def control_sample() -> dict:
    ids, values = [], []
    for e in range(2):
        for j in range(3):
            for k in range(3):
                rho = states_for(TRAIN_SEED, e, j, k, TRAIN_N, training=True)
                values.append(truths(rho, dimer_rates(J_VALUES[j], .1, .2, K_VALUES[k])))
                ids.append((e, j, k))
    values = np.asarray(values)
    return {'strata': np.asarray(ids, dtype=np.int8), 'truth': values, 'median': np.median(values, axis=1)}


def build_maps(rates):
    return {name: build_measurement_map(rates, protocol_cells(name, .5)) for name in DESIGNS}


def noiseless_diagnostic(name, measurement, ensemble, j, k, true, estimate, fallback):
    error = np.abs(estimate - true)
    return {
        'ensemble': ENSEMBLES[ensemble], 'J': J_VALUES[j], 'k': K_VALUES[k],
        'protocol': name, 'rank': measurement.rank,
        'null_dimension': measurement.null_dimension,
        'offdiag_residual': measurement.offdiag_residual,
        'condition': measurement.condition if np.isfinite(measurement.condition) else None,
        'noiseless_abs_error_max': float(error.max()),
        'noiseless_abs_error_mean': float(error.mean()),
        'noiseless_fallbacks': int(fallback.sum()),
    }


def noiseless_estimate(name, measurement, states, rates, fallback):
    probabilities = measurement.probabilities(states)
    if (np.any(~np.isfinite(probabilities)) or np.any(probabilities < -1e-10)
            or np.any(probabilities > 1 + 1e-10)):
        raise ValueError('invalid noiseless probabilities')
    probabilities = np.clip(probabilities, 0, 1)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    counts = probabilities * 6300
    if name == 'three':
        coords = pure_coordinates(counts)
    else:
        coords = measurement.estimate(counts, method='linear')
    return estimate_times(coords, rates, fallback)


def sampled_estimates(seed, stratum, name, measurement, states, rates,
                      fallback, budgets):
    """Use a disjoint stream per design and budget; reuse counts across fits."""
    e, j, k = stratum
    counts, estimates = {}, {}
    for bi, budget in enumerate(budgets):
        shots = budget // len(measurement.cells)
        if shots * len(measurement.cells) != budget:
            raise ValueError('budget must divide equally into cells')
        rng = rng_for(seed, 21, e, j, k, DESIGNS.index(name), bi)
        sample = measurement.sample_counts(states, shots, rng).astype(np.uint32)
        counts[budget] = sample
        methods = ('pure',) if name == 'three' else ('gls', 'linear')
        for method in methods:
            if method == 'pure':
                coords = pure_coordinates(sample)
            else:
                coords = measurement.estimate(sample, method=method)
            estimates[budget, method] = estimate_times(coords, rates, fallback)
    return counts, estimates


def create_seed(seed: int, n: int, budgets: tuple[int, ...], control: dict) -> tuple[dict, list]:
    state_rows, ids, true_rows = [], [], []
    counts = {(b, name): [] for b in budgets for name in DESIGNS}
    predictions = {(b, m): [] for b in budgets for m in METHODS}
    fallback = {(b, m): [] for b in budgets for m in METHODS}
    diagnostics = []
    exact_predictions = {name: [] for name in DESIGNS}
    exact_fallbacks = {name: [] for name in DESIGNS}
    for e in range(2):
        for j in range(3):
            for k in range(3):
                sidx = e * 9 + j * 3 + k
                rates = dimer_rates(J_VALUES[j], .1, .2, K_VALUES[k])
                states = states_for(seed, e, j, k, n)
                true = truths(states, rates)
                state_rows.append(states)
                true_rows.append(true)
                ids.extend([(e, j, k)] * n)
                for name, mm in build_maps(rates).items():
                    median = float(control['median'][sidx])
                    estimate, fb = noiseless_estimate(name, mm, states, rates, median)
                    exact_predictions[name].append(estimate)
                    exact_fallbacks[name].append(fb)
                    diagnostics.append(noiseless_diagnostic(
                        name, mm, e, j, k, true, estimate, fb))
                    samples, fits = sampled_estimates(
                        seed, (e, j, k), name, mm, states, rates, median, budgets)
                    for budget, sample in samples.items():
                        counts[budget, name].append(sample)
                    for (budget, method), (value, flags) in fits.items():
                        predictions[budget, name + '_' + method].append(value)
                        fallback[budget, name + '_' + method].append(flags)
                for budget in budgets:
                    predictions[budget, 'control'].append(np.full(n, median))
                    fallback[budget, 'control'].append(np.zeros(n, dtype=bool))
    result = {
        'states': np.concatenate(state_rows),
        'strata': np.asarray(ids, dtype=np.int8),
        'state_index': np.tile(np.arange(n, dtype=np.int32), 18),
        'truth': np.concatenate(true_rows),
    }
    for name in DESIGNS:
        result[f'noiseless_prediction_{name}'] = np.concatenate(exact_predictions[name])
        result[f'noiseless_fallback_{name}'] = np.concatenate(exact_fallbacks[name])
    for (budget, name), parts in counts.items():
        result[f'counts_b{budget}_{name}'] = np.concatenate(parts)
    for (budget, method), parts in predictions.items():
        result[f'prediction_b{budget}_{method}'] = np.concatenate(parts)
        result[f'fallback_b{budget}_{method}'] = np.concatenate(fallback[budget, method])
    return result, diagnostics


def alias_example() -> dict:
    """Parallel Pauli joint laws alias states with different decay lifetimes."""
    rates = dimer_rates(.8, .1, .2, .5)
    a = np.eye(4, dtype=complex)/4
    a[0, 1] = a[1, 0] = .06
    b = a.copy()
    b[1, 3] = .09j
    b[3, 1] = -.09j
    ca = ENERGY_BASIS @ a @ ENERGY_BASIS.conj().T
    cb = ENERGY_BASIS @ b @ ENERGY_BASIS.conj().T
    times = (0., .5, 19., 100.)
    residuals = []
    for t in times:
        cells = tuple((x, y, t) for x,y,_ in protocol_cells('three'))
        m = build_measurement_map(rates, cells)
        residuals.append(float(np.max(np.abs(m.probabilities(ca)-m.probabilities(cb)))))
    return {'J': .8, 'k': .5, 'energy_basis_states': ['I/4 + .06(|S><T+| + h.c.)', 'first state + .09i|T+><T-| - .09i|T-><T+|'],
            'minimum_eigenvalues': [float(np.linalg.eigvalsh(a).min()), float(np.linalg.eigvalsh(b).min())],
            'times': list(times), 'max_parallel_joint_probability_differences': residuals,
            'threshold_times': [float(threshold_time(coordinates(x), rates)) for x in (ca, cb)]}


def metric(truth, pred, fallback):
    error = pred-truth
    return {'n': len(error), 'mae': float(np.mean(abs(error))), 'bias': float(np.mean(error)),
            'absolute_error_p90': float(np.quantile(abs(error), .9)), 'fallbacks': int(np.sum(fallback))}


def paired_bootstrap(strata_deltas, budget, ensemble, bootstrap):
    rng = rng_for(152603, 30, budget, ensemble)
    draws = np.zeros(bootstrap)
    for delta in strata_deltas:
        indices = rng.integers(0, len(delta), size=(bootstrap, len(delta)))
        draws += np.mean(delta[indices], axis=1)
    draws /= len(strata_deltas)
    return {
        'estimate': float(np.mean([np.mean(x) for x in strata_deltas])),
        'percentile_95': np.quantile(draws, [.025, .975]).tolist(),
        'resamples': bootstrap, 'unit': 'state',
        'stratified_by': ['seed', 'J', 'k'],
    }


def ensemble_summary(data_by_seed, budget, e, bootstrap):
    all_t = []
    all_p = {m: [] for m in METHODS}
    all_f = {m: [] for m in METHODS}
    grid, strata_deltas = {}, []
    for seed, data in data_by_seed.items():
        for j in range(3):
            for k in range(3):
                ids = data['strata']
                mask = (ids[:, 0] == e) & (ids[:, 1] == j) & (ids[:, 2] == k)
                truth = data['truth'][mask]
                all_t.append(truth)
                name = f'{seed}:J={J_VALUES[j]}:k={K_VALUES[k]}:{ENSEMBLES[e]}'
                grid[name] = {}
                for method in METHODS:
                    pred = data[f'prediction_b{budget}_{method}'][mask]
                    flags = data[f'fallback_b{budget}_{method}'][mask]
                    grid[name][method] = metric(truth, pred, flags)
                    all_p[method].append(pred)
                    all_f[method].append(flags)
                five = data[f'prediction_b{budget}_five_gls'][mask]
                nine = data[f'prediction_b{budget}_nine_gls'][mask]
                strata_deltas.append(abs(five - truth) - abs(nine - truth))
    truth = np.concatenate(all_t)
    summary = {
        method: metric(truth, np.concatenate(all_p[method]), np.concatenate(all_f[method]))
        for method in METHODS
    }
    return grid, summary, paired_bootstrap(strata_deltas, budget, e, bootstrap)


def summarize(data_by_seed: dict[int, dict], budgets: tuple[int, ...], bootstrap: int = 5000) -> dict:
    """Recompute all metrics and stratified whole-state bootstrap from arrays."""
    result = {}
    for budget in budgets:
        grid, ensemble, contrasts = {}, {}, {}
        for e, name in enumerate(ENSEMBLES):
            subset, ensemble[name], contrasts[name] = ensemble_summary(
                data_by_seed, budget, e, bootstrap)
            grid.update(subset)
        result[str(budget)] = {
            'ensemble': ensemble, 'grid': grid,
            'five_gls_minus_nine_gls': contrasts,
        }
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(phase: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    n = 16 if phase == 'pilot' else 128
    budgets = BUDGETS[phase]
    control = control_sample()
    np.savez_compressed(out/'control.npz', **control)
    rows, diagnostics = {}, {}
    for seed in SEEDS[phase]:
        rows[seed], diagnostics[str(seed)] = create_seed(seed, n, budgets, control)
        np.savez_compressed(out/f'seed_{seed}.npz', **rows[seed])
    paths = [
        Path('scripts/dimer_budget.py'),
        Path('src/physics/dimer_modes.py'),
        Path('src/evaluation/dimer_measurements.py'),
    ]
    archives = ['control.npz'] + [f'seed_{seed}.npz' for seed in SEEDS[phase]]
    cells = {
        name: [{'axis_1': a.tolist(), 'axis_2': b.tolist(), 'time': t}
               for a, b, t in protocol_cells(name, .5)]
        for name in DESIGNS
    }
    manifest = {
        'phase': phase, 'seeds': SEEDS[phase], 'control_seed': TRAIN_SEED,
        'control_n_per_stratum': TRAIN_N, 'n_per_stratum_per_seed': n,
        'budgets': budgets, 'J': J_VALUES, 'k': K_VALUES, 'g': .1,
        'theta': .2, 'delay': .5, 'ensembles': ENSEMBLES,
        'designs': DESIGNS, 'methods': METHODS, 'cells': cells,
        'shots_per_cell': {
            str(b): {name: b // len(protocol_cells(name)) for name in DESIGNS}
            for b in budgets
        },
        'counts_outcome_order': ['++', '+-', '-+', '--'],
        'strata_columns': ['ensemble_index', 'J_index', 'k_index'],
        'noiseless_predictions': (
            'noiseless_prediction_<design> and noiseless_fallback_<design> '
            'arrays, paired by row'),
        'stream_tags': {'control_states': 10, 'study_states': 11,
                        'counts': 21, 'bootstrap': 30},
        'script_and_module_sha256': {str(p): digest(REPO / p) for p in paths},
        'raw_archive_sha256': {name: digest(out / name) for name in archives},
        'environment': {'python': platform.python_version(),
                        'numpy': np.__version__, 'scipy': scipy.__version__},
        'shot_streams_independent_by': [
            'seed', 'ensemble', 'J', 'k', 'protocol', 'budget'],
        'three_mixed_interpretation': (
            'pure-state shortcut is knowingly misspecified for mixed states'),
        'threshold': 'continuous l1 coherence 1/e with no censor horizon',
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    summary = {'metrics': summarize(rows, budgets), 'noiseless_recovery': diagnostics, 'parallel_counterexample': alias_example()}
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


def load_validated_raw(out: Path, manifest: dict) -> dict[int, dict]:
    """Verify archive hashes, trajectory identities, shapes and allocations."""
    phase = manifest['phase']
    if phase not in SEEDS or tuple(manifest['seeds']) != SEEDS[phase]:
        raise ValueError('unexpected phase or seed IDs')
    budgets = BUDGETS[phase]
    n = 16 if phase == 'pilot' else 128
    if tuple(manifest['budgets']) != budgets or manifest['n_per_stratum_per_seed'] != n:
        raise ValueError('unexpected budgets or state counts')
    expected_files = ['control.npz'] + [f'seed_{seed}.npz' for seed in SEEDS[phase]]
    if set(manifest['raw_archive_sha256']) != set(expected_files):
        raise ValueError('unexpected raw archive names')
    for name in expected_files:
        if digest(out/name) != manifest['raw_archive_sha256'][name]:
            raise ValueError(f'raw archive hash mismatch: {name}')
    expected_strata = np.asarray([(e, j, k) for e in range(2) for j in range(3) for k in range(3)], dtype=np.int8)
    with np.load(out/'control.npz', allow_pickle=False) as control:
        if (not np.array_equal(control['strata'], expected_strata)
                or control['truth'].shape != (18, manifest['control_n_per_stratum'])
                or not np.all(np.isfinite(control['truth']))
                or not np.array_equal(control['median'], np.median(control['truth'], axis=1))):
            raise ValueError('invalid control archive')
    rows = {}
    for seed in SEEDS[phase]:
        with np.load(out/f'seed_{seed}.npz', allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        if (not np.array_equal(data['strata'], np.repeat(expected_strata, n, axis=0))
                or not np.array_equal(data['state_index'], np.tile(np.arange(n), 18))
                or data['states'].shape != (18*n, 4, 4)
                or data['truth'].shape != (18*n,)
                or not np.all(np.isfinite(data['truth'])) or np.any(data['truth'] <= 0)):
            raise ValueError(f'invalid state identities or truth for seed {seed}')
        for budget in budgets:
            for name in DESIGNS:
                c = data[f'counts_b{budget}_{name}']
                cells = len(protocol_cells(name))
                if (c.shape != (18*n, cells, 4) or not np.issubdtype(c.dtype, np.integer)
                        or np.any(c < 0) or not np.all(c.sum(axis=-1) == budget//cells)):
                    raise ValueError(f'invalid counts for {seed}, {budget}, {name}')
            for method in METHODS:
                pred = data[f'prediction_b{budget}_{method}']
                fallback = data[f'fallback_b{budget}_{method}']
                if pred.shape != (18*n,) or not np.all(np.isfinite(pred)) or fallback.shape != (18*n,) or fallback.dtype != bool:
                    raise ValueError(f'invalid prediction for {seed}, {budget}, {method}')
        for name in DESIGNS:
            if (data[f'noiseless_prediction_{name}'].shape != (18*n,)
                    or not np.all(np.isfinite(data[f'noiseless_prediction_{name}']))
                    or data[f'noiseless_fallback_{name}'].shape != (18*n,)):
                raise ValueError(f'invalid noiseless results for {seed}, {name}')
        rows[seed] = data
    return rows


def recompute(out: Path) -> dict:
    manifest = json.loads((out/'manifest.json').read_text())
    rows = load_validated_raw(out, manifest)
    diagnostics = {}
    for seed, data in rows.items():
        entries = []
        for e in range(2):
            for j in range(3):
                for k in range(3):
                    ids = data['strata']
                    mask = (ids[:, 0] == e) & (ids[:, 1] == j) & (ids[:, 2] == k)
                    maps = build_maps(dimer_rates(J_VALUES[j], .1, .2, K_VALUES[k]))
                    for name, mm in maps.items():
                        estimate = data[f'noiseless_prediction_{name}'][mask]
                        fallback = data[f'noiseless_fallback_{name}'][mask]
                        entries.append(noiseless_diagnostic(
                            name, mm, e, j, k, data['truth'][mask], estimate, fallback))
        diagnostics[str(seed)] = entries
    return {'metrics': summarize(rows, tuple(manifest['budgets'])),
            'noiseless_recovery': diagnostics, 'parallel_counterexample': alias_example()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('pilot', 'final'))
    p.add_argument('--out', type=Path)
    p.add_argument('--summarize', type=Path)
    args = p.parse_args()
    if args.summarize:
        if args.out or args.phase:
            p.error('--summarize is separate from --phase and --out')
        print(json.dumps(recompute(args.summarize), indent=2, allow_nan=False))
    else:
        if not args.phase or not args.out:
            p.error('--phase and --out are required')
        run(args.phase, args.out)


if __name__ == '__main__':
    main()
