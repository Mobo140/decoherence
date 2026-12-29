#!/usr/bin/env python3
"""Shared calibration for four mixed dimer states under a fixed block budget.

Each block has four targets. L fits each reference separately, P pools the
same 40% references, and S pools nested 25% references and uses additional
target shots. Stable and drift scenarios share states but have independent
shot streams. Inference is retrospective and consumes counts alone.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from scripts.dimer_joint_budget import make_cases, paired_draws, rng_for, sample_cells
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (153201,), 'final': (153211, 153212, 153213)}
N_PER_BIN = {'pilot': 4, 'final': 24}
SCENARIOS = ('stable', 'drift')
METHODS = ('L', 'P', 'S')
DELAY = 160
BUDGET = 63000
SUBSET = (1575, 14175)
EXTRA_REFERENCE = (945, 8505)
TARGET_BASE = 5400
TARGET_EXTRA = 1350
DRIFT = np.array([-1., -1/3, 1/3, 1.])


def blocks_for(seed: int, n: int) -> dict:
    """Independent 3x3-stratified generators and four Wishart states each."""
    base = make_cases(seed, n)
    states = np.empty((len(base['J']), 4, 4, 4), dtype=complex)
    for row, (ji, ki) in enumerate(base['strata']):
        for member in range(4):
            rng = rng_for(seed, 51, int(ji), int(ki), int(base['state_index'][row]), member)
            z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
            rho = z @ z.conj().T
            states[row, member] = rho / np.trace(rho)
    return {'J': base['J'], 'k': base['k'], 'strata': base['strata'],
            'block_index': base['state_index'], 'states': states}


def block_parameters(blocks: dict) -> tuple[np.ndarray, np.ndarray]:
    """True physical parameters for simulation, never passed to inference."""
    j = np.broadcast_to(blocks['J'][:, None], (len(blocks['J']), 4))
    k = np.broadcast_to(blocks['k'][:, None], j.shape)
    drifted = k + .08 * DRIFT[None, :] * k * (1 - k)
    return j, np.stack((k, drifted))


def infer_from_counts(reference_subset: np.ndarray, reference_extra: np.ndarray,
                      target_base: np.ndarray, target_extra: np.ndarray) -> dict:
    """Predict L/P/S only from measured tables, with no scenario or truth input."""
    subset, extra = np.asarray(reference_subset), np.asarray(reference_extra)
    base, addition = np.asarray(target_base), np.asarray(target_extra)
    if (subset.ndim != 4 or subset.shape[1:] != (4, 2, 4) or extra.shape != subset.shape
            or base.shape != (len(subset), 4, 7, 4) or addition.shape != base.shape
            or any(not np.issubdtype(x.dtype, np.integer) or np.any(x < 0)
                   for x in (subset, extra, base, addition))):
        raise ValueError('invalid block count shapes or values')
    if (np.any(subset > np.asarray(SUBSET)[None, None, :, None])
            or np.any(extra > np.asarray(EXTRA_REFERENCE)[None, None, :, None])
            or np.any(base > TARGET_BASE) or np.any(addition > TARGET_EXTRA)
            or not np.all(subset.sum(axis=-1) == SUBSET)
            or not np.all(extra.sum(axis=-1) == EXTRA_REFERENCE)
            or not np.all(base.sum(axis=-1) == TARGET_BASE)
            or not np.all(addition.sum(axis=-1) == TARGET_EXTRA)):
        raise ValueError('invalid block shot totals')
    subset, extra, base, addition = (
        x.astype(np.int64, copy=False) for x in (subset, extra, base, addition))
    full = subset + extra
    local = infer_generator(full, DELAY)
    pooled = infer_generator(full.sum(axis=1), DELAY)
    shared = infer_generator(subset.sum(axis=1), DELAY)
    forecasts, fallback, estimates, flags = [], [], [], []
    for estimate, target, pool in ((local, base, False), (pooled, base, True),
                                   (shared, base + addition, True)):
        j = np.broadcast_to(estimate.J[:, None], (len(base), 4)) if pool else estimate.J
        k = np.broadcast_to(estimate.k[:, None], (len(base), 4)) if pool else estimate.k
        result = predict('seven', target.reshape(-1, 7, 4), j.ravel(), k.ravel())
        forecasts.append(result.time.reshape(-1, 4))
        fallback.append(result.fallback.reshape(-1, 4))
        estimates.append(np.stack((j, k), axis=-1))
        flag = []
        for field in ('moment_clipped', 'J_boundary', 'k_boundary'):
            value = getattr(estimate, field)
            flag.append(np.broadcast_to(value[:, None], j.shape) if pool else value)
        flags.append(np.stack(flag, axis=-1))
    forecast = np.stack(forecasts)
    if not np.all(np.isfinite(forecast) & (forecast > 0)):
        raise ValueError('invalid forecast; no targets excluded')
    return {'forecast': forecast, 'fallback': np.stack(fallback),
            'estimates': np.stack(estimates), 'estimate_flags': np.stack(flags)}


def generate_seed(seed: int, n: int) -> dict:
    """Generate keyed state blocks and nested observations, no postselection."""
    blocks = blocks_for(seed, n)
    j, true_k = block_parameters(blocks)
    nb = len(j)
    strata = np.repeat(blocks['strata'], 4, axis=0)
    index = (blocks['block_index'][:, None] * 4 + np.arange(4)).ravel()
    states = blocks['states'].reshape(-1, 4, 4)
    parts = {key: [] for key in ('truth', 'reference_subset', 'reference_extra',
                                  'target_base', 'target_extra', 'forecast',
                                  'fallback', 'estimates', 'estimate_flags')}
    for scenario in range(2):
        jflat, kflat = j.ravel(), true_k[scenario].ravel()
        truth = lifetimes(states, jflat, kflat).reshape(nb, 4)
        if not np.all(np.isfinite(truth) & (truth > 0)):
            raise ValueError('invalid truth; no targets excluded')
        pref = reference_probabilities(jflat, kflat, DELAY)
        ptarget = probabilities('seven', states, jflat, kflat)
        args = (seed, strata, index)
        rsmall = np.concatenate([
            sample_cells(pref[:, i:i+1], SUBSET[i], *args, 61, scenario, i)
            for i in range(2)], axis=1).reshape(nb, 4, 2, 4)
        rextra = np.concatenate([
            sample_cells(pref[:, i:i+1], EXTRA_REFERENCE[i], *args, 62, scenario, i)
            for i in range(2)], axis=1).reshape(nb, 4, 2, 4)
        target = sample_cells(ptarget, TARGET_BASE, *args, 63, scenario).reshape(nb, 4, 7, 4)
        addition = sample_cells(ptarget, TARGET_EXTRA, *args, 64, scenario).reshape(nb, 4, 7, 4)
        inferred = infer_from_counts(rsmall, rextra, target, addition)
        for key, value in {'truth': truth, 'reference_subset': rsmall,
                           'reference_extra': rextra, 'target_base': target,
                           'target_extra': addition, **inferred}.items():
            parts[key].append(value)
    return {'seed': np.asarray(seed, dtype=np.int64), **blocks, 'true_k': true_k,
            **{name: np.stack(value) for name, value in parts.items()}}


def validate_seed(data: dict, seed: int, n: int) -> None:
    """Check keyed identities, truths, budgets and predictions without new shots."""
    expected = blocks_for(seed, n)
    if int(data['seed']) != seed:
        raise ValueError('wrong seed')
    for key in ('J', 'k', 'strata', 'block_index'):
        if not np.array_equal(data[key], expected[key]):
            raise ValueError(f'wrong case parameter or identity: {key}')
    if not np.allclose(data['states'], expected['states'], rtol=0, atol=1e-14):
        raise ValueError('wrong states')
    j, expected_k = block_parameters(expected)
    if not np.array_equal(data['true_k'], expected_k):
        raise ValueError('wrong stable or drift parameters')
    for scenario in range(2):
        truth = lifetimes(expected['states'].reshape(-1, 4, 4), j.ravel(),
                          expected_k[scenario].ravel()).reshape(-1, 4)
        if (not np.all(np.isfinite(truth)) or
                not np.allclose(truth, data['truth'][scenario], rtol=0, atol=1e-10)):
            raise ValueError('wrong truth')
        actual = infer_from_counts(*(data[key][scenario] for key in (
            'reference_subset', 'reference_extra', 'target_base', 'target_extra')))
        for key, values in actual.items():
            archived = data[key][scenario]
            if values.dtype == bool:
                equal = np.array_equal(values, archived)
            else:
                equal = np.allclose(values, archived, rtol=0, atol=1e-10)
            if not equal:
                raise ValueError(f'wrong count-derived {key}')


def summarize(rows: dict[int, dict], *, draws: int = 10000) -> dict:
    """Six paired effects and method intervals resampling complete four-state blocks."""
    groups, blocks, cohort, kbin = [], [], {}, {}
    expected_group_size = None
    for seed, data in sorted(rows.items()):
        truth = data['truth'][:, None, :, :]
        loss = np.abs(data['forecast'] - truth)
        if not np.all(np.isfinite(loss)):
            raise ValueError('nonfinite loss; no exclusions')
        per_block = loss.mean(axis=-1).transpose(2, 0, 1).reshape(len(data['J']), 6)
        blocks.append(per_block)
        cohort[str(seed)] = {f'{scenario}/{method}': float(loss[si, mi].mean())
                             for si, scenario in enumerate(SCENARIOS)
                             for mi, method in enumerate(METHODS)}
        for ji in range(3):
            for ki in range(3):
                mask = (data['strata'][:, 0] == ji) & (data['strata'][:, 1] == ki)
                size = int(mask.sum())
                if expected_group_size is None:
                    expected_group_size = size
                if not size or size != expected_group_size:
                    raise ValueError('missing or unequal bootstrap stratum')
                groups.append(per_block[mask])
        for ki in range(3):
            mask = data['strata'][:, 1] == ki
            kbin.setdefault(str(ki), []).append(per_block[mask])
    samples = paired_draws(groups, np.random.default_rng(153219), draws)
    all_blocks = np.concatenate(blocks)
    all_truth = np.concatenate([d['truth'] for d in rows.values()], axis=1)
    all_forecast = np.concatenate([d['forecast'] for d in rows.values()], axis=2)
    all_fallback = np.concatenate([d['fallback'] for d in rows.values()], axis=2)
    true_j = np.concatenate([np.broadcast_to(d['J'][:, None], (len(d['J']), 4))
                             for d in rows.values()])
    true_k = np.concatenate([d['true_k'] for d in rows.values()], axis=1)
    estimates = np.concatenate([d['estimates'] for d in rows.values()], axis=2)
    flag = np.concatenate([d['estimate_flags'] for d in rows.values()], axis=2)
    methods, contrasts = {}, {}
    for si, scenario in enumerate(SCENARIOS):
        methods[scenario], contrasts[scenario] = {}, {}
        for mi, method in enumerate(METHODS):
            errors = all_forecast[si, mi] - all_truth[si]
            par = {}
            for pi, name in enumerate(('J', 'k')):
                actual = true_j if name == 'J' else true_k[si]
                delta = estimates[si, mi, :, :, pi] - actual
                par[name] = {'mae': float(np.abs(delta).mean()), 'bias': float(delta.mean()),
                             'boundary_fraction': float(flag[si, mi, :, :, pi + 1].mean())}
            methods[scenario][method] = {
                'n_states': int(errors.size), 'mae': float(np.abs(errors).mean()),
                'mae_ci95': np.quantile(samples[:, si * 3 + mi], [.025, .975]).tolist(),
                'bias': float(errors.mean()), 'q90abs': float(np.quantile(np.abs(errors), .9)),
                'fallbacks': int(all_fallback[si, mi].sum()),
                'moment_clipped': int(flag[si, mi, :, :, 0].sum()), 'parameters': par}
        for label, left, right in (('S_minus_L', 2, 0), ('P_minus_L', 1, 0), ('S_minus_P', 2, 1)):
            a, b = si * 3 + left, si * 3 + right
            draw = samples[:, a] - samples[:, b]
            contrasts[scenario][label] = {
                'estimate': float((all_blocks[:, a] - all_blocks[:, b]).mean()),
                'ci95': np.quantile(draw, [.025, .975]).tolist(),
                'bonferroni_6_ci': np.quantile(draw, [.05 / 12, 1 - .05 / 12]).tolist()}
    def parameter_group(items):
        """Summarize physical-parameter errors over the selected whole blocks."""
        report = {}
        for si, scenario in enumerate(SCENARIOS):
            report[scenario] = {}
            for mi, method in enumerate(METHODS):
                report[scenario][method] = {}
                for pi, name in enumerate(('J', 'k')):
                    errors, boundaries = [], []
                    for data, mask in items:
                        if name == 'J':
                            truth = np.broadcast_to(data['J'][:, None], (len(data['J']), 4))
                        else:
                            truth = data['true_k'][si]
                        errors.append((data['estimates'][si, mi, :, :, pi] - truth)[mask].ravel())
                        boundaries.append(data['estimate_flags'][si, mi, :, :, pi + 1][mask].ravel())
                    error = np.concatenate(errors)
                    boundary = np.concatenate(boundaries)
                    report[scenario][method][name] = {
                        'mae': float(np.abs(error).mean()), 'bias': float(error.mean()),
                        'boundary_fraction': float(boundary.mean())}
        return report

    cohort_parameters = {
        str(seed): parameter_group([(data, np.ones(len(data['J']), dtype=bool))])
        for seed, data in sorted(rows.items())}
    k_bin_parameters = {
        str(k): parameter_group([(data, data['strata'][:, 1] == k)
                                 for data in rows.values()]) for k in range(3)}
    return {'methods': methods, 'contrasts': contrasts, 'cohort_mae': cohort,
            'cohort_parameters': cohort_parameters, 'k_bin_parameters': k_bin_parameters,
            'k_bin_mae': {key: {f'{s}/{m}': float(np.concatenate(chunks)[:, si*3+mi].mean())
                                for si, s in enumerate(SCENARIOS) for mi, m in enumerate(METHODS)}
                          for key, chunks in kbin.items()},
            'primary': 'stable/S_minus_L',
            'bootstrap': {'seed': 153219, 'draws': draws, 'unit': 'four-state block',
                          'strata': ['seed', 'J_bin', 'k_bin'],
                          'common_resamples': 'stable, drift and all methods'}}


def run(phase: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    rows, hashes = {}, {}
    for seed in SEEDS[phase]:
        data = generate_seed(seed, N_PER_BIN[phase])
        validate_seed(data, seed, N_PER_BIN[phase])
        rows[seed] = data
        path = out / f'seed_{seed}.npz'
        np.savez_compressed(path, **data)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = summarize(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    sources = ('scripts/dimer_shared_budget.py', 'scripts/dimer_joint_budget.py',
               'src/evaluation/dimer_generator.py', 'src/evaluation/dimer_recalibrated.py',
               'src/evaluation/dimer_measurements.py', 'src/physics/dimer_modes.py')
    manifest = {
        'phase': phase, 'seeds': SEEDS[phase], 'blocks_per_stratum_seed': N_PER_BIN[phase],
        'scenario_order': SCENARIOS, 'method_order': METHODS, 'members_per_block': 4,
        'budget_per_target': BUDGET, 'budget_per_block': 4 * BUDGET, 'delay': DELAY,
        'block_shots': {
            'L_and_P_reference': 4 * (sum(SUBSET) + sum(EXTRA_REFERENCE)),
            'L_and_P_target': 4 * 7 * TARGET_BASE,
            'S_reference': 4 * sum(SUBSET),
            'S_target': 4 * 7 * (TARGET_BASE + TARGET_EXTRA)},
        'reference_delay_first': .5, 'g': .1, 'theta': .2,
        'shot_time_per_block': {
            'L': 4 * ((SUBSET[0] + EXTRA_REFERENCE[0]) * .5
                      + (SUBSET[1] + EXTRA_REFERENCE[1]) * DELAY),
            'P': 4 * ((SUBSET[0] + EXTRA_REFERENCE[0]) * .5
                      + (SUBSET[1] + EXTRA_REFERENCE[1]) * DELAY),
            'S': 4 * (SUBSET[0] * .5 + SUBSET[1] * DELAY)},
        'reference_subset_per_state': SUBSET, 'reference_extra_per_state': EXTRA_REFERENCE,
        'target_base_per_cell': TARGET_BASE, 'target_extra_per_cell': TARGET_EXTRA,
        'drift': {'formula': 'k_i=k+0.08*v_i*k*(1-k)', 'v': DRIFT.tolist()},
        'count_order': ['++', '+-', '-+', '--'],
        'random_streams': 'independent keyed by seed, scenario, block, member, and purpose',
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
        'bath_rate_source_sha256': hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest(),
        'raw_sha256': hashes,
        'summary_sha256': hashlib.sha256((out / 'summary.json').read_bytes()).hexdigest(),
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'final'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.phase, args.out)


if __name__ == '__main__':
    main()
