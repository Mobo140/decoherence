#!/usr/bin/env python3
"""Precommitted counts-only choice between separate and pooled calibration."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from scripts.dimer_joint_budget import paired_draws, rng_for, sample_cells
from scripts.dimer_shared_budget import block_parameters, blocks_for
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_pooling import pooling_test
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (153301,), 'final': (153311, 153312, 153313)}
N_PER_BIN = {'pilot': 4, 'final': 32}
SCENARIOS = ('stable', 'drift')
METHODS = ('L', 'P', 'H')
BUDGET = 63000
REFERENCE = (2520, 22680)
TARGET = 5400
DELAY = 160
PERMUTATIONS = 999


def infer_from_counts(references: np.ndarray, targets: np.ndarray, *, seed: int) -> dict:
    """Infer and select all four forecasts using only observed count tables."""
    refs, target = np.asarray(references), np.asarray(targets)
    n = len(refs)
    if (refs.shape != (n, 4, 2, 4) or target.shape != (n, 4, 7, 4)
            or any(not np.issubdtype(x.dtype, np.integer) or np.any(x < 0)
                   for x in (refs, target))
            or np.any(refs > np.asarray(REFERENCE)[None, None, :, None])
            or np.any(target > TARGET)
            or not np.all(refs.sum(axis=-1) == REFERENCE)
            or not np.all(target.sum(axis=-1) == TARGET)):
        raise ValueError('invalid calibration or target counts')
    refs = refs.astype(np.int64, copy=False)
    target = target.astype(np.int64, copy=False)
    local = infer_generator(refs, DELAY)
    pooled = infer_generator(refs.sum(axis=1), DELAY)
    forecasts, fallbacks, estimates, flags = [], [], [], []
    for fitted, shared in ((local, False), (pooled, True)):
        j = np.broadcast_to(fitted.J[:, None], (n, 4)) if shared else fitted.J
        k = np.broadcast_to(fitted.k[:, None], (n, 4)) if shared else fitted.k
        result = predict('seven', target.reshape(-1, 7, 4), j.ravel(), k.ravel())
        forecasts.append(result.time.reshape(n, 4))
        fallbacks.append(result.fallback.reshape(n, 4))
        estimates.append(np.stack((j, k), axis=-1))
        flag = []
        for name in ('moment_clipped', 'J_boundary', 'k_boundary'):
            value = getattr(fitted, name)
            flag.append(np.broadcast_to(value[:, None], (n, 4)) if shared else value)
        flags.append(np.stack(flag, axis=-1))
    tests = [pooling_test(refs[i, :, 1], rng_for(seed, 84, i), PERMUTATIONS)
             for i in range(n)]
    choose_l = np.asarray([not t.choose_pool for t in tests])
    forecasts.append(np.where(choose_l[:, None], forecasts[0], forecasts[1]))
    fallbacks.append(np.where(choose_l[:, None], fallbacks[0], fallbacks[1]))
    estimates.append(np.where(choose_l[:, None, None], estimates[0], estimates[1]))
    flags.append(np.where(choose_l[:, None, None], flags[0], flags[1]))
    forecast = np.stack(forecasts)
    if not np.all(np.isfinite(forecast) & (forecast > 0)):
        raise ValueError('invalid forecast; no targets excluded')
    return {'forecast': forecast, 'fallback': np.stack(fallbacks),
            'estimates': np.stack(estimates), 'estimate_flags': np.stack(flags),
            'statistic': np.asarray([t.statistic for t in tests], dtype=np.int64),
            'exceed': np.asarray([t.exceed for t in tests], dtype=np.int32),
            'p_value': np.asarray([t.p_value for t in tests]), 'choose_L': choose_l}


def generate_seed(seed: int, n: int) -> dict:
    """Draw independent blocks with stable and drifted observations."""
    blocks = blocks_for(seed, n)
    j, true_k = block_parameters(blocks)
    nb = len(j)
    strata = np.repeat(blocks['strata'], 4, axis=0)
    index = (blocks['block_index'][:, None] * 4 + np.arange(4)).ravel()
    states = blocks['states'].reshape(-1, 4, 4)
    keys = ('truth', 'references', 'target_counts', 'forecast', 'fallback',
            'estimates', 'estimate_flags', 'statistic', 'exceed', 'p_value', 'choose_L')
    parts = {key: [] for key in keys}
    for scenario in range(2):
        jflat, kflat = j.ravel(), true_k[scenario].ravel()
        truth = lifetimes(states, jflat, kflat).reshape(nb, 4)
        if not np.all(np.isfinite(truth) & (truth > 0)):
            raise ValueError('invalid truth; no states excluded')
        ref_prob = reference_probabilities(jflat, kflat, DELAY)
        target_prob = probabilities('seven', states, jflat, kflat)
        args = (seed, strata, index)
        references = np.concatenate([
            sample_cells(ref_prob[:, i:i+1], REFERENCE[i], *args, 81 + i, scenario)
            for i in range(2)], axis=1).reshape(nb, 4, 2, 4)
        target = sample_cells(target_prob, TARGET, *args, 83, scenario).reshape(nb, 4, 7, 4)
        inference = infer_from_counts(references, target, seed=seed)
        for name, value in {'truth': truth, 'references': references,
                            'target_counts': target, **inference}.items():
            parts[name].append(value)
    return {'seed': np.asarray(seed, dtype=np.int64), **blocks, 'true_k': true_k,
            **{name: np.stack(value) for name, value in parts.items()}}


def validate_seed(data: dict, seed: int, n: int) -> None:
    """Recheck identities, truth, totals, all decisions and forecasts."""
    expected = blocks_for(seed, n)
    if int(data['seed']) != seed:
        raise ValueError('wrong seed')
    for key in ('J', 'k', 'strata', 'block_index'):
        if not np.array_equal(data[key], expected[key]):
            raise ValueError(f'wrong case parameter or identity: {key}')
    if not np.allclose(data['states'], expected['states'], rtol=0, atol=1e-14):
        raise ValueError('wrong states')
    j, k = block_parameters(expected)
    if not np.array_equal(data['true_k'], k):
        raise ValueError('wrong true generator')
    for scenario in range(2):
        truth = lifetimes(expected['states'].reshape(-1, 4, 4), j.ravel(),
                          k[scenario].ravel()).reshape(-1, 4)
        if not np.allclose(truth, data['truth'][scenario], rtol=0, atol=1e-10):
            raise ValueError('wrong truth')
        result = infer_from_counts(data['references'][scenario],
                                   data['target_counts'][scenario], seed=seed)
        for key, value in result.items():
            other = data[key][scenario]
            if value.dtype.kind in 'biu':
                equal = np.array_equal(value, other)
            else:
                equal = np.allclose(value, other, rtol=0, atol=1e-10)
            if not equal:
                raise ValueError(f'wrong counts-derived {key}')


def summarize(rows: dict[int, dict], *, draws: int = 10000) -> dict:
    """Bootstrap four fixed comparisons using common whole-block resamples."""
    groups, blocks, cohort, kbin = [], [], {}, {}
    expected_size = None
    for seed, data in sorted(rows.items()):
        loss = np.abs(data['forecast'] - data['truth'][:, None])
        if not np.all(np.isfinite(loss)):
            raise ValueError('nonfinite loss; no exclusions')
        per_block = loss.mean(axis=-1).transpose(2, 0, 1).reshape(len(data['J']), 6)
        blocks.append(per_block)
        cohort[str(seed)] = {f'{s}/{m}': float(loss[si, mi].mean())
                             for si, s in enumerate(SCENARIOS) for mi, m in enumerate(METHODS)}
        for ji in range(3):
            for ki in range(3):
                mask = (data['strata'][:, 0] == ji) & (data['strata'][:, 1] == ki)
                size = int(mask.sum())
                if expected_size is None:
                    expected_size = size
                if not size or size != expected_size:
                    raise ValueError('missing or unequal bootstrap stratum')
                groups.append(per_block[mask])
        for ki in range(3):
            kbin.setdefault(str(ki), []).append(per_block[data['strata'][:, 1] == ki])
    samples = paired_draws(groups, np.random.default_rng(153319), draws)
    pooled = np.concatenate(blocks)
    truths = np.concatenate([d['truth'] for d in rows.values()], axis=1)
    forecasts = np.concatenate([d['forecast'] for d in rows.values()], axis=2)
    flags = np.concatenate([d['fallback'] for d in rows.values()], axis=2)
    chooses = np.concatenate([d['choose_L'] for d in rows.values()], axis=1)
    methods, contrasts, selections = {}, {}, {}
    for si, scenario in enumerate(SCENARIOS):
        methods[scenario], contrasts[scenario] = {}, {}
        selections[scenario] = {'choose_L_blocks': int(chooses[si].sum()),
                                'blocks': int(chooses.shape[1]),
                                'choose_L_fraction': float(chooses[si].mean())}
        for mi, method in enumerate(METHODS):
            error = forecasts[si, mi] - truths[si]
            methods[scenario][method] = {
                'n_states': int(error.size), 'mae': float(np.abs(error).mean()),
                'bias': float(error.mean()), 'q90abs': float(np.quantile(np.abs(error), .9)),
                'fallbacks': int(flags[si, mi].sum())}
        for label, other in (('H_minus_L', 0), ('H_minus_P', 1)):
            left, right = si * 3 + 2, si * 3 + other
            delta = samples[:, left] - samples[:, right]
            contrasts[scenario][label] = {
                'estimate': float((pooled[:, left] - pooled[:, right]).mean()),
                'ci95': np.quantile(delta, [.025, .975]).tolist(),
                'bonferroni_4_ci': np.quantile(delta, [.05 / 8, 1 - .05 / 8]).tolist()}
    return {'methods': methods, 'contrasts': contrasts, 'selection': selections,
            'cohort_mae': cohort,
            'k_bin_mae': {key: {f'{s}/{m}': float(np.concatenate(chunks)[:, si*3+mi].mean())
                                for si, s in enumerate(SCENARIOS) for mi, m in enumerate(METHODS)}
                          for key, chunks in kbin.items()},
            'bootstrap': {'seed': 153319, 'draws': draws, 'unit': 'four-state block',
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
    (out / 'summary.json').write_text(json.dumps(summarize(rows), indent=2, allow_nan=False) + '\n')
    sources = ('scripts/dimer_pooling_control.py', 'src/evaluation/dimer_pooling.py',
               'scripts/dimer_shared_budget.py', 'scripts/dimer_joint_budget.py',
               'src/evaluation/dimer_generator.py', 'src/evaluation/dimer_recalibrated.py',
               'src/evaluation/dimer_measurements.py', 'src/physics/dimer_modes.py')
    manifest = {
        'phase': phase, 'seeds': SEEDS[phase], 'blocks_per_stratum_seed': N_PER_BIN[phase],
        'scenario_order': SCENARIOS, 'method_order': METHODS, 'members_per_block': 4,
        'budget_per_target': BUDGET, 'budget_per_block': 4 * BUDGET,
        'reference_shots': REFERENCE, 'target_per_cell': TARGET,
        'reference_first_delay': .5, 'delay': DELAY, 'g': .1, 'theta': .2,
        'permutations': PERMUTATIONS, 'permutation_seed_tag': 84,
        'permutation_stream': 'rng_for(seed, 84, block_row), common to scenarios',
        'selection': 'pool iff (1+exceed)/1000 > .05',
        'drift': {'formula': 'k_i=k+0.08*v_i*k*(1-k)', 'v': [-1, -1/3, 1/3, 1]},
        'count_order': ['++', '+-', '-+', '--'],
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
