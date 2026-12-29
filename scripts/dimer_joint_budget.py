#!/usr/bin/env python3
"""Pilot for jointly budgeting generator calibration and dimer readout.

The pilot selects candidates; final and grid runs require previously frozen
allocation constants. Paired target samples and reference samples are generated without
using the true crossing time. All counts have outcome order ++,+-,-+,--.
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

from src.evaluation.dimer_generator import (
    infer_generator, infer_single, reference_probabilities, single_probabilities,
)
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
SEED = 153101
BUDGET = 63000
PER_BIN = 32
FRACTIONS = (.2, .4, .6, .8)
RATIOS = (.1, .25, .5)
DELAYS = (20, 80, 160)
DESIGNS = ('five', 'seven', 'nine')


def rng_for(seed: int, *keys: int) -> np.random.Generator:
    """Independent keyed streams, addressed by physical case and purpose."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=keys))


def allocation(budget: int, fraction: float, ratio: float, cells: int) -> tuple[int, int, int]:
    """Return target shots per cell and reference shots, with no rounding loss."""
    total_ref = round(budget * fraction)
    n_first = round(total_ref * ratio)
    if (budget <= 0 or cells <= 0 or not 0 < fraction < 1 or not 0 < ratio < 1
            or not np.isclose(total_ref, budget * fraction, atol=1e-8, rtol=0)
            or not np.isclose(n_first, total_ref * ratio, atol=1e-8, rtol=0)
            or n_first <= 0 or total_ref - n_first <= 0
            or budget - total_ref < cells or (budget - total_ref) % cells):
        raise ValueError('allocation does not give positive integral shot counts')
    return (budget - total_ref) // cells, n_first, total_ref - n_first


def make_cases(seed: int, n: int, *, grid: bool = False) -> dict:
    """Generate independent mixed states and parameters for each keyed case."""
    if n <= 0:
        raise ValueError('n must be positive')
    j_rows, k_rows, states, strata, indices = [], [], [], [], []
    for ji in range(3):
        for ki in range(3):
            for i in range(n):
                if grid:
                    j, k = (.4, .8, 1.2)[ji], (0., .5, 1.)[ki]
                else:
                    random = rng_for(seed, 1, ji, ki, i)
                    j = .4 + .8 * (ji + random.random()) / 3
                    k = (ki + random.random()) / 3
                random = rng_for(seed, 2, ji, ki, i)
                z = random.standard_normal((4, 4)) + 1j * random.standard_normal((4, 4))
                rho = z @ z.conj().T
                states.append(rho / np.trace(rho))
                j_rows.append(j)
                k_rows.append(k)
                strata.append((ji, ki))
                indices.append(i)
    return {'J': np.asarray(j_rows), 'k': np.asarray(k_rows),
            'states': np.asarray(states), 'strata': np.asarray(strata, dtype=np.int8),
            'state_index': np.asarray(indices, dtype=np.int32)}


def sample_cells(probs: np.ndarray, shots: int, seed: int, strata: np.ndarray,
                 indices: np.ndarray, *keys: int) -> np.ndarray:
    """Multinomial samples with per-case streams and independently normalized cells."""
    probs = np.asarray(probs, dtype=float)
    if (probs.ndim != 3 or probs.shape[-1] != 4 or shots <= 0
            or len(probs) != len(strata) or len(probs) != len(indices)
            or np.any(~np.isfinite(probs)) or np.any(probs < -1e-10)
            or not np.allclose(probs.sum(axis=-1), 1, atol=1e-10, rtol=0)):
        raise ValueError('invalid shot probabilities or counts')
    probs = np.maximum(probs, 0)
    probs /= probs.sum(axis=-1, keepdims=True)
    result = np.empty(probs.shape, dtype=np.uint32)
    for row, (ji, ki) in enumerate(strata):
        random = rng_for(seed, *keys, int(ji), int(ki), int(indices[row]))
        for cell, p in enumerate(probs[row]):
            result[row, cell] = random.multinomial(shots, p)
    return result


def reduced_target_counts(name: str, cases: dict, budget: int, fraction: float,
                          seed: int, tag: int) -> np.ndarray:
    """Draw target shots shared by all arms with the same fractional budget."""
    cells = {'five': 5, 'seven': 7, 'nine': 9}[name]
    reduced, _, _ = allocation(budget, fraction, .5, cells)
    probs = probabilities(name, cases['states'], cases['J'], cases['k'])
    return sample_cells(probs, reduced, seed, cases['strata'], cases['state_index'],
                        10, tag, cells, 0)


def nested_target_counts(name: str, cases: dict, budget: int, fraction: float,
                         seed: int, tag: int) -> tuple[np.ndarray, np.ndarray]:
    """Return reduced and full target counts, with reduced shots nested in full."""
    cells = {'five': 5, 'seven': 7, 'nine': 9}[name]
    reduced, _, _ = allocation(budget, fraction, .5, cells)
    if budget % cells:
        raise ValueError('full budget does not divide equally among cells')
    extra = budget // cells - reduced
    base = reduced_target_counts(name, cases, budget, fraction, seed, tag)
    probs = probabilities(name, cases['states'], cases['J'], cases['k'])
    addition = sample_cells(probs, extra, seed, cases['strata'], cases['state_index'],
                            10, tag, cells, 1)
    return base, base + addition


def sample_references(cases: dict, budget: int, fraction: float, ratio: float,
                      delay: float, seed: int, tag: int) -> np.ndarray:
    """Draw one paired calibration shared by all target designs."""
    _, first, second = allocation(budget, fraction, ratio, 7)
    probs = reference_probabilities(cases['J'], cases['k'], delay)
    args = (seed, cases['strata'], cases['state_index'])
    ratio_key, delay_key = RATIOS.index(ratio), DELAYS.index(delay)
    a = sample_cells(probs[:, :1], first, *args, 31, tag, ratio_key)
    b = sample_cells(probs[:, 1:], second, *args, 32, tag, ratio_key, delay_key)
    return np.concatenate((a, b), axis=1)


def sample_single_reference(cases: dict, budget: int, fraction: float,
                            seed: int, tag: int) -> np.ndarray:
    """Independent one-cell reference at 0.5 using the same total share."""
    _, first, second = allocation(budget, fraction, .5, 7)
    probs = single_probabilities(cases['J'], cases['k'])[:, None, :]
    return sample_cells(probs, first + second, seed, cases['strata'],
                        cases['state_index'], 33, tag)[:, 0]


def acquisition_cost(name: str, target_per_cell: int, first: int,
                     second: int, delay: float) -> float:
    """Sum shots*time; five-cell readout has two cells delayed by 0.5."""
    if name not in DESIGNS or min(target_per_cell, first, second, delay) < 0:
        raise ValueError('invalid acquisition cost parameters')
    target_time = target_per_cell if name == 'five' else 0
    return float(target_time + .5 * first + delay * second)


def evaluate_paired_designs(cases: dict, budget: int, fraction: float,
                            reference_counts: np.ndarray, delay: float,
                            seed: int, tag: int,
                            single_counts: np.ndarray | None = None) -> dict:
    """Final-study primitive with shared references and nested target counts.

    It does not select a plan. The full-budget oracle knows the generator;
    reduced known and estimated versions use identical target counts.
    """
    refs = np.asarray(reference_counts)
    n = len(cases['J'])
    reference_total = round(budget * fraction)
    if (refs.shape != (n, 2, 4) or not np.issubdtype(refs.dtype, np.integer)
            or np.any(refs < 0) or not np.all(refs.sum(axis=(1, 2)) == reference_total)
            or np.any(refs.sum(axis=2) == 0)
            or not np.all(refs.sum(axis=2) == refs[0].sum(axis=1))):
        raise ValueError('invalid shared reference counts')
    estimates = infer_generator(refs, delay)
    first_shots, second_shots = (int(x) for x in refs[0].sum(axis=1))
    output = {'reference_counts': refs, 'J_hat': estimates.J, 'k_hat': estimates.k,
              'J_boundary': estimates.J_boundary, 'k_boundary': estimates.k_boundary,
              'moment_clipped': estimates.moment_clipped}
    for design in DESIGNS:
        reduced, full = nested_target_counts(design, cases, budget, fraction, seed, tag)
        output[design] = {'target_reduced': reduced, 'target_full': full,
                          'known_reduced': predict(design, reduced, cases['J'], cases['k']),
                          'estimated_reduced': predict(design, reduced, estimates.J, estimates.k),
                          'known_full': predict(design, full, cases['J'], cases['k']),
                          'shots_time_reduced': acquisition_cost(
                              design, int(reduced[0, 0].sum()), first_shots,
                              second_shots, delay),
                          'shots_time_full_known': acquisition_cost(
                              design, int(full[0, 0].sum()), 0, 0, delay)}
    if single_counts is not None:
        one = np.asarray(single_counts)
        if (one.shape != (n, 4) or not np.issubdtype(one.dtype, np.integer)
                or np.any(one < 0) or not np.all(one.sum(axis=1) == reference_total)):
            raise ValueError('invalid single-reference counts')
        estimate_one = infer_single(one)
        for design in ('five', 'seven'):
            output[design]['single_reference_estimated'] = predict(
                design, output[design]['target_reduced'], estimate_one.J, estimate_one.k)
            output[design]['single_reference_shots_time'] = acquisition_cost(
                design, int(output[design]['target_reduced'][0, 0].sum()),
                reference_total, 0, .5)
        output['single_reference_counts'] = one
        output['single_J_hat'], output['single_k_hat'] = estimate_one.J, estimate_one.k
        output['single_J_boundary'] = estimate_one.J_boundary
        output['single_k_boundary'] = estimate_one.k_boundary
        output['single_moment_clipped'] = estimate_one.moment_clipped
    return output


def pilot_arrays(seed: int = SEED, n: int = PER_BIN, budget: int = BUDGET) -> dict:
    """Generate the prespecified shared-sample candidate comparison."""
    cases = make_cases(seed, n)
    j, k = cases['J'], cases['k']
    truth = lifetimes(cases['states'], j, k)
    if not np.all(np.isfinite(truth) & (truth > 0)):
        raise ValueError('undefined truth; no cases are excluded')
    p_target = probabilities('seven', cases['states'], j, k)
    p_reference = [reference_probabilities(j, k, delay) for delay in DELAYS]
    if not all(np.array_equal(p_reference[0][:, 0], p[:, 0]) for p in p_reference):
        raise ValueError('first reference depends on the second delay')
    ncase = len(j)
    target = np.empty((len(FRACTIONS), ncase, 7, 4), dtype=np.uint32)
    first = np.empty((len(FRACTIONS), len(RATIOS), ncase, 4), dtype=np.uint32)
    second = np.empty((len(FRACTIONS), len(RATIOS), len(DELAYS), ncase, 4), dtype=np.uint32)
    shape = (len(FRACTIONS), len(RATIOS), len(DELAYS), ncase)
    j_hat, k_hat, forecast = (np.empty(shape, dtype=np.float64) for _ in range(3))
    fallback, clipped, j_boundary, k_boundary = (np.empty(shape, dtype=bool) for _ in range(4))
    for fi, fraction in enumerate(FRACTIONS):
        target_shots, _, _ = allocation(budget, fraction, RATIOS[0], 7)
        target[fi] = sample_cells(p_target, target_shots, seed, cases['strata'],
                                  cases['state_index'], 20, fi)
        for ri, ratio in enumerate(RATIOS):
            _, first_shots, second_shots = allocation(budget, fraction, ratio, 7)
            first[fi, ri] = sample_cells(p_reference[0][:, :1], first_shots, seed,
                                         cases['strata'], cases['state_index'], 21, fi, ri)[:, 0]
            for ti, delay in enumerate(DELAYS):
                second[fi, ri, ti] = sample_cells(
                    p_reference[ti][:, 1:], second_shots, seed, cases['strata'],
                    cases['state_index'], 22, fi, ri, ti)[:, 0]
                refs = np.stack((first[fi, ri], second[fi, ri, ti]), axis=1)
                estimated = infer_generator(refs, delay)
                result = predict('seven', target[fi], estimated.J, estimated.k)
                index = fi, ri, ti
                j_hat[index], k_hat[index], forecast[index] = estimated.J, estimated.k, result.time
                clipped[index] = estimated.moment_clipped
                j_boundary[index], k_boundary[index] = estimated.J_boundary, estimated.k_boundary
                fallback[index] = result.fallback
    if not (np.all(np.isfinite(j_hat)) and np.all(np.isfinite(k_hat))
            and np.all(np.isfinite(forecast)) and np.all(forecast > 0)):
        raise ValueError('nonfinite estimate or forecast; no cases may be excluded')
    return {**cases, 'truth': truth, 'target_counts': target, 'reference_first': first,
            'reference_second': second, 'J_hat': j_hat, 'k_hat': k_hat,
            'forecast': forecast, 'fallback': fallback, 'moment_clipped': clipped,
            'J_boundary': j_boundary, 'k_boundary': k_boundary}


def summarize(data: dict, budget: int = BUDGET) -> dict:
    """Score all 36 fixed candidates with deterministic tie breaking."""
    truth = data['truth']
    records = []
    for ti, delay in enumerate(DELAYS):
        for fi, fraction in enumerate(FRACTIONS):
            for ri, ratio in enumerate(RATIOS):
                idx = fi, ri, ti
                per_cell, first, second = allocation(budget, fraction, ratio, 7)
                error = data['forecast'][idx] - truth
                records.append({
                    'delay': delay, 'fraction': fraction, 'ratio': ratio,
                    'mae': float(np.mean(np.abs(error))), 'bias': float(np.mean(error)),
                    'fallbacks': int(np.sum(data['fallback'][idx])),
                    'J_boundary': int(np.sum(data['J_boundary'][idx])),
                    'k_boundary': int(np.sum(data['k_boundary'][idx])),
                    'moment_clipped': int(np.sum(data['moment_clipped'][idx])),
                    'shots': {'target_per_cell': per_cell, 'reference_01': first,
                              'reference_00': second, 'total': 7 * per_cell + first + second},
                    'shots_time': acquisition_cost('seven', per_cell, first, second, delay),
                })
    winner = min(records, key=lambda x: (x['mae'], x['delay'], x['fraction'], x['ratio']))
    early = min((x for x in records if x['delay'] <= 20),
                key=lambda x: (x['mae'], x['delay'], x['fraction'], x['ratio']))
    return {'candidates': records, 'winner': winner, 'early_winner': early}


def run_pilot(out: Path) -> None:
    """Reserve a new output directory before producing any pilot data."""
    out.mkdir(parents=True, exist_ok=False)
    data = pilot_arrays()
    archive = out / 'raw.npz'
    np.savez_compressed(archive, **data)
    paths = ('scripts/dimer_joint_budget.py', 'src/evaluation/dimer_generator.py',
             'src/evaluation/dimer_recalibrated.py', 'src/physics/dimer_modes.py',
             'src/evaluation/dimer_measurements.py')
    summary = summarize(data)
    summary['design'] = {'seed': SEED, 'budget': BUDGET, 'n_per_bin': PER_BIN,
                         'fractions': FRACTIONS, 'ratios': RATIOS, 'delays': DELAYS,
                         'generator_distribution': 'uniform within each 3x3 bin',
                         'state_distribution': 'normalized complex 4x4 Wishart',
                         'g': .1, 'theta': .2, 'reference_first_delay': .5,
                         'bath_rate_source_sha256': hashlib.sha256(
                             inspect.getsource(bath_rate).encode()).hexdigest(),
                         'target_cells': 7, 'counts_order': ['++', '+-', '-+', '--'],
                         'raw_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                         'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                           for p in paths},
                         'environment': {'python': platform.python_version(),
                                         'numpy': np.__version__, 'scipy': scipy.__version__}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


FINAL_SEEDS = {'final': (153111, 153112, 153113), 'grid': (153121, 153122, 153123)}
FINAL_BUDGETS = (6300, 63000)
METHODS = ('paid5', 'paid7', 'paid9', 'known_reduced5', 'known_reduced7',
           'known_reduced9', 'full5', 'full7', 'full9', 'early7', 'single7', 'single5')
CONTRASTS = (
    ('paid7_minus_full7', 'paid7', 'full7'),
    ('known_reduced7_minus_full7', 'known_reduced7', 'full7'),
    ('paid7_minus_known_reduced7', 'paid7', 'known_reduced7'),
    ('paid5_minus_paid9', 'paid5', 'paid9'),
    ('paid7_minus_paid9', 'paid7', 'paid9'),
    ('early7_minus_paid7', 'early7', 'paid7'),
    ('single7_minus_paid7', 'single7', 'paid7'),
    ('paid5_minus_full5', 'paid5', 'full5'),
    ('paid9_minus_full9', 'paid9', 'full9'),
)


def load_plan(path: Path) -> dict:
    """Require both prespecified pilot candidate plans; early must have T<=20."""
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict) or set(plan) != {'overall', 'early'}:
        raise ValueError('plan must contain exactly overall and early')
    for key in ('overall', 'early'):
        item = plan[key]
        if (not isinstance(item, dict) or set(item) != {'fraction', 'ratio', 'delay'}
                or item['fraction'] not in FRACTIONS or item['ratio'] not in RATIOS
                or item['delay'] not in DELAYS):
            raise ValueError('plan is not a prespecified pilot candidate')
    if plan['early']['delay'] > 20:
        raise ValueError('early plan must have delay <= 20')
    return plan


def final_seed(seed: int, n: int, plan: dict, *, grid: bool) -> dict:
    """Generate one seed after plans are frozen, pairing every design by case."""
    cases = make_cases(seed, n, grid=grid)
    truth = lifetimes(cases['states'], cases['J'], cases['k'])
    if not np.all(np.isfinite(truth) & (truth > 0)):
        raise ValueError('undefined truth; no cases are excluded')
    data = {**cases, 'truth': truth}
    for bi, budget in enumerate(FINAL_BUDGETS):
        spec = plan['overall']
        tag = 10 * bi + FRACTIONS.index(spec['fraction'])
        refs = sample_references(cases, budget, spec['fraction'], spec['ratio'],
                                 spec['delay'], seed, tag)
        one = sample_single_reference(cases, budget, spec['fraction'], seed, tag)
        paid = evaluate_paired_designs(
            cases, budget, spec['fraction'], refs, spec['delay'], seed, tag, one)
        spec = plan['early']
        early_tag = 10 * bi + FRACTIONS.index(spec['fraction'])
        early_refs = sample_references(cases, budget, spec['fraction'], spec['ratio'],
                                       spec['delay'], seed, early_tag)
        early_estimate = infer_generator(early_refs, spec['delay'])
        early_counts = reduced_target_counts('seven', cases, budget, spec['fraction'],
                                             seed, early_tag)
        early_prediction = predict('seven', early_counts, early_estimate.J, early_estimate.k)
        early = {'reference_counts': early_refs, 'J_hat': early_estimate.J,
                 'k_hat': early_estimate.k, 'J_boundary': early_estimate.J_boundary,
                 'k_boundary': early_estimate.k_boundary,
                 'moment_clipped': early_estimate.moment_clipped}
        results = {'overall': paid, 'early': early}
        prefix = f'b{budget}_'
        for name, result in results.items():
            data[prefix + name + '_references'] = result['reference_counts']
            for key in ('J_hat', 'k_hat', 'J_boundary', 'k_boundary', 'moment_clipped'):
                data[prefix + name + '_' + key] = result[key]
        data[prefix + 'single_references'] = paid['single_reference_counts']
        for key in ('J_hat', 'k_hat', 'J_boundary', 'k_boundary', 'moment_clipped'):
            data[prefix + 'single_' + key] = paid['single_' + key]
        for design in DESIGNS:
            number = {'five': '5', 'seven': '7', 'nine': '9'}[design]
            arm = paid[design]
            for label, field in (('paid', 'estimated_reduced'),
                                 ('known_reduced', 'known_reduced'), ('full', 'known_full')):
                result = arm[field]
                data[prefix + label + number] = result.time
                data[prefix + label + number + '_fallback'] = result.fallback
            data[prefix + 'target_reduced' + number] = arm['target_reduced']
            data[prefix + 'target_full' + number] = arm['target_full']
        for label, result in (('early7', early_prediction),
                              ('single7', paid['seven']['single_reference_estimated']),
                              ('single5', paid['five']['single_reference_estimated'])):
            data[prefix + label] = result.time
            data[prefix + label + '_fallback'] = result.fallback
        data[prefix + 'early_target_reduced7'] = early_counts
    return data


def paired_draws(losses: list[np.ndarray], rng: np.random.Generator,
                 draws: int, block: int = 128) -> np.ndarray:
    """Same whole-state resamples for every method, separately in each stratum."""
    if not losses or draws <= 0 or block <= 0:
        raise ValueError('bootstrap needs nonempty strata and positive draws')
    width = losses[0].shape[1]
    if any(x.ndim != 2 or not len(x) or x.shape[1] != width for x in losses):
        raise ValueError('invalid bootstrap loss strata')
    out = np.empty((draws, width))
    for start in range(0, draws, block):
        size = min(block, draws - start)
        total = np.zeros((size, width))
        for group in losses:
            index = rng.integers(len(group), size=(size, len(group)))
            total += group[index].mean(axis=1)
        out[start:start + size] = total / len(losses)
    return out


def summarize_final(rows: dict[int, dict], phase: str, *, draws: int = 10000) -> dict:
    """Paired bootstrap of all methods and nine prespecified contrasts."""
    summary = {}
    bootstrap_seed = 153119 if phase == 'final' else 153129
    joint_groups = []
    expected_size = None
    for data in (rows[seed] for seed in sorted(rows)):
        truth = data['truth']
        blocks = [np.column_stack([np.abs(data[f'b{b}_{m}'] - truth)
                                   for m in METHODS]) for b in FINAL_BUDGETS]
        joint = np.concatenate(blocks, axis=1)
        if not np.all(np.isfinite(joint)):
            raise ValueError('nonfinite loss; no cases excluded')
        for j in range(3):
            for k in range(3):
                mask = (data['strata'][:, 0] == j) & (data['strata'][:, 1] == k)
                group = joint[mask]
                if expected_size is None:
                    expected_size = len(group)
                if not len(group) or len(group) != expected_size:
                    raise ValueError('missing or unequal bootstrap stratum')
                joint_groups.append(group)
    all_draws = paired_draws(joint_groups, np.random.default_rng(bootstrap_seed), draws)
    for budget_index, budget in enumerate(FINAL_BUDGETS):
        prefix = f'b{budget}_'
        truth_parts, forecasts, flags, cohort, k_groups = [], [], [], {}, {}
        parameter = {'overall': [], 'early': [], 'single': []}
        for seed, data in sorted(rows.items()):
            truth = data['truth']
            prediction = np.column_stack([data[prefix + m] for m in METHODS])
            fallback = np.column_stack([data[prefix + m + '_fallback'] for m in METHODS])
            if (not len(truth) or prediction.shape != (len(truth), len(METHODS))
                    or not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(truth))):
                raise ValueError('nonfinite or missing data; no cases excluded')
            loss = np.abs(prediction - truth[:, None])
            truth_parts.append(truth)
            forecasts.append(prediction)
            flags.append(fallback)
            cohort[str(seed)] = {m: float(loss[:, i].mean()) for i, m in enumerate(METHODS)}
            for group_name in parameter:
                p = prefix + group_name + '_'
                parameter[group_name].append({
                    'seed': seed, 'k_bin': data['strata'][:, 1],
                    'J_error': data[p + 'J_hat'] - data['J'],
                    'k_error': data[p + 'k_hat'] - data['k'],
                    'J_boundary': data[p + 'J_boundary'],
                    'k_boundary': data[p + 'k_boundary'],
                })
            for k in range(3):
                k_groups.setdefault(str(k), []).append(loss[data['strata'][:, 1] == k])
        true = np.concatenate(truth_parts)
        pred = np.concatenate(forecasts)
        falls = np.concatenate(flags)
        loss = np.abs(pred - true[:, None])
        lo = budget_index * len(METHODS)
        samples = all_draws[:, lo:lo + len(METHODS)]
        methods = {}
        for i, name in enumerate(METHODS):
            methods[name] = {'n': len(true), 'mae': float(loss[:, i].mean()),
                             'bias': float((pred[:, i] - true).mean()),
                             'q90abs': float(np.quantile(loss[:, i], .9)),
                             'fallbacks': int(falls[:, i].sum()),
                             'mae_ci95': np.quantile(samples[:, i], [.025, .975]).tolist()}
        contrasts = {}
        for name, first, second in CONTRASTS:
            a, b = METHODS.index(first), METHODS.index(second)
            diff = samples[:, a] - samples[:, b]
            rec = {'estimate': float((loss[:, a] - loss[:, b]).mean()),
                   'ci95': np.quantile(diff, [.025, .975]).tolist()}
            if phase == 'final' and budget == 63000:
                rec['bonferroni_9_ci'] = np.quantile(diff, [.05 / 18, 1 - .05 / 18]).tolist()
            contrasts[name] = rec
        def parameter_metrics(chunks, k_bin=None):
            result = {}
            for par in ('J', 'k'):
                errors, boundaries = [], []
                for chunk in chunks:
                    mask = (np.ones(len(chunk['k_bin']), dtype=bool) if k_bin is None
                            else chunk['k_bin'] == k_bin)
                    errors.append(chunk[par + '_error'][mask])
                    boundaries.append(chunk[par + '_boundary'][mask])
                err = np.concatenate(errors)
                boundary = np.concatenate(boundaries)
                result[par] = {'mae': float(np.mean(np.abs(err))),
                               'bias': float(np.mean(err)),
                               'boundary_fraction': float(np.mean(boundary))}
            return result

        param_summary = {}
        for label, chunks in parameter.items():
            param_summary[label] = {
                'overall': parameter_metrics(chunks),
                'by_cohort': {str(x['seed']): parameter_metrics([x]) for x in chunks},
                'by_k_group': {str(k): parameter_metrics(chunks, k) for k in range(3)},
            }
        summary[str(budget)] = {
            'methods': methods, 'contrasts': contrasts, 'cohort_mae': cohort,
            'k_group_mae': {key: {m: float(np.concatenate(chunks)[:, i].mean())
                                  for i, m in enumerate(METHODS)}
                            for key, chunks in k_groups.items()},
            'parameter_estimation': param_summary,
        }
    return {'budgets': summary, 'bootstrap': {'seed': bootstrap_seed, 'draws': draws,
            'unit': 'entire state', 'strata': ['seed', 'J_bin', 'k_bin'],
            'common_resamples': 'all methods, contrasts and budgets'},
            'primary': 'paid7_minus_full7 at B=63000' if phase == 'final' else None}


def run_final(phase: str, out: Path, plan_path: Path) -> None:
    """Generate final or boundary-grid data only from an already frozen plan."""
    plan = load_plan(plan_path)
    plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    n = 96 if phase == 'final' else 32
    rows = {}
    archives = {}
    for seed in FINAL_SEEDS[phase]:
        rows[seed] = final_seed(seed, n, plan, grid=(phase == 'grid'))
        path = out / f'seed_{seed}.npz'
        np.savez_compressed(path, **rows[seed])
        archives[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = summarize_final(rows, phase)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    paths = ('scripts/dimer_joint_budget.py', 'src/evaluation/dimer_generator.py',
             'src/evaluation/dimer_recalibrated.py', 'src/evaluation/dimer_measurements.py',
             'src/physics/dimer_modes.py')
    costs = {}
    for budget in FINAL_BUDGETS:
        costs[str(budget)] = {}
        for arm, spec in plan.items():
            costs[str(budget)][arm] = {}
            designs = ('seven',) if arm == 'early' else DESIGNS
            for name in designs:
                cells = {'five': 5, 'seven': 7, 'nine': 9}[name]
                target, first, second = allocation(
                    budget, spec['fraction'], spec['ratio'], cells)
                entry = {'target_per_cell': target, 'reference_01': first,
                         'reference_00': second, 'total': cells * target + first + second,
                         'shots_time': acquisition_cost(name, target, first, second, spec['delay'])}
                if arm == 'overall':
                    entry['full_known_total'] = budget
                    entry['full_known_shots_time'] = acquisition_cost(
                        name, budget // cells, 0, 0, spec['delay'])
                    if name in ('five', 'seven'):
                        entry['single_reference_total'] = first + second
                        entry['single_reference_shots_time'] = acquisition_cost(
                            name, target, first + second, 0, .5)
                costs[str(budget)][arm][name] = entry
    manifest = {'phase': phase, 'plan': plan, 'plan_sha256': plan_digest,
                'allocation_and_shots_time': costs,
                'seeds': FINAL_SEEDS[phase], 'n_per_stratum_seed': n,
                'budgets': FINAL_BUDGETS, 'g': .1, 'theta': .2,
                'counts_outcome_order': ['++', '+-', '-+', '--'],
                'random_streams': 'SeedSequence keyed by seed, purpose, stratum and case',
                'generator_and_state': (
                    'fixed J=(.4,.8,1.2), k=(0,.5,1) grid; independent Wishart states'
                    if phase == 'grid' else
                    'independent uniform J/k per stratum and normalized complex Wishart state'),
                'reference_first_delay': .5,
                'clock_intensity': 1,
                'cases': 'grid boundary control' if phase == 'grid' else 'continuous stratified',
                'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                  for p in paths},
                'bath_rate_source_sha256': hashlib.sha256(
                    inspect.getsource(bath_rate).encode()).hexdigest(),
                'raw_sha256': archives,
                'summary_sha256': hashlib.sha256((out / 'summary.json').read_bytes()).hexdigest(),
                'environment': {'python': platform.python_version(),
                                'numpy': np.__version__, 'scipy': scipy.__version__}}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'final', 'grid'), required=True)
    parser.add_argument('--plan', type=Path, help='previously frozen overall and early plans')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'pilot':
        if args.plan:
            parser.error('pilot does not use a frozen plan')
        run_pilot(args.out)
    else:
        if not args.plan:
            parser.error('final and grid require a frozen --plan')
        run_final(args.phase, args.out, args.plan)


if __name__ == '__main__':
    main()
