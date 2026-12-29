#!/usr/bin/env python3
"""Independent checks of the count-only pooling decision and its evidence.

This verifier uses the reported reference tables and target counts, never
hidden physical parameters to choose the pooling rule. Archive manifests
supply integrity checks, not cryptographic signatures.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.verify_joint_budget import archive, close, compare_tree, counts, file_in, require, sha
from scripts.verify_shared_budget import (checked_forecast, paired_block_bootstrap,
                                          source_status, verify_cases)
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_recalibrated import predict, probabilities


def exact_small_p(successes, group_size=2):
    """Exhaustive conditional upper-tail p with ties for four tiny groups.

    This is an independent deterministic check of the conditional statistic;
    it is intentionally limited to at most 12 binary observations.
    """
    x = np.asarray(successes)
    require(x.shape == (4,) and np.issubdtype(x.dtype, np.integer), 'four integer counts required')
    require(isinstance(group_size, (int, np.integer)) and 0 < group_size <= 3,
            'small group size must be in [1,3]')
    require(np.all((x >= 0) & (x <= group_size)), 'invalid successes')
    n = 4*group_size
    total = int(x.sum())
    observed = int(np.sum((4*x-total)**2))
    exceed = cases = 0
    for positions in combinations(range(n), total):
        y = np.bincount(np.asarray(positions, dtype=int)//group_size, minlength=4)
        score = int(np.sum((4*y-total)**2))
        exceed += score >= observed
        cases += 1
    return exceed/cases


def conditional_test(reference_00, rng, draws=999):
    """Recompute the observed and Monte Carlo conditional p, ties included."""
    table = np.asarray(reference_00)
    require(table.shape == (4, 4) and np.issubdtype(table.dtype, np.integer)
            and np.all(table >= 0), 'invalid |00> reference table')
    table = table.astype(np.int64, copy=False)
    sizes = table.sum(axis=1)
    require(np.all(sizes == sizes[0]) and sizes[0] > 0, 'unequal or empty |00> tables')
    plus, minus = table[:, 0], table[:, 3]
    d = plus-minus
    statistic = int(np.sum((4*d-d.sum())**2))
    totals = np.array([plus.sum(), minus.sum(), (table[:, 1]+table[:, 2]).sum()], dtype=np.int64)
    remaining = np.tile(totals, (draws, 1))
    differences = np.empty((draws, 4), dtype=np.int64)
    for i in range(3):
        a, b, c = remaining.T
        x = rng.hypergeometric(a, b+c, int(sizes[0]))
        sample = int(sizes[0])-x
        y = np.zeros(draws, dtype=np.int64)
        active = sample > 0
        if np.any(active):
            y[active] = rng.hypergeometric(b[active], c[active], sample[active])
        z = sizes[0]-x-y
        differences[:, i] = x-y
        remaining -= np.column_stack((x, y, z))
    differences[:, 3] = remaining[:, 0]-remaining[:, 1]
    random_stat = np.sum((4*differences-differences.sum(axis=1, keepdims=True))**2, axis=1)
    exceed = int(np.count_nonzero(random_stat >= statistic))
    p = (1+exceed)/(draws+1)
    return statistic, exceed, p, (1+exceed)*20 > draws+1


SEEDS = {'pilot': (153301,), 'final': (153311, 153312, 153313)}
PER_BIN = {'pilot': 4, 'final': 32}
SCENARIOS = ('stable', 'drift')
METHODS = ('L', 'P', 'H')
SOURCES = ('scripts/dimer_pooling_control.py', 'src/evaluation/dimer_pooling.py',
           'scripts/dimer_shared_budget.py', 'scripts/dimer_joint_budget.py',
           'src/evaluation/dimer_generator.py', 'src/evaluation/dimer_recalibrated.py',
           'src/evaluation/dimer_measurements.py', 'src/physics/dimer_modes.py')


def verify_counts_and_predictions(data, seed):
    n = len(data['J'])
    refs, targets = data['references'], data['target_counts']
    counts(refs, (2, n, 4, 2, 4), [2520, 22680], 'references')
    counts(targets, (2, n, 4, 7, 4), 5400, 'targets')
    require(2520+22680+7*5400 == 63000 and 4*63000 == 252000, 'budget')
    require(data['forecast'].shape == data['fallback'].shape == (2, 3, n, 4), 'forecast shape')
    require(data['estimates'].shape == (2, 3, n, 4, 2) and
            data['estimate_flags'].shape == (2, 3, n, 4, 3), 'estimate shape')
    require(data['fallback'].dtype == data['estimate_flags'].dtype == np.bool_, 'flag dtype')
    for key in ('statistic', 'exceed', 'p_value', 'choose_L'):
        require(data[key].shape == (2, n), key+' shape')
    require(data['choose_L'].dtype == np.bool_, 'selection dtype')
    jtrue = np.broadcast_to(data['J'][:, None], (n, 4))
    for scenario in range(2):
        r, target = refs[scenario], targets[scenario]
        # Reconstruct keyed observations to identify cross-member or scenario mixing.
        j, k = jtrue.ravel(), data['true_k'][scenario].ravel()
        pref = reference_probabilities(j, k, 160).reshape(n, 4, 2, 4)
        pt = probabilities('seven', data['states'].reshape(-1, 4, 4), j, k).reshape(n, 4, 7, 4)
        pref = np.maximum(pref, 0)
        pref /= pref.sum(axis=-1, keepdims=True)
        pt = np.maximum(pt, 0)
        pt /= pt.sum(axis=-1, keepdims=True)
        local, pooled = infer_generator(r, 160), infer_generator(r.sum(axis=1), 160)
        for row, ((ji, ki), block) in enumerate(zip(data['strata'], data['block_index'])):
            for member in range(4):
                keys = (int(ji), int(ki), int(block)*4+member)
                for i, size in enumerate((2520, 22680)):
                    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(81+i, scenario, *keys)))
                    require(np.array_equal(r[row, member, i], rng.multinomial(size, pref[row, member, i])),
                            'reference stream mismatch')
                rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(83, scenario, *keys)))
                expected = np.array([rng.multinomial(5400, p) for p in pt[row, member]])
                require(np.array_equal(target[row, member], expected), 'target stream mismatch')
            rng = np.random.default_rng(np.random.SeedSequence(
                seed, spawn_key=(84, row)))
            statistic, exceed, p, pool = conditional_test(r[row, :, 1], rng)
            require(data['statistic'][scenario, row] == statistic and
                    data['exceed'][scenario, row] == exceed, 'conditional statistic or ties')
            close(data['p_value'][scenario, row], p, 'conditional p', atol=0, rtol=0)
            require(data['choose_L'][scenario, row] == (not pool), 'conditional choice')
        all_values = []
        for mi, estimate in enumerate((local, pooled)):
            shared = mi == 1
            jj = np.broadcast_to(estimate.J[:, None], (n, 4)) if shared else estimate.J
            kk = np.broadcast_to(estimate.k[:, None], (n, 4)) if shared else estimate.k
            params = np.stack((jj, kk), axis=-1)
            flags = [getattr(estimate, name) for name in ('moment_clipped', 'J_boundary', 'k_boundary')]
            flags = np.stack([np.broadcast_to(x[:, None], (n, 4)) if shared else x for x in flags], axis=-1)
            result = predict('seven', target.reshape(-1, 7, 4), jj.ravel(), kk.ravel())
            pred, fallback = result.time.reshape(n, 4), result.fallback.reshape(n, 4)
            close(data['estimates'][scenario, mi], params, 'reference estimates')
            require(np.array_equal(data['estimate_flags'][scenario, mi], flags), 'reference flags')
            close(data['forecast'][scenario, mi], pred, 'target forecast')
            require(np.array_equal(data['fallback'][scenario, mi], fallback), 'fallback')
            if scenario == 0:
                checked_forecast({'p': pred, 'p_fallback': fallback}, 'p', target, jj, kk, slow=True)
            all_values.append((params, flags, pred, fallback))
        choose = data['choose_L'][scenario]
        for key, index in (('estimates', 0), ('estimate_flags', 1), ('forecast', 2), ('fallback', 3)):
            left, right = all_values[0][index], all_values[1][index]
            mask = choose.reshape((n,)+(1,)*(left.ndim-1))
            expected = np.where(mask, left, right)
            if expected.dtype == np.bool_:
                require(np.array_equal(data[key][scenario, 2], expected), 'H '+key)
            else:
                close(data[key][scenario, 2], expected, 'H '+key)


def verify_summary(rows, summary):
    groups, blocks = [], []
    for seed, data in rows.items():
        loss = np.abs(data['forecast']-data['truth'][:, None])
        require(np.all(np.isfinite(loss)), 'nonfinite loss')
        per_block = loss.mean(axis=-1).transpose(2, 0, 1).reshape(len(data['J']), 6)
        blocks.append(per_block)
        for si, scenario in enumerate(SCENARIOS):
            for mi, method in enumerate(METHODS):
                close(summary['cohort_mae'][str(seed)][f'{scenario}/{method}'],
                      loss[si, mi].mean(), 'cohort MAE')
        for ji in range(3):
            for ki in range(3):
                mask = (data['strata'][:, 0] == ji) & (data['strata'][:, 1] == ki)
                require(mask.any(), 'empty bootstrap stratum')
                groups.append(per_block[mask])
    require(summary['bootstrap'] == {'seed': 153319, 'draws': 10000,
        'unit': 'four-state block', 'strata': ['seed', 'J_bin', 'k_bin'],
        'common_resamples': 'stable, drift and all methods'}, 'bootstrap design')
    samples = paired_block_bootstrap(groups, draws=10000, seed=153319)
    all_blocks = np.concatenate(blocks)
    truth = np.concatenate([d['truth'] for d in rows.values()], axis=1)
    forecast = np.concatenate([d['forecast'] for d in rows.values()], axis=2)
    fallback = np.concatenate([d['fallback'] for d in rows.values()], axis=2)
    choices = np.concatenate([d['choose_L'] for d in rows.values()], axis=1)
    for si, scenario in enumerate(SCENARIOS):
        expected = {'choose_L_blocks': int(choices[si].sum()), 'blocks': int(choices.shape[1]),
                    'choose_L_fraction': float(choices[si].mean())}
        compare_tree(expected, summary['selection'][scenario], 'selection fraction')
        for mi, method in enumerate(METHODS):
            err = forecast[si, mi]-truth[si]
            expected = {'n_states': int(err.size), 'mae': float(np.abs(err).mean()),
                        'bias': float(err.mean()), 'q90abs': float(np.quantile(np.abs(err), .9)),
                        'fallbacks': int(fallback[si, mi].sum())}
            compare_tree(expected, summary['methods'][scenario][method], 'method MAE')
            for ki in range(3):
                parts = [np.abs(d['forecast'][si, mi]-d['truth'][si])[d['strata'][:, 1] == ki]
                         for d in rows.values()]
                close(summary['k_bin_mae'][str(ki)][f'{scenario}/{method}'],
                      np.concatenate(parts).mean(), 'k-bin MAE')
        for name, other in (('H_minus_L', 0), ('H_minus_P', 1)):
            a, b = 3*si+2, 3*si+other
            delta = samples[:, a]-samples[:, b]
            expected = {'estimate': float((all_blocks[:, a]-all_blocks[:, b]).mean()),
                        'ci95': np.quantile(delta, [.025, .975]).tolist(),
                        'bonferroni_4_ci': np.quantile(delta, [.05/8, 1-.05/8]).tolist()}
            compare_tree(expected, summary['contrasts'][scenario][name], 'contrast '+name)


def verify_phase(root, phase, seen_states, seen_blocks):
    manifest = json.loads(file_in(root, 'manifest.json').read_text())
    constants = {'phase': phase, 'seeds': list(SEEDS[phase]), 'blocks_per_stratum_seed': PER_BIN[phase],
                 'scenario_order': list(SCENARIOS), 'method_order': list(METHODS),
                 'members_per_block': 4, 'budget_per_target': 63000, 'budget_per_block': 252000,
                 'reference_shots': [2520, 22680], 'target_per_cell': 5400,
                 'reference_first_delay': .5, 'delay': 160, 'g': .1, 'theta': .2,
                 'permutations': 999, 'permutation_seed_tag': 84,
                 'permutation_stream': 'rng_for(seed, 84, block_row), common to scenarios',
                 'selection': 'pool iff (1+exceed)/1000 > .05',
                 'drift': {'formula': 'k_i=k+0.08*v_i*k*(1-k)', 'v': [-1, -1/3, 1/3, 1]},
                 'count_order': ['++', '+-', '-+', '--']}
    for key, value in constants.items():
        compare_tree(value, manifest[key], phase+'/'+key)
    names = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    require(set(manifest['raw_sha256']) == names, phase+' archive list')
    summary_path = file_in(root, 'summary.json')
    require(sha(summary_path) == manifest['summary_sha256'], phase+' summary hash')
    rows = {}
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        data = archive(root, name, manifest['raw_sha256'][name])
        identities, blocks = verify_cases(data, seed, PER_BIN[phase])
        require(not identities.intersection(seen_states) and not blocks.intersection(seen_blocks),
                phase+' duplicate or overlapping blocks')
        seen_states.update(identities)
        seen_blocks.update(blocks)
        verify_counts_and_predictions(data, seed)
        rows[seed] = data
    verify_summary(rows, json.loads(summary_path.read_text()))
    return {'sources': source_status(manifest['source_sha256'], manifest['bath_rate_source_sha256'], SOURCES),
            'blocks': sum(len(data['J']) for data in rows.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be a new file')
    states, blocks = set(), set()
    report = {'status': 'passed', 'pilot': verify_phase(args.pilot, 'pilot', states, blocks)}
    if args.final:
        report['final'] = verify_phase(args.final, 'final', states, blocks)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
