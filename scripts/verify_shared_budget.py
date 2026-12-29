#!/usr/bin/env python3
"""Verify shared-calibration archives without Git or regenerated experiment runs.

Each inference is replayed only from its own stored reference and target
counts; bootstrap uncertainty resamples whole four-state blocks.  Hashes in
the manifest detect accidental changes but are not cryptographic signatures.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from scripts.verify_joint_budget import archive, close, compare_tree, counts, file_in, require, sha
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]


def source_status(expected, bath_digest, allowed):
    require(set(expected) == set(allowed), 'source hash list differs from expected')
    changed, missing = [], []
    for name in allowed:
        path = ROOT / name
        if not path.is_file():
            missing.append(name)
        elif sha(path) != expected[name]:
            changed.append(name)
    current = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    return {'changed': changed, 'missing': missing,
            'bath_rate_changed': current != bath_digest}


def block_ids(states):
    states = np.asarray(states)
    require(states.ndim == 4 and states.shape[1:] == (4, 4, 4), 'state block shape')
    identities = [hashlib.sha256(np.ascontiguousarray(state).tobytes()).digest()
                  for block in states for state in block]
    require(len(identities) == len(set(identities)), 'duplicate states within or between blocks')
    blocks = [hashlib.sha256(b''.join(identities[4*i:4*i+4])).digest()
              for i in range(len(states))]
    require(len(blocks) == len(set(blocks)), 'duplicate blocks')
    return set(identities), set(blocks)


def checked_forecast(data, label, target, J, k, *, slow=False):
    shape = target.shape[:-2]
    require(np.shape(J) == np.shape(k) == shape, label+' parameters shape')
    fitted = predict('seven', target.reshape(-1, 7, 4), np.ravel(J), np.ravel(k))
    close(data[label], fitted.time.reshape(shape), label)
    flags = data[label+'_fallback']
    require(flags.dtype == np.bool_ and np.array_equal(flags, fitted.fallback.reshape(shape)),
            label+' fallback')
    if slow:
        flat = target.reshape(-1, 7, 4)
        j, k = np.ravel(J), np.ravel(k)
        for i in sorted(set((0, len(flat)//2, len(flat)-1))):
            rates = dimer_rates(float(j[i]), .1, .2, float(k[i]))
            model = build_measurement_map(rates, protocol_cells('seven'))
            coords = model.estimate(flat[i], method='gls')
            fallback = np.max(np.abs(coords)) < 1e-12
            value = ((1/rates.singlet_triplet+1/rates.rank2)/2 if fallback
                     else threshold_time(coords, rates))
            close(np.ravel(data[label])[i], value, label+' scalar replay')
            require(bool(np.ravel(flags)[i]) == fallback, label+' scalar fallback')


def paired_block_bootstrap(groups, draws=10000, seed=153219):
    """Use common indices for all losses, resampling whole blocks per stratum."""
    require(bool(groups) and all(x.ndim == 2 and len(x) for x in groups), 'empty bootstrap strata')
    width = groups[0].shape[1]
    require(all(x.shape[1] == width and np.all(np.isfinite(x)) for x in groups), 'bootstrap data')
    rng = np.random.default_rng(seed)
    result = np.empty((draws, width))
    for start in range(0, draws, 128):
        size = min(128, draws-start)
        acc = np.zeros((size, width))
        for group in groups:
            idx = rng.integers(len(group), size=(size, len(group)))
            acc += group[idx].mean(axis=1)
        result[start:start+size] = acc / len(groups)
    return result


SEEDS = {'pilot': (153201,), 'final': (153211, 153212, 153213)}
PER_BIN = {'pilot': 4, 'final': 24}
SOURCES = ('scripts/dimer_shared_budget.py', 'scripts/dimer_joint_budget.py',
           'src/evaluation/dimer_generator.py', 'src/evaluation/dimer_recalibrated.py',
           'src/evaluation/dimer_measurements.py', 'src/physics/dimer_modes.py')
SCENARIOS = ('stable', 'drift')
METHODS = ('L', 'P', 'S')


def verify_cases(data, seed, n):
    require(np.shape(data['seed']) == () and int(data['seed']) == seed, 'seed mismatch')
    count = 9*n
    J, k = data['J'], data['k']
    strata, index, states = data['strata'], data['block_index'], data['states']
    require(J.shape == k.shape == (count,) and strata.shape == (count, 2)
            and index.shape == (count,) and states.shape == (count, 4, 4, 4), 'case shape')
    expected_strata = np.repeat(np.array([(j, q) for j in range(3) for q in range(3)]), n, axis=0)
    require(np.array_equal(strata, expected_strata) and np.array_equal(index, np.tile(np.arange(n), 9)),
            'case strata/index mismatch')
    for i, ((ji, ki), idx) in enumerate(zip(strata, index)):
        keys = (int(ji), int(ki), int(idx))
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, *keys)))
        close(J[i], .4+.8*(ji+rng.random())/3, 'seeded J', atol=1e-15, rtol=0)
        close(k[i], (ki+rng.random())/3, 'seeded k', atol=1e-15, rtol=0)
        for member in range(4):
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(51, *keys, member)))
            z = rng.standard_normal((4, 4))+1j*rng.standard_normal((4, 4))
            rho = z @ z.conj().T
            rho /= np.trace(rho)
            close(states[i, member], rho, 'seeded state', atol=1e-15, rtol=0)
    identities = block_ids(states)
    drift = np.array([-1., -1/3, 1/3, 1.])
    true_k = np.stack((np.broadcast_to(k[:, None], (count, 4)),
                       k[:, None]+.08*drift[None, :]*k[:, None]*(1-k[:, None])))
    close(data['true_k'], true_k, 'stable/drift k', atol=1e-15, rtol=0)
    j = np.broadcast_to(J[:, None], (count, 4))
    require(data['truth'].shape == (2, count, 4), 'truth shape')
    for scenario in range(2):
        expected = lifetimes(states.reshape(-1, 4, 4), j.ravel(), true_k[scenario].ravel())
        close(data['truth'][scenario], expected.reshape(count, 4), 'truth')
        for row, member in ((0, 0), (count//2, 1), (count-1, 3)):
            rates = dimer_rates(float(J[row]), .1, .2, float(true_k[scenario, row, member]))
            state = states[row, member]
            energy = ENERGY_BASIS.conj().T @ state @ ENERGY_BASIS
            close(data['truth'][scenario, row, member],
                  threshold_time(coherence_coordinates(energy), rates), 'scalar truth')
            model = build_measurement_map(rates, protocol_cells('seven'))
            close(probabilities('seven', state[None], J[row], true_k[scenario, row, member])[0],
                  model.probabilities(state), 'scalar probabilities', atol=2e-12)
    require(np.all(data['truth'] > 0), 'nonpositive truth')
    return identities


def verify_counts_and_predictions(data, seed):
    n = len(data['J'])
    shapes = {'reference_subset': (2, n, 4, 2, 4), 'reference_extra': (2, n, 4, 2, 4),
              'target_base': (2, n, 4, 7, 4), 'target_extra': (2, n, 4, 7, 4)}
    for key, shape in shapes.items():
        shots = {'reference_subset': [1575, 14175], 'reference_extra': [945, 8505],
                 'target_base': 5400, 'target_extra': 1350}[key]
        counts(data[key], shape, shots, key)
    # Check the per-target and per-block total, including the actual nested additions.
    require(1575+14175+945+8505 + 7*5400 == 63000, 'L/P budget')
    require(1575+14175 + 7*(5400+1350) == 63000, 'S budget')
    require(data['forecast'].shape == data['fallback'].shape == (2, 3, n, 4), 'forecast shape')
    require(data['estimates'].shape == (2, 3, n, 4, 2)
            and data['estimate_flags'].shape == (2, 3, n, 4, 3), 'estimate shape')
    require(data['fallback'].dtype == np.bool_ and data['estimate_flags'].dtype == np.bool_, 'flag dtype')
    J = np.broadcast_to(data['J'][:, None], (n, 4))
    for scenario in range(2):
        ref = data['reference_subset'][scenario]
        extra = data['reference_extra'][scenario]
        base = data['target_base'][scenario]
        addition = data['target_extra'][scenario]
        # Reconstruct each independently keyed multinomial stream: this catches
        # copying between members or scenarios, including valid-looking counts.
        jp, kp = J.ravel(), data['true_k'][scenario].ravel()
        pref = reference_probabilities(jp, kp, 160).reshape(n, 4, 2, 4)
        ptarget = probabilities('seven', data['states'].reshape(-1, 4, 4), jp, kp).reshape(n, 4, 7, 4)
        pref = np.maximum(pref, 0)
        pref /= pref.sum(axis=-1, keepdims=True)
        ptarget = np.maximum(ptarget, 0)
        ptarget /= ptarget.sum(axis=-1, keepdims=True)
        for row, ((ji, ki), block) in enumerate(zip(data['strata'], data['block_index'])):
            for member in range(4):
                keys = (int(ji), int(ki), int(block)*4+member)
                for key, tag, shots in (('reference_subset', 61, (1575, 14175)),
                                         ('reference_extra', 62, (945, 8505))):
                    for i in range(2):
                        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(tag, scenario, i, *keys)))
                        expected = rng.multinomial(shots[i], pref[row, member, i])
                        require(np.array_equal(data[key][scenario, row, member, i], expected),
                                f'{key}: wrong member/scenario stream')
                for key, tag, shots in (('target_base', 63, 5400), ('target_extra', 64, 1350)):
                    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(tag, scenario, *keys)))
                    expected = np.array([rng.multinomial(shots, p) for p in ptarget[row, member]])
                    require(np.array_equal(data[key][scenario, row, member], expected),
                            f'{key}: wrong member/scenario stream')
        estimates = (infer_generator(ref+extra, 160), infer_generator((ref+extra).sum(axis=1), 160),
                     infer_generator(ref.sum(axis=1), 160))
        for method, est in enumerate(estimates):
            pooled = method != 0
            j = np.broadcast_to(est.J[:, None], (n, 4)) if pooled else est.J
            k = np.broadcast_to(est.k[:, None], (n, 4)) if pooled else est.k
            close(data['estimates'][scenario, method], np.stack((j, k), axis=-1), 'estimates', atol=1e-12)
            flags = [getattr(est, key) for key in ('moment_clipped', 'J_boundary', 'k_boundary')]
            flags = [np.broadcast_to(x[:, None], (n, 4)) if pooled else x for x in flags]
            require(np.array_equal(data['estimate_flags'][scenario, method], np.stack(flags, axis=-1)),
                    'estimate flags')
            target = base+addition if method == 2 else base
            result = predict('seven', target.reshape(-1, 7, 4), j.ravel(), k.ravel())
            close(data['forecast'][scenario, method], result.time.reshape(n, 4), 'forecast')
            require(np.array_equal(data['fallback'][scenario, method], result.fallback.reshape(n, 4)),
                    'fallback')
            if scenario == 0:
                temp = {'p': data['forecast'][scenario, method],
                        'p_fallback': data['fallback'][scenario, method]}
                checked_forecast(temp, 'p', target, j, k, slow=True)


def verify_summary(rows, summary):
    groups, blocks = [], []
    for seed, data in rows.items():
        loss = np.abs(data['forecast']-data['truth'][:, None])
        require(np.all(np.isfinite(loss)), 'nonfinite loss')
        block_loss = loss.mean(axis=-1).transpose(2, 0, 1).reshape(len(data['J']), 6)
        blocks.append(block_loss)
        for si, scenario in enumerate(SCENARIOS):
            for mi, method in enumerate(METHODS):
                close(summary['cohort_mae'][str(seed)][f'{scenario}/{method}'],
                      loss[si, mi].mean(), 'cohort MAE')
        for j in range(3):
            for k in range(3):
                mask = (data['strata'][:, 0] == j) & (data['strata'][:, 1] == k)
                require(mask.any(), 'empty stratum')
                groups.append(block_loss[mask])
    require(summary['bootstrap'] == {'seed': 153219, 'draws': 10000,
        'unit': 'four-state block', 'strata': ['seed', 'J_bin', 'k_bin'],
        'common_resamples': 'stable, drift and all methods'}, 'bootstrap design')
    samples = paired_block_bootstrap(groups)
    all_blocks = np.concatenate(blocks)
    true = np.concatenate([d['truth'] for d in rows.values()], axis=1)
    forecasts = np.concatenate([d['forecast'] for d in rows.values()], axis=2)
    falls = np.concatenate([d['fallback'] for d in rows.values()], axis=2)
    estimates = np.concatenate([d['estimates'] for d in rows.values()], axis=2)
    flags = np.concatenate([d['estimate_flags'] for d in rows.values()], axis=2)
    true_j = np.concatenate([np.broadcast_to(d['J'][:, None], (len(d['J']), 4)) for d in rows.values()])
    true_k = np.concatenate([d['true_k'] for d in rows.values()], axis=1)
    for si, scenario in enumerate(SCENARIOS):
        for mi, method in enumerate(METHODS):
            error = forecasts[si, mi] - true[si]
            params = {}
            for pi, name in enumerate(('J', 'k')):
                delta = estimates[si, mi, :, :, pi] - (true_j if name == 'J' else true_k[si])
                params[name] = {'mae': float(np.abs(delta).mean()), 'bias': float(delta.mean()),
                                'boundary_fraction': float(flags[si, mi, :, :, pi+1].mean())}
            expected = {'n_states': int(error.size), 'mae': float(np.abs(error).mean()),
                        'bias': float(error.mean()), 'q90abs': float(np.quantile(np.abs(error), .9)),
                        'fallbacks': int(falls[si, mi].sum()),
                        'moment_clipped': int(flags[si, mi, :, :, 0].sum()), 'parameters': params,
                        'mae_ci95': np.quantile(samples[:, 3*si+mi], [.025, .975]).tolist()}
            compare_tree(expected, summary['methods'][scenario][method], 'method summary')
            for ki in range(3):
                selected = [np.abs(d['forecast'][si, mi]-d['truth'][si])
                            [d['strata'][:, 1] == ki] for d in rows.values()]
                close(summary['k_bin_mae'][str(ki)][f'{scenario}/{method}'],
                      np.concatenate(selected).mean(), 'k-bin MAE')
        for label, left, right in (('S_minus_L', 2, 0), ('P_minus_L', 1, 0), ('S_minus_P', 2, 1)):
            a, b = 3*si+left, 3*si+right
            delta = samples[:, a]-samples[:, b]
            expected = {'estimate': float((all_blocks[:, a]-all_blocks[:, b]).mean()),
                        'ci95': np.quantile(delta, [.025, .975]).tolist(),
                        'bonferroni_6_ci': np.quantile(delta, [.05/12, 1-.05/12]).tolist()}
            compare_tree(expected, summary['contrasts'][scenario][label], 'contrast '+label)
    for category, groupings in (
        ('cohort_parameters', [(str(seed), [(data, np.ones(len(data['J']), dtype=bool))])
                               for seed, data in rows.items()]),
        ('k_bin_parameters', [(str(ki), [(data, data['strata'][:, 1] == ki)
                                        for data in rows.values()]) for ki in range(3)]),
    ):
        for group, items in groupings:
            for si, scenario in enumerate(SCENARIOS):
                for mi, method in enumerate(METHODS):
                    for pi, name in enumerate(('J', 'k')):
                        errors, boundaries = [], []
                        for data, mask in items:
                            true_param = (np.broadcast_to(data['J'][:, None], (len(data['J']), 4))
                                          if name == 'J' else data['true_k'][si])
                            errors.append((data['estimates'][si, mi, :, :, pi]-true_param)[mask].ravel())
                            boundaries.append(data['estimate_flags'][si, mi, :, :, pi+1][mask].ravel())
                        errors = np.concatenate(errors)
                        expected = {'mae': float(np.abs(errors).mean()), 'bias': float(errors.mean()),
                                    'boundary_fraction': float(np.concatenate(boundaries).mean())}
                        compare_tree(expected, summary[category][group][scenario][method][name],
                                     category+'/'+group+'/'+scenario+'/'+method+'/'+name)
    require(summary['primary'] == 'stable/S_minus_L', 'primary contrast')


def verify_phase(root, phase, seen_states, seen_blocks):
    manifest = json.loads(file_in(root, 'manifest.json').read_text())
    constants = {'phase': phase, 'seeds': list(SEEDS[phase]), 'blocks_per_stratum_seed': PER_BIN[phase],
                 'scenario_order': list(SCENARIOS), 'method_order': list(METHODS),
                 'members_per_block': 4, 'budget_per_target': 63000, 'budget_per_block': 252000,
                 'delay': 160, 'reference_delay_first': .5, 'g': .1, 'theta': .2,
                 'reference_subset_per_state': [1575, 14175], 'reference_extra_per_state': [945, 8505],
                 'target_base_per_cell': 5400, 'target_extra_per_cell': 1350,
                 'block_shots': {'L_and_P_reference': 4*(1575+14175+945+8505),
                                 'L_and_P_target': 4*7*5400,
                                 'S_reference': 4*(1575+14175),
                                 'S_target': 4*7*(5400+1350)},
                 'shot_time_per_block': {'L': 4*(.5*2520+160*22680),
                                         'P': 4*(.5*2520+160*22680),
                                         'S': 4*(.5*1575+160*14175)},
                 'drift': {'formula': 'k_i=k+0.08*v_i*k*(1-k)', 'v': [-1., -1/3, 1/3, 1.]},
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
    result = {'status': 'passed', 'pilot': verify_phase(args.pilot, 'pilot', states, blocks)}
    if args.final:
        result['final'] = verify_phase(args.final, 'final', states, blocks)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
