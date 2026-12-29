#!/usr/bin/env python3
"""Independent numerical witnesses and archive checks for preparation readout.

``--theory`` checks principal-block reconstruction and two-setting aliases.
``--root DIR`` checks a generated paired H archive and primary contrasts.
Numerical examples illustrate, but do not replace, the general proof.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

from src.evaluation.dimer_measurements import protocol_cells
from src.evaluation.dimer_preparation_readout import (estimate_depolarized, four_setting_cells)
from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I2 = np.eye(2)
AXES = np.eye(3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def joint(rho, a, b):
    """Independent direct Born rule, outcomes (++,+-,-+,--)."""
    aa = np.einsum('i,ijk->jk', a, PAULI)
    bb = np.einsum('i,ijk->jk', b, PAULI)
    return np.array([np.trace(rho @ np.kron((I2+s*aa)/2, (I2+t*bb)/2)).real
                     for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def block_epsilon(probabilities):
    """Recover 4 lambda_min from the computational |01>,|10> block."""
    p = np.asarray(probabilities, dtype=float)
    if p.shape[-2:] != (4, 4) or np.any(~np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError('need four finite joint probability tables')
    if not np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0):
        raise ValueError('joint probabilities must sum to one')
    c = p[..., 0]-p[..., 1]-p[..., 2]+p[..., 3]
    diag1, diag2 = p[..., 2, 1], p[..., 2, 2]
    real = (c[..., 0]+c[..., 1])/4
    imag_abs = abs(c[..., 3]+(c[..., 0]-c[..., 1])/2)/2
    lower = (diag1+diag2-np.sqrt((diag1-diag2)**2+4*(real**2+imag_abs**2)))/2
    return 4*lower


def direct_lifetime(rho, rates):
    """Independent bracketed l1 root using explicit scalar decay modes."""
    e = ENERGY_BASIS.conj().T @ np.asarray(rho) @ ENERGY_BASIS
    return direct_coordinate_lifetime(e[np.triu_indices(4, 1)], rates)


def direct_coordinate_lifetime(z, rates):
    z = np.asarray(z, dtype=complex)
    if z.shape != (6,) or not np.isfinite(z).all() or np.max(abs(z)) == 0:
        return float('nan')
    z = z/np.max(abs(z))
    threshold = np.sum(abs(z))/np.e
    def value(t):
        es = np.exp(-rates.singlet_triplet*t)
        e1, e2 = np.exp(-rates.rank1*t), np.exp(-rates.rank2*t)
        x = ((e1+e2)*z[3]+(e1-e2)*z[5])/2
        y = ((e1-e2)*z[3]+(e1+e2)*z[5])/2
        return float(es*np.sum(abs(z[:3])) + abs(x) + e2*abs(z[4]) + abs(y) - threshold)
    hi = 1/max(rates.rank1, rates.rank2, rates.singlet_triplet)
    while value(hi) > 0:
        hi *= 2
        if not np.isfinite(hi):
            return float('nan')
    return float(brentq(value, 0., hi, xtol=1e-11))


def pure_state(theta, axis):
    """(exp(-i theta n.sigma/2) tensor I)|S>."""
    axis = np.asarray(axis, dtype=float)
    axis = axis/np.linalg.norm(axis)
    U = np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*np.einsum('i,ijk->jk', axis, PAULI)
    vector = np.kron(U, I2) @ ENERGY_BASIS[:, 0]
    return np.outer(vector, vector.conj())


def sphere(angles):
    polar, azimuth = angles
    return np.array([np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth), np.cos(polar)])


def correlation(rho, a, b):
    p = joint(rho, a, b)
    return float(p[0]-p[1]-p[2]+p[3])


def witness_record(first, second, pairs, rates):
    return {'min_eigenvalues': [float(np.linalg.eigvalsh(rho).min()) for rho in (first, second)],
            'max_joint_law_difference': float(max(np.max(abs(joint(first, a, b)-joint(second, a, b)))
                                                   for a, b in pairs)),
            'threshold_times': [direct_lifetime(rho, rates) for rho in (first, second)]}


def two_setting_witnesses():
    rates = dimer_rates(.8, .1, .2, .5)
    normalize = lambda v: np.asarray(v, dtype=float)/np.linalg.norm(v)
    a = normalize([1, 1, .4])
    b = normalize([-.3, .2, 1])
    c = normalize([.2, 1, -.3])
    d = normalize([1, -.4, .3])
    pairs = ((a, b), (c, d))
    angles = np.array([1., .8])
    first = pure_state(np.pi, sphere(angles))
    target = np.array([correlation(first, x, y) for x, y in pairs])
    fit = root(lambda z: np.array([correlation(pure_state(np.pi-.08, sphere(z)), x, y)
                                  for x, y in pairs])-target, angles, tol=1e-12)
    if not fit.success or np.max(abs(fit.fun)) > 1e-10:
        raise ValueError('generic two-setting continuation did not converge')
    generic = witness_record(first, pure_state(np.pi-.08, sphere(fit.x)), pairs, rates)
    symmetric = [np.outer(x, y)+np.outer(y, x)-2*np.dot(x, y)*np.eye(3)/3 for x, y in pairs]
    generic['symmetric_dyad_rank_mod_identity'] = int(np.linalg.matrix_rank(np.asarray(symmetric).reshape(2, 9)))
    generic['directions'] = [[x.tolist(), y.tolist()] for x, y in pairs]
    # Swapped axes have the same symmetric dyad and opposite antisymmetric part.
    a, b, phi = AXES[0], AXES[1], .65
    axis0 = np.array([np.cos(phi), np.sin(phi), 0.])
    first = pure_state(np.pi, axis0)
    target = correlation(first, a, b)
    def residual(x):
        axis = np.array([np.cos(x), np.sin(x), 0.])
        return correlation(pure_state(np.pi-.08, axis), a, b)-target
    phi1 = brentq(residual, phi-.2, phi+.2, xtol=1e-14)
    second = pure_state(np.pi-.08, np.array([np.cos(phi1), np.sin(phi1), 0.]))
    swapped = witness_record(first, second, ((a, b), (b, a)), rates)
    swapped['directions'] = [[a.tolist(), b.tolist()], [b.tolist(), a.tolist()]]
    return {'rate_rank2_inverse': 1/rates.rank2, 'generic': generic, 'swapped': swapped}


def parallel_depolarized_alias():
    rates = dimer_rates(.8, .1, .2, .5)
    axis = np.ones(3)/np.sqrt(3)
    mixed = .9*pure_state(np.pi, axis)+.1*np.eye(4)/4
    pure = pure_state(np.arccos(-.95), axis)
    return witness_record(mixed, pure, [(a, a) for a in AXES], rates)


def reconstruction_check(n=128, shots=63000, seed=152740):
    """Check independent principal blocks against direct states and module output."""
    rng = np.random.default_rng(seed)
    cells = four_setting_cells()
    errors_ideal, errors_module_ideal, errors_module_noisy, minimum = [], [], [], []
    for _ in range(n):
        v = rng.normal(size=4)+1j*rng.normal(size=4)
        v /= np.linalg.norm(v)
        epsilon = float(rng.uniform(0, .5))
        rho = (1-epsilon)*np.outer(v, v.conj()) + epsilon*np.eye(4)/4
        probabilities = np.array([joint(rho, a, b) for a, b, _ in cells])
        direct = float(block_epsilon(probabilities))
        estimate = estimate_depolarized(probabilities*shots)
        counts = np.array([rng.multinomial(shots, p) for p in probabilities])
        noisy_direct = float(block_epsilon(counts/counts.sum(axis=-1, keepdims=True)))
        noisy_estimate = estimate_depolarized(counts)
        errors_ideal.append(abs(direct-epsilon))
        errors_module_ideal.append(abs(direct-float(estimate.e_raw)))
        errors_module_noisy.append(abs(noisy_direct-float(noisy_estimate.e_raw)))
        minimum.append(float(np.linalg.eigvalsh(rho).min()))
    return {'n': n, 'shots_per_cell': shots, 'seed': seed,
            'max_ideal_error_vs_true': max(errors_ideal),
            'max_ideal_difference_vs_module': max(errors_module_ideal),
            'max_noisy_difference_vs_module': max(errors_module_noisy),
            'minimum_density_eigenvalue': min(minimum)}


def theory():
    return {'principal_block': reconstruction_check(),
            'two_setting_pure_examples': two_setting_witnesses(),
            'parallel_depolarized_alias': parallel_depolarized_alias(),
            'scope': 'Numerical witnesses support but do not replace the general theorem or uniform impossibility proof.'}


def independent_bootstrap(strata, seed, draws=5000):
    """Independent equal-stratum paired bootstrap, using whole base states."""
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for values in strata:
        indices = rng.integers(0, len(values), size=(draws, len(values)))
        boot += np.mean(values[indices], axis=1)/len(strata)
    return {'estimate': float(np.mean([x.mean() for x in strata])),
            'interval': np.quantile(boot, [.025, .975]).tolist(),
            'n': int(sum(len(x) for x in strata)),
            'stratum_sizes': [len(x) for x in strata], 'draws': draws}


def coordinate_lifetime(coords, rates):
    coords = np.asarray(coords, dtype=float)
    return direct_coordinate_lifetime(coords[:6]+1j*coords[6:], rates)


def verify_archive(folder):
    """Verify design, paired identities, raw counts, all forecasts and primary."""
    from src.evaluation.dimer_measurements import build_measurement_map, pure_coordinates
    from src.evaluation.dimer_preparation_readout import estimate_known_depolarization

    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    phases = {'pilot': ([152791], 12), 'final': ([152801, 152802, 152803], 96)}
    phase = manifest['phase']
    if (phase not in phases or (manifest['seeds'], manifest['n_per_stratum']) != phases[phase]
            or manifest['control_seed'] != 152790 or manifest['control_n_per_stratum'] != 2048
            or manifest['g'] != .1 or manifest['theta'] != .2 or manifest['eta'] != 1.
            or manifest['schema'] != 'dimer_preparation_readout_v1'
            or manifest['levels'] != [0., .1, .3] or manifest['budgets'] != [6300, 63000]
            or manifest['J'] != [.4, .8, 1.2] or manifest['k'] != [0., .5, 1.]
            or manifest['designs'] != ['three', 'four', 'seven', 'nine']
            or manifest['methods'] != ['three_pure', 'three_known', 'four', 'seven', 'nine']
            or manifest['primary'] != '63000/0.1/four_minus_three_pure'
            or manifest['bootstrap_seed'] != 152809 or manifest['bootstrap_resamples'] != 5000):
        raise ValueError('unexpected study design')
    expected_cells = {'three': ['XX', 'YY', 'ZZ'], 'four': ['XX', 'YY', 'ZZ', 'UV'],
                      'seven': ['XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV'],
                      'nine': [a+b for a in 'XYZ' for b in 'XYZ']}
    if manifest['cells'] != expected_cells or manifest['outcomes'] != ['++', '+-', '-+', '--']:
        raise ValueError('cell or outcome ordering differs')
    expected_files = ['control.npz'] + [f'seed_{seed}.npz' for seed in manifest['seeds']]
    if set(manifest['raw_sha256']) != set(expected_files):
        raise ValueError('unexpected raw archive names')
    for name in expected_files:
        if digest(folder/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'archive hash mismatch: {name}')
    source_files = {'scripts/dimer_preparation_readout.py',
                    'src/evaluation/dimer_preparation_readout.py',
                    'src/evaluation/dimer_measurements.py', 'src/physics/dimer_modes.py',
                    'scripts/verify_dimer_evidence.py'}
    if set(manifest['source_sha256']) != source_files:
        raise ValueError('unexpected study source files')
    for name, expected in manifest['source_sha256'].items():
        source = (ROOT/name).resolve()
        if not source.is_relative_to(ROOT) or digest(source) != expected:
            raise ValueError(f'study source hash mismatch: {name}')
    actual_bath = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    if actual_bath != manifest['bath_rate_source_sha256']:
        raise ValueError('bath-rate source hash mismatch')
    if digest(folder/'summary.json') != manifest['summary_sha256']:
        raise ValueError('summary hash mismatch')
    summary = json.loads((folder/'summary.json').read_text())
    with np.load(folder/'control.npz', allow_pickle=False) as archive:
        control = {key: archive[key] for key in archive.files}
    strata = np.array([(j, k) for j in range(3) for k in range(3)])
    if (not np.array_equal(control['strata'], strata)
            or control['truth'].shape != (9, manifest['control_n_per_stratum'])
            or not np.isfinite(control['truth']).all() or np.any(control['truth'] <= 0)
            or not np.array_equal(control['median'], np.median(control['truth'], axis=1))):
        raise ValueError('invalid independent control')
    n = manifest['n_per_stratum']
    primary_strata, interaction_strata = [], []
    max_truth_error = max_invariance_error = max_eps_error = max_pred_error = 0.
    checked_cells = checked_predictions = 0
    for seed in manifest['seeds']:
        with np.load(folder/f'seed_{seed}.npz', allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        if (not np.array_equal(data['strata'], np.repeat(strata, n, axis=0))
                or not np.array_equal(data['state_index'], np.tile(np.arange(n), 9))
                or data['pure_states'].shape != (9*n, 4) or data['truth'].shape != (9*n, 3)
                or not np.isfinite(data['pure_states']).all() or not np.isfinite(data['truth']).all()
                or np.any(data['truth'] <= 0)
                or not np.allclose(np.linalg.norm(data['pure_states'], axis=-1), 1, atol=1e-12, rtol=0)):
            raise ValueError('invalid paired IDs, pure states or truth')
        for method in manifest['methods']:
            errors = data[f'noiseless_error_{method}']
            if errors.shape != (9*n, 3):
                raise ValueError('invalid noiseless-error shape')
            if method == 'three_pure':
                if (not np.isfinite(errors[:, 0]).all() or np.any(errors[:, 0] > 1e-7)
                        or not np.isnan(errors[:, 1:]).all()):
                    raise ValueError('invalid pure-only noiseless diagnostics')
            elif not np.isfinite(errors).all() or np.any(errors > 1e-7):
                raise ValueError('invalid noiseless diagnostics')
        epsilon_error = data['noiseless_error_epsilon']
        if epsilon_error.shape != (9*n, 3) or not np.isfinite(epsilon_error).all() or np.any(epsilon_error > 1e-7):
            raise ValueError('invalid noiseless epsilon diagnostics')
        for budget in manifest['budgets']:
            for design in manifest['designs']:
                c = data[f'counts_b{budget}_{design}']
                if c.shape != (9*n, 3, len(expected_cells[design]), 4):
                    raise ValueError('invalid full count array shape')
            for method in manifest['methods']:
                if (data[f'prediction_b{budget}_{method}'].shape != (9*n, 3)
                        or data[f'fallback_b{budget}_{method}'].shape != (9*n, 3)):
                    raise ValueError('invalid full prediction or mask shape')
            for name in ('epsilon_raw', 'epsilon_hat'):
                if data[f'{name}_b{budget}'].shape != (9*n, 3):
                    raise ValueError('invalid full epsilon array shape')
        for j, J in enumerate(manifest['J']):
            for k, K in enumerate(manifest['k']):
                sl = slice((j*3+k)*n, (j*3+k+1)*n)
                rates = dimer_rates(J, .1, .2, K)
                vectors = data['pure_states'][sl]
                base = vectors[..., :, None]*vectors[..., None, :].conj()
                truth = data['truth'][sl]
                maps = {name: build_measurement_map(rates, four_setting_cells() if name == 'four'
                                                     else protocol_cells(name)) for name in manifest['designs']}
                for ei, epsilon in enumerate(manifest['levels']):
                    states = (1-epsilon)*base + epsilon*np.eye(4)/4
                    independent = np.asarray([direct_lifetime(rho, rates) for rho in states])
                    max_truth_error = max(max_truth_error, float(np.max(abs(independent-truth[:, ei]))))
                    max_invariance_error = max(max_invariance_error, float(np.max(abs(independent-truth[:, 0]))))
                    for bi, budget in enumerate(manifest['budgets']):
                        counts = {}
                        for di, design in enumerate(manifest['designs']):
                            counts[design] = data[f'counts_b{budget}_{design}'][sl, ei]
                            cell_num = len(maps[design].cells)
                            c = counts[design]
                            if (c.shape != (n, cell_num, 4) or not np.issubdtype(c.dtype, np.integer)
                                    or np.any(c < 0) or not np.all(c.sum(axis=-1) == budget//cell_num)):
                                raise ValueError('invalid shot-count shape or normalization')
                            # Replay the original per-cell streams using direct projectors.
                            probs = np.asarray([[joint(rho, a, b) for a, b, _ in maps[design].cells]
                                                for rho in states])
                            probs = np.clip(probs, 0, 1)
                            probs /= probs.sum(axis=-1, keepdims=True)
                            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(21, j, k, ei, di, bi)))
                            replay = np.asarray([rng.multinomial(budget//cell_num, p)
                                                 for p in probs.reshape(-1, 4)]).reshape(c.shape)
                            if not np.array_equal(replay, c):
                                raise ValueError('shot replay disagrees with saved counts')
                            checked_cells += n*cell_num
                        four = estimate_depolarized(counts['four'])
                        independent_e = block_epsilon(counts['four']/counts['four'].sum(axis=-1, keepdims=True))
                        max_eps_error = max(max_eps_error, float(np.max(abs(independent_e-four.e_raw))),
                                            float(np.max(abs(independent_e-data[f'epsilon_raw_b{budget}'][sl, ei]))))
                        if not np.allclose(np.clip(independent_e, 0, .5), data[f'epsilon_hat_b{budget}'][sl, ei], atol=1e-12, rtol=0):
                            raise ValueError('clipped epsilon mismatch')
                        coords = {'three_pure': pure_coordinates(counts['three']),
                                  'three_known': estimate_known_depolarization(counts['three'], epsilon).coords,
                                  'four': four.coords,
                                  'seven': maps['seven'].estimate(counts['seven'], method='gls'),
                                  'nine': maps['nine'].estimate(counts['nine'], method='gls')}
                        median = control['median'][j*3+k]
                        for method, matrix in coords.items():
                            if matrix.shape != (n, 12):
                                raise ValueError('invalid estimated coordinate shape')
                            values = np.asarray([coordinate_lifetime(row, rates) for row in matrix])
                            invalid = ~np.isfinite(matrix).all(axis=1) | (np.max(abs(matrix), axis=1) <= 1e-12)
                            invalid |= ~np.isfinite(values) | (values <= 0)
                            values[invalid] = median
                            saved = data[f'prediction_b{budget}_{method}'][sl, ei]
                            flags = data[f'fallback_b{budget}_{method}'][sl, ei]
                            if flags.shape != (n,) or flags.dtype != bool or not np.array_equal(flags, invalid):
                                raise ValueError('forecast fallback mask mismatch')
                            max_pred_error = max(max_pred_error, float(np.max(abs(values-saved))))
                            checked_predictions += n
                four_errors = abs(data['prediction_b63000_four'][sl]-truth)
                three_errors = abs(data['prediction_b63000_three_pure'][sl]-truth)
                delta = four_errors-three_errors
                primary_strata.append(delta[:, 1])
                interaction_strata.append(delta[:, 1]-delta[:, 0])
    actual = independent_bootstrap(primary_strata, 152809)
    interaction = independent_bootstrap(interaction_strata, 152809)
    recorded = summary['budgets']['63000']['levels']['0.1']['paired']['four_minus_three_pure']
    recorded_interaction = summary['budgets']['63000']['interaction_0.1_minus_0']['four_minus_three_pure']
    for real, saved in ((actual, recorded), (interaction, recorded_interaction)):
        if (not np.isclose(real['estimate'], saved['estimate'], rtol=0, atol=1e-10)
                or not np.allclose(real['interval'], saved['interval'], rtol=0, atol=1e-10)
                or real['n'] != saved['n'] or real['stratum_sizes'] != saved['stratum_sizes']
                or real['draws'] != saved['draws']):
            raise ValueError('primary paired contrast does not match the saved summary')
    if max_truth_error > 1e-8 or max_invariance_error > 1e-8 or max_eps_error > 1e-10 or max_pred_error > 1e-8:
        raise ValueError('independent lifetime, epsilon, or prediction check failed')
    return {'seeds': manifest['seeds'], 'n_per_stratum': n,
            'checked_cells': checked_cells, 'checked_predictions': checked_predictions,
            'max_abs_truth_error': max_truth_error, 'max_abs_epsilon_invariance_error': max_invariance_error,
            'max_abs_epsilon_estimator_difference': max_eps_error,
            'max_abs_forecast_error': max_pred_error, 'primary': actual, 'interaction': interaction,
            'replay': 'all saved joint counts regenerated from direct projectors and independent RNG streams'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--theory', action='store_true')
    group.add_argument('--root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    if path.is_relative_to((ROOT/'experiments/results').resolve()):
        parser.error('output must be outside experiments/results')
    if path.exists():
        parser.error('output already exists')
    result = theory() if args.theory else verify_archive(args.root)
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
