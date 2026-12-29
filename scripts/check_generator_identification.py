"""Independent dense-generator checks of dimer calibration and a two-point bound.

This is a deterministic check of specific inputs, not a proof over all states.
The two-point risk bound is for either parameter point, with the displayed
upper bound on total variation; no finite-shot samples are generated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from scripts.check_dimer_observability import AXES, dense_map, generator, joint
from src.evaluation.dimer_generator import (generator_rates, infer_generator, infer_single,
                                             reference_probabilities, single_probabilities)
from src.evaluation.dimer_measurements import protocol_cells
from src.physics.dimer_modes import ENERGY_BASIS


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def pure(vector):
    vector = np.asarray(vector, dtype=complex)
    vector /= np.linalg.norm(vector)
    return np.outer(vector, vector.conj())


def dense_tables():
    """Compare all four joint probabilities against the original generator."""
    points = [(j, k) for j in (.4, .8, 1.2) for k in (0., .5, 1.)]
    points += [(.53, .27), (.71, .66), (1.09, .92)]
    rho01 = pure([0, 1, 0, 0])
    rho00 = pure([1, 0, 0, 0])
    rho0x = pure([1, 1, 0, 0])
    maximum = 0.
    for j, k in points:
        gen = generator(j, k)
        z = AXES[2]
        ref01 = joint(dense_map(rho01, gen, .5, .5), z, z)
        ref0x = joint(dense_map(rho0x, gen, .5, .5), z, z)
        maximum = max(maximum, np.max(abs(single_probabilities(j, k)-ref0x)))
        for delay in (.5, 20., 80., 160.):
            ref00 = joint(dense_map(rho00, gen, delay, delay), z, z)
            expected = np.stack((ref01, ref00))
            maximum = max(maximum, np.max(abs(reference_probabilities(j, k, delay)-expected)))
    require(maximum < 2e-12, f'dense generator table error {maximum}')
    return {'points': len(points), 'delays': [.5, 20., 80., 160.],
            'max_probability_error': float(maximum)}


def profile_checks(n=81):
    """No rounding of either the inputs or fitted parameters to the grid."""
    j, k = np.meshgrid(np.linspace(.4, 1.2, n), np.linspace(0, 1, n), indexing='ij')
    errors = {}
    for delay in (.5, 20., 80., 160.):
        est = infer_generator(reference_probabilities(j, k, delay), delay)
        errors[str(delay)] = {'J': float(np.max(abs(est.J-j))),
                              'k': float(np.max(abs(est.k-k)))}
    est = infer_single(single_probabilities(j, k))
    errors['single'] = {'J': float(np.max(abs(est.J-j))),
                        'k': float(np.max(abs(est.k-k)))}
    require(max(x['J'] for x in errors.values()) < 2e-13, 'J inversion error')
    require(max(x['k'] for x in errors.values()) < 3e-12, 'k inversion error')
    # Approach the k=0 and k=1 clipping surfaces from both sides in moment
    # space while keeping the observed first reference fixed.
    max_jump = 0.
    step = 1e-10
    for k0 in (0., 1.):
        p = reference_probabilities(.731234567, k0, 20.)
        pleft, pright = p.copy(), p.copy()
        pleft[1, 0] -= step/2
        pleft[1, 3] += step/2
        pright[1, 0] += step/2
        pright[1, 3] -= step/2
        left, right = infer_generator(pleft, 20.), infer_generator(pright, 20.)
        max_jump = max(max_jump, abs(float(left.J-right.J)), abs(float(left.k-right.k)))
    require(max_jump < 1e-5, f'profile continuity failure: {max_jump}')
    return {'grid_per_axis': n, 'errors': errors, 'moment_perturbation': step,
            'max_parameter_change_across_clip': max_jump}


def log_affinity(first, second):
    """log(sum sqrt(pq)), evaluated through Hellinger squared differences."""
    first, second = np.asarray(first), np.asarray(second)
    require(np.all(first >= -1e-13) and np.all(second >= -1e-13), 'negative probability')
    first, second = np.clip(first, 0, 1), np.clip(second, 0, 1)
    require(abs(first.sum()-1) < 1e-12 and abs(second.sum()-1) < 1e-12,
            'unnormalized probability')
    h2 = float(np.sum((np.sqrt(first)-np.sqrt(second))**2))
    return float(np.log1p(-h2/2))


def risk_record(gap, log_a):
    # TV(P,Q) <= sqrt(1-affinity(P,Q)^2), computed without cancellation.
    tv = float(np.sqrt(max(0., -np.expm1(2*log_a))))
    return {'affinity': float(np.exp(log_a)), 'log_affinity': float(log_a), 'tv_upper': tv,
            'mae_lower': float(gap*(1-tv)/2)}


def coherence(rho):
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    upper = energy[np.triu_indices(4, 1)]
    return float(2*np.sum(abs(upper)))


def two_point():
    j, nu = .8, .25
    ks = (.498, .502)
    target = np.eye(4, dtype=complex)/4
    plus, minus = ENERGY_BASIS[:, 1], ENERGY_BASIS[:, 3]
    target += 1j*nu/2*np.outer(plus, minus.conj())
    target -= 1j*nu/2*np.outer(minus, plus.conj())
    require(np.linalg.eigvalsh(target).min() >= 0, 'target not positive')
    gens = [generator(j, k) for k in ks]
    predicted = [float(1/generator_rates(j, k).rank2) for k in ks]
    initial = coherence(target)
    direct = [brentq(lambda t: coherence(dense_map(target, gen, t, t))-initial/np.e,
                     0, 2*value, xtol=1e-9) for gen, value in zip(gens, predicted)]
    require(np.max(abs(np.asarray(direct)-predicted)) < 1e-7, 'lifetime root mismatch')
    gap = abs(predicted[0]-predicted[1])
    require(gap > 0, 'identical lifetimes')
    errors = {}
    for design in ('five', 'seven', 'nine'):
        laws = []
        for gen in gens:
            laws.append(np.array([joint(dense_map(target, gen, t, t), a, b)
                                  for a, b, t in protocol_cells(design, delay=.5)]))
        error = float(np.max(abs(laws[0]-laws[1])))
        require(error < 1e-12, f'{design} target laws differ: {error}')
        errors[design] = error
    z = AXES[2]
    single_state = pure([1, 1, 0, 0])
    first_state = pure([0, 1, 0, 0])
    second_state = pure([1, 0, 0, 0])
    single = [joint(dense_map(single_state, gen, .5, .5), z, z) for gen in gens]
    first = [joint(dense_map(first_state, gen, .5, .5), z, z) for gen in gens]
    records = {'no_references': risk_record(gap, 0.),
               'single_h_0.5_n_31500': risk_record(gap, 31500*log_affinity(*single))}
    for delay in (20., 80., 160.):
        second = [joint(dense_map(second_state, gen, delay, delay), z, z) for gen in gens]
        log_a = 3150*log_affinity(*first)+28350*log_affinity(*second)
        records[f'two_tau_{int(delay)}'] = risk_record(gap, log_a)
    return {'J': j, 'k': list(ks), 'nu': nu, 'target_delay': .5,
            'n_reference': 31500, 'two_reference_counts': [3150, 28350],
            'target_law_max_errors': errors, 'analytic_lifetimes': predicted,
            'dense_root_lifetimes': direct, 'lifetime_gap': gap, 'bounds': records}


def run():
    return {'dense_tables': dense_tables(), 'profile': profile_checks(), 'two_point': two_point(),
            'bound': 'max of the two expected absolute errors is at least gap/2*(1-TV_upper)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    if path.exists():
        parser.error('output already exists')
    payload = json.dumps(run(), indent=2, allow_nan=False) + '\n'
    with path.open('x') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
