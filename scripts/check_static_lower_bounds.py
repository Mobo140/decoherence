#!/usr/bin/env python3
"""Independent numerical checks of a static product-setting lower-bound proof.

These finite examples check the proposed identities and witness construction;
they do not establish the general theorem or prove it by numerical search.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates

ROOT = Path(__file__).resolve().parents[1]
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I2 = np.eye(2)


def normalize(x):
    x = np.asarray(x, dtype=float)
    return x/np.linalg.norm(x)


def state(v):
    """Quaternion subnormalized pure vector plus delta I/4 on the physical shell."""
    v = np.asarray(v, dtype=float)
    if v.shape != (4,) or not np.isfinite(v).all() or not .5 < np.dot(v, v) <= 1+1e-12:
        raise ValueError('require a finite quaternion with .5 < norm squared <= 1')
    op = v[0]*I2-1j*np.einsum('i,ijk->jk', v[1:], PAULI)
    psi = np.kron(op, I2) @ ENERGY_BASIS[:, 0]
    return np.outer(psi, psi.conj())+(1-np.dot(v, v))*np.eye(4)/4


def product(rho, a, b):
    aa = np.einsum('i,ijk->jk', a, PAULI)
    bb = np.einsum('i,ijk->jk', b, PAULI)
    return float(np.trace(rho @ np.kron(aa, bb)).real)


def joint(rho, a, b):
    aa = np.einsum('i,ijk->jk', a, PAULI)
    bb = np.einsum('i,ijk->jk', b, PAULI)
    return np.array([np.trace(rho @ np.kron((I2+s*aa)/2, (I2+t*bb)/2)).real
                     for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def rotation_expectation(v, a, b):
    """Direct unnormalized quaternion rotation formula for F(v)."""
    s, x, y, z = np.asarray(v, dtype=float)
    u = np.array([x, y, z])
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = (s*s-np.dot(u, u))*np.eye(3)+2*np.outer(u, u)+2*s*cross
    return float(-np.asarray(a) @ rotation @ np.asarray(b))


def quadratic_matrix(a, b):
    """Build the real quadratic from independent Pauli expectations."""
    basis = np.eye(4)
    diagonal = np.array([product(state(v), a, b) for v in basis])
    matrix = np.diag(diagonal)
    for i in range(4):
        for j in range(i+1, 4):
            v = (basis[i]+basis[j])/np.sqrt(2)
            value = product(state(v), a, b)
            matrix[i, j] = matrix[j, i] = value-(diagonal[i]+diagonal[j])/2
    return matrix


def decay_weights(v):
    s, x, y, z = np.asarray(v, dtype=float)
    r = np.hypot(x, y)
    slow = abs(s)*(np.sqrt(2)*r+abs(z))
    fast = r*r/2+np.sqrt(2)*r*abs(z)
    return slow, fast


def continuation_h(v, sign):
    s, x, y, z = np.asarray(v, dtype=float)
    r = np.hypot(x, y)
    return (r*r/2+sign*np.sqrt(2)*r*z)/(s*(np.sqrt(2)*r+sign*z))


def finite_gradient(function, v, step=1e-6):
    v = np.asarray(v, dtype=float)
    result = np.empty(4)
    for i in range(4):
        delta = np.zeros(4)
        delta[i] = step
        result[i] = (function(v+delta)-function(v-delta))/(2*step)
    return result


def direct_decay(rho, rates, t):
    e = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    z = e[np.triu_indices(4, 1)]
    q1, q2 = np.exp(-rates.rank1*t), np.exp(-rates.rank2*t)
    x = ((q1+q2)*z[3]+(q1-q2)*z[5])/2
    y = ((q1-q2)*z[3]+(q1+q2)*z[5])/2
    return float(2*(np.exp(-rates.singlet_triplet*t)*sum(abs(z[:3])) + abs(x) + q2*abs(z[4]) + abs(y)))


def lifetime(rho, rates):
    initial = direct_decay(rho, rates, 0)
    if initial <= 0:
        raise ValueError('zero initial coherence')
    hi = 1/max(rates.rank1, rates.rank2, rates.singlet_triplet)
    while direct_decay(rho, rates, hi) > initial/np.e:
        hi *= 2
    return float(brentq(lambda t: direct_decay(rho, rates, t)-initial/np.e, 0, hi, xtol=1e-11))


def settings():
    return ((normalize([1, 1, .4]), normalize([-.3, .2, 1])),
            (normalize([.2, 1, -.3]), normalize([1, -.4, .3])),
            (normalize([1, -.2, .7]), normalize([.4, .3, -1])))


def identity_checks(seed=152742, n=100):
    rng = np.random.default_rng(seed)
    rates = dimer_rates(.8, .1, .2, .5)
    discrepancies = {'marginals': 0., 'quadratic_rotation': 0., 'eigenvalues': 0.,
                     'trace': 0., 'coherence_weights': 0., 'weight_ratio': 0., 'lifetime': 0.}
    minimum = 1.
    directions = []
    for i in range(n):
        v = rng.normal(size=4)
        v /= np.linalg.norm(v)
        if i % 2:
            v *= np.sqrt(rng.uniform(.5001, .9999))
        rho = state(v)
        minimum = min(minimum, float(np.linalg.eigvalsh(rho).min()))
        a, b = normalize(rng.normal(size=3)), normalize(rng.normal(size=3))
        directions.append((a, b))
        matrix = quadratic_matrix(a, b)
        discrepancies['eigenvalues'] = max(discrepancies['eigenvalues'],
            float(np.max(abs(np.linalg.eigvalsh(matrix)-[-1, -1, 1, 1]))))
        discrepancies['trace'] = max(discrepancies['trace'], float(abs(np.trace(matrix))))
        direct = product(rho, a, b)
        discrepancies['quadratic_rotation'] = max(discrepancies['quadratic_rotation'],
            abs(direct-rotation_expectation(v, a, b)), abs(direct-v @ matrix @ v))
        for p in PAULI:
            discrepancies['marginals'] = max(discrepancies['marginals'],
                float(abs(np.trace(rho @ np.kron(p, I2)))), float(abs(np.trace(rho @ np.kron(I2, p)))))
        energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
        upper = energy[np.triu_indices(4, 1)]
        slow, fast = decay_weights(v)
        actual_slow = float(sum(abs(upper[:3])))
        actual_fast = float(sum(abs(upper[3:])))
        discrepancies['coherence_weights'] = max(discrepancies['coherence_weights'],
            abs(slow-actual_slow), abs(fast-actual_fast), abs(upper[3]+upper[5]))
        discrepancies['weight_ratio'] = max(discrepancies['weight_ratio'],
            abs(fast/slow - actual_fast/actual_slow))
        for t in (0., 20., 100.):
            closed = 2*(slow*np.exp(-rates.singlet_triplet*t)+fast*np.exp(-rates.rank2*t))
            discrepancies['lifetime'] = max(discrepancies['lifetime'], abs(direct_decay(rho, rates, t)-closed))
        root_closed = brentq(lambda t: slow*np.exp(-rates.singlet_triplet*t)+fast*np.exp(-rates.rank2*t)
                              -(slow+fast)/np.e, 0, 10000)
        discrepancies['lifetime'] = max(discrepancies['lifetime'], abs(lifetime(rho, rates)-root_closed))
    return {'seed': seed, 'n': n, 'unit_pure_cases': (n+1)//2, 'mixed_shell_cases': n//2,
            'minimum_density_eigenvalue': minimum, 'max_errors': discrepancies}


def derivative_checks():
    v = np.array([.55, .4, .45, 0.])
    radial = v
    azimuth = np.array([0., -v[2], v[1], 0.])
    gradients = np.stack([finite_gradient(lambda x: continuation_h(x, sign), v) for sign in (1, -1)])
    pairs = settings()
    observable_gradients = np.stack([finite_gradient(lambda x: rotation_expectation(x, a, b), v)
                                     for a, b in pairs])
    return {'point': v.tolist(), 'h_gradients': gradients.tolist(),
            'h_gradient_rank': int(np.linalg.matrix_rank(gradients, tol=1e-7)),
            'max_radial_tangent_error': float(np.max(abs(gradients @ radial))),
            'max_azimuth_tangent_error': float(np.max(abs(gradients @ azimuth))),
            'pair_observable_rank': int(np.linalg.matrix_rank(observable_gradients[:2], tol=1e-7)),
            'triple_observable_rank': int(np.linalg.matrix_rank(observable_gradients, tol=1e-7)),
            'pair_plus_h_rank': int(np.linalg.matrix_rank(np.vstack((observable_gradients[:2], gradients)), tol=1e-7)),
            'triple_plus_h_rank': int(np.linalg.matrix_rank(np.vstack((observable_gradients, gradients)), tol=1e-7))}


def triple_witness():
    """Continue a nonparallel three-setting level set by changing s."""
    pairs = settings()
    original = np.array([.55, .4, .45, .25])
    target = np.array([rotation_expectation(original, a, b) for a, b in pairs])
    new_s = original[0]-.02
    solution = root(lambda u: np.array([rotation_expectation(np.r_[new_s, u], a, b)
                                      for a, b in pairs])-target, original[1:], tol=1e-12)
    if not solution.success or np.max(abs(solution.fun)) > 1e-10:
        raise ValueError('three-setting continuation did not converge')
    alternative = np.r_[new_s, solution.x]
    first, second = state(original), state(alternative)
    rates = dimer_rates(.8, .1, .2, .5)
    return {'quaternions': [original.tolist(), alternative.tolist()],
            'norm_squared': [float(original @ original), float(alternative @ alternative)],
            'impurity': [float(1-original@original), float(1-alternative@alternative)],
            'minimum_eigenvalues': [float(np.linalg.eigvalsh(first).min()), float(np.linalg.eigvalsh(second).min())],
            'settings': [[a.tolist(), b.tolist()] for a, b in pairs],
            'max_joint_probability_difference': float(max(np.max(abs(joint(first, a, b)-joint(second, a, b)))
                                                          for a, b in pairs)),
            'threshold_times': [lifetime(first, rates), lifetime(second, rates)]}


def run():
    return {'identities': identity_checks(), 'derivatives': derivative_checks(),
            'nonparallel_triple_witness': triple_witness(),
            'scope': 'Finite numerical checks and examples support but do not prove the uniform lower bound.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to((ROOT/'experiments/results').resolve()):
        parser.error('output must be outside experiments/results')
    if output.exists():
        parser.error('output already exists')
    report = run()
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
