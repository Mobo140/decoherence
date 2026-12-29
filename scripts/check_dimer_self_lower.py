#!/usr/bin/env python3
"""Finite counterexamples for unknown dimer generators.

This numerically illustrates specific protocols; it is not an exhaustive
search or a proof for every design.  Construction uses reduced dimer modes;
verification uses the original dense collapse-operator Liouvillian.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, null_space
from scipy.optimize import brentq

from scripts.check_dimer_observability import generator, joint
from src.evaluation.dimer_measurements import _projectors
from src.physics.dimer_modes import (ENERGY_BASIS, coherence_coordinates,
                                     coherence_matrix, dimer_rates, propagate, threshold_time)

X, Y, Z = np.eye(3)
U, V = (X+Y)/np.sqrt(2), (-X+Y)/np.sqrt(2)
W = (U+Z)/np.sqrt(2)
AXES = dict(X=X, Y=Y, Z=Z, U=U, V=V, W=W)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I = np.eye(2)
NINE = (('XY', 0), ('YZ', 0), ('WV', 0), ('YZ', .5), ('ZX', .5),
        ('UV', 1), ('VZ', 1), ('XY', 1.5), ('ZX', 1.5))
TEN_NO_ZZ = (('XY', 0), ('YZ', 0), ('ZX', 0), ('XX', .5), ('YY', .5),
             ('YZ', .5), ('XX', 1), ('YY', 1), ('ZX', 1), ('XY', 1.5))
TEN_ZZ = (('XY', 0), ('YZ', 0), ('ZX', 0), ('XX', .5), ('YY', .5),
          ('YZ', .5), ('XX', 1), ('ZZ', 1), ('ZX', 1), ('XY', 1.5))


def full_basis():
    mats = [coherence_matrix(v) for v in np.eye(12)]
    for i in range(3):
        m = np.zeros((4, 4), dtype=complex)
        m[i, i], m[3, 3] = 1, -1
        mats.append(m)
    return np.array([ENERGY_BASIS @ m @ ENERGY_BASIS.conj().T for m in mats])


def pauli_sector(with_zz):
    x, y, z = PAULI
    if with_zz:
        matrices = (np.kron(x, x)-np.kron(y, y), np.kron(z, I)+np.kron(I, z),
                    np.kron(z, z), sum(np.kron(a, a) for a in PAULI))
    else:
        matrices = (np.kron(z, I)+np.kron(I, z), np.kron(z, I)-np.kron(I, z),
                    np.kron(x, y)-np.kron(y, x), np.kron(x, y)+np.kron(y, x))
    return np.array(matrices)/4


def design(cells, basis, rates):
    rows = []
    for name, t in cells:
        projectors = _projectors(AXES[name[0]], AXES[name[1]])
        evolved = np.array([propagate(op, rates, t) for op in basis])
        # Three outcomes per cell; the fourth is their negative on traceless operators.
        rows.extend(np.einsum('oij,pji->op', projectors[:3], evolved).real)
    return np.asarray(rows)


def coordinate(op):
    return coherence_coordinates(ENERGY_BASIS.conj().T @ op @ ENERGY_BASIS)


def construction(cells, basis, J):
    rates = [dimer_rates(J, .1, .2, k) for k in (0., 1.)]
    maps = [design(cells, basis, rate) for rate in rates]
    combined = np.column_stack((maps[0], -maps[1]))
    null = null_space(combined)
    if null.shape[1] == 0:
        raise ValueError('no intersection for selected sector')
    # Deterministic search in the null space, favoring a substantial coherence
    # in both members rather than a purely diagonal common perturbation.
    rng = np.random.default_rng(413)
    coeff = rng.standard_normal((null.shape[1], 256))
    candidates = null @ (coeff / np.linalg.norm(coeff, axis=0))
    m = len(basis)
    best = None
    for vector in candidates.T:
        ops = np.einsum('ap,pij->aij', vector.reshape(2, m), basis)
        score = min(np.linalg.norm(coordinate(op)) for op in ops)
        if best is None or score > best[0]:
            best = (score, vector, ops)
    score, vector, operators = best
    if score < 1e-8:
        raise ValueError('intersection has no nonzero coherences in both states')
    beta_gap = 4*J/.2
    populations = np.array([1., *([np.exp(-beta_gap)]*3)])
    populations /= populations.sum()
    base = ENERGY_BASIS @ np.diag(populations) @ ENERGY_BASIS.conj().T
    inverse = np.diag(populations**-.5)
    norm = max(np.linalg.norm(inverse @ (ENERGY_BASIS.conj().T @ op @ ENERGY_BASIS) @ inverse, 2)
               for op in operators)
    epsilon = .25/norm
    states = base[None] + epsilon*operators
    result = {'J': J, 'k': [0., 1.], 'cells': [[s, t] for s, t in cells],
              'rank': [int(np.linalg.matrix_rank(a)) for a in maps],
              'null_dimension': int(null.shape[1]),
              'intersection_dimension': int(sum(np.linalg.matrix_rank(a) for a in maps)
                                            - np.linalg.matrix_rank(combined)),
              'operator_coefficients': vector.reshape(2, m).tolist(),
              'unscaled_residual': float(np.max(np.abs(combined @ vector))),
              'unscaled_coherence': [float(np.linalg.norm(coordinate(op))) for op in operators],
              'epsilon': float(epsilon),
              'minimum_eigenvalue': [float(np.linalg.eigvalsh(rho).min()) for rho in states],
              'energy_operators_real': [(ENERGY_BASIS.conj().T @ op @ ENERGY_BASIS).real.tolist() for op in operators],
              'energy_operators_imag': [(ENERGY_BASIS.conj().T @ op @ ENERGY_BASIS).imag.tolist() for op in operators]}
    if len(basis) == 15:
        result['diagonal_rank'] = [int(np.linalg.matrix_rank(a[:, 12:])) for a in maps]
        result['coherence_row_residual'] = [float(np.linalg.norm(
            np.eye(15)[:12] @ (np.eye(15)-np.linalg.pinv(a) @ a), 2)) for a in maps]
        if any(r < 1 or rank < 12+r or residual > 1e-9 for rank, r, residual in
               zip(result['rank'], result['diagonal_rank'], result['coherence_row_residual'])):
            raise ValueError('known-generator identifiability criterion failed')
    return result, states, operators, rates


def dense_verify(result, states, operators, rates, generators):
    cells = result['cells']
    probs = []
    perturb_probs = []
    times = []
    for rho, op, rate, (diss, unitary) in zip(states, operators, rates, generators):
        cache = {t: expm((diss+unitary)*t) for _, t in cells}
        p, q = [], []
        for name, t in cells:
            evolved = (cache[t] @ rho.reshape(16, order='F')).reshape(4, 4, order='F')
            p.append(joint(evolved, AXES[name[0]], AXES[name[1]]))
            moved = (cache[t] @ op.reshape(16, order='F')).reshape(4, 4, order='F')
            q.append(joint(moved, AXES[name[0]], AXES[name[1]]))
        probs.append(p)
        perturb_probs.append(q)
        coords = coordinate(op)
        crossing = float(threshold_time(coords, rate))
        target = 2*np.sum(np.abs(coords[:6]+1j*coords[6:]))/np.e
        def f(t):
            evolved = (expm((diss+unitary)*t) @ op.reshape(16, order='F')).reshape(4, 4, order='F')
            c = coordinate(evolved)
            return 2*np.sum(np.abs(c[:6]+1j*c[6:]))-target
        dense_t = brentq(f, 0., 2/rate.singlet_triplet, xtol=1e-10)
        times.append({'modes': crossing, 'dense': dense_t})
    result['dense_unscaled_max_difference'] = float(np.max(np.abs(
        np.array(perturb_probs[0])-np.array(perturb_probs[1]))))
    result['dense_probability_max_difference'] = float(np.max(np.abs(np.array(probs[0])-np.array(probs[1]))))
    result['thresholds'] = times
    result['coherence_at_preparation'] = [float(2*np.sum(np.abs((c := coordinate(op))[:6]+1j*c[6:]))*result['epsilon'])
                                          for op in operators]
    if (result['unscaled_residual'] > 1e-10 or min(result['minimum_eigenvalue']) < -1e-12
            or min(result['coherence_at_preparation']) <= 0
            or result['dense_unscaled_max_difference'] > 1e-10
            or result['dense_probability_max_difference'] > 1e-11
            or max(abs(x['modes']-x['dense']) for x in times) > 1e-7
            or abs(times[0]['modes']-times[1]['modes']) < 1e-4):
        raise ValueError('counterexample verification failed')
    return result


def run():
    all_rates = [dimer_rates(.6, .1, .2, k) for k in (0., 1.)]
    intervals = [[1/r.rank2, 1/r.singlet_triplet] for r in all_rates]
    if not intervals[0][1] < intervals[1][0]:
        raise ValueError('expected lifetime ranges are not disjoint')
    results = {'lifetime_intervals_J_0_6': intervals, 'eight_cells': [], 'ten_cells': []}
    dense06 = [generator(.6, k) for k in (0., 1.)]
    for missing in range(9):
        cells = NINE[:missing]+NINE[missing+1:]
        record, states, ops, rates = construction(cells, full_basis(), .6)
        record['omitted_cell'] = [NINE[missing][0], NINE[missing][1]]
        results['eight_cells'].append(dense_verify(record, states, ops, rates, dense06))
    for cells, sector, j, gens, label in ((TEN_NO_ZZ, False, .6, dense06, 'without_ZZ'),
                                          (TEN_ZZ, True, .4, [generator(.4, k) for k in (0., 1.)], 'with_ZZ')):
        record, states, ops, rates = construction(cells, pauli_sector(sector), j)
        record['sector'] = label
        results['ten_cells'].append(dense_verify(record, states, ops, rates, gens))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be a new file')
    result = run()
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
