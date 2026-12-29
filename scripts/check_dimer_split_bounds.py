"""Deterministic dense checks of two dimer calibration constructions.

Examples illustrate the analytic arguments; they do not prove them for all
measurement designs. No stochastic sampling or parameter optimization occurs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_dimer_observability import AXES, U, V, dense_map, generator, joint, moments
from src.physics.dimer_modes import (ENERGY_BASIS, coherence_coordinates, coherence_matrix,
                                     dimer_rates, propagate, threshold_time)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def state_from_energy(energy):
    return ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T


def energy_coherence(rho):
    c = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
    return float(2*np.sum(abs(c[:6]+1j*c[6:])))


def normalized(vector):
    vector = np.asarray(vector, dtype=float)
    return vector/np.linalg.norm(vector)


def fast_basis():
    # z=ρ_{+,-}; a=ρ_{+,0}, b=ρ_{0,-}=-a.
    matrices = []
    for z, a in ((1, 0), (1j, 0), (0, 1), (0, 1j)):
        e = np.zeros((4, 4), dtype=complex)
        e[1, 3], e[3, 1] = z, np.conj(z)
        e[1, 2], e[2, 1] = a, np.conj(a)
        e[2, 3], e[3, 2] = -a, -np.conj(a)
        matrices.append(state_from_energy(e))
    return np.array(matrices)


def design_cells(degenerate=False):
    if degenerate:
        return tuple((AXES[0], AXES[1], .5) for _ in range(7))
    directions = [((1, 2, 3), (2, -1, 1)), ((1, -1, 2), (-2, 3, 1)),
                  ((2, 1, -1), (1, 3, -2)), ((3, 1, 1), (-1, 2, 3)),
                  ((1, -2, 1), (3, 2, 1)), ((2, 3, 1), (1, -1, 3)),
                  ((3, -2, 1), (1, 2, -3))]
    return tuple((normalized(a), normalized(b), t) for (a, b), t in
                 zip(directions, (.1, .2, .3, .4, .5, .7, 1.)))


def fast_design_witness(cells):
    j, ks = .4, (.1, .9)
    rates = [dimer_rates(j, .1, .2, k) for k in ks]
    gens = [generator(j, k) for k in ks]
    basis = fast_basis()
    corr = np.array([[moments(joint(op, a, b))[2] for op in basis]
                     for a, b, _ in cells])
    times = np.array([t for _, _, t in cells])
    matrices = [np.exp(-rate.rank2*times)[:, None]*corr for rate in rates]
    block = np.concatenate((matrices[0], -matrices[1]), axis=1)
    _, singular, vh = np.linalg.svd(block, full_matrices=True)
    tol = max(block.shape)*np.finfo(float).eps*(singular[0] if singular.size else 1)
    rank = int(np.sum(singular > tol))
    nullspace = vh[rank:]
    candidates = list(nullspace) + [sum(nullspace)]
    v = next((v for v in candidates if np.linalg.norm(v[:4]) > 1e-8
              and np.linalg.norm(v[4:]) > 1e-8), None)
    require(v is not None, 'nullspace did not yield two nonzero fast modes')
    require(np.max(abs(block @ v)) < 1e-12, 'incorrect null vector')
    eq = np.array([1, np.exp(-8), np.exp(-8), np.exp(-8)])
    eq /= eq.sum()
    # One common scale preserves equality between both unnormalized signals.
    perturb = [np.einsum('i,ijk->jk', v[:4], basis), np.einsum('i,ijk->jk', v[4:], basis)]
    scale = eq.min()/(4*max(np.linalg.norm(x, ord=2) for x in perturb))
    rho = [state_from_energy(np.diag(eq))+scale*x for x in perturb]
    eig = [np.linalg.eigvalsh(x).tolist() for x in rho]
    require(min(min(x) for x in eig) > 0, 'nonpositive Gibbs perturbation')
    laws = [np.array([joint(dense_map(state, gen, t, t), a, b)
                      for a, b, t in cells]) for state, gen in zip(rho, gens)]
    error = float(np.max(abs(laws[0]-laws[1])))
    marginal_error = max(abs(value) for table in laws for row in table for value in moments(row)[:2])
    require(error < 2e-12, f'dense law mismatch: {error}')
    require(marginal_error < 2e-12, f'nonzero marginal: {marginal_error}')
    lifetime = [float(threshold_time(coherence_coordinates(ENERGY_BASIS.conj().T @ x @ ENERGY_BASIS), r))
                for x, r in zip(rho, rates)]
    expected = [1/r.rank2 for r in rates]
    require(np.allclose(lifetime, expected, rtol=0, atol=1e-8), 'fast lifetime mismatch')
    require(abs(lifetime[0]-lifetime[1]) > 1e-6, 'lifetimes coincide')
    ratios = [energy_coherence(dense_map(x, g, t, t))/energy_coherence(x)
              for x, g, t in zip(rho, gens, lifetime)]
    require(np.max(abs(np.asarray(ratios)-1/np.e)) < 1e-9, 'dense threshold mismatch')
    return {'cells': len(cells), 'correlation_rank': int(np.linalg.matrix_rank(corr)),
            'block_rank': rank, 'null_dimension': int(8-rank), 'k': list(ks),
            'eigenvalues': eig, 'lifetimes': lifetime, 'dense_threshold_ratios': ratios,
            'max_joint_error': error, 'max_marginal_error': float(marginal_error),
            'null_residual': float(np.max(abs(block @ v)))}


def five_cells(modified=False):
    w = (U+AXES[2])/np.sqrt(2)
    return ((AXES[0], AXES[1], 0.), (AXES[1], AXES[2], 0.),
            (AXES[2], AXES[0], 0.), (w if modified else U, V, .5),
            (AXES[1], AXES[2], .5))


def counterexample():
    j, k0, mu = np.pi/4, .5, .25
    base_rates = dimer_rates(j, .1, .2, k0)
    base_gen = generator(j, k0)
    records = []
    for nu in (.5, .1, .01, .001, .0001):
        delta = min(.02, nu)
        k1 = k0+delta
        rate = dimer_rates(j, .1, .2, k1)
        b = mu*(np.exp(-rate.rank1*.5)-np.exp(-base_rates.rank1*.5))/np.exp(-rate.singlet_triplet*.5)
        states = []
        for value in (0., b):
            energy = np.diag([1/8, 1/2, 1/8, 1/4]).astype(complex)
            energy[0, 2], energy[2, 0] = -1j*value/2, 1j*value/2
            energy[1, 3], energy[3, 1] = 1j*(nu-value)/2, -1j*(nu-value)/2
            states.append(state_from_energy(energy))
        generators = (base_gen, generator(j, k1))
        eig = [np.linalg.eigvalsh(x).tolist() for x in states]
        require(min(min(x) for x in eig) > 0, 'counterexample state is not positive')
        coords = [coherence_coordinates(ENERGY_BASIS.conj().T @ x @ ENERGY_BASIS) for x in states]
        coherences = [float(2*np.sum(abs(c[:6]+1j*c[6:]))) for c in coords]
        require(np.allclose(coherences, nu, rtol=0, atol=1e-14), 'initial coherence mismatch')
        times = [float(threshold_time(c, r)) for c, r in zip(coords, (base_rates, rate))]
        ratios = [energy_coherence(dense_map(x, g, t, t))/energy_coherence(x)
                  for x, g, t in zip(states, generators, times)]
        require(np.max(abs(np.asarray(ratios)-1/np.e)) < 1e-9, 'dense threshold mismatch')
        differences = []
        for modified in (False, True):
            laws = [np.array([joint(dense_map(x, g, t, t), a, baxis)
                              for a, baxis, t in five_cells(modified)])
                    for x, g in zip(states, generators)]
            differences.append(float(np.max(abs(laws[0]-laws[1]))))
        require(differences[0] < 2e-12, f'five-cell witness mismatch: {differences[0]}')
        require(differences[1] > 1e-12, 'modified cell failed to distinguish states')
        gap = times[1]-times[0]
        require(abs(gap) > 1e-8, 'witness lifetimes coincide')
        records.append({'nu': nu, 'delta': delta, 'b': b, 'eigenvalues': eig,
                        'coherences': coherences, 'lifetimes': times, 'dense_threshold_ratios': ratios,
                        'time_difference': gap, 'time_difference_per_delta': gap/delta,
                        'time_difference_per_nu': gap/nu, 'relative_time_difference': gap/times[0],
                        'original_law_max_error': differences[0], 'modified_law_max_gap': differences[1]})
    return records


def extended_matrix(j, k, modified):
    rates = dimer_rates(j, .1, .2, k)
    mats = [state_from_energy(coherence_matrix(x)) for x in np.eye(12)]
    cells = five_cells(modified)
    matrix = np.zeros((15, 14))
    for row, (a, b, t) in enumerate(cells):
        for col, rho in enumerate(mats):
            matrix[3*row:3*row+3, col] = moments(joint(propagate(rho, rates, t), a, b))
        nuisance = 12 if t == 0 else 13
        matrix[3*row:3*row+3, nuisance] = (a[2], b[2], 0)
    return matrix


def rank_checks():
    records = []
    for j in (.4, .8, 1.2, np.pi/4):
        for k in (0., .5, 1.):
            row = {'J': j, 'k': k}
            for name, modified in (('original', False), ('modified', True)):
                matrix = extended_matrix(j, k, modified)
                singular = np.linalg.svd(matrix, compute_uv=False)
                rank = int(np.linalg.matrix_rank(matrix))
                inverse = np.linalg.pinv(matrix)
                residual = float(np.linalg.norm(np.eye(14)[:12] @ (np.eye(14)-inverse @ matrix), 2))
                expected = 14 if modified else 13
                require(rank == expected, f'{name} unexpected rank: {rank}')
                require(residual < 1e-10 if modified else residual > 1e-4,
                        f'{name} offdiagonal identifiability unexpected: {residual}')
                row[name] = {'rank': rank, 'offdiag_residual': residual,
                             'smallest_singular': float(singular[-1])}
            records.append(row)
    return records


def run():
    return {'generic_seven': fast_design_witness(design_cells()),
            'degenerate_seven': fast_design_witness(design_cells(True)),
            'five_cell_counterexample': counterexample(), 'extended_ranks': rank_checks(),
            'scope': 'Examples and numerical ranks support, but do not establish, the general proofs.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        parser.error('output already exists')
    payload = json.dumps(run(), indent=2, allow_nan=False)+'\n'
    with output.open('x') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
