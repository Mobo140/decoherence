"""Deterministic witnesses for static Cartesian dimer readout.

This supports, but does not replace, the analytical lower-bound proof. The
nine disjoint-star patterns are checked by their rotation identity and a
Jacobian rank condition, not by a numerical lifetime witness.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.evaluation.dimer_measurements import build_measurement_map
from src.evaluation.dimer_preparation_readout import estimate_depolarized, estimate_known_depolarization
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time

ROOT = Path(__file__).resolve().parents[1]
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I2 = np.eye(2)
AXES = np.eye(3)
ALL = tuple(itertools.product(range(3), repeat=2))
RATES = tuple(dimer_rates(j, .1, .2, k) for j in (.4, .8, 1.2) for k in (0, .5, 1))


def rotation(v):
    s, x, y, z = v
    u = np.array([x, y, z])
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (s*s - u @ u)*np.eye(3, dtype=int) + 2*np.outer(u, u) + 2*s*cross


def multiply(q, p):
    s, x, y, z = q
    t, a, b, c = p
    return np.array([s*t-x*a-y*b-z*c, s*a+t*x+y*c-z*b,
                     s*b+t*y+z*a-x*c, s*c+t*z+x*b-y*a], dtype=int)


def quaternion_rotations():
    q = [(1, 0, 0, 0)]
    q += [tuple(int(i == j) for i in range(4)) for j in (1, 2, 3)]
    q += [tuple(1 if i == 0 else (sg if i == j else 0) for i in range(4))
          for j in (1, 2, 3) for sg in (-1, 1)]
    q += [tuple(0 if i == 0 else (1 if i == j else (sg if i == k else 0))
                for i in range(4)) for j, k in itertools.combinations((1, 2, 3), 2)
          for sg in (-1, 1)]
    q += [(1, *a) for a in itertools.product((-1, 1), repeat=3)]
    return tuple(np.array(v, dtype=int) for v in q)


def planes(a, b):
    return (np.array((a, a, b, b)), np.array((a, -a, b, -b)),
            np.array((a, b, a, b)), np.array((a, b, -a, -b)))


def ratio(v):
    s, x, y, z = v
    r = np.hypot(x, y)
    if r == 0 and (s == 0 or z == 0):
        return np.nan
    if s == 0:
        return np.inf
    return (r*r/2 + np.sqrt(2)*r*abs(z))/(abs(s)*(np.sqrt(2)*r+abs(z)))


def quaternion_state(v):
    v = np.asarray(v, dtype=float)
    v = v / np.sqrt(160)  # integer representatives have squared norms 100 and 160
    norm = v @ v
    if not .5-1e-12 <= norm <= 1+1e-12:
        raise ValueError('quaternion outside depolarization shell')
    op = v[0]*I2-1j*np.einsum('i,ijk->jk', v[1:], PAULI)
    psi = np.kron(op, I2) @ ENERGY_BASIS[:, 0]
    return np.outer(psi, psi.conj())+(1-norm)*np.eye(4)/4


def joint(rho, first, second):
    a, b = PAULI[first], PAULI[second]
    return np.array([np.trace(rho @ np.kron((I2+s*a)/2, (I2+t*b)/2)).real
                     for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def lifetime(rho, rates):
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    value = float(threshold_time(coherence_coordinates(energy), rates))
    if not np.isfinite(value):
        raise AssertionError('undefined coherence lifetime')
    return value


def classify(cells):
    rows = {i for i, _ in cells}
    cols = {j for _, j in cells}
    if len(rows) < 3 or len(cols) < 3:
        return 'missing_axis'
    row = next(i for i in rows if sum(a == i for a, _ in cells) == 2)
    col = next(j for j in cols if sum(b == j for _, b in cells) == 2)
    return 'intersecting' if (row, col) in cells else 'disjoint_stars'


def transformed_witnesses():
    base_cells = ((0, 0), (1, 1), (2, 2), (0, 1))
    result = {}
    for left, right in itertools.product(quaternion_rotations(), repeat=2):
        l, r = rotation(left), rotation(right)
        rows = np.argmax(abs(l), axis=0)
        cols = np.argmax(abs(r), axis=1)
        cells = tuple(sorted((int(rows[i]), int(cols[j])) for i, j in base_cells))
        if cells in result:
            continue
        for v, w in zip(planes(7, 1), planes(8, 4)):
            a = multiply(multiply(left, v), right)
            b = multiply(multiply(left, w), right)
            ha, hb = ratio(a), ratio(b)
            if np.isnan(ha) or np.isnan(hb) or np.isclose(ha, hb, rtol=1e-12, atol=1e-12):
                continue
            # Both transforms have the same integer norm scale.
            scale = int(left @ left) * int(right @ right)
            if not np.array_equal(rotation(a)[tuple(zip(*cells))], rotation(b)[tuple(zip(*cells))]):
                raise AssertionError('integer rotation witness mismatch')
            result[cells] = (a, b, scale)
            break
    return result


def missing_axis_states(cells, k):
    rows, cols = {a for a, _ in cells}, {b for _, b in cells}
    side = 0 if len(rows) < 3 else 1
    missing = next(iter(set(range(3)) - (rows if side == 0 else cols)))
    u = np.array([2, 1], dtype=complex)/np.sqrt(5)
    plus = np.array([1, 1], dtype=complex)/np.sqrt(2)
    minus = np.array([1, -1], dtype=complex)/np.sqrt(2)
    if missing == 2:
        first, second, other = u, PAULI[0] @ u, u
    else:
        first, second, other = plus, minus, u if k == 1 else plus
        if missing == 1:
            zrot = np.diag([np.exp(-1j*np.pi/4), np.exp(1j*np.pi/4)])
            first, second, other = zrot @ first, zrot @ second, zrot @ other
    a = np.kron(first, other) if side == 0 else np.kron(other, first)
    b = np.kron(second, other) if side == 0 else np.kron(other, second)
    return np.outer(a, a.conj()), np.outer(b, b.conj())


def verify_pair(cells, rho, sigma, rates):
    for state in (rho, sigma):
        if (state.shape != (4, 4) or not np.isfinite(state).all()
                or not np.allclose(state, state.conj().T, atol=1e-12, rtol=0)
                or not np.isclose(np.trace(state), 1, atol=1e-12, rtol=0)
                or np.linalg.eigvalsh(state).min() < -1e-12):
            raise ValueError('invalid density matrix')
    err = max(np.max(abs(joint(rho, *cell)-joint(sigma, *cell))) for cell in cells)
    if err > 2e-12:
        raise AssertionError(f'joint law mismatch: {cells}, {err}')
    t, u = lifetime(rho, rates), lifetime(sigma, rates)
    if abs(t-u) < 1e-7:
        raise AssertionError(f'equal lifetime: {cells}, {t}, {u}')
    return float(err), abs(t-u)


def star_check(cells):
    row = next(i for i in range(3) if sum(a == i for a, _ in cells) == 2)
    col = next(j for j in range(3) if sum(b == j for _, b in cells) == 2)
    left = [(i, j) for i, j in cells if i == row]
    right = [(i, j) for i, j in cells if j == col]
    # A quartic polynomial vanishing on five distinct values of each
    # variable is identically zero, verified using integer arithmetic.
    for v in itertools.product(range(5), repeat=4):
        m = rotation(np.array(v, dtype=int))
        if sum(m[i, j]**2 for i, j in left) != sum(m[i, j]**2 for i, j in right):
            raise AssertionError('star polynomial identity failed')
    max_identity = 0
    max_rank = 0
    for v in (np.array([1, 2, 3, 4]), np.array([3, -2, 1, 5]), np.array([2, 1, -4, 3])):
        m = rotation(v)
        error = abs(sum(m[i, j]**2 for i, j in left)-sum(m[i, j]**2 for i, j in right))
        max_identity = max(max_identity, int(error))
        # Polarization yields the exact integer Jacobian of each quadratic.
        basis = np.eye(4, dtype=int)
        jac = np.array([[rotation(v+e)[i, j]-rotation(v)[i, j]-rotation(e)[i, j]
                         for e in basis] for i, j in cells])
        max_rank = max(max_rank, int(np.linalg.matrix_rank(jac)))
    if max_identity != 0 or max_rank > 3:
        raise AssertionError('star identity or Jacobian rank failed')
    return max_rank


def sufficient_checks():
    names = ('XY', 'XZ', 'YX', 'YZ', 'ZX', 'ZY', 'XX', 'YY')
    cells = tuple((AXES['XYZ'.index(name[0])], AXES['XYZ'.index(name[1])], 0.) for name in names)
    model = build_measurement_map(RATES[4], cells)
    if not model.identifiable or model.rank != 14:
        raise AssertionError((model.rank, model.offdiag_residual))
    # The five Cartesian cells determine UV moments, so reuse the exact
    # four-setting reconstruction on deterministic pure/depolarized states.
    max_error = 0.
    pure_error = 0.
    vectors = ([1, 2j, 3, 1-1j], [1, -1j, 2+1j, -3], [1, 0, 1j, 2])
    for vector in vectors:
        psi = np.asarray(vector, dtype=complex)
        psi /= np.linalg.norm(psi)
        for e in (0., .3, .5):
            rho = (1-e)*np.outer(psi, psi.conj())+e*np.eye(4)/4
            p = {name: joint(rho, 'XYZ'.index(name[0]), 'XYZ'.index(name[1]))
                 for name in ('XX', 'YY', 'ZZ', 'XY', 'YX')}
            corr = lambda z: z[0]-z[1]-z[2]+z[3]
            ma = lambda z: z[0]+z[1]-z[2]-z[3]
            mb = lambda z: z[0]-z[1]+z[2]-z[3]
            au = (ma(p['XX'])+ma(p['YY']))/np.sqrt(2)
            bv = (-mb(p['XX'])+mb(p['YY']))/np.sqrt(2)
            uv = (-corr(p['XX'])+corr(p['XY'])-corr(p['YX'])+corr(p['YY']))/2
            puv = np.array([(1+s*au+t*bv+s*t*uv)/4 for s, t in ((1,1),(1,-1),(-1,1),(-1,-1))])
            estimate = estimate_depolarized(np.array([p['XX'], p['YY'], p['ZZ'], puv]))
            for rates in RATES:
                err = abs(float(threshold_time(estimate.coords, rates))-lifetime(rho, rates))
                max_error = max(max_error, err)
                if e == 0:
                    pure = estimate_known_depolarization(np.array([p['XX'], p['YY'], p['ZZ']]), 0.)
                    pure_error = max(pure_error, abs(float(threshold_time(pure.coords, rates))-lifetime(rho, rates)))
    if pure_error > 1e-7:
        raise AssertionError(f'three-cell pure-state reconstruction error: {pure_error}')
    if max_error > 1e-7:
        raise AssertionError(f'five-cell reconstruction error: {max_error}')
    return {'eight_rank': model.rank, 'eight_offdiag_residual': model.offdiag_residual,
            'five_max_lifetime_error': max_error, 'three_pure_max_lifetime_error': pure_error}


def run():
    witnesses = transformed_witnesses()
    counts = {'missing_axis': 0, 'intersecting': 0, 'disjoint_stars': 0}
    max_law_error, min_lifetime_gap, max_star_rank = 0., float('inf'), 0
    for cells in itertools.combinations(ALL, 4):
        kind = classify(cells)
        counts[kind] += 1
        if kind == 'disjoint_stars':
            max_star_rank = max(max_star_rank, star_check(cells))
            continue
        for grid_index, rates in enumerate(RATES):
            if kind == 'missing_axis':
                k = (0, .5, 1)[grid_index % 3]
                rho, sigma = missing_axis_states(cells, k)
            else:
                a, b, scale = witnesses[cells]
                rho, sigma = quaternion_state(a/np.sqrt(scale)), quaternion_state(b/np.sqrt(scale))
            error, gap = verify_pair(cells, rho, sigma, rates)
            max_law_error = max(max_law_error, error)
            min_lifetime_gap = min(min_lifetime_gap, gap)
    if counts != {'missing_axis': 81, 'intersecting': 36, 'disjoint_stars': 9}:
        raise AssertionError(f'wrong pattern counts: {counts}')
    return {'counts': counts, 'grid': {'J': [.4, .8, 1.2], 'k': [0, .5, 1], 'g': .1, 'theta': .2},
            'max_joint_error': max_law_error, 'minimum_lifetime_gap': min_lifetime_gap,
            'disjoint_stars_max_jacobian_rank': max_star_rank,
            'sufficiency': sufficient_checks(),
            'scope': 'Deterministic witnesses and rank checks; not a replacement for the analytical lower-bound proof.'}


def validate_output(path, root=ROOT):
    path = Path(path).resolve()
    if path.is_relative_to(Path(root).resolve()):
        raise ValueError('output must be outside the project')
    if path.exists():
        raise ValueError('output already exists')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    try:
        path = validate_output(parser.parse_args().output)
    except ValueError as exc:
        parser.error(str(exc))
    result = run()
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with path.open('x') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
