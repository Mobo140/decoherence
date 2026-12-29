"""Deterministic dense checks of two reference-free dimer readouts.

The inversion sees only the measured moments, never the generating J or k.
Tolerance-based classification is a numerical diagnostic, not part of the
exact identifiability statement. No sampled data are generated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_dimer_observability import AXES, U, V, dense_map, generator, joint, moments
from src.physics.dimer_modes import (DimerRates, ENERGY_BASIS, coherence_coordinates,
                                     coherence_matrix, dimer_rates, propagate, threshold_time)
from src.physics.kondo_bath import bath_rate

H = .5
C = np.pi*.1**2/4
TOL = 1e-11
AX = {'X': AXES[0], 'Y': AXES[1], 'Z': AXES[2], 'U': U, 'V': V,
      'W': (U+AXES[2])/np.sqrt(2)}
LAYOUTS = {'nine': ((0, 'XY'), (0, 'YZ'), (0, 'WV'), (1, 'YZ'), (1, 'ZX'),
                    (2, 'UV'), (2, 'VZ'), (3, 'XY'), (3, 'ZX')),
           'pauli11': ((0, 'XY'), (0, 'YZ'), (0, 'ZX'), (1, 'XX'), (1, 'YY'),
                       (1, 'YZ'), (2, 'XX'), (2, 'YY'), (2, 'ZX'), (3, 'XY'), (3, 'ZZ'))}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observe(rho, j, k, layout):
    """Produce full moments from the independent dense Davies generator."""
    gen = generator(j, k)
    evolved = [dense_map(rho, gen, n*H, n*H) for n in range(4)]
    return np.array([moments(joint(evolved[n], AX[pair[0]], AX[pair[1]]))
                     for n, pair in LAYOUTS[layout]])


def lookup(layout, values):
    return {(n, name): row for (n, name), row in zip(LAYOUTS[layout], values)}


def initial_vectors(layout, data):
    initial = [(name, value) for (n, name), value in data.items() if n == 0]
    first = np.linalg.solve(np.array([AX[name[0]] for name, _ in initial]),
                            np.array([v[0] for _, v in initial]))
    second = np.linalg.solve(np.array([AX[name[1]] for name, _ in initial]),
                             np.array([v[1] for _, v in initial]))
    return (first+second)/2, (first-second)/2


def extract_D(layout, data, M):
    overlaps = ((1, 'Z'), (2, 'V'), (3, 'X')) if layout == 'nine' else ((1, 'X'), (1, 'Y'), (3, 'Z'))
    choices = []
    for n, axis in overlaps:
        first, second = [], []
        for (t, name), row in data.items():
            if t == n:
                if name[0] == axis:
                    first.append(row[0])
                if name[1] == axis:
                    second.append(row[1])
        if first and second:
            proj = float(AX[axis] @ M)
            if abs(proj) > TOL:
                ratio = (np.mean(first)+np.mean(second))/(2*proj)
                require(ratio > 0, 'nonpositive measured M decay')
                choices.append((abs(proj), ratio**(1/n)))
    e1 = max(choices)[1] if choices else None
    D = []
    for n in range(4):
        matrix, rhs = [], []
        Mn = M*(e1**n if e1 is not None else 0)
        for (t, name), row in data.items():
            if t == n:
                matrix.extend((AX[name[0]], AX[name[1]]))
                rhs.extend((row[0]-AX[name[0]] @ Mn, AX[name[1]] @ Mn-row[1]))
        D.append(np.linalg.lstsq(matrix, rhs, rcond=None)[0])
    return e1, np.array(D)


def generic_rates(D):
    scale = np.max(abs(D))
    if scale <= TOL:
        return None
    D = D/scale
    determinants = D[0]*D[2]-D[1]**2
    component = int(np.argmax(abs(determinants)))
    if abs(determinants[component]) <= TOL:
        return None
    d = D[:, component]
    a, b = np.linalg.solve(np.array([[2*d[1], -d[0]], [2*d[2], -d[1]]]), d[2:])
    require(b > 0, 'invalid recurrence damping')
    es = np.sqrt(b)
    cosine = np.clip(a/es, -1, 1)
    j = np.arccos(cosine)/(4*H)
    ls = -np.log(es)/H
    g, gm = bath_rate(4*j, .2), bath_rate(-4*j, .2)
    slope = C*((g+3*gm)/4-.2/2)
    k = (C*((g+3*gm)/4+.2/2)-ls)/slope
    require(.4-1e-7 <= j <= 1.2+1e-7 and -1e-7 <= k <= 1+1e-7,
            'recurrence produced parameters outside calibration range')
    return float(np.clip(j, .4, 1.2)), float(np.clip(k, 0, 1))


def quadrupole_rate(layout, data):
    """Extract E2 using only repeated measured quadrupole components."""
    c = lambda n, name: data[(n, name)][2]
    if layout == 'nine':
        yz = c(0, 'YZ')
        if abs(yz) > TOL:
            return c(1, 'YZ')/yz
        zx_h = c(1, 'ZX')
        if abs(zx_h) > TOL:
            return -np.sqrt(2)*c(2, 'VZ')/zx_h
        xy = c(0, 'XY')
        if abs(xy) > TOL:
            return np.cbrt(c(3, 'XY')/xy)
        uv = np.sqrt(2)*c(0, 'WV')
        if abs(uv) > TOL:
            return np.sqrt(c(2, 'UV')/uv)
    else:
        for n, name in ((1, 'YZ'), (2, 'ZX'), (3, 'XY')):
            base = c(0, name)
            if abs(base) > TOL:
                return (c(n, name)/base)**(1/n)
        diff1 = c(1, 'XX')-c(1, 'YY')
        if abs(diff1) > TOL:
            return (c(2, 'XX')-c(2, 'YY'))/diff1
    return None


def model_observations(layout, op, rates):
    out = []
    for n, name in LAYOUTS[layout]:
        evolved = propagate(op, rates, n*H)
        out.extend(moments(joint(evolved, AX[name[0]], AX[name[1]])))
    return np.asarray(out)


def generic_coordinates(layout, values, j, k):
    rates = dimer_rates(j, .1, .2, k)
    base = model_observations(layout, np.eye(4)/4, rates)
    operators = [ENERGY_BASIS @ coherence_matrix(v) @ ENERGY_BASIS.conj().T for v in np.eye(12)]
    for i in range(3):
        op = np.zeros((4, 4), dtype=complex)
        op[i, i], op[3, 3] = 1, -1
        operators.append(ENERGY_BASIS @ op @ ENERGY_BASIS.conj().T)
    matrix = np.column_stack([model_observations(layout, op, rates) for op in operators])
    solution = np.linalg.lstsq(matrix, values.ravel()-base, rcond=None)[0]
    residual = float(np.max(abs(matrix @ solution-(values.ravel()-base))))
    require(residual < 1e-8, 'generic inversion residual')
    return solution[:12], rates


def triplet_coordinates(layout, values, e1, e2):
    # Missing rates correspond to absent modes, so any positive substitute
    # has no effect on the reconstructed coherence crossing.
    if e1 is None and e2 is None:
        return np.zeros(12), None
    if e1 is None:
        e1 = e2
    if e2 is None:
        e2 = e1
    require(0 < e1 < 1 and 0 < e2 < 1, 'invalid triplet damping')
    l1, l2 = -np.log(e1)/H, -np.log(e2)/H
    rates = DimerRates(1., (3*l1-l2)/2, 0., (l2-l1)/2)
    indices = (3, 4, 5, 9, 10, 11)
    ops = [ENERGY_BASIS @ coherence_matrix(np.eye(12)[i]) @ ENERGY_BASIS.conj().T for i in indices]
    mz = np.diag([0, .5, 0, -.5])
    ops.append(ENERGY_BASIS @ mz @ ENERGY_BASIS.conj().T)
    # Discard isotropic diagonal correlations; XX-YY removes the population
    # component and leaves the needed rank-two contrast.
    select = []
    for i, (_, name) in enumerate(LAYOUTS[layout]):
        select.extend((3*i, 3*i+1))
        if name[0] != name[1]:
            select.append(3*i+2)
    def selected(v):
        parts = list(v[select])
        if layout == 'pauli11':
            pos = {entry: i for i, entry in enumerate(LAYOUTS[layout])}
            for n in (1, 2):
                parts.append(v[3*pos[(n, 'XX')]+2]-v[3*pos[(n, 'YY')]+2])
        return np.asarray(parts)
    matrix = np.column_stack([selected(model_observations(layout, op, rates)) for op in ops])
    rhs = selected(values.ravel())
    x = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    require(np.max(abs(matrix @ x-rhs)) < 1e-8, 'triplet inversion residual')
    coords = np.zeros(12)
    coords[list(indices)] = x[:6]
    return coords, rates


def infer(layout, values):
    """Return threshold and branch using only measured moments."""
    require(layout in LAYOUTS and np.asarray(values).shape == (len(LAYOUTS[layout]), 3), 'bad observations')
    data = lookup(layout, values)
    M, _ = initial_vectors(layout, data)
    e1, D = extract_D(layout, data, M)
    identified = generic_rates(D)
    if identified is not None:
        j, k = identified
        coords, rates = generic_coordinates(layout, values, j, k)
        branch = 'singlet_triplet'
    else:
        e2 = quadrupole_rate(layout, data)
        coords, rates = triplet_coordinates(layout, values, e1, e2)
        j = k = None
        branch = 'triplet_only' if rates is not None else 'zero_coherence'
    if np.max(abs(coords)) <= TOL:
        branch, rates = 'zero_coherence', None
    time = None if rates is None else float(threshold_time(coords, rates))
    if time is not None:
        require(np.isfinite(time), 'undefined threshold')
    return {'branch': branch, 'J': j, 'k': k, 'time': time, 'E1': e1,
            'tolerance': TOL}


def energy_state(entries=(), populations=None):
    energy = np.diag(populations if populations is not None else [.25]*4).astype(complex)
    for i, j, value in entries:
        energy[i, j], energy[j, i] = value, np.conj(value)
    require(np.linalg.eigvalsh(energy).min() >= -1e-13, 'invalid test state')
    return ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T


def test_states():
    """Fixed representatives, including individual and mixed triplet modes."""
    rng = np.random.default_rng(152901)
    random_states = []
    for _ in range(3):
        x = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
        rho = x @ x.conj().T
        random_states.append(rho/np.trace(rho))
    return {
        'random_0': random_states[0], 'random_1': random_states[1], 'random_2': random_states[2],
        'singlet_triplet_only': energy_state([(0, 1, .04j)]),
        'rank1_x': energy_state([(1, 2, .04), (2, 3, .04)]),
        'rank1_y': energy_state([(1, 2, .04j), (2, 3, .04j)]),
        'rank2_zx': energy_state([(1, 2, .04), (2, 3, -.04)]),
        'rank2_yz': energy_state([(1, 2, .04j), (2, 3, -.04j)]),
        'rank2_diagonal': energy_state([(1, 3, .04)]),
        'rank2_xy': energy_state([(1, 3, .04j)]),
        'rank1_plus_rank2': energy_state([(1, 2, .04), (2, 3, .04), (1, 3, .04j)]),
        'zero_coherence': energy_state(),
        'zero_coherence_nonzero_Mz': energy_state(populations=[.25, .3, .25, .2]),
    }


def run():
    states = test_states()
    results = {}
    for layout in LAYOUTS:
        records = []
        for name, rho in states.items():
            for j in (.4, .8, 1.2):
                for k in (0., .5, 1.):
                    data = observe(rho, j, k, layout)
                    result = infer(layout, data)
                    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
                    true = float(threshold_time(coherence_coordinates(energy), dimer_rates(j, .1, .2, k)))
                    if np.isnan(true):
                        require(result['time'] is None, f'{layout}/{name}: zero coherence misclassified')
                        error = None
                    else:
                        require(result['time'] is not None, f'{layout}/{name}: missing crossing')
                        error = abs(result['time']-true)
                        require(error < 1e-6, f'{layout}/{name}: crossing error {error}')
                    records.append({'state': name, 'J': j, 'k': k, 'branch': result['branch'],
                                    'inferred_J': result['J'], 'inferred_k': result['k'],
                                    'true_time': None if np.isnan(true) else true,
                                    'predicted_time': result['time'], 'absolute_error': error})
        results[layout] = {'cells': [f'{name}@{n}h' for n, name in LAYOUTS[layout]],
                           'cases': len(records), 'records': records}
    return {'numerical_tolerance': TOL, 'step': H, 'layouts': results,
            'scope': 'deterministic examples; numerical tolerance is not the exact theorem'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    if path.exists():
        parser.error('output already exists')
    payload = json.dumps(run(), indent=2, allow_nan=False)+'\n'
    with path.open('x') as stream:
        stream.write(payload)


if __name__ == '__main__':
    main()
