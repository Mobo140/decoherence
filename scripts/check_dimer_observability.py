"""Independent dense-Liouvillian and Pauli-inversion checks for dimer designs."""
from __future__ import annotations

import argparse
import itertools
import json
from math import pi
from pathlib import Path

import numpy as np
import qutip as qt
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates, coherence_coordinates, threshold_time
from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators
from src.evaluation.dimer_probe import probe_probabilities

I = np.eye(2)
P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
AXES = np.eye(3)
U, V = (AXES[0]+AXES[1])/np.sqrt(2), (-AXES[0]+AXES[1])/np.sqrt(2)
CELLS = ((AXES[0], AXES[1]), (AXES[1], AXES[2]), (AXES[2], AXES[0]))


def generator(J, k):
    """Use original bath collapse operators, not the reduced-mode propagator."""
    x = 0 if k == 1 else (float(jn_zeros(0, 1)[0]) if k == 0 else
                         brentq(lambda z: j0(z)**2-k, 0, float(jn_zeros(0, 1)[0])))
    h = qt.Qobj(J*sum(np.kron(s, s) for s in P), dims=[[2, 2], [2, 2]])
    cops = kondo_collapse_operators(h, chain_spin_operators(2), [0, x],
                                    rho_J=.1, kT=.2, k_F=1, dim=2)
    return qt.liouvillian(None, cops).full(), qt.liouvillian(h, []).full()


def dense_map(rho, generators, exposure, phase):
    diss, unitary = generators
    return (expm(diss*exposure + unitary*phase) @ rho.reshape(16, order='F')).reshape(4, 4, order='F')


def joint(rho, a, b):
    pa, pb = np.einsum('i,ijk->jk', a, P), np.einsum('i,ijk->jk', b, P)
    return np.array([np.trace(rho @ np.kron((I+s*pa)/2, (I+t*pb)/2)).real
                     for s in (1, -1) for t in (1, -1)])


def moments(p):
    return p[0]+p[1]-p[2]-p[3], p[0]-p[1]+p[2]-p[3], p[0]-p[1]-p[2]+p[3]


def five_probabilities(rho, generators, h, exposure):
    delayed = dense_map(rho, generators, exposure, h)
    return np.array([*(joint(rho, a, b) for a, b in CELLS),
                     joint(delayed, U, V), joint(delayed, AXES[1], AXES[2])])


def pauli_inversion(probabilities, J, k, h, exposure):
    """Invert five actual joint distributions; return energy coherences.

    Independent Pauli expansion sets the unobserved diagonal correlations to
    any convenient values with the recovered Cxx-Cyy. These choices do not
    affect energy-basis off-diagonal entries.
    """
    s = np.sin(4*J*h)
    if abs(s) < 1e-10:
        raise ValueError('quadrature alias: sin(4 J h) vanishes')
    rates = dimer_rates(J, .1, .2, k)
    m1, m2, C = np.zeros(3), np.zeros(3), np.zeros((3, 3))
    for (i, j), p in zip(((0, 1), (1, 2), (2, 0)), probabilities[:3]):
        m1[i], m2[j], C[i, j] = moments(p)
    M, D = (m1+m2)/2, (m1-m2)/2
    M_h = M*np.exp(-rates.rank1*exposure)
    uh, _, cuv = moments(probabilities[3])
    yh, zh, _ = moments(probabilities[4])
    D_h = np.array([0., yh-M_h[1], M_h[2]-zh])
    D_h[0] = np.sqrt(2)*uh - M_h[0]-M_h[1]-D_h[1]
    decay = np.exp(-rates.singlet_triplet*exposure)
    c = np.cos(4*J*h)
    A = (c*D - D_h/decay)/s
    A_h = decay*(c*A+s*D)
    C[1, 0], C[2, 1], C[0, 2] = C[0, 1]-2*A[2], C[1, 2]-2*A[0], C[2, 0]-2*A[1]
    difference = -2*(cuv-A_h[2])*np.exp(rates.rank2*exposure)
    C[0, 0], C[1, 1] = difference/2, -difference/2
    rho = np.kron(I, I).astype(complex)
    for i in range(3):
        rho += m1[i]*np.kron(P[i], I) + m2[i]*np.kron(I, P[i])
        for j in range(3):
            rho += C[i, j]*np.kron(P[i], P[j])
    rho /= 4
    return coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)


def coordinates(rho):
    return coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)


def local(state):
    """Local spin differences and antisymmetric correlations."""
    m1 = np.array([np.trace(state @ np.kron(x, I)).real for x in P])
    m2 = np.array([np.trace(state @ np.kron(I, x)).real for x in P])
    corr = np.array([[np.trace(state @ np.kron(x, y)).real for y in P] for x in P])
    antisymmetric = np.array([
        corr[1, 2] - corr[2, 1], corr[2, 0] - corr[0, 2],
        corr[0, 1] - corr[1, 0],
    ]) / 2
    return (m1 - m2) / 2, antisymmetric


def energy_coherence(rho):
    c = coordinates(rho)
    return float(2 * np.sum(np.abs(c[:6] + 1j * c[6:])))


def piecewise_exposure(t, horizon, prefix_eta, future_eta):
    return prefix_eta * min(t, horizon) + future_eta * max(t - horizon, 0.)


def future_intensity_witness():
    """Same measured history with two future scalar intensity profiles."""
    J, k, horizon = .8, .5, 20.
    rates, gen = dimer_rates(J, .1, .2, k), generator(J, k)
    energy = np.eye(4, dtype=complex) / 4
    energy[0, 1] = energy[1, 0] = .06
    energy[1, 3], energy[3, 1] = .09j, -.09j
    rho = ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T
    exposure_root = float(threshold_time(coordinates(rho), rates))
    initial = energy_coherence(rho)
    paths = []
    for eta in (.5, 2.):
        root = horizon + (exposure_root - horizon) / eta
        exposure = piecewise_exposure(root, horizon, 1., eta)
        evolved = dense_map(rho, gen, exposure, root)
        dense_root = brentq(
            lambda t: energy_coherence(dense_map(
                rho, gen, piecewise_exposure(t, horizon, 1., eta), t)) / initial - 1/np.e,
            horizon, root + 10., xtol=1e-10)
        paths.append({'future_eta': eta, 'threshold_time': root,
                      'dense_root': dense_root,
                      'dense_threshold_ratio': energy_coherence(evolved) / initial,
                      'exposure_at_root': exposure})
    prefix_errors = [float(np.max(abs(
        dense_map(rho, gen, piecewise_exposure(t, horizon, 1., .5), t) -
        dense_map(rho, gen, piecewise_exposure(t, horizon, 1., 2.), t))))
                     for t in (0., .5, 10., horizon)]
    return {'J': J, 'k': k, 'horizon': horizon, 'prefix_eta': 1.,
            'prefix_times': [0., .5, 10., horizon],
            'prefix_density_max_differences': prefix_errors,
            'minimum_eigenvalue': float(np.linalg.eigvalsh(rho).min()),
            'paths': paths}


def hidden_k_intensity_witness():
    """Match every density-matrix entry on a prefix by rescaling intensity."""
    J, horizon = .4, 20.
    rates0, rates1 = dimer_rates(J, .1, .2, 0.), dimer_rates(J, .1, .2, .5)
    scale = rates0.rank2 / rates1.rank2
    p = np.exp(-8.) / (1 + 3*np.exp(-8.))
    energy = np.diag([1 - 3*p, p, p, p]).astype(complex)
    energy[1, 3] = energy[3, 1] = 1e-4
    rho = ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T
    generators = [generator(J, 0.), generator(J, .5)]
    etas = [1., scale]
    times = (0., .5, 10., horizon)
    prefix = [float(np.max(abs(dense_map(rho, generators[0], t, t) -
                                   dense_map(rho, generators[1], scale*t, t))))
              for t in times]
    initial = energy_coherence(rho)
    paths = []
    for k, eta, rates, gen in zip((0., .5), etas, (rates0, rates1), generators):
        root_exposure = float(threshold_time(coordinates(rho), rates))
        root = horizon + root_exposure - eta*horizon
        exposure = piecewise_exposure(root, horizon, eta, 1.)
        evolved = dense_map(rho, gen, exposure, root)
        dense_root = brentq(
            lambda t: energy_coherence(dense_map(
                rho, gen, piecewise_exposure(t, horizon, eta, 1.), t)) / initial - 1/np.e,
            horizon, root + 10., xtol=1e-9)
        paths.append({'k': k, 'prefix_eta': eta, 'prefix_exposure': eta*horizon,
                      'root_exposure': exposure, 'threshold_time': root,
                      'dense_root': dense_root,
                      'dense_threshold_ratio': energy_coherence(evolved) / initial})
    probe_h = pi/(8*J)
    probe = [probe_probabilities(J, k, eta*probe_h) for k, eta in zip((0., .5), etas)]
    spin = np.array([1, np.exp(1j*pi/4)]) / np.sqrt(2)
    vector = np.kron(spin, spin)
    probe_state = np.outer(vector, vector.conj())
    dense_probe = [joint(dense_map(probe_state, gen, eta*probe_h, probe_h), AXES[0], AXES[1])
                   for gen, eta in zip(generators, etas)]
    return {'J': J, 'horizon': horizon, 'epsilon': 1e-4, 'triplet_population': float(p),
            'minimum_eigenvalue': float(np.linalg.eigvalsh(rho).min()),
            'prefix_times': list(times), 'prefix_density_max_differences': prefix,
            'probe_delay': probe_h,
            'probe_max_probability_difference': float(np.max(abs(probe[0] - probe[1]))),
            'probe_dense_formula_max_error': float(max(np.max(abs(a-b)) for a, b in zip(probe, dense_probe))),
            'paths': paths}


def coalescence_witness():
    """Two-point finite-shot MAE bounds for increasingly close exact laws."""
    J, k, delay, budget = .8, .5, .5, 63000
    rates, gen = dimer_rates(J, .1, .2, k), generator(J, k)
    cells = 5
    results = []
    for epsilon in (.05, 1e-3, 1e-5, 1e-7, 1e-9):
        states = []
        for i, j in ((0, 1), (1, 3)):
            energy = np.eye(4, dtype=complex) / 4
            energy[i, j] = energy[j, i] = epsilon
            states.append(ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T)
        probabilities = [five_probabilities(rho, gen, delay, delay) for rho in states]
        # 1 - affinity = sum (sqrt(p)-sqrt(q))^2 / 2, avoiding
        # catastrophic cancellation when the two laws coalesce.
        loss = .5 * np.sum((np.sqrt(probabilities[0]) - np.sqrt(probabilities[1]))**2, axis=1)
        log_affinity = float((budget // cells) * np.sum(np.log1p(-loss)))
        tv_bound = float(np.sqrt(-np.expm1(2*log_affinity)))
        times = [float(threshold_time(coordinates(rho), rates)) for rho in states]
        span = abs(times[0] - times[1])
        results.append({'epsilon': epsilon, 'threshold_times': times,
                        'log_product_affinity': log_affinity, 'tv_upper_bound': tv_bound,
                        'mae_lower_bound': span/2*(1-tv_bound),
                        'constant_midpoint_mae_upper_bound': span/2})
    return {'J': J, 'k': k, 'delay': delay, 'budget': budget,
            'shots_per_cell': budget // cells, 'cases': results}


def counterexamples():
    J, k = .8, .5
    gen, rates = generator(J, k), dimer_rates(J, .1, .2, k)
    a = np.eye(4, dtype=complex)/4
    a[0, 1] = a[1, 0] = .06
    b = a.copy()
    b[1, 3], b[3, 1] = .09j, -.09j
    mixed = [ENERGY_BASIS @ x @ ENERGY_BASIS.conj().T for x in (a, b)]
    parallel = [max(abs(joint(dense_map(mixed[0], gen, t, t), axis, axis)-
                            joint(dense_map(mixed[1], gen, t, t), axis, axis)))
                for t in (0, .5, 19, 100) for axis in AXES]
    bell = np.array([1, 0, 0, 1j])/np.sqrt(2)
    other = np.array([0, 1, 0, 0])
    pure_xy = [np.outer(x, x.conj()) for x in (bell, other)]
    xz, zx, yy = np.kron(P[0], P[2]), np.kron(P[2], P[0]), np.kron(P[1], P[1])
    pair = [(np.eye(4)+xz+sign*zx+sign*yy)/4 for sign in (1, -1)]
    rotation = expm(-1j*pi/4*P[2])
    rotation = np.kron(rotation, rotation)
    rotated = [rotation @ x @ rotation.conj().T for x in pair]
    pure_diffs = []
    for states, axes in ((pure_xy, (0, 1)), (pair, (0, 2)), (rotated, (1, 2))):
        pure_diffs.append(max(np.max(abs(joint(states[0], AXES[i], AXES[i])-
                                         joint(states[1], AXES[i], AXES[i]))) for i in axes))
    # The same five laws can hide a different decay rate when k is unknown.
    e = np.eye(4, dtype=complex)/4
    e[1, 3], e[3, 1] = .08j, -.08j
    state = ENERGY_BASIS @ e @ ENERGY_BASIS.conj().T
    unknown = [five_probabilities(state, generator(J, value), .5, .5) for value in (0, .5)]
    return {'parallel_max_probability_difference': float(max(parallel)),
            'parallel_thresholds': [float(threshold_time(coordinates(x), rates)) for x in mixed],
            'pure_two_cell_max_probability_differences': [float(x) for x in pure_diffs],
            'pure_two_cell_thresholds': [[float(threshold_time(coordinates(x), rates)) for x in states]
                                         for states in (pure_xy, pair, rotated)],
            'unknown_k_probability_difference': float(np.max(abs(unknown[0]-unknown[1]))),
            'unknown_k_thresholds': [float(threshold_time(coordinates(state), dimer_rates(J, .1, .2, value))) for value in (0, .5)]}


def independent_design(gen, h, exposure, cells):
    """Rows from direct projector traces of a complete traceless basis."""
    pairs = list(itertools.combinations(range(4), 2))
    operators = []
    for phase in (1, 1j):
        for i, j in pairs:
            op = np.zeros((4, 4), complex)
            op[i, j], op[j, i] = phase, np.conj(phase)
            operators.append(ENERGY_BASIS @ op @ ENERGY_BASIS.conj().T)
    for i in range(3):
        op = np.zeros((4, 4), complex)
        op[i, i], op[3, 3] = 1, -1
        operators.append(ENERGY_BASIS @ op @ ENERGY_BASIS.conj().T)
    evolved = [dense_map(op, gen, exposure, h) for op in operators]
    result = []
    for a, b, delayed in cells:
        basis = evolved if delayed else operators
        # First three probabilities suffice since their sum with the fourth is zero.
        result.append(np.array([joint(op, a, b)[:3] for op in basis]).T)
    return np.array(result)


def enumeration():
    gen = generator(.8, .5)
    cells = [(a, b, t) for t in (0, 1) for a in AXES for b in AXES]
    design = independent_design(gen, .5, .5, cells)
    target = np.eye(15)[:12]
    results = {}
    for size in range(1, 7):
        best, identifiable = 0, 0
        example = None
        for subset in itertools.combinations(range(18), size):
            mat = design[list(subset)].reshape(-1, 15)
            rank = np.linalg.matrix_rank(mat, tol=1e-10)
            best = max(best, int(rank))
            if size >= 4 and rank >= 12 and np.linalg.matrix_rank(np.vstack((mat, target)), tol=1e-10) == rank:
                identifiable += 1
                if example is None:
                    example = list(subset)
        results[str(size)] = {'best_rank': best, 'identifiable_count': identifiable,
                              'example_indices': example}
    return {'ordering': 't=0 then t=.5, each XX XY XZ YX YY YZ ZX ZY ZZ', 'sizes': results}


def run(include_enumeration=True):
    rng = np.random.default_rng(42)
    cases, sign_errors, probe_errors, continuation = [], [], [], []
    for J in (.4, .8, 1.2):
        for k in (0., .5, 1.):
            gen = generator(J, k)
            rates = dimer_rates(J, .1, .2, k)
            for h, w in ((.5, 2.), (pi/(8*J), 7.)):
                errors = []
                for _ in range(4):
                    z = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
                    rho = z @ z.conj().T
                    rho /= np.trace(rho)
                    delayed = dense_map(rho, gen, w, h)
                    probs = five_probabilities(rho, gen, h, w)
                    errors.append(float(np.max(abs(pauli_inversion(probs, J, k, h, w)-coordinates(rho)))))
                    D, A = local(rho)
                    Dh, _ = local(delayed)
                    predicted = np.exp(-rates.singlet_triplet*w)*(np.cos(4*J*h)*D-np.sin(4*J*h)*A)
                    sign_errors.append(float(np.max(abs(Dh-predicted))))
                cases.append({'J': J, 'k': k, 'h': h, 'exposure': w, 'max_error': max(errors)})
            spin = np.array([1, np.exp(1j*pi/4)])/np.sqrt(2)
            vector = np.kron(spin, spin)
            probe = np.outer(vector, vector.conj())
            h = pi/(8*J)
            for w in (0., 4., 12.):
                actual = joint(dense_map(probe, gen, w, h), AXES[0], AXES[1])
                probe_errors.append(float(np.max(abs(actual-probe_probabilities(J, k, w)))))
            if J == .8 and k in (0., .5):
                values = [float(np.sum(abs(coordinates(dense_map(probe, gen, w, h))[:6] +
                                                 1j*coordinates(dense_map(probe, gen, w, h))[6:]))*2)
                          for w in (4., 12., 30.)]
                continuation.append({'J': J, 'k': k, 'exposures': [4, 12, 30], 'coherence': values,
                                     'monotone': bool(np.all(np.diff(values) <= 1e-12))})
    gen = generator(.8, .5)
    condition = []
    design_cells = [(a, b, 0) for a, b in CELLS] + [(U, V, 1), (AXES[1], AXES[2], 1)]
    for h in (.05, .5, pi/(8*.8), pi/(4*.8)):
        mat = independent_design(gen, h, .5, design_cells).reshape(-1, 15)
        nuisance = mat[:, 12:]
        eff = mat[:, :12]-nuisance @ np.linalg.pinv(nuisance) @ mat[:, :12]
        sv = np.linalg.svd(eff, compute_uv=False)
        condition.append({'h': h, 'sin_gap_h': float(np.sin(4*.8*h)),
                          'condition': float(sv[0]/sv[-1]) if sv[-1] > 1e-10 else None})
    output = {'cases': cases, 'max_pauli_sign_error': max(sign_errors),
              'max_probe_error': max(probe_errors), 'monotonic_exposure_samples': continuation,
              'future_intensity_witness': future_intensity_witness(),
              'hidden_k_intensity_witness': hidden_k_intensity_witness(),
              'finite_shot_coalescence': coalescence_witness(),
              'conditioning': condition, 'counterexamples': counterexamples()}
    if include_enumeration:
        output['cartesian_enumeration'] = enumeration()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.output).resolve()
    results = (Path(__file__).resolve().parents[1] / 'experiments/results').resolve()
    if path.is_relative_to(results):
        parser.error('output must be outside experiments/results')
    with path.open('w') as stream:
        json.dump(run(), stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
