import numpy as np
import pytest
import qutip as qt
from scipy.linalg import expm
from scipy.special import j0, jn_zeros

from src.physics.dimer_modes import (
    ENERGY_BASIS, coherence_coordinates, coherence_decay, coherence_matrix,
    dimer_rates, propagate, threshold_time,
)
from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators
from src.physics.paulis import SIGMA_X, SIGMA_Y, SIGMA_Z


def generator(x):
    J, rho_J, kT = .73, .1, .91
    h = J * sum(np.kron(s, s) for s in (SIGMA_X, SIGMA_Y, SIGMA_Z))
    ham = qt.Qobj(h, dims=[[2, 2], [2, 2]])
    cops = kondo_collapse_operators(ham, chain_spin_operators(2), [0, x],
                                    rho_J=rho_J, kT=kT, k_F=1, dim=2)
    diss = qt.liouvillian(None, cops).full()
    unitary = qt.liouvillian(ham, []).full()
    return dimer_rates(J, rho_J, kT, j0(x)**2), diss, unitary


def dense_map(a, diss, unitary, duration, phase_time):
    vector = expm(diss*duration + unitary*phase_time) @ a.reshape(16, order='F')
    return vector.reshape((4, 4), order='F')


@pytest.mark.parametrize('x', [0., .83, float(jn_zeros(0, 1)[0])])
def test_exact_full_linear_map_against_qutip(x):
    rates, diss, unitary = generator(x)
    for i in range(4):
        for j in range(4):
            a = np.zeros((4, 4), complex)
            a[i, j] = 1
            np.testing.assert_allclose(propagate(a, rates, 2.4, .57),
                                       dense_map(a, diss, unitary, 2.4, .57), atol=3e-14, rtol=0)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    actual = propagate(rho, rates, 3.2)
    np.testing.assert_allclose(actual, dense_map(rho, diss, unitary, 3.2, 3.2), atol=3e-14, rtol=0)
    np.testing.assert_allclose(propagate(rho, rates, 0), rho, atol=1e-14)
    assert np.trace(actual) == pytest.approx(1)
    assert np.linalg.eigvalsh(actual).min() >= -1e-14


def test_equilibrium_and_k1_singlet_conservation():
    rates, _, _ = generator(.8)
    boltzmann = np.exp(-rates.gap/.91)
    equilibrium = ENERGY_BASIS @ np.diag([1, boltzmann, boltzmann, boltzmann]) @ ENERGY_BASIS.conj().T / (1 + 3*boltzmann)
    np.testing.assert_allclose(propagate(equilibrium, rates, 11), equilibrium, atol=1e-14)
    rates, _, _ = generator(0)
    singlet = np.outer(ENERGY_BASIS[:, 0], ENERGY_BASIS[:, 0].conj())
    np.testing.assert_allclose(propagate(singlet, rates, 500), singlet, atol=1e-14)


def test_coordinates_decay_and_threshold_batch():
    rates, _, _ = generator(.9)
    rng = np.random.default_rng(9)
    coords = rng.normal(size=(3, 5, 12))
    coords[0, 0] *= 1e-300
    np.testing.assert_allclose(coherence_coordinates(coherence_matrix(coords)), coords)
    times = threshold_time(coords, rates)
    assert times.shape == (3, 5)
    for index in np.ndindex(times.shape):
        v = coords[index]
        mat = ENERGY_BASIS @ coherence_matrix(v) @ ENERGY_BASIS.conj().T
        evolved = ENERGY_BASIS.conj().T @ propagate(mat, rates, float(times[index])) @ ENERGY_BASIS
        initial = 2*np.abs(coherence_matrix(v)[np.triu_indices(4, 1)]).sum()
        actual = 2*np.abs(evolved[np.triu_indices(4, 1)]).sum()
        assert actual / initial == pytest.approx(1/np.e, rel=1e-12)
        assert coherence_decay(v, rates, times[index]) / initial == pytest.approx(1/np.e, rel=1e-12)
    assert np.isnan(threshold_time(np.zeros(12), rates))
    assert np.isnan(threshold_time(np.ones(12), dimer_rates(1, 0, 1, .5)))


def test_pure_mode_thresholds():
    rates, _, _ = generator(.5)
    for indices, rate in [([0], rates.singlet_triplet), ([3, 5], rates.rank1),
                          ([3, 5], rates.rank2), ([4], rates.rank2)]:
        v = np.zeros(12)
        v[indices] = 1
        if rate == rates.rank2 and len(indices) == 2:
            v[5] = -1
        assert threshold_time(v, rates) == pytest.approx(1/rate, rel=1e-13)


@pytest.mark.parametrize("J", [.4, 1.2])
def test_study_parameter_extremes(J):
    h = J * sum(np.kron(s, s) for s in (SIGMA_X, SIGMA_Y, SIGMA_Z))
    ham = qt.Qobj(h, dims=[[2, 2], [2, 2]])
    cops = kondo_collapse_operators(ham, chain_spin_operators(2), [0, 1.2],
                                    rho_J=.1, kT=.2, k_F=1, dim=2)
    diss, unitary = qt.liouvillian(None, cops).full(), qt.liouvillian(ham, []).full()
    rates = dimer_rates(J, .1, .2, j0(1.2)**2)
    a = np.arange(16).reshape(4, 4) + 1j*np.arange(16).reshape(4, 4).T
    # Matrix exponential over long times accumulates floating-point error.
    np.testing.assert_allclose(propagate(a, rates, 400, 137),
                               dense_map(a, diss, unitary, 400, 137), atol=3e-12, rtol=0)
