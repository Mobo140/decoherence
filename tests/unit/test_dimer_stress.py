import math
import time

import numpy as np
import pytest
import qutip as qt
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

from src.evaluation import dimer_prefix as prefix
from src.evaluation.dimer_stress import (DEPHASING_RATE, coherence_dephasing,
    dephasing_labels, generate_matched_cases, propagate_dephasing)
from src.physics.dimer_modes import (DimerRates, ENERGY_BASIS, coherence_coordinates,
                                     coherence_decay, dimer_rates, propagate, threshold_time)
from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators


def physical_generator(J, k):
    p = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.]))
    h = qt.Qobj(J*sum(np.kron(x, x) for x in p), dims=[[2, 2], [2, 2]])
    root = float(jn_zeros(0, 1)[0])
    x = 0 if k == 1 else root if k == 0 else brentq(lambda value: j0(value)**2-k, 0, root)
    collapse = kondo_collapse_operators(h, chain_spin_operators(2), [0, x], rho_J=.1, kT=.2, k_F=1, dim=2)
    fz = qt.Qobj((np.kron(p[2], np.eye(2))+np.kron(np.eye(2), p[2]))/2, dims=[[2, 2], [2, 2]])
    return (qt.liouvillian(None, collapse).full(), qt.liouvillian(h, []).full(),
            qt.liouvillian(None, [np.sqrt(DEPHASING_RATE)*fz]).full())


@pytest.mark.parametrize('J,k', [(.4, 0.), (.8, .5), (1.2, 1.)])
def test_original_dense_generator_commutes_and_matches_extra_dephasing(J, k):
    diss, unit, extra = physical_generator(J, k)
    assert np.max(abs(extra @ diss-diss @ extra)) < 1e-14
    rho = prefix.draw_initial_state(4721, 3)
    rates = dimer_rates(J, .1, .2, k)
    for w, t in ((0., 0.), (3.4, .75), (20., 17.)):
        vector = expm(diss*w+unit*t+extra*t) @ rho.reshape(-1, order='F')
        expected = vector.reshape((4, 4), order='F')
        actual = propagate_dephasing(rho, rates, w, t)
        np.testing.assert_allclose(actual, expected, atol=3e-13)
        assert np.min(np.linalg.eigvalsh(actual)) >= -1e-12
        assert np.trace(actual) == pytest.approx(1)
        coords = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
        evolved = ENERGY_BASIS.conj().T @ actual @ ENERGY_BASIS
        expected_coherence = 2*np.sum(abs(evolved[np.triu_indices(4, 1)]))
        assert float(coherence_dephasing(coords, rates, w, t)) == pytest.approx(expected_coherence, abs=1e-13)


def test_analytic_pure_mode_lifetimes_and_mixing_invariance():
    rates = dimer_rates(.8, .1, .2, .5)
    for i, j, add in ((0, 1, DEPHASING_RATE/2), (0, 2, 0), (1, 3, 2*DEPHASING_RATE)):
        vec = np.zeros(4, complex); vec[i] = vec[j] = 1/np.sqrt(2)
        rho_e = np.outer(vec, vec.conj())
        c = coherence_coordinates(rho_e)
        original_rate = rates.singlet_triplet if i == 0 else rates.rank2
        expected = 1/(original_rate+add)
        assert float(coherence_dephasing(c, rates, expected, expected)) == pytest.approx(1/math.e, abs=1e-13)
        mixed_e = .9*rho_e+.1*np.eye(4)/4
        mixed_c = coherence_coordinates(mixed_e)
        for w in (0, 1, 20, 200):
            assert coherence_decay(mixed_c, rates, w) == pytest.approx(.9*coherence_decay(c, rates, w), abs=1e-14)
            assert coherence_dephasing(mixed_c, rates, w, w) == pytest.approx(.9*coherence_dephasing(c, rates, w, w), abs=1e-14)
        assert float(threshold_time(mixed_c, rates)) == pytest.approx(float(threshold_time(c, rates)), abs=1e-10)


def test_matched_cases_original_and_independent_shots():
    start = time.perf_counter()
    cases = generate_matched_cases(4721, 0)
    print('matched cases seconds:', time.perf_counter()-start)
    assert list(cases) == ['nominal', 'impure', 'dephasing']
    original = prefix.generate_case(4721, 0)
    np.testing.assert_array_equal(cases['nominal'].counts, original.counts)
    np.testing.assert_array_equal(cases['nominal'].window, original.window)
    assert cases['nominal'].parameters == cases['impure'].parameters == cases['dephasing'].parameters
    a, b = cases['nominal'].labels, cases['impure'].labels
    assert a.continuous_defined == b.continuous_defined
    assert a.continuous_censored == b.continuous_censored
    np.testing.assert_allclose(a.continuous, b.continuous, rtol=0, atol=1e-8)
    np.testing.assert_allclose(a.threshold_exposure, b.threshold_exposure, rtol=0, atol=1e-8)
    assert b.initial_coherence == pytest.approx(.9*a.initial_coherence, abs=1e-13)
    rho = prefix.draw_initial_state(4721, 0)
    mixed = .9*rho+.1*np.eye(4)/4
    rates = dimer_rates(original.parameters.J, .1, .2, original.parameters.k)
    noise = prefix.draw_innovations(4721, 0)
    grid, factor, integral = prefix.exposure_path(noise, original.parameters.s, original.parameters.tau)
    independent = prefix.compute_labels(mixed, rates, grid, factor, integral)
    assert b == independent
    for w, t in ((0., 0.), (7., 4.), (80., 17.)):
        for evolve in (lambda x: propagate(x, rates, w, phase_time=t),
                       lambda x: propagate_dephasing(x, rates, w, t)):
            pure_energy = ENERGY_BASIS.conj().T @ evolve(rho) @ ENERGY_BASIS
            mixed_energy = ENERGY_BASIS.conj().T @ evolve(mixed) @ ENERGY_BASIS
            np.testing.assert_allclose(coherence_coordinates(mixed_energy),
                                       .9*coherence_coordinates(pure_energy), atol=1e-13)
    for name in cases:
        assert cases[name].counts.shape == (20, 9, 4)
        np.testing.assert_array_equal(cases[name].counts.sum(axis=-1), 1000)
        np.testing.assert_array_equal(prefix.window_from_counts(cases[name].counts), cases[name].window)
    assert not np.array_equal(cases['nominal'].counts, cases['impure'].counts)


def test_future_change_preserves_all_prefixes_but_changes_labels():
    noise = prefix.draw_innovations(4731, 0)
    altered = noise.copy(); altered[round(19/prefix.OU_STEP)+1:] += 2
    a = generate_matched_cases(4731, 0, innovations=noise)
    b = generate_matched_cases(4731, 0, innovations=altered)
    for name in a:
        np.testing.assert_array_equal(a[name].counts, b[name].counts)
        np.testing.assert_array_equal(a[name].window, b[name].window)
        assert a[name].labels.continuous != pytest.approx(b[name].labels.continuous)


def test_dephasing_label_observed_censored_and_undefined():
    grid, factor, integral = prefix.exposure_path(np.zeros(round(prefix.HORIZON/prefix.OU_STEP)+1), 0., 1.)
    rates = dimer_rates(.8, .1, .2, .5)
    rho = prefix.draw_initial_state(4732, 0)
    label = dephasing_labels(rho, rates, grid, factor, integral)
    assert label.continuous_defined and not label.continuous_censored
    assert label.threshold_exposure == pytest.approx(label.continuous)
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    c = coherence_coordinates(energy)
    assert coherence_dephasing(c, rates, label.threshold_exposure, label.continuous) == pytest.approx(label.initial_coherence/math.e, abs=1e-11)
    zero = np.zeros((4, 4), complex); zero[0, 0] = 1
    undefined = dephasing_labels(zero, rates, grid, factor, integral)
    assert not undefined.continuous_defined and np.isnan(undefined.threshold_exposure)
    vec = np.array([1., 0, 1., 0])/np.sqrt(2)
    frozen = ENERGY_BASIS @ np.outer(vec, vec) @ ENERGY_BASIS.conj().T
    censored = dephasing_labels(frozen, DimerRates(3.2, 0., 0., 0.), grid, factor, integral)
    assert censored.continuous_defined and censored.continuous_censored and np.isnan(censored.threshold_exposure)
