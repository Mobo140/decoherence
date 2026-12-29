import numpy as np
import pytest

from src.evaluation.dimer_measurements import build_measurement_map
from src.evaluation.dimer_recalibrated import lifetimes
from src.evaluation.dimer_tilted import _basis, estimate, predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates


def states():
    rng = np.random.default_rng(152810)
    x = rng.normal(size=(8, 4, 4))+1j*rng.normal(size=(8, 4, 4))
    rho = x @ x.swapaxes(-1, -2).conj()
    return rho/np.trace(rho, axis1=-2, axis2=-1)[:, None, None]


def test_exact_probabilities_match_independent_measurement_map():
    rho = states()
    j = np.array([.4, .4, .8, 1.2, 1.2, .53, .71, 1.09])
    k = np.array([0, 1, .5, 0, 1, .27, .66, .92])
    for tilted in (False, True):
        cells = tuple((a, b, 0 if i < 3 else .5)
                      for i, (a, b) in enumerate(_basis(tilted)[0]))
        p = probabilities(rho, j, k, tilted)
        for i in range(len(rho)):
            reference = build_measurement_map(dimer_rates(j[i], .1, .2, k[i]), cells)
            np.testing.assert_allclose(p[i], reference.probabilities(rho[i]), rtol=0, atol=8e-16)
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.sum(axis=-1), 1, rtol=0, atol=5e-16)


def test_exact_inversion_and_crossing_for_both_protocols():
    rho = states()
    j = np.linspace(.4, 1.2, len(rho))
    k = np.linspace(0, 1, len(rho))
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    truth = coherence_coordinates(energy)
    expected_t = lifetimes(rho, j, k)
    for tilted in (False, True):
        p = probabilities(rho, j, k, tilted)
        np.testing.assert_allclose(estimate(p, j, k, tilted), truth, rtol=0, atol=2e-14)
        result = predict(p, j, k, tilted)
        np.testing.assert_allclose(result.time, expected_t, rtol=0, atol=2e-11)
        assert not result.fallback.any()


def test_independent_mz_for_misspecified_generator():
    energy = np.diag([.25, .25, .25, .25]).astype(complex)
    energy[0, 2], energy[2, 0] = -.035j, .035j
    energy[1, 3], energy[3, 1] = .045j, -.045j
    shift = np.diag([0, .08, 0, -.08])
    rho = np.array([ENERGY_BASIS @ x @ ENERGY_BASIS.conj().T
                    for x in (energy-shift, energy+shift)])
    assert np.all(np.linalg.eigvalsh(rho) > 0)
    for tilted in (True, False):
        cells = tuple((a, b, 0 if i < 3 else .5)
                      for i, (a, b) in enumerate(_basis(tilted)[0]))
        measurement = build_measurement_map(dimer_rates(.8, .1, .2, .5), cells)
        p = measurement.probabilities(rho)
        coords = estimate(p, .72, .9, tilted)
        difference = np.max(abs(coords[0]-coords[1]))
        if tilted:
            assert difference < 2e-14
        else:
            assert difference > 1e-6


def test_zero_fallback_and_invalid_inputs():
    rho = np.eye(4)[None, ...]/4
    for tilted in (True, False):
        p = probabilities(rho, .8, .5, tilted)
        result = predict(p, .8, .5, tilted)
        assert result.fallback.tolist() == [True]
        rates = dimer_rates(.8, .1, .2, .5)
        np.testing.assert_allclose(result.time, [(1/rates.singlet_triplet+1/rates.rank2)/2])
        for counts in (np.zeros((1, 5, 4)), -np.ones((1, 5, 4)), np.ones((5, 4)),
                       np.full((1, 5, 4), np.nan)):
            with pytest.raises(ValueError):
                estimate(counts, .8, .5, tilted)
    with pytest.raises(ValueError):
        probabilities(np.zeros((1, 4, 4)), .8, .5)
    with pytest.raises(ValueError):
        estimate(np.ones((1, 5, 4)), .3, .5)


def test_tilted_argument_is_strictly_boolean():
    rho = np.eye(4)[None, ...]/4
    p = np.ones((1, 5, 4))
    for value in ('false', 0, None):
        with pytest.raises(ValueError, match='boolean'):
            probabilities(rho, .8, .5, value)
        with pytest.raises(ValueError, match='boolean'):
            estimate(p, .8, .5, value)
        with pytest.raises(ValueError, match='boolean'):
            predict(p, .8, .5, value)
