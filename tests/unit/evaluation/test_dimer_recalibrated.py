import numpy as np
import pytest

from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time


def mixed_states(n, seed=41):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4, 4)) + 1j*rng.normal(size=(n, 4, 4))
    states = x @ x.swapaxes(-1, -2).conj()
    return states / np.trace(states, axis1=-2, axis2=-1)[:, None, None]


@pytest.mark.parametrize('name', ['five', 'seven', 'nine'])
def test_against_independent_maps_and_mismatched_generators(name):
    states = mixed_states(5)
    J = np.array([.4, .8, 1.2, .53, 1.09])
    k = np.array([0, .5, 1, .17, .88])
    predicted_J = J[::-1].copy()
    predicted_k = k[::-1].copy()
    rng = np.random.default_rng(12)
    probs = probabilities(name, states, J, k)
    counts = []
    expected = []
    expected_lifetime = []
    for i, state in enumerate(states):
        truth_map = build_measurement_map(dimer_rates(J[i], .1, .2, k[i]), protocol_cells(name))
        np.testing.assert_allclose(probs[i], truth_map.probabilities(state), atol=2e-15, rtol=0)
        shots = np.arange(len(truth_map.cells))*37+211
        counts.append(np.array([rng.multinomial(int(n), np.maximum(p, 0)/np.maximum(p, 0).sum())
                                for n, p in zip(shots, probs[i])]))
        rates = dimer_rates(predicted_J[i], .1, .2, predicted_k[i])
        estimator = build_measurement_map(rates, protocol_cells(name))
        coords = estimator.estimate(counts[-1], method='gls')
        expected.append(threshold_time(coords, rates))
        energy = ENERGY_BASIS.conj().T @ state @ ENERGY_BASIS
        expected_lifetime.append(threshold_time(coherence_coordinates(energy),
                                                dimer_rates(J[i], .1, .2, k[i])))
    result = predict(name, np.array(counts), predicted_J, predicted_k)
    assert not result.fallback.any()
    np.testing.assert_allclose(result.time, expected, rtol=3e-12, atol=1e-10)
    np.testing.assert_allclose(lifetimes(states, J, k), expected_lifetime, rtol=2e-13)


def test_ideal_counts_and_zero_coherence_fallback():
    states = np.concatenate((mixed_states(4), np.eye(4)[None]/4))
    J = np.linspace(.4, 1.2, 5)
    k = np.linspace(0, 1, 5)
    for name in ('five', 'seven', 'nine'):
        counts = probabilities(name, states, J, k)*np.arange(100, 100+len(protocol_cells(name)))[None, :, None]
        pred = predict(name, counts, J, k)
        np.testing.assert_allclose(pred.time[:4], lifetimes(states, J, k)[:4], rtol=2e-11)
        assert pred.fallback.tolist() == [False]*4+[True]
        r = dimer_rates(J[-1], .1, .2, k[-1])
        assert pred.time[-1] == pytest.approx((1/r.singlet_triplet+1/r.rank2)/2)
        assert np.isnan(lifetimes(states, J, k)[-1])


def test_invalid_inputs():
    s = mixed_states(1)
    with pytest.raises(ValueError):
        probabilities('bad', s, .8, .5)
    for j, k in [(.39, .5), (1.21, .5), (.8, -1), (.8, np.nan)]:
        with pytest.raises(ValueError):
            lifetimes(s, j, k)
    with pytest.raises(ValueError):
        probabilities('five', np.ones((1, 4, 4)), .8, .5)
    c = np.ones((1, 5, 4))
    for bad in (np.zeros_like(c), -c, c*np.nan, c[:, :4]):
        with pytest.raises(ValueError):
            predict('five', bad, .8, .5)


def test_pure_corner_probabilities_and_physical_threshold():
    # The pure product states force exact zeros in many outcome tables.
    states = np.eye(4, dtype=complex)[:, :, None] * np.eye(4, dtype=complex)[:, None, :]
    J = np.array([.4, .4, 1.2, 1.2])
    k = np.array([0., 1., 0., 1.])
    for name in ('five', 'seven', 'nine'):
        p = probabilities(name, states, J, k)
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.sum(axis=-1), 1, atol=2e-16, rtol=0)
        for i in range(len(states)):
            rates = dimer_rates(J[i], .1, .2, k[i])
            model = build_measurement_map(rates, protocol_cells(name))
            np.testing.assert_allclose(p[i], model.probabilities(states[i]), atol=2e-15, rtol=0)
            energy = ENERGY_BASIS.conj().T @ states[i] @ ENERGY_BASIS
            expected = threshold_time(coherence_coordinates(energy), rates)
            np.testing.assert_allclose(lifetimes(states, J, k)[i], expected, atol=1e-10,
                                       rtol=2e-13, equal_nan=True)


def test_tiny_coherence_is_rescaled_before_threshold():
    from src.evaluation.dimer_generator import generator_rates
    from src.evaluation.dimer_recalibrated import _times

    coords = np.array([[1., -2., 3., 1., -1., 2., 1., 3., -2., 2., 1., -1.]])
    rates = dimer_rates(.8, .1, .2, .5)
    expected = threshold_time(coords[0], rates)
    actual = _times(coords * 1e-250, generator_rates(np.array([.8]), np.array([.5])))
    np.testing.assert_allclose(actual, [expected], rtol=2e-13)
