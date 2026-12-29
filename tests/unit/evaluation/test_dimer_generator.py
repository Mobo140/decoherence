import numpy as np
import pytest

from src.evaluation.dimer_generator import (
    H, generator_rates, infer_generator, infer_single,
    reference_probabilities, single_probabilities,
)
from src.physics.dimer_modes import dimer_rates, propagate


def state(vector):
    vector = np.array(vector, dtype=complex)
    vector /= np.linalg.norm(vector)
    return np.outer(vector, vector.conj())


def test_full_tables_against_propagated_states():
    rng = np.random.default_rng(413)
    points = [(j, k) for j in (.4, 1.2) for k in (0., 1.)]
    points.extend(zip(rng.uniform(.4, 1.2, 8), rng.uniform(0, 1, 8)))
    for j, k in points:
        rates = dimer_rates(j, .1, .2, k)
        rates2 = generator_rates(j, k)
        for name in ('gap', 'd', 'u', 'q', 'population', 'rank1', 'rank2', 'singlet_triplet'):
            assert np.isclose(getattr(rates, name), getattr(rates2, name), rtol=2e-15, atol=1e-16)
        for delay in (.5, 37., 160.):
            table = reference_probabilities(j, k, delay)
            expected = np.array([np.diag(propagate(state([0, 1, 0, 0]), rates, H)).real,
                                 np.diag(propagate(state([1, 0, 0, 0]), rates, delay)).real])
            np.testing.assert_allclose(table, expected, rtol=0, atol=1e-15)
        single = single_probabilities(j, k)
        expected = np.diag(propagate(state([1, 1, 0, 0]), rates, H)).real
        np.testing.assert_allclose(single, expected, rtol=0, atol=1e-15)


def test_ideal_recovery_batched_and_single():
    j = np.array([.4, .4, .7, .8, 1.2, 1.2])
    k = np.array([0., 1., .17, .5, 0., 1.])
    p = reference_probabilities(j, k, np.array([.5, 160, 10, 20, .5, 160]))
    result = infer_generator(p, np.array([.5, 160, 10, 20, .5, 160]))
    np.testing.assert_allclose(result.J, j, rtol=0, atol=2e-14)
    np.testing.assert_allclose(result.k, k, rtol=0, atol=2e-12)
    result = infer_single(single_probabilities(j, k))
    np.testing.assert_allclose(result.J, j, rtol=0, atol=2e-14)
    np.testing.assert_allclose(result.k, k, rtol=0, atol=2e-12)
    assert np.shape(result.J) == j.shape
    assert np.shape(infer_single(single_probabilities(.6, .3)).J) == ()


def test_broadcast_and_moments():
    j = np.array([.4, .8, 1.2])[:, None]
    k = np.array([0., .2, 1.])[None, :]
    p = reference_probabilities(j, k, 20.)
    assert p.shape == (3, 3, 2, 4)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1, atol=1e-15, rtol=0)
    rates = generator_rates(j, k)
    np.testing.assert_allclose(p[..., 0, 1]-p[..., 0, 2],
                               np.exp(-rates.singlet_triplet*H)*np.cos(4*j*H), atol=1e-15)
    np.testing.assert_allclose(p[..., 1, 0]-p[..., 1, 3], np.exp(-rates.rank1*20), atol=1e-15)
    single = single_probabilities(j, k)
    np.testing.assert_allclose(2*(single[..., 1]-single[..., 2]),
                               np.exp(-rates.singlet_triplet*H)*np.cos(4*j*H), atol=1e-15)
    np.testing.assert_allclose(2*(single[..., 0]-single[..., 3]), np.exp(-rates.rank1*H), atol=1e-15)


def test_noise_clips_without_nan():
    counts = np.array([[[0, 0, 100, 0], [0, 0, 0, 100]],
                       [[0, 100, 0, 0], [0, 100, 0, 0]],
                       [[0, 40, 60, 0], [100, 0, 0, 0]]], dtype=float)
    estimate = infer_generator(counts, 20.)
    assert np.all(np.isfinite(estimate.J)) and np.all(np.isfinite(estimate.k))
    assert np.all((estimate.J >= .4) & (estimate.J <= 1.2))
    assert np.all((estimate.k >= 0) & (estimate.k <= 1))
    assert np.all(estimate.moment_clipped)
    assert estimate.J_boundary[0] and estimate.J_boundary[1]
    assert np.all(np.isfinite(infer_single(counts[:, 0]).J))


@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf, 1e-300, 1e300])
def test_bad_delays(bad):
    with pytest.raises(ValueError):
        reference_probabilities(.8, .5, bad)
    with pytest.raises(ValueError):
        infer_generator(np.ones((2, 4)), bad)


@pytest.mark.parametrize('j,k', [(.39, .5), (1.21, .5), (.8, -1), (.8, 1.1), (np.nan, 0)])
def test_bad_parameters(j, k):
    with pytest.raises(ValueError):
        reference_probabilities(j, k, .5)
    with pytest.raises(ValueError):
        generator_rates(j, k)


@pytest.mark.parametrize('counts', [np.ones((4,)), np.zeros((2, 4)), -np.ones((2, 4)),
                                    np.full((2, 4), np.nan), np.ones((3, 5))])
def test_bad_counts(counts):
    with pytest.raises(ValueError):
        infer_generator(counts, .5)


def test_profile_monotonic_and_tiny_representable_delay():
    from src.evaluation.dimer_generator import _profile

    j = np.linspace(.4, 1.2, 1001)
    for delay in (.5, 160):
        for moment in (-2, 0, .2, .9, 1, 2):
            values = _profile(j, moment, delay)[0]
            assert np.all(np.diff(values) < 0)
    p = reference_probabilities(.4, 1., 1e-10)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-15)
