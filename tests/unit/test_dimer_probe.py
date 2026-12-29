import numpy as np
import pytest
from scipy.special import xlogy

from src.evaluation.dimer_probe import (infer_probe, probe_delay, probe_probabilities,
                                         sample_probe_counts)
from src.physics.dimer_modes import dimer_rates, propagate


def test_delay_depends_only_on_j():
    for J in (.02, .1, 1, 10):
        h = probe_delay(J)
        n = round((4 * J * h - np.pi/2) / np.pi)
        assert n >= 0 and h <= 20 + 1e-12
        assert (np.pi/2 + n*np.pi) / (4*J) == pytest.approx(h)
        assert (np.pi/2 + (n+1)*np.pi) / (4*J) > 20
    with pytest.raises(ValueError):
        probe_delay(.001)


@pytest.mark.parametrize('k', [0., .5, 1.])
def test_probe_matches_actual_propagation_and_exact_inversion(k):
    J, exposure = .4, 250.
    rates = dimer_rates(J, .1, .2, k)
    uplus = np.array([1, np.exp(1j*np.pi/4)]) / np.sqrt(2)
    state = np.kron(uplus, uplus)
    rho = np.outer(state, state.conj())
    evolved = propagate(rho, rates, exposure, phase_time=probe_delay(J))
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    direct = [np.trace(np.kron((np.eye(2)+s*x)/2, (np.eye(2)+t*y)/2) @ evolved).real
              for s in (1, -1) for t in (1, -1)]
    p = probe_probabilities(J, k, exposure)
    np.testing.assert_allclose(p, direct, atol=1e-14)
    result = infer_probe(p * 1_000_000, J)
    np.testing.assert_allclose(result.k, k, atol=1e-7)
    np.testing.assert_allclose(result.exposure, exposure, rtol=1e-7)


def test_boundary_likelihood_against_independent_dense_grid():
    J = .4
    from src.physics.kondo_bath import bath_rate
    G = bath_rate(4*J, .2)
    r0 = (G+.6)/(G+.2)
    a = np.linspace(0, 1, 1001)
    # Parameterize every physical point, including both boundaries.
    b = a[:, None]**3 + (a[:, None]**r0 - a[:, None]**3) * np.linspace(0, 1, 401)
    aa = np.broadcast_to(a[:, None], b.shape)
    p = np.stack(((1+np.sqrt(2)*aa+b/2)/4, (1-b/2)/4,
                  (1-b/2)/4, (1-np.sqrt(2)*aa+b/2)/4), axis=-1)
    for counts in (np.array([10, 70, 5, 15]), np.array([90, 0, 0, 10]),
                   np.array([5, 30, 30, 35]), np.array([0, 0, 0, 50])):
        result = infer_probe(counts, J)
        grid_best = np.max(np.sum(xlogy(counts, p), axis=-1))
        assert result.log_likelihood >= grid_best - 1e-7
        assert 0 <= result.a <= 1
        assert result.a**3 - 1e-12 <= result.b <= result.a**r0 + 1e-12


def test_batches_counts_and_singular_exposure():
    J = .4
    k = np.array([0, .5, 1])
    exposures = np.array([20, 200, 500])
    p = probe_probabilities(J, k, exposures)
    result = infer_probe(p * 100000, J)
    np.testing.assert_allclose(result.k, k, atol=1e-7)
    np.testing.assert_allclose(result.exposure, exposures, rtol=1e-7)
    counts = sample_probe_counts(J, k, exposures, 1000, np.random.default_rng(42))
    np.testing.assert_array_equal(counts.sum(axis=-1), 1000)
    assert infer_probe(counts, J).k.shape == (3,)
    zero = infer_probe(probe_probabilities(J, .5, 0)*1000, J)
    assert zero.status == 'zero_exposure' and np.isnan(zero.k) and zero.exposure == 0
    infinite = infer_probe(np.ones(4), J)
    assert infinite.status == 'saturated_exposure' and np.isnan(infinite.k)
    assert np.isinf(infinite.exposure)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        infer_probe([0, 0, 0, 0], .4)
    with pytest.raises(ValueError):
        probe_probabilities(.4, 2, 1)
    with pytest.raises(ValueError):
        sample_probe_counts(.4, .5, 1, 0, np.random.default_rng(1))


@pytest.mark.parametrize('J', [.4, .8, 1.2])
@pytest.mark.parametrize('boundary', ['lower', 'upper'])
def test_boundary_peaks_near_endpoint_are_refined(J, boundary):
    from src.physics.kondo_bath import bath_rate
    G = bath_rate(4*J, .2)
    exponent = (G+.6)/(G+.2)
    for a in (.0003, .9997):
        b = a**3 - 1e-7 if boundary == 'lower' else a**exponent + 1e-7
        # For a near zero, use a physical saturated distribution outside the
        # upper boundary; below the lower boundary b would be negative but is
        # still an attainable unconstrained saturated XY distribution.
        probs = np.array([(1+np.sqrt(2)*a+b/2)/4, (1-b/2)/4,
                          (1-b/2)/4, (1-np.sqrt(2)*a+b/2)/4])
        counts = probs * 1e12
        fit = infer_probe(counts, J)
        endpoint_a = 0 if a < .5 else 1
        endpoint = np.array([(1+np.sqrt(2)*endpoint_a+endpoint_a/2)/4,
                             (1-endpoint_a/2)/4, (1-endpoint_a/2)/4,
                             (1-np.sqrt(2)*endpoint_a+endpoint_a/2)/4])
        assert fit.log_likelihood > np.sum(xlogy(counts, endpoint)) + 1
        assert np.isfinite(fit.exposure)
        assert 0 <= fit.k <= 1
        assert fit.status == ('k_one_boundary' if boundary == 'lower' else 'k_zero_boundary')


def test_boundary_classification_noise_free():
    for J in (.4, .8, 1.2):
        for k, status in ((0, 'k_zero_boundary'), (1, 'k_one_boundary')):
            fit = infer_probe(probe_probabilities(J, k, 100)*1e9, J)
            assert fit.status == status
            assert 0 <= fit.k <= 1
            assert fit.k == pytest.approx(k, abs=1e-9)


def test_unit_clock_mle_against_dense_grid():
    from src.evaluation.dimer_probe import infer_unit_clock
    for J in (.4, .8, 1.2):
        rows = np.array([[300, 100, 140, 50], [1, 200, 200, 1],
                         [1000, 0, 0, 0], [200, 150, 100, 30]])
        fits = infer_unit_clock(rows, J)
        assert fits.shape == (len(rows),)
        grid = np.linspace(0, 1, 10001)
        grid_p = probe_probabilities(J, grid, probe_delay(J))
        for row, k in zip(rows, fits):
            value = np.sum(xlogy(row, probe_probabilities(J, k, probe_delay(J))))
            best_grid = np.max(np.sum(xlogy(row, grid_p), axis=-1))
            assert value >= best_grid - 1e-9
            assert 0 <= k <= 1
        truth = np.array([0., .3, 1.])
        exact = probe_probabilities(J, truth, probe_delay(J)) * 1e9
        np.testing.assert_allclose(infer_unit_clock(exact, J), truth, atol=1e-4)
