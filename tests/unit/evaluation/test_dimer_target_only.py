"""Synthetic checks for reference-free dimer target-only fits."""
import numpy as np
import pytest

from src.evaluation import dimer_target_only as model
from src.evaluation.dimer_measurements import _projectors
from src.evaluation.dimer_recalibrated import lifetimes
from src.physics.dimer_modes import dimer_rates, propagate


def states(seed=90, n=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4, 4)) + 1j * rng.normal(size=(n, 4, 4))
    rho = z @ z.swapaxes(-1, -2).conj()
    return rho / np.trace(rho, axis1=-2, axis2=-1)[:, None, None]


@pytest.mark.parametrize('name', ['short', 'two_time'])
def test_orthogonal_axes_and_exact_channel(name):
    rho = states()
    j, k = np.array([.56, 1.07]), np.array([.31, .76])
    p = model.probabilities(name, rho, j, k)
    assert p.shape == (2, 9 if name == 'short' else 14, 4)
    for i, (a, b, t) in enumerate(model.cells(name)):
        assert abs(a @ b) < 1e-14
        assert abs(a[2]) < 1e-14 or abs(b[2]) < 1e-14
        for row in range(2):
            evolved = propagate(rho[row], dimer_rates(j[row], .1, .2, k[row]), t)
            expected = np.einsum('oij,ji->o', _projectors(a, b), evolved).real
            assert np.allclose(p[row, i], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('name,j,k', [('short', .73, .38), ('two_time', 1.03, .62)])
def test_noiseless_probabilities_and_absolute_time(name, j, k):
    rho = states(n=1)
    p = model.probabilities(name, rho, j, k)
    totals = np.full(p.shape[1], 7000.) if name == 'short' else np.array([4127.]*7 + [4873.]*7)
    result = model.predict(name, p * totals[None, :, None])
    assert result.converged[0]
    assert result.loss[0] < 1e-8
    assert abs(result.J[0] - j) < 2e-4
    assert abs(result.k[0] - k) < 2e-3
    assert abs(result.time[0] - lifetimes(rho, j, k)[0]) < .02


def test_fallback_counts_and_validation():
    result = model.predict('short', np.full((1, 9, 4), 25.))
    assert result.fallback[0] and np.isfinite(result.time[0])
    for bad in (np.zeros((1, 9, 4)), np.full((1, 9, 4), np.nan),
                np.ones((1, 8, 4)), -np.ones((1, 9, 4))):
        with pytest.raises(ValueError):
            model.predict('short', bad)
    with pytest.raises(ValueError):
        model.predict('unknown', np.ones((1, 9, 4)))


def test_phase_interval_edges_and_weighted_grid():
    scores = np.ones((257, 9))
    scores[0, 0] = 0
    scores[-1, -1] = 0
    starts = model._starts('two_time', scores)
    assert starts[0][0] == 0 and starts[-1][0] == 256
    assert len(starts) == 11
    freq = model.probabilities('two_time', states(n=1), [.8], [.4])[0]
    totals = np.array([4127.]*7 + [4873.]*7)
    grid = model._coarse_scores('two_time', freq, totals)
    j, k = model._grid('two_time')
    weights = np.repeat(np.sqrt(totals / totals[0]), 4)
    y = (freq - .25).ravel() * weights
    for ji, ki in ((0, 0), (0, 8), (100, 4), (256, 0), (256, 8)):
        a = model._matrix('two_time', [j[ji*9+ki]], [k[ji*9+ki]])[0].reshape(-1, 13)
        matrix = a * weights[:, None]
        residual = matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0] - y
        assert abs(grid[ji, ki] - residual @ residual) < 1e-12


@pytest.mark.parametrize('name', ['short', 'two_time'])
def test_sampled_counts_and_bounds(name):
    rho = states(seed=112, n=2)
    probs = model.probabilities(name, rho, [.6, 1.1], [.2, .8])
    totals = [7000] * 9 if name == 'short' else [4127] * 7 + [4873] * 7
    rng = np.random.default_rng(108)
    counts = np.asarray([[rng.multinomial(totals[i], p) for i, p in enumerate(row)]
                         for row in probs])
    fit = model.predict(name, counts)
    assert np.all(np.isfinite(fit.time)) and np.all(fit.time > 0)
    assert np.all((fit.J >= .4) & (fit.J <= 1.2))
    assert np.all((fit.k >= 0) & (fit.k <= 1))
    assert fit.fallback.dtype == fit.converged.dtype == bool


@pytest.mark.parametrize('seed', [120, 121, 122])
def test_exact_phase_interval_boundary_regression(seed):
    width = 2 * np.pi / 80
    j = np.array([.4 + 2 * width - 1e-4, .4 + 2 * width + 1e-4,
                  .4 + 6 * width - 1e-4, .4 + 6 * width + 1e-4, .878])
    k = np.array([.12, .32, .5, .68, .88])
    rho = states(seed=seed, n=len(j))
    p = model.probabilities('two_time', rho, j, k)
    totals = np.array([4127] * 7 + [4873] * 7)
    result = model.predict('two_time', p * totals[None, :, None])
    assert np.all(result.converged)
    assert np.all(result.loss < 1e-12)
    assert np.allclose(result.J, j, atol=1e-8, rtol=0)
    assert np.allclose(result.k, k, atol=1e-7, rtol=0)
    assert np.allclose(result.time, lifetimes(rho, j, k), atol=1e-5, rtol=0)


def test_flat_profile_does_not_create_257_starts():
    starts = model._starts('two_time', np.zeros((257, 9)))
    assert len(starts) == 11
    assert len({(i, k) for i, k, _, _ in starts}) == len(starts)
    assert all(lo == .4 and hi == 1.2 for _, _, lo, hi in starts)


@pytest.mark.parametrize('seed', [123, 124, 125, 126])
def test_other_exact_phase_boundaries_regression(seed):
    width = 2 * np.pi / 80
    j = np.array([.4 + m * width + d for m in (1, 4, 7, 9) for d in (-.0004, .0004)])
    k = np.linspace(.05, .95, len(j))
    rho = states(seed=seed, n=len(j))
    totals = np.array([4127] * 7 + [4873] * 7)
    result = model.predict('two_time', model.probabilities('two_time', rho, j, k)
                           * totals[None, :, None])
    assert np.all(result.converged)
    assert np.all(result.loss < 1e-10)
    assert np.allclose(result.J, j, atol=1e-7, rtol=0)
    assert np.allclose(result.k, k, atol=1e-6, rtol=0)
    assert np.allclose(result.time, lifetimes(rho, j, k), atol=1e-4, rtol=0)


@pytest.mark.parametrize('seed', [127, 128, 129, 130])
def test_fresh_boundaries_and_endpoints(seed):
    width = 2 * np.pi / 80
    j = np.array([.40001, 1.19999] +
                 [.4 + m * width + d for m in (3, 5, 8, 10) for d in (-.0007, .0007)])
    k = np.linspace(.09, .91, len(j))
    rho = states(seed=seed, n=len(j))
    totals = np.array([4127] * 7 + [4873] * 7)
    result = model.predict('two_time', model.probabilities('two_time', rho, j, k)
                           * totals[None, :, None])
    assert np.all(result.converged)
    assert np.all(result.loss < 1e-10)
    assert np.allclose(result.J, j, atol=1e-7, rtol=0)
    assert np.allclose(result.k, k, atol=1e-6, rtol=0)
    assert np.allclose(result.time, lifetimes(rho, j, k), atol=1e-4, rtol=0)
