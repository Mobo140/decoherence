import inspect

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp

from src.evaluation.dimer_calibration import (Calibrator, FitFeatures, KNOTS,
    SIGMA_CANDIDATES, SelectedPrior, interpolation_basis, posterior_k_median,
    posterior_k_weights, predict_calibrated, select_prior_sigma, train_calibrator)
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time


def features(k, raw=None, success=None):
    k = np.asarray(k, float)
    n = len(k)
    state = np.broadcast_to(np.array([1., 1j, .7, .4j], complex), (n, 4)).copy()
    state /= np.linalg.norm(state, axis=1, keepdims=True)
    if raw is None:
        raw = np.array([float(threshold_time(coherence_coordinates(np.outer(v, v.conj())),
                                  dimer_rates(.8, .1, .2, float(ki)))) for v, ki in zip(state, k)])
    if success is None:
        success = np.ones(n, dtype=bool)
    return FitFeatures(np.full(n, .8), k, state, np.asarray(raw, float), np.asarray(success, bool))


def test_basis_and_bounded_lad_recover_known_fractional_correction():
    np.testing.assert_array_equal(interpolation_basis(KNOTS), np.eye(len(KNOTS)))
    basis = interpolation_basis([.025, .125])
    np.testing.assert_allclose(basis.sum(axis=1), 1.)
    fit = features(KNOTS, raw=np.full(len(KNOTS), 100.))
    y = np.full(len(KNOTS), 120.)
    model = train_calibrator(fit, y)
    np.testing.assert_allclose(model.coefficients, .2, atol=1e-12)
    assert model.median_residual == 20 and model.train_median == 120 and model.train_max == 120
    assert model.n_successful == len(KNOTS)
    repeat = train_calibrator(fit, y)
    np.testing.assert_array_equal(repeat.coefficients, model.coefficients)
    constrained = train_calibrator(fit, np.full(len(KNOTS), 180.))
    assert np.max(constrained.coefficients) <= .5 and np.min(constrained.coefficients) >= -.5


def test_training_median_preserves_native_float32_arithmetic():
    first = np.float32(121.)
    second = np.nextafter(first, np.float32(np.inf))
    labels = np.array([first, second], dtype=np.float32)
    assert float(np.median(labels)) != float(np.median(labels.astype(np.float64)))
    fit = features([.1, .2], raw=[100., 100.])
    result = train_calibrator(fit, labels)
    assert result.train_median == float(np.median(labels))
    assert result.median_residual == float(np.median(labels.astype(np.float64)-100.))
    assert train_calibrator(fit, labels.astype(np.float64)).train_median == float(np.median(labels.astype(np.float64)))


def test_posterior_extremes_normalization_and_fixed_quadrature():
    values = np.array([0., .001, .1, .5, .99, 1.])
    for value in values:
        grid, weights = posterior_k_weights(float(value), .05)
        assert len(grid) == 4096 and np.all(np.diff(grid) >= 0)
        assert weights.sum() == pytest.approx(1, abs=1e-13)
        if value == 0:
            logw = log_ndtr(-grid/.05)
        elif value == 1:
            logw = log_ndtr((grid-1)/.05)
        else:
            logw = -.5*((value-grid)/.05)**2
        np.testing.assert_allclose(weights, np.exp(logw-logsumexp(logw)), atol=1e-14)
        expected = grid[np.searchsorted(np.cumsum(weights), .5)]
        assert posterior_k_median(value, .05) == expected
    np.testing.assert_array_equal(posterior_k_median(values, 0), values)
    np.testing.assert_array_equal(posterior_k_median(values, .025, chunk_size=1),
                                  posterior_k_median(values, .025, chunk_size=128))
    with pytest.raises(ValueError):
        posterior_k_median([-.1], .1)
    with pytest.raises(ValueError):
        posterior_k_weights(0, 0)


def test_failed_fits_fallback_clipping_and_training_median():
    train = features([0., .5, 1., .2], raw=[100., 110., 120., np.nan],
                     success=[True, True, True, False])
    train = FitFeatures(train.J, train.k, train.state_energy, train.raw, train.success)
    labels = np.array([90., 100., 110., 200.])
    cal = train_calibrator(train, labels)
    assert cal.n_train == 4 and cal.n_successful == 3
    assert cal.train_median == 105 and cal.train_max == 200 and cal.median_residual == -10
    test = features([.1, .4, .7], raw=[25., 300., np.nan], success=[True, True, False])
    out = predict_calibrated(test, cal, SelectedPrior(0., (0.,)*6, 3))
    np.testing.assert_allclose(out.raw, [25., 200., 105.])
    np.testing.assert_allclose(out.median_shift, [20., 200., 105.])
    np.testing.assert_array_equal(out.prior, out.raw)
    assert all(20 <= x <= 200 for value in (out.raw, out.piecewise, out.median_shift, out.prior) for x in value)


def test_validation_selection_and_feature_only_prediction():
    train = features([.1, .2, .4, .8])
    cal = train_calibrator(train, np.maximum(train.raw, 20.))
    coefficients = cal.coefficients.copy()
    validation = features([.05, .3, .7])
    truth = np.clip(validation.raw, 20, cal.train_max)
    choice = select_prior_sigma(cal, validation, truth)
    assert choice.sigma == 0
    assert len(choice.validation_mae) == len(SIGMA_CANDIDATES)
    assert choice.n_validation == 3
    np.testing.assert_array_equal(cal.coefficients, coefficients)
    assert 'truth' not in inspect.signature(predict_calibrated).parameters
    first = predict_calibrated(validation, cal, choice)
    second = predict_calibrated(validation, cal, choice)
    for name in ('raw', 'piecewise', 'median_shift', 'prior'):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    out = predict_calibrated(validation, cal, SelectedPrior(.05, (0.,)*6, 3))
    assert np.isfinite(out.prior).all()
    assert np.all((out.prior >= 20) & (out.prior <= cal.train_max))


def test_invalid_fits_and_no_valid_rows():
    with pytest.raises(ValueError):
        train_calibrator(features([.1], raw=[np.nan], success=[False]), [100.])
    with pytest.raises(ValueError):
        train_calibrator(features([.1], raw=[100.]), [np.nan])
    bad = features([.2], raw=[100.])
    bad = FitFeatures(bad.J, [1.1], bad.state_energy, bad.raw, bad.success)
    with pytest.raises(ValueError):
        train_calibrator(bad, [100.])
    with pytest.raises(ValueError):
        interpolation_basis([1.1])
    reference = train_calibrator(features([.1], raw=[100.]), [100.])
    eigenstate = FitFeatures(np.array([.8]), np.array([.5]),
                             np.array([[0, 1, 0, 0]], dtype=complex),
                             np.array([100.]), np.array([True]))
    with pytest.raises(ValueError, match='prior threshold is undefined'):
        predict_calibrated(eigenstate, reference, SelectedPrior(.05, (0.,)*6, 1))
