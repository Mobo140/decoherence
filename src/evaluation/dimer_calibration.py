"""Frozen-fit calibration and an approximate physical-prior comparator.

Training and sigma selection use separate labeled samples. Prediction accepts
only frozen fit features. The prior comparator assumes the approximate law
k_hat = clip(k + Normal(0, sigma**2), 0, 1) and x uniform on [0,2*pi],
with k=J0(x)**2; this is not a claim that fit errors follow that law.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.special import j0, log_ndtr, logsumexp

from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time

KNOTS = np.array([0., .05, .10, .162, .25, .4, .6, .8, 1.])
KNOTS.setflags(write=False)
SIGMA_CANDIDATES = (0., .01, .025, .05, .1, .2)
QUADRATURE_N = 4096
_X = (np.arange(QUADRATURE_N)+.5)*(2*math.pi/QUADRATURE_N)
_K_GRID = np.sort(j0(_X)**2)
_K_GRID.setflags(write=False)


@dataclass(frozen=True)
class FitFeatures:
    """One-dimensional batches of fit outputs; state uses energy-basis amplitudes."""
    J: np.ndarray
    k: np.ndarray
    state_energy: np.ndarray
    raw: np.ndarray
    success: np.ndarray


@dataclass(frozen=True)
class Calibrator:
    coefficients: np.ndarray
    median_residual: float
    train_median: float
    train_max: float
    n_train: int
    n_successful: int


@dataclass(frozen=True)
class SelectedPrior:
    sigma: float
    validation_mae: tuple[float, ...]
    n_validation: int


@dataclass(frozen=True)
class Predictions:
    raw: np.ndarray
    piecewise: np.ndarray
    median_shift: np.ndarray
    prior: np.ndarray


def _features(features):
    if not isinstance(features, FitFeatures):
        raise ValueError('features must be FitFeatures')
    J, k = np.asarray(features.J, float), np.asarray(features.k, float)
    state, raw, success = (np.asarray(features.state_energy, complex), np.asarray(features.raw, float),
                           np.asarray(features.success))
    if (J.ndim != 1 or k.shape != J.shape or raw.shape != J.shape
            or success.shape != J.shape or success.dtype != np.dtype(bool)
            or state.shape != (len(J), 4)):
        raise ValueError('feature arrays must have matching batch shapes and boolean success')
    if (not np.isfinite(J[success]).all() or np.any(J[success] <= 0)
            or not np.isfinite(k[success]).all() or np.any((k[success] < 0) | (k[success] > 1))
            or not np.isfinite(raw[success]).all() or np.any(raw[success] <= 0)
            or not np.isfinite(state[success]).all()
            or not np.allclose(np.linalg.norm(state[success], axis=-1), 1, atol=1e-8, rtol=0)):
        raise ValueError('successful fits must have physical finite parameters and normalized states')
    return J, k, state, raw, success


def _truth(truth, n):
    truth = np.asarray(truth, dtype=float)
    if truth.shape != (n,) or not np.isfinite(truth).all() or np.any(truth <= 0):
        raise ValueError('truth must contain finite positive observed training or validation labels')
    return truth


def interpolation_basis(k):
    """Continuous piecewise-linear interpolation weights at the fixed knots."""
    k = np.asarray(k, dtype=float)
    if not np.isfinite(k).all() or np.any((k < 0) | (k > 1)):
        raise ValueError('k must be finite in [0, 1]')
    flat = k.reshape(-1)
    upper = np.clip(np.searchsorted(KNOTS, flat, side='right'), 1, len(KNOTS)-1)
    lower = upper-1
    weight = (flat-KNOTS[lower])/(KNOTS[upper]-KNOTS[lower])
    basis = np.zeros((len(flat), len(KNOTS)))
    basis[np.arange(len(flat)), lower] = 1-weight
    basis[np.arange(len(flat)), upper] = weight
    return basis.reshape(k.shape+(len(KNOTS),))


def train_calibrator(train_features: FitFeatures, train_truth: np.ndarray) -> Calibrator:
    """Fit bounded LAD residual coefficients and a median residual on train only.

    Train median and maximum use all supplied observed training targets;
    fitted correction parameters use only rows marked successful.
    """
    _, k, _, raw, success = _features(train_features)
    truth = _truth(train_truth, len(raw))
    native_truth = np.asarray(train_truth)
    if not success.any():
        raise ValueError('at least one successful training fit is required')
    if truth.max() < 20:
        raise ValueError('training maximum must be at least 20 for the common cap')
    x = csr_matrix(raw[success, None]*interpolation_basis(k[success]))
    y = truth[success]-raw[success]
    n, m = x.shape
    identity = eye(n, format='csr')
    constraints = vstack((hstack((x, -identity)), hstack((-x, -identity))), format='csr')
    result = linprog(np.r_[np.zeros(m), np.ones(n)], A_ub=constraints,
                     b_ub=np.r_[y, -y], bounds=[(-.5, .5)]*m+[(0, None)]*n,
                     method='highs')
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        raise RuntimeError(f'LAD optimization failed: {result.message}')
    return Calibrator(result.x[:m].copy(), float(np.median(y)), float(np.median(native_truth)),
                      float(np.max(truth)), len(truth), int(success.sum()))


def _log_weights(observed, sigma):
    observed = np.asarray(observed, dtype=float).reshape(-1, 1)
    grid = _K_GRID[None, :]
    interior = -.5*((observed-grid)/sigma)**2
    return np.where(observed == 0, log_ndtr(-grid/sigma),
                    np.where(observed == 1, log_ndtr((grid-1)/sigma), interior))


def posterior_k_weights(observed: float, sigma: float):
    """Quadrature k grid and normalized posterior weights for one observed k."""
    if not np.isfinite(observed) or not 0 <= observed <= 1:
        raise ValueError('observed k must be finite in [0, 1]')
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    log_w = _log_weights([observed], sigma)[0]
    return _K_GRID.copy(), np.exp(log_w-logsumexp(log_w))


def posterior_k_median(observed, sigma: float, *, chunk_size: int = 128):
    """Posterior medians on sorted fixed midpoint quadrature, in bounded chunks.

    Boundary observations use Gaussian tail probabilities; interior values use
    Gaussian density. sigma=0 returns the observation exactly.
    """
    x = np.asarray(observed, dtype=float)
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError('observed k must be finite in [0, 1]')
    if not np.isfinite(sigma) or sigma < 0 or not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
        raise ValueError('sigma must be nonnegative and chunk_size a positive integer')
    if sigma == 0:
        return x.copy()
    flat = x.reshape(-1)
    out = np.empty(len(flat))
    for first in range(0, len(flat), chunk_size):
        values = _log_weights(flat[first:first+chunk_size], sigma)
        weights = np.exp(values-logsumexp(values, axis=1, keepdims=True))
        indices = np.sum(np.cumsum(weights, axis=1) < .5, axis=1)
        out[first:first+len(values)] = _K_GRID[np.minimum(indices, QUADRATURE_N-1)]
    return out.reshape(x.shape)


def _prior_prediction(features, sigma):
    J, k, state, raw, success = _features(features)
    output = np.full(len(raw), np.nan)
    if sigma == 0:
        output[success] = raw[success]
        return output
    posterior = posterior_k_median(k[success], sigma)
    for idx, k_post in zip(np.flatnonzero(success), posterior):
        rho = np.outer(state[idx], state[idx].conj())
        rates = dimer_rates(float(J[idx]), .1, .2, float(k_post))
        output[idx] = float(threshold_time(coherence_coordinates(rho), rates))
        if not np.isfinite(output[idx]) or output[idx] <= 0:
            raise ValueError(f'prior threshold is undefined for successful fit row {idx}')
    return output


def _clip_or_fallback(values, success, calibrator):
    values = np.asarray(values, dtype=float)
    valid = success & np.isfinite(values)
    return np.clip(np.where(valid, values, calibrator.train_median), 20., calibrator.train_max)


def select_prior_sigma(calibrator: Calibrator, validation_features: FitFeatures,
                       validation_truth: np.ndarray) -> SelectedPrior:
    """Select fixed sigma on successful validation fits, with smaller-sigma ties."""
    _, _, _, raw, success = _features(validation_features)
    truth = _truth(validation_truth, len(raw))
    if not success.any():
        raise ValueError('at least one successful validation fit is required')
    scores = []
    for sigma in SIGMA_CANDIDATES:
        estimate = _clip_or_fallback(_prior_prediction(validation_features, sigma), success, calibrator)
        scores.append(float(np.mean(abs(estimate[success]-truth[success]))))
    index = int(np.argmin(scores))
    return SelectedPrior(SIGMA_CANDIDATES[index], tuple(scores), int(success.sum()))


def predict_calibrated(features: FitFeatures, calibrator: Calibrator,
                       selected_prior: SelectedPrior) -> Predictions:
    """Predict from features only; failures use train median and a shared cap."""
    _, k, _, raw, success = _features(features)
    if selected_prior.sigma not in SIGMA_CANDIDATES:
        raise ValueError('selected sigma must be a fixed candidate')
    piecewise = np.full(len(raw), np.nan)
    piecewise[success] = raw[success]*(1+interpolation_basis(k[success]) @ calibrator.coefficients)
    shifted = np.full(len(raw), np.nan)
    shifted[success] = raw[success]+calibrator.median_residual
    prior = _prior_prediction(features, selected_prior.sigma)
    return Predictions(_clip_or_fallback(raw, success, calibrator),
                       _clip_or_fallback(piecewise, success, calibrator),
                       _clip_or_fallback(shifted, success, calibrator),
                       _clip_or_fallback(prior, success, calibrator))
