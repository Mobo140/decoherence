"""Integrals of positive piecewise-linear modulation factors."""
from __future__ import annotations

import numpy as np


def _check_path(grid, factors, integral):
    grid = np.asarray(grid, dtype=float)
    factors = np.asarray(factors, dtype=float)
    integral = np.asarray(integral, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or factors.shape != grid.shape
            or integral.shape != grid.shape
            or not np.all(np.isfinite(grid))
            or not np.all(np.isfinite(factors))
            or not np.all(np.isfinite(integral))):
        raise ValueError('grid, factors and integral must be finite matching 1D arrays')
    widths = np.diff(grid)
    if (np.any(widths <= 0) or np.any(factors <= 0) or integral[0] != 0
            or np.any(np.diff(integral) <= 0)):
        raise ValueError('grid and integral must increase; factors must be positive')
    increments = widths * (factors[:-1] + factors[1:]) / 2
    if not np.allclose(np.diff(integral), increments, rtol=1e-9, atol=1e-12):
        raise ValueError('integral does not match the piecewise-linear factors')
    return grid, factors, integral


def integral_at(t, grid, factors, integral):
    """Evaluate the exact integral at times inside the sampled grid.

    ``integral`` contains cumulative trapezoids starting at zero. Scalar and
    array times are accepted; extrapolation and nonfinite times are rejected.
    """
    grid, factors, integral = _check_path(grid, factors, integral)
    t = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t < grid[0]) or np.any(t > grid[-1]):
        raise ValueError('times must be finite and inside the sampled interval')
    idx = np.clip(np.searchsorted(grid, t, side='right') - 1, 0, len(grid) - 2)
    dt = t - grid[idx]
    slope = (factors[idx + 1] - factors[idx]) / (grid[idx + 1] - grid[idx])
    result = integral[idx] + factors[idx] * dt + slope * dt * dt / 2
    result = np.where(t == grid[-1], integral[-1], result)
    return float(result) if result.ndim == 0 else result


def invert_exposure(target, grid, factors, integral):
    """Invert exposure; beyond the endpoint return (horizon, censored=True).

    A target exactly at the final integrated exposure is observed. Negative
    or nonfinite targets are invalid.
    """
    grid, factors, integral = _check_path(grid, factors, integral)
    target = float(target)
    if not np.isfinite(target) or target < 0:
        raise ValueError('target must be finite and nonnegative')
    if target > integral[-1]:
        return float(grid[-1]), True
    if target == integral[-1]:
        return float(grid[-1]), False
    i = max(0, np.searchsorted(integral, target, side='right') - 1)
    delta = target - integral[i]
    slope = (factors[i + 1] - factors[i]) / (grid[i + 1] - grid[i])
    # Rationalized quadratic root avoids cancellation when slope is small.
    dt = 2 * delta / (factors[i] + np.sqrt(factors[i] ** 2 + 2 * slope * delta))
    return float(grid[i] + dt), False
