"""One calibrated product-state probe for a shared dimer exposure.

The probe consists of two spins aligned with (X+Y)/sqrt(2). Independent
shots measure XY at the designated delay. J, rho_J and kT are known; k and
the common integrated exposure are inferred solely from probe counts. The
probe and target must share the same scalar exposure, and the Davies model
must apply to both. The fixed delay does not depend on either unknown.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import xlogy

from src.physics.kondo_bath import bath_rate

COUPLING = 0.1
TEMPERATURE = 0.2
_C = math.pi * COUPLING**2 / 4


def _gap_rate(J: float) -> float:
    if not np.isfinite(J) or J <= 0:
        raise ValueError("J must be finite and positive")
    return float(bath_rate(4 * J, TEMPERATURE))


def probe_delay(J: float) -> float:
    """Largest positive quadrature delay <= 20, selected using J alone.

    If even the first quadrature is later than 20, no such delay exists.
    """
    _gap_rate(J)
    n = math.floor((80 * J - math.pi / 2) / math.pi + 1e-14)
    if n < 0:
        raise ValueError("no quadrature delay at or below 20 exists for this J")
    return (math.pi / 2 + n * math.pi) / (4 * J)


def _probabilities(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack(((1 + np.sqrt(2)*a + b/2)/4,
                     (1 - b/2)/4, (1 - b/2)/4,
                     (1 - np.sqrt(2)*a + b/2)/4), axis=-1)


def probe_probabilities(J: float, k: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Joint XY outcome probabilities (++,+-,-+,--) for the probe."""
    G = _gap_rate(J)
    k, exposure = np.broadcast_arrays(np.asarray(k, dtype=float),
                                       np.asarray(exposure, dtype=float))
    if (np.any(~np.isfinite(k)) or np.any((k < 0) | (k > 1))
            or np.any(~np.isfinite(exposure)) or np.any(exposure < 0)):
        raise ValueError("require finite 0 <= k <= 1 and exposure >= 0")
    d = _C * (1-k) * G / 2
    q = _C * (1+k) * TEMPERATURE / 2
    return _probabilities(np.exp(-(d+q)*exposure),
                          np.exp(-(d+3*q)*exposure))


def sample_probe_counts(J: float, k: np.ndarray, exposure: np.ndarray,
                        shots: int, rng: np.random.Generator) -> np.ndarray:
    """Draw independent multinomial shots for each broadcast probe."""
    if not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("shots must be a positive integer")
    probabilities = probe_probabilities(J, k, exposure)
    draws = [rng.multinomial(shots, p) for p in probabilities.reshape(-1, 4)]
    return np.asarray(draws).reshape(probabilities.shape)


@dataclass(frozen=True)
class ProbeEstimate:
    a: np.ndarray
    b: np.ndarray
    k: np.ndarray
    exposure: np.ndarray
    log_likelihood: np.ndarray
    status: np.ndarray


def _likelihood(counts: np.ndarray, a: float, b: float) -> float:
    probs = _probabilities(np.asarray(a), np.asarray(b))
    # Clipping corrects roundoff only at the physical-domain endpoints.
    return float(np.sum(xlogy(counts, np.maximum(probs, 0))))


def _boundary_maximum(counts: np.ndarray, exponent: float) -> tuple[float, float]:
    """Check every sampled local peak and both endpoints on one boundary.

    Dense brackets plus bounded scalar optimization protect against assuming
    unimodality; both endpoints are evaluated exactly. This is a numerical
    one-dimensional search, rather than a symbolic global-optimality proof.
    """
    grid = np.linspace(0, 1, 257)
    probabilities = _probabilities(grid, grid**exponent)
    values = np.sum(xlogy(counts, np.maximum(probabilities, 0)), axis=-1)
    candidates = [(float(values[0]), 0.0), (float(values[-1]), 1.0)]
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) &
                           (values[1:-1] >= values[2:])) + 1
    intervals = [(grid[0], grid[1]), (grid[-2], grid[-1])]
    intervals.extend((grid[i-1], grid[i+1]) for i in peaks)
    for left, right in intervals:
        fit = minimize_scalar(lambda x: -_likelihood(counts, x, x**exponent),
                              bounds=(left, right), method='bounded',
                              options={'xatol': 1e-13})
        candidates.append((-float(fit.fun), float(fit.x)))
    return max(candidates)


def infer_probe(counts: np.ndarray, J: float) -> ProbeEstimate:
    """Constrained multinomial MLE for probe decay factors and k/exposure.

    The two off-diagonal outcomes have equal model probability, so pooling
    them gives sufficient statistics. The unconstrained saturated estimates
    are a=sqrt(2)(n++-n--)/N and b=4(n+++n--)/N-2. If these are not in
    0<=a<=1, a**3<=b<=a**r0, both physical boundaries are searched.

    At zero exposure k is unidentifiable (NaN). At a=0 the inferred exposure
    is infinite and k is unidentifiable; no artificial logarithmic floor is
    applied. Finite shot noise may place a fit on either physical boundary.
    """
    G = _gap_rate(J)
    r0 = (G + 3*TEMPERATURE) / (G + TEMPERATURE)
    counts = np.asarray(counts, dtype=float)
    if counts.shape[-1:] != (4,) or np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("counts must have shape (..., 4) and be nonnegative")
    if np.any(counts.sum(axis=-1) <= 0):
        raise ValueError("counts must have positive totals")
    shape = counts.shape[:-1]
    estimates = []
    for row in counts.reshape(-1, 4):
        total = row.sum()
        a = float(np.sqrt(2) * (row[0] - row[3]) / total)
        b = float(4 * (row[0] + row[3]) / total - 2)
        candidate_a = float(np.clip(a, 0, 1))
        lower_b, upper_b = candidate_a**3, candidate_a**r0
        tolerance = 1e-12 * max(upper_b, 1e-12)
        if (-1e-12 <= a <= 1+1e-12 and lower_b-tolerance <= b <= upper_b+tolerance):
            a = candidate_a
            b = float(np.clip(b, lower_b, upper_b))
            likelihood = _likelihood(row, a, b)
            if abs(b-lower_b) <= tolerance:
                status = 'k_one_boundary'
            elif abs(b-upper_b) <= tolerance:
                status = 'k_zero_boundary'
            else:
                status = 'interior'
        else:
            lower = _boundary_maximum(row, 3.0)
            upper = _boundary_maximum(row, r0)
            if lower[0] >= upper[0]:
                likelihood, a = lower
                b, status = a**3, 'k_one_boundary'
            else:
                likelihood, a = upper
                b, status = a**r0, 'k_zero_boundary'
        if a >= 1 - 1e-14:
            k_est, exposure_est, status = np.nan, 0.0, 'zero_exposure'
        elif a <= 1e-14:
            k_est, exposure_est, status = np.nan, np.inf, 'saturated_exposure'
        else:
            A, B = -math.log(a), -math.log(b)
            D, Q = max((3*A-B)/2, 0), max((B-A)/2, 0)
            denominator = G*Q + TEMPERATURE*D
            k_est = float(np.clip((G*Q - TEMPERATURE*D) / denominator, 0, 1))
            exposure_est = (D/G + Q/TEMPERATURE) / _C
        estimates.append((a, b, k_est, exposure_est, likelihood, status))
    columns = list(zip(*estimates))
    return ProbeEstimate(*(np.asarray(c, dtype=object if i == 5 else float).reshape(shape)
                           for i, c in enumerate(columns)))


def infer_unit_clock(counts: np.ndarray, J: float) -> np.ndarray:
    """Estimate k by multinomial MLE assuming exposure equals probe delay.

    This deliberately assumes a unit clock; it uses only the probe counts and
    the J-selected delay. Endpoint and bounded interior likelihoods are
    compared explicitly for each independent probe.
    """
    delay = probe_delay(J)
    counts = np.asarray(counts, dtype=float)
    if (counts.shape[-1:] != (4,) or np.any(~np.isfinite(counts))
            or np.any(counts < 0) or np.any(counts.sum(axis=-1) <= 0)):
        raise ValueError("counts must have shape (..., 4) and positive totals")
    results = []
    for row in counts.reshape(-1, 4):
        def likelihood(k: float) -> float:
            p = probe_probabilities(J, k, delay)
            return float(np.sum(xlogy(row, p)))

        fit = minimize_scalar(lambda k: -likelihood(k), bounds=(0, 1),
                              method='bounded', options={'xatol': 1e-13})
        candidates = [(likelihood(0), 0.0), (likelihood(1), 1.0),
                      (-float(fit.fun), float(fit.x))]
        results.append(max(candidates)[1])
    return np.asarray(results).reshape(counts.shape[:-1])
