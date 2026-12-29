"""Calibrate the isotropic dimer generator with two local ZZ references.

The bath is fixed at g=.1, temperature .2 and unit exposure.  The first
reference is |01> measured at h=.5 and the second is |00> at ``delay``.
All outcome tables use (++,+-,-+,--).  The profile estimator uses only the
specified two sample moments; it is not a full multinomial maximum likelihood
fit. ``single_*`` uses one |0,+x> reference at h=.5 instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.physics.kondo_bath import bath_rate

H = .5
TEMPERATURE = .2
C = np.pi * .1**2 / 4
J_MIN, J_MAX = .4, 1.2


@dataclass(frozen=True)
class GeneratorRates:
    """Broadcast arrays of the calibrated Davies rates and energy gap."""
    gap: np.ndarray
    d: np.ndarray
    u: np.ndarray
    q: np.ndarray

    @property
    def population(self):
        return self.d + 3*self.u

    @property
    def rank1(self):
        return self.d + self.q

    @property
    def rank2(self):
        return self.d + 3*self.q

    @property
    def singlet_triplet(self):
        return self.population/2 + self.q


@dataclass(frozen=True)
class GeneratorEstimate:
    """Batched parameter estimates and flags for profile clipping.

    ``moment_clipped`` means the observed second moment fell outside its
    feasible interval at the fitted J. ``J_boundary`` and ``k_boundary``
    report whether each fitted parameter lies on its allowed boundary.
    """
    J: np.ndarray
    k: np.ndarray
    moment_clipped: np.ndarray
    J_boundary: np.ndarray
    k_boundary: np.ndarray


def _delay(value):
    value = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(value)) or np.any(value <= 0):
        raise ValueError('delay must be finite and positive')
    # If even the largest rate underflows, the profile cannot distinguish
    # the corresponding rates in floating point.
    max_rate = C * (bath_rate(4*J_MAX, TEMPERATURE) + TEMPERATURE) / 2
    with np.errstate(over='ignore'):
        if np.any(value * max_rate > -np.log(np.finfo(float).tiny)):
            raise ValueError('delay is too large to resolve the second moment')
    min_rate = C*TEMPERATURE
    other = C*(bath_rate(4*J_MIN, TEMPERATURE)+TEMPERATURE)/2
    if np.any(np.exp(-other*value) >= np.exp(-min_rate*value)):
        raise ValueError('delay is too small to resolve the second moment')
    return value


def _parameters(J, k):
    J, k = np.broadcast_arrays(np.asarray(J, dtype=float), np.asarray(k, dtype=float))
    if (np.any(~np.isfinite(J)) or np.any(~np.isfinite(k))
            or np.any((J < J_MIN) | (J > J_MAX)) or np.any((k < 0) | (k > 1))):
        raise ValueError('require finite J in [.4,1.2] and k in [0,1]')
    return J, k


def generator_rates(J, k):
    """Return vectorized rates for broadcast-compatible J and k arrays."""
    J, k = _parameters(J, k)
    gap = 4*J
    g = bath_rate(gap, TEMPERATURE)
    d = C*(1-k)*g/2
    u = d*np.exp(-gap/TEMPERATURE)
    q = C*(1+k)*TEMPERATURE/2
    return GeneratorRates(gap, d, u, q)



def _tables(J, k, delay):
    J, k, delay = np.broadcast_arrays(J, k, delay)
    rates = generator_rates(J, k)
    pop, rank1, rank2, st = rates.population, rates.rank1, rates.rank2, rates.singlet_triplet
    eq = 1/(1+3*np.exp(-4*J/TEMPERATURE))
    singlet01 = .5 + (eq-.5)*(-np.expm1(-pop*H))
    e2 = np.exp(-rank2*H)
    pp = (1-singlet01)/3-e2/6
    difference = np.exp(-st*H)*np.cos(4*J*H)
    table01 = np.stack((pp, (1-2*pp+difference)/2,
                        (1-2*pp-difference)/2, pp), axis=-1)

    singlet00 = eq*(-np.expm1(-pop*delay))
    e1 = np.exp(-rank1*delay)
    e2 = np.exp(-rank2*delay)
    base = (1-singlet00)/3+e2/6
    center = (singlet00+(1-singlet00)/3-e2/3)/2
    table00 = np.stack((base+e1/2, center, center, base-e1/2), axis=-1)
    # Roundoff can make a mathematically zero probability slightly negative.
    tables = []
    for table in (table01, table00):
        if np.any(table < -1e-14) or np.any(table > 1+1e-14):
            raise ArithmeticError('calculated invalid reference probabilities')
        table = np.clip(table, 0, 1)
        tables.append(table / table.sum(axis=-1, keepdims=True))
    return tuple(tables)


def reference_probabilities(J, k, delay):
    """Return exact two-reference probabilities, shape broadcast(...)+(2,4)."""
    J, k = _parameters(J, k)
    return np.stack(_tables(J, k, _delay(delay)), axis=-2)


def single_probabilities(J, k):
    """Return the |0,+x> ZZ probabilities at h=.5, shape (...,4)."""
    J, k = _parameters(J, k)
    a, b = _tables(J, k, H)
    return (a+b)/2


def _frequencies(counts, nref):
    counts = np.asarray(counts, dtype=float)
    if counts.ndim < (2 if nref == 2 else 1) or counts.shape[-1] != 4:
        raise ValueError('counts have the wrong shape')
    if nref == 2 and counts.shape[-2] != 2:
        raise ValueError('counts must have shape (...,2,4)')
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError('counts must be finite and nonnegative')
    total = np.sum(counts, axis=-1, keepdims=True)
    if np.any(~np.isfinite(total)) or np.any(total <= 0):
        raise ValueError('each count table must have a finite positive total')
    return counts/total


def _profile(J, m, delay):
    g = bath_rate(4*J, TEMPERATURE)
    lower = np.exp(-C*(g+TEMPERATURE)*delay/2)
    upper = np.exp(-C*TEMPERATURE*delay)
    clipped = np.clip(m, lower, upper)
    rank1 = -np.log(clipped)/delay
    k = np.clip((g+TEMPERATURE-2*rank1/C)/(g-TEMPERATURE), 0, 1)
    st = generator_rates(J, k).singlet_triplet
    return np.exp(-st*H)*np.cos(4*J*H), k, (m < lower) | (m > upper)


def _infer(d, m, delay):
    d, m, delay = np.broadcast_arrays(d, m, _delay(delay))
    lo = np.full(d.shape, J_MIN)
    hi = np.full(d.shape, J_MAX)
    dlo = _profile(lo, m, delay)[0]
    dhi = _profile(hi, m, delay)[0]
    if np.any(dlo <= dhi):
        raise RuntimeError('profile is not decreasing at its endpoints')
    for _ in range(60):
        mid = (lo+hi)/2
        predicted = _profile(mid, m, delay)[0]
        lo = np.where(predicted > d, mid, lo)
        hi = np.where(predicted > d, hi, mid)
    J = np.where(d >= dlo, J_MIN, np.where(d <= dhi, J_MAX, (lo+hi)/2))
    _, k, clipped = _profile(J, m, delay)
    return GeneratorEstimate(J, k, clipped, (J == J_MIN) | (J == J_MAX),
                             (k <= 1e-12) | (k >= 1-1e-12))


def infer_generator(counts, delay):
    """Estimate J,k from (...,2,4) float or integer reference counts."""
    p = _frequencies(counts, 2)
    return _infer(p[..., 0, 1]-p[..., 0, 2], p[..., 1, 0]-p[..., 1, 3], delay)


def infer_single(counts):
    """Estimate J,k from (...,4) |0,+x> counts at h=.5."""
    p = _frequencies(counts, 1)
    return _infer(2*(p[..., 1]-p[..., 2]), 2*(p[..., 0]-p[..., 3]), H)
