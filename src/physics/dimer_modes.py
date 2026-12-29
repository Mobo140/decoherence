"""Exact Davies dynamics of the positive isotropic two-spin dimer.

The Hamiltonian is J(XX + YY + ZZ), with spin operators sigma/2.
The fixed energy basis is (singlet, T+, T0, T-); columns of
``ENERGY_BASIS`` are its vectors in the computational basis. No Lamb shift
is included. Durations passed to this module are effective dissipative
exposures; Hamiltonian phase time can be supplied independently.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .kondo_bath import bath_rate

_SQRT2 = math.sqrt(2.0)
ENERGY_BASIS = np.array([[0, 1, 0, 0], [1/_SQRT2, 0, 1/_SQRT2, 0],
                         [-1/_SQRT2, 0, 1/_SQRT2, 0], [0, 0, 0, 1]], dtype=complex)
ENERGY_BASIS.setflags(write=False)
_PAIRS = np.triu_indices(4, 1)


@dataclass(frozen=True)
class DimerRates:
    """Dimer gap and elementary decay rates, in inverse exposure units."""
    gap: float
    d: float
    u: float
    q: float

    @property
    def population(self) -> float:
        return self.d + 3 * self.u

    @property
    def rank1(self) -> float:
        return self.d + self.q

    @property
    def rank2(self) -> float:
        return self.d + 3 * self.q

    @property
    def singlet_triplet(self) -> float:
        return self.population / 2 + self.q


def dimer_rates(J: float, rho_J: float, kT: float, k: float) -> DimerRates:
    """Construct rates for J > 0, kT > 0 and bath correlation 0 <= k <= 1."""
    if not all(math.isfinite(x) for x in (J, rho_J, kT, k)):
        raise ValueError("All parameters must be finite")
    if J <= 0 or not 0 <= rho_J < 1 or kT <= 0 or not 0 <= k <= 1:
        raise ValueError("Require J > 0, 0 <= rho_J < 1, kT > 0, 0 <= k <= 1")
    gap = 4 * J
    c = math.pi * rho_J**2 / 4
    return DimerRates(gap, c*(1-k)*bath_rate(gap, kT)/2,
                      c*(1-k)*bath_rate(-gap, kT)/2, c*(1+k)*kT/2)


def _duration(value: float | np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(value)) or np.any(value < 0):
        raise ValueError("Duration must be finite and nonnegative")
    return value


def propagate(rho: np.ndarray, rates: DimerRates, duration: float,
              phase_time: float | None = None) -> np.ndarray:
    """Apply the exact channel to a computational-basis 4x4 linear operator.

    ``duration`` controls dissipative exposure and ``phase_time`` controls
    unitary evolution (defaults to duration). The input need not be Hermitian
    or have unit trace. Both clock values must be nonnegative and finite.
    """
    t = float(_duration(duration))
    phase_t = t if phase_time is None else float(_duration(phase_time))
    a = np.asarray(rho, dtype=complex)
    if a.shape != (4, 4):
        raise ValueError("rho must have shape (4, 4)")
    a = ENERGY_BASIS.conj().T @ a @ ENERGY_BASIS
    out = np.zeros((4, 4), dtype=complex)
    tr = np.trace(a)
    pop_rate = rates.population
    # At zero singlet-triplet coupling the singlet is conserved.
    eq = rates.d / pop_rate if pop_rate else 0.0
    singlet = eq * tr + (a[0, 0] - eq * tr) * np.exp(-pop_rate*t)
    out[0, 0] = singlet
    diag = np.diag(a)[1:]
    rank1 = (diag[0] - diag[2]) / 2 * np.array([1, 0, -1])
    rank2 = (diag[0] - 2*diag[1] + diag[2]) / 6 * np.array([1, -2, 1])
    new_diag = (tr - singlet) / 3 + rank1*np.exp(-rates.rank1*t) + rank2*np.exp(-rates.rank2*t)
    out[1, 1], out[2, 2], out[3, 3] = new_diag
    st = np.exp(-rates.singlet_triplet*t + 1j*rates.gap*phase_t)
    out[0, 1:] = a[0, 1:] * st
    out[1:, 0] = a[1:, 0] * np.conj(st)
    e1, e2 = np.exp(-rates.rank1*t), np.exp(-rates.rank2*t)
    for i, j, m, n in ((1, 2, 2, 3), (2, 1, 3, 2)):
        out[i, j] = ((e1+e2)*a[i, j] + (e1-e2)*a[m, n])/2
        out[m, n] = ((e1-e2)*a[i, j] + (e1+e2)*a[m, n])/2
    out[1, 3] = a[1, 3]*e2
    out[3, 1] = a[3, 1]*e2
    return ENERGY_BASIS @ out @ ENERGY_BASIS.conj().T


def coherence_coordinates(rho: np.ndarray) -> np.ndarray:
    """Extract (..., 12) real coordinates from energy-basis matrices.

    The first six entries are real parts and the last six imaginary parts,
    ordered (S,T+), (S,T0), (S,T-), (T+,T0), (T+,T-), (T0,T-).
    """
    a = np.asarray(rho)
    if a.shape[-2:] != (4, 4):
        raise ValueError("rho must have shape (..., 4, 4)")
    upper = a[..., _PAIRS[0], _PAIRS[1]]
    return np.concatenate((upper.real, upper.imag), axis=-1)


def coherence_matrix(coords: np.ndarray) -> np.ndarray:
    """Return Hermitian energy-basis matrices with zero diagonals."""
    a = np.asarray(coords, dtype=float)
    if a.shape[-1:] != (12,):
        raise ValueError("coords must have shape (..., 12)")
    upper = a[..., :6] + 1j*a[..., 6:]
    out = np.zeros(a.shape[:-1] + (4, 4), dtype=complex)
    out[..., _PAIRS[0], _PAIRS[1]] = upper
    out[..., _PAIRS[1], _PAIRS[0]] = upper.conj()
    return out


def coherence_decay(coords: np.ndarray, rates: DimerRates,
                    duration: float | np.ndarray) -> np.ndarray:
    """Energy-basis l1 coherence after exposure, broadcasting batch and time.

    The unitary phase is immaterial to the modulus of each ST entry.
    """
    a = np.asarray(coords, dtype=float)
    if a.shape[-1:] != (12,):
        raise ValueError("coords must have shape (..., 12)")
    t = _duration(duration)
    z = a[..., :6] + 1j*a[..., 6:]
    e1, e2 = np.exp(-rates.rank1*t), np.exp(-rates.rank2*t)
    es = np.exp(-rates.singlet_triplet*t)
    x, y = z[..., 3], z[..., 5]
    return 2*(np.sum(np.abs(z[..., :3]), axis=-1)*es
              + np.abs(((e1+e2)*x + (e1-e2)*y)/2)
              + np.abs(z[..., 4])*e2
              + np.abs(((e1-e2)*x + (e1+e2)*y)/2))


def threshold_time(coords: np.ndarray, rates: DimerRates) -> np.ndarray:
    """First exposure where l1 coherence equals its initial value divided by e.

    Operates on any batch (..., 12), using bracket expansion and bisection.
    Returns NaN for zero/nonfinite inputs or if the threshold is unreachable.
    Coordinates are rescaled before calculation to protect tiny nonzero inputs.
    """
    a = np.asarray(coords, dtype=float)
    if a.shape[-1:] != (12,):
        raise ValueError("coords must have shape (..., 12)")
    shape = a.shape[:-1]
    a = a.reshape(-1, 12)
    scale = np.max(np.abs(a), axis=1)
    valid = np.isfinite(scale) & (scale > 0)
    norm = np.zeros_like(a)
    norm[valid] = a[valid] / scale[valid, None]
    target = coherence_decay(norm, rates, 0.0) / math.e
    positive_rates = [v for v in (rates.rank1, rates.rank2, rates.singlet_triplet) if v > 0]
    result = np.full(len(a), np.nan)
    if not positive_rates:
        return result.reshape(shape)
    lo = np.zeros(len(a))
    hi = np.full(len(a), 1 / max(positive_rates))
    # Doubling brackets also handles cases in which some modes do not decay.
    for _ in range(1024):
        pending = valid & (coherence_decay(norm, rates, hi) > target)
        if not np.any(pending):
            break
        with np.errstate(over="ignore"):
            hi[pending] *= 2
        valid &= np.isfinite(hi)
        hi[~valid] = 0
    valid &= coherence_decay(norm, rates, hi) <= target
    for _ in range(64):
        mid = lo + (hi-lo)/2
        above = coherence_decay(norm, rates, mid) > target
        lo = np.where(valid & above, mid, lo)
        hi = np.where(valid & ~above, mid, hi)
    result[valid] = hi[valid]
    return result.reshape(shape)
