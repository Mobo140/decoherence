"""Static readout for depolarized-pure isotropic dimers.

The input assumption is rho=(1-e)|psi><psi|+e I/4 with 0<=e<=.5.
The returned representative pure coordinates reproduce the relative
coherence-decay path; they are not a physical-state reconstruction. Mixed
state coherences carry the common scale 1-e, so their relative crossing is
unchanged. Finite-shot simplex projection and phase clipping impose stable
numerical estimates rather than a constrained likelihood fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.evaluation.dimer_measurements import protocol_cells


@dataclass(frozen=True)
class PreparationEstimate:
    coords: np.ndarray
    e_raw: np.ndarray
    e_hat: np.ndarray
    pure_populations: np.ndarray


def four_setting_cells():
    """Return XX, YY, ZZ, UV cells at t=0 in that order."""
    return protocol_cells('three') + (protocol_cells('seven')[-1],)


def _frequencies(counts, n_cells):
    counts = np.asarray(counts, dtype=float)
    if (counts.shape[-2:] != (n_cells, 4) or np.any(~np.isfinite(counts))
            or np.any(counts < 0)):
        raise ValueError(f'counts must have shape (..., {n_cells}, 4) and be nonnegative')
    with np.errstate(over='ignore'):
        total = counts.sum(axis=-1, keepdims=True)
    if np.any(~np.isfinite(total)) or np.any(total <= 0):
        raise ValueError('each measurement cell needs a finite positive total')
    return counts/total


def _simplex(values):
    """Euclidean projection onto the four-element probability simplex."""
    ordered = np.sort(values, axis=-1)[..., ::-1]
    offsets = (np.cumsum(ordered, axis=-1)-1)/np.arange(1, 5)
    count = np.sum(ordered > offsets, axis=-1)
    threshold = np.take_along_axis(offsets, (count-1)[..., None], axis=-1)
    return np.maximum(values-threshold, 0.)


def _observables(p):
    corr = p[..., 0]-p[..., 1]-p[..., 2]+p[..., 3]
    plus, minus = p[..., 2, 0], p[..., 2, 3]
    singlet = (1-corr[..., :3].sum(axis=-1))/4
    zero = 1-singlet-plus-minus
    populations = np.stack((singlet, plus, zero, minus), axis=-1)
    return corr, populations


def _reconstruct(p, populations, e_raw, e_hat):
    pure = _simplex((populations-e_hat[..., None]/4)/(1-e_hat[..., None]))
    singlet, plus, zero, minus = np.moveaxis(pure, -1, 0)
    a, b_abs = np.sqrt(plus*zero), np.sqrt(zero*minus)
    mx = (p[..., 0, 0]-p[..., 0, 3])/(1-e_hat)
    my = (p[..., 1, 0]-p[..., 1, 3])/(1-e_hat)
    cross = ((mx**2+my**2)/2-a**2-b_abs**2)/2
    cross = np.clip(cross, -a*b_abs, a*b_abs)
    b_real = np.divide(cross, a, out=np.zeros_like(cross), where=a > 0)
    b_imag = np.sqrt(np.maximum(b_abs**2-b_real**2, 0))
    coords = np.zeros(pure.shape[:-1]+(12,))
    coords[..., :3] = np.sqrt(singlet[..., None]*pure[..., 1:])
    coords[..., 3] = a
    coords[..., 4] = np.sqrt(plus*minus)
    coords[..., 5], coords[..., 11] = b_real, b_imag
    return PreparationEstimate(coords, e_raw, e_hat, pure)


def estimate_depolarized(counts) -> PreparationEstimate:
    """Estimate e and decay-sufficient coordinates from four joint tables.

    Outcome order is (++,+-,-+,--). ``e_raw`` is four times the lower
    eigenvalue of the observed singlet/T0 principal block; ``e_hat`` clips
    it to [0,.5]. Arbitrary leading batch dimensions are supported.
    """
    p = _frequencies(counts, 4)
    corr, populations = _observables(p)
    dz = p[..., 2, 1]-p[..., 2, 2]
    az = corr[..., 3]+(corr[..., 0]-corr[..., 1])/2
    singlet, zero = populations[..., 0], populations[..., 2]
    b = (singlet+zero-np.sqrt((singlet-zero)**2+dz**2+az**2))/2
    raw = 4*b
    return _reconstruct(p, populations, raw, np.clip(raw, 0., .5))


def estimate_known_depolarization(counts, e) -> PreparationEstimate:
    """Three-cell oracle diagnostic with externally specified known e.

    ``e`` broadcasts against the count batch and must lie in [0,.5]. It is
    supplied externally rather than estimated from these three settings.
    """
    p = _frequencies(counts, 3)
    e = np.asarray(e, dtype=float)
    if np.any(~np.isfinite(e)) or np.any((e < 0) | (e > .5)):
        raise ValueError('known depolarization must be finite in [0,.5]')
    try:
        e = np.broadcast_to(e, p.shape[:-2])
    except ValueError as exc:
        raise ValueError('e must broadcast to the count batch') from exc
    _, populations = _observables(p)
    return _reconstruct(p, populations, e, e)
