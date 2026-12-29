"""Linear five-cell readout with independent initial and delayed Mz.

The first three measurements are XY, YZ and ZX at t=0.  At t=.5 the
remaining measurements are WV and YZ, where U=(X+Y)/sqrt(2),
V=(-X+Y)/sqrt(2), W=(U+Z)/sqrt(2).  Setting tilted=False replaces WV by
UV and imposes the calibrated rank-one decay of Mz, as in the original five.
Estimation is unconstrained linear inversion, not a physical-state fit.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.evaluation.dimer_recalibrated import Prediction, _parameters, _states, _times
from src.physics.dimer_modes import ENERGY_BASIS, coherence_matrix

_H = .5
_I = np.eye(2)
_PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
_AXES = np.eye(3)
_U = (_AXES[0]+_AXES[1])/np.sqrt(2)
_V = (-_AXES[0]+_AXES[1])/np.sqrt(2)
_W = (_U+_AXES[2])/np.sqrt(2)


@lru_cache(maxsize=2)
def _basis(tilted):
    axes = ((_AXES[0], _AXES[1]), (_AXES[1], _AXES[2]), (_AXES[2], _AXES[0]),
            (_W if tilted else _U, _V), (_AXES[1], _AXES[2]))
    ops = []
    for a, b in axes:
        x = np.einsum('i,ijk->jk', a, _PAULI)
        y = np.einsum('i,ijk->jk', b, _PAULI)
        ops.append([np.kron(x, _I), np.kron(_I, y), np.kron(x, y)])
    ops = ENERGY_BASIS.conj().T @ np.asarray(ops) @ ENERGY_BASIS
    basis = np.asarray([coherence_matrix(v) for v in np.eye(12)])
    return axes, ops, basis


def _matrix(rates, tilted):
    """Batched moment matrix, columns (12 coherences, Mz0[, Mzh])."""
    axes, ops, basis = _basis(tilted)
    n = len(rates.gap)
    matrix = np.zeros((n, 5, 3, 14 if tilted else 13))
    matrix[:, :3, :, :12] = np.einsum('cmij,kji->cmk', ops[:3], basis).real
    evolved = np.broadcast_to(basis, (n, 12, 4, 4)).copy()
    st = np.exp(-rates.singlet_triplet*_H + 1j*rates.gap*_H)
    evolved[:, :, 0, 1:] *= st[:, None, None]
    evolved[:, :, 1:, 0] *= st.conj()[:, None, None]
    e1, e2 = np.exp(-rates.rank1*_H), np.exp(-rates.rank2*_H)
    for i, j, m, l in ((1, 2, 2, 3), (2, 1, 3, 2)):
        evolved[:, :, i, j] = ((e1+e2)[:, None]*basis[None, :, i, j]
                                +(e1-e2)[:, None]*basis[None, :, m, l])/2
        evolved[:, :, m, l] = ((e1-e2)[:, None]*basis[None, :, i, j]
                                +(e1+e2)[:, None]*basis[None, :, m, l])/2
    evolved[:, :, 1, 3] *= e2[:, None]
    evolved[:, :, 3, 1] *= e2[:, None]
    matrix[:, 3:, :, :12] = np.einsum('cmij,nkji->ncmk', ops[3:], evolved).real
    for cell, (a, b) in enumerate(axes):
        if cell < 3:
            matrix[:, cell, :, 12] = (a[2], b[2], 0)
        elif tilted:
            matrix[:, cell, :, 13] = (a[2], b[2], 0)
        else:
            matrix[:, cell, :, 12] = e1[:, None]*np.array([a[2], b[2], 0])
    return matrix.reshape(n, 15, -1)


def _moments(p):
    return np.stack((p[..., 0]+p[..., 1]-p[..., 2]-p[..., 3],
                     p[..., 0]-p[..., 1]+p[..., 2]-p[..., 3],
                     p[..., 0]-p[..., 1]-p[..., 2]+p[..., 3]), axis=-1)


def _counts(counts):
    counts = np.asarray(counts, dtype=float)
    if (counts.ndim != 3 or counts.shape[0] == 0 or counts.shape[1:] != (5, 4)
            or np.any(~np.isfinite(counts)) or np.any(counts < 0)):
        raise ValueError('counts must be finite nonnegative arrays with shape (n,5,4)')
    totals = counts.sum(axis=-1, keepdims=True)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise ValueError('each count table needs a finite positive total')
    return counts/totals


def _tilted(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('tilted must be a boolean')
    return bool(value)


def probabilities(states, J, k, tilted=True):
    """Exact joint probabilities for batch (n,4,4), returned as (n,5,4)."""
    tilted = _tilted(tilted)
    coords = _states(states)
    rates = _parameters(J, k, len(coords))
    # p(T+) - p(T-) from the three independent diagonal contrasts.
    mz = coords[:, 12]+2*coords[:, 13]+coords[:, 14]
    nuisance = [mz, mz*np.exp(-rates.rank1*_H)] if tilted else [mz]
    params = np.column_stack((coords[:, :12], *nuisance))
    moments = np.einsum('nij,nj->ni', _matrix(rates, bool(tilted)), params).reshape(-1, 5, 3)
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    p = (1 + moments[..., 0, None]*signs[:, 0]
         + moments[..., 1, None]*signs[:, 1]
         + moments[..., 2, None]*np.prod(signs, axis=1))/4
    if np.any((p < -1e-10) | (p > 1+1e-10)):
        raise ValueError('state produces invalid probabilities')
    p = np.clip(p, 0, 1)
    return p/p.sum(axis=-1, keepdims=True)


def estimate(counts, J, k, tilted=True):
    """Linear estimate of twelve energy-basis off-diagonals from (n,5,4)."""
    tilted = _tilted(tilted)
    p = _counts(counts)
    rates = _parameters(J, k, len(p))
    matrix = _matrix(rates, bool(tilted))
    values = _moments(p).reshape(len(p), 15)
    return np.einsum('nij,nj->ni', np.linalg.pinv(matrix), values)[:, :12]


def predict(counts, J, k, tilted=True):
    """Linear crossing estimate with the recalibrated midpoint fallback."""
    coords = estimate(counts, J, k, tilted=tilted)
    rates = _parameters(J, k, len(coords))
    fallback = np.max(np.abs(coords), axis=1) < 1e-12
    times = _times(coords, rates)
    midpoint = (1/rates.singlet_triplet + 1/rates.rank2)/2
    return Prediction(np.where(fallback, midpoint, times), fallback)
