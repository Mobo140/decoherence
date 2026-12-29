"""Batched mixed-state readout using individual estimated dimer generators.

The initial state is in the computational basis.  The generator estimates are
inputs, not inferred from the counts.  The clock has unit intensity and the
five-cell delay is 0.5.  GLS is the one-step, unconstrained estimator used by
``MeasurementMap.estimate``; its result need not describe a physical state.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.evaluation.dimer_generator import generator_rates
from src.evaluation.dimer_measurements import _projectors, protocol_cells
from src.physics.dimer_modes import (ENERGY_BASIS, coherence_coordinates, coherence_decay,
                                     coherence_matrix)


@dataclass(frozen=True)
class Prediction:
    time: np.ndarray
    fallback: np.ndarray


def _parameters(J, k, n):
    try:
        J = np.broadcast_to(np.asarray(J, dtype=float), (n,))
        k = np.broadcast_to(np.asarray(k, dtype=float), (n,))
    except ValueError as exc:
        raise ValueError('J and k must be scalars or vectors of length n') from exc
    return generator_rates(J, k)


@lru_cache(maxsize=3)
def _basis(name):
    if name not in ('five', 'seven', 'nine'):
        raise ValueError('name must be five, seven or nine')
    cells = protocol_cells(name, delay=.5)
    operators = [np.eye(4, dtype=complex) / 4]
    operators.extend(coherence_matrix(v) for v in np.eye(12))
    for i in range(3):
        op = np.zeros((4, 4), dtype=complex)
        op[i, i], op[3, 3] = 1, -1
        operators.append(op)
    operators = np.asarray(operators)
    projectors = np.array([ENERGY_BASIS.conj().T @ _projectors(a, b) @ ENERGY_BASIS
                           for a, b, _ in cells])
    static = np.einsum('coij,pji->cop', projectors, operators).real
    return cells, operators, projectors, static


def _design(name, rates):
    _, ops, projectors, static = _basis(name)
    n = len(rates.gap)
    rows = np.broadcast_to(static, (n,) + static.shape).copy()
    if name != 'five':
        return rows
    # Evolve all 16 affine basis operators simultaneously.  The zero-rate
    # population limit is handled explicitly at k=1.
    t = .5
    pop = rates.population
    eq = np.divide(rates.d, pop, out=np.zeros_like(pop), where=pop > 0)
    trace = np.trace(ops, axis1=-2, axis2=-1)
    out = np.zeros((n, 16, 4, 4), dtype=complex)
    s = eq[:, None]*trace + (ops[None, :, 0, 0] - eq[:, None]*trace)*np.exp(-pop[:, None]*t)
    out[:, :, 0, 0] = s
    diag = np.diagonal(ops, axis1=-2, axis2=-1)[:, 1:]
    rank1 = (diag[:, 0]-diag[:, 2])/2
    rank2 = (diag[:, 0]-2*diag[:, 1]+diag[:, 2])/6
    e1, e2 = np.exp(-rates.rank1*t), np.exp(-rates.rank2*t)
    for j in range(3):
        out[:, :, j+1, j+1] = ((trace[None, :]-s)/3
            + e1[:, None]*rank1[None, :]*[1, 0, -1][j]
            + e2[:, None]*rank2[None, :]*[1, -2, 1][j])
    st = np.exp(-rates.singlet_triplet*t + 1j*rates.gap*t)
    out[:, :, 0, 1:] = st[:, None, None]*ops[None, :, 0, 1:]
    out[:, :, 1:, 0] = st.conj()[:, None, None]*ops[None, :, 1:, 0]
    for i, j, m, l in ((1, 2, 2, 3), (2, 1, 3, 2)):
        out[:, :, i, j] = ((e1+e2)[:, None]*ops[None, :, i, j]
                            + (e1-e2)[:, None]*ops[None, :, m, l])/2
        out[:, :, m, l] = ((e1-e2)[:, None]*ops[None, :, i, j]
                            + (e1+e2)[:, None]*ops[None, :, m, l])/2
    out[:, :, 1, 3] = e2[:, None]*ops[None, :, 1, 3]
    out[:, :, 3, 1] = e2[:, None]*ops[None, :, 3, 1]
    rows[:, 3:] = np.einsum('coij,npji->ncop', projectors[3:], out).real
    return rows


def _states(states):
    states = np.asarray(states, dtype=complex)
    if states.ndim != 3 or states.shape[0] == 0 or states.shape[1:] != (4, 4):
        raise ValueError('states must have shape (n, 4, 4)')
    if (np.any(~np.isfinite(states))
            or not np.allclose(states, states.swapaxes(-1, -2).conj(), atol=1e-10, rtol=0)
            or not np.allclose(np.trace(states, axis1=-2, axis2=-1), 1, atol=1e-10, rtol=0)
            or np.any(np.linalg.eigvalsh(states) < -1e-10)):
        raise ValueError('states must be finite density matrices')
    energy = ENERGY_BASIS.conj().T @ states @ ENERGY_BASIS
    return np.concatenate((coherence_coordinates(energy),
                           np.diagonal(energy, axis1=-2, axis2=-1).real[:, :3]-.25), axis=1)


def probabilities(name, states, J, k):
    """Return joint outcome probabilities, with shape (n, cells, 4)."""
    coords = _states(states)
    design = _design(name, _parameters(J, k, len(coords)))
    result = design[..., 0] + np.einsum('ncop,np->nco', design[..., 1:], coords)
    if np.any((result < -1e-10) | (result > 1+1e-10)):
        raise ValueError('state produces invalid probabilities')
    result = np.clip(result, 0, 1)
    return result / result.sum(axis=-1, keepdims=True)


def _times(coords, rates):
    scale = np.max(np.abs(coords), axis=1)
    normalized = np.divide(coords, scale[:, None], out=np.zeros_like(coords),
                           where=scale[:, None] > 0)
    target = coherence_decay(normalized, rates, np.zeros(len(coords))) / np.e
    lo = np.zeros(len(coords))
    hi = 1 / rates.singlet_triplet
    for _ in range(64):
        mid = (lo+hi)/2
        above = coherence_decay(normalized, rates, mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return np.where(scale > 0, hi, np.nan)


def lifetimes(states, J, k):
    """Exact relative-coherence crossing; zero coherence returns NaN."""
    coords = _states(states)
    return _times(coords[:, :12], _parameters(J, k, len(coords)))


def predict(name, counts, J, k):
    """One-step minimum-norm FGLS and continuous threshold per state.

    Counts can be fractional, but every cell must have a positive total.
    Coherence estimates below 1e-12 use the midpoint of 1/lambda_s and
    1/lambda_2; ``fallback`` identifies these cases.
    """
    cells = len(_basis(name)[0])
    counts = np.asarray(counts, dtype=float)
    if (counts.ndim != 3 or counts.shape[0] == 0 or counts.shape[1:] != (cells, 4)
            or np.any(~np.isfinite(counts)) or np.any(counts < 0)):
        raise ValueError('counts must have shape (n, cells, 4) and be finite and nonnegative')
    totals = counts.sum(axis=-1, keepdims=True)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise ValueError('each cell needs a finite positive total')
    rates = _parameters(J, k, len(counts))
    rows = _design(name, rates)
    design = rows[..., 1:].reshape(len(counts), -1, 15)
    offset = rows[..., 0]
    y = (counts/totals-offset).reshape(len(counts), -1)
    start = np.einsum('nij,nj->ni', np.linalg.pinv(design), y)
    p = offset + np.einsum('ncop,np->nco', rows[..., 1:], start)
    p = np.maximum(p, 1e-4)
    p /= p.sum(axis=-1, keepdims=True)
    weights = np.sqrt((totals/p).reshape(len(counts), -1))
    coords = np.einsum('nij,nj->ni', np.linalg.pinv(weights[..., None]*design), weights*y)[:, :12]
    fallback = np.max(np.abs(coords), axis=1) < 1e-12
    time = _times(coords, rates)
    midpoint = (1/rates.singlet_triplet + 1/rates.rank2)/2
    return Prediction(np.where(fallback, midpoint, time), fallback)
