"""Reference-free dimer forecasts from target counts by variable projection.

The fixed short and two-time layouts contain only perpendicular axes, so the
joint laws depend on twelve energy-basis coherences and the triplet population
contrast. No physical parameters or labels are supplied to ``predict``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from src.evaluation.dimer_generator import generator_rates
from src.evaluation.dimer_measurements import _AXES, _projectors, protocol_cells
from src.evaluation.dimer_recalibrated import _states, _times
from src.physics.dimer_modes import ENERGY_BASIS, coherence_matrix


@dataclass(frozen=True)
class Prediction:
    time: np.ndarray
    J: np.ndarray
    k: np.ndarray
    fallback: np.ndarray
    loss: np.ndarray
    converged: np.ndarray


@lru_cache(maxsize=2)
def cells(name: str) -> tuple:
    """Return the ordered orthogonal axes and times of the fixed designs."""
    if name == 'short':
        axes = dict(_AXES)
        axes['W'] = (axes['U'] + axes['Z']) / np.sqrt(2)
        pairs = (('XY', 0), ('YZ', 0), ('WV', 0), ('YZ', .5), ('ZX', .5),
                 ('UV', 1), ('VZ', 1), ('XY', 1.5), ('ZX', 1.5))
        return tuple((axes[p[0]], axes[p[1]], t) for p, t in pairs)
    if name == 'two_time':
        first = protocol_cells('seven', .5)
        return tuple(first) + tuple((a, b, 20.) for a, b, _ in first)
    raise ValueError('name must be short or two_time')


@lru_cache(maxsize=2)
def _basis(name: str):
    layout = cells(name)
    ops = [coherence_matrix(v) for v in np.eye(12)]
    mz = np.diag([0., 1., 0., -1.]).astype(complex)
    ops = np.stack([*ops, mz])
    projectors = np.stack([ENERGY_BASIS.conj().T @ _projectors(a, b) @ ENERGY_BASIS
                           for a, b, _ in layout])
    # Four fixed real templates multiply rank-1, rank-2 and the real/imaginary
    # singlet-triplet propagators. This keeps nonlinear profiling inexpensive.
    components = np.zeros((4, 13, 4, 4), dtype=complex)
    components[2, :, 0, 1:] = ops[:, 0, 1:]
    components[2, :, 1:, 0] = ops[:, 1:, 0]
    components[3, :, 0, 1:] = 1j * ops[:, 0, 1:]
    components[3, :, 1:, 0] = -1j * ops[:, 1:, 0]
    for a, b, c, d in ((1, 2, 2, 3), (2, 1, 3, 2)):
        components[0, :, a, b] = components[0, :, c, d] = (ops[:, a, b] + ops[:, c, d]) / 2
        components[1, :, a, b] = (ops[:, a, b] - ops[:, c, d]) / 2
        components[1, :, c, d] = (ops[:, c, d] - ops[:, a, b]) / 2
    components[1, :, 1, 3] = ops[:, 1, 3]
    components[1, :, 3, 1] = ops[:, 3, 1]
    components[0, 12, 1, 1], components[0, 12, 3, 3] = 1, -1
    templates = np.einsum('coij,tpji->tcop', projectors, components).real
    return np.asarray([t for _, _, t in layout]), templates


def _matrix(name: str, J, k) -> np.ndarray:
    """Batched analytic propagation of the thirteen linear basis operators."""
    j, k = np.broadcast_arrays(np.atleast_1d(np.asarray(J, dtype=float)),
                               np.atleast_1d(np.asarray(k, dtype=float)))
    if j.ndim != 1:
        raise ValueError('J and k must be scalars or vectors')
    rates = generator_rates(j, k)
    times, templates = _basis(name)
    t = times[None, :]
    decay = np.exp(-rates.singlet_triplet[:, None] * t)
    phase = rates.gap[:, None] * t
    coeff = np.stack((np.exp(-rates.rank1[:, None] * t),
                      np.exp(-rates.rank2[:, None] * t),
                      decay * np.cos(phase), decay * np.sin(phase)), axis=-1)
    return np.einsum('nct,tcop->ncop', coeff, templates)


def probabilities(name: str, states: np.ndarray, J, k) -> np.ndarray:
    """Compute the true joint outcome laws of the requested simulation design."""
    coords = _states(states)
    energy = ENERGY_BASIS.conj().T @ np.asarray(states) @ ENERGY_BASIS
    mz = (energy[:, 1, 1].real - energy[:, 3, 3].real) / 2
    linear = np.column_stack((coords[:, :12], mz))
    j = np.broadcast_to(np.asarray(J, dtype=float), (len(coords),))
    kval = np.broadcast_to(np.asarray(k, dtype=float), (len(coords),))
    design = _matrix(name, j, kval)
    p = .25 + np.einsum('ncop,np->nco', design, linear)
    if np.any(~np.isfinite(p)) or np.any(p < -1e-10) or np.any(p > 1 + 1e-10):
        raise ValueError('invalid state probabilities')
    p = np.clip(p, 0, 1)
    return p / p.sum(axis=-1, keepdims=True)


def _grid(name: str):
    nj = 33 if name == 'short' else 257
    j, k = np.meshgrid(np.linspace(.4, 1.2, nj), np.linspace(0, 1, 9), indexing='ij')
    return j.ravel(), k.ravel()


@lru_cache(maxsize=4)
def _grid_q(name: str, relative_totals: tuple):
    """Cache QR projections using the full per-cell shot-weight vector."""
    j, k = _grid(name)
    matrix = _matrix(name, j, k).reshape(len(j), -1, 13)
    weight = np.repeat(np.sqrt(np.asarray(relative_totals)), 4)
    weighted = matrix * weight[None, :, None]
    q, r = np.linalg.qr(weighted, mode='reduced')
    diag = np.abs(np.diagonal(r, axis1=-2, axis2=-1))
    if np.any(diag <= 1e-11):
        # SVD handles occasional rank loss without adding spurious QR directions.
        q, singular, _ = np.linalg.svd(weighted, full_matrices=False)
        tolerance = np.finfo(float).eps * max(weighted.shape[-2:])
        q *= (singular > singular[:, :1] * tolerance)[:, None, :]
    return q, weight


def _coarse_scores(name: str, frequencies: np.ndarray, totals: np.ndarray) -> np.ndarray:
    relative = totals / totals[0]
    q, weight = _grid_q(name, tuple(relative))
    y = (frequencies - .25).ravel() * weight
    projection = np.einsum('gmi,m->gi', q, y, optimize=True)
    score = np.maximum(0, y @ y - np.sum(projection ** 2, axis=1))
    return score.reshape(-1, 9)


def _starts(name: str, scores: np.ndarray):
    """Use phase starts plus all distinct global-profile minima for two_time."""
    jgrid = np.linspace(.4, 1.2, scores.shape[0])
    if name == 'short':
        best = scores.min(axis=1)
        local = [i for i in range(len(jgrid))
                 if (i == 0 or best[i] <= best[i-1])
                 and (i == len(jgrid)-1 or best[i] <= best[i+1])]
        ranked = sorted(local, key=lambda i: (best[i], i))
        ranked += [i for i in np.argsort(best, kind='stable') if i not in ranked]
        return [(int(i), int(np.argmin(scores[i])), .4, 1.2) for i in ranked[:2]]
    width = 2 * np.pi / (4 * 20.)
    edges = list(np.arange(.4, 1.2, width)) + [1.2]
    result = []
    for left, right in zip(edges, edges[1:]):
        ix = np.flatnonzero((jgrid >= left) & (jgrid < right))
        if right == 1.2:
            ix = np.flatnonzero((jgrid >= left) & (jgrid <= right))
        index = np.argmin(scores[ix])
        jindex, kindex = np.unravel_index(index, scores[ix].shape)
        result.append((int(ix[jindex]), int(kindex), .4, 1.2))
    # Add every global-profile local minimum, merging each exact plateau and
    # avoiding duplicates of the interval starts. Endpoints are included.
    profile = scores.min(axis=1)
    used = {(i, k) for i, k, _, _ in result}
    i = 0
    while i < len(profile):
        end = i + 1
        while end < len(profile) and profile[end] == profile[i]:
            end += 1
        if ((i == 0 or profile[i] <= profile[i-1])
                and (end == len(profile) or profile[i] <= profile[end])):
            index = (i, int(np.argmin(scores[i])))
            if index not in used:
                result.append((*index, .4, 1.2))
                used.add(index)
        i = end
    return result


def _profile(name: str, frequencies: np.ndarray, totals: np.ndarray, params):
    """One-step FGLS residual and fitted coordinates at a fixed J and k."""
    matrix = _matrix(name, [params[0]], [params[1]])[0]
    a = matrix.reshape(-1, 13)
    y = (frequencies - .25).ravel()
    initial = np.linalg.lstsq(a, y, rcond=None)[0]
    p = .25 + np.einsum('cop,p->co', matrix, initial)
    p = np.maximum(p, 1e-4)
    p /= p.sum(axis=-1, keepdims=True)
    weight = np.sqrt((totals[:, None] / p).ravel())
    coords = np.linalg.lstsq(a * weight[:, None], y * weight, rcond=None)[0]
    return weight * (a @ coords - y), coords


def predict(name: str, counts: np.ndarray) -> Prediction:
    """Infer J, k and coherence crossing from joint target counts only.

    Search the fixed grid, then refine two short starts or the long-phase
    starts and all global-profile local minima over the full parameter
    rectangle, using profiled one-step FGLS.
    """
    count = np.asarray(counts, dtype=float)
    ncells = len(cells(name))
    if (count.ndim != 3 or count.shape[0] == 0 or count.shape[1:] != (ncells, 4)
            or np.any(~np.isfinite(count)) or np.any(count < 0)):
        raise ValueError('counts must be finite nonnegative (n, cells, 4)')
    totals = count.sum(axis=-1)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise ValueError('every cell needs a finite positive count total')
    n = len(count)
    out_j, out_k, loss = np.empty(n), np.empty(n), np.empty(n)
    success = np.empty(n, dtype=bool)
    coordinates = np.empty((n, 12))
    for row in range(n):
        freq = count[row] / totals[row, :, None]
        scores = _coarse_scores(name, freq, totals[row])
        jgrid = np.linspace(.4, 1.2, scores.shape[0])
        candidates = []
        for ji, ki, lo, hi in _starts(name, scores):
            x0 = [jgrid[ji], ki / 8]
            fit = least_squares(lambda x: _profile(name, freq, totals[row], x)[0], x0,
                                bounds=([lo, 0.], [hi, 1.]), max_nfev=100,
                                ftol=1e-8, xtol=1e-8, gtol=1e-8)
            residual, coords = _profile(name, freq, totals[row], fit.x)
            candidates.append((float(residual @ residual), float(fit.x[0]),
                               float(fit.x[1]), bool(fit.success), coords[:12]))
        best = min(candidates, key=lambda x: (x[0], x[1], x[2]))
        loss[row], out_j[row], out_k[row], success[row], coordinates[row] = best
    rates = generator_rates(out_j, out_k)
    fallback = np.max(np.abs(coordinates), axis=1) < 1e-12
    times = _times(coordinates, rates)
    midpoint = (1 / rates.singlet_triplet + 1 / rates.rank2) / 2
    return Prediction(np.where(fallback, midpoint, times), out_j, out_k, fallback, loss, success)
