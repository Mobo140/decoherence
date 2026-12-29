"""Calibrated local-projector measurements of an arbitrary mixed dimer state.

Each cell is measured on an independent ensemble. The map is affine in the
12 energy-basis coherences and three population contrasts; the calibrated
rates and cell times are fixed independently of the state being measured.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.physics.dimer_modes import (
    ENERGY_BASIS,
    DimerRates,
    coherence_coordinates,
    coherence_matrix,
    propagate,
)

_X = np.array([1., 0., 0.])
_Y = np.array([0., 1., 0.])
_Z = np.array([0., 0., 1.])
_U = (_X + _Y) / np.sqrt(2)
_V = (-_X + _Y) / np.sqrt(2)
_AXES = dict(X=_X, Y=_Y, Z=_Z, U=_U, V=_V)
_PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def protocol_cells(name: str, delay: float = 0.5) -> tuple:
    """Return ordered (first axis, second axis, time) cells for a protocol."""
    if not np.isfinite(delay) or delay < 0:
        raise ValueError("delay must be finite and nonnegative")
    protocols = {
        'five': [('XY', 0), ('YZ', 0), ('ZX', 0), ('UV', delay), ('YZ', delay)],
        'seven': [(s, 0) for s in ('XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV')],
        'nine': [(a+b, 0) for a in 'XYZ' for b in 'XYZ'],
        'parallel': [(s, t) for t in (0, delay) for s in ('XX', 'YY', 'ZZ')],
        'three': [(s, 0) for s in ('XX', 'YY', 'ZZ')],
        'six': [(s, 0) for s in ('XY', 'YZ', 'ZX')] + [(s, delay) for s in ('XX', 'YY', 'YZ')],
    }
    if name not in protocols:
        raise ValueError(f"unknown protocol: {name}")
    return tuple((_AXES[s[0]].copy(), _AXES[s[1]].copy(), float(t)) for s, t in protocols[name])


def _projectors(a, b):
    axes = []
    for axis in (a, b):
        axis = np.asarray(axis, dtype=float)
        if (axis.shape != (3,) or not np.all(np.isfinite(axis))
                or not np.isclose(np.linalg.norm(axis), 1, atol=1e-10, rtol=0)):
            raise ValueError("measurement axes must be unit 3-vectors")
        observable = np.einsum('i,ijk->jk', axis, _PAULI)
        axes.append([(np.eye(2) + sign*observable)/2 for sign in (1, -1)])
    return np.array([np.kron(x, y) for x in axes[0] for y in axes[1]])


@dataclass(frozen=True)
class MeasurementMap:
    """Affine probability model and identifiability diagnostics for a design."""
    cells: tuple
    offset: np.ndarray  # (cells, outcomes)
    matrix: np.ndarray  # (cells, outcomes, 15)
    rank: int
    null_dimension: int
    offdiag_residual: float
    condition: float
    _inverse: np.ndarray
    identifiable: bool

    def probabilities(self, rho: np.ndarray) -> np.ndarray:
        """Predict joint probabilities for computational-basis state(s)."""
        rho = np.asarray(rho, dtype=complex)
        if rho.shape[-2:] != (4, 4):
            raise ValueError("rho must have shape (..., 4, 4)")
        if (not np.all(np.isfinite(rho))
                or not np.allclose(rho, rho.swapaxes(-1, -2).conj(), atol=1e-10, rtol=0)
                or not np.allclose(np.trace(rho, axis1=-2, axis2=-1), 1, atol=1e-10, rtol=0)):
            raise ValueError("rho must be finite, Hermitian and have unit trace")
        if np.any(np.linalg.eigvalsh(rho) < -1e-10):
            raise ValueError("rho must be positive semidefinite")
        energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
        populations = np.real(np.diagonal(energy, axis1=-2, axis2=-1)[..., :3])
        coords = np.concatenate((coherence_coordinates(energy), populations - .25), axis=-1)
        return self.offset + np.einsum('cop,...p->...co', self.matrix, coords)

    def sample_counts(self, rho: np.ndarray, shots: int,
                      rng: np.random.Generator) -> np.ndarray:
        """Sample each cell independently using the supplied NumPy generator."""
        p = self.probabilities(rho)
        if not isinstance(shots, (int, np.integer)) or shots <= 0:
            raise ValueError("shots must be a positive integer per cell")
        if np.any(~np.isfinite(p)) or np.any(p < -1e-10) or np.any(p > 1+1e-10):
            raise ValueError("state produces invalid probabilities")
        p = np.clip(p, 0, 1)
        p /= p.sum(axis=-1, keepdims=True)
        flat = p.reshape(-1, 4)
        counts = np.array([rng.multinomial(shots, v) for v in flat])
        return counts.reshape(p.shape)

    def estimate(self, counts: np.ndarray, method: str = 'linear', *,
                 weight_floor: float = 1e-4) -> np.ndarray:
        """Estimate coherences from counts, optionally using one-step feasible GLS.

        GLS uses the linear estimate to construct stabilized multinomial weights;
        it retains all nuisance parameters and does not impose positivity.
        """
        if not self.identifiable:
            raise ValueError("protocol does not identify all coherence coordinates")
        counts = np.asarray(counts, dtype=float)
        if (counts.shape[-2:] != self.offset.shape or np.any(~np.isfinite(counts))
                or np.any(counts < 0)):
            raise ValueError("counts must have shape (..., cells, 4) and be nonnegative")
        totals = counts.sum(axis=-1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError("each cell must have positive total counts")
        frequencies = counts / totals
        rhs = (frequencies - self.offset).reshape(counts.shape[:-2] + (-1,))
        result = rhs @ self._inverse.T
        if method == 'linear':
            return result[..., :12]
        if method != 'gls':
            raise ValueError("method must be 'linear' or 'gls'")
        if not np.isfinite(weight_floor) or not 0 < weight_floor < .25:
            raise ValueError("weight_floor must be between 0 and 0.25")
        design = self.matrix.reshape(-1, 15)
        results = []
        batches = zip(rhs.reshape(-1, rhs.shape[-1]), result.reshape(-1, 15),
                      totals.reshape(-1, len(self.cells)))
        for y, start, n in batches:
            p = (self.offset.reshape(-1) + design @ start).reshape(-1, 4)
            p = np.clip(p, weight_floor, None)
            p /= p.sum(axis=-1, keepdims=True)
            weights = np.sqrt((n[:, None] / p).reshape(-1))
            fit = np.linalg.pinv(weights[:, None] * design) @ (weights * y)
            results.append(fit[:12])
        return np.asarray(results).reshape(counts.shape[:-2] + (12,))


def build_measurement_map(rates: DimerRates, cells: tuple) -> MeasurementMap:
    """Build a fixed map by propagating the affine basis once per cell."""
    cells = tuple((np.asarray(a, dtype=float).copy(),
                   np.asarray(b, dtype=float).copy(), float(t))
                  for a, b, t in cells)
    if not cells:
        raise ValueError("at least one cell is required")
    basis = [coherence_matrix(v) for v in np.eye(12)]
    for i in range(3):
        m = np.zeros((4, 4), dtype=complex)
        m[i, i], m[3, 3] = 1, -1
        basis.append(m)
    operators = [np.eye(4)/4] + [ENERGY_BASIS @ m @ ENERGY_BASIS.conj().T for m in basis]
    rows = []
    for a, b, t in cells:
        projectors = _projectors(a, b)
        evolved = np.array([propagate(op, rates, t) for op in operators])
        rows.append(np.einsum('oij,kji->ok', projectors, evolved).real)
    rows = np.array(rows)
    offset, matrix = rows[..., 0], rows[..., 1:]
    design = matrix.reshape(-1, 15)
    inverse = np.linalg.pinv(design)
    target = np.eye(15)[:12]
    residual = float(np.linalg.norm(target @ (np.eye(15) - inverse @ design), ord=2))
    rank = int(np.linalg.matrix_rank(design))
    nuisance = design[:, 12:]
    effective = design[:, :12] - nuisance @ (np.linalg.pinv(nuisance) @ design[:, :12])
    singular = np.linalg.svd(effective, compute_uv=False)
    identifiable = residual < 1e-9
    condition = float(singular[0] / singular[-1]) if identifiable else float('inf')
    return MeasurementMap(cells, offset, matrix, rank, 15-rank, residual,
                          condition, inverse, identifiable)


def pure_coordinates(counts: np.ndarray) -> np.ndarray:
    """Estimate decay-sufficient coordinates assuming a pure initial state.

    Counts must be in XX, YY, ZZ order, with outcomes (++,+-,-+,--).
    The output is a representative set of coherence coordinates, not a
    reconstruction of a physical state. The shortcut is invalid for mixed
    states. A simplex projection and phase clipping stabilize shot noise.
    """
    counts = np.asarray(counts, dtype=float)
    if (counts.shape[-2:] != (3, 4) or np.any(~np.isfinite(counts))
            or np.any(counts < 0)):
        raise ValueError("counts must have shape (..., 3, 4) and be nonnegative")
    totals = counts.sum(axis=-1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("each cell must have positive total counts")
    p = counts / totals
    correlations = p[..., 0] - p[..., 1] - p[..., 2] + p[..., 3]
    plus, minus = p[..., 2, 0], p[..., 2, 3]
    singlet = (1 - correlations.sum(axis=-1)) / 4
    zero = 1 - plus - minus - singlet
    populations = np.stack((singlet, plus, zero, minus), axis=-1)
    # Euclidean projection onto the probability simplex.
    ordered = np.sort(populations, axis=-1)[..., ::-1]
    shifts = (np.cumsum(ordered, axis=-1) - 1) / np.arange(1, 5)
    active = np.sum(ordered > shifts, axis=-1)
    threshold = np.take_along_axis(shifts, (active - 1)[..., None], axis=-1)
    populations = np.maximum(populations - threshold, 0)
    singlet, plus, zero, minus = np.moveaxis(populations, -1, 0)
    a = np.sqrt(plus * zero)
    b_abs = np.sqrt(zero * minus)
    mx = p[..., 0, 0] - p[..., 0, 3]
    my = p[..., 1, 0] - p[..., 1, 3]
    cross = ((mx * mx + my * my) / 2 - a * a - b_abs * b_abs) / 2
    cross = np.clip(cross, -a * b_abs, a * b_abs)
    b_real = np.divide(cross, a, out=np.zeros_like(cross), where=a > 0)
    b_imag = np.sqrt(np.maximum(b_abs * b_abs - b_real * b_real, 0))
    result = np.zeros(populations.shape[:-1] + (12,))
    result[..., :3] = np.sqrt(singlet[..., None] * populations[..., 1:])
    result[..., 3] = a
    result[..., 4] = np.sqrt(plus * minus)
    result[..., 5] = b_real
    result[..., 11] = b_imag
    return result
