"""Pilot-only, local target-specific allocation for static dimer settings.

The 20% initial sample is uniform. Adaptive fractions use only its counts,
known rates and the linear measurement design. The Fisher objective retains
all observable nuisance directions. A prior allocation uses separate
training states; neither method uses test-state truth. At an exact zero
modulus the coherence subgradient is defined to be zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, threshold_time


@dataclass(frozen=True)
class Allocation:
    total_counts: np.ndarray
    fractions: np.ndarray
    status: str
    objective: float


def _coherence_derivatives(coords, rates, time):
    z = np.asarray(coords[:6]) + 1j*np.asarray(coords[6:])
    e1, e2 = np.exp(-rates.rank1*time), np.exp(-rates.rank2*time)
    es = np.exp(-rates.singlet_triplet*time)
    e1p, e2p = -rates.rank1*e1, -rates.rank2*e2
    transform = np.zeros((6, 6))
    derivative = np.zeros((6, 6))
    transform[:3, :3] = np.eye(3)*es
    derivative[:3, :3] = np.eye(3)*(-rates.singlet_triplet*es)
    transform[3, 3] = transform[5, 5] = (e1+e2)/2
    transform[3, 5] = transform[5, 3] = (e1-e2)/2
    derivative[3, 3] = derivative[5, 5] = (e1p+e2p)/2
    derivative[3, 5] = derivative[5, 3] = (e1p-e2p)/2
    transform[4, 4], derivative[4, 4] = e2, e2p
    evolved, velocity = transform @ z, derivative @ z
    unit = np.divide(evolved, abs(evolved), out=np.zeros_like(evolved), where=abs(evolved) > 0)
    grad = 2*np.r_[transform.T @ unit.real, transform.T @ unit.imag]
    dt = float(2*np.real(np.vdot(unit, velocity)))
    return grad, dt


def threshold_gradient(coords, rates):
    """Implicit gradient of the first relative 1/e exposure with respect to 12 coordinates.

    At an exact zero complex modulus the selected subgradient is zero. Such a
    point is generally nonsmooth, so this is not a two-sided derivative there.
    Raises ValueError for zero coherence, unreachable crossings or flat roots.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (12,) or not np.isfinite(coords).all():
        raise ValueError('coordinates must be a finite 12-vector')
    root = float(threshold_time(coords, rates))
    if not np.isfinite(root):
        raise ValueError('relative coherence threshold is undefined or unreachable')
    at_root, time_derivative = _coherence_derivatives(coords, rates, root)
    at_zero, _ = _coherence_derivatives(coords, rates, 0.)
    if not np.isfinite(time_derivative) or abs(time_derivative) < 1e-14:
        raise ValueError('threshold is locally flat')
    gradient = -(at_root-at_zero/np.e)/time_derivative
    if not np.isfinite(gradient).all():
        raise ValueError('nonfinite threshold gradient')
    return gradient


def _validate_design(measurement):
    matrix = np.asarray(measurement.matrix, float)
    if matrix.ndim != 3 or matrix.shape[1:] != (4, 15) or len(matrix) not in (7, 9):
        raise ValueError('expected a seven- or nine-cell measurement map')
    if any(abs(cell[2]) > 1e-12 for cell in measurement.cells):
        raise ValueError('allocation requires static time-zero cells')
    if not measurement.identifiable or not np.isfinite(matrix).all():
        raise ValueError('measurement must identify coherences')
    _, singular, vh = np.linalg.svd(matrix.reshape(-1, 15), full_matrices=False)
    rank = int(np.sum(singular > singular[0]*max(matrix.reshape(-1, 15).shape)*np.finfo(float).eps))
    return matrix, vh[:rank].T


def _uniform_pilot(budget, n):
    if not isinstance(budget, (int, np.integer)) or budget < n*5:
        raise ValueError('budget must be an integer with at least one pilot shot per cell')
    amount = budget//5
    pilot = np.full(n, amount//n, dtype=int)
    pilot[:amount % n] += 1
    return pilot


def uniform_pilot_counts(measurement, budget):
    """Return the deterministic uniform 20% acquisition schedule per cell."""
    matrix, _ = _validate_design(measurement)
    return _uniform_pilot(budget, len(matrix))


def _round_total(fractions, pilot, budget):
    remaining = int(budget - pilot.sum())
    desired = np.maximum(np.asarray(fractions)*budget-pilot, 0.)
    if not np.isfinite(desired).all() or desired.sum() <= 0:
        desired = np.ones(len(pilot))
    quotas = desired*(remaining/desired.sum())
    extra = np.floor(quotas).astype(int)
    left = remaining-int(extra.sum())
    order = np.argsort(-(quotas-extra), kind='stable')
    extra[order[:left]] += 1
    return pilot+extra


def _fishers(matrix, basis, probabilities):
    p = np.asarray(probabilities, dtype=float)
    if p.shape[-2:] != matrix.shape[:2] or not np.isfinite(p).all():
        raise ValueError('invalid pilot probability estimates')
    p = np.clip(p, 1e-4, None)
    p /= p.sum(axis=-1, keepdims=True)
    reduced = matrix @ basis
    return np.einsum('cop,...co,coq->...cpq', reduced, 1/p, reduced, optimize=True)


def _optimize(fishers, targets, n):
    """Minimize mean sqrt(target variance), batched over design states."""
    fisher = np.asarray(fishers, float)
    target = np.asarray(targets, float)
    if fisher.ndim == 3:
        fisher, target = fisher[None], target[None]
    if (fisher.ndim != 4 or target.shape != (len(fisher), fisher.shape[-1])
            or not np.isfinite(fisher).all() or not np.isfinite(target).all()):
        raise ValueError('invalid Fisher objective')
    uniform = np.full(n, 1/n)
    def variance(f):
        combined = np.einsum('c,scij->sij', f, fisher)
        solved = np.linalg.solve(combined, target[..., None])[..., 0]
        v = np.einsum('si,si->s', target, solved)
        if np.any(~np.isfinite(v)) or np.any(v <= 0):
            raise ValueError('singular Fisher objective')
        dv = -np.einsum('si,scij,sj->sc', solved, fisher, solved)
        return v, dv
    base, _ = variance(uniform)
    normalization = float(np.mean(np.sqrt(base)))
    def objective(f):
        v, dv = variance(f)
        scale = np.sqrt(v)
        return (float(np.mean(scale)/normalization),
                np.mean(dv/(2*scale[:, None]), axis=0)/normalization)
    result = minimize(objective, uniform, jac=True, method='SLSQP',
                      bounds=[(.2/n, 1.)]*n,
                      constraints={'type': 'eq', 'fun': lambda f: f.sum()-1,
                                   'jac': lambda f: np.ones(n)},
                      options={'maxiter': 100, 'ftol': 1e-9})
    if (not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all()
            or abs(result.x.sum()-1) > 1e-7 or np.min(result.x) < .2/n-1e-8
            or result.fun > 1+1e-7):
        raise ValueError(f'allocation optimizer failed: {result.message}')
    return result.x, float(result.fun)


def _allocate(measurement, rates, probabilities, coordinates, budget):
    matrix, basis = _validate_design(measurement)
    pilot = _uniform_pilot(budget, len(matrix))
    p = np.asarray(probabilities, dtype=float)
    coords = np.asarray(coordinates, dtype=float)
    if p.ndim == 2:
        p, coords = p[None], coords[None]
    if coords.shape != (len(p), 12) or len(p) == 0:
        raise ValueError('coordinates and probabilities must have matching nonempty batches')
    try:
        if np.any(np.max(abs(coords), axis=1) < 1e-10):
            raise ValueError('pilot coherence is numerically zero')
        gradients = np.stack([np.r_[threshold_gradient(c, rates), np.zeros(3)] for c in coords])
        projected = gradients @ basis
        residual = gradients-projected @ basis.T
        if np.max(np.linalg.norm(residual, axis=1)) > 1e-7*max(1., np.max(np.linalg.norm(gradients, axis=1))):
            raise ValueError('threshold gradient is not in the observable row space')
        fishers = _fishers(matrix, basis, p)
        fractions, value = _optimize(fishers, projected, len(matrix))
        total = _round_total(fractions, pilot, budget)
        return Allocation(total, fractions, 'optimized', value)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        fractions = np.full(len(matrix), 1/len(matrix))
        return Allocation(_round_total(fractions, pilot, budget), fractions,
                          f'uniform_fallback: {exc}', float('nan'))


def choose_allocation(measurement, rates, stage1_counts, budget):
    """Choose total shots using the independent 20% uniform pilot only."""
    matrix, _ = _validate_design(measurement)
    counts = np.asarray(stage1_counts)
    pilot = _uniform_pilot(budget, len(matrix))
    if counts.shape != (len(matrix), 4):
        raise ValueError('pilot counts must have shape (cells, 4)')
    if np.any(~np.isfinite(counts)):
        fractions = np.full(len(matrix), 1/len(matrix))
        return Allocation(_round_total(fractions, pilot, budget), fractions,
                          'uniform_fallback: nonfinite pilot', float('nan'))
    if (np.any(counts < 0)
            or np.any(counts != np.rint(counts)) or not np.array_equal(counts.sum(axis=-1), pilot)):
        raise ValueError('pilot counts must be nonnegative integers with the required uniform totals')
    frequencies = counts/counts.sum(axis=-1, keepdims=True)
    rhs = (frequencies-measurement.offset).reshape(-1)
    params = np.linalg.pinv(matrix.reshape(-1, 15)) @ rhs
    p = measurement.offset + np.einsum('cop,p->co', matrix, params)
    return _allocate(measurement, rates, p, params[:12], budget)


def prior_allocation(measurement, rates, training_states, budget):
    """Allocate using separate training states, averaging sqrt Fisher variance.

    This is a fixed comparator. ``training_states`` has shape (N,4,4) in the
    computational basis; no evaluation state is consulted by this method.
    """
    states = np.asarray(training_states, dtype=complex)
    if states.ndim != 3 or states.shape[1:] != (4, 4) or not len(states):
        raise ValueError('training_states must be a nonempty (N,4,4) batch')
    probabilities = measurement.probabilities(states)
    energy = ENERGY_BASIS.conj().T @ states @ ENERGY_BASIS
    return _allocate(measurement, rates, probabilities, coherence_coordinates(energy), budget)
