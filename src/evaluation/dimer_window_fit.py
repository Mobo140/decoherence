"""Pure-dimer composite likelihood on a single measured initial window.

This is the observed-data likelihood of the reduced Pauli summaries under a
unit clock. With an unknown OU clock it is a quasi-likelihood. J, k and the
initial pure state are inferred, not calibrated. No future observations,
labels, hidden state, training scale, or prediction cap are used. The nine
separately measured settings are independent; same-axis marginals are not
counted twice.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar

from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time

_P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
_I = np.eye(2)
_OPS = np.array([np.kron(p, _I) for p in _P] + [np.kron(_I, p) for p in _P]
                + [np.kron(a, b) for a in _P for b in _P])
_ENERGY_OPS = np.array([ENERGY_BASIS.conj().T @ op @ ENERGY_BASIS for op in _OPS])
_TORCH_OPS = torch.tensor(_ENERGY_OPS, dtype=torch.complex128)
_TIMES = torch.arange(20, dtype=torch.float64)
_OFF = [(i, j) for i in range(3) for j in range(3) if i != j]
_C = math.pi*.1**2/4


@dataclass(frozen=True)
class Counts:
    joint: np.ndarray  # (20, 3, 4), ++,+-,-+,--
    parity: np.ndarray  # (20, 6, 2), +,- for XY,XZ,YX,YZ,ZX,ZY
    shots: int


def extract_counts(window: np.ndarray, shots: int = 1000) -> Counts:
    """Recover integer counts from the exact observation schema.

    Float32 output introduces <0.001 count rounding error at 1000 shots.
    Invalid marginals or parity means raise rather than being projected.
    """
    if not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError('shots must be a positive integer')
    x = np.asarray(window, dtype=float)
    if x.shape != (20, 15) or not np.isfinite(x).all():
        raise ValueError('window must be finite with shape (20, 15)')
    corr = x[:, 6:].reshape(20, 3, 3)
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    joint = np.stack([shots*(1 + signs[:, 0]*x[:, i, None]
                         + signs[:, 1]*x[:, 3+i, None]
                         + signs[:, 0]*signs[:, 1]*corr[:, i, i, None])/4
                      for i in range(3)], axis=1)
    p = np.stack([shots*(1+corr[:, i, j])/2 for i, j in _OFF], axis=1)
    parity = np.stack((p, shots-p), axis=-1)
    tolerance = max(1e-3, shots*2e-7)
    for counts in (joint, parity):
        if (np.any(counts < -tolerance) or np.any(counts > shots+tolerance)
                or np.any(np.abs(counts-np.rint(counts)) > tolerance)):
            raise ValueError('window is incompatible with integer shot counts')
    joint, parity = np.rint(joint).astype(int), np.rint(parity).astype(int)
    if np.any(joint.sum(axis=-1) != shots) or np.any(parity.sum(axis=-1) != shots):
        raise ValueError('counts do not sum to shots')
    return Counts(joint, parity, int(shots))


def _torch_means(params, pivot):
    """Differentiable exact Davies propagation in the fixed energy basis."""
    gap, k = params[0], params[1]
    re, im = params[2:5], params[5:8]
    positions = [i for i in range(4) if i != pivot]
    components = [torch.complex(torch.ones((), dtype=torch.float64), torch.zeros((), dtype=torch.float64))
                  if i == pivot else torch.complex(re[positions.index(i)], im[positions.index(i)])
                  for i in range(4)]
    v = torch.stack(components)
    v = v/torch.linalg.vector_norm(v)
    rho = v[:, None]*v.conj()[None, :]
    G = gap/(-torch.expm1(-gap/.2))
    d = _C*(1-k)*G/2
    u = _C*(1-k)*G*torch.exp(-gap/.2)/2
    q = _C*(1+k)*.2/2
    pop_rate = d+3*u
    # d / (d+3u) is independent of k and well-defined at k=1.
    eq = 1/(1+3*torch.exp(-gap/.2))
    sing = eq + (rho[0, 0]-eq)*torch.exp(-pop_rate*_TIMES)
    diag = torch.real(torch.diagonal(rho)[1:])
    rank1 = (diag[0]-diag[2])/2
    rank2 = (diag[0]-2*diag[1]+diag[2])/6
    diag_t = torch.stack(((1-sing)/3 + rank1*torch.exp(-(d+q)*_TIMES) + rank2*torch.exp(-(d+3*q)*_TIMES),
                          (1-sing)/3 - 2*rank2*torch.exp(-(d+3*q)*_TIMES),
                          (1-sing)/3 - rank1*torch.exp(-(d+q)*_TIMES) + rank2*torch.exp(-(d+3*q)*_TIMES)), dim=1)
    st = rho[0, 1:][None, :]*torch.exp((-(pop_rate/2+q)+1j*gap)*_TIMES[:, None])
    e1, e2 = torch.exp(-(d+q)*_TIMES), torch.exp(-(d+3*q)*_TIMES)
    x = ((e1+e2)*rho[1, 2]+(e1-e2)*rho[2, 3])/2
    y = ((e1-e2)*rho[1, 2]+(e1+e2)*rho[2, 3])/2
    z = e2*rho[1, 3]
    evolved = torch.stack((torch.stack((sing, st[:, 0], st[:, 1], st[:, 2]), dim=1),
        torch.stack((st[:, 0].conj(), diag_t[:, 0], x, z), dim=1),
        torch.stack((st[:, 1].conj(), x.conj(), diag_t[:, 1], y), dim=1),
        torch.stack((st[:, 2].conj(), z.conj(), y.conj(), diag_t[:, 2]), dim=1)), dim=1)
    return torch.real(torch.einsum('tij,kji->tk', evolved, _TORCH_OPS))


def _torch_probabilities(params, pivot):
    means = _torch_means(params, pivot)
    corr = means[:, 6:].reshape(20, 3, 3)
    joint = torch.stack([torch.stack([(1+s*means[:, i]+t*means[:, 3+i]+s*t*corr[:, i, i])/4
                         for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))], dim=-1)
                         for i in range(3)], dim=1)
    parity = torch.stack([torch.stack(((1+corr[:, i, j])/2, (1-corr[:, i, j])/2), dim=-1)
                          for i, j in _OFF], dim=1)
    return joint, parity


def _validate_params(params, pivot):
    params = np.asarray(params, dtype=float)
    if (params.shape != (8,) or not np.isfinite(params).all()
            or not 1.6 <= params[0] <= 4.8 or not 0 <= params[1] <= 1):
        raise ValueError('parameters must be finite (gap, k, 3 real, 3 imaginary), gap in [1.6,4.8], k in [0,1]')
    if not isinstance(pivot, (int, np.integer)) or not 0 <= pivot < 4:
        raise ValueError('pivot must be an integer in [0,3]')
    return params


def _validate_counts(counts):
    if (not isinstance(counts, Counts) or not isinstance(counts.shots, (int, np.integer))
            or counts.shots <= 0):
        raise ValueError('counts must be a Counts object with positive integer shots')
    for data, shape in ((counts.joint, (20, 3, 4)), (counts.parity, (20, 6, 2))):
        data = np.asarray(data)
        if (data.shape != shape or not np.isfinite(data).all() or np.any(data < 0)
                or not np.allclose(data.sum(axis=-1), counts.shots, rtol=0, atol=1e-6)):
            raise ValueError('counts must be nonnegative and sum to shots in each cell')


def model_probabilities(params: np.ndarray, pivot: int = 0):
    """Probabilities for gap, k and three complex chart coordinates.

    Gap is in [1.6,4.8], k in [0,1]. Pivot selects the energy-basis
    amplitude fixed to 1 before normalization; the remaining entries are
    ordered as three real parts followed by three imaginary parts.
    """
    params = _validate_params(params, pivot)
    with torch.no_grad():
        j, p = _torch_probabilities(torch.as_tensor(params, dtype=torch.float64), pivot)
    return j.numpy(), p.numpy()


def objective_and_gradient(params: np.ndarray, counts: Counts, pivot: int = 0):
    """Per-setting mean negative log composite likelihood and analytic gradient."""
    params = _validate_params(params, pivot)
    _validate_counts(counts)
    return _objective(params, torch.as_tensor(counts.joint),
                      torch.as_tensor(counts.parity), counts.shots, pivot)


def _objective(params, joint_counts, parity_counts, shots, pivot):
    par = torch.tensor(params, dtype=torch.float64, requires_grad=True)
    joint, parity = _torch_probabilities(par, pivot)
    # Tiny floor only protects log(0) at boundary fits; impossible observed
    # events still incur a large penalty. Normalize for optimizer tolerance.
    loss = -(torch.sum(joint_counts*torch.log(joint.clamp(min=1e-12))) +
             torch.sum(parity_counts*torch.log(parity.clamp(min=1e-12))))/(20*9*shots)
    grad, = torch.autograd.grad(loss, par)
    return float(loss.detach()), grad.detach().numpy()


def _frequency(window):
    m1, m2 = window[:, :3], window[:, 3:6]
    corr = window[:, 6:].reshape(20, 3, 3)
    D = (m1-m2)/2
    A = np.stack((corr[:, 1, 2]-corr[:, 2, 1], corr[:, 2, 0]-corr[:, 0, 2],
                  corr[:, 0, 1]-corr[:, 1, 0]), axis=-1)/2
    signal = D+1j*A
    strength = float(np.sqrt(np.mean(np.abs(signal)**2)))
    times = np.arange(20)
    def score(gap):
        return float(np.sum(np.abs(np.sum(signal*np.exp(-1j*gap*times)[:, None], axis=0))**2))
    grid = np.linspace(1.6, 4.8, 257)
    index = int(np.argmax([score(g) for g in grid]))
    lo, hi = grid[max(index-1, 0)], grid[min(index+1, 256)]
    fit = minimize_scalar(lambda g: -score(g), bounds=(lo, hi), method='bounded',
                          options={'xatol': 1e-10})
    # Explicitly compare endpoints, which bounded minimization excludes.
    candidates = [(score(1.6), 1.6), (score(4.8), 4.8), (-fit.fun, fit.x)]
    return max(candidates)[1], strength


def _initial_state(window, gap, k=.5):
    """Average demodulated inverse linear channels, then project to purity."""
    rho = (np.eye(4)[None, :, :] + np.einsum('tk,kij->tij', window, _OPS))/4
    e = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    rates = dimer_rates(gap/4, .1, .2, k)
    t = np.arange(20)
    trace = np.trace(e, axis1=1, axis2=2)
    eq = rates.d/rates.population if rates.population else 0
    sing = eq*trace + (e[:, 0, 0]-eq*trace)*np.exp(rates.population*t)
    diag = np.diagonal(e, axis1=1, axis2=2)[:, 1:]
    r1 = (diag[:, 0]-diag[:, 2])/2*np.exp(rates.rank1*t)
    r2 = (diag[:, 0]-2*diag[:, 1]+diag[:, 2])/6*np.exp(rates.rank2*t)
    mean = (trace-sing)/3
    out = np.zeros_like(e)
    out[:, 0, 0] = sing
    out[:, 1, 1], out[:, 2, 2], out[:, 3, 3] = mean+r1+r2, mean-2*r2, mean-r1+r2
    out[:, 0, 1:] = e[:, 0, 1:]*np.exp((rates.singlet_triplet-1j*gap)*t[:, None])
    out[:, 1:, 0] = out[:, 0, 1:].conj()
    e1, e2 = np.exp(rates.rank1*t), np.exp(rates.rank2*t)
    out[:, 1, 2] = ((e1+e2)*e[:, 1, 2]+(e1-e2)*e[:, 2, 3])/2
    out[:, 2, 3] = ((e1-e2)*e[:, 1, 2]+(e1+e2)*e[:, 2, 3])/2
    out[:, 1, 3] = e2*e[:, 1, 3]
    for i, j in ((1, 2), (2, 3), (1, 3)):
        out[:, j, i] = out[:, i, j].conj()
    average = out.mean(axis=0)
    _, vectors = np.linalg.eigh((average+average.conj().T)/2)
    return vectors[:, -1]


def _chart(vector, gap, k):
    pivot = int(np.argmax(np.abs(vector)))
    vector = vector/vector[pivot]
    rest = np.delete(vector, pivot)
    return np.r_[gap, k, rest.real, rest.imag], pivot


def _state(params, pivot):
    v = np.empty(4, complex)
    v[pivot] = 1
    v[np.arange(4) != pivot] = params[2:5]+1j*params[5:8]
    return v/np.linalg.norm(v)


@dataclass(frozen=True)
class DimerWindowFit:
    J: float
    k: float
    initial_state_energy: np.ndarray
    threshold: float
    objective: float
    success: bool
    status: str
    signal_strength: float
    iterations: int
    retries: int


def fit_window(window: np.ndarray, shots: int = 1000) -> DimerWindowFit:
    """Fit one window; report failure rather than substituting a capped time.

    Exactly vanishing D+iA implies no gap signal and is rejected. A nonzero
    signal can still be statistically indistinguishable from shot noise;
    ``signal_strength`` is reported but is not a significance test.
    """
    counts = extract_counts(window, shots)
    window = np.asarray(window, dtype=float)
    gap, strength = _frequency(window)
    if strength < 1e-10:
        return DimerWindowFit(np.nan, np.nan, np.full(4, np.nan+0j), np.nan,
                              np.nan, False, 'unidentifiable_gap_signal', strength, 0, 0)
    vector = _initial_state(window, gap)
    start, pivot = _chart(vector, gap, .5)
    bounds = [(1.6, 4.8), (0., 1.)] + [(None, None)]*6
    joint_counts = torch.as_tensor(counts.joint)
    parity_counts = torch.as_tensor(counts.parity)
    def objective(x):
        _validate_params(x, pivot)
        return _objective(x, joint_counts, parity_counts, counts.shots, pivot)

    def optimize(x):
        return minimize(objective, x, jac=True,
                        method='L-BFGS-B', bounds=bounds,
                        options={'maxiter': 180, 'ftol': 1e-12, 'gtol': 1e-7, 'maxls': 30})
    def failed(status, iterations=0, retries=0):
        return DimerWindowFit(np.nan, np.nan, np.full(4, np.nan+0j), np.nan,
                              np.nan, False, status, strength, iterations, retries)

    iterations = retries = 0
    try:
        result = optimize(start)
        iterations = int(result.nit)
        if (not np.isfinite(result.fun) or not np.isfinite(result.x).all()
                or not np.isfinite(getattr(result, 'jac', 0.)).all()):
            return failed('optimizer_nonfinite', iterations)
        if not result.success:
            retries = 1
            result = optimize(result.x)
            iterations += int(result.nit)
            if (not np.isfinite(result.fun) or not np.isfinite(result.x).all()
                    or not np.isfinite(getattr(result, 'jac', 0.)).all()):
                return failed('optimizer_nonfinite', iterations, retries)
        _validate_params(result.x, pivot)
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        return failed(f'optimizer_error: {exc}', iterations, retries)
    state = _state(result.x, pivot)
    if not np.isfinite(state).all() or not np.isclose(np.linalg.norm(state), 1., atol=1e-10):
        return failed('invalid_optimized_state', iterations, retries)
    rho = np.outer(state, state.conj())
    J, k = float(result.x[0]/4), float(result.x[1])
    time = float(threshold_time(coherence_coordinates(rho), dimer_rates(J, .1, .2, k)))
    success = bool(result.success and np.isfinite(time) and time > 0)
    status = ('converged' if success else 'threshold_unreachable' if result.success
              else f'optimizer_failure: {result.message}')
    return DimerWindowFit(J, k, state, time, float(result.fun), success, status,
                          strength, iterations, retries)
