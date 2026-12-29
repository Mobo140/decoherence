"""Pure-dimer window fit with one unknown depolarizing preparation fraction.

The initial state is (1-epsilon)|psi><psi| + epsilon I/4 with epsilon in
[0,.5].  The Kondo parameters remain fixed as in dimer_window_fit, while J,
k and the pure state are inferred from the same 20x15 measured prefix under
a unit clock.  The identity component evolves under the nonunital thermal
channel.  The relative coherence crossing is that of the pure component.
No arm identity, preparation parameter, or future data is supplied to fitting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from src.evaluation.dimer_window_fit import (
    Counts, _C, _OFF, _TIMES, _chart, _frequency, _initial_state, _state,
    _torch_means, _validate_counts, _validate_params, extract_counts,
)
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time


def _torch_preparation_means(params, pivot):
    """Apply the thermal channel to the pure and identity components."""
    pure_means = _torch_means(params[:8], pivot)
    gap, k, impurity = params[0], params[1], params[8]
    emission = gap / (-torch.expm1(-gap/.2))
    d = _C * (1-k) * emission / 2
    u = d * torch.exp(-gap/.2)
    equilibrium = 1 / (1 + 3*torch.exp(-gap/.2))
    singlet = equilibrium + (.25-equilibrium)*torch.exp(-(d+3*u)*_TIMES)
    diagonal_corr = (1-4*singlet)/3
    # Only XX, YY and ZZ are nonzero for the evolved identity component.
    selector = torch.zeros(15, dtype=torch.float64)
    selector[[6, 10, 14]] = 1.
    mixed_means = diagonal_corr[:, None] * selector[None, :]
    return (1-impurity)*pure_means + impurity*mixed_means


def _torch_probabilities(params, pivot):
    means = _torch_preparation_means(params, pivot)
    corr = means[:, 6:].reshape(20, 3, 3)
    # Each same-axis setting supplies its full joint counts once. Off-axis
    # settings contribute only their observed parity, as in the original fit.
    joint = torch.stack([
        torch.stack([(1+s*means[:, i]+t*means[:, 3+i]+s*t*corr[:, i, i])/4
                     for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))], dim=-1)
        for i in range(3)], dim=1)
    parity = torch.stack([
        torch.stack(((1+corr[:, i, j])/2, (1-corr[:, i, j])/2), dim=-1)
        for i, j in _OFF], dim=1)
    return joint, parity


def _validate_preparation_params(params, pivot):
    params = np.asarray(params, dtype=float)
    if params.shape != (9,) or not np.isfinite(params).all():
        raise ValueError('parameters must be a finite nine-vector')
    _validate_params(params[:8], pivot)
    if not 0 <= params[8] <= .5:
        raise ValueError('impurity must lie in [0,.5]')
    return params


def model_probabilities(params: np.ndarray, pivot: int = 0):
    """Joint/parity probabilities for the eight chart parameters and epsilon."""
    params = _validate_preparation_params(params, pivot)
    with torch.no_grad():
        joint, parity = _torch_probabilities(torch.as_tensor(params, dtype=torch.float64), pivot)
    return joint.numpy(), parity.numpy()


def objective_and_gradient(params: np.ndarray, counts: Counts, pivot: int = 0):
    """Mean negative composite log likelihood and its analytic gradient."""
    params = _validate_preparation_params(params, pivot)
    _validate_counts(counts)
    par = torch.tensor(params, dtype=torch.float64, requires_grad=True)
    joint, parity = _torch_probabilities(par, pivot)
    loss = -(torch.sum(torch.as_tensor(counts.joint)*torch.log(joint.clamp(min=1e-12))) +
             torch.sum(torch.as_tensor(counts.parity)*torch.log(parity.clamp(min=1e-12)))) / (
                 20*9*counts.shots)
    gradient, = torch.autograd.grad(loss, par)
    return float(loss.detach()), gradient.detach().numpy()


@dataclass(frozen=True)
class DimerPreparationFit:
    """Original fit outputs, plus the estimated preparation impurity."""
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
    impurity: float


def fit_window(window: np.ndarray, shots: int = 1000) -> DimerPreparationFit:
    """Fit one window with epsilon initialized to .05; report failures explicitly.

    This is a composite likelihood under the calibrated bath and unit-clock
    assumptions. No positivity projection or fallback forecast is imposed;
    callers must handle an unsuccessful fit explicitly.
    """
    counts = extract_counts(window, shots)
    window = np.asarray(window, dtype=float)
    gap, strength = _frequency(window)

    def failed(status, iterations=0, retries=0):
        return DimerPreparationFit(np.nan, np.nan, np.full(4, np.nan+0j), np.nan,
                                   np.nan, False, status, strength, iterations, retries, np.nan)

    if strength < 1e-10:
        return failed('unidentifiable_gap_signal')
    vector = _initial_state(window, gap)
    start, pivot = _chart(vector, gap, .5)
    start = np.r_[start, .05]
    bounds = [(1.6, 4.8), (0., 1.)] + [(None, None)]*6 + [(0., .5)]

    def optimize(x):
        return minimize(objective_and_gradient, x, args=(counts, pivot), jac=True,
                        method='L-BFGS-B', bounds=bounds,
                        options={'maxiter': 180, 'ftol': 1e-12, 'gtol': 1e-7, 'maxls': 30})

    try:
        result = optimize(start)
        iterations, retries = int(result.nit), 0
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            return failed('optimizer_nonfinite', iterations)
        if not result.success:
            retries = 1
            result = optimize(result.x)
            iterations += int(result.nit)
            if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
                return failed('optimizer_nonfinite', iterations, retries)
        _validate_preparation_params(result.x, pivot)
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        return failed(f'optimizer_error: {exc}')
    state = _state(result.x[:8], pivot)
    J, k = float(result.x[0]/4), float(result.x[1])
    rho = np.outer(state, state.conj())
    time = float(threshold_time(coherence_coordinates(rho), dimer_rates(J, .1, .2, k)))
    success = bool(result.success and np.isfinite(time) and time > 0)
    status = ('converged' if success else 'threshold_unreachable' if result.success
              else f'optimizer_failure: {result.message}')
    return DimerPreparationFit(J, k, state, time, float(result.fun), success, status,
                               strength, iterations, retries, float(result.x[8]))
