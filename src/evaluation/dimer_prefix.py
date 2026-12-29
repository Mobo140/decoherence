"""Independent exact-dimer reference prefixes and separately computed labels.

One case uses keyed streams for parameters, initial state, OU innovations,
 and shots. The returned window is ordered as ``PAULI_NAMES`` and has no
trajectory identifiers, bath parameters, labels, or post-prefix measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import lfilter
from scipy.special import j0

from src.data.kondo_physics_features import PAULI_NAMES
from src.physics.dimer_exposure import integral_at, invert_exposure
from src.physics.dimer_modes import (ENERGY_BASIS, DimerRates, coherence_coordinates,
                                     coherence_decay, dimer_rates, propagate,
                                     threshold_time)

PREFIX_TIMES = np.arange(20, dtype=float)
PREFIX_TIMES.setflags(write=False)
HORIZON = 800.0
OU_STEP = 0.01
SHOTS = 1000
AXES = 'xyz'
OUTCOMES = ('++', '+-', '-+', '--')
SETTINGS = tuple(a+b for a in AXES for b in AXES)
_PAULI = (np.array([[0, 1], [1, 0]], dtype=complex),
          np.array([[0, -1j], [1j, 0]], dtype=complex),
          np.diag([1., -1.]).astype(complex))
_PROJECTORS = np.asarray([[np.kron((np.eye(2)+a*_PAULI[i])/2,
                                   (np.eye(2)+b*_PAULI[j])/2)
                           for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                          for i in range(3) for j in range(3)])
_SIGN_1 = np.array([1, 1, -1, -1])
_SIGN_2 = np.array([1, -1, 1, -1])


@dataclass(frozen=True)
class Parameters:
    """Hidden physical parameters, retained only for reference diagnostics."""
    J: float
    x: float
    s: float
    tau: float
    k: float


@dataclass(frozen=True)
class Labels:
    """Relative continuous target and legacy grid target (horizon is a bound)."""
    continuous: float
    continuous_censored: bool
    continuous_defined: bool
    grid: float
    grid_censored: bool
    low_initial_coherence: bool
    initial_coherence: float
    threshold_exposure: float


@dataclass(frozen=True)
class PrefixCase:
    """Counts and model input, with hidden fields separated for evaluation."""
    counts: np.ndarray  # (20, 9, 4), settings xx..zz, outcomes ++,+-,-+,--
    window: np.ndarray  # (20, 15), float32, PAULI_NAMES
    parameters: Parameters
    labels: Labels


def _stream(seed: int, index: int, stage: int) -> np.random.Generator:
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0
           for v in (seed, index, stage)):
        raise ValueError('seed, index and stage must be nonnegative integers')
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index, stage)))


def draw_parameters(seed: int, index: int) -> Parameters:
    """Draw independent coordinates from the frozen recipe's uniform ranges."""
    rng = _stream(seed, index, 0)
    J = float(rng.uniform(.4, 1.2))
    x = float(rng.uniform(0., 2*math.pi))
    s = float(rng.uniform(0., .3))
    tau = float(rng.uniform(.5, 2.))
    return Parameters(J=J, x=x, s=s, tau=tau, k=float(j0(x)**2))


def draw_initial_state(seed: int, index: int) -> np.ndarray:
    """Return a Haar-random computational-basis pure density matrix."""
    rng = _stream(seed, index, 1)
    vector = rng.standard_normal(4) + 1j*rng.standard_normal(4)
    vector /= np.linalg.norm(vector)
    return np.outer(vector, vector.conj())


def _grid_size() -> int:
    if (not np.isfinite(HORIZON) or HORIZON <= 0 or not np.isfinite(OU_STEP)
            or OU_STEP <= 0 or not np.isclose(HORIZON / OU_STEP, round(HORIZON / OU_STEP), rtol=0, atol=1e-10)):
        raise ValueError('horizon and OU step must define a positive integral grid')
    n = round(HORIZON / OU_STEP) + 1
    if n < 2:
        raise ValueError('OU grid must have at least two points')
    return n


def draw_innovations(seed: int, index: int) -> np.ndarray:
    """Draw stationary initial normal and independent OU innovations."""
    return _stream(seed, index, 2).standard_normal(_grid_size())


def exposure_path(innovations: np.ndarray, s: float, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate exp(s X-s²/2), linearly interpolated after exponentiation."""
    n = _grid_size()
    eta = np.asarray(innovations, dtype=float)
    if eta.shape != (n,) or not np.isfinite(eta).all():
        raise ValueError(f'innovations must be a finite vector of length {n}')
    if not (np.isfinite(s) and s >= 0 and np.isfinite(tau) and tau > 0):
        raise ValueError('invalid OU parameters')
    a = np.exp(-OU_STEP/tau)
    b = np.sqrt(1-a*a)
    process, _ = lfilter([b], [1., -a], eta, zi=[(1-b)*eta[0]])
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        factor = np.exp(s*process - s*s/2)
        grid = np.linspace(0., HORIZON, n)
        integral = np.r_[0., np.cumsum(np.diff(grid)*(factor[:-1]+factor[1:])/2)]
    if (not np.isfinite(factor).all() or np.any(factor <= 0)
            or not np.isfinite(integral).all() or np.any(np.diff(integral) <= 0)):
        raise ValueError('OU path and exposure must be finite and strictly positive')
    return grid, factor, integral


def _validate_density(rho: np.ndarray) -> np.ndarray:
    """Reject nonstates, allowing only 1e-10 numerical tolerance."""
    rho = np.asarray(rho, dtype=complex)
    if rho.shape[-2:] != (4, 4) or not np.isfinite(rho).all():
        raise ValueError('density matrices must be finite and 4x4')
    if not np.allclose(rho, rho.swapaxes(-1, -2).conj(), atol=1e-10, rtol=0):
        raise ValueError('density matrices must be Hermitian')
    if not np.allclose(np.trace(rho, axis1=-2, axis2=-1), 1., atol=1e-10, rtol=0):
        raise ValueError('density matrices must have unit trace')
    if np.any(np.linalg.eigvalsh(rho) < -1e-10):
        raise ValueError('density matrices must be positive semidefinite')
    return rho


def prefix_states(rho: np.ndarray, rates: DimerRates, grid: np.ndarray,
                  factor: np.ndarray, integral: np.ndarray) -> np.ndarray:
    """Propagate only at t=0,...,19, using dissipative and phase clocks separately."""
    rho = _validate_density(rho)
    if rho.shape != (4, 4):
        raise ValueError('initial state must be one 4x4 density matrix')
    exposures = integral_at(PREFIX_TIMES, grid, factor, integral)
    return np.array([propagate(rho, rates, float(w), phase_time=float(t))
                     for t, w in zip(PREFIX_TIMES, exposures)])


def window_from_counts(counts: np.ndarray) -> np.ndarray:
    """Form the six parallel-setting marginals and nine joint parities."""
    if isinstance(SHOTS, bool) or not isinstance(SHOTS, (int, np.integer)) or SHOTS < 1:
        raise ValueError('shots must be a positive integer')
    counts = np.asarray(counts)
    if (counts.shape != (20, 9, 4) or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or not np.all(counts.sum(axis=-1) == SHOTS)):
        raise ValueError('counts must be (20,9,4), nonnegative integers totaling 1000 per cell')
    first = np.stack([counts[:, i*3+i] @ _SIGN_1 / SHOTS for i in range(3)], axis=-1)
    second = np.stack([counts[:, i*3+i] @ _SIGN_2 / SHOTS for i in range(3)], axis=-1)
    parity = counts @ (_SIGN_1*_SIGN_2) / SHOTS
    return np.concatenate((first, second, parity), axis=-1).astype(np.float32)


def measure_prefix(states: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw independent shots in the finite_shots setting-then-time order."""
    if isinstance(SHOTS, bool) or not isinstance(SHOTS, (int, np.integer)) or SHOTS < 1:
        raise ValueError('shots must be a positive integer')
    states = _validate_density(states)
    if states.shape != (20, 4, 4):
        raise ValueError('states must be (20,4,4) density matrices')
    counts = np.empty((20, 9, 4), dtype=np.int64)
    for cell, projectors in enumerate(_PROJECTORS):
        # Same Born calculation, clipping, normalization, and draw order as
        # observe.finite_shots(..., settings='tomography', reconstruct=False).
        probabilities = np.stack([np.real(np.einsum('tij,ji->t', states, p))
                                  for p in projectors], axis=1)
        if (not np.isfinite(probabilities).all() or np.any(probabilities < -1e-10)
                or np.any(probabilities > 1+1e-10)):
            raise ValueError('measurement probabilities outside physical range')
        probabilities = np.clip(probabilities, 0., None)
        totals = probabilities.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
            raise ValueError('invalid measurement probabilities')
        probabilities /= totals
        counts[:, cell] = np.stack([rng.multinomial(SHOTS, p) for p in probabilities])
    return counts, window_from_counts(counts)


def grid_crossing(values: np.ndarray) -> tuple[float, bool, bool]:
    """Replicate the legacy strict crossing, low-coherence fallback and epsilon."""
    values = np.asarray(values, dtype=float)
    if values.shape != (801,) or not np.isfinite(values).all():
        raise ValueError('need 801 finite grid coherence values')
    low = bool(values[0] <= 1e-10)
    level = 1/math.e if low else values[0]/math.e
    below = np.flatnonzero(values < level)
    if not len(below):
        return HORIZON, True, low
    i = int(below[0])
    if i == 0:
        return 0., False, low
    fraction = (values[i-1] - level)/(values[i-1] - values[i] + 1e-12)
    return float(i-1 + np.clip(fraction, 0., 1.)), False, low


def compute_labels(rho: np.ndarray, rates: DimerRates, grid: np.ndarray,
                   factor: np.ndarray, integral: np.ndarray) -> Labels:
    """Compute labels only after measurements; no true target selects rows.

    Continuous uses the relative 1/e threshold for any nonzero coherence;
    exact-zero relative coherence is undefined. Grid reproduces the older
    absolute-threshold fallback below 1e-10 and strict crossing convention.
    """
    rho = _validate_density(rho)
    if rho.shape != (4, 4):
        raise ValueError('initial state must be one 4x4 density matrix')
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    coords = coherence_coordinates(energy)
    initial = float(coherence_decay(coords, rates, 0.))
    lifetime = float(threshold_time(coords, rates))
    defined = bool(np.isfinite(lifetime))
    if defined:
        continuous, censored = invert_exposure(lifetime, grid, factor, integral)
    else:
        continuous, censored = float('nan'), False
    grid_times = np.arange(801, dtype=float)
    exposures = integral_at(grid_times, grid, factor, integral)
    values = coherence_decay(coords, rates, exposures)
    grid_time, grid_censored, low = grid_crossing(values)
    return Labels(continuous=continuous, continuous_censored=censored, continuous_defined=defined,
                  grid=grid_time, grid_censored=grid_censored, low_initial_coherence=low,
                  initial_coherence=initial, threshold_exposure=lifetime)


def generate_case(seed: int, index: int, *, innovations: np.ndarray | None = None) -> PrefixCase:
    """Generate one keyed case; optional innovations support counterfactual tests.

    Replacing innovations strictly after the last prefix sample changes neither
    the 20 measurements nor their shot stream. The OU path and density states
    are temporary and are not retained in the returned case.
    """
    params = draw_parameters(seed, index)
    rho = draw_initial_state(seed, index)
    rates = dimer_rates(params.J, .1, .2, params.k)
    noise = draw_innovations(seed, index) if innovations is None else innovations
    grid, factor, integral = exposure_path(noise, params.s, params.tau)
    states = prefix_states(rho, rates, grid, factor, integral)
    counts, window = measure_prefix(states, _stream(seed, index, 3))
    labels = compute_labels(rho, rates, grid, factor, integral)
    return PrefixCase(counts=counts, window=window, parameters=params, labels=labels)
