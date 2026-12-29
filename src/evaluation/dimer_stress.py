"""Matched preparation and collective-dephasing sensitivity families.

These arms test misspecified assumptions, not a microscopic Kondo claim.
They share physical draws and OU innovations; independent keyed shot streams
are used per arm. The extra collective dephasing acts in calendar time and
is outside the scalar OU clock.
"""
from __future__ import annotations

from collections import OrderedDict
import math

import numpy as np
from scipy.optimize import brentq

from src.evaluation import dimer_prefix as prefix
from src.physics.dimer_exposure import _check_path
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, propagate

DEPHASING_RATE = math.pi*.1**2*.2/4
_MAGNETIZATION = np.array([0., 1., 0., -1.])
_DEPHASING_FACTORS = (_MAGNETIZATION[:, None]-_MAGNETIZATION[None, :])**2 / 2


def propagate_dephasing(rho, rates, exposure, phase_time):
    """Apply original channel and independent collective Fz dephasing.

    ``exposure`` is the scalar dissipative integral, while ``phase_time``
    is calendar time for both unitary phase and the added dephasing.
    """
    if not np.isfinite(phase_time) or phase_time < 0:
        raise ValueError('calendar time must be finite and nonnegative')
    evolved = propagate(rho, rates, exposure, phase_time=phase_time)
    energy = ENERGY_BASIS.conj().T @ evolved @ ENERGY_BASIS
    energy *= np.exp(-DEPHASING_RATE*_DEPHASING_FACTORS*phase_time)
    return ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T


def coherence_dephasing(coords, rates, exposure, time):
    """Exact energy-basis l1 coherence with the additional calendar decay.

    Scalar or broadcast-compatible exposure and calendar time are accepted.
    Triplet rank-one/rank-two mixing is resolved before applying their common
    longitudinal dephasing factor.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape[-1:] != (12,) or not np.isfinite(coords).all():
        raise ValueError('coords must be finite with shape (...,12)')
    w, t = np.broadcast_arrays(np.asarray(exposure, dtype=float), np.asarray(time, dtype=float))
    if np.any(~np.isfinite(w)) or np.any(~np.isfinite(t)) or np.any(w < 0) or np.any(t < 0):
        raise ValueError('exposure and time must be finite and nonnegative')
    z = coords[..., :6] + 1j*coords[..., 6:]
    e1, e2 = np.exp(-rates.rank1*w), np.exp(-rates.rank2*w)
    es = np.exp(-rates.singlet_triplet*w)
    longitudinal = np.exp(-DEPHASING_RATE*t/2)
    x, y = z[..., 3], z[..., 5]
    mx = ((e1+e2)*x+(e1-e2)*y)/2
    my = ((e1-e2)*x+(e1+e2)*y)/2
    return 2*(es*(longitudinal*(abs(z[..., 0])+abs(z[..., 2]))+abs(z[..., 1]))
              + longitudinal*(abs(mx)+abs(my)) + e2*np.exp(-2*DEPHASING_RATE*t)*abs(z[..., 4]))


def _integral_at_validated(t, grid, factor, integral):
    """Evaluate a previously checked piecewise-linear path without rescanning."""
    t = np.asarray(t, dtype=float)
    index = np.clip(np.searchsorted(grid, t, side='right')-1, 0, len(grid)-2)
    dt = t-grid[index]
    slope = (factor[index+1]-factor[index])/(grid[index+1]-grid[index])
    return integral[index]+factor[index]*dt+slope*dt**2/2


def dephasing_labels(rho, rates, grid, factor, integral):
    """Compute relative crossing and legacy grid diagnostic for this family.

    ``threshold_exposure`` is W(T) for an observed crossing and NaN if the
    crossing is censored or undefined: no common scalar threshold exists.
    The path is validated once, then its precomputed integral is evaluated
    locally at root-finder points.
    """
    rho = prefix._validate_density(rho)
    if rho.shape != (4, 4):
        raise ValueError('initial state must be one 4x4 density matrix')
    grid, factor, integral = _check_path(grid, factor, integral)
    if grid[0] != 0 or grid[-1] != prefix.HORIZON:
        raise ValueError('path must span the 800-unit horizon')
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    coords = coherence_coordinates(energy)
    initial = float(coherence_dephasing(coords, rates, 0., 0.))
    observed = initial > 0 and np.isfinite(initial)
    if observed:
        def residual(t):
            w = _integral_at_validated(t, grid, factor, integral)
            return float(coherence_dephasing(coords, rates, w, t)-initial/math.e)
        if residual(prefix.HORIZON) > 0:
            time, censored, exposure = prefix.HORIZON, True, float('nan')
        else:
            time = float(brentq(residual, 0., prefix.HORIZON, xtol=1e-10))
            censored = False
            exposure = float(_integral_at_validated(time, grid, factor, integral))
    else:
        time, censored, exposure = float('nan'), False, float('nan')
    grid_times = np.arange(801, dtype=float)
    grid_exposures = _integral_at_validated(grid_times, grid, factor, integral)
    values = coherence_dephasing(coords, rates, grid_exposures, grid_times)
    grid_time, grid_censored, low = prefix.grid_crossing(values)
    return prefix.Labels(continuous=time, continuous_censored=censored, continuous_defined=observed,
                         grid=grid_time, grid_censored=grid_censored, low_initial_coherence=low,
                         initial_coherence=initial, threshold_exposure=exposure)


def generate_matched_cases(seed: int, index: int, *, innovations=None):
    """Return ordered nominal, impure and dephasing matched ``PrefixCase``s.

    Shared parameter/state/OU streams are exactly those of dimer_prefix. The
    nominal shot stream is its original stage 3; stages 4 and 5 give the
    impure and dephasing arms independent shots. The optional innovations array
    permits prefix-invariance tests without exposing any future to prediction.
    """
    params = prefix.draw_parameters(seed, index)
    rho = prefix.draw_initial_state(seed, index)
    rates = dimer_rates(params.J, .1, .2, params.k)
    noise = prefix.draw_innovations(seed, index) if innovations is None else innovations
    grid, factor, integral = prefix.exposure_path(noise, params.s, params.tau)
    nominal_states = prefix.prefix_states(rho, rates, grid, factor, integral)
    mixed = .9*rho+.1*np.eye(4)/4
    # Linearity of the channel includes the image of I/4, which need not
    # remain maximally mixed under nonunital thermal Davies dynamics.
    impure_states = prefix.prefix_states(mixed, rates, grid, factor, integral)
    w = _integral_at_validated(prefix.PREFIX_TIMES, grid, factor, integral)
    dephased_states = np.array([propagate_dephasing(rho, rates, float(exposure), float(t))
                                for exposure, t in zip(w, prefix.PREFIX_TIMES)])
    nominal_labels = prefix.compute_labels(rho, rates, grid, factor, integral)
    mixed_labels = prefix.compute_labels(mixed, rates, grid, factor, integral)
    # Independently calculated labels must exhibit the algebraic invariance.
    # A mismatch is a numerical error, never a reason to resample a draw.
    if (mixed_labels.continuous_defined != nominal_labels.continuous_defined
            or mixed_labels.continuous_censored != nominal_labels.continuous_censored):
        raise RuntimeError('nominal and impure relative-crossing flags differ')
    for field in ('continuous', 'threshold_exposure'):
        actual = getattr(mixed_labels, field)
        reference = getattr(nominal_labels, field)
        if not np.isclose(actual, reference, rtol=0, atol=1e-8, equal_nan=True):
            raise RuntimeError(f'nominal and impure {field} differ')
    extra_labels = dephasing_labels(rho, rates, grid, factor, integral)
    result = OrderedDict()
    for name, states, labels, stage in (('nominal', nominal_states, nominal_labels, 3),
                                        ('impure', impure_states, mixed_labels, 4),
                                        ('dephasing', dephased_states, extra_labels, 5)):
        counts, window = prefix.measure_prefix(states, prefix._stream(seed, index, stage))
        result[name] = prefix.PrefixCase(counts=counts, window=window, parameters=params, labels=labels)
    return result
