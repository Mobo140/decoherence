"""Validity diagnostics for a time-modulated secular Kondo dissipator.

The Kondo collapse operators are derived at second order in ``rho_J``.  A
classical common intensity ``gamma(t)`` multiplies their Lindbladian, hence
the instantaneous decoherence rates scale as ``gamma(t)`` while the
effective weak-coupling amplitude scales as ``rho_J * sqrt(gamma(t))``.
This module reports the worst point of a supplied intensity path; it does
not turn the diagnostics into a new physical approximation.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from src.physics import kondo_bath


@dataclasses.dataclass(frozen=True)
class DaviesDiagnostics:
    """Worst-case dimensionless validity indicators of one Kondo setup."""

    gamma_max: float
    rho_j_effective: float
    max_decoherence_rate: float
    min_nonzero_gap: float
    secular_ratio: float
    thermal_ratio: float
    weak_coupling_ok: bool


def _min_nonzero_gap(energies: np.ndarray) -> float:
    """Returns the smallest strictly positive energy separation, or infinity."""
    gaps = np.abs(energies[:, None] - energies[None, :])
    positive = gaps[gaps > 1e-12]
    return float(positive.min()) if len(positive) else math.inf


def diagnose(
    hamiltonian,
    spin_ops,
    positions,
    *,
    rho_J: float,
    kT: float,
    k_F: float,
    dim: int,
    gamma_max: float = 1.0,
) -> DaviesDiagnostics:
    """Evaluates the Kondo-Davies control parameters at ``max gamma(t)``.

    ``secular_ratio`` is ``max(1/T2) / Delta_min`` and ``thermal_ratio`` is
    ``max(1/T2) / kT``.  They are reported rather than thresholded: the
    acceptable secular margin is a modelling decision that must be stated
    with an experiment.  ``weak_coupling_ok`` uses the package's explicit
    second-order boundary ``WEAK_COUPLING_LIMIT``.
    """
    if not (math.isfinite(gamma_max) and gamma_max > 0.0):
        raise ValueError("gamma_max must be finite and positive.")
    rates = kondo_bath.kondo_rates(
        hamiltonian, spin_ops, positions, rho_J=rho_J, kT=kT,
        k_F=k_F, dim=dim)
    off_diagonal = rates.dephasing[~np.eye(len(rates.energies), dtype=bool)]
    base_rate = float(np.max(off_diagonal)) if len(off_diagonal) else 0.0
    max_rate = gamma_max * base_rate
    min_gap = _min_nonzero_gap(rates.energies)
    effective = rho_J * math.sqrt(gamma_max)
    return DaviesDiagnostics(
        gamma_max=gamma_max,
        rho_j_effective=effective,
        max_decoherence_rate=max_rate,
        min_nonzero_gap=min_gap,
        secular_ratio=max_rate / min_gap,
        thermal_ratio=max_rate / kT,
        weak_coupling_ok=effective <= kondo_bath.WEAK_COUPLING_LIMIT,
    )
