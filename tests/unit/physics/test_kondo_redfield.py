"""Calibration and structural tests for the nonsecular Kondo tensor."""
from __future__ import annotations

import numpy as np
import qutip as qt

from src.physics import kondo_bath


def _dimer() -> tuple[qt.Qobj, list]:
    ops = kondo_bath.chain_spin_operators(2)
    return (0.8 * (ops[0][0] * ops[1][0] + ops[0][1] * ops[1][1]
                   + ops[0][2] * ops[1][2]) + 0.3 * (ops[0][2] - ops[1][2]),
            ops)


def _kwargs():
    return dict(rho_J=0.1, kT=0.2, k_F=1.0, dim=2)


def test_secular_redfield_tensor_equals_davies_lindbladian():
    ham, ops = _dimer()
    redfield = kondo_bath.kondo_redfield_tensor(
        ham, ops, [0.0, 1.1], secular=True, **_kwargs())
    davies = qt.liouvillian(
        ham, kondo_bath.kondo_collapse_operators(ham, ops, [0.0, 1.1],
                                                  **_kwargs()))
    assert (redfield - davies).norm() < 1e-11


def test_nonsecular_redfield_preserves_trace_and_hermiticity():
    ham, ops = _dimer()
    tensor = kondo_bath.kondo_redfield_tensor(
        ham, ops, [0.0, 1.1], secular=False, **_kwargs())
    rho = qt.rand_dm([2, 2], seed=7)
    derivative = qt.vector_to_operator(tensor * qt.operator_to_vector(rho))
    assert abs(derivative.tr()) < 1e-12
    assert (derivative - derivative.dag()).norm() < 1e-12


def test_nonsecular_tensor_differs_from_davies_when_frequencies_mix():
    ham, ops = _dimer()
    nonsecular = kondo_bath.kondo_redfield_tensor(
        ham, ops, [0.0, 1.1], secular=False, **_kwargs())
    secular = kondo_bath.kondo_redfield_tensor(
        ham, ops, [0.0, 1.1], secular=True, **_kwargs())
    assert (nonsecular - secular).norm() > 1e-8
