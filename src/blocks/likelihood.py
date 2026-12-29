"""Likelihood tools for one sequentially measured quantum system.

These routines deliberately form a separate task from the ensemble predictor
of ``T2E``.  A projective measurement changes the state after every outcome,
so a single record is scored by its Born-rule likelihood under a candidate
physical model.  Competing models can then be selected by their total
log-likelihood and a one-sided CUSUM can signal a change in the record.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import qutip as qt

from src.blocks.channels import Channel
from src.blocks.evolve import Record, _check_inputs, master_equation
from src.blocks.system import System


@dataclass(frozen=True, eq=False)
class RecordLikelihood:
    """Score of a record under one candidate model.

    ``increments[k]`` is ``log p(outcome_k | outcomes_<k)``.  An impossible
    outcome has total score ``-inf`` and all following increments are ``-inf``.
    """

    log_likelihood: float
    increments: np.ndarray


@dataclass(frozen=True, eq=False)
class DriftResult:
    """One-sided CUSUM result for a log-likelihood-ratio sequence."""

    statistic: np.ndarray
    alarm_index: int | None


def _outcome_index(bits: np.ndarray) -> int:
    """Maps tensor-factor bits to QuTiP's computational-basis index."""
    return int(sum(int(bit) << (len(bits) - 1 - q)
                   for q, bit in enumerate(bits)))


def record_log_likelihood(
    system: System,
    channels: list[Channel],
    rho0: qt.Qobj,
    record: Record,
    *,
    probability_floor: float = 1e-300,
) -> RecordLikelihood:
    """Scores a z-basis projective record under a candidate Lindblad model.

    The forward recursion exactly mirrors :func:`evolve.sequential_record`:
    evolve from the preceding collapsed state, evaluate the Born probability
    of the observed computational-basis outcome, then condition on it.
    ``probability_floor`` only identifies a numerically impossible outcome;
    it is not added to otherwise valid probabilities.
    """
    if not (np.isfinite(probability_floor) and probability_floor > 0.0):
        raise ValueError("probability_floor must be finite and positive.")
    times = _check_inputs(system, rho0, record.times)
    outcomes = np.asarray(record.outcomes)
    if outcomes.shape != (len(times), system.n_qubits):
        raise ValueError(
            "record outcomes must have shape "
            f"({len(times)}, {system.n_qubits}), got {outcomes.shape}.")
    if not np.issubdtype(outcomes.dtype, np.integer) or not np.all(
            (outcomes == 0) | (outcomes == 1)):
        raise ValueError("record outcomes must contain only integer bits 0 or 1.")
    for channel in channels:
        if channel.operator.shape != system.H.shape:
            raise ValueError("channel operator does not fit the Hamiltonian.")

    increments = np.empty(len(times), dtype=float)
    rho = rho0
    for k, bits in enumerate(outcomes):
        if k:
            rho = qt.Qobj(master_equation(
                system, channels, rho, times[k - 1:k + 1]).rho[-1],
                dims=rho0.dims)
        index = _outcome_index(bits)
        probability = float(np.real(rho.full()[index, index]))
        if probability <= probability_floor:
            increments[k:] = -np.inf
            return RecordLikelihood(float("-inf"), increments)
        increments[k] = np.log(probability)
        projector = qt.projection(system.H.shape[0], index, index)
        projector.dims = rho0.dims
        rho = (projector * rho * projector) / probability
    return RecordLikelihood(float(increments.sum()), increments)


def select_model(scores: dict[str, RecordLikelihood]) -> str:
    """Returns the candidate with the largest record likelihood.

    Ties are resolved by the insertion order of ``scores`` for a stable,
    explicit result.
    """
    if not scores:
        raise ValueError("scores must contain at least one candidate.")
    return max(scores, key=lambda name: scores[name].log_likelihood)


def cusum_log_likelihood_ratio(
    log_likelihood_ratio: np.ndarray,
    *,
    threshold: float,
    allowance: float = 0.0,
) -> DriftResult:
    """Detects evidence for an alternative model in a record.

    Inputs are per-measurement ``log p_alternative - log p_baseline``.
    The statistic is the standard reset-at-zero one-sided CUSUM; ``threshold``
    must be calibrated on no-drift simulated records before interpreting an
    alarm as a false-alarm-controlled conclusion.
    """
    ratio = np.asarray(log_likelihood_ratio, dtype=float)
    if ratio.ndim != 1 or not np.all(np.isfinite(ratio)):
        raise ValueError("log_likelihood_ratio must be a finite 1-D array.")
    if not (np.isfinite(threshold) and threshold > 0.0):
        raise ValueError("threshold must be finite and positive.")
    if not (np.isfinite(allowance) and allowance >= 0.0):
        raise ValueError("allowance must be finite and non-negative.")
    statistic = np.empty_like(ratio)
    current = 0.0
    alarm = None
    for k, value in enumerate(ratio):
        current = max(0.0, current + value - allowance)
        statistic[k] = current
        if alarm is None and current >= threshold:
            alarm = k
    return DriftResult(statistic=statistic, alarm_index=alarm)
