"""Tests for likelihood scoring of sequential measurement records."""
from __future__ import annotations

import numpy as np
import qutip as qt
import pytest

from src.blocks import channels, evolve, likelihood, system


def test_record_likelihood_matches_deterministic_z_record():
    one = system.single_qubit(1.0)
    record = evolve.Record(
        np.array([0.0, 1.0, 2.0]), np.zeros((3, 1), dtype=int))
    score = likelihood.record_log_likelihood(
        one, [], qt.fock_dm(2, 0), record)
    assert score.log_likelihood == 0.0
    np.testing.assert_array_equal(score.increments, np.zeros(3))


def test_record_likelihood_rejects_an_impossible_outcome_without_smoothing():
    one = system.single_qubit(1.0)
    record = evolve.Record(np.array([0.0]), np.array([[1]], dtype=int))
    score = likelihood.record_log_likelihood(
        one, [], qt.fock_dm(2, 0), record)
    assert score.log_likelihood == -np.inf
    assert score.increments[0] == -np.inf


def test_record_likelihood_prefers_the_model_that_generated_a_decay_record():
    one = system.single_qubit(1.0)
    times = np.array([0.0, 0.5, 1.0])
    record = evolve.Record(times, np.array([[0], [1], [1]], dtype=int))
    decay = channels.jump(one, "sigma_minus", gamma=2.0)
    matching = likelihood.record_log_likelihood(
        one, decay, qt.fock_dm(2, 0), record)
    frozen = likelihood.record_log_likelihood(
        one, [], qt.fock_dm(2, 0), record)
    assert matching.log_likelihood > frozen.log_likelihood
    assert likelihood.select_model({"decay": matching, "frozen": frozen}) == "decay"


def test_cusum_detects_persistent_positive_log_likelihood_ratio():
    result = likelihood.cusum_log_likelihood_ratio(
        np.array([-0.1, 0.5, 0.8, 0.9]), threshold=1.5, allowance=0.1)
    np.testing.assert_allclose(result.statistic, [0.0, 0.4, 1.1, 1.9])
    assert result.alarm_index == 3


@pytest.mark.parametrize("ratio", [np.array([[1.0]]), np.array([np.nan])])
def test_cusum_rejects_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="finite 1-D"):
        likelihood.cusum_log_likelihood_ratio(ratio, threshold=1.0)
