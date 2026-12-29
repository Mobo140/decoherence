"""Tests of conditional hypergeometric randomization and exact threshold."""
import numpy as np
import pytest

from src.evaluation import dimer_pooling as pooling


class GuardedRng:
    def __init__(self):
        self.rng = np.random.default_rng(42)

    def hypergeometric(self, good, bad, samples):
        assert np.all(samples > 0)
        assert np.all(good + bad > 0)
        return self.rng.hypergeometric(good, bad, samples)


@pytest.mark.parametrize('outcome', range(4))
def test_degenerate_distributions_and_ties(outcome):
    counts = np.zeros((4, 4), dtype=np.int64)
    counts[:, outcome] = 100
    result = pooling.pooling_test(counts, GuardedRng(), 999)
    assert result.statistic == 0
    assert result.exceed == 999
    assert result.p_value == 1
    assert result.choose_pool


def test_fixed_margins_and_small_exact_probability():
    table = np.array([[1, 0, 0, 0], [0, 0, 0, 1],
                      [0, 1, 0, 0], [0, 0, 1, 0]])
    samples = pooling.permuted_margins(table, np.random.default_rng(203), 30000)
    assert np.all(samples.sum(axis=2) == 1)
    assert np.all(samples.sum(axis=1) == [1, 1, 2])
    assert abs(np.mean(samples[:, 0, 0]) - .25) < .015
    assert abs(np.mean(samples[:, 0, 1]) - .25) < .015
    assert abs(np.mean(samples[:, 0, 2]) - .5) < .015


def test_exact_threshold_without_rounding(monkeypatch):
    table = np.array([[1, 0, 0, 0], [0, 0, 0, 1],
                      [0, 1, 0, 0], [0, 1, 0, 0]])
    observed, _ = pooling.margins(table)
    for exceed, should_pool in ((49, False), (50, True)):
        fake = np.zeros((999, 4, 3), dtype=np.int64)
        fake[:exceed] = observed
        monkeypatch.setattr(pooling, 'permuted_margins', lambda *args: fake)
        result = pooling.pooling_test(table, np.random.default_rng(1))
        assert result.exceed == exceed
        assert result.p_value == (exceed + 1) / 1000
        assert result.choose_pool is should_pool


def test_statistic_unsigned_and_input_validation():
    plus = np.array([0, 100, 0, 100], dtype=np.uint16)
    minus = np.array([100, 0, 100, 0], dtype=np.uint16)
    expected = pooling.test_statistic(plus.astype(np.int64), minus.astype(np.int64))
    assert pooling.test_statistic(plus, minus) == expected
    with pytest.raises(ValueError):
        pooling.margins(np.ones((4, 4), dtype=float))
    with pytest.raises(ValueError):
        pooling.margins(np.array([[100_000_001, 0, 0, 0]] * 4))
    with pytest.raises(ValueError):
        pooling.margins(np.array([[1, 0, 0, 0], [2, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]))
    for draws in (True, 1.5, 0, -1):
        with pytest.raises(ValueError):
            pooling.pooling_test(np.eye(4, dtype=int), np.random.default_rng(1), draws)
