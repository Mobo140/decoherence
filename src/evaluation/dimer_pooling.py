"""Conditional randomization test for pooling four equal-sized ZZ samples."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PoolTest:
    statistic: int
    exceed: int
    p_value: float
    choose_pool: bool


def margins(counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Validate joint outcomes and return integer (++ , --, other) margins."""
    table = np.asarray(counts)
    cap = 100_000_000
    if (table.shape != (4, 4) or not np.issubdtype(table.dtype, np.integer)
            or np.any(table < 0) or np.any(table > cap)):
        raise ValueError('expected four nonnegative integer outcome tables')
    table = table.astype(np.int64, copy=False)
    totals = table.sum(axis=1)
    if not np.all(totals == totals[0]) or totals[0] <= 0 or totals[0] > cap:
        raise ValueError('group shot totals must be equal, positive and safe for int64')
    return np.stack((table[:, 0], table[:, 3], table[:, 1] + table[:, 2]), axis=1), int(totals[0])


def test_statistic(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Unscaled squared contrast of four integer count differences."""
    plus, minus = np.asarray(plus), np.asarray(minus)
    cap = 100_000_000
    if (plus.shape != minus.shape or plus.ndim == 0 or plus.shape[-1] != 4
            or not np.issubdtype(plus.dtype, np.integer)
            or not np.issubdtype(minus.dtype, np.integer)
            or np.any(plus < 0) or np.any(minus < 0)
            or np.any(plus > cap) or np.any(minus > cap)):
        raise ValueError('invalid integer statistic inputs')
    d = plus.astype(np.int64, copy=False) - minus.astype(np.int64, copy=False)
    return np.sum((4 * d - np.sum(d, axis=-1, keepdims=True)) ** 2, axis=-1)


def _draw_hypergeometric(rng, good, bad, sample):
    """Never call the RNG for an empty sample, including an empty urn."""
    result = np.zeros_like(sample, dtype=np.int64)
    active = sample > 0
    if np.any(active):
        result[active] = rng.hypergeometric(good[active], bad[active], sample[active])
    return result


def permuted_margins(table: np.ndarray, rng: np.random.Generator,
                     draws: int) -> np.ndarray:
    """Draw four group margins exactly, preserving all pooled category totals."""
    observed, group_size = margins(table)
    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)) or draws <= 0:
        raise ValueError('draws must be a positive integer')
    pooled = observed.sum(axis=0)
    remain = np.broadcast_to(pooled, (draws, 3)).copy()
    output = np.empty((draws, 4, 3), dtype=np.int64)
    for group in range(3):
        plus, minus, other = remain.T
        selected_plus = _draw_hypergeometric(
            rng, plus, minus + other, np.full(draws, group_size, dtype=np.int64))
        selected_minus = _draw_hypergeometric(
            rng, minus, other, group_size - selected_plus)
        selected = np.stack((selected_plus, selected_minus,
                             group_size - selected_plus - selected_minus), axis=-1)
        output[:, group] = selected
        remain -= selected
    output[:, 3] = remain
    return output


def pooling_test(counts: np.ndarray, rng: np.random.Generator,
                 draws: int = 999) -> PoolTest:
    """Use P only for p>.05; p uses the observed-statistic correction."""
    observed, _ = margins(counts)
    statistic = int(test_statistic(observed[:, 0], observed[:, 1]))
    samples = permuted_margins(counts, rng, draws)
    random_stats = test_statistic(samples[:, :, 0], samples[:, :, 1])
    exceed = int(np.count_nonzero(random_stats >= statistic))
    numerator = 1 + exceed
    denominator = draws + 1
    return PoolTest(statistic, exceed, numerator / denominator,
                    numerator * 20 > denominator)
