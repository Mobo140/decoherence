"""Window-local features: analytic values, strict causality and label isolation."""
import dataclasses

import numpy as np
import pytest

from src.data.window_features import VARIANTS, WindowFeatures
from tests.support import small_dataset


@pytest.mark.parametrize("variant", VARIANTS)
def test_future_samples_cannot_change_past_features(variant):
    x = np.random.default_rng(1).normal(size=(3, 20, 2))
    transform = WindowFeatures(variant)
    reference = transform.transform(x)
    for boundary in (1, 3, 8, 19):
        altered = x.copy()
        altered[:, boundary:] = 1000
        np.testing.assert_array_equal(
            transform.transform(altered)[:, :boundary], reference[:, :boundary])
        np.testing.assert_array_equal(
            transform.transform(x[:, :boundary]), reference[:, :boundary])


@pytest.mark.parametrize("variant", VARIANTS)
def test_other_windows_and_batch_order_do_not_affect_a_window(variant):
    x = np.random.default_rng(2).normal(size=(4, 20, 3))
    before = x.copy()
    transform = WindowFeatures(variant)
    result = transform.transform(x)
    for i in range(len(x)):
        np.testing.assert_array_equal(transform.transform(x[i]), result[i])
    np.testing.assert_array_equal(transform.transform(x[::-1]), result[::-1])
    np.testing.assert_array_equal(x, before)


def test_differences_use_only_the_named_lag_and_mark_missing_history():
    x = np.arange(6, dtype=float).reshape(6, 1)
    result = WindowFeatures("differences").transform(x)
    np.testing.assert_array_equal(result[:, 0], x[:, 0])
    np.testing.assert_array_equal(result[:, 1], [0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(result[:, 2], [0, 0, 2, 2, 2, 2])
    np.testing.assert_array_equal(result[:, 3], [0, 0, 0, 0, 4, 4])
    np.testing.assert_array_equal(result[:, 6], [0, 0, 0, 0, 1, 1])


def test_trailing_statistics_match_an_analytic_linear_signal():
    x = (3 + 2 * np.arange(12) * 0.5).reshape(12, 1)
    transform = WindowFeatures("statistics", dt=0.5)
    result = transform.transform(x)
    names = transform.names(["x"])
    for width in (3, 5, 10):
        np.testing.assert_allclose(result[-1, names.index(f"trailing{width}_mean__x")],
                                   x[-width:].mean())
        np.testing.assert_allclose(result[-1, names.index(f"trailing{width}_std__x")],
                                   x[-width:].std())
        np.testing.assert_allclose(result[1:, names.index(f"trailing{width}_slope__x")], 2)
        assert result[0, names.index(f"trailing{width}_std__x")] == 0
        assert result[0, names.index(f"trailing{width}_slope__x")] == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_labels_hidden_parameters_and_split_membership_cannot_change_features(variant):
    ds = small_dataset()
    changed = dataclasses.replace(
        ds, t_decoh_abs=ds.t_decoh_abs + 100, remaining_time=ds.remaining_time + 100,
        risk_labels=1 - ds.risk_labels, context={"kF_d": np.arange(len(ds.sequences))},
        metadata={"rho": "unavailable", "future": 1000},
        train_idx=ds.test_idx, test_idx=ds.train_idx)
    transform = WindowFeatures(variant)
    result = transform.dataset(ds)
    np.testing.assert_array_equal(result.sequences, transform.dataset(changed).sequences)
    assert result.sequences.shape[-1] == len(set(result.feature_names))
    for field in ("t_decoh_abs", "remaining_time", "risk_labels", "train_idx", "val_idx", "test_idx"):
        assert getattr(result, field) is getattr(ds, field)
    assert "window_features" not in ds.metadata


# --- Negative cases ---

@pytest.mark.parametrize("dt", [0, -1, np.inf, np.nan])
def test_reject_invalid_time_step(dt):
    with pytest.raises(ValueError, match="positive"):
        WindowFeatures(dt=dt)


def test_reject_unknown_variant_or_repeated_application():
    with pytest.raises(ValueError, match="Unknown"):
        WindowFeatures("unknown")
    transform = WindowFeatures("statistics")
    with pytest.raises(ValueError, match="already"):
        transform.dataset(transform.dataset(small_dataset()))


@pytest.mark.parametrize("x", [np.zeros(2), np.zeros((0, 3, 2)),
                               np.zeros((2, 0)), np.full((2, 3), np.nan)])
def test_reject_invalid_windows(x):
    with pytest.raises(ValueError):
        WindowFeatures().transform(x)
