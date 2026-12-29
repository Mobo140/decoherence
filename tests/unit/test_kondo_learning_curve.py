"""Physical grouping, cap ablation and dataset persistence safeguards."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import kondo_learning_curve as cycle
from src.blocks.cli import save_dataset
from tests.support import toy_dataset


def grouped_dataset():
    return dataclasses.replace(toy_dataset(), trajectory_id=np.arange(24) // 2)


def test_training_sets_are_nested_and_keep_all_windows_of_a_trajectory():
    ds = grouped_dataset()
    subsets = cycle.nested_training_sets(ds, [2, 4, 8], 7)
    assert set(subsets[2]) < set(subsets[4]) < set(subsets[8])
    for n, rows in subsets.items():
        assert len(rows) == 2 * n
        assert not set(rows) & set(ds.val_idx)
        assert not set(rows) & set(ds.test_idx)
    with pytest.raises(ValueError):
        cycle.nested_training_sets(ds, [9], 7)


def test_cap_ablation_uses_one_raw_prediction_and_restores_model(monkeypatch):
    ds = grouped_dataset()
    model = SimpleNamespace(t_max=11.0)
    calls = []
    def predict(model, dataset, indices):
        calls.append(model.t_max)
        return np.array([1.0, 100.0]), np.zeros(2)
    monkeypatch.setattr(cycle.backtest, "predict_windows", predict)
    cap, raw, clipped = cycle.paired_predictions(model, ds, ds.val_idx)
    assert calls == [float("inf")]
    assert model.t_max == 11.0
    assert raw[1] == 100.0 and clipped[1] == cap


def test_dataset_round_trip_preserves_ids_and_splits(tmp_path):
    ds = grouped_dataset()
    path = tmp_path / "dataset.npz"
    save_dataset(path, ds, {})
    restored = cycle.load_dataset(path)
    for name in ("trajectory_id", "sequences", "train_idx", "val_idx", "test_idx"):
        np.testing.assert_array_equal(getattr(ds, name), getattr(restored, name))
