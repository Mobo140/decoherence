"""The tabular baseline uses only development labels and supplied windows."""
import copy

import numpy as np
import pytest

pytest.importorskip("catboost")

from src.evaluation.backtest import predict_windows
from src.models.catboost import CatBoostPredictor
from src.persistence.stores import PickleModelStore
from src.training import trainer


def fit(ds):
    return trainer.train(CatBoostPredictor(depth=2), ds, epochs=20,
                         batch_size=8, lr=.05, seed=7)


def test_test_labels_and_hidden_metadata_cannot_affect_fit(toy_dataset):
    clean = fit(toy_dataset)
    changed = copy.deepcopy(toy_dataset)
    for field in ("remaining_time", "t_decoh_abs", "risk_labels"):
        getattr(changed, field)[changed.test_idx] = np.nan
    changed.metadata["latent_gamma"] = 1e9
    dirty = fit(changed)
    np.testing.assert_array_equal(
        predict_windows(clean, toy_dataset, toy_dataset.test_idx)[0],
        predict_windows(dirty, toy_dataset, toy_dataset.test_idx)[0])
    assert dirty.target_scaler.mean == pytest.approx(
        changed.remaining_time[changed.train_idx].mean())


def test_native_checkpoint_and_window_contract(tmp_path, toy_dataset):
    model = fit(toy_dataset)
    store = PickleModelStore(tmp_path)
    store.save(model, "tabular")
    restored = store.load("tabular")
    np.testing.assert_array_equal(
        predict_windows(model, toy_dataset, toy_dataset.test_idx)[0],
        predict_windows(restored, toy_dataset, toy_dataset.test_idx)[0])
    with pytest.raises(ValueError, match="shape"):
        restored.predict(toy_dataset.sequences[0, :-1], 1., 1.)
    result = restored.predict(toy_dataset.sequences[0], 100., 1.)
    assert result.t_decoh_predicted >= 100.
