"""The same feature recipe works at training, single-window inference and reload."""
import dataclasses

import numpy as np
import pytest

from src.data.window_features import VARIANTS, WindowFeatures
from src.models import registry
from src.persistence.stores import PickleModelStore
from src.training import trainer
from tests.support import toy_dataset


@pytest.mark.parametrize("variant", VARIANTS)
def test_train_only_scaling_and_inference_checkpoint_parity(tmp_path, variant):
    raw = toy_dataset(window=10)
    inputs = raw.sequences.copy()
    inputs[raw.val_idx] += 100
    inputs[raw.test_idx] -= 200
    raw = dataclasses.replace(raw, sequences=inputs)
    spec = WindowFeatures(variant, dt=0.1)
    ds = spec.dataset(raw)
    model = registry.build_model("transformer", d_model=8, n_heads=2,
                                 n_layers=1, dim_ff=16, dropout=0.0, t_max=100)
    trainer.train(model, ds, epochs=1, batch_size=8, lr=1e-3, seed=7)
    np.testing.assert_allclose(model.feature_scaler.mean,
                               ds.sequences[ds.train_idx].mean(axis=(0, 1)))
    np.testing.assert_allclose(model.target_scaler.mean, raw.remaining_time[raw.train_idx].mean())
    idx = int(raw.test_idx[0])
    prepared = spec.transform(raw.sequences[idx])
    np.testing.assert_array_equal(prepared, ds.sequences[idx])
    expected = model.predict(prepared, float(raw.t_obs[idx]), 1.0)
    store = PickleModelStore(tmp_path)
    store.save(model, variant)
    actual = store.load(variant).predict(prepared, float(raw.t_obs[idx]), 1.0)
    assert store.load(variant).t_max == model.t_max
    assert actual.t_decoh_predicted == expected.t_decoh_predicted
