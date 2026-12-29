"""The public quick start runs without precomputed results."""
from pathlib import Path

import numpy as np
import pytest

from scripts.quickstart import run
from src.persistence.stores import PickleModelStore


def test_fresh_run_saves_replayable_predictions_and_separates_data(tmp_path: Path):
    root = tmp_path / "demo"
    result = run(root, n_train=12, n_validation=4, n_test=6, epochs=1, seed=7)
    assert result["development_seed"] != result["test_seed"]
    with np.load(root / "development.npz") as dev, np.load(root / "test.npz") as test:
        assert not set(dev["train_idx"]) & set(dev["validation_idx"])
        assert set(dev["train_idx"]) | set(dev["validation_idx"]) == set(range(16))
        assert np.all(dev["times"] == 2) and np.all(test["times"] == 2)
        assert not dev["censored"].any() and not test["censored"].any()
        predictor = PickleModelStore(root / "models").load("bilstm")
        repeated = [predictor.predict(w, 2., 1.).t_decoh_predicted for w in test["windows"]]
        np.testing.assert_allclose(repeated, test["predictions"], atol=1e-6)
        np.testing.assert_allclose(np.mean(np.abs(test["predictions"] - test["crossing"])),
                                   result["test_mae"])
    with pytest.raises(FileExistsError):
        run(root, n_train=12, n_validation=4, n_test=6, epochs=1, seed=7)
