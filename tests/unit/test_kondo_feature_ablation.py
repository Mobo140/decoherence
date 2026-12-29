"""Development/test separation and validation-only selection safeguards."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import kondo_feature_ablation as cycle
from src.data.window_features import VARIANTS
from tests.support import toy_dataset


def test_development_discards_every_old_test_row_and_preserves_groups():
    ds = dataclasses.replace(toy_dataset(), trajectory_id=np.arange(24) // 2)
    changed = dataclasses.replace(ds, sequences=ds.sequences.copy(),
                                  remaining_time=ds.remaining_time.copy())
    changed.sequences[ds.test_idx] = 10000
    changed.remaining_time[ds.test_idx] = 10000
    a, b = cycle.development_dataset(ds), cycle.development_dataset(changed)
    assert len(a.sequences) == len(ds.train_idx) + len(ds.val_idx)
    assert not len(a.test_idx)
    np.testing.assert_array_equal(a.sequences, b.sequences)
    np.testing.assert_array_equal(a.remaining_time, b.remaining_time)
    assert not set(a.trajectory_id) & set(ds.trajectory_id[ds.test_idx])


def test_freeze_uses_only_complete_validation_scores(tmp_path):
    for seed in cycle.DEVELOPMENT_SEEDS:
        root = tmp_path / str(seed)
        root.mkdir()
        (root / "validation.json").write_text(json.dumps([
            dict(seed=seed, variant=v, mae=i+1) for i, v in enumerate(VARIANTS)]))
        # Deliberately invalid: selection must not parse any test results.
        (root / "test.json").write_text("not JSON")
    cycle.freeze(SimpleNamespace(out=tmp_path))
    result = json.loads((tmp_path / "selection.json").read_text())
    assert result["selected"] == "raw"
    with pytest.raises(FileExistsError):
        cycle.freeze(SimpleNamespace(out=tmp_path))


# --- Negative cases ---

def test_reject_overlap_between_trajectory_splits():
    ds = dataclasses.replace(toy_dataset(), trajectory_id=np.zeros(24, dtype=int))
    with pytest.raises(ValueError, match="disjoint"):
        cycle.development_dataset(ds)


def test_reject_missing_trajectory_ids():
    with pytest.raises(ValueError, match="trajectory IDs"):
        cycle.development_dataset(toy_dataset())
