"""The golden compatibility weights must be present and authenticated."""

from pathlib import Path
import shutil

import pytest

from scripts.golden_checkpoints import verified_checkpoints
from src.persistence.stores import PickleModelStore


CACHE = Path(__file__).resolve().parents[3] / "scripts" / "golden_cache"


def test_legacy_models_load_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = verified_checkpoints(CACHE)
    assert set(names) == {
        "best_1q_sigma_minus", "best_1qubit", "best_2qubit", "decoherence_lstm"
    }
    store = PickleModelStore(CACHE)
    assert all(store.load(stem) is not None for stem in names.values())
    assert not (tmp_path / "checkpoints").exists()


def test_corruption_rejected_before_loading(tmp_path):
    for name in ("best_1qubit.pt", "best_2qubit.pt"):
        shutil.copyfile(CACHE / name, tmp_path / name)
    (tmp_path / "best_2qubit.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verified_checkpoints(tmp_path)


def test_missing_checkpoint_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="best_1qubit.pt"):
        verified_checkpoints(tmp_path)
