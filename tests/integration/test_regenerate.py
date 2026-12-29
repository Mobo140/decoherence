from pathlib import Path

import numpy as np
import pytest

from scripts import regenerate
from src.data.archives import load_dataset


def test_origin_reconstructs_disjoint_split_without_archived_results(tmp_path, monkeypatch):
    source = tmp_path / "origin"
    calls = []

    def generate(root, folder, count, seed, start, stop):
        assert root == source
        assert root.joinpath("recipe.json").is_file()
        calls.append((seed, count, start, stop))
        folder.mkdir(parents=True)

    def load(folder, count):
        assert count == 200
        return {
            "windows": np.zeros((count, 20, 15), dtype=np.float32),
            "times": np.full(count, 20.),
            "crossing": np.full(count, 100.),
            "censored": np.zeros(count, dtype=bool),
            "trajectory_id": np.arange(count),
            "end": np.full(count, 800.),
        }

    monkeypatch.setattr(regenerate.two, "_generate", generate)
    monkeypatch.setattr(regenerate.two, "_load", load)
    regenerate.regenerate_origin(source)
    dataset = load_dataset(source / "development.npz")
    assert len(calls) == 3
    assert len(dataset.train_idx) == 480
    assert len(dataset.val_idx) == 120
    assert set(dataset.train_idx).isdisjoint(dataset.val_idx)
    assert set(dataset.train_idx) | set(dataset.val_idx) == set(range(600))
    np.testing.assert_array_equal(dataset.t_obs, np.full(600, 20.))


def test_origin_rejects_changed_recipe(tmp_path):
    source = tmp_path / "origin"
    source.mkdir()
    (source / "recipe.json").write_text("{}")
    with pytest.raises(ValueError, match="recipe differs"):
        regenerate.regenerate_origin(source)


def test_run_one_freezes_before_generating_test(tmp_path, monkeypatch):
    calls = []
    for name in ("initialize", "prepare", "fit", "freeze", "generate_test", "evaluate"):
        monkeypatch.setattr(regenerate.one, name, lambda *args, step=name: calls.append(step))
    regenerate.run_one(tmp_path / "one")
    assert calls.count("prepare") == 3
    assert calls.count("fit") == 9
    assert calls.count("generate_test") == 9
    assert calls.index("freeze") > max(i for i, step in enumerate(calls) if step == "fit")
    assert calls.index("freeze") < min(i for i, step in enumerate(calls) if step == "generate_test")


def test_two_initializes_from_regenerated_origin(tmp_path, monkeypatch):
    seen = []
    original = regenerate.initial.ROOT
    monkeypatch.setattr(
        regenerate.two, "initialize",
        lambda path: seen.append((path, regenerate.initial.ROOT)),
    )
    regenerate.run_two_stage(tmp_path, "init")
    assert seen == [(tmp_path / "study", tmp_path / "origin")]
    assert regenerate.initial.ROOT == original
