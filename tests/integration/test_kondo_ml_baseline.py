"""Regression guards for the long-horizon Kondo ML baseline."""
from __future__ import annotations

import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_kondo_baselines_fit_transformer_bound_from_training_labels():
    for path in (
        ROOT / "scripts" / "run_kondo_ml_baseline.py",
        ROOT / "scripts" / "kondo_observation_comparison.py",
    ):
        source = path.read_text(encoding="utf-8")
        assert "t_max=float(dataset.t_decoh_abs[dataset.train_idx].max())" in source
