"""notebooks/pipeline.ipynb runs from top to bottom without Jupyter."""
from __future__ import annotations

import json
import pathlib
import re

import matplotlib
import pytest
import torch

from tests import support

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (after selecting the backend)
import pandas as pd  # noqa: E402
from src.evaluation import stats  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "pipeline.ipynb"
STAGES = 10


def _cells(kind: str) -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == kind]


def test_notebook_has_one_markdown_cell_per_stage_in_order():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    stages = [int(m.group(1)) for text in _cells("markdown")
              for m in re.finditer(r"^## (\d+)\. ", text, re.MULTILINE)]
    assert stages == list(range(STAGES))


def test_planned_observation_models_are_text_only():
    text = "\n".join(_cells("markdown"))
    for planned in ('"shots"', '"sequential"', '"local"'):
        assert planned in text
    assert not any(
        planned in source for source in _cells("code")
        for planned in ("shots", "sequential", "local"))


@pytest.mark.slow
def test_code_cells_run_in_order_and_write_nothing(monkeypatch, tmp_path, capsys):
    # A fresh checkout contains no archived CSV files.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    threads = torch.get_num_threads()
    before = support.snapshot_protected_dirs()
    namespace = {"__name__": "pipeline_notebook",
                 "display": lambda *args, **kwargs: None}
    try:
        for number, source in enumerate(_cells("code")):
            lines = [line for line in source.splitlines()
                     if not line.lstrip().startswith(("%", "!"))]
            exec(compile("\n".join(lines), f"<cell {number}>", "exec"),
                 namespace)
    finally:
        plt.close("all")
        torch.set_num_threads(threads)
    assert support.snapshot_protected_dirs() == before
    # Stage 8 ends with a table of two seeds, two arms and two conditions.
    assert len(namespace["table"]) == 8
    output = capsys.readouterr().out
    for study in ("r13_independent_test", "r22_ar1_noise_training", "r25_esd_data_scaling"):
        assert study in output


def test_historical_cells_skip_missing_files_and_show_commands(tmp_path, capsys):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"ROOT": tmp_path, "pd": pd, "stats": stats, "display": lambda _: None}
    for index in (31, 32, 34, 36):
        exec("".join(notebook["cells"][index]["source"]), namespace)
    output = capsys.readouterr().out
    for module in ("experiments.paper1.r13_independent_test",
                   "experiments.paper1.r22_ar1_noise_training",
                   "experiments.paper2.r25_esd_data_scaling"):
        assert f"python -m {module}" in output


def test_historical_cells_read_available_data(tmp_path):
    folder = tmp_path / "experiments" / "results"
    folder.mkdir(parents=True)
    pd.DataFrame([
        {"scenario": scenario, "variant": arm, "seed": seed, "r2": 0.1 * seed}
        for scenario in "BC" for arm in ("lstm_only", "physics_lstm") for seed in (1, 2)
    ]).to_csv(folder / "r13_independent_test.csv", index=False)
    pd.DataFrame([
        {"sigma": 0.1, "phi": 0.9, "arm": "clean", "r2": 0.1 * seed}
        for seed in (1, 2)
    ]).to_csv(folder / "r22_ar1_noise_training.csv", index=False)
    pd.DataFrame([
        {"scenario": "D", "features": "base", "n_traj": 10, "r2": 0.1 * seed}
        for seed in (1, 2)
    ]).to_csv(folder / "r25_esd_data_scaling.csv", index=False)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    shown = []
    namespace = {"ROOT": tmp_path, "pd": pd, "stats": stats, "display": shown.append}
    for index in (31, 32, 34, 36):
        exec("".join(notebook["cells"][index]["source"]), namespace)
    assert len(shown) == 3
