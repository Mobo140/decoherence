"""Regression guards for the Kondo finite-shot sweep entry point."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.kondo_shot_sweep import _seeds, _shots
from scripts.run_kondo_ml_baseline import recipe_with_shots


ROOT = Path(__file__).resolve().parents[2]


def test_recipe_with_shots_changes_only_finite_shot_budget():
    recipe = recipe_with_shots(
        ROOT / "static/recipes/kondo_xxz_ml_local.json", n_shots=100)
    params = recipe.observe[0].param_dict()
    assert params["settings"] == "local"
    assert params["n_shots"] == 100


@pytest.mark.parametrize(
    ("parser", "text", "expected"),
    [(_seeds, "1,2,3", [1, 2, 3]), (_shots, "100,1000", [100, 1000])],
)
def test_sweep_list_parsers(parser, text, expected):
    assert parser(text) == expected


@pytest.mark.parametrize("text", ["", "0", "-1", "bad"])
def test_shot_parser_rejects_invalid_budgets(text):
    with pytest.raises(Exception):
        _shots(text)
