"""Catalog entries, their CSVs and the flags the workbench relies on."""
import pathlib
import pytest

from src.application import experiment_catalog
from src.application.experiment_catalog import (
    CATALOG,
    by_id,
    compare_summaries,
    list_csv_paths,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_catalog_has_paper_experiments():
    ids = {e.id for e in CATALOG}
    assert {"E1", "E8c", "E11"}.issubset(ids)


@pytest.fixture
def temporary_results(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_catalog, "RESULTS_DIR", tmp_path)
    (tmp_path / "e8c_cross_system.csv").write_text("scenario,r2\nD,0.42\n")
    (tmp_path / "e11a_cross_system.csv").write_text("scenario,r2\nE,0.81\n")
    (tmp_path / "e7a_transformer_cross.csv").write_text(
        "scenario,variant,r2\nD,transformer,0.9\n")
    return tmp_path


def test_e8_csv_exists_and_compare_runs(temporary_results):
    paths = list_csv_paths(by_id("E8c"))
    assert paths == [temporary_results / "e8c_cross_system.csv"]
    text = compare_summaries("E8c", "E11")
    assert "E8c" in text and "E11" in text
    assert "D 0.420" in text and "E 0.810" in text


def test_fast_flag_is_only_offered_to_scripts_that_accept_it():
    # --fast is accepted through experiments.common.parse_args or a script's
    # own parser; R11 is a separate invocation of R7 and opts out.
    for entry in CATALOG:
        if not entry.supports_fast:
            continue
        source = (ROOT / (entry.module.replace(".", "/") + ".py")).read_text()
        assert "common.parse_args(" in source or '"--fast"' in source, (
            f"{entry.id} offers --fast but {entry.module} rejects it")


def test_scripts_on_the_common_parser_offer_fast():
    for entry in CATALOG:
        source = (ROOT / (entry.module.replace(".", "/") + ".py")).read_text()
        if "common.parse_args(" in source and entry.id != "R11":
            assert entry.supports_fast, entry.id


def test_catalog_reads_synthetic_e7a_csv(temporary_results):
    path = list_csv_paths(by_id("E7"))[0]
    assert path == temporary_results / "e7a_transformer_cross.csv"
    assert experiment_catalog.read_csv_rows(path)[0]["variant"] == "transformer"
