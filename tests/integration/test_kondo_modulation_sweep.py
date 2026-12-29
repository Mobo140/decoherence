"""Integration checks for the reproducible K1 distance/modulation sweep."""
from __future__ import annotations

from scripts import kondo_modulation_sweep


def test_k1_sweep_covers_matched_profiles_and_reports_diagnostics():
    rows = kondo_modulation_sweep.sweep(
        points=1, seeds=[7], profiles=list(kondo_modulation_sweep.profile_names()),
        t_max=8.0, dt=1.0)

    assert len(rows) == 2 * len(kondo_modulation_sweep.profile_names())
    assert {row["interaction"] for row in rows} == {"XXZ", "TFIM"}
    assert {row["profile"] for row in rows} == set(
        kondo_modulation_sweep.profile_names())
    assert all(row["seed"] == 7 and row["kF_d"] == 0.0 for row in rows)
    assert all(row["gamma_max"] > 0.0 for row in rows)
    assert all("secular_ratio" in row and "censored" in row for row in rows)
