"""End-to-end smoke check for the K3 Redfield/Davies comparison."""
from __future__ import annotations

from scripts import kondo_redfield_compare


def test_k3_comparison_reports_physicality_diagnostics():
    rows = kondo_redfield_compare.sweep(
        points=1, seeds=[7], t_max=8.0, dt=1.0)
    assert len(rows) == 2
    assert {row["interaction"] for row in rows} == {"TFIM", "XXZ"}
    assert all(row["max_trace_error"] < 1e-10 for row in rows)
    assert all(row["max_hermiticity_error"] < 1e-10 for row in rows)
    assert all("min_redfield_eigenvalue" in row for row in rows)
