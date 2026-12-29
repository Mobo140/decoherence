"""Unit tests for the portable numerical comparison of golden fingerprints."""
from __future__ import annotations

from scripts import golden_outputs


def test_golden_diff_accepts_only_the_documented_numerical_tolerance():
    assert not golden_outputs._diff("1.0", "1.00001")
    assert golden_outputs._diff("1.0", "1.01")


def test_golden_diff_keeps_discrete_values_exact():
    assert golden_outputs._diff("False", "True")
    assert golden_outputs._diff(["one"], ["two"])
