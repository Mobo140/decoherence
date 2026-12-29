"""Kondo-Davies diagnostics scale with a common intensity as expected."""
import pytest

from src.blocks import system
from src.physics import kondo_diagnostics


def test_diagnostics_scale_common_intensity_and_report_the_secular_margin():
    two = system.two_qubit(0.8, "XXZ")
    base = kondo_diagnostics.diagnose(
        two.H, two.spin_ops, two.positions, rho_J=0.1, kT=0.2,
        k_F=1.0, dim=2)
    scaled = kondo_diagnostics.diagnose(
        two.H, two.spin_ops, two.positions, rho_J=0.1, kT=0.2,
        k_F=1.0, dim=2, gamma_max=4.0)
    assert scaled.rho_j_effective == pytest.approx(2.0 * base.rho_j_effective)
    assert scaled.max_decoherence_rate == pytest.approx(
        4.0 * base.max_decoherence_rate)
    assert scaled.secular_ratio == pytest.approx(4.0 * base.secular_ratio)
    assert base.min_nonzero_gap > 0.0
    assert base.weak_coupling_ok


def test_diagnostics_reject_nonpositive_intensity_bound():
    two = system.two_qubit(0.8, "XXZ")
    with pytest.raises(ValueError, match="gamma_max"):
        kondo_diagnostics.diagnose(
            two.H, two.spin_ops, two.positions, rho_J=0.1, kT=0.2,
            k_F=1.0, dim=2, gamma_max=0.0)
