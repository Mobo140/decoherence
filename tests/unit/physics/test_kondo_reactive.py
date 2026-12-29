"""Flat-band collective Lamb shift and 2D RKKY convention."""
import numpy as np
import pytest

from src.blocks import system
from src.physics import kondo_bath


def test_collective_lamb_shift_is_hermitian_traceless_and_matches_single_spin():
    one = system.single_qubit(1.0)
    shift = kondo_bath.collective_lamb_shift(
        one.H, one.spin_ops, one.positions, rho_J=0.1, kT=0.2, k_F=1.0,
        dim=2, bandwidth=10.0)
    assert (shift - shift.dag()).norm() < 1e-12
    assert abs(shift.tr()) < 1e-12
    surf = kondo_bath.level_shifts(
        one.H, one.spin_ops, rho_J=0.1, kT=0.2, bandwidth=10.0)
    np.testing.assert_allclose(np.linalg.eigvalsh(shift.full()),
                               np.sort((surf - surf.mean()) / 2.0))


def test_rkky_2d_is_finite_with_contact_regularisation_and_oscillates():
    at_zero = kondo_bath.rkky_2d_range(0.0, 0.1)
    away = kondo_bath.rkky_2d_range(2.0, 0.1)
    assert np.isfinite(at_zero) and at_zero != away


def test_reactive_two_qubit_system_differs_from_bare_system():
    bare = system.two_qubit(0.8, "XXZ")
    reactive = system.two_qubit_kondo_reactive(
        0.8, "XXZ", rho_J=0.1, kT=0.2, k_F=1.0, spacing=1.0,
        bandwidth=10.0)
    assert (reactive.H - bare.H).norm() > 0.0
    np.testing.assert_array_equal(reactive.positions, bare.positions)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_rkky_range_needs_positive_short_distance_cutoff(bad):
    with pytest.raises(ValueError, match="short_distance_cutoff"):
        kondo_bath.rkky_2d_range(1.0, bad)
