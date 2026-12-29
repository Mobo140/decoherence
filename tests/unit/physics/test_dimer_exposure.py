import numpy as np
import pytest

from src.physics.dimer_exposure import integral_at, invert_exposure


def test_exact_integration_and_boundary_censoring():
    grid = np.array([0., 1., 3.])
    factors = np.array([1., 3., 1.])
    area = np.array([0., 2., 6.])
    np.testing.assert_allclose(integral_at([0, .5, 1, 2, 3], grid, factors, area),
                               [0, .75, 2, 4.5, 6], atol=1e-14)
    for t in (0., .5, 1., 2., 3.):
        value = integral_at(t, grid, factors, area)
        recovered, censored = invert_exposure(value, grid, factors, area)
        assert recovered == pytest.approx(t)
        assert not censored
    assert invert_exposure(6.01, grid, factors, area) == (3., True)


@pytest.mark.parametrize('bad', [-1, np.nan, np.inf])
def test_reject_invalid_target(bad):
    with pytest.raises(ValueError):
        invert_exposure(bad, [0, 1], [1, 1], [0, 1])


@pytest.mark.parametrize('bad', [-.01, 1.01, np.nan, np.inf])
def test_reject_extrapolation_and_nonfinite_time(bad):
    with pytest.raises(ValueError):
        integral_at(bad, [0, 1], [1, 1], [0, 1])


def test_invalid_path_rejected():
    with pytest.raises(ValueError):
        invert_exposure(.5, [0, 1], [1, 1], [0, 2])
    with pytest.raises(ValueError):
        integral_at(.5, [0, 1], [1, 0], [0, .5])
