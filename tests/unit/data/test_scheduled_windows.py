import numpy as np
import pytest

from src.data.scheduled_windows import ObservationSchedule


def test_fixed_windows_use_only_their_own_past():
    grid = np.arange(30.)
    measured = np.stack([grid, -grid], axis=1)
    schedule = ObservationSchedule((5., 10.), 4)
    windows, times = schedule.extract(grid, measured)
    np.testing.assert_array_equal(times, [5., 10.])
    np.testing.assert_array_equal(windows[:, :, 0], [[1, 2, 3, 4], [6, 7, 8, 9]])
    measured[10:] = np.nan
    repeated, _ = schedule.extract(grid, measured)
    np.testing.assert_array_equal(windows, repeated)


def test_a_previous_window_does_not_depend_on_later_scheduled_measurements():
    grid = np.arange(25.)
    x = grid[:, None].copy()
    schedule = ObservationSchedule((5., 15.), 4)
    original, _ = schedule.extract(grid, x)
    x[5:] += 1000
    changed, _ = schedule.extract(grid, x)
    np.testing.assert_array_equal(original[0], changed[0])
    assert not np.array_equal(original[1], changed[1])


@pytest.mark.parametrize('times,length', [((5., 5.), 2), ((10., 5.), 2),
    ((np.nan,), 2), ((), 2), ((5.,), 0), ((5.,), 1.5), ((5.,), True)])
def test_invalid_schedule_is_rejected(times, length):
    with pytest.raises(ValueError):
        ObservationSchedule(times, length)


@pytest.mark.parametrize('time', [2., 4.5, 50.])
def test_unavailable_windows_are_not_silently_removed(time):
    with pytest.raises(ValueError):
        ObservationSchedule((time,), 4).extract(np.arange(20.), np.ones((20, 2)))
