"""Observation windows selected by a public schedule, without target access."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationSchedule:
    """Known observation times; each window excludes its prediction time."""

    times: tuple[float, ...]
    window_length: int

    def __post_init__(self):
        times = np.asarray(self.times, dtype=float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(np.diff(times) <= 0)):
            raise ValueError('Schedule times must be finite, increasing and nonnegative.')
        if (isinstance(self.window_length, bool)
                or int(self.window_length) != self.window_length or self.window_length < 1):
            raise ValueError('Window length must be a positive integer.')

    def extract(self, time_grid, observations):
        """Return windows and their times; reject unavailable scheduled points.

        Labels, censoring and bath parameters are deliberately not arguments.
        The final sample at t_obs is not included, matching the training API.
        """
        grid = np.asarray(time_grid, dtype=float)
        values = np.asarray(observations)
        if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
                or np.any(np.diff(grid) <= 0)):
            raise ValueError('Observation grid must be finite and strictly increasing.')
        if values.ndim != 2 or len(values) != len(grid):
            raise ValueError('Observations must have shape (time, channels).')
        ends = []
        for time in self.times:
            nearest = int(np.argmin(np.abs(grid - time)))
            if not np.isclose(grid[nearest], time, rtol=0., atol=1e-8):
                raise ValueError(f'Scheduled time {time} is absent from the grid.')
            if nearest < self.window_length:
                raise ValueError(f'No complete window before scheduled time {time}.')
            ends.append(nearest)
        windows = np.stack([values[i-self.window_length:i] for i in ends])
        if not np.isfinite(windows).all():
            raise ValueError('Scheduled measurement windows must be finite.')
        return windows.astype(np.float32), grid[ends].copy()
