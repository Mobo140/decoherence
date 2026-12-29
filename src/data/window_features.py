"""Deterministic features computed strictly within each observation window.

No fitting, labels, trajectory context or samples outside the supplied window
are used. Every output at step t depends only on input steps 0..t, including
at the left boundary. Normalisation remains the predictor's train-only job.
"""
from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np

from src.data.dataset import Dataset

VARIANTS = ("raw", "differences", "statistics")


@dataclasses.dataclass(frozen=True)
class WindowFeatures:
    """Append lag differences or trailing mean/std/slope to raw channels.

    Differences use fixed lags 1, 2, 4 and are zero until that lag exists;
    validity indicators distinguish padding from a measured zero difference.
    Statistics use trailing windows 3, 5, 10, shortened at the left boundary.
    Standard deviation is population std; slope is per unit physical time.
    A singleton prefix has zero std and slope. No extra measurements are needed.
    """

    variant: Literal["raw", "differences", "statistics"] = "raw"
    dt: float = 1.0

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown window feature variant: {self.variant!r}")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive.")

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Transform (..., time, channels), supporting one window or a batch."""
        x = np.asarray(windows, dtype=np.float64)
        if x.ndim not in (2, 3) or min(x.shape) < 1:
            raise ValueError("Expected a nonempty 2-D window or 3-D batch.")
        if not np.isfinite(x).all():
            raise ValueError("Observation windows must be finite.")
        parts = [x]
        length = x.shape[-2]
        if self.variant == "differences":
            for lag in (1, 2, 4):
                diff = np.zeros_like(x)
                diff[..., lag:, :] = x[..., lag:, :] - x[..., :-lag, :]
                parts.append(diff)
            for lag in (1, 2, 4):
                valid = np.zeros((*x.shape[:-1], 1))
                valid[..., lag:, :] = 1.0
                parts.append(valid)
        elif self.variant == "statistics":
            for width in (3, 5, 10):
                means, stds, slopes = [], [], []
                for end in range(1, length + 1):
                    block = x[..., max(0, end - width):end, :]
                    mean = block.mean(axis=-2)
                    centred = block - mean[..., None, :]
                    t = np.arange(block.shape[-2], dtype=float) * self.dt
                    t -= t.mean()
                    denom = float(t @ t)
                    slope = ((centred * t[:, None]).sum(axis=-2) / denom
                             if denom else np.zeros_like(mean))
                    means.append(mean)
                    stds.append(np.sqrt(np.mean(centred ** 2, axis=-2)))
                    slopes.append(slope)
                parts.extend(np.stack(values, axis=-2)
                             for values in (means, stds, slopes))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def names(self, raw_names: list[str]) -> list[str]:
        """Return channel names in precisely the transform's output order."""
        names = list(raw_names)
        if self.variant == "differences":
            names += [f"diff{lag}__{name}" for lag in (1, 2, 4)
                      for name in raw_names]
            names += [f"diff{lag}__valid" for lag in (1, 2, 4)]
        elif self.variant == "statistics":
            names += [f"trailing{width}_{stat}__{name}"
                      for width in (3, 5, 10)
                      for stat in ("mean", "std", "slope") for name in raw_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("Feature names must be nonempty and unique.")
        return names

    def dataset(self, dataset: Dataset) -> Dataset:
        """Return transformed inputs; preserve labels, splits and provenance."""
        if "window_features" in dataset.metadata:
            raise ValueError("Window features have already been applied.")
        return dataclasses.replace(
            dataset, sequences=self.transform(dataset.sequences),
            feature_names=self.names(dataset.feature_names),
            metadata={**dataset.metadata, "window_features": dataclasses.asdict(self)})
