"""Invertible remaining-time transformations, independent of model architecture."""
from __future__ import annotations

import dataclasses
import numpy as np


@dataclasses.dataclass(frozen=True)
class TargetTransform:
    """Identity or log1p; inverse returns a nonnegative remaining time."""

    name: str = "identity"

    def __post_init__(self):
        if self.name not in ("identity", "log1p"):
            raise ValueError(f"Unknown target transformation: {self.name}")

    def forward(self, values):
        values = np.asarray(values)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Remaining-time labels must be finite and nonnegative.")
        return values if self.name == "identity" else np.log1p(values)

    def inverse(self, values):
        if self.name == "identity":
            return np.maximum(values, 0.)
        # Avoid overflow for invalid far-extrapolated neural outputs.
        values = np.clip(values, 0., np.log(np.finfo(np.float64).max)-1.)
        return np.expm1(values)
