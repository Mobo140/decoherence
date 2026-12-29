"""Validation-only selection for predeclared arms and independent repeats."""
from __future__ import annotations

import numpy as np


def select_validation(rows, arms, seeds, metric="mae"):
    """Require exactly one finite score per arm/repeat and minimize its mean."""
    expected = {(seed, arm) for seed in seeds for arm in arms}
    pairs = [(r["seed"], r["arm"]) for r in rows]
    if not expected or len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("Need exactly one validation score per predeclared arm and seed.")
    means = {arm: float(np.mean([r[metric] for r in rows if r["arm"] == arm])) for arm in arms}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Validation scores must be finite.")
    return dict(selected=min(means, key=means.get), metric=metric, validation_means=means)
