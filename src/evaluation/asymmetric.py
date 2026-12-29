"""Directional timing errors and decision costs in physical time units."""
from __future__ import annotations

import numpy as np

from src.evaluation import metrics


def timing_errors(actual, predicted, *, over_weight=3.0):
    """Evaluate signed error; excess means include zero for the other direction.

    Weighted cost = over_weight * E[(prediction - truth)+] + E[(truth - prediction)+].
    This is an explicitly chosen decision cost, not a physical safety guarantee.
    """
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Need equally sized, nonempty one-dimensional arrays.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Timing values must be finite.")
    if not np.isfinite(over_weight) or over_weight <= 0:
        raise ValueError("over_weight must be finite and positive.")
    error = predicted - actual
    over, under = np.maximum(error, 0), np.maximum(-error, 0)
    return dict(mae=metrics.mae(actual, predicted), r2=metrics.r2(actual, predicted),
                bias=float(error.mean()), over_rate=float(np.mean(error > 0)),
                under_rate=float(np.mean(error < 0)),
                mean_over=float(over.mean()), mean_under=float(under.mean()),
                conditional_over=float(error[error > 0].mean()) if (error > 0).any() else 0.,
                weighted_cost=float((over_weight * over + under).mean()))


def alarm_counts(actual, predicted, t_obs, *, horizon=1.0):
    """Count premature/missed alarms; empty conditional rates are null, not zero."""
    actual, predicted, t_obs = (np.asarray(x, float) for x in (actual, predicted, t_obs))
    if (actual.ndim != 1 or not len(actual) or
            actual.shape != predicted.shape or actual.shape != t_obs.shape):
        raise ValueError("Need three equally sized, nonempty vectors.")
    if not all(np.isfinite(x).all() for x in (actual, predicted, t_obs)):
        raise ValueError("Alarm times must be finite.")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive.")
    truth, alarm = actual - t_obs <= horizon, predicted - t_obs <= horizon
    positives, negatives = int(truth.sum()), int((~truth).sum())
    early, missed = int((alarm & ~truth).sum()), int((~alarm & truth).sum())
    return dict(n_positive=positives, n_negative=negatives,
                n_premature=early, n_missed=missed,
                premature_rate=early / negatives if negatives else None,
                missed_rate=missed / positives if positives else None)
