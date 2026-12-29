"""Separate prospective remaining-time errors from retrospective event strata."""
import numpy as np


def assess_schedule(predicted_remaining, crossing_times, censored, observation_times, end_times):
    """Score uncensored (T-t)+ and censored lower-bound violations separately.

    end_times is the simulation horizon, not an imputed crossing. A censored
    crossing placeholder is ignored. Censoring does not remove any input row.
    """
    predicted, crossing, obs, end = [np.asarray(x, dtype=float) for x in
                                    (predicted_remaining, crossing_times, observation_times, end_times)]
    censored = np.asarray(censored, dtype=bool)
    if (predicted.ndim != 1 or not len(predicted)
            or any(x.shape != predicted.shape for x in (crossing, obs, end, censored))):
        raise ValueError('Schedule assessment requires equal nonempty vectors.')
    if (not all(np.isfinite(x).all() for x in (predicted, obs, end))
            or np.any(predicted < 0) or np.any(end < obs)
            or not np.isfinite(crossing[~censored]).all()
            or np.any(crossing[~censored] < 0)
            or np.any(crossing[~censored] > end[~censored])):
        raise ValueError('Predictions, uncensored events and observation bounds must be valid.')
    known = ~censored
    pre = known & (crossing > obs)
    post = known & ~pre
    truth = np.maximum(crossing - obs, 0.)
    error = predicted - truth

    def mean(values, mask):
        return float(np.mean(values[mask])) if mask.any() else None

    return dict(n_rows=len(predicted), n_uncensored=int(known.sum()),
        n_pre_event=int(pre.sum()), n_post_event=int(post.sum()), n_censored=int(censored.sum()),
        remaining_mae=mean(np.abs(error), known), remaining_bias=mean(error, known),
        remaining_cost3=mean(3*np.maximum(error, 0)+np.maximum(-error, 0), known),
        pre_event_mae=mean(np.abs(error), pre), post_event_mae=mean(np.abs(error), post),
        absolute_event_mae=mean(np.abs(predicted+obs-crossing), known),
        censored_bound_shortfall=mean(np.maximum(end-obs-predicted, 0.), censored))
