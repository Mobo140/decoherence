import numpy as np
import pytest

from src.evaluation.scheduled import assess_schedule


def test_censoring_is_not_imputed_as_an_event_and_post_event_is_retained():
    result = assess_schedule([4., 2., 1.], [8., 2., np.nan], [False, False, True],
                             [5., 5., 5.], [10., 10., 10.])
    assert result['n_pre_event'] == result['n_post_event'] == result['n_censored'] == 1
    assert result['remaining_mae'] == 1.5
    assert result['pre_event_mae'] == 1.
    assert result['post_event_mae'] == 2.
    assert result['absolute_event_mae'] == 3.
    assert result['censored_bound_shortfall'] == 4.
    changed = assess_schedule([4., 2., 1.], [8., 2., 9999.], [False, False, True],
                              [5., 5., 5.], [10., 10., 10.])
    assert result == changed


def test_all_censored_has_no_exact_mae():
    result = assess_schedule([2.], [np.nan], [True], [5.], [10.])
    assert result['remaining_mae'] is None
    assert result['n_rows'] == result['n_censored'] == 1


@pytest.mark.parametrize('predicted', [[-1.], [np.nan], [np.inf]])
def test_invalid_predictions_are_not_dropped(predicted):
    with pytest.raises(ValueError):
        assess_schedule(predicted, [8.], [False], [5.], [10.])
