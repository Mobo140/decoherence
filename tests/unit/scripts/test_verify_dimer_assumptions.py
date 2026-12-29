import numpy as np
import pytest

from scripts.verify_dimer_assumptions import (check_rows, features_from_counts, loss_arrays,
                                              match_effect, paired_effect, score)


def sample_row():
    n = 2
    counts = np.full((n,3,20,9,4),250,dtype=np.uint16)
    truth = np.full((n,3),60.)
    flags = np.ones((n,3),bool)
    empty = np.zeros((n,3),bool)
    data = {'case_id':np.arange(n), 'parameters':np.tile([.8,0.,1.,.1,1.],(n,1)),
            'counts':counts, 'window':features_from_counts(counts), 'continuous':truth,
            'continuous_defined':flags, 'continuous_censored':empty.copy(), 'continuous_undefined':empty.copy(),
            'continuous_early':empty.copy(), 'grid':truth.copy(), 'grid_censored':empty.copy(), 'grid_early':empty.copy(),
            'low_initial_coherence':empty.copy(), 'initial_coherence':np.ones((n,3)),
            'threshold_exposure':truth.copy(), 'fit_success':flags, 'fit_fallback':empty.copy(),
            'fit_status':np.full((n,3),'converged'), 'fit_raw':np.full((n,3),50.),
            'fit_J':np.full((n,3),.8), 'fit_k':np.full((n,3),.5),
            'fit_objective':np.ones((n,3)), 'fit_signal_strength':np.ones((n,3)),
            'fit_seconds':np.ones((n,3)), 'fit_iterations':np.ones((n,3),int),
            'fit_retries':np.zeros((n,3),int), 'window_fit':np.full((n,3),50.),
            'window_fit_raw':np.full((n,3),50.), 'physics_large':np.full((n,3),55.),
            'median_large':np.full((n,3),70.), 'large3200':np.full((n,3,3),60.),
            'control480':np.full((n,3,3),60.)}
    settings = {'large3200':{'median':70.,'cap':200.}, 'control480':{'median':60.,'cap':180.}}
    return data,settings


def test_raw_counts_and_feature_order_tampering():
    data,settings = sample_row()
    assert np.array_equal(check_rows(data,2,settings),[True,True])
    data['window'][0,0,0,0] = .2
    with pytest.raises(ValueError,match='features differ'):
        check_rows(data,2,settings)


def test_masks_censor_and_fit_timing_feasibility():
    data,settings = sample_row()
    data['continuous_censored'][0,2] = True
    data['continuous'][0,2] = 800.
    data['threshold_exposure'][0,2] = np.nan
    assert np.array_equal(check_rows(data,2,settings),[False,True])
    data['fit_seconds'][1,0] = -1
    with pytest.raises(ValueError,match='timing'):
        check_rows(data,2,settings)


def test_signed_bias_and_individual_loss_vs_ensemble():
    data,_ = sample_row()
    data['large3200'][:] = [40.,60.,80.]
    losses = loss_arrays(data,np.ones(2,bool))
    assert losses['large3200_mean_individual_loss'][0,0] == pytest.approx(40/3)
    assert losses['large3200_prediction_ensemble'][0,0] == 0
    assert score(np.array([2.,3.]),np.array([3.,1.]))['bias'] == -.5


def test_bootstrap_seed_and_empty_cohort():
    values = [np.array([1.,2.,3.]),np.array([-2.,1.])]
    result = paired_effect(values)
    rng = np.random.default_rng(152739)
    draws = np.zeros(5000)
    for x in values:
        draws += x[rng.integers(0,len(x),size=(5000,len(x)))].mean(axis=1)
    draws /= 2
    np.testing.assert_allclose(result['interval'],np.quantile(draws,[.025,.975]),atol=1e-14)
    match_effect(result,{'estimate':result['estimate'],'percentile_95':result['interval']},'x')
    assert paired_effect([np.array([])])['estimate'] is None
