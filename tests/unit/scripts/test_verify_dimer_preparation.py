import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0

from scripts.verify_dimer_preparation import (independent_contrasts, mechanism,
                                               validate_rows, bootstrap)


def make_rows():
    n = 3
    truth = np.array([[10.,10.],[60.,60.],[800.,800.]])
    censored = np.zeros((n,2),bool)
    censored[2] = True
    defined = np.ones((n,2),bool)
    x = brentq(lambda value: j0(value)**2 - .5, 0., 2.)
    data = {'case_id':np.arange(n),'parameters':np.tile([.8,x,.5,.1,1.],(n,1)),
            'counts':np.full((n,2,20,9,4),250,np.uint16),'window':np.zeros((n,2,20,15),np.float32),
            'continuous':truth,'continuous_defined':defined,'continuous_censored':censored,
            'continuous_early':defined & ~censored & (truth<=20),
            'window_fit':np.full((n,2),60.),'window_fit_raw':np.full((n,2),60.),
            'fit_raw':np.full((n,2),60.),'physics_large':np.full((n,2),55.),
            'median_large':np.full((n,2),70.),'large3200':np.tile([40.,60.,80.],(n,2,1)),
            'control480':np.full((n,2,3),60.),'prep_capped':np.full((n,2),50.),
            'prep_raw':np.full((n,2),50.),'prep_threshold':np.full((n,2),50.),
            'prep_epsilon':np.full((n,2),.1)}
    for prefix,k in [('fit',.7),('prep',.55)]:
        data[f'{prefix}_success'] = np.ones((n,2),bool)
        data[f'{prefix}_fallback'] = np.zeros((n,2),bool)
        data[f'{prefix}_J'] = np.full((n,2),.8)
        data[f'{prefix}_k'] = np.full((n,2),k)
        data[f'{prefix}_status'] = np.full((n,2),'converged')
        data[f'{prefix}_seconds'] = np.ones((n,2))
        data[f'{prefix}_iterations'] = np.ones((n,2),int)
        data[f'{prefix}_retries'] = np.zeros((n,2),int)
    return data


def test_counts_labels_caps_and_failure_detection():
    data = make_rows()
    settings = {'large3200':{'median':70.,'cap':200.},'control480':{'cap':180.}}
    assert np.array_equal(validate_rows(data,3,settings),[True,True,False])
    data['window'][0,0,0,0] = .2
    with pytest.raises(ValueError,match='features differ'):
        validate_rows(data,3,settings)
    data['window'][0,0,0,0] = 0
    data['continuous'][0,1] += .1
    with pytest.raises(ValueError,match='invariance'):
        validate_rows(data,3,settings)


def test_mechanism_conditioning_and_signs():
    data = make_rows()
    report = mechanism({123:data})
    impure = report['impure']['aggregate']
    assert impure['fit_k']['equal_cohort_mean'] == pytest.approx(.2)
    assert impure['prep_k']['equal_cohort_mean'] == pytest.approx(.05)
    assert impure['epsilon']['equal_cohort_mean'] == pytest.approx(0.)
    assert impure['paired_abs_k_improvement']['equal_cohort_mean'] == pytest.approx(.15)
    assert impure['paired_abs_k_improvement']['signs']['positive'] == 3
    assert report['nominal']['aggregate']['epsilon']['equal_cohort_mean'] == pytest.approx(.1)


def test_all_paired_contrasts_match_independent_bootstrap():
    data = make_rows()
    mask = np.array([True,True,False])
    y = data['continuous'][mask]
    network = data['large3200'][mask]
    losses = {'nuisance':abs(data['prep_capped'][mask]-y),
              'pure':abs(data['window_fit'][mask]-y),
              'network_individual_mean':np.mean(abs(network-y[...,None]),axis=-1),
              'network_ensemble':abs(network.mean(axis=-1)-y)}
    paired = {}
    for i,arm in enumerate(('nominal','impure')):
        for a,b in [('nuisance','network_individual_mean'),('nuisance','pure'),
                    ('nuisance','network_ensemble'),('pure','network_individual_mean')]:
            paired[f'{arm}/{a}_minus_{b}'] = bootstrap([losses[a][:,i]-losses[b][:,i]])
    paired['impure_minus_nominal_change_in_nuisance_minus_pure'] = bootstrap([
        (losses['nuisance'][:,1]-losses['pure'][:,1])-(losses['nuisance'][:,0]-losses['pure'][:,0])])
    saved = {'coverage':{'123':{'n':3,'paired_n':2,'excluded':1}},'paired':paired}
    result = independent_contrasts({123:data},saved)
    assert result['paired']['impure/nuisance_minus_network_individual_mean']['n'] == 2
    saved['paired']['impure/nuisance_minus_pure']['estimate'] += 1
    with pytest.raises(ValueError,match='paired estimate mismatch'):
        independent_contrasts({123:data},saved)
