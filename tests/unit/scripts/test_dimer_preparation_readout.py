import numpy as np
import pytest

from scripts import dimer_preparation_readout as study


@pytest.mark.parametrize('k',[0.,.5,1.])
def test_exact_threshold_and_noiseless_recovery(k):
    vectors = study.pure_vectors(9,0,0,3)
    rates = study.dimer_rates(.8,.1,.2,k)
    maps = study.design_maps(rates)
    reference = study.truth_times(study.states(vectors,0.),rates)
    for e in study.LEVELS:
        rho = study.states(vectors,e)
        truth = study.truth_times(rho,rates)
        np.testing.assert_allclose(truth,reference,atol=1e-8,rtol=0)
        errors = study.noiseless_check(rho,truth,e,rates,maps)
        for name in ('three_known','four','seven','nine','epsilon'):
            assert np.max(errors[name]) < 1e-7
        if e == 0:
            assert np.max(errors['three_pure']) < 1e-7
        else:
            assert np.isnan(errors['three_pure']).all()


def test_failed_root_uses_training_median():
    rates = study.dimer_rates(.8,.1,.2,.5)
    values, flags = study.estimate_times(np.zeros((2,12)),rates,123.)
    assert np.array_equal(values,[123.,123.])
    assert flags.all()


def fake_rows():
    strata = np.array([(j,k) for j in range(3) for k in range(3)])
    n = len(strata)
    y = np.tile([100.,100.,100.],(n,1))
    data = {'strata':strata,'truth':y}
    for budget in study.BUDGETS:
        for name in study.METHODS:
            offset = {'three_pure':4.,'three_known':1.,'four':2.,'seven':3.,'nine':2.5}[name]
            data[f'prediction_b{budget}_{name}'] = y+offset
            data[f'fallback_b{budget}_{name}'] = np.zeros_like(y,dtype=bool)
        data[f'epsilon_raw_b{budget}'] = np.tile([-.1,.1,.7],(n,1))
        data[f'epsilon_hat_b{budget}'] = np.tile([0.,.1,.5],(n,1))
    return {123:data}


def test_paired_primary_interaction_and_clipping_statistics():
    result = study.summarize(fake_rows())
    level = result['budgets']['63000']['levels']['0.1']
    assert level['paired']['four_minus_three_pure']['estimate'] == pytest.approx(-2.)
    assert level['paired']['four_minus_three_known']['estimate'] == pytest.approx(1.)
    assert result['budgets']['63000']['interaction_0.1_minus_0']['four_minus_three_pure']['estimate'] == pytest.approx(0.)
    assert result['budgets']['63000']['levels']['0.0']['epsilon']['raw_below_zero'] == 9
    assert result['budgets']['63000']['levels']['0.3']['epsilon']['raw_above_half'] == 9


def test_seed_independence_and_output_protection(tmp_path):
    a = study.pure_vectors(152790,0,0,4,training=True)
    b = study.pure_vectors(152791,0,0,4)
    assert not np.array_equal(a,b)
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.)
    study.safe_out(tmp_path/'new')
    with pytest.raises(FileExistsError):
        study.safe_out(tmp_path/'new')
    with pytest.raises(ValueError,match='legacy results'):
        study.safe_out(study.ROOT/'experiments/results/kondo_initial_size_20261213/new')
