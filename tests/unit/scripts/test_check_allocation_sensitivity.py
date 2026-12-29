import numpy as np
import pytest

from scripts.check_allocation_sensitivity import analyze, collect_strata, group_statistics


def test_paired_statistics_ties_relative_loss_and_allocations():
    n, budget = 3, 6300
    plans = np.full((n,2,7),900)
    record = {'truth': np.array([10., 20., 40.]),
              'adaptive': np.array([11., 18., 45.]), 'prior': np.array([12., 22., 35.]),
              'plans': plans, 'status': np.full((n,2),'optimized'), 'fallback': np.zeros((n,2),bool)}
    value = group_statistics([record],budget)
    assert value['n'] == 3
    assert value['adaptive']['mae'] == pytest.approx(8/3)
    assert value['adaptive']['mean_relative_absolute_error'] == pytest.approx((.1+.1+.125)/3)
    assert value['raw_state_wins'] == {'adaptive':1,'prior':0,'ties':2,'adaptive_win_rate':1/3}
    assert value['allocation_shares']['XY']['adaptive']['median'] == pytest.approx(1/7)
    assert value['paired_bootstrap']['mae_delta']['estimate'] == pytest.approx(-1/3)


def make_rows():
    rows = {}
    for seed in (152711,152712,152713):
        strata = np.array([(j,k) for j in range(3) for k in range(3)])
        truth = np.full(9,100.)
        data = {'strata': strata, 'state_index': np.zeros(9,int), 'truth': truth}
        for budget in (63000,6300):
            plans = np.empty((9,3,7),int)
            plans[:] = budget//7
            prediction = np.column_stack((truth + np.where(strata[:,1] == 2, 1., 3.),
                                          truth + 2, truth + 2))
            data[f'plans_seven_b{budget}'] = plans
            data[f'prediction_seven_b{budget}'] = prediction
            data[f'allocation_status_seven_b{budget}'] = np.full((9,3),'optimized')
            data[f'forecast_fallback_seven_b{budget}'] = np.zeros((9,3),bool)
        rows[seed] = data
    return rows


def test_k_group_contributions_and_per_seed_results():
    manifest = {'phase':'final', 'seeds':[152711,152712,152713], 'n_per_stratum':1, 'k':[0., .5, 1.], 'policies':['adaptive','prior','uniform'],
                'designs':['seven','nine'], 'J':[.4,.8,1.2]}
    result = analyze(manifest,make_rows())['budgets']['63000']
    assert result['groups']['k=1']['all_seeds']['n'] == 9
    assert result['groups']['k<1']['all_seeds']['n'] == 18
    assert result['groups']['all']['by_seed']['152711']['n'] == 9
    assert result['overall_signed_improvement_per_case'] == pytest.approx(-1/3)
    assert result['contributions']['k=1']['signed_improvement_per_overall_case'] == pytest.approx(1/3)
    assert result['contributions']['k<1']['signed_improvement_per_overall_case'] == pytest.approx(-2/3)
    assert sum(result['contributions'][g]['signed_improvement_per_overall_case'] for g in ('k=0','k=0.5','k=1')) == pytest.approx(-1/3)


def test_missing_or_unordered_rows_fail():
    rows = make_rows()
    rows[152711]['state_index'][0] = 4
    with pytest.raises(ValueError,match='missing or reordered'):
        collect_strata(rows,63000,1,[152711,152712,152713])
    bad = {'truth': np.array([0.]), 'adaptive': np.array([1.]), 'prior': np.array([1.])}
    with pytest.raises(ValueError,match='invalid truth'):
        group_statistics([bad],6300)


def test_k_one_lifetime_does_not_depend_on_J():
    from src.physics.dimer_modes import dimer_rates, threshold_time
    coords = np.array([.1, -.2, .3, -.07, .04, .09, .04, .03, -.06, .02, -.08, .01])
    rates = [dimer_rates(j, .1, .2, 1.) for j in (.4, .8, 1.2)]
    assert all(r.d == 0 and r.u == 0 for r in rates)
    times = [float(threshold_time(coords, r)) for r in rates]
    np.testing.assert_allclose(times, times[0], rtol=0, atol=1e-12)


def test_manifest_order_is_checked():
    manifest = {'phase':'final', 'seeds':[152711,152712,152713], 'n_per_stratum':1,
                'k':[1.,.5,0.], 'policies':['adaptive','prior','uniform'],
                'designs':['seven','nine'], 'J':[.4,.8,1.2]}
    with pytest.raises(ValueError, match='ordering'):
        analyze(manifest, make_rows())
