import sys

import numpy as np
import pytest

from scripts import check_coherence_floor as check
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time


def test_modes_complex_scaling_zero_and_upper_bound():
    rates = dimer_rates(.8, .1, .2, .5)
    report = check.upper_bound_checks(rates)
    assert report['checks'] == 35
    assert report['max_observed_error_over_bound'] <= 1
    assert report['max_scale_invariance_error'] < 1e-8
    assert report['max_root_normalization_error'] < 1e-12
    assert len(report['nearby_estimate_checks']) == 10
    assert all(x['absolute_threshold_difference'] <= x['upper_bound']+1e-9
               for x in report['nearby_estimate_checks'])
    assert report['zero_estimate'] == pytest.approx((1/rates.rank2 + 1/rates.singlet_triplet)/2)
    assert all(report['rate_bounds'][0]-1e-9 <= row['threshold'] <= report['rate_bounds'][1]+1e-9
               for row in report['examples'])
    z = np.array([0, 0, 0, 1+2j, 0, -1-2j])
    assert check.root_or_midpoint(check.coords(z), rates) == pytest.approx(1/rates.rank2)
    z[5] = z[3]
    assert check.root_or_midpoint(check.coords(z), rates) == pytest.approx(1/rates.rank1)


def test_explicit_inverse_including_nuisance_and_norm_bound():
    rates = dimer_rates(.8, .1, .2, .5)
    report = check.inverse_checks(rates)
    for name in check.DESIGNS:
        entry = report[name]
        A = build_measurement_map(rates, protocol_cells(name, .5)).matrix.reshape(-1, 15)
        L = np.eye(15)[:12] @ np.linalg.pinv(A)
        np.testing.assert_allclose(L@A, np.eye(15)[:12], atol=1e-12, rtol=0)
        assert entry['rank_L'] == 12
        assert entry['L_2_to_star_upper'] == pytest.approx(2*np.sqrt(6)*np.linalg.norm(L, ord=2))


def test_two_point_commuting_states_derivatives_and_hellinger_bounds():
    rates = dimer_rates(.8, .1, .2, .5)
    report = check.lower_bound_checks(rates)
    assert len(report['cases']) == len(check.BUDGETS)*len(check.KAPPAS)
    assert report['minimum_sampled_derivative'] >= report['derivative_lower_constant']
    assert report['max_implicit_derivative_finite_difference_error'] < 1e-5
    row = next(x for x in report['cases'] if x['B'] == 63000 and x['kappa'] == .01)
    assert row['min_eigenvalue'] >= 1/16
    assert row['simultaneous_diagonalization_error'] < 1e-14
    assert row['root_separation'] >= row['root_separation_lower']
    assert row['HB_squared'] <= row['HB_squared_upper'] + 1e-12
    assert row['TV_upper_via_affinity'] <= row['HB'] <= .5+1e-12
    assert row['mae_lower'] == pytest.approx(report['derivative_lower_constant']*row['h']/2)
    assert row['mae_lower_sharper'] >= row['mae_lower']
    assert row['mae_lower_sharper'] == pytest.approx(row['root_separation']/2*(1-row['TV_upper_via_affinity']))
    rho = check.family_state(.01, row['p_plus'])
    assert check.star(coherence_coordinates(rho)) == pytest.approx(.01)
    assert float(threshold_time(coherence_coordinates(rho), rates)) == pytest.approx(row['T_plus'], abs=1e-8)


def test_endpoint_lower_bound_approaches_half_width():
    rates = dimer_rates(.8, .1, .2, .5)
    report = check.lower_bound_checks(rates)
    row = next(x for x in report['cases'] if x['B'] == 1 and x['kappa'] == 1e-5)
    endpoint = row['endpoints']
    assert endpoint['HB'] <= endpoint['HB_upper']
    assert endpoint['mae_lower'] / (endpoint['threshold_width']/2) > .9999
    assert endpoint['T0'] == pytest.approx(1/rates.rank2)
    assert endpoint['T1'] == pytest.approx(1/rates.singlet_triplet)


def test_zero_estimate_and_exclusive_output(tmp_path, monkeypatch):
    rates = dimer_rates(.4, .1, .2, 0.)
    assert check.root_or_midpoint(np.zeros(12), rates) == pytest.approx((1/rates.rank2+1/rates.singlet_triplet)/2)
    output = tmp_path/'existing.json'
    output.write_text('keep')
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', str(output)])
    with pytest.raises(SystemExit):
        check.main()
    assert output.read_text() == 'keep'
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', 'experiments/results/blocked.json'])
    with pytest.raises(SystemExit):
        check.main()
