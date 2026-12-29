import numpy as np
import pytest

from scripts.check_dimer_observability import (AXES, counterexamples, enumeration,
    five_probabilities, generator, pauli_inversion, run)


def test_dense_physical_inversion_probe_and_counterexamples():
    report = run(include_enumeration=False)
    assert len(report['cases']) == 18
    assert max(case['max_error'] for case in report['cases']) < 1e-12
    assert report['max_pauli_sign_error'] < 1e-12
    assert report['max_probe_error'] < 1e-12
    assert all(item['monotone'] for item in report['monotonic_exposure_samples'])
    assert report['conditioning'][-1]['condition'] is None
    assert report['conditioning'][0]['condition'] > report['conditioning'][1]['condition']
    cases = report['counterexamples']
    assert cases['parallel_max_probability_difference'] < 1e-12
    assert all(x < 1e-12 for x in cases['pure_two_cell_max_probability_differences'])
    assert cases['unknown_k_probability_difference'] < 1e-12
    for pair in [cases['parallel_thresholds'], cases['unknown_k_thresholds'],
                 *cases['pure_two_cell_thresholds']]:
        assert abs(pair[0]-pair[1]) > 1


def test_alias_explicitly_rejected():
    J, k = .8, .5
    h = np.pi/(4*J)
    probs = five_probabilities(np.eye(4)/4, generator(J, k), h, .5)
    with pytest.raises(ValueError, match='alias'):
        pauli_inversion(probs, J, k, h, .5)


def test_cartesian_enumeration_is_scoped_to_example():
    report = enumeration()['sizes']
    assert [report[str(i)]['best_rank'] for i in range(1, 7)] == [3, 6, 9, 12, 14, 15]
    assert all(report[str(i)]['identifiable_count'] == 0 for i in range(1, 6))
    assert report['6']['identifiable_count'] > 0


def test_same_prefix_future_witnesses_and_finite_shot_coalescence():
    from scripts.check_dimer_observability import (future_intensity_witness,
        hidden_k_intensity_witness, coalescence_witness)
    future = future_intensity_witness()
    assert future['minimum_eigenvalue'] > 0
    assert max(future['prefix_density_max_differences']) < 1e-12
    assert abs(future['paths'][0]['threshold_time']-future['paths'][1]['threshold_time']) > 1
    for path in future['paths']:
        assert path['dense_threshold_ratio'] == pytest.approx(1/np.e, abs=1e-12)
        assert path['dense_root'] == pytest.approx(path['threshold_time'], abs=1e-8)
    hidden = hidden_k_intensity_witness()
    assert hidden['minimum_eigenvalue'] > 0
    assert max(hidden['prefix_density_max_differences']) < 1e-12
    assert hidden['probe_max_probability_difference'] > 1e-8
    assert hidden['probe_dense_formula_max_error'] < 1e-12
    assert abs(hidden['paths'][0]['prefix_exposure']-hidden['paths'][1]['prefix_exposure']) > 1
    assert abs(hidden['paths'][0]['threshold_time']-hidden['paths'][1]['threshold_time']) > 1
    for path in hidden['paths']:
        assert path['dense_threshold_ratio'] == pytest.approx(1/np.e, abs=1e-11)
        assert path['dense_root'] == pytest.approx(path['threshold_time'], abs=1e-7)
    coalescence = coalescence_witness()['cases']
    assert all(c['mae_lower_bound'] <= c['constant_midpoint_mae_upper_bound'] for c in coalescence)
    assert coalescence[-1]['tv_upper_bound'] < 1e-5
    assert coalescence[-1]['mae_lower_bound'] / coalescence[-1]['constant_midpoint_mae_upper_bound'] > .99999
    assert all(c['log_product_affinity'] < 0 for c in coalescence)


def test_protected_output_is_rejected(monkeypatch, capsys):
    import sys
    from scripts.check_dimer_observability import main
    monkeypatch.setattr(sys, 'argv', ['check_dimer_observability', '--output',
                                     'experiments/results/forbidden.json'])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert 'outside experiments/results' in capsys.readouterr().err
