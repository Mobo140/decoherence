import sys

import numpy as np
import pytest

from scripts import check_generator_identification as check
from src.evaluation.dimer_generator import infer_generator, reference_probabilities


def test_dense_original_and_profile_grid():
    report = check.dense_tables()
    assert report['points'] == 12
    assert report['max_probability_error'] < 2e-12
    profile = check.profile_checks(n=21)
    assert max(x['J'] for x in profile['errors'].values()) < 2e-13
    assert max(x['k'] for x in profile['errors'].values()) < 3e-12
    assert profile['max_parameter_change_across_clip'] < 1e-5
    estimate = infer_generator(reference_probabilities(.731234567, .412345678, 80), 80)
    np.testing.assert_allclose([estimate.J, estimate.k], [.731234567, .412345678],
                               rtol=0, atol=1e-13)


def test_two_point_target_and_bounds():
    result = check.two_point()
    assert max(result['target_law_max_errors'].values()) < 1e-12
    np.testing.assert_allclose(result['analytic_lifetimes'], result['dense_root_lifetimes'],
                               rtol=0, atol=1e-7)
    assert result['lifetime_gap'] > 0
    bounds = result['bounds']
    assert bounds['no_references']['tv_upper'] == 0
    assert bounds['no_references']['mae_lower'] == result['lifetime_gap']/2
    for entry in bounds.values():
        assert 0 <= entry['tv_upper'] <= 1
        assert 0 < entry['mae_lower'] <= result['lifetime_gap']/2
        assert entry['log_affinity'] <= 0


def test_affinity_stability_and_validation():
    a = np.array([.25, .25, .25, .25])
    b = a + np.array([1e-10, -1e-10, 0, 0])
    expected = -np.expm1(2*31500*check.log_affinity(a, b))
    assert expected > 0
    assert check.log_affinity(a, a) == 0
    with pytest.raises(AssertionError, match='negative probability'):
        check.log_affinity(a, [-1, 0, 1, 1])
    with pytest.raises(AssertionError, match='unnormalized'):
        check.log_affinity(a, [0, 0, 0, 0])


def test_output_exclusive_before_computation(tmp_path, monkeypatch):
    target = tmp_path / 'already.json'
    target.write_text('old')
    monkeypatch.setattr(sys, 'argv', ['check_generator_identification', '--output', str(target)])
    monkeypatch.setattr(check, 'run', lambda: pytest.fail('must reject before calculation'))
    with pytest.raises(SystemExit):
        check.main()
    assert target.read_text() == 'old'
