import numpy as np
import pytest

from scripts.verify_dimer_adaptive import (close, expected_states, family_interval,
    pilot_totals, replay_allocation, replay_predictions, targets, uniform_totals)
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import dimer_rates


def test_library_and_test_rng_are_distinct_and_reproducible():
    training = expected_states(152702, 0, 0, 4, True)
    test = expected_states(152701, 0, 0, 4, False)
    assert np.array_equal(training, expected_states(152702, 0, 0, 4, True))
    assert not np.array_equal(training, test)
    assert not any(np.array_equal(a,b) for a in training for b in test)
    np.testing.assert_allclose(np.trace(training, axis1=-2, axis2=-1), 1.)


def test_20_percent_totals_and_exact_budget():
    for budget in (6300,63000):
        for cells in (7,9):
            pilot = pilot_totals(budget, cells)
            assert pilot.sum() == budget//5
            assert pilot.max()-pilot.min() <= 1
            assert uniform_totals(budget,cells).sum() == budget
            assert np.all(uniform_totals(budget,cells) >= pilot)


def test_batch_forward_forecast_and_truth():
    rho = expected_states(987, 0, 1, 3, False)
    rates = dimer_rates(.4,.1,.2,.5)
    measurement = build_measurement_map(rates,protocol_cells('seven'))
    p = measurement.probabilities(rho)
    rng = np.random.default_rng(42)
    counts = np.stack([[rng.multinomial(900, cell) for cell in row] for row in p])
    pred, fallback = replay_predictions(measurement,rates,counts,100.)
    assert pred.shape == (3,) and np.isfinite(pred).all() and not fallback.any()
    assert np.isfinite(targets(rho,rates)).all()
    assert close(pred,pred.copy(),'bad') == 0
    with pytest.raises(ValueError,match='bad'):
        close(pred,pred+1.,'bad')


def test_allocation_status_and_fallback_replay(monkeypatch):
    import scripts.verify_dimer_adaptive as verifier
    first = np.zeros((7,4),int)
    first[:,0] = pilot_totals(6300,7)
    uniform = uniform_totals(6300,7)
    class Allocation:
        total_counts = uniform
        status = 'optimized'
    monkeypatch.setattr(verifier,'choose_allocation',lambda *_: Allocation())
    assert replay_allocation(None,None,first,6300)[1] == 'optimized'
    def fail(*_):
        raise ValueError('bad')
    monkeypatch.setattr(verifier,'choose_allocation',fail)
    plan,status = replay_allocation(None,None,first,6300)
    np.testing.assert_array_equal(plan,uniform)
    assert status == 'uniform_fallback: adaptive: bad'


def test_four_study_interval_has_correct_tails_and_seed():
    strata = [np.arange(3,dtype=float),np.arange(4,dtype=float)]
    result = family_interval(strata)
    rng = np.random.default_rng(152669)
    boot = np.zeros(30000)
    for d in strata:
        boot += np.mean(d[rng.integers(0,len(d),size=(30000,len(d)))],axis=1)
    boot /= 2
    np.testing.assert_allclose(result['interval'],np.quantile(boot,[.00625,.99375]),atol=1e-14)
    assert result['draws'] == 30000


def test_family_missing_final_fails_after_saving_report(tmp_path, monkeypatch):
    import json
    import sys
    import scripts.verify_dimer_adaptive as verifier
    adaptive = {'source_integrity': {'changed': [], 'missing': []}, 'comparisons': {}}
    family = {'studies': {'adaptive': {'status': 'verified'}, 'calibrated': {'status': 'unavailable'}}}
    monkeypatch.setattr(verifier, 'verify_adaptive', lambda *_: adaptive.copy())
    monkeypatch.setattr(verifier, 'verify_family', lambda *_: family)
    primary, secondary = tmp_path/'primary.json', tmp_path/'family.json'
    monkeypatch.setattr(sys, 'argv', ['verify', '--root', str(tmp_path/'input'), '--phase', 'final',
                                     '--output', str(primary), '--family-output', str(secondary)])
    with pytest.raises(SystemExit) as exc:
        verifier.main()
    assert exc.value.code == 1
    assert json.loads(secondary.read_text())['studies']['calibrated']['status'] == 'unavailable'
    assert json.loads(primary.read_text())['status'] == 'verified'


def test_pilot_family_missing_primary_budget_is_allowed(tmp_path, monkeypatch):
    import sys
    import scripts.verify_dimer_adaptive as verifier
    adaptive = {'source_integrity': {'changed': [], 'missing': []}, 'comparisons': {}}
    family = {'studies': {'adaptive': {'status': 'verified'},
                          'calibrated': {'status': 'primary_budget_not_in_pilot'},
                          'probe': {'status': 'primary_budget_not_in_pilot'}, 'window': {'status': 'verified'}}}
    monkeypatch.setattr(verifier, 'verify_adaptive', lambda *_: adaptive.copy())
    monkeypatch.setattr(verifier, 'verify_family', lambda *_: family)
    monkeypatch.setattr(sys, 'argv', ['verify', '--root', str(tmp_path/'input'), '--phase', 'pilot',
                                     '--output', str(tmp_path/'primary.json'), '--family-output', str(tmp_path/'family.json')])
    verifier.main()


def test_family_report_records_failed_adaptive(tmp_path):
    from scripts.verify_dimer_adaptive import verify_family
    report = verify_family(tmp_path, 'final', {'status': 'failed', 'error': 'missing archive'})
    assert report['studies']['adaptive'] == {'status': 'failed', 'error': 'missing archive'}
    assert report['studies']['calibrated']['status'] == 'unavailable'
