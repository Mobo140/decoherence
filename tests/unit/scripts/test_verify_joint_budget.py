import json
import numpy as np
import pytest

from scripts import dimer_joint_budget as runner
from scripts import verify_joint_budget as audit


@pytest.fixture(scope='module')
def sample():
    plan = {'overall': {'fraction': .2, 'ratio': .5, 'delay': 80},
            'early': {'fraction': .4, 'ratio': .25, 'delay': 20}}
    data = runner.final_seed(9876, 1, plan, grid=False)
    return plan, data


def test_synthetic_replay_and_detects_tampering(sample):
    plan, original = sample
    assert len(audit.check_final_data(original, plan, 1, False, seed=9876)) == 9
    data = dict(original)
    data['b6300_paid5'] = original['b6300_paid5'].copy()
    data['b6300_paid5'][0] += 1
    with pytest.raises(ValueError, match='paid5'):
        audit.check_final_data(data, plan, 1, False)
    data = dict(original)
    data['b6300_target_full7'] = original['b6300_target_full7'].copy()
    data['b6300_target_full7'][0, 0] = [0, 0, 0, 900]
    with pytest.raises(ValueError, match='not nested'):
        audit.check_final_data(data, plan, 1, False)
    data = dict(original)
    data['truth'] = original['truth'].copy()
    data['truth'][0] += 1
    with pytest.raises(ValueError, match='truth'):
        audit.check_final_data(data, plan, 1, False)


def test_aggregated_acquisition_cost_and_budget(sample):
    plan, _ = sample
    cost = audit.expected_costs(plan)
    assert cost['63000']['overall']['five']['total'] == 63000
    assert cost['63000']['overall']['five']['shots_time'] == 10080+3150+80*6300
    assert cost['63000']['overall']['seven']['single_reference_shots_time'] == 6300
    assert set(cost['63000']['early']) == {'seven'}
    with pytest.raises(ValueError):
        audit.allocation(100, .2, .5, 7)


def test_bootstrap_independent_recalculation(sample):
    _, data = sample
    rows = {10: data}
    summary = runner.summarize_final(rows, 'final')
    audit.summary_check(rows, summary, 'final')
    summary['budgets']['63000']['contrasts']['paid7_minus_full7']['ci95'][0] += 1
    with pytest.raises(ValueError, match='paid7_minus_full7'):
        audit.summary_check(rows, summary, 'final')


def test_safe_archive_hash_and_pickle(tmp_path):
    np.savez(tmp_path/'a.npz', x=np.array([1]))
    digest = audit.sha(tmp_path/'a.npz')
    assert audit.archive(tmp_path, 'a.npz', digest)['x'][0] == 1
    with pytest.raises(ValueError, match='hash'):
        audit.archive(tmp_path, 'a.npz', '0'*64)
    with pytest.raises(ValueError, match='unsafe'):
        audit.file_in(tmp_path, '../a.npz')
    (tmp_path/'link.npz').symlink_to(tmp_path/'a.npz')
    with pytest.raises(ValueError, match='unsafe'):
        audit.file_in(tmp_path, 'link.npz')
    np.savez(tmp_path/'unsafe.npz', x=np.array([object()]))
    with pytest.raises(ValueError, match='Object arrays'):
        audit.archive(tmp_path, 'unsafe.npz', audit.sha(tmp_path/'unsafe.npz'))


def test_plan_and_source_diagnostics():
    expected = {'overall': {'fraction': .2, 'ratio': .5, 'delay': 80},
                'early': {'fraction': .4, 'ratio': .25, 'delay': 20}}
    audit.compare_tree(expected, json.loads(json.dumps(expected)), 'plan')
    with pytest.raises(ValueError, match='plan'):
        audit.compare_tree(expected, {'overall': expected['early']}, 'plan')
    with pytest.raises(ValueError, match='source'):
        audit.source_status({'../other': 'bad'}, 'bad')


def test_seeded_case_audit(sample):
    _, data = sample
    audit.check_cases(data, 1, seed=9876)
    with pytest.raises(ValueError, match='seeded'):
        audit.check_cases(data, 1, seed=9877)
