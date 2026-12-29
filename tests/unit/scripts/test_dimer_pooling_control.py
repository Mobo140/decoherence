"""Synthetic controls; no pilot or final series is generated."""
import numpy as np
import pytest

from scripts import dimer_pooling_control as study


@pytest.fixture(scope='module')
def synthetic():
    return study.generate_seed(97, 1)


def test_count_budget_shapes_and_replay(synthetic):
    data = synthetic
    assert data['references'].shape == (2, 9, 4, 2, 4)
    assert data['target_counts'].shape == (2, 9, 4, 7, 4)
    assert np.all(data['references'].sum(axis=-1) == study.REFERENCE)
    assert np.all(data['target_counts'].sum(axis=-1) == study.TARGET)
    assert 4 * (sum(study.REFERENCE) + 7 * study.TARGET) == 252000
    assert not np.array_equal(data['references'][0], data['references'][1])
    study.validate_seed(data, 97, 1)


def test_selection_uses_only_calibration_counts(synthetic):
    refs, targets = synthetic['references'][0], synthetic['target_counts'][0]
    result = study.infer_from_counts(refs, targets, seed=97)
    same = study.infer_from_counts(refs.copy(), targets.copy(), seed=97)
    assert np.array_equal(result['p_value'], same['p_value'])
    assert np.array_equal(result['choose_L'], same['choose_L'])
    changed = targets.astype(np.int64, copy=True)
    cell = changed[0, 0, 0]
    source = int(np.argmax(cell))
    cell[(source + 1) % 4] += cell[source]
    cell[source] = 0
    after = study.infer_from_counts(refs, changed, seed=97)
    assert np.array_equal(result['choose_L'], after['choose_L'])
    assert np.array_equal(result['p_value'], after['p_value'])
    with pytest.raises(TypeError):
        study.infer_from_counts(refs, targets, seed=97, scenario=1)
    with pytest.raises(TypeError):
        study.infer_from_counts(refs, targets, seed=97, truth=np.zeros(1))
    expected = np.where(result['choose_L'][:, None], result['forecast'][0], result['forecast'][1])
    assert np.array_equal(expected, result['forecast'][2])


def test_tampering_is_rejected(synthetic):
    for key in ('J', 'true_k', 'truth', 'forecast', 'p_value', 'target_counts'):
        copy = {name: arr.copy() for name, arr in synthetic.items()}
        copy[key].flat[0] += 1
        with pytest.raises(ValueError):
            study.validate_seed(copy, 97, 1)


def test_four_block_paired_effects(synthetic):
    summary = study.summarize({97: synthetic}, draws=101)
    assert summary['bootstrap']['unit'] == 'four-state block'
    for scenario in study.SCENARIOS:
        assert set(summary['contrasts'][scenario]) == {'H_minus_L', 'H_minus_P'}
        assert summary['selection'][scenario]['blocks'] == 9
        for item in summary['contrasts'][scenario].values():
            assert len(item['ci95']) == len(item['bonferroni_4_ci']) == 2


def test_output_directory_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'generate_seed', lambda *args: pytest.fail('must reserve first'))
    with pytest.raises(FileExistsError):
        study.run('pilot', tmp_path)
