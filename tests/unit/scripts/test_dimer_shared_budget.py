"""Synthetic block checks; no pilot or final data generated."""
import numpy as np
import pytest

from scripts import dimer_shared_budget as study
from src.evaluation.dimer_generator import infer_generator


def test_exact_budget_arithmetic():
    assert sum(study.SUBSET) == 15750
    assert sum(study.SUBSET) + sum(study.EXTRA_REFERENCE) == 25200
    assert 7 * study.TARGET_BASE == 37800
    assert 7 * (study.TARGET_BASE + study.TARGET_EXTRA) == 47250
    assert 4 * (sum(study.SUBSET) + 7 * (study.TARGET_BASE + study.TARGET_EXTRA)) == 252000
    assert 4 * (sum(study.SUBSET) + sum(study.EXTRA_REFERENCE) + 7 * study.TARGET_BASE) == 252000


@pytest.fixture(scope='module')
def synthetic():
    return study.generate_seed(91, 1)


def test_shared_generator_nested_counts_and_inference(synthetic):
    data = synthetic
    assert data['states'].shape == (9, 4, 4, 4)
    assert data['forecast'].shape == (2, 3, 9, 4)
    assert np.all(data['reference_subset'].sum(axis=-1) == study.SUBSET)
    assert np.all(data['reference_extra'].sum(axis=-1) == study.EXTRA_REFERENCE)
    assert np.all(data['target_base'].sum(axis=-1) == study.TARGET_BASE)
    assert np.all(data['target_extra'].sum(axis=-1) == study.TARGET_EXTRA)
    assert np.all(data['true_k'][1] >= 0) and np.all(data['true_k'][1] <= 1)
    assert not np.array_equal(data['target_base'][0], data['target_base'][1])
    ref = data['reference_subset'][0] + data['reference_extra'][0]
    pooled = infer_generator(ref.sum(axis=1), study.DELAY)
    assert np.allclose(data['estimates'][0, 1, :, :, 0], pooled.J[:, None])
    assert np.allclose(data['estimates'][0, 1, :, :, 1], pooled.k[:, None])
    study.validate_seed(data, 91, 1)


def test_tampering_parameters_truth_and_counts_rejected(synthetic):
    for key in ('J', 'true_k', 'truth', 'forecast', 'target_extra'):
        data = {k: v.copy() for k, v in synthetic.items()}
        data[key].flat[0] += 1
        with pytest.raises(ValueError):
            study.validate_seed(data, 91, 1)


def test_inference_has_no_scenario_or_truth_input(synthetic):
    arrays = [synthetic[key][0] for key in (
        'reference_subset', 'reference_extra', 'target_base', 'target_extra')]
    before = study.infer_from_counts(*arrays)
    # The input tables alone determine all L/P/S estimates, regardless of labels.
    after = study.infer_from_counts(*[x.copy() for x in arrays])
    for key in before:
        assert np.array_equal(before[key], after[key])
    with pytest.raises(TypeError):
        study.infer_from_counts(*arrays, drift=True)


def test_six_paired_block_contrasts(synthetic):
    result = study.summarize({91: synthetic}, draws=101)
    assert result['primary'] == 'stable/S_minus_L'
    assert result['bootstrap']['unit'] == 'four-state block'
    assert set(result['k_bin_parameters']) == {'0', '1', '2'}
    assert '91' in result['cohort_parameters']
    for scenario in study.SCENARIOS:
        assert set(result['contrasts'][scenario]) == {'S_minus_L', 'P_minus_L', 'S_minus_P'}
        for entry in result['contrasts'][scenario].values():
            assert len(entry['ci95']) == len(entry['bonferroni_6_ci']) == 2
        for method in study.METHODS:
            assert result['methods'][scenario][method]['n_states'] == 36


def test_exclusive_output(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'generate_seed', lambda *args: pytest.fail('must reserve first'))
    with pytest.raises(FileExistsError):
        study.run('pilot', tmp_path)


def _shift_cell(array, index):
    """Move all shots within one cell, preserving its total."""
    cell = array[index]
    source = int(np.argmax(cell))
    target = (source + 1) % 4
    cell[target] += cell[source]
    cell[source] = 0


def test_held_out_count_effects_and_member_isolation(synthetic):
    arrays = [synthetic[key][0].astype(np.int64) for key in (
        'reference_subset', 'reference_extra', 'target_base', 'target_extra')]
    initial = study.infer_from_counts(*arrays)
    changed = [x.copy() for x in arrays]
    _shift_cell(changed[3], (0, 0, 0))
    result = study.infer_from_counts(*changed)
    assert np.array_equal(initial['forecast'][:2], result['forecast'][:2])
    assert not np.array_equal(initial['forecast'][2], result['forecast'][2])
    changed = [x.copy() for x in arrays]
    _shift_cell(changed[1], (0, 0, 0))
    result = study.infer_from_counts(*changed)
    assert np.array_equal(initial['forecast'][2], result['forecast'][2])
    changed = [x.copy() for x in arrays]
    _shift_cell(changed[2], (0, 1, 0))
    result = study.infer_from_counts(*changed)
    assert np.array_equal(initial['forecast'][:, 0, 0], result['forecast'][:, 0, 0])


def test_narrow_integer_counts_match_int64(synthetic):
    tables = [synthetic[key][0] for key in (
        'reference_subset', 'reference_extra', 'target_base', 'target_extra')]
    narrow = study.infer_from_counts(*[x.astype(np.uint16) for x in tables])
    wide = study.infer_from_counts(*[x.astype(np.int64) for x in tables])
    for key in narrow:
        assert np.array_equal(narrow[key], wide[key])


def test_manifest_block_shot_time_and_method_intervals(tmp_path, monkeypatch, synthetic):
    import json

    monkeypatch.setitem(study.SEEDS, 'pilot', (91,))
    monkeypatch.setattr(study, 'generate_seed', lambda *args: synthetic)
    monkeypatch.setattr(study, 'validate_seed', lambda *args: None)
    original_summary = study.summarize
    monkeypatch.setattr(study, 'summarize', lambda rows: original_summary(rows, draws=101))
    out = tmp_path / 'stub'
    study.run('pilot', out)
    manifest = json.loads((out / 'manifest.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    assert manifest['shot_time_per_block'] == {'L': 14520240, 'P': 14520240, 'S': 9075150}
    for scenario in study.SCENARIOS:
        for method in study.METHODS:
            assert len(summary['methods'][scenario][method]['mae_ci95']) == 2
