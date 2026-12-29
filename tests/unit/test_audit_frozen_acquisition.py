import json
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_frozen_acquisition import counts, hash_manifest, measurements, split_check, run_study, test_cohort as audit_test_cohort, window_hashes


def test_counts_exclude_censored_from_early_and_cap():
    report = counts(np.array([1., 99., 10.]), np.array([False, True, False]), 2, {'train': 5})
    assert report['censored'] == 1
    assert report['early_known_le_observation'] == 1
    assert report['above_train_cap_known'] == {'train': 1}
    assert (report['known_min'], report['known_max']) == (1, 10)


def test_measurements_find_bad_shot_support_and_derived_values():
    w = np.array([[[0.0, 0.6, 0.8, 1.0, 0.6], [0.001, 0, 0, 0, 0]]])
    report = measurements(w, True)
    assert report['off_shot_grid'] == 1
    assert report['purity_max_abs_error'] > 0.49
    assert report['coherence_max_abs_error'] > 0.0009


def test_split_checks_duplicates_overlap_and_coverage():
    data = dict(trajectory_id=np.arange(4), train_idx=np.array([0, 0, 1]), val_idx=np.array([1, 2]), test_idx=np.array([], dtype=int))
    report = split_check(data)
    assert report['duplicates_within'] == [1, 0, 0]
    assert report['pairwise_index_overlap'] == [1, 0, 0]
    assert report['covered_indices'] == 3


def test_manifest_separates_changed_and_missing(tmp_path):
    (tmp_path/'plot.png').write_bytes(b'changed')
    (tmp_path/'data.npz').write_bytes(b'changed')
    (tmp_path/'evidence_manifest.json').write_text(json.dumps({'plot.png': 'bad', 'data.npz': 'bad', 'missing.npz': 'bad'}))
    report = hash_manifest(tmp_path)
    assert report['changed_plot_or_document'] == ['plot.png']
    assert report['changed_numerical_or_other'] == ['data.npz']
    assert report['missing'] == ['missing.npz']


def test_kondo_nested_split_and_frozen_targets():
    results = Path(__file__).resolve().parents[2] / 'experiments/results'
    root = results/'kondo_initial_size_20261213'
    source = results/'kondo_initial_window_20261213'
    if not any(root.glob('*.npz')) and not any(source.glob('*.npz')):
        pytest.skip('Publication data archives are not included in the source checkout')
    report = run_study(root, False, source)
    d = report['scenarios']['kondo']
    assert d['nested']['control_outside_large'] == 0
    assert d['nested']['control_validation_overlap'] == 0
    assert d['nested']['split_matches_seed']
    assert d['nested']['old_split_matches_frozen_seed']
    assert d['nested']['old_split_seed'] == 20261339
    assert all(d['nested']['old_values_match'].values())
    assert d['validation_prediction_files_checked'] == 6
    assert not d['validation_prediction_mismatches']
    assert all(all(item['available'] and item['matches'] for item in row['predictions'].values()) for row in d['tests'].values())


def test_window_hash_normalizes_dtype_and_counts_duplicates():
    values = np.array([[[0.002, 0.13]], [[0.002, 0.13]]], dtype=np.float64)
    hashes, duplicates = window_hashes(values)
    other, _ = window_hashes(values.astype(np.float32))
    assert hashes == other
    assert duplicates == 1


def test_missing_prediction_is_explicit_failure(tmp_path):
    np.savez(tmp_path / 'test_inputs_7.npz', windows=np.zeros((1, 20, 15)),
             times=np.array([20.]), crossing=np.array([21.]), censored=np.array([False]),
             trajectory_id=np.array([0]))
    result = audit_test_cohort(tmp_path, '', 7, {'model_seeds': [8]}, False,
                               {'train': 30}, {}, 'kondo')
    assert result['predictions']['8']['available'] is False
    assert result['predictions']['8']['matches'] is False


def test_prediction_missing_forecast_is_failure(tmp_path):
    fields = dict(windows=np.zeros((1, 20, 15)), times=np.array([20.]),
                  crossing=np.array([21.]), censored=np.array([False]), trajectory_id=np.array([0]))
    np.savez(tmp_path / 'test_inputs_7.npz', **fields)
    np.savez(tmp_path / 'predictions_7_8.npz', **{k: v for k, v in fields.items() if k != 'windows'})
    result = audit_test_cohort(tmp_path, '', 7, {'model_seeds': [8]}, False,
                               {'train': 30}, {}, 'kondo')
    assert result['predictions']['8']['available'] is True
    assert result['predictions']['8']['matches'] is False
    assert result['predictions']['8']['fields']['control480_present_and_aligned'] is False
