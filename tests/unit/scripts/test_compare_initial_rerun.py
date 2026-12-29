import json
from pathlib import Path

import numpy as np
import pytest

from scripts import compare_initial_rerun as check


def make_chunks(folder, seed, n=200):
    folder.mkdir(parents=True)
    merged = {key: [] for key in check.FIELDS}
    for first in range(0, n, 10):
        rows = np.arange(first, first+10)
        data = {'windows': np.zeros((10, 20, 15), np.float32), 'times': np.full(10, 20.),
                'crossing': rows.astype(float)+100, 'censored': np.zeros(10, bool),
                'trajectory_id': rows, 'end': np.full(10, 800.)}
        p = folder/f'{first:04d}.npz'; np.savez(p, **data)
        (folder/f'{first:04d}.json').write_text(json.dumps({'sha256': check._sha(p),
             'seed': seed, 'first': first, 'n': 10}))
        for k in merged: merged[k].append(data[k])
    return {k:np.concatenate(v) for k,v in merged.items()}


def test_exact_array_values_dtype_shapes_and_pickle_rejection(tmp_path):
    a = {'x': np.array([1., np.nan], np.float32)}
    assert check.compare_arrays(a, {'x': a['x'].copy()}) == []
    assert check.compare_arrays(a, {'x': a['x'].astype(float)})[0]['issue'] == 'shape or dtype'
    assert check.compare_arrays(a, {'x': np.array([2., np.nan], np.float32)})[0]['issue'] == 'values'
    assert check.compare_arrays(a, {'y': a['x']})[0]['issue'] == 'missing member'
    path = tmp_path/'unsafe.npz'; np.savez(path, a=np.array([{'unsafe': True}], dtype=object))
    with pytest.raises(ValueError):
        check.load_npz(path)


def test_expected_file_and_scientific_row_counts():
    assert tuple(map(len, check.expected_files('q1'))) == (69, 13)
    assert tuple(map(len, check.expected_files('q2'))) == (19, 5)
    with pytest.raises(ValueError, match='results field summaries must have 216 rows, found 0'):
        check._check_json_counts('q1', 'results.json', {'summaries': []})
    with pytest.raises(ValueError, match='archive member|archive missing'):
        check._check_array_counts('q2', 'test_inputs_20261360.npz', {'windows': np.zeros((1, 20, 15))})


def test_chunk_reconstruction_and_integrity(tmp_path):
    seed = 20261360
    folder = tmp_path/'chunks'/str(seed)
    expected = make_chunks(folder, seed)
    actual = check.load_chunks(folder, seed)
    assert check.compare_arrays(expected, actual) == []
    with pytest.raises(ValueError, match='share a chunk'):
        check.load_chunks(folder, seed, reference_folder=folder)
    original = folder/'0000.npz'; original.write_bytes(original.read_bytes()+b'x')
    with pytest.raises(ValueError, match='invalid chunk'):
        check.load_chunks(folder, seed)


def test_no_self_comparison_timing_exception_and_chunk_fallback(tmp_path, monkeypatch):
    reference, rerun = tmp_path/'reference', tmp_path/'rerun'
    reference.mkdir(); rerun.mkdir()
    seed = 20261360
    data = make_chunks(rerun/'test_chunks'/str(seed), seed)
    np.savez(reference/f'test_inputs_{seed}.npz', **data)
    left = {'rows': [{'arm':'a', 'seconds':1., 'mae':2.}, {'arm':'b', 'seconds':2., 'mae':3.}]}
    right = {'rows': [{'arm':'a', 'seconds':9., 'mae':2.}, {'arm':'b', 'seconds':8., 'mae':3.}]}
    for p, row in ((reference, left), (rerun, right)):
        (p/'validation_20261350.json').write_text(json.dumps(row))
        (p/'validation_replay.json').write_text('[]')
        (p/'test_replay.json').write_text('[]')
    monkeypatch.setattr(check, 'expected_files', lambda _: ({f'test_inputs_{seed}.npz'}, {'validation_20261350.json'}))
    report = check.compare_study(reference, rerun, 'q2')
    assert report['status'] == 'match'
    assert report['excluded_independent_prediction_replays'] == ['test_replay.json', 'validation_replay.json']
    assert report['files'][f'test_inputs_{seed}.npz']['source'] == 'verified chunks'
    assert len(report['files']['validation_20261350.json']['duration_differences']) == 2
    right['rows'][0]['mae'] += 1
    (rerun/'validation_20261350.json').write_text(json.dumps(right))
    assert check.compare_study(reference, rerun, 'q2')['status'] == 'different'
    with pytest.raises(ValueError, match='overlap'):
        check.compare_study(reference, reference, 'q2')


def test_missing_extra_and_linked_reference_rejected(tmp_path, monkeypatch):
    reference, rerun = tmp_path/'ref', tmp_path/'rerun'
    reference.mkdir(); rerun.mkdir()
    np.savez(reference/'development.npz', a=np.array([1]))
    (rerun/'development.npz').hardlink_to(reference/'development.npz')
    monkeypatch.setattr(check, 'expected_files', lambda _: ({'development.npz'}, {'results.json'}))
    report = check.compare_study(reference, rerun, 'q2')
    assert report['status'] == 'different' and report['missing_rerun'] == ['results.json']
    assert 'share a file' in report['files']['development.npz']['error']
    assert str(tmp_path) not in json.dumps(report)


def test_frozen_origin_plan_and_no_generation_on_existing_destination(tmp_path, monkeypatch):
    schedule, origin = tmp_path/'schedule', tmp_path/'origin'
    schedule.mkdir(); origin.mkdir()
    for folder in (schedule, origin):
        (folder/'recipe.json').write_text('{"recipe": true}')
    (origin/'development.npz').write_bytes(b'frozen fixture')
    recipe_hash = check._sha(schedule/'recipe.json')
    (schedule/'design.json').write_text(json.dumps({
        'physical_seeds': list(check.ORIGIN_SEEDS), 'n_trajectories': 200,
        'schedule': {'times': [20., 40., 80., 160., 320., 640.], 'window_length': 20},
        'implementation_sha256': {'experiments/results/kondo_schedule_check_20261213/recipe.json': recipe_hash}}))
    (origin/'design.json').write_text(json.dumps({
        'n_train': 480, 'n_validation': 120,
        'source_development': 'experiments/results/kondo_schedule_check_20261213',
        'implementation_sha256': {
            'experiments/results/kondo_initial_window_20261213/recipe.json': recipe_hash,
            'experiments/results/kondo_initial_window_20261213/development.npz': check._sha(origin/'development.npz')}}))
    monkeypatch.setattr(check, 'SCHEDULE', schedule)
    monkeypatch.setattr(check, 'ORIGIN', origin)
    plan = check._origin_plan()
    assert plan['physical_seeds'] == [20261330, 20261331, 20261332]
    (schedule/'recipe.json').write_text('{"recipe": false}')
    with pytest.raises(ValueError, match='recipe'):
        check._origin_plan()
    with pytest.raises(FileExistsError):
        check.regenerate_origin(tmp_path)


def test_cli_refuses_overwrite_and_self_comparison_without_printing_paths(tmp_path, monkeypatch, capsys):
    project = tmp_path/'project'
    reference = project/'experiments'/'results'
    reference.mkdir(parents=True)
    rerun = tmp_path/'rerun'; rerun.mkdir()
    output = tmp_path/'report.json'; output.write_text('keep')
    monkeypatch.setattr(check, 'ROOT', project)
    monkeypatch.setattr(check, 'REFERENCE', reference)
    monkeypatch.setattr('sys.argv', ['compare', '--rerun', str(rerun), '--output', str(output)])
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2 and output.read_text() == 'keep'
    assert 'already exists' in capsys.readouterr().err
    alias = tmp_path/'alias'; alias.symlink_to(reference, target_is_directory=True)
    monkeypatch.setattr('sys.argv', ['compare', '--rerun', str(alias), '--output', str(tmp_path/'new.json')])
    with pytest.raises(SystemExit) as exc:
        check.main()
    message = capsys.readouterr().err
    assert exc.value.code == 2 and 'outside the reference' in message
    assert str(tmp_path) not in message


def test_empty_reference_is_explicit_error(tmp_path):
    reference, rerun = tmp_path/'ref', tmp_path/'rerun'
    reference.mkdir(); rerun.mkdir()
    with pytest.raises(ValueError, match='reference contains no scientific files'):
        check.compare_study(reference, rerun, 'q1')


def test_independent_origin_reconstruction_uses_frozen_split_without_generation():
    chunks = {}
    for cohort, seed in enumerate(check.ORIGIN_SEEDS):
        chunks[seed] = {'windows': np.full((200, 20, 15), cohort, dtype=np.float32),
                        'times': np.full(200, 20.), 'crossing': np.arange(200)+100.,
                        'censored': np.zeros(200, bool), 'trajectory_id': np.arange(200),
                        'end': np.full(200, 800.)}
    data = check.reconstruct_origin(chunks)
    assert data.sequences.shape == (600, 20, 15)
    assert data.sequences.dtype == data.t_obs.dtype == data.t_decoh_abs.dtype == np.float32
    assert len(data.train_idx) == 480 and len(data.val_idx) == 120 and len(data.test_idx) == 0
    assert not np.intersect1d(data.train_idx, data.val_idx).size
    for cohort in range(3):
        order = np.random.default_rng(np.random.SeedSequence(20261339, spawn_key=(cohort,))).permutation(200)
        np.testing.assert_array_equal(data.train_idx[160*cohort:160*(cohort+1)], 200*cohort+order[:160])
        np.testing.assert_array_equal(data.val_idx[40*cohort:40*(cohort+1)], 200*cohort+order[160:])
    np.testing.assert_array_equal(data.trajectory_id, np.arange(600))
    assert data.metadata == {'dt': 1., 'fixed_initial_window': True}
    assert data.context == {} and len(data.feature_names) == 15
