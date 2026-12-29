import json
from pathlib import Path

import numpy as np
import pytest

from scripts.compare_dimer_rerun import compare, compare_npz, json_differences, main


def test_exact_bits_shape_and_explicit_timing_allowlist(tmp_path):
    a, b = tmp_path / 'a.npz', tmp_path / 'b.npz'
    nan_a = np.array([0x7ff8000000000001], dtype=np.uint64).view(np.float64)
    nan_b = np.array([0x7ff8000000000002], dtype=np.uint64).view(np.float64)
    np.savez(a, fit_seconds=[1.0], physical_time=[1.0], value=nan_a)
    np.savez(b, fit_seconds=[2.0], physical_time=[2.0], value=nan_b)
    result = compare_npz(a, b, 'window')
    assert [x['array'] for x in result['timing_differences']] == ['fit_seconds']
    assert {x['array'] for x in result['differences']} == {'physical_time', 'value'}
    with pytest.raises(ValueError, match='share a file'):
        compare_npz(a, a, 'window')
    np.savez(b, fit_seconds=np.array([1.0], dtype=np.float32), physical_time=[1.0], value=nan_a)
    assert compare_npz(a, b, 'window')['differences'][0]['issue'] == 'shape or dtype'


def test_json_values_and_metadata_are_separate():
    a = {'J': 1.0, 'raw_sha256': {'x': 'abc'}, 'elapsed_seconds': 1, 'paths': [1, 2]}
    b = {'J': 2.0, 'raw_sha256': {'x': 'def'}, 'elapsed_seconds': 4, 'paths': [1, 3]}
    science, metadata = json_differences(a, b, {('elapsed_seconds',)})
    assert set(science) == {'/J: value', '/paths/1: value', '/raw_sha256/x: value'}
    assert metadata == ['/elapsed_seconds: value']
    assert not json_differences(a, b)[1]


def test_missing_extra_corruption_and_reused_fit_not_exempt(tmp_path):
    ref, new = tmp_path / 'ref', tmp_path / 'new'
    for root in (ref, new):
        (root / 'calibration_inputs').mkdir(parents=True)
    np.savez(ref / 'calibration_inputs/rows.npz', fit_raw=[1.], runtime_seconds=[1.])
    np.savez(new / 'calibration_inputs/rows.npz', fit_raw=[2.], runtime_seconds=[2.])
    (ref / 'calibration_inputs/summary.json').write_text('{}')
    result = compare(ref, new, ['calibration_inputs', 'window'])
    assert result['status'] == 'different'
    study = result['studies']['calibration_inputs']
    assert study['missing'] == ['summary.json']
    assert study['files']['rows.npz']['differences'][0]['array'] == 'fit_raw'
    assert result['studies']['window']['status'] == 'unavailable'
    (new / 'calibration_inputs/rows.npz').write_bytes(b'broken')
    assert 'error' in compare(ref, new, ['calibration_inputs'])['studies']['calibration_inputs']['files']['rows.npz']


def test_cli_never_overwrites(tmp_path, monkeypatch):
    output = tmp_path / 'report.json'
    output.write_text('keep')
    rerun = tmp_path / 'rerun'
    rerun.mkdir()
    monkeypatch.setattr('sys.argv', ['compare', '--rerun', str(rerun), '--output', str(output)])
    with pytest.raises(FileExistsError):
        main()
    assert output.read_text() == 'keep'


def test_rejects_self_nested_symlink_hardlink_and_empty(tmp_path):
    from scripts.compare_dimer_rerun import validate_inputs
    a, b = tmp_path / 'a', tmp_path / 'b'
    (a / 'window').mkdir(parents=True)
    (b / 'window').mkdir(parents=True)
    link = tmp_path / 'alias'
    link.symlink_to(a, target_is_directory=True)
    for left, right, studies in [(a, a, ['window']), (a, link, ['window']),
                                  (a, a / 'nested', ['window']), (a, b, [])]:
        with pytest.raises(ValueError):
            validate_inputs(left, right, studies)
    with pytest.raises(ValueError, match='output'):
        validate_inputs(a, b, ['window'], b / 'report.json')
    left = a / 'window' / 'seed.npz'
    left.write_bytes(b'data')
    (b / 'window' / 'seed.npz').hardlink_to(left)
    with pytest.raises(ValueError, match='share a file'):
        validate_inputs(a, b, ['window'])


def test_manifest_only_exceptions_and_digest_mismatch(tmp_path):
    ref, new = tmp_path / 'ref', tmp_path / 'new'
    for root in (ref, new):
        (root / 'probe').mkdir(parents=True)
    (ref / 'probe/config.json').write_text(json.dumps({'elapsed_seconds': 1, 'source_sha256': 'a'}))
    (new / 'probe/config.json').write_text(json.dumps({'elapsed_seconds': 2, 'source_sha256': 'b'}))
    (ref / 'probe/metrics.json').write_text(json.dumps({'elapsed_seconds': 1}))
    (new / 'probe/metrics.json').write_text(json.dumps({'elapsed_seconds': 2}))
    files = compare(ref, new, ['probe'])['studies']['probe']['files']
    assert files['config.json']['metadata_differences'] == ['/elapsed_seconds: value']
    assert files['config.json']['digest_differences'] == ['/source_sha256: value']
    assert files['metrics.json']['differences'] == ['/elapsed_seconds: value']


def test_scientific_parent_and_digest_proofs(tmp_path):
    import hashlib

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for i, root in enumerate(roots):
        inp = root / 'calibration_inputs'
        training = root / 'calibration_training'
        inp.mkdir(parents=True)
        training.mkdir()
        rows = inp / 'rows.npz'
        np.savez(rows, fit_raw=[1.0], runtime_seconds=[float(i)])
        (inp / 'manifest.json').write_text(json.dumps({'raw_archive_sha256': sha(rows)}))
        (training / 'manifest.json').write_text(json.dumps({
            'input_fit_archive_sha256': sha(rows),
            'input_manifest_sha256': sha(inp / 'manifest.json'),
        }))
    both = ['calibration_training', 'calibration_inputs']
    result = compare(*roots, both)
    assert result['status'] == 'different'
    assert result['scientific_status'] == 'match'
    assert all(x['verified'] for x in result['integrity_checks'])
    assert compare(*roots, ['calibration_training'])['scientific_status'] == 'different'
    child = roots[1] / 'calibration_training/manifest.json'
    manifest = json.loads(child.read_text())
    manifest['input_manifest_sha256'] = '0' * 64
    child.write_text(json.dumps(manifest))
    assert compare(*roots, both)['scientific_status'] == 'different'
    manifest['input_manifest_sha256'] = sha(roots[1] / 'calibration_inputs/manifest.json')
    child.write_text(json.dumps(manifest))
    np.savez(roots[1] / 'calibration_inputs/rows.npz', fit_raw=[1.1], runtime_seconds=[1.])
    assert compare(*roots, both)['scientific_status'] == 'different'


def test_scientific_flag_changes_only_exit_status(tmp_path, monkeypatch):
    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for i, root in enumerate(roots):
        (root / 'window').mkdir(parents=True)
        np.savez(root / 'window/data.npz', fit_seconds=[float(i)], truth=[1.0])
    base = ['compare', '--reference', str(roots[0]), '--rerun', str(roots[1]),
            '--study', 'window']
    monkeypatch.setattr('sys.argv', base + ['--output', str(tmp_path / 'strict.json')])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    monkeypatch.setattr('sys.argv', base + ['--scientific', '--output', str(tmp_path / 'science.json')])
    main()
    report = json.loads((tmp_path / 'science.json').read_text())
    assert report['status'] == 'different'
    assert report['scientific_status'] == 'match'


def test_equal_but_forged_local_digest_is_rejected(tmp_path):
    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for root in roots:
        folder = root / 'calibrated'
        folder.mkdir(parents=True)
        np.savez(folder / 'control.npz', value=[1.0])
        (folder / 'manifest.json').write_text(json.dumps({
            'raw_archive_sha256': {'control.npz': '0' * 64}}))
    report = compare(*roots, ['calibrated'])
    assert report['scientific_status'] == 'different'
    assert report['integrity_status'] == 'failed'


def test_empty_inputs_and_invalid_json_fail(tmp_path):
    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for root in roots:
        (root / 'calibrated').mkdir(parents=True)
    report = compare(*roots, ['calibrated'])
    assert (report['status'], report['scientific_status'], report['integrity_status']) == (
        'different', 'different', 'failed')
    for root in roots:
        np.savez(root / 'calibrated/control.npz')
        (root / 'calibrated/manifest.json').write_text('[]')
    report = compare(*roots, ['calibrated'])
    assert report['scientific_status'] == 'different'
    assert 'error' in report['studies']['calibrated']['files']['control.npz']
    assert 'error' in report['studies']['calibrated']['files']['manifest.json']


def test_manifest_paths_cannot_escape_or_point_to_unregistered_files(tmp_path):
    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for root in roots:
        folder = root / 'calibrated'
        folder.mkdir(parents=True)
        np.savez(folder / 'control.npz', x=[1])
    for target in ('../../secret', '/tmp/secret', 'unknown.npz'):
        for root in roots:
            (root / 'calibrated/manifest.json').write_text(json.dumps({
                'raw_sha256': {target: '0' * 64}}))
        assert compare(*roots, ['calibrated'])['integrity_status'] == 'failed'
    for root in roots:
        folder = root / 'calibrated'
        (folder / 'control.npz').unlink()
        (folder / 'control.npz').symlink_to(tmp_path / 'outside.npz')
        (folder / 'manifest.json').write_text(json.dumps({
            'raw_sha256': {'control.npz': '0' * 64}}))
    np.savez(tmp_path / 'outside.npz', x=[1])
    # The samefile guard rejects both aliases before any manifest path is read.
    with pytest.raises(ValueError):
        compare(*roots, ['calibrated'])


def test_bath_proof_works_without_git(tmp_path, monkeypatch):
    import scripts.compare_dimer_rerun as module

    snapshot = (module.ROOT / 'src/physics/kondo_bath.py').read_bytes()
    archived = (module.ROOT / 'notes/research_20261215/bath_sources/'
                'kondo_bath_58ecb0e.txt').read_bytes()
    assert {module.digest(snapshot), module.digest(archived)} == module.BATH_HASHES
    source = tmp_path / 'src/physics/kondo_bath.py'
    frozen = (tmp_path / 'experiments/results/kondo_physics_comparison_20261213/'
              'source_snapshot/src/physics/kondo_bath.py')
    source.parent.mkdir(parents=True)
    frozen.parent.mkdir(parents=True)
    archive = tmp_path / 'notes/research_20261215/bath_sources/kondo_bath_58ecb0e.txt'
    archive.parent.mkdir(parents=True)
    source.write_bytes(snapshot)
    frozen.write_bytes(snapshot)
    archive.write_bytes(archived)
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module.subprocess, 'check_output',
                        lambda *args, **kwargs: pytest.fail('git should not be called'))
    assert module.bath_proof()
    archive.write_bytes(archived + b'\n# tampered\n')
    assert not module.bath_proof()
    archive.write_bytes(snapshot)
    assert not module.bath_proof()
    archive.unlink()
    assert not module.bath_proof()


def test_manifest_symlink_escape_is_rejected(tmp_path):
    import hashlib

    roots = [tmp_path / 'reference', tmp_path / 'rerun']
    for i, root in enumerate(roots):
        folder = root / 'calibrated'
        folder.mkdir(parents=True)
        outside = tmp_path / f'outside-{i}.npz'
        np.savez(outside, x=[1])
        (folder / 'control.npz').symlink_to(outside)
        checksum = hashlib.sha256(outside.read_bytes()).hexdigest()
        (folder / 'manifest.json').write_text(json.dumps({
            'raw_sha256': {'control.npz': checksum}}))
    report = compare(*roots, ['calibrated'])
    assert report['status'] == 'different'
    assert report['integrity_status'] == 'failed'
