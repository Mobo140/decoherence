import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_calibration_inputs as extraction


def source_fixture(tmp_path):
    n = 5
    windows = np.zeros((n, 20, 15), dtype=np.float32)
    for i in range(n):
        windows[i] = i / 10
    data = {'trajectory_id': np.arange(n), 'sequences': windows,
            't_decoh_abs': np.array([80., 100., 160., 120., 140.]),
            'censored': np.zeros(n, dtype=bool)}
    a, b = tmp_path/'source.npz', tmp_path/'old.npz'
    a.write_bytes(b'current authenticated source')
    b.write_bytes(b'historical authenticated source')
    return {'data': data, 'splits': {'pilot': (np.array([0, 1]), np.array([3])),
                                     'development': (np.array([0, 1, 2]), np.array([3, 4]))},
            'archive_path': a, 'historical_path': b, 'manifest_digest': 'digest',
            'verification': {'authenticated': True}}


def install_fit(monkeypatch):
    seen = []
    state = np.array([1., 1., 1., 1.], dtype=complex)/2
    raw = extraction.restored_threshold(.8, .5, state)
    def fit(window):
        assert isinstance(window, np.ndarray) and window.shape == (20, 15)
        seen.append(window.copy())
        return SimpleNamespace(J=.8, k=.5, initial_state_energy=state, threshold=raw,
                               success=True, status='converged', iterations=8, retries=0,
                               signal_strength=.5, objective=.2)
    monkeypatch.setattr(extraction, 'fit_window', fit)
    return seen, raw


def test_paired_splits_and_reuse_recomputes_training_bounds(tmp_path, monkeypatch):
    source = source_fixture(tmp_path)
    seen, raw = install_fit(monkeypatch)
    pilot, reused = extraction.extract(source, 'pilot')
    assert reused == 0 and len(seen) == 3
    assert pilot['row_index'].tolist() == [0, 1, 3]
    assert pilot['split'].tolist() == ['train', 'train', 'validation']
    np.testing.assert_array_equal(pilot['truth'], [80., 100., 120.])
    assert np.all(pilot['fit_capped'] == np.clip(raw, 20, 100))
    out = tmp_path/'pilot'
    out.mkdir()
    extraction.write_artifact(out, 'pilot', source, pilot, 0)
    manifest, verified = extraction.load_artifact(out, source)
    assert manifest['train_median'] == 90. and manifest['train_cap'] == 100.
    development, count = extraction.extract(source, 'development', verified)
    assert count == 3 and len(seen) == 5
    assert development['row_index'].tolist() == [0, 1, 2, 3, 4]
    assert development['split'].tolist() == ['train', 'train', 'train', 'validation', 'validation']
    assert np.all(development['fit_capped'] == np.clip(raw, 20, 160))
    assert np.allclose(development['threshold_reconstructed'], raw, atol=1e-8, rtol=0)


def test_reuse_detects_mutated_source_identity(tmp_path, monkeypatch):
    source = source_fixture(tmp_path)
    install_fit(monkeypatch)
    pilot, _ = extraction.extract(source, 'pilot')
    out = tmp_path/'pilot'
    out.mkdir()
    extraction.write_artifact(out, 'pilot', source, pilot, 0)
    source['data']['sequences'][0, 0, 0] = .123
    with pytest.raises(ValueError, match='window identities'):
        extraction.load_artifact(out, source)


def test_invalid_vector_uses_training_median_without_losing_row(tmp_path, monkeypatch):
    source = source_fixture(tmp_path)
    monkeypatch.setattr(extraction, 'fit_window', lambda window: SimpleNamespace(
        J=.8, k=.5, initial_state_energy=np.full(4, np.nan+0j), threshold=30.,
        success=False, status='bad', iterations=0, retries=0,
        signal_strength=0., objective=np.nan))
    rows, _ = extraction.extract(source, 'pilot')
    assert len(rows['case_id']) == 3 and not rows['fit_success'].any()
    assert np.isnan(rows['fit_raw']).all() and np.isnan(rows['state_energy']).all()
    np.testing.assert_array_equal(rows['fit_capped'], [90., 90., 90.])


def test_truth_never_passed_to_window_fit(tmp_path, monkeypatch):
    source = source_fixture(tmp_path)
    seen, _ = install_fit(monkeypatch)
    first, _ = extraction.extract(source, 'pilot')
    source['data']['t_decoh_abs'][:] += 1000
    second, _ = extraction.extract(source, 'pilot')
    assert len(seen) == 6
    np.testing.assert_array_equal(first['fit_raw'], second['fit_raw'])
    np.testing.assert_array_equal(first['state_energy'], second['state_energy'])
    assert not np.array_equal(first['truth'], second['truth'])


def test_reuse_allows_only_authenticated_bath_versions_with_same_function(tmp_path, monkeypatch):
    source = source_fixture(tmp_path)
    source['verification'] = {'manifest_matches_pinned_commit': True}
    current = extraction.digest(extraction.ROOT/'src/physics/kondo_bath.py')
    source['allowed_kondo_hashes'] = {current, 'authenticated-other'}
    install_fit(monkeypatch)
    rows, _ = extraction.extract(source, 'pilot')
    out = tmp_path/'pilot'
    out.mkdir()
    extraction.write_artifact(out, 'pilot', source, rows, 0)
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['kondo_bath_file_sha256'] = 'authenticated-other'
    manifest_path.write_text(json.dumps(manifest))
    extraction.load_artifact(out, source)
    manifest['kondo_bath_file_sha256'] = 'untrusted'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='provenance'):
        extraction.load_artifact(out, source)
    manifest['kondo_bath_file_sha256'] = 'authenticated-other'
    manifest['bath_rate_source_sha256'] = 'wrong-function'
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='provenance'):
        extraction.load_artifact(out, source)
