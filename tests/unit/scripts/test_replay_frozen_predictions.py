import json
import numpy as np
import pytest
from types import SimpleNamespace

from scripts import replay_frozen_predictions as replay
from scripts.replay_frozen_predictions import (STUDIES, archive, comparison,
                                                predict, preflight)


@pytest.mark.parametrize('name', STUDIES)
def test_manifests_and_frozen_files_are_authenticated(name):
    if not any((replay.ROOT / 'experiments/results' / study / 'evidence_manifest.json').exists()
               for study in STUDIES):
        pytest.skip('Original evidence archives are not included in this checkout')
    root, design, manifest, status = preflight(name)
    assert status['manifest_matches_pinned_commit']
    assert status['authenticated_files'] > 40
    assert 'design.json' in manifest
    assert design['model_seeds']
    with pytest.raises(ValueError, match='not authenticated'):
        archive(root, manifest, 'not-in-evidence.npz')


def test_predictor_receives_only_window_time_and_horizon():
    class Predictor:
        def predict(self, window, time, horizon):
            assert window.shape == (2, 3)
            assert horizon == 1
            return SimpleNamespace(t_decoh_predicted=time+1)
    result = predict(Predictor(), np.zeros((2, 2, 3)), [2., 3.])
    np.testing.assert_array_equal(result, [3, 4])


def test_comparison_counts_tolerance_and_shape():
    result = comparison([1., 2.], [1., 2.00001])
    assert result['n'] == 2 and result['over_1e-6'] == 1
    with pytest.raises(ValueError):
        comparison([1., 2.], [1.])
    with pytest.raises(ValueError):
        comparison([np.nan], [1.])


@pytest.fixture
def synthetic_preflight(tmp_path, monkeypatch):
    """A pinned manifest and independent source files without saved studies."""
    name = STUDIES[0]
    root = tmp_path / 'experiments/results' / name
    root.mkdir(parents=True)
    source_files = {
        'src/models/lstm.py': b'frozen inference source\n',
        'src/blocks/runner.py': b'frozen simulator source\n',
    }
    for path, content in source_files.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    design = {'model_seeds': [123], 'implementation_sha256': {
        path: replay.digest(tmp_path / path) for path in source_files}}
    (root / 'design.json').write_text(json.dumps(design))
    np.savez(root / 'data.npz', observed=np.array([1., 2.]))
    manifest = {filename: replay.digest(root / filename)
                for filename in ('design.json', 'data.npz')}
    (root / 'evidence_manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(replay, 'ROOT', tmp_path)
    monkeypatch.setitem(replay.MANIFEST_SHA256, name, replay.digest(root / 'evidence_manifest.json'))
    return name, root, manifest


def test_synthetic_preflight_checks_pinned_manifest_and_artifacts(synthetic_preflight):
    name, root, manifest = synthetic_preflight
    _, design, actual, status = preflight(name)
    assert design['model_seeds'] == [123]
    assert actual == manifest
    assert status['authenticated_files'] == 2
    np.testing.assert_array_equal(archive(root, manifest, 'data.npz')['observed'], [1., 2.])
    with pytest.raises(ValueError, match='not authenticated'):
        archive(root, manifest, 'unexpected.npz')
    (root / 'data.npz').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='frozen artifacts missing or changed'):
        preflight(name)
    (root / 'evidence_manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest differs from pinned digest'):
        preflight(name)


def test_critical_inference_code_tampering_is_rejected(monkeypatch, synthetic_preflight):
    original = replay.digest
    monkeypatch.setattr(replay, 'digest', lambda p: 'bad' if p.as_posix().endswith('/src/models/lstm.py') else original(p))
    with pytest.raises(ValueError, match='lstm.py'):
        preflight(STUDIES[0])


def test_known_commit_simulator_is_allowed_but_unknown_is_rejected(monkeypatch, synthetic_preflight):
    original = replay.digest
    name = 'src/blocks/runner.py'
    monkeypatch.setattr(replay, 'digest', lambda p: replay.COMMIT_NON_INFERENCE[name]
                        if p.as_posix().endswith('/'+name) else original(p))
    _, _, _, status = preflight(STUDIES[0])
    assert {'path': name, 'version': 'commit'} in status['non_inference_source_mismatches']
    monkeypatch.setattr(replay, 'digest', lambda p: 'unknown'
                        if p.as_posix().endswith('/'+name) else original(p))
    with pytest.raises(ValueError, match='runner.py'):
        preflight(STUDIES[0])


def test_output_inside_results_is_rejected_before_loading(monkeypatch):
    monkeypatch.setattr('sys.argv', ['replay', '--output', str(replay.ROOT/'experiments/results/unsafe.json')])
    monkeypatch.setattr(replay, 'preflight', lambda name: pytest.fail('must reject before preflight'))
    with pytest.raises(SystemExit):
        replay.main()
