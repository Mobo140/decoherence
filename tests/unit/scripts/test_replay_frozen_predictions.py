import numpy as np
import pytest
from types import SimpleNamespace

from scripts import replay_frozen_predictions as replay
from scripts.replay_frozen_predictions import (STUDIES, archive, comparison,
                                                predict, preflight)


@pytest.mark.parametrize('name', STUDIES)
def test_manifests_and_frozen_files_are_authenticated(name):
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


def test_critical_inference_code_tampering_is_rejected(monkeypatch):
    original = replay.digest
    monkeypatch.setattr(replay, 'digest', lambda p: 'bad' if p.as_posix().endswith('/src/models/lstm.py') else original(p))
    with pytest.raises(ValueError, match='lstm.py'):
        preflight(STUDIES[0])


def test_known_commit_simulator_is_allowed_but_unknown_is_rejected(monkeypatch):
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
