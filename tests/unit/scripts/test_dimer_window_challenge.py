import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_window_challenge as challenge
from src.evaluation.dimer_prefix import window_from_counts


class Model:
    def __init__(self):
        self.inputs = []

    def predict(self, window, time, horizon):
        self.inputs.append((window.copy(), time, horizon))
        return SimpleNamespace(t_decoh_predicted=55.)


def test_predictors_receive_only_windows_and_fallback(monkeypatch):
    seen = []
    def failed(window):
        seen.append(window.copy())
        return SimpleNamespace(J=np.nan, k=np.nan, threshold=np.nan, objective=np.nan,
                               signal_strength=0., success=False, status='failure',
                               iterations=2, retries=1)
    monkeypatch.setattr(challenge, 'fit_window', failed)
    models = {arm: [Model() for _ in range(3)] for arm in ('large3200', 'control480')}
    settings = {'large3200': {'median': 80., 'cap': 200., 'selected': {}},
                'control480': {'median': 65., 'cap': 180., 'selected': {}}}
    def physical(window, time, selected):
        assert window.shape == (1, 20, 15) and time.tolist() == [20.]
        return np.array([70.]), np.array([True])
    frozen = {'models': models, 'settings': settings, 'physical_prediction': physical}
    windows = np.ones((2, 20, 15), dtype=np.float32)
    result = challenge.infer_windows(windows, frozen)
    assert len(seen) == 2 and all(x.shape == (20, 15) for x in seen)
    assert result['fit_fallback'].tolist() == [True, True]
    assert np.isnan(result['fit_raw']).all()
    np.testing.assert_array_equal(result['window_fit'], [80., 80.])
    for group in models.values():
        for model in group:
            assert all(x.shape == (20, 15) and t == 20. and h == 1.
                       for x, t, h in model.inputs)


def _scoring_data():
    return {'continuous': np.array([0., 10., 20.]), 'grid': np.array([0., 10., 20.]),
            'continuous_defined': np.array([True, True, False]),
            'continuous_censored': np.array([False, True, False]),
            'grid_censored': np.array([False, False, False]),
            'window_fit': np.array([2., 1000., 1000.]),
            'large3200': np.array([[-3., 0., 3.], [100., 100., 100.], [50., 50., 50.]])}


def test_bootstrap_paired_individual_losses_and_censoring():
    data = _scoring_data()
    result = challenge.bootstrap_delta([data], 'continuous', draws=100)
    # First row only; mean of three losses is 2, despite mean prediction 0.
    assert result['estimate'] == pytest.approx(0.)
    assert result['percentile_95'] == pytest.approx([0., 0.])
    ensemble = challenge.bootstrap_delta([data], 'continuous', draws=100,
                                         reference='prediction_ensemble')
    assert ensemble['estimate'] == pytest.approx(2.)
    data['physics_large'] = np.array([4., 1., 1.])
    slope = challenge.bootstrap_delta([data], 'continuous', draws=100,
                                      reference='original_slope')
    assert slope['estimate'] == pytest.approx(-2.)
    assert challenge.target_mask(data, 'continuous').tolist() == [True, False, False]
    assert challenge.target_mask(data, 'grid').tolist() == [True, True, False]
    data['continuous_censored'][:] = True
    assert challenge.bootstrap_delta([data], 'continuous', draws=5)['estimate'] is None


def _minimal_archive(n):
    counts = np.full((n, 20, 9, 4), 250, dtype=np.uint16)
    data = {'case_id': np.arange(n), 'counts': counts,
            'window': np.stack([window_from_counts(row) for row in counts]),
            'parameters': np.tile([.8, 0., 1., .1, 1.], (n, 1)),
            'continuous': np.full(n, 30.), 'grid': np.full(n, 30.),
            'fit_raw': np.full(n, 50.), 'fit_J': np.full(n, .8), 'fit_k': np.full(n, .5),
            'initial_coherence': np.ones(n), 'threshold_exposure': np.full(n, 30.),
            'fit_objective': np.ones(n), 'fit_signal_strength': np.ones(n),
            'fit_seconds': np.ones(n), 'fit_iterations': np.ones(n, dtype=int),
            'fit_retries': np.zeros(n, dtype=int), 'fit_status': np.full(n, 'converged')}
    for key in ('continuous_censored', 'continuous_undefined', 'continuous_early',
                'grid_censored', 'grid_early', 'low_initial_coherence', 'fit_fallback'):
        data[key] = np.zeros(n, dtype=bool)
    data['continuous_defined'] = np.ones(n, dtype=bool)
    data['fit_success'] = np.ones(n, dtype=bool)
    for key in challenge.METHODS:
        data[key] = np.full(n, 50.)
    data['large3200'] = data['control480'] = np.full((n, 3), 50.)
    return data


def _settings():
    return {'large3200': {'median': 50., 'cap': 200.},
            'control480': {'median': 60., 'cap': 180.}}


def test_raw_hash_and_count_window_validation(tmp_path):
    data = _minimal_archive(32)
    archive_path = tmp_path/'seed_152641.npz'
    np.savez_compressed(archive_path, **data)
    manifest_path = tmp_path/'manifest.json'
    manifest = {'phase': 'pilot', 'seeds': [152641], 'n_per_seed': 32,
                'raw_sha256': {archive_path.name: challenge.digest(archive_path)},
                'settings': _settings(), 'feature_names': list(challenge.PAULI_NAMES),
                'prior_family': {'state': 'Haar'},
                'observation': {'times': list(range(20)), 'prediction_time': 20.,
                                'settings_per_time': 9, 'outcomes_per_setting': 4,
                                'shots_per_setting': 1000, 'features': 15}}
    manifest_path.write_text(json.dumps(manifest))
    _, loaded = challenge.validated_arrays(tmp_path)
    assert len(loaded[152641]['case_id']) == 32
    archive_path.write_bytes(archive_path.read_bytes()+b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        challenge.validated_arrays(tmp_path)
    data['counts'][0, 0, 0, 0] += 1
    np.savez_compressed(archive_path, **data)
    manifest['raw_sha256'][archive_path.name] = challenge.digest(archive_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        challenge.validated_arrays(tmp_path)


def test_invalid_labels_and_fit_flags_are_rejected():
    for field, value in [('continuous', np.nan), ('continuous_censored', True),
                         ('continuous_early', True), ('grid_early', True),
                         ('fit_fallback', True), ('fit_raw', 250.),
                         ('parameters', np.array([.8, 0., .4, .1, 1.]))]:
        data = _minimal_archive(3)
        data[field][0] = value
        with pytest.raises(ValueError):
            challenge.validate_case_arrays(data, 3, _settings())
    data = _minimal_archive(3)
    data['continuous_defined'][0] = False
    data['continuous_undefined'][0] = True
    data['continuous'][0] = np.nan
    data['threshold_exposure'][0] = np.nan
    challenge.validate_case_arrays(data, 3, _settings())
    data['continuous_censored'][0] = True
    with pytest.raises(ValueError):
        challenge.validate_case_arrays(data, 3, _settings())


def test_output_scope_allows_new_readout_subdirectories(monkeypatch, capsys):
    import sys
    called = []
    monkeypatch.setattr(challenge, 'run', lambda phase, out: called.append((phase, out)))
    allowed = 'experiments/results/dimer_readout_20261215/new-run'
    monkeypatch.setattr(sys, 'argv', ['runner', '--phase', 'pilot', '--out', allowed])
    challenge.main()
    assert called[0][1].as_posix() == allowed
    monkeypatch.setattr(sys, 'argv', ['runner', '--phase', 'pilot', '--out',
                                     'experiments/results/kondo_initial_size_20261213/new-run'])
    with pytest.raises(SystemExit) as exc:
        challenge.main()
    assert exc.value.code == 2
    assert 'outside legacy results' in capsys.readouterr().err
