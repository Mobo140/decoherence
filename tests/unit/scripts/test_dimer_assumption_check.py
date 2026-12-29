import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_assumption_check as study


def test_predictors_receive_windows_only(monkeypatch):
    seen = []
    def infer(windows, frozen):
        seen.append((windows.copy(), frozen))
        return {'window_fit': np.arange(len(windows), dtype=float),
                'large3200': np.ones((len(windows), 3))}
    monkeypatch.setattr(study.challenge, 'infer_windows', infer)
    windows = np.zeros((2, 3, 20, 15), dtype=np.float32)
    result = study.infer_only_windows(windows, {'model': 'only'})
    assert len(seen) == 1 and seen[0][0].shape == (6, 20, 15)
    assert result['window_fit'].shape == (2, 3)
    assert result['large3200'].shape == (2, 3, 3)
    with pytest.raises(ValueError):
        study.infer_only_windows(np.zeros((2, 3, 20, 16)), {})


def test_paired_contrast_uses_mean_individual_losses_and_matched_masks():
    truth = np.zeros((2, 3))
    data = {'continuous': truth, 'continuous_defined': np.ones((2, 3), dtype=bool),
            'continuous_censored': np.zeros((2, 3), dtype=bool),
            'window_fit': np.tile([2., 3., 4.], (2, 1)),
            'window_fit_raw': np.tile([2., 3., 4.], (2, 1)),
            'physics_large': np.zeros((2, 3)), 'median_large': np.zeros((2, 3)),
            'large3200': np.tile(np.array([[[-3., 0, 3.], [-3., 0, 3.], [-2., 0, 2.]]]), (2, 1, 1)),
            'control480': np.zeros((2, 3, 3))}
    data['continuous_censored'][1, 1] = True
    mask = study.paired_mask(data)
    assert mask.tolist() == [True, False]
    loss = study.losses(data, mask)
    nominal = loss['window_fit'][0, 0] - loss['large3200_mean_individual_loss'][0, 0]
    dephasing = loss['window_fit'][0, 2] - loss['large3200_mean_individual_loss'][0, 2]
    assert nominal == pytest.approx(0.)
    assert dephasing-nominal == pytest.approx(8/3)
    # Ensemble prediction is zero, so it differs from mean individual loss.
    assert loss['large3200_prediction_ensemble'][0, 0] == 0
    assert study.paired_interval([np.array([dephasing-nominal])], draws=30)['percentile_95'] == pytest.approx([8/3, 8/3])


def test_generation_requires_matched_parameters(monkeypatch):
    import sys
    params = SimpleNamespace(J=.8, x=1., k=.5, s=.1, tau=1.)
    other = SimpleNamespace(J=.9, x=1., k=.5, s=.1, tau=1.)
    fake = {name: SimpleNamespace(parameters=(other if name == 'impure' else params))
            for name in study.ARMS}
    monkeypatch.setitem(sys.modules, 'src.evaluation.dimer_stress',
                        SimpleNamespace(generate_matched_cases=lambda seed, index: fake))
    with pytest.raises(ValueError, match='parameters differ'):
        study.generate_arrays(1, 1)


def test_hash_and_per_arm_validation(tmp_path, monkeypatch):
    n = 12
    monkeypatch.setattr(study.challenge, 'validate_case_arrays', lambda data, n, settings: None)
    data = {'case_id': np.arange(n), 'parameters': np.zeros((n, 5)),
            'counts': np.zeros((n, 3, 20, 9, 4), dtype=int),
            'window': np.zeros((n, 3, 20, 15)),
            'continuous_defined': np.ones((n, 3), dtype=bool),
            'continuous_censored': np.zeros((n, 3), dtype=bool),
            'continuous': np.ones((n, 3)), 'threshold_exposure': np.ones((n, 3))}
    path = tmp_path/'seed_152721.npz'
    np.savez_compressed(path, **data)
    manifest = {'schema_version': 2, 'feature_names': list(study.challenge.PAULI_NAMES),
                'prior_family': {'state_nominal': 'Haar'}, 'phase': 'pilot', 'seeds': [152721], 'arms': list(study.ARMS), 'n_per_seed': n,
                'raw_sha256': {path.name: study.digest(path)}, 'settings': {},
                'observation': {'times': list(range(20)), 'prediction_time': 20,
                                'settings_per_time': 9, 'shots_per_setting': 1000, 'feature_count': 15}}
    mpath = tmp_path/'manifest.json'
    mpath.write_text(json.dumps(manifest))
    study.validated_arrays(tmp_path)
    path.write_bytes(path.read_bytes()+b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        study.validated_arrays(tmp_path)
    data['continuous'][0, 1] = 1. + 5e-9
    np.savez_compressed(path, **data)
    manifest['raw_sha256'][path.name] = study.digest(path)
    mpath.write_text(json.dumps(manifest))
    study.validated_arrays(tmp_path)
    data['continuous'][0, 1] = 2.
    np.savez_compressed(path, **data)
    manifest['raw_sha256'][path.name] = study.digest(path)
    mpath.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='relative targets must match'):
        study.validated_arrays(tmp_path)


def test_stress_interface_shapes_and_matched_targets():
    data = study.generate_arrays(152721, 1)
    assert data['counts'].shape == (1, 3, 20, 9, 4)
    assert data['window'].shape == (1, 3, 20, 15)
    assert data['continuous'][0, 0] == pytest.approx(data['continuous'][0, 1], abs=1e-8, rel=0)
    assert data['continuous_defined'][0, 0] == data['continuous_defined'][0, 1]
    assert data['continuous_censored'][0, 0] == data['continuous_censored'][0, 1]


def test_within_arm_contrasts_and_changes_use_same_paired_cases():
    n = 2
    data = {'case_id': np.arange(n), 'parameters': np.tile([.8, 0., 1., .1, 1.], (n, 1)),
            'continuous': np.zeros((n, 3)), 'continuous_defined': np.ones((n, 3), dtype=bool),
            'continuous_censored': np.zeros((n, 3), dtype=bool),
            'continuous_early': np.ones((n, 3), dtype=bool), 'fit_fallback': np.zeros((n, 3), dtype=bool),
            'fit_success': np.ones((n, 3), dtype=bool), 'fit_J': np.full((n, 3), .8),
            'fit_k': np.ones((n, 3)), 'window_fit': np.tile([2., 3., 4.], (n, 1)),
            'window_fit_raw': np.tile([2., 3., 4.], (n, 1)),
            'physics_large': np.zeros((n, 3)), 'median_large': np.zeros((n, 3)),
            'large3200': np.tile(np.array([[[-3., 0, 3.], [-3., 0, 3.], [-2., 0, 2.]]]), (n, 1, 1)),
            'control480': np.zeros((n, 3, 3))}
    data['continuous_censored'][1, 1] = True
    data['window_fit'][1] = 10000
    settings = {'large3200': {'cap': 200.}, 'control480': {'cap': 180.}}
    report = study.summarize({99: data}, settings)
    assert report['per_seed']['99']['paired_n'] == 1
    nominal = report['within_arm_fit_contrasts']['nominal']['mean_individual_loss']['estimate']
    dephasing = report['within_arm_fit_contrasts']['dephasing']['mean_individual_loss']['estimate']
    change = report['contrast_change']['dephasing']['mean_individual_loss']['estimate']
    assert nominal == pytest.approx(0.)
    assert dephasing == pytest.approx(8/3)
    assert change == pytest.approx(dephasing - nominal)
    agg = report['aggregate']['arms']['nominal']
    assert agg['large3200_mean_individual']['mae'] == pytest.approx(2.)
    assert agg['large3200_prediction_ensemble']['mae'] == pytest.approx(0.)
    assert report['per_seed']['99']['diagnostics']['nominal']['fit_error_n'] == 2


def test_validator_checks_excluded_cases_before_paired_mask(tmp_path, monkeypatch):
    n = 12
    def check_all_rows(data, n_cases, settings):
        assert len(data['case_id']) == n_cases == n
        if np.any(data['counts'][:, 0, 0, 0] == 7):
            raise ValueError('bad unpaired count')
    monkeypatch.setattr(study.challenge, 'validate_case_arrays', check_all_rows)
    data = {'case_id': np.arange(n), 'parameters': np.zeros((n, 5)),
            'counts': np.zeros((n, 3, 20, 9, 4), dtype=int),
            'window': np.zeros((n, 3, 20, 15)),
            'continuous_defined': np.ones((n, 3), dtype=bool),
            'continuous_censored': np.zeros((n, 3), dtype=bool),
            'continuous': np.ones((n, 3)), 'threshold_exposure': np.ones((n, 3))}
    data['continuous_censored'][0, 2] = True
    data['threshold_exposure'][0, 2] = np.nan
    data['counts'][0, 2, 0, 0, 0] = 7
    path = tmp_path/'seed_152721.npz'
    np.savez_compressed(path, **data)
    manifest = {'schema_version': 2, 'feature_names': list(study.challenge.PAULI_NAMES),
                'prior_family': {'state_nominal': 'Haar'}, 'phase': 'pilot',
                'seeds': [152721], 'arms': list(study.ARMS), 'n_per_seed': n,
                'raw_sha256': {path.name: study.digest(path)}, 'settings': {},
                'observation': {'times': list(range(20)), 'prediction_time': 20,
                                'settings_per_time': 9, 'shots_per_setting': 1000, 'feature_count': 15}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert not study.paired_mask(data)[0]
    with pytest.raises(ValueError, match='bad unpaired count'):
        study.validated_arrays(tmp_path)
