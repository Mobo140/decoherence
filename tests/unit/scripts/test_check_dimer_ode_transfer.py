from types import SimpleNamespace

import numpy as np
import pytest

from scripts.check_dimer_ode_transfer import compare_controls, physical_fit, summarize, validate_cohort


def fixture_cohort(n=4):
    data = {'windows': np.zeros((n, 20, 15), np.float32), 'trajectory_id': np.arange(n),
            'crossing': np.array([21., 40., 100., 800.]),
            'censored': np.array([False, False, False, True]),
            'times': np.full(n, 20.), 'end': np.full(n, 800.)}
    controls = {'physics_large3200': np.full(n, 60.), 'physics_control480': np.full(n, 50.),
                'median_large3200': np.full(n, 70.), 'median_control480': np.full(n, 40.)}
    preds = [{**{k: data[k].copy() for k in ('trajectory_id', 'crossing', 'censored', 'times')},
              **controls, 'large3200': np.full(n, 55.+i), 'control480': np.full(n, 45.+i)} for i in range(3)]
    settings = {'large3200': {'median': 70., 'cap': 200., 'selected': {'arm': 'large'}},
                'control480': {'median': 40., 'cap': 180., 'selected': {'arm': 'control'}}}
    return data, preds, settings


def test_cohort_matches_all_rows_and_rejects_mismatch():
    data, preds, settings = fixture_cohort()
    caps = {k:v['cap'] for k,v in settings.items()}
    validate_cohort(data, preds, 4, caps)
    preds[1]['trajectory_id'][0] = 8
    with pytest.raises(ValueError, match='trajectory_id mismatch'):
        validate_cohort(data, preds, 4, caps)


def test_control_replay_checks_all_archived_model_copies():
    data, preds, settings = fixture_cohort()
    def slope(windows, times, selected):
        value = 60. if selected['arm'] == 'large' else 50.
        return np.full(len(times), value), np.ones(len(times), bool)
    result = compare_controls(data, preds, settings, slope)
    assert np.all(result['physics_large3200'] == 60)
    preds[2]['physics_control480'] = np.full(4, 51.)
    with pytest.raises(ValueError, match='physics_control480'):
        compare_controls(data, preds, settings, slope)


def test_fit_preserves_raw_capping_and_median_fallback():
    result = SimpleNamespace(J=.8, k=.5, threshold=500., objective=.1, signal_strength=.2,
                             status='ok', iterations=10, retries=0, success=True)
    capped = physical_fit(np.zeros((20,15)), 70., 200., fitter=lambda x: result)
    assert capped['raw'] == 500. and capped['capped'] == 200. and not capped['fallback']
    def failed(_):
        raise ValueError('bad input')
    fallback = physical_fit(np.zeros((20,15)), 70., 200., fitter=failed)
    assert fallback['fallback'] and fallback['raw'] == fallback['capped'] == 70.
    assert fallback['status'].startswith('exception:')


def test_summary_uses_paired_known_rows_and_mean_individual_losses():
    data, preds, _ = fixture_cohort()
    row = {'trajectory_id': data['trajectory_id'], 'grid': data['crossing'],
           'grid_censored': data['censored'],
           'window_fit': np.full(4, 60.), 'window_fit_raw': np.full(4, 70.),
           'physics_large': np.full(4, 50.), 'median_large': np.full(4, 70.),
           'fit_fallback': np.zeros(4,bool),
           'large3200': np.column_stack([p['large3200'] for p in preds]),
           'control480': np.column_stack([p['control480'] for p in preds])}
    summary = summarize({123: row})
    assert summary['per_cohort']['123']['known'] == 3
    truth = row['grid'][:3]
    expected = np.mean(abs(row['window_fit'][:3]-truth) - np.mean(abs(row['large3200'][:3]-truth[:,None]), axis=1))
    assert summary['paired']['capped_minus_mean_individual_loss']['estimate'] == pytest.approx(expected)


def test_read_only_summary_recomputes_grid_metrics_without_fitting(tmp_path, monkeypatch):
    import json
    import scripts.check_dimer_ode_transfer as replay
    data, preds, settings = fixture_cohort()
    root = tmp_path/'frozen'
    out = tmp_path/'out'
    root.mkdir()
    out.mkdir()
    (root/'evidence_manifest.json').write_text('{}')
    seed = 123
    models = [1, 2, 3]
    files = ['development.npz', 'physical_selection.json', 'design.json', f'test_inputs_{seed}.npz']
    files += [f'predictions_{seed}_{m}.npz' for m in models]
    for name in files:
        (root/name).write_bytes(name.encode())
    manifest = {name: replay.digest(root/name) for name in files}
    design = {'test_seeds': [seed], 'model_seeds': models, 'n_test_per_cohort': 4}
    lookup = {f'test_inputs_{seed}.npz': data, 'development.npz': {}}
    lookup.update({f'predictions_{seed}_{m}.npz': pred for m,pred in zip(models,preds)})
    monkeypatch.setattr(replay, 'preflight', lambda _: (root, design, manifest, {}))
    monkeypatch.setattr(replay, 'archive', lambda _, __, name: lookup[name])
    monkeypatch.setattr(replay, 'training_settings', lambda *_: settings)
    monkeypatch.setattr(replay, 'fit_window', lambda *_: pytest.fail('must not refit'))
    row = {'trajectory_id': data['trajectory_id'], 'grid': data['crossing'],
           'grid_censored': data['censored'], 'times': data['times'], 'end': data['end'],
           'window_fit': np.full(4, 60.), 'window_fit_raw': np.full(4, 60.),
           'fit_threshold': np.full(4, 60.), 'fit_success': np.ones(4,bool),
           'fit_status': np.full(4, 'converged'), 'fit_fallback': np.zeros(4,bool),
           'physics_large': np.full(4, 60.), 'median_large': np.full(4, 70.),
           'large3200': np.column_stack([pred['large3200'] for pred in preds]),
           'control480': np.column_stack([pred['control480'] for pred in preds])}
    np.savez_compressed(out/f'cohort_{seed}.npz', **row)
    summary = replay.summarize({seed: row})
    summary.update({'schema': 'dimer_ode_grid_v1', 'evidence_manifest_sha256': replay.digest(root/'evidence_manifest.json'),
                    'settings': {k: {'median': v['median'], 'cap': v['cap']} for k,v in settings.items()},
                    'test_seeds': [seed], 'model_seeds': models, 'input_sha256': manifest,
                    'cohort_sha256': {f'cohort_{seed}.npz': replay.digest(out/f'cohort_{seed}.npz')}, 'n_total': 4})
    (out/'summary.json').write_text(json.dumps(summary))
    assert replay.summarize_saved(out)['metrics_match_saved']
    summary['aggregate']['window_fit'] += 1
    (out/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='saved metrics mismatch'):
        replay.summarize_saved(out)
