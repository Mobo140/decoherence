#!/usr/bin/env python3
"""Fresh prefix-only dimer challenge against authenticated frozen forecasters.

Pilot: ``python -m scripts.dimer_window_challenge --phase pilot --out NEW_DIR``.
``--summarize DIR`` validates raw hashes and structure and prints fresh metrics.
The final phase is declared here but should only be run after protocol freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import j0
import torch

from src.data.kondo_physics_features import PAULI_NAMES
from src.evaluation.dimer_prefix import generate_case, window_from_counts
from src.evaluation.dimer_window_fit import fit_window
from scripts.replay_frozen_predictions import STUDIES, archive, preflight

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (152641,), 'final': (152651, 152652, 152653)}
N_PER_SEED = {'pilot': 32, 'final': 200}
BOOTSTRAP_SEED = 152659
MODEL_COUNT = 3
METHODS = ('window_fit', 'window_fit_raw', 'physics_large', 'median_large')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen():
    """Authenticate artifacts before importing a pickle loader or loading models."""
    root, design, manifest, verification = preflight(STUDIES[1])
    from src.persistence.stores import PickleModelStore
    from scripts.kondo_initial_window import physical_prediction

    data = archive(root, manifest, 'development.npz')
    if 'physical_selection.json' not in manifest:
        raise ValueError('physical selection is not authenticated')
    selections = json.loads((root/'physical_selection.json').read_text())
    metadata = json.loads(str(data['metadata']))
    model_seeds = tuple(design['model_seeds'])
    if len(model_seeds) != MODEL_COUNT:
        raise ValueError('expected three frozen model initializations')
    store = PickleModelStore(root/'models')
    models, settings, checkpoint_hashes = {}, {}, {}
    for arm in ('large3200', 'control480'):
        train = data['train_idx'] if arm == 'large3200' else np.asarray(metadata['control_train_indices'])
        median = float(np.median(data['t_decoh_abs'][train]))
        cap = float(np.max(data['t_decoh_abs'][train]))
        selected = selections[arm]['selected']
        if abs(median-selected['median']) > 1e-6 or abs(cap-selected['cap']) > 1e-6:
            raise ValueError('selection does not match authenticated training data')
        settings[arm] = {'median': median, 'cap': cap, 'selected': selected}
        models[arm] = []
        for seed in model_seeds:
            name = f'{arm}_{seed}'
            for filename in (f'models/{name}.pt', f'models/{name}_kind.json'):
                if filename not in manifest:
                    raise ValueError(f'checkpoint is not authenticated: {filename}')
                checkpoint_hashes[filename] = digest(root/filename)
            model = store.load(name)
            if not np.isclose(model.t_max, cap, rtol=0, atol=1e-6):
                raise ValueError('model cap does not match own training data')
            models[arm].append(model)
    return {'models': models, 'settings': settings, 'model_seeds': model_seeds,
            'physical_prediction': physical_prediction,
            'verification': verification, 'checkpoint_sha256': checkpoint_hashes,
            'evidence_manifest_sha256': digest(root/'evidence_manifest.json')}


def generate_arrays(seed, n):
    """Generate every case without giving its hidden fields to any predictor."""
    cases = [generate_case(seed, i) for i in range(n)]
    p = [case.parameters for case in cases]
    label = [case.labels for case in cases]
    return {
        'case_id': np.arange(n, dtype=np.int32),
        'counts': np.asarray([c.counts for c in cases], dtype=np.uint16),
        'window': np.asarray([c.window for c in cases], dtype=np.float32),
        'parameters': np.asarray([[v.J, v.x, v.k, v.s, v.tau] for v in p]),
        'continuous': np.asarray([v.continuous for v in label]),
        'continuous_censored': np.asarray([v.continuous_censored for v in label], dtype=bool),
        'continuous_defined': np.asarray([v.continuous_defined for v in label], dtype=bool),
        'continuous_undefined': np.asarray([not v.continuous_defined for v in label], dtype=bool),
        'continuous_early': np.asarray([v.continuous_defined and not v.continuous_censored and v.continuous <= 20 for v in label], dtype=bool),
        'grid': np.asarray([v.grid for v in label]),
        'grid_censored': np.asarray([v.grid_censored for v in label], dtype=bool),
        'grid_early': np.asarray([not v.grid_censored and v.grid <= 20 for v in label], dtype=bool),
        'low_initial_coherence': np.asarray([v.low_initial_coherence for v in label], dtype=bool),
        'initial_coherence': np.asarray([v.initial_coherence for v in label]),
        'threshold_exposure': np.asarray([v.threshold_exposure for v in label]),
    }


def predict_window(window, frozen):
    """Run every predictor on a single measured window, with no hidden inputs."""
    x = np.asarray(window, dtype=np.float32)
    if x.shape != (20, 15) or not np.isfinite(x).all():
        raise ValueError('predictor requires a finite (20, 15) window')
    large = frozen['settings']['large3200']
    start = perf_counter()
    try:
        fit = fit_window(x.copy())
        valid = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
        result = {'fit_J': fit.J, 'fit_k': fit.k, 'fit_raw': fit.threshold,
                  'fit_objective': fit.objective, 'fit_signal_strength': fit.signal_strength,
                  'fit_success': valid, 'fit_status': fit.status,
                  'fit_iterations': fit.iterations, 'fit_retries': fit.retries}
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        valid = False
        result = {'fit_J': np.nan, 'fit_k': np.nan, 'fit_raw': np.nan,
                  'fit_objective': np.nan, 'fit_signal_strength': np.nan,
                  'fit_success': False, 'fit_status': f'exception: {exc}',
                  'fit_iterations': 0, 'fit_retries': 0}
    result['fit_seconds'] = perf_counter()-start
    result['fit_fallback'] = not valid
    estimate = result['fit_raw'] if valid else large['median']
    result['window_fit'] = float(np.clip(estimate, 20., large['cap']))
    result['window_fit_raw'] = float(estimate)
    physics, _ = frozen['physical_prediction'](x[None, ...], np.array([20.]), large['selected'])
    result['physics_large'] = float(np.clip(physics[0], 20., large['cap']))
    result['median_large'] = float(np.clip(large['median'], 20., large['cap']))
    for arm in ('large3200', 'control480'):
        cap = frozen['settings'][arm]['cap']
        predictions = [model.predict(x.copy(), 20., 1.).t_decoh_predicted
                       for model in frozen['models'][arm]]
        result[arm] = np.clip(np.asarray(predictions, dtype=float), 20., cap)
        if not np.isfinite(result[arm]).all():
            raise ValueError(f'nonfinite frozen {arm} prediction')
    return result


def infer_windows(windows, frozen):
    """Inference interface intentionally receives only window arrays."""
    rows = [predict_window(window, frozen) for window in windows]
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def metric(truth, predicted):
    if len(truth) == 0:
        return {'n': 0, 'mae': None, 'bias': None, 'absolute_error_p90': None}
    error = predicted-truth
    return {'n': len(truth), 'mae': float(np.mean(abs(error))),
            'bias': float(np.mean(error)), 'absolute_error_p90': float(np.quantile(abs(error), .9))}


def target_mask(data, name):
    defined = data['continuous_defined'].astype(bool)
    if name == 'continuous':
        return defined & ~data['continuous_censored'] & np.isfinite(data['continuous'])
    return defined & ~data['grid_censored'] & np.isfinite(data['grid'])


def score_seed(data, target, mask):
    truth = data[target][mask]
    result = {name: metric(truth, data[name][mask]) for name in METHODS}
    result['large3200_prediction_ensemble'] = metric(
        truth, np.mean(data['large3200'][mask], axis=1))
    for arm in ('large3200', 'control480'):
        for i in range(MODEL_COUNT):
            result[f'{arm}_{i}'] = metric(truth, data[arm][mask, i])
        losses = np.abs(data[arm][mask]-truth[:, None])
        result[f'{arm}_mean_individual_mae'] = float(losses.mean()) if len(truth) else None
    return result


def bootstrap_delta(datasets, target, draws=5000, reference="mean_individual_loss"):
    """Resample complete rows within each seed; weight seeds equally."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates, boot = [], np.zeros(draws)
    for data in datasets:
        mask = target_mask(data, target)
        if not np.any(mask):
            return {'estimate': None, 'percentile_95': None, 'resamples': draws}
        truth = data[target][mask]
        loss = np.abs(data['window_fit'][mask]-truth)
        if reference == 'mean_individual_loss':
            comparison = np.mean(np.abs(data['large3200'][mask]-truth[:, None]), axis=1)
        elif reference == 'prediction_ensemble':
            comparison = np.abs(np.mean(data['large3200'][mask], axis=1)-truth)
        elif reference == 'original_slope':
            comparison = np.abs(data['physics_large'][mask]-truth)
        else:
            raise ValueError('unknown contrast reference')
        delta = loss-comparison
        estimates.append(float(delta.mean()))
        indices = rng.integers(0, len(delta), size=(draws, len(delta)))
        boot += np.mean(delta[indices], axis=1)
    boot /= len(datasets)
    return {'estimate': float(np.mean(estimates)),
            'percentile_95': np.quantile(boot, [.025, .975]).tolist(),
            'resamples': draws, 'unit': 'case', 'stratified_by': 'seed'}


def aggregate_scores(per_seed):
    """Aggregate each metric equally across seeds with at least one valid row."""
    names = next(iter(per_seed.values()))['scores']
    result = {}
    for name in names:
        values = [entry['scores'][name] for entry in per_seed.values()]
        if isinstance(values[0], dict):
            eligible = [v for v in values if v['n']]
            result[name] = {
                'n_total': sum(v['n'] for v in values), 'seeds_with_rows': len(eligible),
                **{field: float(np.mean([v[field] for v in eligible])) if eligible else None
                   for field in ('mae', 'bias', 'absolute_error_p90')},
            }
        else:
            eligible = [v for v in values if v is not None]
            result[name] = float(np.mean(eligible)) if eligible else None
    return {'aggregation': 'equal mean of nonempty per-seed metrics; n_total sums cases',
            'scores': result}


def summarize(data_by_seed, settings=None):
    datasets = list(data_by_seed.values())
    report = {'targets': {}, 'diagnostics': {}}
    for target in ('continuous', 'grid'):
        per_seed = {}
        for seed, data in data_by_seed.items():
            mask = target_mask(data, target)
            # Every method uses the same case mask, including all initializations.
            per_seed[str(seed)] = {'joint_n': int(mask.sum()), 'scores': score_seed(data, target, mask)}
        report['targets'][target] = {
            'per_seed': per_seed, 'aggregate': aggregate_scores(per_seed),
            'paired_window_fit_minus_large_mean_loss': bootstrap_delta(datasets, target),
            'secondary_contrasts': {
                'window_fit_minus_prediction_ensemble': bootstrap_delta(
                    datasets, target, reference='prediction_ensemble'),
                'window_fit_minus_original_slope': bootstrap_delta(
                    datasets, target, reference='original_slope'),
            },
        }
    for seed, data in data_by_seed.items():
        valid = data['fit_success'] & np.isfinite(data['fit_J']) & np.isfinite(data['fit_k'])
        jerr = abs(data['fit_J'][valid]-data['parameters'][valid, 0])
        kerr = abs(data['fit_k'][valid]-data['parameters'][valid, 2])
        subgroups = {}
        for name, mask_s in [('low_s', data['parameters'][:, 3] < .15),
                             ('high_s', data['parameters'][:, 3] >= .15)]:
            mask = target_mask(data, 'continuous') & mask_s
            subgroups[name] = score_seed(data, 'continuous', mask)
        large_cap = settings['large3200']['cap'] if settings else float('nan')
        control_cap = settings['control480']['cap'] if settings else float('nan')
        observed = target_mask(data, 'continuous')
        report['diagnostics'][str(seed)] = {
            'n': len(data['case_id']), 'continuous_censored': int(data['continuous_censored'].sum()),
            'grid_censored': int(data['grid_censored'].sum()),
            'undefined': int((~data['continuous_defined']).sum()),
            'early_continuous': int(np.count_nonzero(observed & (data['continuous'] <= 20))),
            'early_grid': int(np.count_nonzero(target_mask(data, 'grid') & (data['grid'] <= 20))),
            'fit_fallbacks': int(data['fit_fallback'].sum()), 'fit_successes': int(valid.sum()),
            'max_abs_J_error': float(jerr.max()) if len(jerr) else None,
            'mean_abs_J_error': float(jerr.mean()) if len(jerr) else None,
            'median_abs_J_error': float(np.median(jerr)) if len(jerr) else None,
            'max_abs_gap_error': float(4*jerr.max()) if len(jerr) else None,
            'max_abs_k_error': float(kerr.max()) if len(kerr) else None,
            'mean_abs_k_error': float(kerr.mean()) if len(kerr) else None,
            'median_abs_k_error': float(np.median(kerr)) if len(kerr) else None,
            'cap_hits': {
                'window_fit': int(np.count_nonzero(data['window_fit'] == large_cap)),
                'physics_large': int(np.count_nonzero(data['physics_large'] == large_cap)),
                'large3200_per_initialization': np.sum(data['large3200'] == large_cap, axis=0).tolist(),
                'control480_per_initialization': np.sum(data['control480'] == control_cap, axis=0).tolist(),
            },
            'observed_true_above_cap': {
                'large3200': int(np.count_nonzero(observed & (data['continuous'] > large_cap))),
                'control480': int(np.count_nonzero(observed & (data['continuous'] > control_cap))),
            },
            'modulation_subgroups_descriptive': subgroups}
    return report


def run(phase, out):
    frozen = load_frozen()  # Authenticate before checkpoint deserialization.
    out.mkdir(parents=True, exist_ok=False)
    all_data = {}
    for seed in SEEDS[phase]:
        data = generate_arrays(seed, N_PER_SEED[phase])
        data.update(infer_windows(data['window'], frozen))
        all_data[seed] = data
        np.savez_compressed(out/f'seed_{seed}.npz', **data)
    files = [Path('scripts/dimer_window_challenge.py'), Path('src/evaluation/dimer_prefix.py'),
             Path('src/evaluation/dimer_window_fit.py'), Path('src/physics/dimer_modes.py'),
             Path('src/physics/dimer_exposure.py'), Path('scripts/replay_frozen_predictions.py'),
             Path('scripts/kondo_initial_window.py')]
    manifest = {
        'phase': phase, 'seeds': SEEDS[phase], 'n_per_seed': N_PER_SEED[phase],
        'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_resamples': 5000,
        'model_seeds': frozen['model_seeds'], 'settings': frozen['settings'],
        'evidence_verification': frozen['verification'],
        'evidence_manifest_sha256': frozen['evidence_manifest_sha256'],
        'checkpoint_sha256': frozen['checkpoint_sha256'],
        'source_sha256': {str(p): digest(ROOT/p) for p in files},
        'raw_sha256': {f'seed_{seed}.npz': digest(out/f'seed_{seed}.npz') for seed in SEEDS[phase]},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'torch': torch.__version__},
        'parameters_columns': ['J', 'x', 'k', 's', 'tau'], 'feature_names': list(PAULI_NAMES),
        'counts_layout': '(case,time,setting,outcome); xx..zz and ++,+-,-+,--',
        'observation': {'times': list(range(20)), 'prediction_time': 20.,
                        'settings_per_time': 9, 'outcomes_per_setting': 4,
                        'shots_per_setting': 1000, 'features': 15},
        'prior_family': {'state': 'Haar pure two-qubit',
                         'J_uniform': [.4, 1.2], 'x_uniform': [0., float(2*np.pi)],
                         'k': 'J0(x)^2', 's_uniform': [0., .3], 'tau_uniform': [.5, 2.],
                         'modulation': 'unit-mean log-normal OU with linearly interpolated factors'},
        'scope': ('Synthetic exact-dimer prefix-only IID shots and OU modulation; '
                  'same 20x15 window, continuous target primary, grid sensitivity. '
                  'Physical fit assumes unit clock; no hyperparameter selection on test.')}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summarize(all_data, frozen['settings']), indent=2, allow_nan=False)+'\n')


def validate_case_arrays(data, n, settings):
    """Reject corrupt rows, inconsistent censoring, invalid inputs or forecasts."""
    if not np.array_equal(data['case_id'], np.arange(n)) or data['counts'].shape != (n, 20, 9, 4):
        raise ValueError('invalid case IDs or count shape')
    if data['window'].shape != (n, 20, 15) or data['parameters'].shape != (n, 5):
        raise ValueError('invalid input or parameter shape')
    for i in range(n):
        if not np.array_equal(window_from_counts(data['counts'][i]), data['window'][i]):
            raise ValueError('window does not match raw counts')
    p = data['parameters']
    if (not np.isfinite(p).all() or np.any((p[:, 0] < .4) | (p[:, 0] > 1.2))
            or np.any((p[:, 1] < 0) | (p[:, 1] > 2*np.pi))
            or np.any((p[:, 2] < 0) | (p[:, 2] > 1))
            or not np.allclose(p[:, 2], j0(p[:, 1])**2, rtol=0, atol=1e-12)
            or np.any((p[:, 3] < 0) | (p[:, 3] > .3))
            or np.any((p[:, 4] < .5) | (p[:, 4] > 2))):
        raise ValueError('parameters outside declared physical family')
    flags = ('continuous_censored', 'continuous_defined', 'continuous_undefined',
             'continuous_early', 'grid_censored', 'grid_early',
             'low_initial_coherence', 'fit_success', 'fit_fallback')
    for name in flags:
        if data[name].shape != (n,) or data[name].dtype != bool:
            raise ValueError(f'invalid flag: {name}')
    scalars = ('continuous', 'grid', 'initial_coherence', 'threshold_exposure',
               'fit_raw', 'fit_J', 'fit_k', 'fit_objective', 'fit_signal_strength',
               'fit_seconds', 'fit_iterations', 'fit_retries', 'fit_status')
    for name in scalars:
        if data[name].shape != (n,):
            raise ValueError(f'invalid scalar field: {name}')
    defined = data['continuous_defined']
    censored = data['continuous_censored']
    continuous, grid = data['continuous'], data['grid']
    if (not np.array_equal(data['continuous_undefined'], ~defined)
            or np.any(censored & ~defined)
            or np.any(defined & (~np.isfinite(continuous) | (continuous < 0) | (continuous > 800)))
            or np.any(~defined & ~np.isnan(continuous))
            or np.any(censored & (continuous != 800))
            or np.any(~np.isfinite(grid) | (grid < 0) | (grid > 800))
            or np.any(data['grid_censored'] & (grid != 800))
            or not np.array_equal(data['continuous_early'], defined & ~censored & (continuous <= 20))
            or not np.array_equal(data['grid_early'], ~data['grid_censored'] & (grid <= 20))):
        raise ValueError('invalid label, censor or early flags')
    coherence, exposure = data['initial_coherence'], data['threshold_exposure']
    if (np.any(~np.isfinite(coherence) | (coherence < 0))
            or not np.array_equal(data['low_initial_coherence'], coherence <= 1e-10)
            or np.any(defined & (~np.isfinite(exposure) | (exposure <= 0)))
            or np.any(~defined & ~np.isnan(exposure))):
        raise ValueError('invalid initial coherence or threshold exposure')
    success = data['fit_success']
    if (not np.array_equal(data['fit_fallback'], ~success)
            or np.any(success & (~np.isfinite(data['fit_raw']) | (data['fit_raw'] <= 0)))
            or np.any(success & (~np.isfinite(data['fit_J']) | (data['fit_J'] < .4) | (data['fit_J'] > 1.2)))
            or np.any(success & (~np.isfinite(data['fit_k']) | (data['fit_k'] < 0) | (data['fit_k'] > 1)))
            or np.any(~np.isfinite(data['fit_seconds']) | (data['fit_seconds'] < 0))
            or np.any(data['fit_iterations'] < 0) or np.any(data['fit_retries'] < 0)):
        raise ValueError('invalid fit or fallback flags')
    cap = float(settings['large3200']['cap'])
    median = float(settings['large3200']['median'])
    for name in METHODS:
        if data[name].shape != (n,) or not np.isfinite(data[name]).all():
            raise ValueError(f'invalid forecast: {name}')
    raw_or_median = np.where(success, data['fit_raw'], median)
    if (not np.allclose(data['window_fit_raw'], raw_or_median, rtol=0, atol=1e-10)
            or not np.allclose(data['window_fit'], np.clip(raw_or_median, 20., cap), rtol=0, atol=1e-10)
            or not np.allclose(data['median_large'], np.clip(median, 20., cap), rtol=0, atol=1e-10)):
        raise ValueError('fit raw, fallback, median or capped forecast mismatch')
    for name in ('window_fit', 'physics_large', 'median_large'):
        if np.any((data[name] < 20) | (data[name] > cap)):
            raise ValueError(f'forecast outside training bounds: {name}')
    for name in ('large3200', 'control480'):
        forecast = data[name]
        arm_cap = float(settings[name]['cap'])
        if (forecast.shape != (n, MODEL_COUNT) or not np.isfinite(forecast).all()
                or np.any((forecast < 20) | (forecast > arm_cap))):
            raise ValueError(f'invalid forecast: {name}')


def validated_arrays(out):
    manifest = json.loads((out/'manifest.json').read_text())
    phase = manifest['phase']
    if phase not in SEEDS or tuple(manifest['seeds']) != SEEDS[phase] or manifest['n_per_seed'] != N_PER_SEED[phase]:
        raise ValueError('unexpected phase, seeds or sample count')
    expected = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    if set(manifest['raw_sha256']) != expected:
        raise ValueError('invalid raw archive names')
    observation = manifest['observation']
    if (observation['times'] != list(range(20)) or observation['prediction_time'] != 20
            or observation['settings_per_time'] != 9 or observation['outcomes_per_setting'] != 4
            or observation['shots_per_setting'] != 1000 or observation['features'] != 15):
        raise ValueError('invalid observation design')
    if manifest['feature_names'] != list(PAULI_NAMES) or not manifest['prior_family']:
        raise ValueError('invalid feature ordering or missing prior family')
    rows = {}
    n = N_PER_SEED[phase]
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        if digest(out/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'raw hash mismatch: {name}')
        with np.load(out/name, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        validate_case_arrays(data, n, manifest['settings'])
        rows[seed] = data
    return manifest, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'final'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--summarize', type=Path)
    args = parser.parse_args()
    if args.summarize:
        if args.phase or args.out:
            parser.error('--summarize cannot be combined with --phase or --out')
        manifest, rows = validated_arrays(args.summarize)
        print(json.dumps(summarize(rows, manifest['settings']), indent=2, allow_nan=False))
    else:
        if not args.phase or not args.out:
            parser.error('--phase and --out are required')
        path = args.out.resolve()
        results = (ROOT/'experiments/results').resolve()
        allowed = (results/'dimer_readout_20261215').resolve()
        if path.is_relative_to(results) and not path.is_relative_to(allowed):
            parser.error('output must be outside legacy results')
        run(args.phase, args.out)


if __name__ == '__main__':
    main()
