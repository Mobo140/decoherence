#!/usr/bin/env python3
"""Retrospective frozen ODE-window sensitivity, not an independent test.

Reads authenticated QuTiP inputs and archived predictions; fits only the
predeclared physical window model. No model checkpoints are deserialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import torch

from scripts.replay_frozen_predictions import STUDIES, archive, preflight
from scripts.dimer_window_challenge import bootstrap_delta, metric
from src.evaluation.dimer_window_fit import fit_window

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('scripts/check_dimer_ode_transfer.py', 'scripts/replay_frozen_predictions.py',
           'scripts/dimer_window_challenge.py', 'src/evaluation/dimer_window_fit.py',
           'src/physics/dimer_modes.py', 'scripts/kondo_initial_window.py')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def training_settings(root: Path, manifest: dict, dataset: dict) -> dict:
    """Recompute the median and maximum from each arm's own frozen train set."""
    if 'physical_selection.json' not in manifest:
        raise ValueError('physical selection not authenticated')
    selected = json.loads((root/'physical_selection.json').read_text())
    metadata = json.loads(str(dataset['metadata']))
    settings = {}
    for arm, idx in [('large3200', dataset['train_idx']),
                     ('control480', np.asarray(metadata['control_train_indices']))]:
        truth = dataset['t_decoh_abs'][idx]
        median, cap = float(np.median(truth)), float(truth.max())
        choice = selected[arm]['selected']
        if not (np.isclose(median, choice['median'], rtol=0, atol=1e-6)
                and np.isclose(cap, choice['cap'], rtol=0, atol=1e-6)):
            raise ValueError(f'{arm}: frozen cap or median differs from training data')
        settings[arm] = {'median': median, 'cap': cap, 'selected': choice}
    return settings


def validate_cohort(data: dict, predictions: list[dict], n: int, caps: dict) -> None:
    """Ensure every archived fit is paired with all prescribed input rows."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    ids, truth, censor = data['trajectory_id'], data['crossing'], data['censored']
    require(data['windows'].shape == (n, 20, 15) and np.isfinite(data['windows']).all(), 'invalid windows')
    require(np.array_equal(ids, np.arange(n)), 'invalid cohort identities or order')
    require(truth.shape == (n,) and np.isfinite(truth).all(), 'invalid cohort targets')
    require(censor.shape == (n,) and censor.dtype == bool, 'invalid censor flags')
    require(data['times'].shape == (n,) and np.all(data['times'] == 20), 'invalid observation times')
    require(data['end'].shape == (n,) and np.isfinite(data['end']).all()
            and np.all((~censor) | (truth == data['end'])), 'invalid censor lower bound')
    for pred in predictions:
        for key in ('trajectory_id', 'crossing', 'censored', 'times'):
            require(key in pred and np.array_equal(pred[key], data[key]), f'archived {key} mismatch')
        for arm in ('large3200', 'control480'):
            value = pred[arm]
            require(value.shape == (n,) and np.isfinite(value).all()
                    and np.all((value >= 20) & (value <= caps[arm])), f'invalid archived {arm} predictions')


def physical_fit(window: np.ndarray, median: float, cap: float, fitter=fit_window) -> dict:
    """Match the frozen window challenge fit, fallback and train-only cap."""
    start = perf_counter()
    try:
        fit = fitter(np.asarray(window, dtype=np.float32).copy())
        success = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
        details = {'J': float(fit.J), 'k': float(fit.k), 'threshold': float(fit.threshold),
                   'objective': float(fit.objective), 'signal_strength': float(fit.signal_strength),
                   'status': str(fit.status), 'iterations': int(fit.iterations), 'retries': int(fit.retries)}
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        success = False
        details = {'J': np.nan, 'k': np.nan, 'threshold': np.nan, 'objective': np.nan,
                   'signal_strength': np.nan, 'status': f'exception: {exc}', 'iterations': 0, 'retries': 0}
    raw = details['threshold'] if success else median
    return {**details, 'success': success, 'fallback': not success, 'raw': float(raw),
            'capped': float(np.clip(raw, 20., cap)), 'seconds': perf_counter()-start}


def compare_controls(data: dict, predictions: list[dict], settings: dict, physical_prediction) -> dict:
    """Replay selected slope and median controls, validating all three copies."""
    result = {}
    for arm in ('large3200', 'control480'):
        config = settings[arm]
        slope, valid = physical_prediction(data['windows'], data['times'], config['selected'])
        median = np.clip(np.full(len(slope), config['median']), 20., config['cap'])
        for pred in predictions:
            for name, value in [(f'physics_{arm}', slope), (f'median_{arm}', median)]:
                if name not in pred or not np.allclose(pred[name], value, atol=1e-6, rtol=0):
                    raise ValueError(f'archived control mismatch: {name}')
        result[f'physics_{arm}'] = np.asarray(slope)
        result[f'physics_valid_{arm}'] = np.asarray(valid, dtype=bool)
        result[f'median_{arm}'] = median
    return result


def cohort_summary(data: dict) -> dict:
    known = ~data['grid_censored']
    truth = data['grid'][known]
    result = {'n': len(data['grid']), 'censored': int((~known).sum()),
              'known': int(known.sum()), 'early_known': int(np.count_nonzero(truth <= 20)),
              'fit_fallbacks': int(data['fit_fallback'].sum()), 'methods': {}}
    for name in ('window_fit', 'window_fit_raw', 'physics_large', 'median_large'):
        result['methods'][name] = metric(truth, data[name][known])
    for arm in ('large3200', 'control480'):
        forecasts = data[arm][known]
        for i in range(forecasts.shape[1]):
            result['methods'][f'{arm}_{i}'] = metric(truth, forecasts[:, i])
        result['methods'][f'{arm}_mean_individual_mae'] = (
            float(np.mean(np.abs(forecasts-truth[:,None]))) if len(truth) else None)
        result['methods'][f'{arm}_ensemble'] = metric(truth, forecasts.mean(axis=1))
    return result


def summarize(rows: dict[int, dict]) -> dict:
    """Use the declared whole-row, seed-stratified 5000-draw bootstrap."""
    # The shared helper also expects continuous_defined for grid labels.
    datasets = [{**data, 'continuous_defined': np.ones(len(data['grid']), dtype=bool)}
                for data in rows.values()]
    output = {'per_cohort': {str(seed): cohort_summary(data) for seed, data in rows.items()},
              'paired': {}, 'aggregate': {}}
    for reference in ('mean_individual_loss', 'prediction_ensemble', 'original_slope'):
        output['paired'][f'capped_minus_{reference}'] = bootstrap_delta(datasets, target='grid', reference=reference)
        raw_rows = [{**data, 'window_fit': data['window_fit_raw']} for data in datasets]
        output['paired'][f'raw_minus_{reference}'] = bootstrap_delta(raw_rows, target='grid', reference=reference)
    for method in ('window_fit', 'window_fit_raw', 'physics_large', 'median_large',
                   'large3200_mean_individual_mae', 'large3200_ensemble',
                   'control480_mean_individual_mae', 'control480_ensemble'):
        values = [entry['methods'][method] for entry in output['per_cohort'].values()]
        maes = [v if isinstance(v, float) else v['mae'] for v in values]
        valid = [x for x in maes if x is not None]
        output['aggregate'][method] = float(np.mean(valid)) if valid else None
    return output


def run(out: Path) -> None:
    """Replay the three existing test cohorts and write new analysis artifacts."""
    if out.resolve().is_relative_to((ROOT/'experiments/results').resolve()):
        raise ValueError('output must be outside experiments/results')
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    root, design, manifest, verification = preflight(STUDIES[1])
    from scripts.kondo_initial_window import physical_prediction

    development = archive(root, manifest, 'development.npz')
    settings = training_settings(root, manifest, development)
    test_seeds, model_seeds = design['test_seeds'], design['model_seeds']
    if len(test_seeds) != 3 or len(model_seeds) != 3:
        raise ValueError('expected three physical cohorts and three model fits')
    rows = {}
    input_files = ['development.npz', 'physical_selection.json', 'design.json']
    for seed in test_seeds:
        print(f'cohort {seed}: loading and checking', flush=True)
        input_name = f'test_inputs_{seed}.npz'
        data = archive(root, manifest, input_name)
        prediction_names = [f'predictions_{seed}_{fit}.npz' for fit in model_seeds]
        archived = [archive(root, manifest, name) for name in prediction_names]
        input_files += [input_name] + prediction_names
        validate_cohort(data, archived, design['n_test_per_cohort'],
                        {key: value['cap'] for key, value in settings.items()})
        controls = compare_controls(data, archived, settings, physical_prediction)
        fits = []
        for i, window in enumerate(data['windows']):
            fits.append(physical_fit(window, settings['large3200']['median'], settings['large3200']['cap']))
            if (i+1) % 50 == 0:
                print(f'cohort {seed}: {i+1}/{len(data["windows"])}', flush=True)
        n = len(fits)
        row = {'trajectory_id': data['trajectory_id'], 'grid': data['crossing'],
               'grid_censored': data['censored'],
               'times': data['times'], 'end': data['end'],
               'window_fit': np.asarray([x['capped'] for x in fits]),
               'window_fit_raw': np.asarray([x['raw'] for x in fits]),
               'fit_success': np.asarray([x['success'] for x in fits], dtype=bool),
               'fit_fallback': np.asarray([x['fallback'] for x in fits], dtype=bool),
               'fit_status': np.asarray([x['status'] for x in fits], dtype=str),
               'fit_seconds': np.asarray([x['seconds'] for x in fits]),
               'fit_J': np.asarray([x['J'] for x in fits]),
               'fit_k': np.asarray([x['k'] for x in fits]),
               'fit_threshold': np.asarray([x['threshold'] for x in fits]),
               'fit_objective': np.asarray([x['objective'] for x in fits]),
               'fit_signal_strength': np.asarray([x['signal_strength'] for x in fits]),
               'fit_iterations': np.asarray([x['iterations'] for x in fits]),
               'fit_retries': np.asarray([x['retries'] for x in fits]),
               'physics_large': controls['physics_large3200'],
               'physics_large_valid': controls['physics_valid_large3200'],
               'median_large': controls['median_large3200']}
        for arm in ('large3200', 'control480'):
            row[arm] = np.column_stack([pred[arm] for pred in archived])
        rows[seed] = row
        np.savez_compressed(out/f'cohort_{seed}.npz', **row)
    summary = summarize(rows)
    summary['schema'] = 'dimer_ode_grid_v1'
    summary['scope'] = ('Retrospective sensitivity on previously seen ODE-generated cohorts; '
                        'these are not new independent test data. Grid-interpolated frozen targets are used.')
    summary['settings'] = {name: {'median': value['median'], 'cap': value['cap']}
                           for name, value in settings.items()}
    summary['preflight'] = verification
    summary['n_total'] = sum(len(data['grid']) for data in rows.values())
    summary['input_sha256'] = {name: manifest[name] for name in input_files}
    summary['evidence_manifest_sha256'] = digest(root/'evidence_manifest.json')
    summary['source_sha256'] = {name: digest(ROOT/name) for name in SOURCES}
    summary['cohort_sha256'] = {f'cohort_{seed}.npz': digest(out/f'cohort_{seed}.npz') for seed in test_seeds}
    summary['model_seeds'] = model_seeds
    summary['test_seeds'] = test_seeds
    summary['environment'] = {'python': platform.python_version(), 'numpy': np.__version__,
                              'scipy': scipy.__version__, 'torch': torch.__version__}
    summary['elapsed_seconds'] = perf_counter()-started
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(f"completed {summary['n_total']} windows in {summary['elapsed_seconds']:.1f} s", flush=True)


def _matching_numbers(a, b) -> bool:
    """Compare recomputed nested metrics, allowing floating roundoff only."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_matching_numbers(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_matching_numbers(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return bool(np.isclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=False))
    return a == b


def summarize_saved(out: Path) -> dict:
    """Authenticate saved rows and recompute stored metrics without fitting."""
    saved = json.loads((out/'summary.json').read_text())
    if saved.get('schema') != 'dimer_ode_grid_v1':
        raise ValueError('unsupported saved schema; expected dimer_ode_grid_v1')
    root, design, manifest, _ = preflight(STUDIES[1])
    if digest(root/'evidence_manifest.json') != saved['evidence_manifest_sha256']:
        raise ValueError('frozen evidence manifest mismatch')
    if saved['test_seeds'] != design['test_seeds'] or saved['model_seeds'] != design['model_seeds']:
        raise ValueError('saved cohort or model seeds mismatch')
    settings = training_settings(root, manifest, archive(root, manifest, 'development.npz'))
    if not _matching_numbers(saved['settings'], {name: {'median': v['median'], 'cap': v['cap']}
                                                  for name, v in settings.items()}):
        raise ValueError('saved training settings mismatch')
    expected_inputs = {'development.npz', 'physical_selection.json', 'design.json'}
    expected_inputs.update(f'test_inputs_{seed}.npz' for seed in design['test_seeds'])
    expected_inputs.update(f'predictions_{seed}_{model}.npz' for seed in design['test_seeds']
                           for model in design['model_seeds'])
    if set(saved['input_sha256']) != expected_inputs:
        raise ValueError('saved input hash inventory mismatch')
    expected_cohorts = {f'cohort_{seed}.npz' for seed in design['test_seeds']}
    if set(saved['cohort_sha256']) != expected_cohorts:
        raise ValueError('saved cohort hash inventory mismatch')
    for name, expected in saved['input_sha256'].items():
        if manifest.get(name) != expected or digest(root/name) != expected:
            raise ValueError(f'input hash mismatch: {name}')
    rows = {}
    for seed in design['test_seeds']:
        name = f'cohort_{seed}.npz'
        if digest(out/name) != saved['cohort_sha256'][name]:
            raise ValueError(f'cohort hash mismatch: {name}')
        with np.load(out/name, allow_pickle=False) as data:
            row = {key: data[key] for key in data.files}
        if 'continuous' in row or 'continuous_censored' in row:
            raise ValueError('obsolete continuous-labelled target fields')
        original = archive(root, manifest, f'test_inputs_{seed}.npz')
        predictions = [archive(root, manifest, f'predictions_{seed}_{model}.npz')
                       for model in design['model_seeds']]
        n = design['n_test_per_cohort']
        validate_cohort(original, predictions, n, {key: v['cap'] for key, v in settings.items()})
        for field, source in [('trajectory_id', 'trajectory_id'), ('grid', 'crossing'),
                              ('grid_censored', 'censored'), ('times', 'times'), ('end', 'end')]:
            if not np.array_equal(row[field], original[source]):
                raise ValueError(f'saved {field} differs from frozen input')
        for arm in ('large3200', 'control480'):
            expected = np.column_stack([pred[arm] for pred in predictions])
            if not np.array_equal(row[arm], expected):
                raise ValueError(f'saved {arm} differs from archived predictions')
        for key, source in [('physics_large', 'physics_large3200'), ('median_large', 'median_large3200')]:
            if not all(np.array_equal(row[key], pred[source]) for pred in predictions):
                raise ValueError(f'saved {key} differs from archived controls')
        success, fallback = row['fit_success'], row['fit_fallback']
        if row['fit_status'].shape != (n,) or row['fit_status'].dtype.kind != 'U':
            raise ValueError('fit status records invalid')
        if (success.shape != (n,) or fallback.shape != (n,) or success.dtype != bool or fallback.dtype != bool
                or not np.array_equal(fallback, ~success)):
            raise ValueError('fit status flags invalid')
        threshold = row['fit_threshold']
        expected_raw = np.where(success, threshold, settings['large3200']['median'])
        expected_cap = np.clip(expected_raw, 20., settings['large3200']['cap'])
        if (not np.isfinite(expected_raw).all() or np.any(success & (threshold <= 0))
                or not np.array_equal(row['window_fit_raw'], expected_raw)
                or not np.array_equal(row['window_fit'], expected_cap)):
            raise ValueError('saved fit, fallback or cap mismatch')
        rows[seed] = row
    calculated = summarize(rows)
    for key in ('per_cohort', 'paired', 'aggregate'):
        if not _matching_numbers(calculated[key], saved[key]):
            raise ValueError(f'saved metrics mismatch: {key}')
    if sum(len(row['grid']) for row in rows.values()) != saved['n_total']:
        raise ValueError('saved total mismatch')
    return {'status': 'verified', 'schema': saved['schema'], 'n_total': saved['n_total'],
            'metrics_match_saved': True, 'per_cohort': calculated['per_cohort'],
            'aggregate': calculated['aggregate'], 'paired': calculated['paired']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path, help='new output directory outside experiments/results')
    group.add_argument('--summarize', type=Path, help='read-only verification of the new saved schema')
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize_saved(args.summarize), indent=2, allow_nan=False))
    else:
        run(args.out)


if __name__ == '__main__':
    main()
