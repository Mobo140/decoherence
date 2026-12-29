#!/usr/bin/env python3
"""Extract unchanged window-fit features from authenticated development rows.

Pilot uses the historical 480/120 split; development uses 3200/400.
An optional validated pilot artifact can be reused for identical rows.
Only each measured window is supplied to the physical fitter.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from scripts.replay_frozen_predictions import (COMMIT_NON_INFERENCE, ROOT, STUDIES,
                                               archive, digest, preflight)
from src.data.kondo_physics_features import PAULI_NAMES
from src.evaluation.dimer_window_fit import fit_window
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time
from src.physics.kondo_bath import bath_rate

SOURCES = ('scripts/dimer_calibration_inputs.py', 'src/evaluation/dimer_window_fit.py',
           'src/physics/dimer_modes.py', 'scripts/replay_frozen_predictions.py')
FIT_DEPENDENCIES = SOURCES[1:3]
FIT_FIELDS = ('J', 'k', 'state_energy', 'fit_raw', 'fit_success', 'fit_status',
              'iterations', 'retries', 'signal_strength', 'objective', 'runtime_seconds',
              'threshold_reconstructed')


def load_source():
    """Authenticate both the enlarged archive and its historical split."""
    root, design, manifest, verification = preflight(STUDIES[1])
    data = archive(root, manifest, 'development.npz')
    source_name = design['source_development']
    source = (ROOT/source_name).resolve()
    if (not source.is_relative_to(ROOT) or source_name not in design['implementation_sha256']
            or digest(source) != design['implementation_sha256'][source_name]):
        raise ValueError('historical development source is not authenticated')
    with np.load(source, allow_pickle=False) as ar:
        old = {key: ar[key] for key in ar.files}
    old_n = len(old['trajectory_id'])
    if old_n != 600:
        raise ValueError('unexpected historical cohort size')
    metadata = json.loads(str(data['metadata']))
    pilot_train = np.asarray(metadata['control_train_indices'], dtype=int)
    pilot_val = np.asarray(old['val_idx'], dtype=int)
    if (not np.array_equal(pilot_train, old['train_idx'])
            or not np.array_equal(data['val_idx'][data['val_idx'] < old_n], pilot_val)
            or not np.all(np.isin(pilot_train, data['train_idx']))):
        raise ValueError('historical train/validation identity mismatch')
    for key in ('sequences', 't_obs', 't_decoh_abs', 'censored'):
        if not np.array_equal(data[key][:old_n], old[key]):
            raise ValueError(f'historical data mismatch: {key}')
    n = len(data['trajectory_id'])
    for name, train, val, expected in (
            ('pilot', pilot_train, pilot_val, (480, 120)),
            ('development', data['train_idx'], data['val_idx'], (3200, 400))):
        if ((len(train), len(val)) != expected or len(np.unique(train)) != len(train)
                or len(np.unique(val)) != len(val) or np.intersect1d(train, val).size
                or np.any((train < 0) | (train >= n)) or np.any((val < 0) | (val >= n))):
            raise ValueError(f'invalid {name} split lengths, uniqueness or disjointness')
    if (not np.array_equal(data['trajectory_id'], np.arange(n))
            or data['sequences'].shape != (n, 20, 15)
            or list(data['feature_names']) != list(PAULI_NAMES)
            or not np.all(data['t_obs'] == 20.)):
        raise ValueError('unexpected acquisition schema or IDs')
    splits = {'pilot': (pilot_train, pilot_val),
              'development': (np.asarray(data['train_idx'], dtype=int),
                              np.asarray(data['val_idx'], dtype=int))}
    return {'data': data, 'splits': splits, 'archive_path': root/'development.npz',
            'historical_path': source, 'verification': verification,
            'manifest_digest': digest(root/'evidence_manifest.json'),
            'allowed_kondo_hashes': {design['implementation_sha256']['src/physics/kondo_bath.py'],
                                      COMMIT_NON_INFERENCE['src/physics/kondo_bath.py']}}


def window_hash(window, case_id):
    """Hash the fixed float32 feature window and its trajectory ID."""
    h = hashlib.sha256()
    h.update(np.asarray([case_id], dtype='<i8').tobytes())
    h.update(np.asarray(window, dtype='<f4').tobytes(order='C'))
    return h.hexdigest()


def split_rows(source, phase):
    train, validation = source['splits'][phase]
    return np.r_[train, validation], np.r_[np.full(len(train), 'train'),
                                          np.full(len(validation), 'validation')]


def bounds(source, phase):
    data = source['data']
    train = source['splits'][phase][0]
    truth = data['t_decoh_abs'][train]
    if np.any(data['censored'][train]) or not np.isfinite(truth).all() or np.any(truth <= 0):
        raise ValueError('training bounds require observed positive labels')
    return float(np.median(truth)), float(np.max(truth))


def restored_threshold(J, k, state):
    """Reconstruct the physical threshold from J, k and the pure energy state."""
    state = np.asarray(state, dtype=complex)
    if (state.shape != (4,) or not np.isfinite(state).all()
            or not np.isclose(np.linalg.norm(state), 1., atol=1e-8, rtol=0)
            or not np.isfinite(J) or not .4 <= J <= 1.2
            or not np.isfinite(k) or not 0 <= k <= 1):
        return float('nan')
    rho = np.outer(state, state.conj())
    return float(threshold_time(coherence_coordinates(rho), dimer_rates(J, .1, .2, k)))


def fit_one(window):
    """Fit a single window; no IDs, truth, split or bath values are inputs."""
    window = np.asarray(window, dtype=np.float32)
    if window.shape != (20, 15) or not np.isfinite(window).all():
        raise ValueError('expected one finite (20,15) window')
    started = perf_counter()
    try:
        fit = fit_window(window.copy())
        state = np.asarray(fit.initial_state_energy, dtype=complex)
        J, k = float(fit.J), float(fit.k)
        reconstructed = restored_threshold(J, k, state)
        valid_state = np.isfinite(reconstructed)
        raw = float(fit.threshold) if valid_state and np.isfinite(fit.threshold) and fit.threshold > 0 else float('nan')
        if np.isfinite(raw) and not np.isclose(raw, reconstructed, rtol=0, atol=1e-8):
            raise ValueError('reported threshold does not match reconstructed state')
        success = bool(fit.success and np.isfinite(raw))
        status = str(fit.status)
        if not success and status == 'converged':
            status = 'invalid_fit_output'
        return {'J': J, 'k': k, 'state_energy': state if valid_state else np.full(4, np.nan+0j),
                'fit_raw': raw, 'fit_success': success, 'fit_status': status,
                'iterations': int(fit.iterations), 'retries': int(fit.retries),
                'signal_strength': float(fit.signal_strength), 'objective': float(fit.objective),
                'runtime_seconds': perf_counter()-started, 'threshold_reconstructed': reconstructed}
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {'J': np.nan, 'k': np.nan, 'state_energy': np.full(4, np.nan+0j),
                'fit_raw': np.nan, 'fit_success': False, 'fit_status': f'exception: {exc}',
                'iterations': 0, 'retries': 0, 'signal_strength': np.nan, 'objective': np.nan,
                'runtime_seconds': perf_counter()-started, 'threshold_reconstructed': np.nan}


def extract(source, phase, reused=None):
    """Fit the requested split; reuse carries no labels or bounds across splits."""
    data = source['data']
    rows, split = split_rows(source, phase)
    median, cap = bounds(source, phase)
    old = {} if reused is None else {int(idx): i for i, idx in enumerate(reused['row_index'])}
    results = []
    reuse_count = 0
    for idx in rows:
        if int(idx) in old:
            record = {field: reused[field][old[int(idx)]] for field in FIT_FIELDS}
            reuse_count += 1
        else:
            record = fit_one(data['sequences'][idx])
        results.append(record)
    out = {'row_index': rows, 'case_id': data['trajectory_id'][rows], 'split': split,
           'window_sha256': np.asarray([window_hash(data['sequences'][i], data['trajectory_id'][i]) for i in rows]),
           'truth': data['t_decoh_abs'][rows].astype(float),
           'censored': data['censored'][rows].astype(bool),
           'observed': ~data['censored'][rows].astype(bool)}
    for field in FIT_FIELDS:
        out[field] = np.asarray([result[field] for result in results])
    chosen = np.where(out['fit_success'], out['fit_raw'], median)
    out['fit_capped'] = np.clip(chosen, 20., cap)
    return out, reuse_count


def write_artifact(out, phase, source, rows, reuse_count, reused_from=None):
    np.savez_compressed(out/'rows.npz', **rows)
    median, cap = bounds(source, phase)
    valid = rows['fit_success']
    manifest = {
        'schema_version': 1, 'phase': phase, 'n_train': len(source['splits'][phase][0]),
        'n_validation': len(source['splits'][phase][1]), 'train_median': median, 'train_cap': cap,
        'bounds_source': f'{phase} training rows only; forecast issue time t=20',
        'reused_rows': reuse_count, 'reused_from': str(reused_from) if reused_from else None,
        'source_archive_sha256': digest(source['archive_path']),
        'historical_archive_sha256': digest(source['historical_path']),
        'evidence_manifest_sha256': source['manifest_digest'], 'evidence_verification': source['verification'],
        'checkpoint_sha256': {}, 'checkpoint_note': 'No learned checkpoint is used by fit_window.',
        'source_sha256': {path: digest(ROOT/path) for path in SOURCES},
        'kondo_bath_file_sha256': digest(ROOT/'src/physics/kondo_bath.py'),
        'bath_rate_source_sha256': hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest(),
        'raw_archive_sha256': digest(out/'rows.npz'),
        'feature_names': list(PAULI_NAMES), 'observation': '20x15 fixed prefix, t=0..19, horizon t=20',
        'labels': 'archived grid-interpolated energy-basis coherence 1/e time; censor marks horizon bound',
        'fit': 'unchanged pure dimer unit-clock fit; failure uses own-training median then [20,train_cap] clip',
        'fit_successes': int(valid.sum()), 'fit_failures': int((~valid).sum()),
        'runtime_seconds_total': float(rows['runtime_seconds'].sum()),
        'runtime_seconds_per_row_median': float(np.median(rows['runtime_seconds'])),
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'torch': torch.__version__},
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')


def load_artifact(path, context=None):
    """Authenticate an extracted input artifact and verify all source identities."""
    source = load_source() if context is None else context
    manifest = json.loads((path/'manifest.json').read_text())
    phase = manifest['phase']
    if (manifest.get('schema_version') != 1 or phase not in ('pilot', 'development')
            or manifest['feature_names'] != list(PAULI_NAMES)
            or manifest['source_archive_sha256'] != digest(source['archive_path'])
            or manifest['historical_archive_sha256'] != digest(source['historical_path'])
            or manifest['evidence_manifest_sha256'] != source['manifest_digest']
            or any(manifest['source_sha256'][key] != digest(ROOT/key) for key in FIT_DEPENDENCIES)
            or manifest['bath_rate_source_sha256'] != hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
            or (manifest['kondo_bath_file_sha256'] != digest(ROOT/'src/physics/kondo_bath.py')
                and (not source['verification'].get('manifest_matches_pinned_commit', False)
                     or manifest['kondo_bath_file_sha256'] not in source.get('allowed_kondo_hashes', set())
                     or digest(ROOT/'src/physics/kondo_bath.py') not in source.get('allowed_kondo_hashes', set())))
            or digest(path/'rows.npz') != manifest['raw_archive_sha256']):
        raise ValueError('artifact provenance or hash mismatch')
    with np.load(path/'rows.npz', allow_pickle=False) as ar:
        out = {key: ar[key] for key in ar.files}
    data = source['data']
    rows, split = split_rows(source, phase)
    if (manifest['n_train'] != len(source['splits'][phase][0])
            or manifest['n_validation'] != len(source['splits'][phase][1])
            or not np.array_equal(out['row_index'], rows)
            or not np.array_equal(out['case_id'], data['trajectory_id'][rows])
            or not np.array_equal(out['split'], split)
            or not np.array_equal(out['truth'], data['t_decoh_abs'][rows])
            or not np.array_equal(out['censored'], data['censored'][rows])
            or not np.array_equal(out['observed'], ~out['censored'])):
        raise ValueError('artifact split, IDs or labels disagree with authenticated source')
    hashes = [window_hash(data['sequences'][i], data['trajectory_id'][i]) for i in rows]
    if not np.array_equal(out['window_sha256'], hashes):
        raise ValueError('artifact window identities do not match source')
    n = len(rows)
    for field in FIT_FIELDS + ('fit_capped',):
        expected = (n, 4) if field == 'state_energy' else (n,)
        if out[field].shape != expected:
            raise ValueError(f'invalid fit field shape: {field}')
    if out['fit_success'].dtype != bool or out['censored'].dtype != bool or out['observed'].dtype != bool:
        raise ValueError('fit and observation flags must be boolean')
    if not np.array_equal(out['fit_success'], out['fit_status'] == 'converged'):
        raise ValueError('fit status and success flag mismatch')
    median, cap = bounds(source, phase)
    if manifest['train_median'] != median or manifest['train_cap'] != cap:
        raise ValueError('training bounds mismatch')
    valid = out['fit_success']
    reconstructed = np.asarray([restored_threshold(J, k, state) for J, k, state in
                                zip(out['J'], out['k'], out['state_energy'])])
    stored = out['threshold_reconstructed']
    if (not np.allclose(reconstructed, stored, rtol=0, atol=1e-8, equal_nan=True)
            or np.any(~np.isfinite(reconstructed) & ~np.isnan(out['fit_raw']))
            or np.any(valid & (~np.isfinite(out['fit_raw']) | ~np.isfinite(reconstructed)))
            or not np.allclose(out['fit_raw'][valid], reconstructed[valid], rtol=0, atol=1e-8)
            or not np.allclose(out['fit_capped'], np.clip(np.where(valid, out['fit_raw'], median), 20., cap), rtol=0, atol=1e-10)
            or np.any(~np.isfinite(out['runtime_seconds'])) or np.any(out['runtime_seconds'] < 0)):
        raise ValueError('fit reconstruction, fallback or bounds mismatch')
    return manifest, out


def run(phase, out, reuse=None):
    if reuse is not None and phase != 'development':
        raise ValueError('--reuse is available only in development mode')
    source = load_source()
    reused = None
    if reuse is not None:
        previous, reused = load_artifact(reuse, source)
        if previous['phase'] != 'pilot':
            raise ValueError('reuse requires a verified pilot artifact')
    out.mkdir(parents=True, exist_ok=False)
    rows, count = extract(source, phase, reused)
    write_artifact(out, phase, source, rows, count, reuse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pilot', 'development'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse', type=Path)
    args = parser.parse_args()
    path = args.out.resolve()
    results = (ROOT/'experiments/results').resolve()
    allowed = (results/'dimer_readout_20261215').resolve()
    if path.is_relative_to(results) and not path.is_relative_to(allowed):
        parser.error('output must be outside legacy results')
    run(args.phase, args.out, args.reuse)


if __name__ == '__main__':
    main()
