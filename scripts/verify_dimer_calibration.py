"""Independent numerical audit of persisted dimer-calibration artifacts.

This verifier does not call the calibration implementation, fit a model, load
checkpoints, or run a study. The threshold solver is the shared physical
reference. Hashes establish local artifact consistency, not external provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import j0, ndtr

from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time

KNOTS = np.array([0., .05, .1, .162, .25, .4, .6, .8, 1.])
SIGMAS = (0., .01, .025, .05, .1, .2)
GRID = np.sort(j0((np.arange(4096)+.5)*2*np.pi/4096)**2)
METHODS = ('raw', 'piecewise', 'median_shift', 'prior')
PAIRS = (('piecewise', 'prior'), ('piecewise', 'raw'),
         ('prior', 'raw'), ('piecewise', 'median_shift'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def posterior_median(observed, sigma):
    """Independent discrete prior integration using Gaussian CDF tails."""
    observed = np.asarray(observed, dtype=float)
    if np.any(~np.isfinite(observed)) or np.any((observed < 0) | (observed > 1)):
        raise ValueError('invalid observed k')
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError('invalid sigma')
    if sigma == 0:
        return observed.copy()
    result = np.empty(observed.size)
    for i, value in enumerate(observed.ravel()):
        if value == 0:
            weights = ndtr(-GRID/sigma)
        elif value == 1:
            weights = ndtr((GRID-1)/sigma)
        else:
            weights = np.exp(-.5*((value-GRID)/sigma)**2)
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError('posterior weights underflowed')
        index = np.searchsorted(np.cumsum(weights), .5*weights.sum())
        result[i] = GRID[min(index, len(GRID)-1)]
    return result.reshape(observed.shape)


def predictions(data, model, sigma):
    """Recalculate all clipped outputs from model and fit features only."""
    cal = model['calibrator']
    mask = np.asarray(data['fit_success'], dtype=bool)
    k = data['k'][mask]; raw = data['fit_raw'][mask]
    if (not np.isfinite(k).all() or np.any((k < 0) | (k > 1)) or not np.isfinite(raw).all()):
        raise ValueError('invalid successful fit features')
    n = len(mask)
    output = {key: np.full(n, cal['train_median'], float) for key in METHODS}
    output['raw'][mask] = raw
    output['piecewise'][mask] = raw*(1+np.interp(k, KNOTS, cal['coefficients']))
    output['median_shift'][mask] = raw+cal['median_residual']
    if sigma == 0:
        output['prior'][mask] = raw
    else:
        posterior = posterior_median(k, sigma)
        for idx, kp in zip(np.flatnonzero(mask), posterior):
            v = data['state_energy'][idx]
            rho = np.outer(v, v.conj())
            rates = dimer_rates(float(data['J'][idx]), .1, .2, float(kp))
            result = float(threshold_time(coherence_coordinates(rho), rates))
            if not np.isfinite(result):
                raise ValueError('undefined prior threshold for successful fit')
            output['prior'][idx] = result
    return {key: np.clip(value, 20., cal['train_max']) for key, value in output.items()}


def _bootstrap(strata, seed, draws):
    if any(not len(x) for x in strata):
        raise ValueError('empty paired cohort')
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for x in strata:
        # Same row-wise generator order, no import of the study bootstrap.
        ids = rng.integers(0, len(x), (draws, len(x)))
        boot += np.mean(x[ids], axis=1)
    return float(np.mean([np.mean(x) for x in strata])), np.quantile(boot/len(strata), [.025, .975])


def _compare_groups(rows, saved, seed, draws):
    masks = [d['defined'] & ~d['censored'] & np.isfinite(d['truth']) for d in rows]
    for method in METHODS:
        errors = [d[f'pred_{method}'][m]-d['truth'][m] for d, m in zip(rows, masks)]
        if any(len(x) == 0 or not np.isfinite(x).all() for x in errors):
            raise ValueError('empty or invalid scored group')
        expected = saved['methods'][method]
        if (sum(map(len, errors)) != expected['n'] or
                not np.isclose(np.mean([np.mean(abs(x)) for x in errors]), expected['mae'], atol=1e-8, rtol=0)):
            raise ValueError(f'{method} MAE mismatch')
    for a, b in PAIRS:
        strata = [abs(d[f'pred_{a}'][m]-d['truth'][m])-abs(d[f'pred_{b}'][m]-d['truth'][m])
                  for d, m in zip(rows, masks)]
        point, interval = _bootstrap(strata, seed, draws)
        record = saved['paired'][f'{a}_minus_{b}']
        if (record['n'] != sum(map(len, strata)) or not np.isclose(point, record['estimate'], atol=1e-8, rtol=0)
                or not np.allclose(interval, record['interval'], atol=1e-8, rtol=0)):
            raise ValueError(f'{a} minus {b} paired interval mismatch')


def load_artifact(folder):
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest['schema'] != 'dimer_calibration_study_v1':
        raise ValueError('unsupported manifest schema')
    for key in ('model', 'summary'):
        if digest(folder/f'{key}.json') != manifest[f'{key}_sha256']:
            raise ValueError(f'{key} hash mismatch')
    model = json.loads((folder/'model.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    if model['knots'] != KNOTS.tolist() or model['sigma_candidates'] != list(SIGMAS):
        raise ValueError('unexpected fixed calibration protocol')
    coefficients = np.asarray(model['calibrator']['coefficients'], dtype=float)
    if coefficients.shape != KNOTS.shape or not np.isfinite(coefficients).all() or np.any(abs(coefficients) > .5+1e-8):
        raise ValueError('invalid fitted coefficients')
    arrays = []
    hashes = manifest['rows_sha256']
    if manifest['kind'] == 'final':
        names = [f'seed_{seed}.npz' for seed in manifest['seeds']]
        if set(names) != set(hashes):
            raise ValueError('final cohort archive set mismatch')
    else:
        names = sorted(hashes)
    for name in names:
        expected = hashes[name]
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != expected:
            raise ValueError(f'rows hash mismatch: {name}')
        with np.load(path, allow_pickle=False) as archive:
            arrays.append({key: archive[key] for key in archive.files})
    if not arrays:
        raise ValueError('no arrays')
    return manifest, model, summary, arrays


def verify(folder, training=None):
    manifest, model, summary, arrays = load_artifact(folder)
    sigma = float(model['prior']['sigma'])
    if sigma not in SIGMAS:
        raise ValueError('unexpected selected sigma')
    if manifest['kind'] == 'final':
        if training is None:
            raise ValueError('final audit requires the frozen development artifact')
        training = Path(training)
        if digest(training/'manifest.json') != manifest['frozen_training_manifest_sha256']:
            raise ValueError('frozen training manifest mismatch')
        if digest(training/'model.json') != manifest['frozen_training_model_sha256']:
            raise ValueError('frozen training model mismatch')
        if digest(Path(folder)/'model.json') != manifest['frozen_training_model_sha256']:
            raise ValueError('final model differs from frozen training model')
        training_report = verify(training)
        if training_report['selected_sigma'] != sigma:
            raise ValueError('final and training sigma disagree')
    elif manifest['kind'] != 'training':
        raise ValueError('unknown artifact kind')
    max_diff = 0.
    max_raw_error = 0.
    for d in arrays:
        for idx in np.flatnonzero(d['fit_success']):
            v = d['state_energy'][idx]
            if not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v), 1., atol=1e-8, rtol=0):
                raise ValueError('invalid successful fitted pure state')
            rho = np.outer(v, v.conj())
            rates = dimer_rates(float(d['J'][idx]), .1, .2, float(d['k'][idx]))
            computed = float(threshold_time(coherence_coordinates(rho), rates))
            error = abs(computed-d['fit_raw'][idx])
            if not np.isfinite(error) or error > 1e-6:
                raise ValueError(f'raw physical threshold mismatch: {error}')
            max_raw_error = max(max_raw_error, float(error))
        estimated = predictions(d, model, sigma)
        for method in METHODS:
            difference = np.max(abs(estimated[method]-d[f'pred_{method}']), initial=0)
            if not np.isfinite(difference) or difference > 1e-6:
                raise ValueError(f'{method} prediction mismatch: {difference}')
            max_diff = max(max_diff, float(difference))
    validation_scores = None
    if manifest['kind'] == 'training':
        if len(arrays) != 1:
            raise ValueError('expected one development array')
        d = arrays[0]
        train, val = d['split'] == 'train', d['split'] == 'validation'
        if not np.all(train | val) or not train.any() or not val.any():
            raise ValueError('invalid development split')
        cal = model['calibrator']
        ok = train & d['fit_success']
        if cal['n_train'] != int(train.sum()) or cal['n_successful'] != int(ok.sum()):
            raise ValueError('training fit counts mismatch')
        if not ok.any() or not np.isclose(np.median(d['truth'][train]), cal['train_median'], atol=1e-8, rtol=0):
            raise ValueError('training median mismatch')
        if not np.isclose(np.max(d['truth'][train]), cal['train_max'], atol=1e-8, rtol=0):
            raise ValueError('training cap mismatch')
        if not np.isclose(np.median(d['truth'][ok]-d['fit_raw'][ok]), cal['median_residual'], atol=1e-8, rtol=0):
            raise ValueError('training median residual mismatch')
        val_success = val & d['fit_success']
        if not val_success.any():
            raise ValueError('no successful validation fits')
        if model['prior']['n_validation'] != int(val_success.sum()):
            raise ValueError('validation fit count mismatch')
        validation_scores = []
        for s in SIGMAS:
            pred = predictions(d, model, s)['prior']
            validation_scores.append(float(np.mean(abs(pred[val_success]-d['truth'][val_success]))))
        if not np.allclose(validation_scores, model['prior']['validation_mae'], atol=1e-6, rtol=0):
            raise ValueError('validation sigma MAE mismatch')
        if SIGMAS[int(np.argmin(validation_scores))] != sigma:
            raise ValueError('selected sigma mismatch')
        for name, mask in (('train', train), ('validation', val)):
            subset = {key: value[mask] for key, value in d.items() if isinstance(value, np.ndarray) and value.shape[:1] == mask.shape}
            _compare_groups([subset], summary[name], manifest['bootstrap_seed'], manifest['bootstrap_resamples'])
    else:
        _compare_groups(arrays, summary, manifest['bootstrap_seed'], manifest['bootstrap_resamples'])
    return {'status': 'verified', 'kind': manifest['kind'], 'phase': manifest['phase'],
            'n_rows': sum(len(d['truth']) for d in arrays), 'max_prediction_error': max_diff,
            'max_raw_threshold_error': max_raw_error,
            'selected_sigma': sigma, 'validation_mae': validation_scores,
            'boundary_posterior_medians': {str(s): posterior_median([0., 1.], s).tolist() for s in SIGMAS},
            'limitations': 'Local hashes establish artifact consistency; prior uses an approximate clipped-Gaussian fit-error law.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--training', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = (Path('experiments')/'results').resolve()
    if args.output.resolve().is_relative_to(results):
        parser.error('output must be outside experiments/results')
    report = verify(args.root, args.training)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
