import json
from pathlib import Path

import numpy as np
import pytest

from scripts.verify_dimer_calibration import (KNOTS, METHODS, PAIRS, SIGMAS, _bootstrap,
    digest, posterior_median, predictions, verify)
from src.evaluation.dimer_calibration import posterior_k_median
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time


def make_artifact(path):
    path.mkdir()
    k = np.array([0., .2, .6, .1, 1.])
    state = np.array([1., 1j, .7, .4j]); state = state/np.linalg.norm(state)
    states = np.broadcast_to(state, (len(k), 4)).copy()
    raw = np.array([float(threshold_time(coherence_coordinates(np.outer(v, v.conj())),
                           dimer_rates(.8, .1, .2, float(ki)))) for v, ki in zip(states, k)])
    split = np.array(['train']*2+['validation']*3)
    train, val = split == 'train', split == 'validation'
    first = np.float32(121.)
    second = np.nextafter(first, np.float32(np.inf))
    truth = raw.astype(np.float32)
    truth[train] = [first, second]
    truth[val] = np.clip(raw[val], 20, float(second))
    model = {'schema': 'dimer_calibration_model_v1', 'knots': KNOTS.tolist(),
             'sigma_candidates': list(SIGMAS), 'calibrator': {
                 'coefficients': [0.]*9, 'median_residual': float(np.median(truth[train].astype(float)-raw[train])),
                 'train_median': float(np.median(truth[train])), 'train_max': float(max(truth[train])),
                 'n_train': 2, 'n_successful': 2}, 'prior': {'sigma': 0., 'n_validation': 3}}
    d = {'J': np.full(len(k), .8), 'k': k, 'state_energy': states,
         'fit_raw': raw, 'fit_success': np.ones(len(k), dtype=bool), 'truth': truth,
         'split': split, 'defined': np.ones(len(k), bool), 'censored': np.zeros(len(k), bool)}
    scores = [float(np.mean(abs(predictions(d, model, s)['prior'][val]-truth[val]))) for s in SIGMAS]
    model['prior']['validation_mae'] = scores
    assert int(np.argmin(scores)) == 0
    for name, value in predictions(d, model, 0).items():
        d[f'pred_{name}'] = value
    summary = {}
    for subset, mask in (('train', train), ('validation', val)):
        group = {'methods': {}, 'paired': {}}
        for method in METHODS:
            errors = d[f'pred_{method}'][mask]-truth[mask]
            group['methods'][method] = {'n': len(errors), 'mae': float(np.mean(abs(errors)))}
        for a, b in PAIRS:
            delta = abs(d[f'pred_{a}'][mask]-truth[mask])-abs(d[f'pred_{b}'][mask]-truth[mask])
            value, ci = _bootstrap([delta], 152759, 5000)
            group['paired'][f'{a}_minus_{b}'] = {'n': len(delta), 'estimate': value, 'interval': ci.tolist()}
        summary[subset] = group
    (path/'model.json').write_text(json.dumps(model))
    (path/'summary.json').write_text(json.dumps(summary))
    np.savez(path/'development.npz', **d)
    manifest = {'schema': 'dimer_calibration_study_v1', 'kind': 'training', 'phase': 'pilot',
                'bootstrap_seed': 152759, 'bootstrap_resamples': 5000,
                'model_sha256': digest(path/'model.json'), 'summary_sha256': digest(path/'summary.json'),
                'rows_sha256': {'development.npz': digest(path/'development.npz')}}
    (path/'manifest.json').write_text(json.dumps(manifest))
    return d


def test_independent_posterior_matches_boundary_law():
    observed = np.array([0., 1e-8, .05, .5, .99, 1.])
    for sigma in SIGMAS:
        np.testing.assert_array_equal(posterior_median(observed, sigma), posterior_k_median(observed, sigma))
    with pytest.raises(ValueError):
        posterior_median([1.1], .05)


def test_synthetic_audit_and_tampering(tmp_path):
    path = tmp_path/'artifact'; make_artifact(path)
    report = verify(path)
    assert report['status'] == 'verified' and report['n_rows'] == 5
    assert report['selected_sigma'] == 0 and report['max_prediction_error'] < 1e-12
    assert report['boundary_posterior_medians']['0.0'] == [0., 1.]
    file = path/'development.npz'
    file.write_bytes(file.read_bytes()+b'x')
    with pytest.raises(ValueError, match='rows hash'):
        verify(path)


def test_paired_bootstrap_order_matches_manual_draws():
    strata = [np.array([1., 2., 4.]), np.array([-1., 3.])]
    point, interval = _bootstrap(strata, 152759, 5000)
    rng = np.random.default_rng(152759)
    draws = sum(x[rng.integers(0, len(x), (5000, len(x)))].mean(axis=1) for x in strata)/2
    assert point == pytest.approx((strata[0].mean()+strata[1].mean())/2)
    np.testing.assert_allclose(interval, np.quantile(draws, [.025, .975]))
