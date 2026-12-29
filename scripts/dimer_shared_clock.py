#!/usr/bin/env python3
"""Paired hidden-bath and shared-clock dimer reconstruction experiment.

Only the pilot is run by default. This is separate from the calibrated study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.signal import lfilter
from scipy.special import j0

from src.physics.dimer_exposure import integral_at, invert_exposure
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.evaluation.dimer_probe import (infer_probe, infer_unit_clock, probe_delay,
                                        probe_probabilities, sample_probe_counts)
from src.physics.dimer_modes import (DimerRates, ENERGY_BASIS, coherence_coordinates,
                                     dimer_rates, threshold_time)

ROOT = Path(__file__).resolve().parents[1]
JS = (0.4, 0.8, 1.2)
ENSEMBLES = ('mixed', 'pure')
PATHS = ('constant', 'ou')
METHODS = ('free', 'unit', 'oracle')
DESIGNS = ('five', 'nine')
FINAL_SEEDS = (152631, 152632, 152633)
SOURCES = ('src/physics/dimer_modes.py', 'src/evaluation/dimer_measurements.py',
           'src/evaluation/dimer_probe.py', 'src/physics/dimer_exposure.py',
           'scripts/dimer_shared_clock.py')


def rng_for(seed: int, *key: int) -> np.random.Generator:
    """Use a named per-case stream so scheduling does not change results."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def sample_state(rng: np.random.Generator, ensemble: str) -> np.ndarray:
    """Sample a normalized complex Wishart state or a Haar pure state."""
    n = 4 if ensemble == 'mixed' else 1
    z = rng.normal(size=(4, n)) + 1j * rng.normal(size=(4, n))
    rho = z @ z.conj().T
    return rho / np.trace(rho).real


def ou_exposure(rng: np.random.Generator, delay: float, target: float) -> tuple[float, float, bool]:
    """Draw stationary lognormal OU; integrate linearly interpolated intensity."""
    dt, horizon, s, tau = .01, 800., .3, 2.
    noise = rng.standard_normal(round(horizon / dt) + 1)
    a = np.exp(-dt / tau)
    b = np.sqrt(1 - a*a)
    x, _ = lfilter([b], [1., -a], noise, zi=[(1-b)*noise[0]])
    factor = np.exp(s*x - s*s/2)
    grid = np.linspace(0., horizon, len(noise))
    integral = np.r_[0., np.cumsum(np.diff(grid)*(factor[:-1] + factor[1:])/2)]
    exposure = float(integral_at(delay, grid, factor, integral))
    crossing, censored = invert_exposure(target, grid, factor, integral)
    return exposure, crossing, censored


def constant_crossing(lifetime: float, horizon: float = 800.) -> tuple[float, bool]:
    """An event at the observation horizon is observed, not censored."""
    if not np.isfinite(lifetime) or lifetime < 0:
        raise ValueError('invalid lifetime')
    return min(horizon, lifetime), lifetime > horizon


class FastMap:
    """Affine map represented by precomputed decay-mode templates.

    For perpendicular five-cell axes, singlet transfer and diagonal rank-two
    nuisance modes do not enter; the triplet population contrast M_z does.
    Nine cells are all at time zero. Templates are checked against propagation.
    """
    def __init__(self, J: float, design: str):
        self.h = probe_delay(J)
        self.design = design
        self.cells = protocol_cells(design, self.h)
        examples = [(0.01, 0.01, 0.01), (0.03, 0.01, 0.01),
                    (0.01, 0.01, 0.03), (0.01, 0.04, 0.01)]
        maps, weights = [], []
        for d, u, q in examples:
            rate = DimerRates(4*J, d, u, q)
            model = build_measurement_map(rate, self.cells)
            maps.append(np.concatenate((model.offset[..., None], model.matrix), axis=-1))
            weights.append(self._weights(rate, self.h))
        self.templates = np.linalg.solve(np.asarray(weights), np.asarray(maps).reshape(4, -1))
        self.shape = maps[0].shape
        check = DimerRates(4*J, .022, .017, .014)
        actual = build_measurement_map(check, self.cells)
        exact = np.concatenate((actual.offset[..., None], actual.matrix), axis=-1)
        approximation = self.array(check, self.h)
        self.template_error = float(np.max(np.abs(exact - approximation)))
        if self.template_error > 1e-10:
            raise ValueError(f'{design} template mismatch: {self.template_error}')

    @staticmethod
    def _weights(rate: DimerRates, exposure: float) -> np.ndarray:
        return np.array([1., np.exp(-rate.rank1*exposure), np.exp(-rate.rank2*exposure),
                         np.exp(-rate.singlet_triplet*exposure)])

    def array(self, rates: DimerRates, exposure: float) -> np.ndarray:
        return (self._weights(rates, exposure) @ self.templates).reshape(self.shape)

    def probabilities(self, rho: np.ndarray, rates: DimerRates, exposure: float) -> np.ndarray:
        energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
        parameters = np.r_[coherence_coordinates(energy), np.diag(energy).real[:3] - .25]
        model = self.array(rates, exposure)
        p = model[..., 0] + model[..., 1:] @ parameters
        if np.min(p) < -1e-9 or np.max(p) > 1 + 1e-9:
            raise ValueError('invalid true measurement probability')
        p = np.clip(p, 0, 1)
        return p / p.sum(axis=-1, keepdims=True)

    def estimate(self, counts: np.ndarray, rates: DimerRates, exposure: float) -> np.ndarray:
        """Unweighted least squares with the affine nuisance parameters."""
        total = counts.sum(axis=-1, keepdims=True)
        if np.any(~np.isfinite(counts)) or np.any(counts < 0) or np.any(total <= 0):
            raise ValueError('missing or invalid cell counts')
        model = self.array(rates, exposure)
        matrix = model[..., 1:].reshape(-1, 15)
        rhs = (counts / total - model[..., 0]).reshape(-1)
        inverse = np.linalg.pinv(matrix)
        # A rank-deficient or numerically collapsed design must not silently pass.
        residual = np.linalg.norm(np.eye(15)[:12] @ (np.eye(15) - inverse @ matrix), ord=2)
        if not np.isfinite(residual) or residual > 1e-7:
            raise ValueError('coherences are not numerically identifiable')
        return (inverse @ rhs)[:12]


def estimate_probe(counts: np.ndarray, J: float, h: float) -> tuple[float, float, float, bool, str]:
    fit = infer_probe(counts, J)
    k, exposure = float(fit.k), float(fit.exposure)
    status = str(fit.status)
    fallback = not (np.isfinite(k) and np.isfinite(exposure) and exposure >= 0)
    if fallback:
        k, exposure = .5, h
    unit = float(infer_unit_clock(counts, J))
    return k, exposure, unit, fallback, status


def forecast(coords: np.ndarray, rates: DimerRates, exposure: float, h: float) -> tuple[float, bool]:
    """Forecast future intensity one; do not condition on survival at h."""
    fallback = bool(np.max(np.abs(coords)) < 1e-12)
    if fallback:
        positive = np.array([rates.rank1, rates.rank2, rates.singlet_triplet])
        if np.min(positive) <= 0:
            raise ValueError('zero rate prevents midpoint fallback')
        lifetime = (1 / positive.max() + 1 / positive.min()) / 2
    else:
        lifetime = float(threshold_time(coords, rates))
    if not np.isfinite(lifetime):
        raise ValueError('invalid reconstructed threshold')
    return max(0., h + lifetime - exposure), fallback


def stratified_interval(delta: np.ndarray, strata: np.ndarray, seed: int, n_boot: int = 5000) -> list[float] | None:
    valid = np.isfinite(delta)
    if not valid.any():
        return None
    rng = rng_for(seed, 991)
    values = np.zeros(n_boot)
    count = 0
    for label in np.unique(strata[valid], axis=0):
        subset = delta[valid & np.all(strata == label, axis=1)]
        draws = rng.integers(0, len(subset), size=(n_boot, len(subset)))
        values += subset[draws].sum(axis=1)
        count += len(subset)
    return np.quantile(values / count, [.025, .975]).tolist()


def metrics(cases: dict, forecasts: np.ndarray, budgets: list[int]) -> dict:
    """Summarize matched known events; censoring and errors remain visible."""
    output = {}
    strata = np.column_stack((cases['seed'], cases['J']))
    for ensemble_index, ensemble in enumerate(ENSEMBLES):
        for pi, path in enumerate(PATHS):
            for bi, budget in enumerate(budgets):
                for di, design in enumerate(DESIGNS):
                    prefix = f'{ensemble}/{path}/{budget}/{design}'
                    groups = {'all': cases['ensemble'] == ensemble_index}
                    groups.update({str(j): (cases['ensemble'] == ensemble_index) & (cases['J'] == j) for j in JS})
                    for group, selection in groups.items():
                        target = cases['crossing'][:, pi]
                        eligible = selection & ~cases['censored'][:, pi]
                        pred = forecasts[:, pi, bi, di, :]
                        paired = eligible & np.isfinite(pred[:, 0]) & np.isfinite(pred[:, 1])
                        row = {'n_cases': int(selection.sum()), 'n_censored': int((selection & cases['censored'][:, pi]).sum()),
                               'n_early': int((eligible & (target <= cases['h'])).sum()),
                               'paired_n': int(paired.sum()), 'methods': {}}
                        for mi, method in enumerate(METHODS):
                            valid = eligible & np.isfinite(pred[:, mi])
                            row['methods'][method] = {
                                'n': int(valid.sum()),
                                'failures': int((eligible & ~np.isfinite(pred[:, mi])).sum()),
                                'mae': float(np.abs(pred[valid, mi] - target[valid]).mean()) if valid.any() else None,
                                'mean_bias': float((pred[valid, mi] - target[valid]).mean()) if valid.any() else None,
                                'p90_absolute_error': float(np.quantile(np.abs(pred[valid, mi] - target[valid]), .9)) if valid.any() else None,
                                'nonfinite_all_cases': int((selection & ~np.isfinite(pred[:, mi])).sum()),
                            }
                        if paired.any():
                            diff = np.full(len(target), np.nan)
                            diff[paired] = np.abs(pred[paired, 0]-target[paired]) - np.abs(pred[paired, 1]-target[paired])
                            row['paired_delta_mae_free_minus_unit'] = float(np.nanmean(diff))
                            row['paired_delta_percentile_95'] = stratified_interval(diff, strata, 152699)
                        output[f'{prefix}/{group}'] = row
    return output


DIAGNOSTICS = ('k_error', 'W_error', 'five_coord_max_error', 'nine_coord_max_error',
               'five_lifetime_error', 'nine_lifetime_error', 'oracle_calendar_abs_error')


def array_digest(value: np.ndarray) -> str:
    """Hash shape, dtype and C-order data, independently of NPZ compression."""
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(value.shape).encode())
    h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def probe_metrics(cases: dict, estimates: dict, budgets: list[int]) -> dict:
    result = {}
    for pi, path in enumerate(PATHS):
        for bi, budget in enumerate(budgets):
            for group, mask in [('all', np.ones(len(cases['seed']), dtype=bool))] + [
                    (str(j), cases['J'] == j) for j in JS]:
                values = estimates['probe_estimates'][:, pi, bi]
                valid = mask & np.all(np.isfinite(values), axis=1)
                status = estimates['probe_status'][:, pi, bi]
                n = int(mask.sum())
                result[f'{path}/{budget}/{group}'] = {
                    'n': n, 'valid': int(valid.sum()),
                    'k_mae_free': float(np.mean(np.abs(values[valid, 0] - cases['k'][valid]))) if valid.any() else None,
                    'k_mae_unit': float(np.mean(np.abs(values[valid, 2] - cases['k'][valid]))) if valid.any() else None,
                    'W_mae_free': float(np.mean(np.abs(values[valid, 1] - cases['exposure_h'][valid, pi]))) if valid.any() else None,
                    'W_mae_unit': float(np.mean(np.abs(cases['h'][valid] - cases['exposure_h'][valid, pi]))) if valid.any() else None,
                    'free_status_counts': {str(x): int(np.count_nonzero(mask & (status == x))) for x in np.unique(status[mask])},
                    'free_k_endpoint_counts': {str(k): int(np.count_nonzero(valid & np.isclose(values[:, 0], k, atol=1e-12, rtol=0))) for k in (0., 1.)},
                    'unit_k_endpoint_counts': {str(k): int(np.count_nonzero(valid & np.isclose(values[:, 2], k, atol=1e-12, rtol=0))) for k in (0., 1.)},
                    'denominator': n}
    return result


def recompute_metrics(cases: dict, predictions: dict, config: dict, errors: list) -> dict:
    """Rebuild metrics from persisted arrays and the declared numerical errors."""
    diagnostics = {}
    for pi, path in enumerate(PATHS):
        diagnostics[path] = {}
        for name in DIAGNOSTICS:
            vals = cases['diagnostic_' + name][:, pi]
            finite = vals[np.isfinite(vals)]
            diagnostics[path][name] = {'n': len(finite), 'max': float(finite.max()) if len(finite) else None,
                                      'mean': float(finite.mean()) if len(finite) else None}
    return {'groups': metrics(cases, predictions['forecasts'], config['budgets']),
            'probe': probe_metrics(cases, predictions, config['budgets']),
            'numerical_errors': errors,
            'probe_fallback_count': int(predictions['probe_fallback'].sum()),
            'forecast_fallback_count': int(predictions['forecast_fallback'].sum()),
            'noiseless_diagnostics': diagnostics}


def validate_arrays(config: dict, cases: dict, obs: dict, pred: dict) -> dict:
    """Reject tampering, malformed arrays, broken pairing, and bad shot totals."""
    for filename, arrays in [('cases.npz', cases), ('observations.npz', obs), ('forecasts.npz', pred)]:
        recorded = config['array_sha256'][filename]
        if set(recorded) != set(arrays):
            raise ValueError(f'{filename}: array names changed')
        for name, value in arrays.items():
            if array_digest(value) != recorded[name]:
                raise ValueError(f'{filename}: array digest mismatch for {name}')
            if list(value.shape) != config['array_shapes'][filename][name]:
                raise ValueError(f'{filename}: recorded shape mismatch for {name}')
    n = len(cases['seed'])
    nb = len(config['budgets'])
    expected_rows = [(seed, j, e, i) for seed in config['seeds'] for j in JS
                     for e in range(len(ENSEMBLES)) for i in range(config['n_per_J_ensemble_seed'])]
    actual_rows = list(zip(cases['seed'].tolist(), cases['J'].tolist(),
                           cases['ensemble'].tolist(), cases['index'].tolist()))
    if actual_rows != expected_rows:
        raise ValueError('case identities or row ordering do not match configuration')
    ids = np.arange(n)
    if not (np.array_equal(cases['case_id'], ids) and np.array_equal(obs['case_id'], ids)
            and np.array_equal(pred['case_id'], ids)):
        raise ValueError('paired case IDs differ')
    shapes = {'exposure_h': (n, 2), 'crossing': (n, 2), 'censored': (n, 2)}
    shapes.update({'diagnostic_' + name: (n, 2) for name in DIAGNOSTICS})
    for name in ('case_id', 'seed', 'J', 'ensemble', 'index', 'k', 'h', 'lifetime_exposure'):
        shapes[name] = (n,)
    for name, shape in shapes.items():
        if cases[name].shape != shape:
            raise ValueError(f'cases: bad shape for {name}')
    expected_shapes = {'probe': (n, 2, nb, 4), 'five': (n, 2, nb, 5, 4), 'nine': (n, 2, nb, 9, 4)}
    for name, shape in expected_shapes.items():
        if obs[name].shape != shape or np.any(obs[name] < 0) or not np.issubdtype(obs[name].dtype, np.integer):
            raise ValueError(f'observations: invalid {name} counts')
    shape = (n, 2, nb, 2, 3)
    for name, expected in {'forecasts': shape, 'coordinates': shape+(12,), 'forecast_fallback': shape,
                           'probe_estimates': (n, 2, nb, 3), 'probe_fallback': (n, 2, nb),
                           'probe_status': (n, 2, nb)}.items():
        if pred[name].shape != expected:
            raise ValueError(f'forecasts: bad shape for {name}')
    if cases['censored'].dtype != bool or pred['probe_fallback'].dtype != bool or pred['forecast_fallback'].dtype != bool:
        raise ValueError('flags must be boolean')
    if any(not np.isfinite(cases[name]).all() for name in ('k', 'h', 'lifetime_exposure', 'exposure_h', 'crossing')):
        raise ValueError('nonfinite case values')
    if np.any((cases['k'] < 0) | (cases['k'] > 1)) or np.any(cases['exposure_h'] < 0):
        raise ValueError('invalid bath or exposure values')
    if not np.allclose(cases['h'], [probe_delay(j) for j in cases['J']], atol=1e-12, rtol=0):
        raise ValueError('delay does not match J')
    if not np.array_equal(cases['exposure_h'][:, 0], cases['h']):
        raise ValueError('constant path exposure mismatch')
    if not np.array_equal(cases['censored'][:, 0], cases['lifetime_exposure'] > 800):
        raise ValueError('constant path censor mismatch')
    if not np.allclose(cases['crossing'][:, 0], np.minimum(cases['lifetime_exposure'], 800), atol=0, rtol=0):
        raise ValueError('constant path crossing mismatch')
    if np.any((cases['crossing'] < 0) | (cases['crossing'] > 800)) or np.any(cases['censored'] & (cases['crossing'] != 800)):
        raise ValueError('invalid crossing or censor flags')
    missing = {}
    for bi, budget in enumerate(config['budgets']):
        for name, cells in [('probe', 1), ('five', 5), ('nine', 9)]:
            total = obs[name][:, :, bi].sum(axis=-1)
            expected = budget*2//5 if name == 'probe' else (budget-budget*2//5)//cells
            if np.any((total != expected) & (total != 0)):
                raise ValueError(f'{name}: incorrect shot totals')
            missing[f'{name}/{budget}'] = int(np.count_nonzero(total == 0))
    for bi, budget in enumerate(config['budgets']):
        missing_probe = obs['probe'][:, :, bi].sum(axis=-1) == 0
        if np.any(missing_probe & (pred['probe_status'][:, :, bi] != 'error')):
            raise ValueError('missing probe without error status')
        for di, design in enumerate(DESIGNS):
            missing_target = np.any(obs[design][:, :, bi].sum(axis=-1) == 0, axis=-1)
            if np.any(missing_target & np.isfinite(pred['forecasts'][:, :, bi, di]).any(axis=-1)):
                raise ValueError('missing target with a finite prediction')
    for name in DIAGNOSTICS:
        values = cases['diagnostic_' + name]
        allowed_nan = cases['censored'] if name == 'oracle_calendar_abs_error' else np.zeros((n, 2), bool)
        if np.any(np.isinf(values)) or np.any(np.isnan(values) != allowed_nan):
            raise ValueError(f'invalid noiseless diagnostic {name}')
    for name in ('forecasts', 'coordinates', 'probe_estimates'):
        if np.any(np.isinf(pred[name])):
            raise ValueError(f'infinite forecast data: {name}')
    valid_predictions = np.isfinite(pred['forecasts'])
    valid_coords = np.isfinite(pred['coordinates']).all(axis=-1)
    if not np.array_equal(valid_predictions, valid_coords):
        raise ValueError('prediction and coordinate availability disagree')
    if np.any(pred['forecast_fallback'] & ~valid_predictions):
        raise ValueError('forecast fallback without a prediction')
    status = pred['probe_status']
    allowed = ('interior', 'k_one_boundary', 'k_zero_boundary', 'zero_exposure', 'saturated_exposure', 'error')
    if not np.all(np.isin(status, allowed)):
        raise ValueError('invalid probe status')
    if np.any(pred['probe_fallback'] != np.isin(status, ('zero_exposure', 'saturated_exposure'))):
        raise ValueError('probe fallback/status mismatch')
    if not np.array_equal(np.isfinite(pred['probe_estimates']).all(axis=-1), status != 'error'):
        raise ValueError('probe estimate availability/status mismatch')
    return {'n': n, 'missing_observation_cells': missing,
            'nonfinite_forecasts': int((~valid_predictions).sum())}


def summarize(path: Path) -> dict:
    """Validate persisted arrays and recompute all numerical summaries."""
    config = json.loads((path/'config.json').read_text())
    arrays = []
    for name in ('cases.npz', 'observations.npz', 'forecasts.npz'):
        with np.load(path/name, allow_pickle=False) as archive:
            arrays.append({key: archive[key] for key in archive.files})
    cases, obs, predictions = arrays
    validation = validate_arrays(config, cases, obs, predictions)
    saved = json.loads((path/'metrics.json').read_text())
    recalculated = recompute_metrics(cases, predictions, config, saved['numerical_errors'])
    if recalculated != saved:
        raise ValueError('saved metrics do not match recomputed metrics')
    return {'validation': validation, 'metrics_match_saved': True,
            'limitations': ['Hashes are integrity checks against the local config, not signatures; the OU path is not stored, so calendar crossings cannot be rederived from arrays alone.'],
            'metrics': recalculated}


def simulate_case(row: int, seed: int, ji: int, J: float, ei: int, ensemble: str,
                  index: int, budgets: list[int], models: dict, cases: dict,
                  forecast_values: np.ndarray, coords_out: np.ndarray,
                  forecast_fallback: np.ndarray, probe_est: np.ndarray,
                  probe_fallback: np.ndarray, probe_status: np.ndarray,
                  observations: dict, errors: list, diagnostic: list) -> None:
    """Generate both paths and their shared, paired measurement designs."""
    h = probe_delay(J)
    base = (ji, ei, index)
    rho = sample_state(rng_for(seed, *base, 0), ensemble)
    x = rng_for(seed, *base, 1).uniform(0, 2*np.pi)
    k = float(j0(x)**2)
    rates = dimer_rates(J, .1, .2, k)
    actual_coords = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
    lifetime = float(threshold_time(actual_coords, rates))
    if not np.isfinite(lifetime):
        raise ValueError('true threshold unavailable')
    w, t, censored = ou_exposure(rng_for(seed, *base, 2), h, lifetime)
    for name, value in [('seed', seed), ('J', J), ('ensemble', ei), ('index', index),
                        ('k', k), ('h', h), ('lifetime_exposure', lifetime)]:
        cases[name][row] = value
    cases['exposure_h'][row] = [h, w]
    constant_t, constant_censored = constant_crossing(lifetime)
    cases['crossing'][row] = [constant_t, t]
    cases['censored'][row] = [constant_censored, censored]
    for pi, path in enumerate(PATHS):
        exposure = cases['exposure_h'][row, pi]
        # Fractional counts implement exact noiseless frequencies.
        free_k, free_w, unit_k, _, _ = estimate_probe(probe_probabilities(J, k, exposure)*1e9, J, h)
        diag = {'case': row, 'path': path, 'k_error': abs(free_k-k), 'W_error': abs(free_w-exposure)}
        oracle_pred, _ = forecast(actual_coords, rates, exposure, h)
        diag['oracle_calendar_abs_error'] = (
            abs(oracle_pred - cases['crossing'][row, pi])
            if not cases['censored'][row, pi] else None)
        for di, design in enumerate(DESIGNS):
            model = models[J, design]
            probs = model.probabilities(rho, rates, exposure)
            noiseless = model.estimate(probs, dimer_rates(J, .1, .2, free_k), free_w)
            diag[f'{design}_coord_max_error'] = float(np.max(np.abs(noiseless-actual_coords)))
            diag[f'{design}_lifetime_error'] = abs(float(threshold_time(noiseless, dimer_rates(J,.1,.2,free_k))) - lifetime)
        diagnostic.append(diag)
        for bi, budget in enumerate(budgets):
            probe_n = budget*2//5
            try:
                probe_counts = sample_probe_counts(J, k, exposure, probe_n, rng_for(seed, *base, 3, pi, bi))
                observations['probe'][row, pi, bi] = probe_counts
                free_k, free_w, unit_k, fallback, status = estimate_probe(probe_counts, J, h)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                probe_status[row, pi, bi] = 'error'
                errors.append({'case': row, 'path': path, 'budget': budget,
                               'design': 'probe', 'error': str(exc)})
                continue
            probe_est[row, pi, bi] = [free_k, free_w, unit_k]
            probe_fallback[row, pi, bi] = fallback
            probe_status[row, pi, bi] = status
            for di, design in enumerate(DESIGNS):
                model = models[J, design]
                shots = (budget - probe_n) // len(model.cells)
                if shots*len(model.cells) != budget-probe_n:
                    raise ValueError('budget must divide equally over target cells')
                probabilities = model.probabilities(rho, rates, exposure)
                target_rng = rng_for(seed, *base, 4, pi, bi, di)
                try:
                    target_counts = np.array([target_rng.multinomial(shots, p) for p in probabilities])
                except (ValueError, FloatingPointError) as exc:
                    errors.append({'case': row, 'path': path, 'budget': budget,
                                   'design': design, 'error': str(exc)})
                    continue
                observations[design][row, pi, bi] = target_counts
                for mi, (estimated_k, estimated_w) in enumerate(((free_k, free_w), (unit_k, h), (k, exposure))):
                    try:
                        fitted_rates = dimer_rates(J, .1, .2, estimated_k)
                        coords = model.estimate(target_counts, fitted_rates, estimated_w)
                        prediction, used_fallback = forecast(coords, fitted_rates, estimated_w, h)
                        coords_out[row, pi, bi, di, mi] = coords
                        forecast_values[row, pi, bi, di, mi] = prediction
                        forecast_fallback[row, pi, bi, di, mi] = used_fallback
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        errors.append({'case': row, 'path': path, 'budget': budget, 'design': design,
                                       'method': METHODS[mi], 'error': str(exc)})


def run(out: Path, pilot: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    seeds = [152621] if pilot else list(FINAL_SEEDS)
    n = 6 if pilot else 64
    budgets = [6300] if pilot else [6300, 63000, 189000]
    models = {(j, design): FastMap(j, design) for j in JS for design in DESIGNS}
    count = len(seeds) * len(JS) * len(ENSEMBLES) * n
    cases = {k: np.zeros(count, dtype=dtype) for k, dtype in
             [('seed', int), ('J', float), ('ensemble', int), ('index', int), ('k', float), ('h', float), ('lifetime_exposure', float)]}
    cases['exposure_h'] = np.zeros((count, 2))
    cases['crossing'] = np.zeros((count, 2))
    cases['censored'] = np.zeros((count, 2), dtype=bool)
    forecast_values = np.full((count, 2, len(budgets), 2, 3), np.nan)
    coords_out = np.full(forecast_values.shape + (12,), np.nan)
    forecast_fallback = np.zeros(forecast_values.shape, dtype=bool)
    probe_est = np.full((count, 2, len(budgets), 3), np.nan)
    probe_fallback = np.zeros((count, 2, len(budgets)), dtype=bool)
    probe_status = np.full((count, 2, len(budgets)), '', dtype='<U32')
    observations = {'probe': np.zeros((count, 2, len(budgets), 4), dtype=int)}
    for design in DESIGNS:
        observations[design] = np.zeros((count, 2, len(budgets), 5 if design == 'five' else 9, 4), dtype=int)
    errors = []
    diagnostic = []
    row = 0
    for seed in seeds:
        for ji, J in enumerate(JS):
            for ei, ensemble in enumerate(ENSEMBLES):
                for index in range(n):
                    simulate_case(row, seed, ji, J, ei, ensemble, index, budgets,
                                  models, cases, forecast_values, coords_out, forecast_fallback,
                                  probe_est, probe_fallback, probe_status, observations, errors, diagnostic)
                    row += 1
    elapsed = time.perf_counter()-start
    cases['case_id'] = np.arange(count)
    for name in DIAGNOSTICS:
        cases['diagnostic_' + name] = np.full((count, 2), np.nan)
    for entry in diagnostic:
        for name in DIAGNOSTICS:
            if entry[name] is not None:
                cases['diagnostic_' + name][entry['case'], PATHS.index(entry['path'])] = entry[name]
    observations['case_id'] = np.arange(count)
    predictions = {'case_id': np.arange(count), 'forecasts': forecast_values, 'coordinates': coords_out,
                   'probe_estimates': probe_est, 'probe_fallback': probe_fallback,
                   'probe_status': probe_status, 'forecast_fallback': forecast_fallback}
    config = {
        'mode': 'pilot' if pilot else 'final',
        'seeds': seeds,
        'n_per_J_ensemble_seed': n,
        'J': JS,
        'g': .1,
        'theta': .2,
        'k_distribution': 'J0(x)^2, x uniform on [0, 2pi]',
        'state_distributions': {
            'mixed': 'normalized complex 4x4 Ginibre Wishart',
            'pure': 'normalized complex Gaussian Haar vector',
        },
        'outcomes': ['++', '+-', '-+', '--'],
        'array_axes': {
            'cases': ['case', 'path'],
            'probe': ['case', 'path', 'budget', 'outcome'],
            'target': ['case', 'path', 'budget', 'cell', 'outcome'],
            'forecasts': ['case', 'path', 'budget', 'design', 'method'],
        },
        'environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'platform': platform.platform(),
        },
        'ensembles': ENSEMBLES,
        'paths': PATHS,
        'designs': DESIGNS,
        'methods': METHODS,
        'budgets': budgets,
        'primary': {
            'ensemble': 'mixed', 'path': 'ou', 'design': 'five',
            'budget': 63000, 'contrast': 'free minus unit MAE',
        },
        'probe_fraction': .4,
        'shots': '60% equally divided across target cells',
        'rng_spawn_keys': (
            '(J index, ensemble index, case index, stream; streams 0 state, '
            '1 k, 2 OU, 3 probe, 4 target; path/budget/design indices follow)'
        ),
        'ou': {'s': .3, 'tau': 2., 'dt': .01, 'horizon': 800., 'stationary_start': True},
        'bootstrap': {'replicates': 5000, 'strata': ['seed', 'J'], 'seed': 152699},
        'source_sha256': {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in SOURCES
        },
        'template_max_error': max(model.template_error for model in models.values()),
        'elapsed_seconds': elapsed,
    }
    config['array_shapes'] = {filename: {key: list(value.shape) for key, value in arrays.items()}
                              for filename, arrays in [('cases.npz', cases), ('observations.npz', observations), ('forecasts.npz', predictions)]}
    config['array_sha256'] = {
        filename: {key: array_digest(value) for key, value in arrays.items()}
        for filename, arrays in [('cases.npz', cases), ('observations.npz', observations), ('forecasts.npz', predictions)]}
    np.savez_compressed(out/'cases.npz', **cases)
    np.savez_compressed(out/'observations.npz', **observations)
    np.savez_compressed(out/'forecasts.npz', **predictions)
    (out/'config.json').write_text(json.dumps(config, indent=2, allow_nan=False)+'\n')
    output_metrics = recompute_metrics(cases, predictions, config, errors)
    (out/'metrics.json').write_text(json.dumps(output_metrics, indent=2, allow_nan=False)+'\n')
    validate_arrays(config, cases, observations, predictions)
    print(f'{config["mode"]}: {count} cases, {elapsed:.2f} seconds; {len(errors)} numerical failures')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--summarize', type=Path, help='validate and recompute a saved run')
    parser.add_argument('--final', action='store_true', help='run the separately reviewed final design')
    args = parser.parse_args()
    if bool(args.out) == bool(args.summarize) or (args.summarize and args.final):
        parser.error('specify exactly one of --out or --summarize; --final requires --out')
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2, allow_nan=False))
    else:
        run(args.out, pilot=not args.final)


if __name__ == '__main__':
    main()
