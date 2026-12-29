#!/usr/bin/env python3
"""Prospective paired check of dimer fit assumptions on matched windows.

``--phase pilot|final --out NEW_DIR`` creates an exclusive output directory.
``--summarize DIR`` validates stored archives and prints recomputed metrics.
The final phase is declared but must not run before protocol freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from scripts import dimer_window_challenge as challenge

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (152721,), 'final': (152731, 152732, 152733)}
N_PER_SEED = {'pilot': 12, 'final': 200}
ARMS = ('nominal', 'impure', 'dephasing')
BOOTSTRAP_SEED, BOOTSTRAP_N = 152739, 5000
METHODS = ('window_fit', 'window_fit_raw', 'physics_large', 'median_large')
COMPARATORS = ('mean_individual_loss', 'prediction_ensemble', 'original_slope')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_arrays(seed, n):
    """Gather paired cases before inference; never supply them to predictors."""
    from src.evaluation.dimer_stress import generate_matched_cases

    paired = [generate_matched_cases(seed, index) for index in range(n)]
    for index, cases in enumerate(paired):
        if tuple(cases) != ARMS:
            raise ValueError(f'wrong arm ordering for case {index}')
        reference = cases['nominal'].parameters
        if any(cases[arm].parameters != reference for arm in ARMS[1:]):
            raise ValueError(f'physical parameters differ across arms for case {index}')
    params = [cases['nominal'].parameters for cases in paired]
    result = {
        'case_id': np.arange(n, dtype=np.int32),
        'parameters': np.asarray([[p.J, p.x, p.k, p.s, p.tau] for p in params]),
        'counts': np.asarray([[cases[arm].counts for arm in ARMS] for cases in paired], dtype=np.uint16),
        'window': np.asarray([[cases[arm].window for arm in ARMS] for cases in paired], dtype=np.float32),
    }
    fields = ('continuous', 'continuous_censored', 'continuous_defined', 'grid',
              'grid_censored', 'low_initial_coherence', 'initial_coherence', 'threshold_exposure')
    for field in fields:
        result[field] = np.asarray([[getattr(cases[arm].labels, field) for arm in ARMS]
                                    for cases in paired])
    result['continuous_undefined'] = ~result['continuous_defined']
    result['continuous_early'] = (result['continuous_defined'] & ~result['continuous_censored']
                                  & (result['continuous'] <= 20))
    result['grid_early'] = ~result['grid_censored'] & (result['grid'] <= 20)
    return result


def infer_only_windows(windows, frozen):
    """Apply unchanged forecasters with a single flattened window input."""
    windows = np.asarray(windows)
    if windows.ndim != 4 or windows.shape[1:] != (len(ARMS), 20, 15):
        raise ValueError('windows must have shape (cases, 3, 20, 15)')
    flat = windows.reshape(-1, 20, 15)
    prediction = challenge.infer_windows(flat, frozen)
    return {key: value.reshape((len(windows), len(ARMS)) + value.shape[1:])
            for key, value in prediction.items()}


def paired_mask(data):
    """Use exactly the same observed case rows in all arms and methods."""
    valid = (data['continuous_defined'] & ~data['continuous_censored']
             & np.isfinite(data['continuous']))
    return np.all(valid, axis=1)


def losses(data, mask):
    truth = data['continuous'][mask]
    output = {name: abs(data[name][mask]-truth) for name in METHODS}
    for arm in ('large3200', 'control480'):
        residuals = abs(data[arm][mask]-truth[..., None])
        for i in range(challenge.MODEL_COUNT):
            output[f'{arm}_{i}'] = residuals[..., i]
        output[f'{arm}_mean_individual_loss'] = residuals.mean(axis=-1)
    output['large3200_prediction_ensemble'] = abs(data['large3200'][mask].mean(axis=-1)-truth)
    return output


def paired_interval(values_by_seed, draws=BOOTSTRAP_N):
    """Reset the same seed per contrast; resample paired cases within cohort."""
    if any(len(x) == 0 for x in values_by_seed):
        return {'estimate': None, 'percentile_95': None, 'resamples': draws}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.zeros(draws)
    for values in values_by_seed:
        indices = rng.integers(0, len(values), size=(draws, len(values)))
        samples += values[indices].mean(axis=1)
    samples /= len(values_by_seed)
    return {'estimate': float(np.mean([x.mean() for x in values_by_seed])),
            'percentile_95': np.quantile(samples, [.025, .975]).tolist(),
            'resamples': draws, 'unit': 'matched case', 'stratified_by': 'cohort seed'}


def aggregate_arm_scores(per_seed):
    """Average per-seed MAE and signed bias with equal cohort weights."""
    aggregate = {}
    for arm in ARMS:
        seed_scores = [row['scores'][arm] for row in per_seed.values()]
        entries = {}
        for name, value in seed_scores[0].items():
            if not isinstance(value, dict):
                continue
            valid = [scores[name] for scores in seed_scores if scores[name]['n'] > 0]
            entries[name] = {
                'n_total': sum(v['n'] for v in valid),
                'seeds_with_rows': len(valid),
                'mae': float(np.mean([v['mae'] for v in valid])) if valid else None,
                'bias': float(np.mean([v['bias'] for v in valid])) if valid else None,
            }
        for family in ('large3200', 'control480'):
            valid = [scores for scores in seed_scores if scores[f'{family}_0']['n'] > 0]
            entries[f'{family}_mean_individual'] = {
                'n_total': sum(scores[f'{family}_0']['n'] for scores in valid),
                'seeds_with_rows': len(valid),
                'mae': float(np.mean([scores[f'{family}_{i}']['mae']
                                      for scores in valid for i in range(challenge.MODEL_COUNT)])) if valid else None,
                'bias': float(np.mean([scores[f'{family}_{i}']['bias']
                                       for scores in valid for i in range(challenge.MODEL_COUNT)])) if valid else None,
            }
        aggregate[arm] = entries
    return {'aggregation': ('equal mean of nonempty per-seed metrics; model initialization '
                            'losses and signed biases averaged, not predictions'),
            'arms': aggregate}


def arm_diagnostics(data, settings):
    """Describe all rows per arm, independently of the paired scoring mask."""
    result = {}
    for i, arm in enumerate(ARMS):
        valid = data['fit_success'][:, i] & np.isfinite(data['fit_J'][:, i]) & np.isfinite(data['fit_k'][:, i])
        jerr = abs(data['fit_J'][valid, i] - data['parameters'][valid, 0])
        kerr = abs(data['fit_k'][valid, i] - data['parameters'][valid, 2])
        observed = data['continuous_defined'][:, i] & ~data['continuous_censored'][:, i]
        cap = settings['large3200']['cap']
        control_cap = settings['control480']['cap']
        result[arm] = {
            'fit_error_n': int(valid.sum()),
            'mean_abs_J_error': float(jerr.mean()) if len(jerr) else None,
            'median_abs_J_error': float(np.median(jerr)) if len(jerr) else None,
            'max_abs_J_error': float(jerr.max()) if len(jerr) else None,
            'mean_abs_k_error': float(kerr.mean()) if len(kerr) else None,
            'median_abs_k_error': float(np.median(kerr)) if len(kerr) else None,
            'max_abs_k_error': float(kerr.max()) if len(kerr) else None,
            'cap_hits': {
                'window_fit': int(np.count_nonzero(data['window_fit'][:, i] == cap)),
                'physics_large': int(np.count_nonzero(data['physics_large'][:, i] == cap)),
                'large3200_per_initialization': np.sum(data['large3200'][:, i] == cap, axis=0).tolist(),
                'control480_per_initialization': np.sum(data['control480'][:, i] == control_cap, axis=0).tolist(),
            },
            'observed_true_above_cap': {
                'large3200': int(np.count_nonzero(observed & (data['continuous'][:, i] > cap))),
                'control480': int(np.count_nonzero(observed & (data['continuous'][:, i] > control_cap))),
            },
        }
    return result


def summarize(data_by_seed, settings):
    per_seed, all_losses = {}, []
    for seed, data in data_by_seed.items():
        mask = paired_mask(data)
        truth = data['continuous'][mask]
        loss = losses(data, mask)
        all_losses.append(loss)
        arms = {}
        for i, arm in enumerate(ARMS):
            projected = {key: value[:, i] for key, value in data.items()
                         if key not in ('case_id', 'parameters')}
            # The imported scorer takes the same window-only forecasts; the
            # paired mask is already applied only once, identically in all arms.
            arms[arm] = challenge.score_seed(projected, 'continuous', mask)
        pair_defined = data['continuous_defined'][:, 0] & data['continuous_defined'][:, 1]
        target_difference = abs(data['continuous'][pair_defined, 0] - data['continuous'][pair_defined, 1])
        per_seed[str(seed)] = {
            'nominal_impure_max_abs_target_difference': (
                float(target_difference.max()) if len(target_difference) else None),
            'n': len(mask), 'paired_n': int(mask.sum()),
            'censored_by_arm': dict(zip(ARMS, data['continuous_censored'].sum(axis=0).astype(int).tolist())),
            'undefined_by_arm': dict(zip(ARMS, (~data['continuous_defined']).sum(axis=0).astype(int).tolist())),
            'early_by_arm': dict(zip(ARMS, data['continuous_early'].sum(axis=0).astype(int).tolist())),
            'fit_fallbacks_by_arm': dict(zip(ARMS, data['fit_fallback'].sum(axis=0).astype(int).tolist())),
            'scores': arms, 'diagnostics': arm_diagnostics(data, settings),
        }
    references = {'mean_individual_loss': 'large3200_mean_individual_loss',
                  'prediction_ensemble': 'large3200_prediction_ensemble',
                  'original_slope': 'physics_large'}
    within_arm = {}
    for i, arm in enumerate(ARMS):
        within_arm[arm] = {
            name: paired_interval([x['window_fit'][:, i] - x[reference][:, i]
                                   for x in all_losses])
            for name, reference in references.items()
        }
    contrasts, deterioration = {}, {}
    for a, arm in ((2, 'dephasing'), (1, 'impure')):
        contrasts[arm] = {}
        for name, reference in references.items():
            contrast = [(x['window_fit'][:, a]-x[reference][:, a]) -
                        (x['window_fit'][:, 0]-x[reference][:, 0]) for x in all_losses]
            contrasts[arm][name] = paired_interval(contrast)
        deterioration[arm] = {
            name: paired_interval([x[name][:, a]-x[name][:, 0] for x in all_losses])
            for name in all_losses[0]
        }
    return {'primary': 'dephasing minus nominal change in fit-minus-mean-individual-Transformer loss',
            'joint_mask': 'continuous defined and uncensored in every arm; no early-case exclusion',
            'per_seed': per_seed, 'aggregate': aggregate_arm_scores(per_seed),
            'within_arm_fit_contrasts': within_arm,
            'contrast_change': contrasts, 'within_method_deterioration': deterioration}


def run(phase, out):
    from src.evaluation.dimer_stress import DEPHASING_RATE
    frozen = challenge.load_frozen()
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    for seed in SEEDS[phase]:
        rows = generate_arrays(seed, N_PER_SEED[phase])
        rows.update(infer_only_windows(rows['window'], frozen))
        data[seed] = rows
        np.savez_compressed(out/f'seed_{seed}.npz', **rows)
    files = [Path('scripts/dimer_assumption_check.py'), Path('scripts/dimer_window_challenge.py'),
             Path('src/evaluation/dimer_stress.py'), Path('src/evaluation/dimer_prefix.py'),
             Path('src/evaluation/dimer_window_fit.py'), Path('src/physics/dimer_modes.py'),
             Path('src/physics/dimer_exposure.py'), Path('scripts/replay_frozen_predictions.py')]
    manifest = {
        'schema_version': 2,
        'phase': phase, 'seeds': SEEDS[phase], 'n_per_seed': N_PER_SEED[phase],
        'arms': ARMS, 'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_resamples': BOOTSTRAP_N,
        'model_seeds': frozen['model_seeds'], 'settings': frozen['settings'],
        'evidence_verification': frozen['verification'],
        'evidence_manifest_sha256': frozen['evidence_manifest_sha256'],
        'checkpoint_sha256': frozen['checkpoint_sha256'],
        'source_sha256': {str(p): digest(ROOT/p) for p in files},
        'raw_sha256': {f'seed_{seed}.npz': digest(out/f'seed_{seed}.npz') for seed in SEEDS[phase]},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'torch': torch.__version__},
        'parameters_columns': ['J', 'x', 'k', 's', 'tau'],
        'feature_names': list(challenge.PAULI_NAMES),
        'prior_family': {'state_nominal': 'Haar pure two-qubit',
                         'state_impure': '0.9 nominal + 0.1 I/4',
                         'dephasing': 'collective Fz dissipator with constant calendar-time rate',
                         'J_uniform': [.4, 1.2], 'x_uniform': [0., float(2*np.pi)],
                         'k': 'J0(x)^2', 's_uniform': [0., .3], 'tau_uniform': [.5, 2.],
                         'ou': 'unit-mean log-normal OU; post-exponentiation factors linearly interpolated',
                         'ou_step': .01, 'horizon': 800.},
        'observation': {'times': list(range(20)), 'prediction_time': 20., 'settings_per_time': 9,
                        'shots_per_setting': 1000, 'feature_count': 15},
        'dephasing_rate': DEPHASING_RATE,
        'design': ('Matched nominal, 0.9 pure + 0.1 I/4, and additional collective dephasing; '
                   'one unchanged unit-clock pure-dimer fit and frozen forecasters; no retuning.'),
    }
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summarize(data, frozen['settings']), indent=2, allow_nan=False)+'\n')


def validated_arrays(out):
    manifest = json.loads((out/'manifest.json').read_text())
    phase = manifest['phase']
    if (manifest.get('schema_version') != 2 or phase not in SEEDS or tuple(manifest['seeds']) != SEEDS[phase]
            or tuple(manifest['arms']) != ARMS or manifest['n_per_seed'] != N_PER_SEED[phase]):
        raise ValueError('unexpected phase, seeds, arms or sample count')
    expected = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    if set(manifest['raw_sha256']) != expected:
        raise ValueError('invalid raw archive names')
    if manifest['feature_names'] != list(challenge.PAULI_NAMES) or not manifest['prior_family']:
        raise ValueError('invalid feature ordering or missing prior family')
    observation = manifest['observation']
    if (observation['times'] != list(range(20)) or observation['prediction_time'] != 20
            or observation['settings_per_time'] != 9 or observation['shots_per_setting'] != 1000
            or observation['feature_count'] != 15):
        raise ValueError('invalid observation design')
    rows = {}
    n = N_PER_SEED[phase]
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        if digest(out/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'raw hash mismatch: {name}')
        with np.load(out/name, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        if (not np.array_equal(data['case_id'], np.arange(n))
                or data['parameters'].shape != (n, 5)
                or data['window'].shape != (n, 3, 20, 15)
                or data['counts'].shape != (n, 3, 20, 9, 4)):
            raise ValueError('invalid paired IDs, input columns or shapes')
        for arm in range(len(ARMS)):
            projected = {key: value[:, arm] for key, value in data.items()
                         if key not in ('case_id', 'parameters')}
            projected['case_id'], projected['parameters'] = data['case_id'], data['parameters']
            if arm == ARMS.index('dephasing'):
                # With a second clock, W(T) is undefined when T is censored.
                censored = projected['continuous_censored']
                exposure = projected['threshold_exposure']
                if np.any(censored & ~np.isnan(exposure)):
                    raise ValueError('censored dephasing exposure must be undefined')
                projected['threshold_exposure'] = np.where(censored, 1., exposure)
            challenge.validate_case_arrays(projected, n, manifest['settings'])
        if (not np.array_equal(data['continuous_defined'][:, 0], data['continuous_defined'][:, 1])
                or not np.array_equal(data['continuous_censored'][:, 0], data['continuous_censored'][:, 1])
                or not np.allclose(data['continuous'][:, 0], data['continuous'][:, 1],
                                   rtol=0, atol=1e-8, equal_nan=True)):
            raise ValueError('nominal and impure relative targets must match')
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
            parser.error('--summarize is separate from generation')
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
