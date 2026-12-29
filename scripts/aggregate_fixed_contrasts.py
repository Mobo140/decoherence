#!/usr/bin/env python3
"""Retrospective fixed-training paired contrasts from authenticated test predictions.

This descriptive sensitivity analysis averages losses across frozen model
initializations, then resamples trajectories within physical cohorts. It does
not train models, generate data, or adjust the original test decisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.replay_frozen_predictions import ROOT, STUDIES, archive, preflight

BOOTSTRAP_SEED = 152781
DRAWS = 30000
SINGLE_PAIRS = (('physics_feature', 'lstm_only'), ('physics_lstm', 'physics_feature'))
SINGLE_SECONDARY = tuple((name, 'physics') for name in ('lstm_only', 'physics_feature', 'physics_lstm'))
DIMER_PAIRS = (('large3200', 'control480'), ('large3200', 'physics_large3200'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_initialization_losses(predictions, truth):
    """Average each trajectory's absolute losses, never model predictions."""
    predictions = np.asarray(predictions, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if (predictions.ndim != 2 or predictions.shape[0] != len(truth)
            or predictions.shape[1] != 3 or not np.isfinite(predictions).all()
            or not np.isfinite(truth).all()):
        raise ValueError('expected finite (cases,3) predictions and aligned truth')
    return np.mean(np.abs(predictions-truth[:, None]), axis=1)


def bootstrap_contrast(deltas, ids, confidence, *, shape_stratified=False, draws=DRAWS):
    """Equal-cohort paired resampling, optionally preserving six shape counts."""
    if len(deltas) != len(ids) or not len(deltas):
        raise ValueError('need matching nonempty cohorts and IDs')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    simulated = np.zeros(draws)
    means = []
    for difference, case_ids in zip(deltas, ids):
        difference = np.asarray(difference, dtype=float)
        case_ids = np.asarray(case_ids)
        if (difference.ndim != 1 or len(difference) == 0 or difference.shape != case_ids.shape
                or not np.isfinite(difference).all() or len(np.unique(case_ids)) != len(case_ids)):
            raise ValueError('invalid paired differences or case IDs')
        means.append(float(difference.mean()))
        if shape_stratified:
            draw = np.zeros(draws)
            for shape in range(6):
                values = difference[case_ids % 6 == shape]
                if not len(values):
                    raise ValueError('each cohort must contain every cyclic shape')
                indices = rng.integers(0, len(values), size=(draws, len(values)))
                draw += (len(values)/len(difference))*values[indices].mean(axis=1)
        else:
            indices = rng.integers(0, len(difference), size=(draws, len(difference)))
            draw = difference[indices].mean(axis=1)
        simulated += draw
    simulated /= len(deltas)
    tail = (1-confidence)/2 if confidence is not None else None
    return {'estimate': float(np.mean(means)), 'percentile_95': np.quantile(simulated, [.025, .975]).tolist(),
            'bonferroni_confidence': confidence,
            'bonferroni_interval': (np.quantile(simulated, [tail, 1-tail]).tolist()
                                     if tail is not None else None),
            'cohort_means': means, 'draws': draws, 'unit': 'trajectory',
            'stratified_by': ['cohort', 'shape index modulo 6'] if shape_stratified else ['cohort']}


def load_cohorts(root, design, manifest, scenario, pair_names):
    """Read only authenticated inputs and matching frozen prediction archives."""
    suffix = f'_{scenario}' if scenario else ''
    cohorts, paths = [], []
    for seed in design['test_seeds']:
        input_name = f'test_inputs{suffix}_{seed}.npz'
        source = archive(root, manifest, input_name)
        paths.append(input_name)
        truth = source['crossing']
        n = len(truth)
        if (n != 200 or not np.array_equal(source['trajectory_id'], np.arange(n))
                or np.any(source['censored']) or not np.isfinite(truth).all()):
            raise ValueError(f'cohort {seed} has unexpected IDs, count, censoring or targets')
        forecasts = {name: [] for name in pair_names}
        for model in design['model_seeds']:
            name = f'predictions{suffix}_{seed}_{model}.npz'
            prediction = archive(root, manifest, name)
            paths.append(name)
            for field in ('crossing', 'censored', 'times', 'trajectory_id'):
                if not np.array_equal(prediction[field], source[field]):
                    raise ValueError(f'metadata mismatch in {name}: {field}')
            for arm in pair_names:
                value = prediction[arm]
                if value.shape != (n,) or not np.isfinite(value).all():
                    raise ValueError(f'invalid {arm} predictions in {name}')
                forecasts[arm].append(value)
        if len(design['model_seeds']) != 3:
            raise ValueError('expected three model initializations')
        losses = {arm: mean_initialization_losses(np.stack(values, axis=1), truth)
                  for arm, values in forecasts.items()}
        cohorts.append({'seed': seed, 'ids': source['trajectory_id'], 'losses': losses})
    return cohorts, paths


def compare(cohorts, pairs, confidence, *, shapes=False):
    ids = [row['ids'] for row in cohorts]
    result = {}
    for a, b in pairs:
        deltas = [row['losses'][a]-row['losses'][b] for row in cohorts]
        result[f'{a}_minus_{b}'] = bootstrap_contrast(deltas, ids, confidence, shape_stratified=shapes)
    return result


def run():
    single_root, single_design, single_manifest, single_verification = preflight(STUDIES[0])
    dimer_root, dimer_design, dimer_manifest, dimer_verification = preflight(STUDIES[1])
    report = {
        'interpretation': ('Descriptive sensitivity conditional on the fixed trained models; '
                           'paired whole-trajectory resampling, not new independent evidence.'),
        'bootstrap_seed': BOOTSTRAP_SEED, 'resamples': DRAWS,
        'multiplicity': {'single_primary': 'six prespecified contrasts; 1-0.05/6 coverage',
                         'dimer_family': ('one primary and one secondary comparison in this retrospective '
                                          'sensitivity analysis; 1-0.05/2 coverage'),
                         'secondary': 'unadjusted descriptive 95% intervals'},
        'model_initialization_seeds': {'single': single_design['model_seeds'],
                                       'dimer': dimer_design['model_seeds']},
        'shape_cycle': ['random', 'monotone_increasing', 'monotone_decreasing',
                        'peak', 'step_up', 'step_down'],
        'weighting': 'equal physical cohorts; model-initialization absolute losses averaged per trajectory',
        'single_qubit': {}, 'dimer': {},
        'verification': {'single': single_verification, 'dimer': dimer_verification},
        'inputs_sha256': {},
    }
    single_names = sorted({arm for pair in SINGLE_PAIRS + SINGLE_SECONDARY for arm in pair})
    for scenario in ('A', 'B', 'C'):
        cohorts, files = load_cohorts(single_root, single_design, single_manifest, scenario, single_names)
        entry = {'cohorts': [row['seed'] for row in cohorts], 'n_per_cohort': [len(row['ids']) for row in cohorts],
                 'trajectory_ids': {str(row['seed']): row['ids'].tolist() for row in cohorts},
                 'primary': compare(cohorts, SINGLE_PAIRS, 1-.05/6),
                 'secondary': compare(cohorts, SINGLE_SECONDARY, None)}
        if scenario in ('B', 'C'):
            entry['shape_stratified_sensitivity'] = {
                'shape_counts_by_cohort': {str(row['seed']): np.bincount(row['ids'] % 6, minlength=6).tolist()
                                           for row in cohorts},
                'primary': compare(cohorts, SINGLE_PAIRS, 1-.05/6, shapes=True),
                'secondary': compare(cohorts, SINGLE_SECONDARY, None, shapes=True)}
        report['single_qubit'][scenario] = entry
        report['inputs_sha256'].update({str((single_root/file).relative_to(ROOT)): digest(single_root/file)
                                        for file in files})
    dimer_names = sorted({arm for pair in DIMER_PAIRS for arm in pair})
    cohorts, files = load_cohorts(dimer_root, dimer_design, dimer_manifest, None, dimer_names)
    report['dimer'] = {'cohorts': [row['seed'] for row in cohorts],
                       'trajectory_ids': {str(row['seed']): row['ids'].tolist() for row in cohorts},
                       'n_per_cohort': [len(row['ids']) for row in cohorts],
                       'contrasts': compare(cohorts, DIMER_PAIRS, 1-.05/2)}
    report['inputs_sha256'].update({str((dimer_root/file).relative_to(ROOT)): digest(dimer_root/file)
                                    for file in files})
    report['evidence_manifest_sha256'] = {
        'single': digest(single_root/'evidence_manifest.json'),
        'dimer': digest(dimer_root/'evidence_manifest.json')}
    report['source_sha256'] = {
        'scripts/aggregate_fixed_contrasts.py': digest(Path(__file__)),
        'scripts/replay_frozen_predictions.py': digest(ROOT/'scripts/replay_frozen_predictions.py')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    if path.is_relative_to((ROOT/'experiments/results').resolve()):
        parser.error('output must be outside experiments/results')
    # Refuse an existing file before authentication or calculation.
    if path.exists():
        parser.error('output already exists')
    report = run()
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
