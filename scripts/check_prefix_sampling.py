#!/usr/bin/env python3
"""Check pathwise finite-shot prefix sensitivity and replay frozen examples.

This diagnostic uses fixed preselected cohorts and trajectories. The late-state
counterfactual tests random-number consumption at fixed seeds; it does not
establish distributional dependence between ideal independent shot outcomes.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from src.blocks import legacy, observe, runner
from src.blocks.cli import load_recipe
from src.blocks.evolve import States
from src.data.kondo_physics_features import PAULI_NAMES
from src.data.scenarios import build_configs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'
KONDO_SEEDS = (20261360, 20261361, 20261362)
SINGLE_SEEDS = (20261390, 20261391, 20261392)
FEATURES = ('sigma_x', 'sigma_y', 'sigma_z', 'purity', 'coherence_l1')


def prefix_states(states: States, end: float) -> States:
    """Select only times strictly before the prediction time."""
    idx = np.flatnonzero(np.asarray(states.times) < end)
    return States(np.asarray(states.times)[idx], [states.rho[i] for i in idx])


def shot_matrix(states: States, seed, *, settings: str, names: tuple[str, ...]):
    rng = np.random.default_rng(seed)
    observations = observe.finite_shots(states, 1000, settings, rng)
    return np.column_stack([observations.series[name] for name in names])


def differences(a, b):
    absolute = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return {'values': int(absolute.size), 'changed': int(np.count_nonzero(absolute)),
            'absolute_quantiles': np.quantile(absolute, [0, .5, .9, .99, 1]).tolist(),
            'mean_absolute_difference': float(absolute.mean())}


def controlled(seed=2468, n_draws=128):
    """Compare equal prefixes with different post-prefix states at fixed seeds."""
    times = np.arange(60, dtype=float)
    common = np.eye(4, dtype=complex)/4
    pure = np.zeros((4, 4), dtype=complex)
    pure[0, 0] = 1
    left = States(times, [common.copy() for _ in times])
    right = States(times, [common.copy() if t < 20 else pure.copy() for t in times])
    short_left, short_right = prefix_states(left, 20), prefix_states(right, 20)
    full_a = shot_matrix(left, seed, settings='tomography', names=PAULI_NAMES)[:20]
    full_b = shot_matrix(right, seed, settings='tomography', names=PAULI_NAMES)[:20]
    prefix_a = shot_matrix(short_left, seed, settings='tomography', names=PAULI_NAMES)
    prefix_b = shot_matrix(short_right, seed, settings='tomography', names=PAULI_NAMES)
    # IID seed draws support a marginal check only, not a proof of independence.
    feature = PAULI_NAMES.index('corr_yy')
    samples = np.asarray([
        [shot_matrix(left, i, settings='tomography', names=PAULI_NAMES)[0, feature],
         shot_matrix(right, i, settings='tomography', names=PAULI_NAMES)[0, feature],
         shot_matrix(short_left, i, settings='tomography', names=PAULI_NAMES)[0, feature]]
        for i in range(n_draws)
    ])
    return {
        'fixed_seed': seed, 'prefix_times': [0, 19], 'late_starts_at': 20,
        'full_late_changed': differences(full_a, full_b),
        'full_vs_prefix_only': differences(full_a, prefix_a),
        'prefix_only_late_changed': differences(prefix_a, prefix_b),
        'per_feature_full_late_changed': {
            name: differences(full_a[:, i], full_b[:, i])
            for i, name in enumerate(PAULI_NAMES)},
        'iid_seed_marginal_check': {
            'feature': 'corr_yy at t=0', 'draws': n_draws,
            'expected_mean': 0., 'expected_variance': 1/1000,
            'sample_mean_full_common_late': float(samples[:, 0].mean()),
            'sample_mean_full_pure_late': float(samples[:, 1].mean()),
            'sample_mean_prefix_only': float(samples[:, 2].mean()),
            'sample_variance_full_common_late': float(samples[:, 0].var(ddof=1)),
            'sample_variance_full_pure_late': float(samples[:, 1].var(ddof=1)),
            'sample_variance_prefix_only': float(samples[:, 2].var(ddof=1)),
        },
    }


def kondo_replay(results):
    root = results/'kondo_initial_size_20261213'
    recipe = load_recipe(root/'recipe.json')
    records, all_full, all_prefix = [], [], []
    for seed in KONDO_SEEDS:
        with np.load(root/f'test_inputs_{seed}.npz', allow_pickle=False) as archive:
            frozen = archive['windows'][:2].copy()
        for index in (0, 1):
            run = runner.run(recipe, 200, seed, indices=[index],
                             keep_states=True, cache_dir=None)[0]
            full = np.column_stack([run.observations.series[n] for n in PAULI_NAMES])[:20]
            short = prefix_states(run.states, 20.)
            prefix = shot_matrix(short, runner._streams(seed, index)['observe'],
                                 settings='tomography', names=PAULI_NAMES)
            observed = full.astype(np.float32)
            exact = bool(np.array_equal(observed, frozen[index]))
            records.append({'seed': seed, 'index': index, 'J': run.params['J'],
                            'full_prefix_matches_frozen': exact,
                            'full_vs_prefix_only': differences(full, prefix)})
            all_full.append(full)
            all_prefix.append(prefix)
    return {'records': records, 'all_full_prefixes_match_frozen': all(
                row['full_prefix_matches_frozen'] for row in records),
            'full_vs_prefix_only': differences(all_full, all_prefix)}


def single_replay(results):
    root = results/'single_qubit_initial_window_20261213'
    records = []
    for sid, scenario in enumerate(('A', 'B', 'C')):
        for seed in SINGLE_SEEDS:
            configs = build_configs(200, seed)[scenario]
            with np.load(root/f'test_inputs_{scenario}_{seed}.npz', allow_pickle=False) as archive:
                frozen = archive['windows'][:2].copy()
            for index in (0, 1):
                physical_seed = int(np.random.SeedSequence(
                    seed, spawn_key=(sid, index, 0)).generate_state(1)[0])
                recipe = dataclasses.replace(legacy.recipe_for(configs[index]), seeds='spawn')
                run = runner.run(recipe, 1, physical_seed, keep_states=True, cache_dir=None)[0]
                short = prefix_states(run.states, 2.)
                shots = np.random.SeedSequence(seed, spawn_key=(sid, index, 1))
                prefix = shot_matrix(short, shots, settings='local', names=FEATURES).astype(np.float32)
                records.append({'scenario': scenario, 'seed': seed, 'index': index,
                                'prefix_matches_frozen': bool(np.array_equal(prefix, frozen[index])),
                                'difference': differences(prefix, frozen[index])})
    return {'records': records, 'all_prefixes_match_frozen': all(
        row['prefix_matches_frozen'] for row in records)}


def audit(results=RESULTS, n_draws=128):
    return {
        'interpretation': ('The fixed-seed pathwise effect follows random stream consumption. '
                           'The saved prefix contains no direct post-prefix observations; under '
                           'ideal independent shots its marginal law is unchanged.'),
        'controlled': controlled(n_draws=n_draws),
        'kondo_replay': kondo_replay(results),
        'single_qubit_replay': single_replay(results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(RESULTS.resolve()) or args.output.resolve().is_relative_to(args.results_root.resolve()):
        parser.error('output must be outside results root')
    args.output.write_text(json.dumps(audit(args.results_root), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
