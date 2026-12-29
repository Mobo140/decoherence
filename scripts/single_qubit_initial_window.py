"""Finite-shot single-qubit ablation with label-independent initial windows."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import shutil
import tarfile
from time import perf_counter

import numpy as np
import torch

from src import pipeline, reproducibility, studies
from src.blocks import legacy, observe, runner
from src.blocks.cli import save_dataset
from src.blocks.evolve import States
from src.data.archives import load_dataset
from src.data.dataset import Dataset
from src.data.scenarios import build_configs
from src.data.scheduled_windows import ObservationSchedule
from src.evaluation import metrics, stats
from src.models import physics_prior
from src.models.physics_only import PhysicsOnlyPredictor
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore

ROOT = Path('experiments/results/single_qubit_initial_window_20261213')
SCRIPT = Path('scripts/single_qubit_initial_window.py')
PROTOCOL = Path('notes/single_qubit_initial_protocol_20261213.md')
SCENARIOS = ('A', 'B', 'C')
MODEL_SEEDS = (20261380, 20261381, 20261382)
TEST_SEEDS = (20261390, 20261391, 20261392)
DEV_SEED, SPLIT_SEED = 20261370, 20261371
ARMS = ('lstm_only', 'physics_feature', 'physics_lstm')
FEATURES = ('sigma_x', 'sigma_y', 'sigma_z', 'purity', 'coherence_l1')
SCHEDULE = ObservationSchedule((2.,), 20)
PAIRS = (('physics_feature', 'lstm_only'), ('physics_lstm', 'physics_feature'),
         *((arm, 'physics') for arm in ARMS))


def initialize(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    paths = sorted(Path('src').rglob('*.py')) + [SCRIPT, PROTOCOL]
    write_json(root / 'design.json', dict(
        implementation_sha256={str(p): studies.digest(p) for p in paths},
        scenarios=SCENARIOS, model_seeds=MODEL_SEEDS, test_seeds=TEST_SEEDS,
        development_seed=DEV_SEED, split_seed=SPLIT_SEED,
        n_development=1000, n_train=800, n_validation=200, n_test=200,
        n_shots=1000, window_times=[0., 1.9], observation_time=2.,
        physical_candidates=['legacy', 'median_gate0', 'median_gate0.7'],
        pairs=PAIRS, bootstrap=2000,
        environment=reproducibility.environment_info()))
    snapshot = root / 'source_snapshot'
    for path in paths:
        out = snapshot / path
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
    with tarfile.open(root / 'source_snapshot.tar.gz', 'w:gz') as archive:
        for path in paths:
            archive.add(snapshot / path, arcname=str(path), recursive=False)
    (root / '.gitignore').write_text('source_snapshot/\nmodels/\n*.npz\n*.log\n')


def read_design(root: Path):
    design = json.loads((root / 'design.json').read_text())
    for name, digest in design['implementation_sha256'].items():
        if studies.digest(name) != digest:
            raise ValueError(f'Frozen single-qubit protocol changed: {name}')
    return design


def measured_window(states: States, rng: np.random.Generator, n_shots=1000):
    """Measure only the prescribed past; labels and hidden parameters are absent."""
    index, times = SCHEDULE.extract(states.times, np.arange(len(states.times))[:, None])
    idx = index[0, :, 0].astype(int)
    prefix = States(states.times[idx], [states.rho[i] for i in idx])
    measured = observe.finite_shots(prefix, n_shots, settings='local', rng=rng)
    values = np.column_stack([measured.series[name] for name in FEATURES])
    return values.astype(np.float32), float(times[0])


def simulate_cohort(scenario: str, n: int, seed: int):
    """One fixed window per trajectory, independent streams for states and shots."""
    sid = SCENARIOS.index(scenario)
    configs = build_configs(n, seed)[scenario]
    windows, targets, censored, ends = [], [], [], []
    for index, config in enumerate(configs):
        physical_seed = int(np.random.SeedSequence(seed, spawn_key=(sid, index, 0)).generate_state(1)[0])
        shots = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(sid, index, 1)))
        recipe = dataclasses.replace(legacy.recipe_for(config), seeds='spawn')
        result = runner.run(recipe, 1, physical_seed, keep_states=True, cache_dir=None)[0]
        window, time = measured_window(result.states, shots)
        windows.append(window)
        targets.append(result.target.time)
        censored.append(result.target.censored)
        ends.append(float(result.states.times[-1]))
    return dict(windows=np.asarray(windows), crossing=np.asarray(targets),
                censored=np.asarray(censored, dtype=bool), end=np.asarray(ends),
                times=np.full(n, time), trajectory_id=np.arange(n))


def as_dataset(data, scenario, *, split_seed=None, n_train=800):
    """Split by IDs before reading labels; retain early and censored cases."""
    n = len(data['windows'])
    order = np.random.default_rng(split_seed).permutation(n) if split_seed is not None else np.arange(n)
    train = order[:n_train] if split_seed is not None else np.array([], int)
    val = order[n_train:] if split_seed is not None else np.array([], int)
    absolute = data['crossing'].astype(np.float32)
    time = data['times'].astype(np.float32)
    return Dataset(
        sequences=data['windows'].astype(np.float32), t_obs=time,
        t_decoh_abs=absolute, remaining_time=absolute-time,
        risk_labels=(absolute-time <= 1.).astype(np.float32),
        train_idx=train, val_idx=val, test_idx=np.array([], int),
        feature_names=list(FEATURES), metadata=dict(dt=.1, horizon=1., scenario=scenario),
        context={}, censored=data['censored'], trajectory_id=data['trajectory_id'])


def physical_predictions(windows, times, settings):
    """Existing estimate or a validation-specified median fallback, all window-local."""
    cap = settings['cap']
    if settings['policy'] == 'legacy':
        model = PhysicsOnlyPredictor(t_max=cap, dt=.1)
        pred = np.array([model.predict(w, float(t), 1.).t_decoh_predicted for w, t in zip(windows, times)])
        slope, _, _, r2 = physics_prior.batch_physics(windows, list(FEATURES), .1, times, cap)
        valid = (slope < -1e-6) & np.isfinite(r2)
    else:
        slope, _, remaining, r2 = physics_prior.batch_physics(windows, list(FEATURES), .1, times, cap)
        valid = (slope < -1e-6) & np.isfinite(r2) & (r2 >= settings['minimum_r2'])
        pred = np.where(valid, times + remaining, settings['median'])
    return np.clip(pred, times, max(2., cap)), valid


def prepare(root: Path, scenario: str):
    design = read_design(root)
    path = root / f'development_{scenario}.npz'
    if path.exists():
        raise FileExistsError('Development already frozen.')
    data = simulate_cohort(scenario, design['n_development'], design['development_seed'])
    np.savez_compressed(root / f'development_inputs_{scenario}.npz', **data)
    if data['censored'].any():
        raise ValueError('Censored development requires a prespecified censor-aware fit; no event imputation.')
    sid = SCENARIOS.index(scenario)
    ds = as_dataset(data, scenario, split_seed=design['split_seed']+sid, n_train=design['n_train'])
    settings = dict(cap=float(ds.t_decoh_abs[ds.train_idx].max()),
                    median=float(np.median(ds.t_decoh_abs[ds.train_idx])))
    candidates = []
    for policy, gate in [('legacy', 0.), ('median', 0.), ('median', .7)]:
        candidate = dict(settings, policy=policy, minimum_r2=gate)
        pred, valid = physical_predictions(ds.sequences[ds.val_idx], ds.t_obs[ds.val_idx], candidate)
        candidates.append(dict(candidate, validation_mae=metrics.mae(ds.t_decoh_abs[ds.val_idx], pred),
                               valid_fraction=float(valid.mean())))
    save_dataset(path, ds, {})
    write_json(root / f'physical_selection_{scenario}.json', dict(
        candidates=candidates, selected=min(candidates, key=lambda x: x['validation_mae'])))
    write_json(root / f'development_manifest_{scenario}.json', dict(
        dataset_sha256=studies.digest(path),
        inputs_sha256=studies.digest(root / f'development_inputs_{scenario}.npz'),
        selection_sha256=studies.digest(root / f'physical_selection_{scenario}.json')))
    print('prepared', scenario, settings, flush=True)


def development(root, scenario):
    read_design(root)
    record = json.loads((root / f'development_manifest_{scenario}.json').read_text())
    for name, key in [(f'development_{scenario}.npz', 'dataset_sha256'),
                      (f'development_inputs_{scenario}.npz', 'inputs_sha256'),
                      (f'physical_selection_{scenario}.json', 'selection_sha256')]:
        if studies.digest(root / name) != record[key]:
            raise ValueError(f'Development changed: {name}')
    return load_dataset(root / f'development_{scenario}.npz')


def fit(root, scenario, seed):
    design = read_design(root)
    if seed not in design['model_seeds']:
        raise ValueError('Unknown model seed.')
    path = root / f'validation_{scenario}_{seed}.json'
    if path.exists():
        raise FileExistsError('Fit already completed.')
    ds = development(root, scenario)
    store = PickleModelStore(root / 'models')
    rows = []
    for arm in ARMS:
        cfg = pipeline.ExperimentConfig(
            pipeline.ArchiveDataSpec(str(root / f'development_{scenario}.npz')), arm, epochs=100,
            model_overrides=(('hidden_size', 64), ('num_layers', 1), ('dropout', .3),
                             ('beta', 0.), ('residual_output', arm == 'physics_lstm')))
        started = perf_counter()
        model = pipeline.fit_model(cfg, ds, seed)
        score, predicted = pipeline.validation_scores(model, ds)
        store.save(model, f'{scenario}_{arm}_{seed}')
        np.savez_compressed(root / f'validation_predictions_{scenario}_{arm}_{seed}.npz',
                            predicted=predicted, actual=ds.t_decoh_abs[ds.val_idx],
                            trajectory_id=ds.trajectory_id[ds.val_idx])
        rows.append(dict(arm=arm, seconds=perf_counter()-started, **score))
        print(scenario, seed, arm, score, flush=True)
    write_json(path, dict(scenario=scenario, seed=seed, rows=rows))


def freeze(root):
    read_design(root)
    for scenario in SCENARIOS:
        development(root, scenario)
        for seed in MODEL_SEEDS:
            if not (root / f'validation_{scenario}_{seed}.json').exists():
                raise ValueError('All 27 fits are required before final test.')
    path = root / 'frozen_models.json'
    if path.exists():
        raise FileExistsError('Already frozen.')
    files = list((root / 'models').iterdir())
    for pattern in ('development_*.npz', 'development_manifest_*.json', 'physical_selection_*.json', 'validation_*.json'):
        files.extend(root.glob(pattern))
    write_json(path, {str(p): studies.digest(p) for p in sorted(set(files))})


def verify_models(root):
    for name, digest in json.loads((root / 'frozen_models.json').read_text()).items():
        if studies.digest(name) != digest:
            raise ValueError(f'Frozen evidence changed: {name}')


def generate_test(root, scenario, seed):
    design = read_design(root)
    verify_models(root)
    if seed not in design['test_seeds']:
        raise ValueError('Unknown test seed.')
    path = root / f'test_inputs_{scenario}_{seed}.npz'
    if path.exists():
        raise FileExistsError('Test already generated.')
    data = simulate_cohort(scenario, design['n_test'], seed)
    np.savez_compressed(path, **data)
    write_json(path.with_suffix('.json'), dict(sha256=studies.digest(path), n=design['n_test']))
    print('test generated', scenario, seed, flush=True)


def scores(actual, predicted):
    e = predicted-actual
    return dict(mae=metrics.mae(actual, predicted), r2=metrics.r2(actual, predicted),
                bias=float(e.mean()), cost3=float(np.mean(3*np.maximum(e, 0)+np.maximum(-e, 0))),
                overestimate_fraction=float(np.mean(e > 0)))


def evaluate(root):
    design = read_design(root)
    verify_models(root)
    if (root / 'results.json').exists():
        raise FileExistsError('Test already evaluated.')
    store = PickleModelStore(root / 'models')
    rows, contrasts, coverage = [], [], []
    for scenario in SCENARIOS:
        selection = json.loads((root / f'physical_selection_{scenario}.json').read_text())
        settings = selection['selected']
        for seed in design['test_seeds']:
            path = root / f'test_inputs_{scenario}_{seed}.npz'
            if studies.digest(path) != json.loads(path.with_suffix('.json').read_text())['sha256']:
                raise ValueError('Test inputs changed.')
            with np.load(path) as ar:
                d = {k: ar[k] for k in ar.files}
            known = ~d['censored']
            physical, valid = physical_predictions(d['windows'], d['times'], settings)
            controls = dict(physics=physical, median=np.clip(np.full(len(physical), settings['median']), 2., settings['cap']))
            for i, candidate in enumerate(selection['candidates']):
                controls[f'physical_candidate_{i}'], _ = physical_predictions(d['windows'], d['times'], candidate)
            coverage.append(dict(scenario=scenario, physical_seed=seed, n=len(physical),
                n_early=int((known & (d['crossing'] <= 2)).sum()), n_censored=int((~known).sum()),
                n_above_cap=int((known & (d['crossing'] > settings['cap'])).sum()),
                valid_physical_fraction=float(valid.mean())))
            resamples = stats.group_resample_indices(d['trajectory_id'], design['bootstrap'], np.random.default_rng(seed))
            for model_seed in design['model_seeds']:
                predictions = dict(controls)
                for arm in ARMS:
                    model = store.load(f'{scenario}_{arm}_{model_seed}')
                    predictions[arm] = np.array([model.predict(w, float(t), 1.).t_decoh_predicted for w, t in zip(d['windows'], d['times'])])
                for arm, pred in predictions.items():
                    rows.append(dict(scenario=scenario, physical_seed=seed, model_seed=model_seed, arm=arm,
                        n_scored=int(known.sum()), n_cap_hits=int(np.isclose(pred, settings['cap']).sum()),
                        censored_shortfall=float(np.mean(np.maximum(d['end'][~known]-pred[~known], 0))) if (~known).any() else None,
                        **(scores(d['crossing'][known], pred[known]) if known.any() else {})))
                for a, b in PAIRS:
                    delta = np.abs(predictions[a]-d['crossing'])-np.abs(predictions[b]-d['crossing'])
                    boot = [float(delta[r][known[r]].mean()) for r in resamples if known[r].any()]
                    contrasts.append(dict(scenario=scenario, physical_seed=seed, model_seed=model_seed, a=a, b=b,
                        delta_mae=float(delta[known].mean()) if known.any() else None,
                        ci95=stats.percentile_interval(np.array(boot)) if boot else None))
                np.savez_compressed(root / f'predictions_{scenario}_{seed}_{model_seed}.npz',
                                    **predictions, **{k: d[k] for k in ('crossing', 'censored', 'times', 'trajectory_id')})
            print('evaluated', scenario, seed, flush=True)
    write_json(root / 'results.json', dict(summaries=rows, contrasts=contrasts, coverage=coverage))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('init', 'prepare', 'fit', 'freeze', 'generate-test', 'evaluate'))
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'init': initialize(args.out)
    elif args.stage == 'prepare': prepare(args.out, args.scenario)
    elif args.stage == 'fit': fit(args.out, args.scenario, args.seed)
    elif args.stage == 'freeze': freeze(args.out)
    elif args.stage == 'generate-test': generate_test(args.out, args.scenario, args.seed)
    else: evaluate(args.out)


if __name__ == '__main__':
    main()
