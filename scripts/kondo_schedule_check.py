"""Frozen-model transfer to an observation schedule fixed before new simulation."""
import argparse
import dataclasses
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from scripts.kondo_physics_comparison import design as verify_previous_study
from src import studies, reproducibility
from src.blocks import runner
from src.blocks.cli import load_recipe
from src.data.archives import development_only, load_dataset
from src.data.kondo_physics_features import PAULI_NAMES
from src.data.scheduled_windows import ObservationSchedule
from src.evaluation.scheduled import assess_schedule
from src.evaluation import stats
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore

SCRIPT = Path('scripts/kondo_schedule_check.py')
ROOT = Path('experiments/results/kondo_schedule_check_20261213')
PREVIOUS = Path('experiments/results/kondo_physics_comparison_20261213')
SOURCE = Path('experiments/results/kondo_large_training_20261213/dataset.npz')
MODEL_SEEDS = (20261220, 20261221, 20261222)
PHYSICAL_SEEDS = (20261330, 20261331, 20261332)
ARMS = ('raw', 'time')
CONTROL_NAMES = ('train_median', 'clock_ols', 'zero_remaining')
SCHEDULE = ObservationSchedule((20., 40., 80., 160., 320., 640.), 20)
N_TRAJECTORIES = 200


def fit_controls(dataset):
    """Closed-form controls use training rows only, including the output cap."""
    idx = dataset.train_idx
    absolute = dataset.t_decoh_abs[idx].astype(float)
    remaining = dataset.remaining_time[idx].astype(float)
    time = dataset.t_obs[idx].astype(float)
    if not len(idx) or not np.isfinite(np.concatenate([absolute, remaining, time])).all():
        raise ValueError('Controls need finite training observations and labels.')
    coefficients = np.linalg.lstsq(np.column_stack([np.ones(len(idx)), time/800.]),
                                   remaining, rcond=None)[0]
    return dict(train_median=float(np.median(absolute)), cap=float(absolute.max()),
                clock_coefficients=coefficients.tolist(), n_training_windows=len(idx))


def predict_controls(controls, times):
    times = np.asarray(times, dtype=float)
    intercept, slope = controls['clock_coefficients']
    upper = np.maximum(controls['cap'] - times, 0.)
    return dict(train_median=np.minimum(np.maximum(controls['train_median']-times, 0.), upper),
                clock_ols=np.clip(intercept+slope*times/800., 0., upper),
                zero_remaining=np.zeros_like(times))


def initialize(root):
    verify_previous_study(PREVIOUS)
    root.mkdir(parents=True, exist_ok=False)
    recipe = json.loads((PREVIOUS/'recipe.json').read_text())
    write_json(root/'recipe.json', recipe)
    dataset = development_only(load_dataset(SOURCE))
    write_json(root/'controls.json', fit_controls(dataset))
    files = sorted(Path('src').rglob('*.py')) + [SCRIPT]
    files += [PREVIOUS/'study'/str(seed)/'models'/name
              for seed in MODEL_SEEDS for arm in ARMS for name in (arm+'.pt', arm+'_kind.json')]
    files += [SOURCE, root/'recipe.json', root/'controls.json',
              Path('notes/kondo_schedule_protocol_20261213.md')]
    write_json(root/'design.json', dict(
        schedule=dataclasses.asdict(SCHEDULE), n_trajectories=N_TRAJECTORIES,
        physical_seeds=PHYSICAL_SEEDS, model_seeds=MODEL_SEEDS, arms=ARMS,
        controls=CONTROL_NAMES, implementation_sha256={str(p): studies.digest(p) for p in files},
        training='No neural training or selection. Existing raw/time weights are frozen. Controls fit only old train rows.',
        primary='time minus clock_ols MAE of nonnegative future waiting time (T2-t_obs)+ on uncensored rows',
        secondary='time minus raw; pre-event original time errors and post-event remaining errors separately',
        censoring='All windows retained. Censored labels never imputed; report lower-bound shortfall separately.',
        scope='Transfer of previously conditional-trained models; no prospective retraining and no proof of optimality.',
        uncertainty='2000 paired whole-trajectory bootstraps per physical cohort and model initialization, no multiplicity correction.',
        budget='Three physical cohorts of 200, three fixed model initializations each; no result-dependent stopping.',
        storage='Chunks of ten; only measured scheduled windows, no state cache.',
        environment=reproducibility.environment_info()))
    for path in sorted(Path('src').rglob('*.py')) + [SCRIPT]:
        target = root/'source_snapshot'/path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (root/'.gitignore').write_text('chunks/\nsource_snapshot/\n*.log\n')


def read_design(root):
    design = json.loads((root/'design.json').read_text())
    for name, digest in design['implementation_sha256'].items():
        if studies.digest(name) != digest:
            raise ValueError(f'Frozen implementation or inputs changed: {name}')
    return design


def generate(root):
    design = read_design(root)
    schedule = ObservationSchedule(tuple(design['schedule']['times']), design['schedule']['window_length'])
    recipe = load_recipe(root/'recipe.json')
    for seed in design['physical_seeds']:
        folder = root/'chunks'/str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, design['n_trajectories'], 10):
            path = folder/f'{start:04d}.npz'
            if path.exists():
                print(f'reused cohort {seed}: {start+10}/{design["n_trajectories"]}', flush=True)
                continue
            stop = min(start+10, design['n_trajectories'])
            runs = runner.run(recipe, design['n_trajectories'], seed, cache_dir=None,
                              keep_states=False, indices=range(start, stop))
            values = {key: [] for key in ('windows', 'times', 'crossing', 'censored', 'end', 'trajectory_id')}
            audit = []
            for run in runs:
                if tuple(run.observations.series) != PAULI_NAMES or run.target is None:
                    raise ValueError('Unexpected measurement schema or missing label.')
                observed = np.column_stack([run.observations.series[k] for k in PAULI_NAMES])
                windows, times = schedule.extract(run.observations.times, observed)
                values['windows'].extend(windows)
                values['times'].extend(times)
                values['crossing'].extend([run.target.time]*len(times))
                values['censored'].extend([run.target.censored]*len(times))
                values['end'].extend([run.observations.times[-1]]*len(times))
                values['trajectory_id'].extend([run.index]*len(times))
                audit.append(dict(index=run.index, censored=bool(run.target.censored),
                                  crossing=float(run.target.time), diagnostics=run.diagnostics))
            temporary = path.with_suffix('.partial.npz')
            np.savez_compressed(temporary, **{k: np.asarray(v) for k, v in values.items()})
            temporary.replace(path)
            write_json(path.with_suffix('.json'), audit)
            print(f'generated cohort {seed}: {stop}/{design["n_trajectories"]}', flush=True)
    write_json(root/'data_manifest.json', {str(p): studies.digest(p)
                                          for p in sorted((root/'chunks').rglob('*.npz'))})


def load_cohort(root, seed, design):
    chunks = []
    for start in range(0, design['n_trajectories'], 10):
        path = root/'chunks'/str(seed)/f'{start:04d}.npz'
        with np.load(path, allow_pickle=False) as archive:
            chunks.append({key: archive[key] for key in archive.files})
    data = {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
    groups = np.unique(data['trajectory_id'])
    if len(groups) != design['n_trajectories']:
        raise ValueError('Incomplete scheduled cohort.')
    for group in groups:
        np.testing.assert_array_equal(data['times'][data['trajectory_id']==group], design['schedule']['times'])
    return data


def evaluate(root):
    design = read_design(root)
    manifest = json.loads((root/'data_manifest.json').read_text())
    for name, digest in manifest.items():
        if studies.digest(name) != digest:
            raise ValueError(f'Generated data changed: {name}')
    controls = json.loads((root/'controls.json').read_text())
    summaries, contrasts = [], []
    for seed in design['physical_seeds']:
        data = load_cohort(root, seed, design)
        baseline = predict_controls(controls, data['times'])
        truth = np.maximum(data['crossing']-data['times'], 0.)
        known = ~data['censored']
        resamples = stats.group_resample_indices(data['trajectory_id'], 2000, np.random.default_rng(seed))
        for model_seed in design['model_seeds']:
            predictions = dict(baseline)
            store = PickleModelStore(PREVIOUS/'study'/str(model_seed)/'models')
            for arm in design['arms']:
                model = store.load(arm)
                if not np.isclose(model.t_max, controls['cap']):
                    raise ValueError('Frozen networks and controls must share the training cap.')
                predictions[arm] = np.asarray([model.predict(w, float(t), 1.).t_decoh_predicted-t
                                               for w, t in zip(data['windows'], data['times'])])
            for name, prediction in predictions.items():
                for time in (None, *design['schedule']['times']):
                    mask = np.ones(len(prediction), dtype=bool) if time is None else data['times']==time
                    summary = assess_schedule(prediction[mask], data['crossing'][mask], data['censored'][mask],
                                               data['times'][mask], data['end'][mask])
                    summaries.append(dict(physical_seed=seed, model_seed=model_seed, arm=name,
                                          observation_time=time, n_obs_beyond_training_cap=int((data['times'][mask]>controls['cap']).sum()), **summary))
            for other in ('clock_ols', 'raw'):
                delta = np.abs(predictions['time']-truth)-np.abs(predictions[other]-truth)
                boot = [float(np.mean(delta[r][known[r]])) for r in resamples if known[r].any()]
                contrasts.append(dict(physical_seed=seed, model_seed=model_seed, a='time', b=other,
                    delta_mae=float(delta[known].mean()) if known.any() else None,
                    ci95=stats.percentile_interval(np.asarray(boot)) if boot else None))
            np.savez_compressed(root/f'predictions_{seed}_{model_seed}.npz', **predictions,
                times=data['times'], crossing=data['crossing'], censored=data['censored'],
                trajectory_id=data['trajectory_id'], end=data['end'])
            print(f'evaluated cohort {seed}, model {model_seed}', flush=True)
    write_json(root/'results.json', dict(summaries=summaries, contrasts=contrasts,
        primary=design['primary'], no_neural_retraining=True, conditional_bootstrap=True,
        physical_cohorts=len(design['physical_seeds']), model_initializations=len(design['model_seeds'])))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('init', 'generate', 'evaluate'))
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'init':
        initialize(args.out)
    elif args.stage == 'generate':
        generate(args.out)
    else:
        evaluate(args.out)


if __name__ == '__main__':
    main()
