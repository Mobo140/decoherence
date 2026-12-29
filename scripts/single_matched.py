"""Matched dissipation channels, fixed prefix and disjoint physical cohorts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import betainc
from scipy.optimize import brentq
from src.data.scenarios import bernstein_coeffs
from src import pipeline
from src.persistence.stores import PickleModelStore
from scripts.single_qubit_initial_window import as_dataset, physical_predictions, ARMS
ROOT = Path('experiments/results/single_matched_20261220')
SHAPES = ('random', 'monotone_increasing', 'monotone_decreasing', 'peak', 'step_up', 'step_down')
SEEDS = (20262011, 20262012, 20262013)
TIMES = np.arange(20) * 0.1

def exposure(coeff, t):
    x = np.asarray(t) / 20
    return sum((8 * coeff[k] * betainc(k + 1, 5 - k, x) for k in range(5)))

def windows_from_counts(counts):
    means = 2 * np.asarray(counts, dtype=float) / 1000 - 1
    purity = (1 + (means ** 2).sum(axis=-1)) / 2
    coherence = np.sqrt((means[..., :2] ** 2).sum(axis=-1))
    return np.concatenate((means, purity[..., None], coherence[..., None]), axis=-1).astype(np.float32)

def simulate(n, seed):
    physical = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    shotxy = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    shotb = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    shotc = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
    cb = np.empty((n, 20, 3), dtype=np.int16)
    cc = np.empty_like(cb)
    targets = np.empty(n)
    coeffs = np.empty((n, 5))
    init = np.empty((n, 3))
    omega = np.empty(n)
    for i in range(n):
        c = np.array(bernstein_coeffs(SHAPES[i % 6], physical, gamma_max=0.2))
        coeffs[i] = c
        r = physical.normal(size=3)
        r /= np.linalg.norm(r)
        init[i] = r
        w = physical.uniform(0.5, 2)
        omega[i] = w
        e = exposure(c, TIMES)
        phase = 2 * w * TIMES
        x = np.exp(-e) * (r[0] * np.cos(phase) - r[1] * np.sin(phase))
        y = np.exp(-e) * (r[0] * np.sin(phase) + r[1] * np.cos(phase))
        z = (1 + r[2]) * np.exp(-2 * e) - 1
        xy = shotxy.binomial(1000, np.clip((np.stack((x, y), axis=1) + 1) / 2, 0, 1))
        cb[i, :, :2] = cc[i, :, :2] = xy
        cb[i, :, 2] = shotb.binomial(1000, np.clip((z + 1) / 2, 0, 1))
        cc[i, :, 2] = shotc.binomial(1000, (r[2] + 1) / 2, 20)
        targets[i] = brentq(lambda t: float(exposure(c, t)) - 1, 2.5, 20.0)
    return dict(counts_B=cb, counts_C=cc, crossing=targets, trajectory_id=np.arange(n), shape_index=np.arange(n) % 6, coefficients=coeffs, initial_bloch=init, omega=omega, times=np.full(n, 2.0), censored=np.zeros(n, dtype=bool))

def dataset(data, channel):
    return dict(windows=windows_from_counts(data['counts_' + channel]), crossing=data['crossing'], times=data['times'], censored=data['censored'], trajectory_id=data['trajectory_id'])

def train(root):
    root.mkdir(parents=True, exist_ok=False)
    d = simulate(1000, 20262001)
    np.savez_compressed(root / 'development.npz', **d)
    (root / 'design.json').write_text(json.dumps(dict(development_seed=20262001, split_seed=20262002, model_seeds=SEEDS, test_seeds=[20262021, 20262022, 20262023], n_train=800, n_validation=200, shots=1000), indent=2))
    store = PickleModelStore(root / 'models')
    for channel in ('B', 'C'):
        raw = dataset(d, channel)
        ds = as_dataset(raw, channel, split_seed=20262002, n_train=800)
        np.savez_compressed(root / f'split_{channel}.npz', train_idx=ds.train_idx, val_idx=ds.val_idx)
        settings = dict(cap=float(ds.t_decoh_abs[ds.train_idx].max()), median=float(np.median(ds.t_decoh_abs[ds.train_idx])))
        candidates = []
        for policy, gate in [('legacy', 0.0), ('median', 0.0), ('median', 0.7)]:
            c = dict(settings, policy=policy, minimum_r2=gate)
            pred, _ = physical_predictions(ds.sequences[ds.val_idx], ds.t_obs[ds.val_idx], c)
            candidates.append((float(np.mean(np.abs(pred - ds.t_decoh_abs[ds.val_idx]))), c))
        (root / f'selection_{channel}.json').write_text(json.dumps(dict(selected=min(candidates, key=lambda x: x[0])[1], candidates=candidates), indent=2))
        for seed in SEEDS:
            for arm in ARMS:
                cfg = pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(str(root / 'development.npz')), arm, epochs=100, model_overrides=(('hidden_size', 64), ('num_layers', 1), ('dropout', 0.3), ('beta', 0.0), ('residual_output', arm == 'physics_lstm')))
                model = pipeline.fit_model(cfg, ds, seed)
                score, pred = pipeline.validation_scores(model, ds)
                store.save(model, f'{channel}_{arm}_{seed}')
                np.savez_compressed(root / f'val_{channel}_{arm}_{seed}.npz', predicted=pred, actual=ds.t_decoh_abs[ds.val_idx], trajectory_id=ds.trajectory_id[ds.val_idx])
                print(channel, seed, arm, score, flush=True)
    (root / 'trained.ok').write_text('complete\n')

def freeze(root):
    if not (root / 'trained.ok').exists():
        raise RuntimeError('training is incomplete')
    if (root / 'frozen.json').exists():
        raise FileExistsError('already frozen')
    paths = [root / 'development.npz', root / 'design.json']
    paths += [root / f'{kind}_{channel}.npz' for kind in ('split',) for channel in ('B', 'C')]
    paths += [root / f'selection_{channel}.json' for channel in ('B', 'C')]
    paths += sorted((root / 'models').glob('*'))
    paths += sorted(root.glob('val_*.npz'))
    if len(list((root / 'models').glob('*.json'))) != 18 or len(list(root.glob('val_*.npz'))) != 18:
        raise RuntimeError('missing model artifacts')
    record = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    record['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (root / 'frozen.json').write_text(json.dumps(record, indent=2))

def test(root):
    record = json.loads((root / 'frozen.json').read_text())
    if record.pop('script_sha256') != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('experiment code changed after freeze')
    for name, digest in record.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'frozen artifact changed: {name}')
    store = PickleModelStore(root / 'models')
    for seed in (20262021, 20262022, 20262023):
        if (root / f'test_{seed}.npz').exists():
            raise FileExistsError(f'test cohort {seed} already exists')
        data = simulate(200, seed)
        np.savez_compressed(root / f'test_{seed}.npz', **data)
        for channel in ('B', 'C'):
            raw = dataset(data, channel)
            windows = raw['windows']
            times = raw['times']
            settings = json.loads((root / f'selection_{channel}.json').read_text())['selected']
            physical, valid = physical_predictions(windows, times, settings)
            out = dict(physics=physical, valid=valid, median=np.full(200, settings['median']))
            for arm in ARMS:
                pred = []
                for model_seed in SEEDS:
                    model = store.load(f'{channel}_{arm}_{model_seed}')
                    pred.append([model.predict(w, float(t), 1.0).t_decoh_predicted for w, t in zip(windows, times)])
                out[arm] = np.asarray(pred).T
            np.savez_compressed(root / f'predictions_{channel}_{seed}.npz', **out, trajectory_id=data['trajectory_id'], crossing=data['crossing'])
            print('test', channel, seed, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['train', 'freeze', 'test'])
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    torch.set_num_threads(1)
    {'train': train, 'freeze': freeze, 'test': test}[a.stage](a.root)
