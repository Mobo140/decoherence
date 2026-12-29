"""Frozen-feature predictors on prespecified shifts of the decay-rate law."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from scripts.single_matched import SEEDS, SHAPES, TIMES, exposure, windows_from_counts
from src.data.scenarios import bernstein_coeffs
from src.persistence.stores import PickleModelStore

MATCHED = Path('experiments/results/single_matched_20261220')
ROOT = Path('experiments/results/single_shift_20261220')
MODES = ('nominal', 'slow', 'fast', 'constant', 'jump')
PHYSICAL_SEEDS = (20262101, 20262102, 20262103)


def verify_frozen(root):
    """Check every artifact in the matched experiment's frozen manifest."""
    record = json.loads((root / 'frozen.json').read_text())
    expected_script = record.pop('script_sha256')
    source = Path('scripts/single_matched.py')
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_script:
        raise ValueError('matched experiment script changed after freeze')
    for name, digest in record.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'matched artifact changed: {name}')


def measured_counts(initial, omega, integrated_rate, rng_xy, rng_b, rng_c):
    """Sample one initial window, using only exposure through each delay."""
    x0, y0, z0 = initial
    phase = 2 * omega * TIMES
    x = np.exp(-integrated_rate) * (x0 * np.cos(phase) - y0 * np.sin(phase))
    y = np.exp(-integrated_rate) * (x0 * np.sin(phase) + y0 * np.cos(phase))
    z_b = (1 + z0) * np.exp(-2 * integrated_rate) - 1
    p_xy = np.clip((np.column_stack((x, y)) + 1) / 2, 0, 1)
    xy = rng_xy.binomial(1000, p_xy)
    b = np.column_stack((xy, rng_b.binomial(1000, np.clip((z_b + 1) / 2, 0, 1))))
    c = np.column_stack((xy, rng_c.binomial(1000, (z0 + 1) / 2, 20)))
    return b.astype(np.int16), c.astype(np.int16)


def generate(mode, seed, n=120):
    if mode not in MODES or n <= 0:
        raise ValueError('invalid mode or cohort size')
    mode_index = MODES.index(mode)
    streams = [np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(mode_index, i))) for i in range(5)]
    physics, xy, shot_b, shot_c, future = streams
    counts_b = np.empty((n, 20, 3), dtype=np.int16)
    counts_c = np.empty_like(counts_b)
    truth = np.empty(n)
    shape = np.zeros(n, dtype=np.int8)
    coefficients = np.full((n, 5), np.nan)
    rates = np.full((n, 2), np.nan)
    initial = np.empty((n, 3))
    frequencies = np.empty(n)
    for i in range(n):
        if mode in ('nominal', 'slow', 'fast'):
            shape[i] = i % 6
            coeff = np.array(bernstein_coeffs(SHAPES[shape[i]], physics, gamma_max=.2))
            coefficients[i] = coeff
            multiplier = {'nominal': 1., 'slow': .75, 'fast': 1.2}[mode]
            integrated = lambda t: multiplier * exposure(coeff, t)
        else:
            before = physics.uniform(.1, .4)
            after = future.uniform(.1, .4) if mode == 'jump' else before
            rates[i] = (before, after)
            integrated = lambda t: before * np.minimum(t, 2.) + after * np.maximum(np.asarray(t) - 2., 0.)
        initial[i] = physics.normal(size=3)
        initial[i] /= np.linalg.norm(initial[i])
        frequencies[i] = physics.uniform(.5, 2.)
        counts_b[i], counts_c[i] = measured_counts(initial[i], frequencies[i], integrated(TIMES), xy, shot_b, shot_c)
        truth[i] = brentq(lambda t: float(integrated(t)) - 1., 0., 20.)
    return dict(counts_B=counts_b, counts_C=counts_c, truth=truth, shape=shape,
                id=np.arange(n), coefficients=coefficients, rates=rates,
                initial_bloch=initial, omega=frequencies)


def predict(counts, models):
    """The prediction interface accepts only observed counts and frozen models."""
    windows = windows_from_counts(counts)
    return np.column_stack([[model.predict(window, 2., 1.).t_decoh_predicted
                             for window in windows] for model in models])


def run(root, matched):
    verify_frozen(matched)
    for mode in MODES:
        for seed in PHYSICAL_SEEDS:
            path = root / f'{mode}_{seed}.npz'
            if path.exists():
                raise FileExistsError(path)
    root.mkdir(parents=True, exist_ok=True)
    store = PickleModelStore(matched / 'models')
    models = {channel: [store.load(f'{channel}_physics_feature_{seed}') for seed in SEEDS]
              for channel in ('B', 'C')}
    for mode in MODES:
        for seed in PHYSICAL_SEEDS:
            data = generate(mode, seed)
            predictions = {channel: predict(data[f'counts_{channel}'], models[channel])
                           for channel in ('B', 'C')}
            np.savez_compressed(root / f'{mode}_{seed}.npz', **data, **predictions)
            print(mode, seed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--matched', type=Path, default=MATCHED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.matched)
