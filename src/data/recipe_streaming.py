"""Bounded-memory recipe windows with trajectory-keyed randomness.

Physical dynamics and observations are computed by blocks.runner. Only
window arrays and a separate trajectory audit survive each bounded chunk.
Chunk size, worker order and resuming cannot change a trajectory's windows.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from src.data.dataset import Dataset
from src.data.recipe_dataset import to_dataset
from src.data.windows import assign_splits, valid_window_ends


def split_plan(spec, seed):
    return assign_splits(spec.n_trajectories, spec.train_ratio, spec.val_ratio,
                        np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, 0))))


def concatenate(parts, metadata=None):
    """Join window archives and offset their split indices; reject repeated groups."""
    if not parts:
        raise ValueError('No dataset chunks.')
    names = parts[0].feature_names
    seen = set()
    offsets = np.cumsum([0] + [len(p.sequences) for p in parts[:-1]])
    for p in parts:
        groups = set(p.trajectory_id.tolist())
        if p.feature_names != names or p.context or seen & groups:
            raise ValueError('Chunks must have common inputs, no hidden context and disjoint trajectories.')
        seen |= groups
    arrays = {key: np.concatenate([getattr(p, key) for p in parts]) for key in
              ('sequences', 't_obs', 't_decoh_abs', 'remaining_time', 'risk_labels',
               'censored', 'trajectory_id')}
    indices = {key: np.concatenate([getattr(p, key) + offset for p, offset in zip(parts, offsets)])
               for key in ('train_idx', 'val_idx', 'test_idx')}
    return Dataset(**arrays, **indices, feature_names=list(names), metadata=metadata or {}, context={})


def take_rows(dataset, indices, *, test_only=False):
    """Physically extract rows; used to keep held-out data in a separate archive."""
    indices = np.asarray(indices, dtype=int)
    fields = {key: getattr(dataset, key)[indices] for key in
              ('sequences', 't_obs', 't_decoh_abs', 'remaining_time', 'risk_labels')}
    for key in ('censored', 'trajectory_id'):
        values = getattr(dataset, key)
        fields[key] = values[indices] if len(values) else values.copy()
    positions = {int(old): new for new, old in enumerate(indices)}
    splits = {key: np.array([positions[int(i)] for i in getattr(dataset, key) if int(i) in positions], dtype=int)
              for key in ('train_idx', 'val_idx', 'test_idx')}
    if test_only:
        splits = dict(train_idx=np.array([], dtype=int), val_idx=np.array([], dtype=int),
                      test_idx=np.arange(len(indices)))
    return dataclasses.replace(dataset, **fields, **splits, context={})


def window_chunk(spec, runs, seed):
    """Convert bounded Run objects; keep latent audit fields outside model inputs."""
    if not runs:
        raise ValueError('An empty run chunk has no observation schema.')
    roles = split_plan(spec, seed)
    parts, audit = [], []
    for run in runs:
        i = run.index
        if not 0 <= i < spec.n_trajectories:
            raise ValueError('Trajectory index is outside the frozen ensemble.')
        if run.target is None:
            raise ValueError('A regression target is required.')
        reason = None
        if run.target.censored:
            reason = 'censored'
        elif not len(valid_window_ends(run.observations.times, run.target.time, spec.window_length)):
            reason = 'too_short'
        n_windows = 0
        if reason is None:
            ds = to_dataset([run], window_length=spec.window_length, horizon=spec.horizon,
                samples_per_trajectory=spec.samples_per_trajectory, train_ratio=0., val_ratio=0.,
                min_window_gap=spec.min_window_gap, include_censored=False,
                rng=np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, 1, i))))
            n_windows = len(ds.sequences)
            splits = {key: np.arange(n_windows) if roles[i] == role else np.array([], dtype=int)
                      for key, role in (('train_idx', 'train'), ('val_idx', 'val'), ('test_idx', 'test'))}
            parts.append(dataclasses.replace(ds, **splits, context={},
                trajectory_id=np.full(n_windows, i, dtype=np.int64)))
        audit.append(dict(trajectory_id=i, split=roles[i], target=float(run.target.time),
            censored=bool(run.target.censored), excluded=reason, n_windows=n_windows,
            latent_parameters=run.params, diagnostics=run.diagnostics))
    if parts:
        return concatenate(parts), audit
    # An all-ineligible chunk is still a valid, auditable generated shard.
    names = list(runs[0].observations.series)
    empty = np.array([], dtype=np.float32)
    return Dataset(sequences=np.empty((0, spec.window_length, len(names)), dtype=np.float32),
        t_obs=empty, t_decoh_abs=empty.copy(), remaining_time=empty.copy(), risk_labels=empty.copy(),
        train_idx=np.array([], dtype=int), val_idx=np.array([], dtype=int), test_idx=np.array([], dtype=int),
        feature_names=names, metadata={}, censored=np.array([], dtype=bool),
        trajectory_id=np.array([], dtype=np.int64)), audit
