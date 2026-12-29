"""Read the labelled window archives written by blocks.cli.save_dataset."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from src.data.dataset import Dataset


def load_dataset(path: Path) -> Dataset:
    """Restore arrays, named inputs, split indices and trajectory provenance."""
    with np.load(path, allow_pickle=False) as archive:
        fields = {f.name: archive[f.name] for f in dataclasses.fields(Dataset)
                  if f.name in archive and f.name not in ("metadata", "feature_names")}
        return Dataset(
            **fields, metadata=json.loads(str(archive["metadata"])),
            feature_names=archive["feature_names"].tolist(),
            context={k.removeprefix("context__"): archive[k]
                     for k in archive.files if k.startswith("context__")})


def development_only(dataset: Dataset) -> Dataset:
    """Discard test rows and require explicit, disjoint trajectory provenance."""
    if len(dataset.trajectory_id) != len(dataset.sequences):
        raise ValueError("Explicit trajectory IDs are required.")
    groups = [set(dataset.trajectory_id[idx]) for idx in
              (dataset.train_idx, dataset.val_idx, dataset.test_idx)]
    if any(not g for g in groups) or any(groups[i] & groups[j]
                                         for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Need three nonempty, trajectory-disjoint source splits.")
    keep = np.concatenate((dataset.train_idx, dataset.val_idx))
    fields = {name: getattr(dataset, name)[keep] for name in
              ("sequences", "t_obs", "t_decoh_abs", "remaining_time", "risk_labels",
               "trajectory_id")}
    return dataclasses.replace(
        dataset, **fields, train_idx=np.arange(len(dataset.train_idx)),
        val_idx=np.arange(len(dataset.train_idx), len(keep)),
        test_idx=np.array([], dtype=int),
        censored=dataset.censored[keep] if len(dataset.censored) else dataset.censored,
        context={k: v[keep] for k, v in dataset.context.items()})
