"""Trajectory-level bootstrap intervals for persisted Kondo-ML predictions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation import metrics, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    rows = []
    rng = np.random.default_rng(args.seed)
    for path in sorted(args.predictions_dir.glob("*.npz")):
        data = np.load(path)
        actual, predicted = data["actual"], data["predicted"]
        resamples = stats.group_resample_indices(
            data["trajectory_id"], args.n_boot, rng)
        row = {"file": path.name, "n_windows": len(actual),
               "n_trajectories": len(np.unique(data["trajectory_id"]))}
        for name, fn in (("r2", metrics.r2), ("mae", metrics.mae)):
            values = stats.bootstrap_values(fn, resamples, actual, predicted)
            lo, hi = stats.percentile_interval(values)
            row[name] = fn(actual, predicted)
            row[f"{name}_ci_low"] = lo
            row[f"{name}_ci_high"] = hi
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
