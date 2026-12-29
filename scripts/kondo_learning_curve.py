"""Nested Kondo learning curves and a paired output-cap ablation.

Run fit for each seed, then finalize once all validation results exist.
The finalizer freezes validation selection before reading test predictions.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from scripts.kondo_improvement_cycle import check_splits
from scripts.run_kondo_ml_baseline import recipe_with_shots
from src.blocks import runner
from src.blocks.cli import save_dataset
from src.data.archives import load_dataset
from src.data.recipe_dataset import to_dataset
from src.evaluation import backtest, metrics, stats
from src.models import registry
from src.persistence.stores import PickleModelStore
from src.training import trainer


def nested_training_sets(dataset, sizes, seed):
    """Returns nested whole-trajectory train indices; val/test stay fixed."""
    order = np.random.default_rng(seed).permutation(
        np.unique(dataset.trajectory_id[dataset.train_idx]))
    if max(sizes) > len(order):
        raise ValueError("Not enough uncensored training trajectories.")
    return {n: dataset.train_idx[np.isin(
        dataset.trajectory_id[dataset.train_idx], order[:n])] for n in sizes}


def describe(actual, predicted):
    return dict(mae=metrics.mae(actual, predicted),
                r2=metrics.r2(actual, predicted),
                bias=float(np.mean(predicted - actual)))


def paired_predictions(model, dataset, indices):
    """The two policies differ only by clipping at max training T2."""
    cap = float(dataset.t_decoh_abs[dataset.train_idx].max())
    original = model.t_max
    try:
        model.t_max = float("inf")
        raw, _ = backtest.predict_windows(model, dataset, indices)
    finally:
        model.t_max = original
    return cap, raw, np.clip(raw, 0.0, cap)


def fit(args):
    torch.set_num_threads(1)
    root = args.out / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    recipe = Path(__file__).resolve().parents[1] / "static/recipes/kondo_xxz_ml.json"
    print(f"seed={args.seed} generating n={args.n}", flush=True)
    runs = []
    physical = recipe_with_shots(recipe, 1000)
    for start in range(0, args.n, 20):
        runs.extend(runner.run(physical, args.n, args.seed,
                              indices=range(start, min(start + 20, args.n))))
        print(f"seed={args.seed} generated={len(runs)}/{args.n}", flush=True)
    ds = to_dataset(
        runs, window_length=20, horizon=1.0, samples_per_trajectory=5,
        train_ratio=0.70, val_ratio=0.15, min_window_gap=20,
        include_censored=False,
        rng=np.random.default_rng(np.random.SeedSequence(args.seed, spawn_key=(2,))))
    check_splits(ds)
    save_dataset(root / "dataset.npz", ds, dict(seed=args.seed, shots=1000))
    store = PickleModelStore(root / "models")
    rows = []
    for n, indices in nested_training_sets(ds, args.sizes, args.seed).items():
        train_ds = dataclasses.replace(ds, train_idx=indices)
        print(f"seed={args.seed} train_trajectories={n}", flush=True)
        cap = float(ds.t_decoh_abs[indices].max())
        model = registry.build_model(
            "transformer", d_model=32, n_heads=2, n_layers=1,
            dim_ff=64, dropout=0.0, t_max=cap)
        trainer.train(model, train_ds, epochs=args.epochs, batch_size=32,
                      lr=1e-3, seed=args.seed, loss="huber")
        store.save(model, f"n{n}")
        cap, raw, clipped = paired_predictions(model, train_ds, ds.val_idx)
        actual = ds.t_decoh_abs[ds.val_idx]
        for policy, predicted in (("capped", clipped), ("uncapped", raw)):
            rows.append(dict(seed=args.seed, train_trajectories=n, policy=policy,
                             cap=cap, cap_fraction=float(np.mean(raw > cap)),
                             true_above_cap=float(np.mean(actual > cap)),
                             **describe(actual, predicted)))
        np.savez_compressed(root / f"validation_n{n}.npz", actual=actual,
                            raw=raw, capped=clipped, train_idx=indices,
                            t_obs=ds.t_obs[ds.val_idx],
                            trajectory_id=ds.trajectory_id[ds.val_idx])
    (root / "validation.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


def finalize(args):
    rows = []
    for seed in args.seeds:
        rows += json.loads((args.out / str(seed) / "validation.json").read_text())
    keys = [(n, p) for n in args.sizes for p in ("capped", "uncapped")]
    means = {f"{n}_{p}": float(np.mean([
        r["mae"] for r in rows if r["train_trajectories"] == n and r["policy"] == p
    ])) for n, p in keys}
    if not all(np.isfinite(list(means.values()))):
        raise ValueError("Incomplete validation results.")
    chosen = min(means, key=means.get)
    protocol = dict(seeds=args.seeds, n=args.n, sizes=args.sizes, epochs=args.epochs,
                    selected=chosen, validation_mean_mae=means,
                    selection="validation only; test used once after selection",
                    validation=rows)
    (args.out / "selection.json").write_text(json.dumps(protocol, indent=2))
    tests = []
    for seed in args.seeds:
        root = args.out / str(seed)
        ds = load_dataset(root / "dataset.npz")
        idx = backtest.test_indices(ds)
        actual, groups = ds.t_decoh_abs[idx], ds.trajectory_id[idx]
        resamples = stats.group_resample_indices(groups, 1000, np.random.default_rng(seed))
        store = PickleModelStore(root / "models")
        for n in args.sizes:
            model = store.load(f"n{n}")
            with np.load(root / f"validation_n{n}.npz") as a:
                train_ds = dataclasses.replace(ds, train_idx=a["train_idx"])
            cap, raw, clipped = paired_predictions(model, train_ds, idx)
            np.savez_compressed(root / f"test_n{n}.npz", actual=actual, raw=raw,
                                capped=clipped, trajectory_id=groups, t_obs=ds.t_obs[idx])
            delta = np.abs(raw - actual) - np.abs(clipped - actual)
            ci = stats.percentile_interval(np.array([delta[r].mean() for r in resamples]))
            for policy, pred in (("capped", clipped), ("uncapped", raw)):
                error = pred - actual
                quartiles = np.quantile(actual, [0.25, 0.5, 0.75])
                bins = np.digitize(actual, quartiles)
                tests.append(dict(seed=seed, train_trajectories=n, policy=policy,
                                  n_test_trajectories=len(np.unique(groups)),
                                  cap=cap, cap_fraction=float(np.mean(raw > cap)),
                                  true_above_cap=float(np.mean(actual > cap)),
                                  predicted_before_observation=float(np.mean(pred < ds.t_obs[idx])),
                                  uncapped_minus_capped_mae=float(delta.mean()),
                                  paired_ci=ci, **describe(actual, pred),
                                  by_true_time_quartile=[dict(bin=b, n=int(sum(bins == b)),
                                      **describe(actual[bins == b], pred[bins == b]))
                                      for b in range(4) if sum(bins == b) > 1]))
                position = ds.t_obs[idx] / actual
                tests[-1]["trajectory_equal_mae"] = float(np.mean([
                    np.mean(np.abs(error[groups == g])) for g in np.unique(groups)]))
                tests[-1]["trajectory_equal_bias"] = float(np.mean([
                    np.mean(error[groups == g]) for g in np.unique(groups)]))
                position_bin = np.digitize(position, [1 / 3, 2 / 3])
                tests[-1]["by_window_position"] = [
                    dict(bin=b, n=int(sum(position_bin == b)),
                         **describe(actual[position_bin == b], pred[position_bin == b]))
                    for b in range(3) if sum(position_bin == b) > 1]
                for label, fn in (("mae", metrics.mae), ("r2", metrics.r2)):
                    tests[-1][f"{label}_ci"] = stats.percentile_interval(
                        stats.bootstrap_values(fn, resamples, actual, pred))
    protocol["test"] = tests
    learning_deltas = []
    for seed in args.seeds:
        root = args.out / str(seed)
        with np.load(root / f"test_n{min(args.sizes)}.npz") as a:
            actual, baseline, groups = a["actual"], a["capped"], a["trajectory_id"]
            baseline_raw = a["raw"]
        resamples = stats.group_resample_indices(groups, 1000, np.random.default_rng(seed))
        for n in args.sizes:
            with np.load(root / f"test_n{n}.npz") as a:
                for policy, field in (("capped", "capped"), ("uncapped", "raw")):
                    delta = np.abs(a[field] - actual) - np.abs(baseline - actual)
                    reference = baseline if policy == "capped" else baseline_raw
                    same_policy_delta = np.abs(a[field] - actual) - np.abs(reference - actual)
                    learning_deltas.append(dict(
                        seed=seed, train_trajectories=n, policy=policy,
                        delta_mae=float(delta.mean()),
                        same_policy_delta_mae=float(same_policy_delta.mean()),
                        same_policy_paired_ci=stats.percentile_interval(
                            np.array([same_policy_delta[r].mean() for r in resamples])),
                        paired_ci=stats.percentile_interval(
                            np.array([delta[r].mean() for r in resamples]))))
    protocol["learning_deltas_vs_smallest_capped"] = learning_deltas
    (args.out / "results.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(dict(selected=chosen, validation_mean_mae=means), indent=2))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("stage", choices=("fit", "finalize"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--seeds", type=lambda s: list(map(int, s.split(","))),
                   default=[20261220, 20261221, 20261222])
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--sizes", type=lambda s: list(map(int, s.split(","))),
                   default=[140, 280, 560])
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()
    if args.n < 20 or args.epochs < 1 or not args.sizes or min(args.sizes) < 1:
        p.error("Invalid dataset or training sizes.")
    if args.stage == "fit":
        fit(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
