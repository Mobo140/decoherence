"""Validation-selected Kondo training cycle with a locked test comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_kondo_ml_baseline import build_dataset
from src.evaluation import backtest, metrics, stats
from src.models import registry
from src.training import trainer


CANDIDATES = (
    dict(name="baseline", width=32, lr=1e-3, loss="huber"),
    dict(name="lower_lr", width=32, lr=3e-4, loss="huber"),
    dict(name="mse", width=32, lr=1e-3, loss="mse"),
    dict(name="wider", width=64, lr=1e-3, loss="huber"),
)


def select_candidate(validation_rows):
    """Selects one configuration using mean validation MAE across seeds."""
    if any(not any(r["candidate"] == c["name"] for r in validation_rows)
           for c in CANDIDATES):
        raise ValueError("Every candidate needs validation scores.")
    means = {c["name"]: float(np.mean([
        r["mae"] for r in validation_rows if r["candidate"] == c["name"]
    ])) for c in CANDIDATES}
    if not all(np.isfinite(list(means.values()))):
        raise ValueError("Every candidate needs finite validation scores.")
    return min(means, key=means.get), means


def check_splits(dataset):
    """Rejects missing provenance or shared physical trajectories."""
    if len(dataset.trajectory_id) != len(dataset.sequences):
        raise ValueError("Explicit source trajectory IDs are required.")
    groups = [set(dataset.trajectory_id[idx]) for idx in
              (dataset.train_idx, dataset.val_idx, dataset.test_idx)]
    if any(not group for group in groups):
        raise ValueError("All three trajectory splits must be nonempty.")
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Physical trajectories overlap across splits.")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", default="20261212,20261213,20261214")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 20 or args.epochs < 1:
        parser.error("Require n >= 20 and epochs >= 1.")
    seeds = [int(x) for x in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        parser.error("Seeds must be distinct.")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    recipe = Path(__file__).resolve().parents[1] / "static/recipes/kondo_xxz_ml.json"
    validation, trained, datasets = [], {}, {}
    for seed in seeds:
        dataset = build_dataset(recipe, args.n, seed, n_shots=1000)
        check_splits(dataset)
        datasets[seed] = dataset
        for candidate in CANDIDATES:
            name, width = candidate["name"], candidate["width"]
            print(f"seed={seed} candidate={name}", flush=True)
            model = registry.build_model(
                "transformer", d_model=width, n_heads=2, n_layers=1,
                dim_ff=2 * width, dropout=0.0,
                t_max=float(dataset.t_decoh_abs[dataset.train_idx].max()))
            trainer.train(model, dataset, epochs=args.epochs, batch_size=32,
                          lr=candidate["lr"], seed=seed, loss=candidate["loss"])
            predicted, _ = backtest.predict_windows(model, dataset, dataset.val_idx)
            actual = dataset.t_decoh_abs[dataset.val_idx]
            validation.append(dict(seed=seed, candidate=name,
                                   mae=metrics.mae(actual, predicted),
                                   r2=metrics.r2(actual, predicted)))
            trained[seed, name] = model
    selected, means = select_candidate(validation)
    # Freeze selection to disk before any test predictions are requested.
    protocol = dict(n=args.n, epochs=args.epochs, seeds=seeds, shots=1000,
                    candidates=CANDIDATES, selected=selected,
                    validation_mean_mae=means, validation=validation,
                    selection="mean validation MAE; no test-based selection")
    (args.out / "selection.json").write_text(json.dumps(protocol, indent=2))
    results = []
    for seed in seeds:
        dataset = datasets[seed]
        idx = backtest.test_indices(dataset)
        actual = dataset.t_decoh_abs[idx].astype(float)
        base, _ = backtest.predict_windows(trained[seed, "baseline"], dataset, idx)
        pred, _ = backtest.predict_windows(trained[seed, selected], dataset, idx)
        groups = dataset.trajectory_id[idx]
        resamples = stats.group_resample_indices(groups, 1000, np.random.default_rng(seed))
        delta = np.abs(pred - actual) - np.abs(base - actual)
        ci = stats.percentile_interval(np.array([delta[r].mean() for r in resamples]))
        results.append(dict(seed=seed, n_test_trajectories=len(np.unique(groups)),
                            baseline_mae=metrics.mae(actual, base),
                            selected_mae=metrics.mae(actual, pred),
                            baseline_r2=metrics.r2(actual, base),
                            selected_r2=metrics.r2(actual, pred),
                            delta_mae=float(delta.mean()), delta_mae_ci=ci))
        np.savez_compressed(args.out / f"test_seed{seed}.npz", actual=actual,
                            baseline=base, selected=pred, trajectory_id=groups)
    protocol["test"] = results
    (args.out / "results.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(dict(selected=selected, test=results), indent=2), flush=True)


if __name__ == "__main__":
    main()
