"""Compare direct local and tomography inputs at equal Kondo trajectories."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scripts.run_kondo_ml_baseline import build_dataset, recipe_with_shots
from src.blocks import observe
from src.blocks.cli import save_dataset
from src.blocks.recipe import recipe_to_dict
from src.evaluation import backtest
from src.models import registry
from src.training import trainer


def run_condition(
    recipe_path: Path, n: int, seed: int, epochs: int,
    dataset_path: Path | None = None, n_shots: int | None = None,
    cache_dir: Path | None = None, predictions_path: Path | None = None,
) -> dict:
    """Trains and scores one direct-observation contract."""
    recipe = recipe_with_shots(recipe_path, n_shots)
    shots = recipe.observe[0].param_dict()
    dataset = build_dataset(recipe_path, n, seed, n_shots, cache_dir)
    if dataset_path is not None:
        save_dataset(dataset_path, dataset, {
            "recipe": recipe_to_dict(recipe),
            "run_seed": seed,
            "n_recipe_trajectories": n,
            "split_unit": "trajectory",
            "latent_parameters": ["kF_d", "ou_s", "ou_tau"],
            "observation_contract": shots["settings"],
        })
    model = registry.build_model(
        "transformer", d_model=32, n_heads=2, n_layers=1,
        dim_ff=64, dropout=0.0,
        t_max=float(dataset.t_decoh_abs[dataset.train_idx].max()))
    trainer.train(model, dataset, epochs=epochs, batch_size=32, lr=1e-3,
                  seed=seed, loss="huber")
    score = backtest.evaluate(model, dataset, horizon=1.0)
    if predictions_path is not None:
        indices = backtest.test_indices(dataset)
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            predictions_path,
            predicted=score.predictions, actual=score.actuals,
            trajectory_id=dataset.trajectory_id[indices],
            window_index=indices,
        )
    return {
        "condition": shots["settings"], "n_trajectories": n,
        "n_features": len(dataset.feature_names),
        "shots_per_setting": shots["n_shots"],
        "preparations_per_window": observe.shot_cost(
            2, shots["settings"], shots["n_shots"], 20),
        "n_test": score.n_samples, "mae": score.mae, "rmse": score.rmse,
        "r2": score.r2, "risk_auroc": score.risk_auroc,
    }


def main() -> int:
    """Runs local and tomography baselines and writes one comparison CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", default="20261206,20261207,20261208",
                        help="comma-separated independent run seeds")
    parser.add_argument("--shots", type=int,
                        help="override n_shots in both observation contracts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir", type=Path,
        help="optional directory for one persisted NPZ dataset per seed and "
             "observation contract")
    args = parser.parse_args()
    if args.n < 10 or args.epochs < 1:
        parser.error("--n must be at least 10 and --epochs must be positive")
    root = Path(__file__).resolve().parents[1]
    try:
        seeds = [int(value) for value in args.seeds.split(",")]
    except ValueError as error:
        parser.error(f"--seeds must be comma-separated integers: {error}")
    rows = []
    for seed in seeds:
        for name in ("kondo_xxz_ml_local.json", "kondo_xxz_ml.json"):
            print(f"running seed={seed} recipe={name}", flush=True)
            dataset_path = None
            if args.dataset_dir is not None:
                contract = "local" if "_local" in name else "tomography"
                dataset_path = args.dataset_dir / (
                    f"kondo_xxz_{contract}_seed{seed}_n{args.n}.npz")
            rows.append({"seed": seed, **run_condition(
                root / "static/recipes" / name, args.n, seed, args.epochs,
                dataset_path, args.shots)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
