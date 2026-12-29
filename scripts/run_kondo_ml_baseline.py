"""Build and score the reproducible two-qubit Kondo ML baseline.

Example::

    python -m scripts.run_kondo_ml_baseline --n 800 --epochs 100 \
        --dataset data/datasets/kondo_xxz_ml_v1.npz

The recipe is deliberately the single source of truth for the physics and
observation model.  The split is performed by trajectory in ``to_dataset``;
the sampled bath parameters remain latent and are never appended to the
model input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.blocks.recipe import Recipe, recipe_from_dict, recipe_to_dict
from src.data.recipe_dataset import to_dataset
from src.evaluation import backtest
from src.models import registry
from src.training import trainer

DEFAULT_RECIPE = Path("static/recipes/kondo_xxz_ml.json")


def recipe_with_shots(recipe_path: Path, n_shots: int | None = None) -> Recipe:
    """Loads a recipe, optionally replacing its finite-shot budget.

    The replacement stays inside the recipe contract: the physical generator,
    observation settings and all random streams are otherwise unchanged.
    """
    recipe = load_recipe(recipe_path)
    if n_shots is None:
        return recipe
    if int(n_shots) != n_shots or n_shots < 1:
        raise ValueError("n_shots must be a positive integer.")
    payload = recipe_to_dict(recipe)
    finite = [block for block in payload["observe"]
              if block["fn"] == "observe.finite_shots"]
    if len(finite) != 1:
        raise ValueError("recipe must contain exactly one finite-shot block.")
    finite[0]["params"]["n_shots"] = int(n_shots)
    return recipe_from_dict(payload)


def build_dataset(
    recipe_path: Path, n: int, seed: int, n_shots: int | None = None,
    cache_dir: Path | None = None,
):
    """Runs a recipe and returns its trajectory-disjoint window dataset."""
    recipe = recipe_with_shots(recipe_path, n_shots)
    runs = runner.run(recipe, n, seed, cache_dir=cache_dir)
    return to_dataset(
        runs, window_length=20, horizon=1.0, samples_per_trajectory=5,
        train_ratio=0.70, val_ratio=0.15, min_window_gap=20,
        include_censored=False,
        rng=np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,))),
    )


def run_baseline(
    recipe_path: Path, n: int, seed: int, epochs: int,
    dataset_path: Path | None = None, n_shots: int | None = None,
    cache_dir: Path | None = None,
) -> dict[str, float | int]:
    """Generates data, trains a small Transformer and scores held-out runs."""
    recipe = recipe_with_shots(recipe_path, n_shots)
    dataset = build_dataset(recipe_path, n, seed, n_shots, cache_dir)
    if dataset_path is not None:
        save_dataset(dataset_path, dataset, {
            "recipe": recipe_to_dict(recipe),
            "run_seed": seed,
            "n_recipe_trajectories": n,
            "split_unit": "trajectory",
            "latent_parameters": ["kF_d", "ou_s", "ou_tau"],
        })

    model = registry.build_model(
        "transformer", d_model=32, n_heads=2, n_layers=1,
        dim_ff=64, dropout=0.0,
        # The predictor clips absolute T2 at t_max.  Fit that bound from
        # training labels only; a default made for short legacy examples
        # would silently cap this long Kondo experiment.
        t_max=float(dataset.t_decoh_abs[dataset.train_idx].max()))
    trainer.train(
        model, dataset, epochs=epochs, batch_size=32, lr=1e-3,
        seed=seed, loss="huber")
    scores = backtest.evaluate(model, dataset, horizon=1.0)
    return {
        "n_trajectories": n,
        "n_windows": len(dataset.sequences),
        "n_train": len(dataset.train_idx),
        "n_val": len(dataset.val_idx),
        "n_test": scores.n_samples,
        "mae": scores.mae,
        "rmse": scores.rmse,
        "r2": scores.r2,
        "risk_auroc": scores.risk_auroc,
    }


def main() -> int:
    """Parses arguments and prints a JSON result suitable for experiment logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--shots", type=int,
                        help="override n_shots in the finite-shot observation block")
    args = parser.parse_args()
    if args.n < 10:
        parser.error("--n must be at least 10 for train/validation/test splits")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    print(json.dumps(run_baseline(
        args.recipe, args.n, args.seed, args.epochs, args.dataset,
        args.shots), indent=2,
        allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
