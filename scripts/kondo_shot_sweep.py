"""Measure Kondo-ML accuracy versus finite-shot measurement cost.

Each condition uses the same recipe seed, trajectory count and trajectory-level
split for both observation contracts. Changing n_shots affects only the
projective sampling in the observation block.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scripts.kondo_observation_comparison import run_condition


def _seeds(text: str) -> list[int]:
    """Parses a non-empty comma-separated seed list."""
    try:
        values = [int(value) for value in text.split(",") if value]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"seeds must be comma-separated integers: {error}") from error
    if not values:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return values


def _shots(text: str) -> list[int]:
    """Parses a non-empty, positive comma-separated shot list."""
    try:
        values = [int(value) for value in text.split(",") if value]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"shots must be comma-separated integers: {error}") from error
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("shots must be positive integers")
    return values


def main() -> int:
    """Runs the sweep and writes one row per seed, contract and budget."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=_seeds,
                        default="20261206,20261207,20261208")
    parser.add_argument("--shots", type=_shots, default="100,1000,10000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("data/states/kondo_shot_sweep"),
                        help="content-addressed cache of physical trajectories")
    args = parser.parse_args()
    if args.n < 10 or args.epochs < 1:
        parser.error("--n must be at least 10 and --epochs must be positive")

    root = Path(__file__).resolve().parents[1]
    recipes = (
        ("local", root / "static/recipes/kondo_xxz_ml_local.json"),
        ("tomography", root / "static/recipes/kondo_xxz_ml.json"),
    )
    rows = []
    for shots in args.shots:
        for seed in args.seeds:
            for contract, recipe_path in recipes:
                print(
                    f"running shots={shots} seed={seed} contract={contract}",
                    flush=True)
                dataset_path = None
                if args.dataset_dir is not None:
                    dataset_path = args.dataset_dir / (
                        f"kondo_xxz_{contract}_seed{seed}_n{args.n}"
                        f"_shots{shots}.npz")
                predictions_path = None
                if args.predictions_dir is not None:
                    predictions_path = args.predictions_dir / (
                        f"kondo_xxz_{contract}_seed{seed}_n{args.n}"
                        f"_shots{shots}.npz")
                rows.append({"seed": seed, **run_condition(
                    recipe_path, args.n, seed, args.epochs, dataset_path,
                    shots, args.cache_dir, predictions_path)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
