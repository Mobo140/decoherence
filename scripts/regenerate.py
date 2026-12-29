"""Rebuild the two fixed-window studies without saved results.

Run from the repository root. Full studies involve thousands of trajectories
and neural fits, so they can take considerable time and disk space.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from scripts import compare_initial_rerun as origin
from scripts import kondo_initial_size as two
from scripts import kondo_initial_window as initial
from scripts import single_qubit_initial_window as one
from src.blocks.cli import save_dataset

RECIPE = Path("scripts/recipes/kondo_two_qubit.json")


def regenerate_origin(root: Path) -> Path:
    """Create the 600 development windows and their fixed group split."""
    root.mkdir(parents=True, exist_ok=True)
    recipe = root / "recipe.json"
    if not recipe.exists():
        shutil.copyfile(RECIPE, recipe)
    elif recipe.read_bytes() != RECIPE.read_bytes():
        raise ValueError("Existing origin recipe differs from the checked-in recipe")
    chunks = {}
    for seed in origin.ORIGIN_SEEDS:
        folder = root / "chunks" / str(seed)
        two._generate(root, folder, 200, seed, 0, 200)
        chunks[seed] = two._load(folder, 200)
    ds = origin.reconstruct_origin(chunks)
    if ds.censored.any():
        raise ValueError("Censored development cannot be used as an exact label")
    path = root / "development.npz"
    if path.exists():
        raise FileExistsError(f"Origin development already exists: {path}")
    save_dataset(path, ds, {})
    return root


def run_one(root: Path) -> None:
    one.initialize(root)
    for scenario in one.SCENARIOS:
        one.prepare(root, scenario)
    for scenario in one.SCENARIOS:
        for seed in one.MODEL_SEEDS:
            one.fit(root, scenario, seed)
    one.freeze(root)
    for scenario in one.SCENARIOS:
        for seed in one.TEST_SEEDS:
            one.generate_test(root, scenario, seed)
    one.evaluate(root)


def run_two_stage(root: Path, stage: str, seed: int | None = None,
                  start: int = 0, stop: int = 3000) -> None:
    source = root / "origin"
    study = root / "study"
    if stage == "origin":
        regenerate_origin(source)
        return
    previous_root = initial.ROOT
    try:
        initial.ROOT = source
        if stage == "init":
            two.initialize(study)
        elif stage == "development":
            two.generate_development(study, start, stop)
        elif stage == "prepare":
            two.prepare(study)
        elif stage == "fit":
            two.fit(study, seed)
        elif stage == "freeze":
            two.freeze(study)
        elif stage == "test":
            two.generate_test(study, seed)
        elif stage == "evaluate":
            two.evaluate(study)
        else:
            raise ValueError(f"Unknown stage: {stage}")
    finally:
        initial.ROOT = previous_root


def run_two(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for stage in ("origin", "init", "development", "prepare"):
        run_two_stage(root, stage)
    for seed in two.MODEL_SEEDS:
        run_two_stage(root, "fit", seed)
    run_two_stage(root, "freeze")
    for seed in two.TEST_SEEDS:
        run_two_stage(root, "test", seed)
    run_two_stage(root, "evaluate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("one", "two"))
    parser.add_argument("--out", type=Path, required=True,
                        help="A new output directory")
    parser.add_argument("--stage", choices=("all", "origin", "init", "development",
                                            "prepare", "fit", "freeze", "test",
                                            "evaluate"), default="all",
                        help="For two, run a single stage in an existing output directory")
    parser.add_argument("--seed", type=int, help="Model seed for fit, physical seed for test")
    parser.add_argument("--start", type=int, default=0,
                        help="First additional development row (multiple of 10)")
    parser.add_argument("--stop", type=int, default=3000,
                        help="Exclusive last additional development row (multiple of 10)")
    args = parser.parse_args()
    if args.study == "one" and args.stage != "all":
        parser.error("Use scripts.single_qubit_initial_window for individual one-qubit stages")
    if args.stage in ("fit", "test") and args.seed is None:
        parser.error("--seed is required for fit and test")
    if args.stage == "all" and args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.study == "one":
        run_one(args.out)
    elif args.stage == "all":
        run_two(args.out)
    else:
        run_two_stage(args.out, args.stage, args.seed, args.start, args.stop)


if __name__ == "__main__":
    main()
