"""Three fixed, causal feature variants; validation selection precedes new tests.

Fit each development seed, freeze the shared selection, then generate fresh
physical test trajectories and evaluate all predeclared arms. Checkpoints store
the underlying predictor; protocol.json stores its required input transform.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import load_dataset, development_only as development_dataset
from src.persistence.json_io import write_json
from src.data.recipe_dataset import to_dataset
from src.data.window_features import VARIANTS, WindowFeatures
from src.evaluation import backtest, metrics, stats
from src.models import registry
from src.persistence.stores import PickleModelStore
from src.training import trainer

DEVELOPMENT_SEEDS = (20261220, 20261221, 20261222)
TEST_SEEDS = (20261230, 20261231, 20261232)
RECIPE = Path("static/recipes/kondo_xxz_ml.json")
SOURCE = Path("experiments/results/kondo_learning_curve_20261212")


def score(actual, predicted):
    return dict(mae=metrics.mae(actual, predicted), r2=metrics.r2(actual, predicted),
                bias=float(np.mean(predicted - actual)))


def feature_spec(variant):
    return WindowFeatures(variant, dt=1.0)


def init_protocol(args):
    """Lock transformations, physical recipe, seeds and training budget."""
    recipe = RECIPE.read_bytes()
    hashes = {str(seed): hashlib.sha256(
        (SOURCE / str(seed) / "dataset.npz").read_bytes()).hexdigest()
        for seed in DEVELOPMENT_SEEDS}
    protocol = dict(
        variants=[dataclasses.asdict(feature_spec(v)) for v in VARIANTS],
        development_seeds=DEVELOPMENT_SEEDS, test_seeds=TEST_SEEDS,
        source=str(SOURCE), source_sha256=hashes,
        recipe=json.loads(recipe), recipe_sha256=hashlib.sha256(recipe).hexdigest(),
        epochs=args.epochs, n_test=args.n_test, batch_size=32, lr=1e-3, loss="huber",
        model=dict(alias="transformer", d_model=32, n_heads=2, n_layers=1,
                   dim_ff=64, dropout=0.0),
        selection="minimum mean validation MAE across three seeds",
        test_policy="fresh physical trajectories after selection; all three fixed arms",
        sampling="same pre-crossing window sampling as the development study",
        threads=1)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "protocol.json"
    if path.exists():
        raise FileExistsError("Experiment already initialised; use a new output directory.")
    write_json(path, protocol)


def fit(args):
    protocol = json.loads((args.out / "protocol.json").read_text())
    path = SOURCE / str(args.seed) / "dataset.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["source_sha256"][str(args.seed)]:
        raise ValueError("Development archive changed after protocol was frozen.")
    dataset = development_dataset(load_dataset(path))
    root = args.out / str(args.seed)
    root.mkdir(exist_ok=True)
    if (root / "validation.json").exists():
        raise FileExistsError("This seed already has completed validation results.")
    store = PickleModelStore(root / "models")
    rows = []
    for variant in VARIANTS:
        transformed = feature_spec(variant).dataset(dataset)
        config = {k: v for k, v in protocol["model"].items() if k != "alias"}
        model = registry.build_model(
            protocol["model"]["alias"], **config,
            t_max=float(dataset.t_decoh_abs[dataset.train_idx].max()))
        print(f"seed={args.seed} variant={variant} inputs={len(transformed.feature_names)}", flush=True)
        trainer.train(model, transformed, epochs=protocol["epochs"], batch_size=32,
                      lr=1e-3, seed=args.seed, loss="huber", verbose=True)
        store.save(model, variant)
        pred, _ = backtest.predict_windows(model, transformed, transformed.val_idx)
        np.savez_compressed(root / f"validation_{variant}.npz", predicted=pred,
                            actual=dataset.t_decoh_abs[dataset.val_idx],
                            trajectory_id=dataset.trajectory_id[dataset.val_idx])
        rows.append(dict(seed=args.seed, variant=variant,
                         n_features=len(transformed.feature_names),
                         n_parameters=sum(p.numel() for p in model.net.parameters()),
                         n_train_trajectories=len(np.unique(dataset.trajectory_id[dataset.train_idx])),
                         n_val_trajectories=len(np.unique(dataset.trajectory_id[dataset.val_idx])),
                         **score(dataset.t_decoh_abs[dataset.val_idx], pred)))
        print(json.dumps(rows[-1]), flush=True)
    write_json(root / "validation.json", rows)


def freeze(args):
    """Select using validation JSON only; there is no test input here."""
    rows = [r for seed in DEVELOPMENT_SEEDS for r in
            json.loads((args.out / str(seed) / "validation.json").read_text())]
    pairs = [(r["seed"], r["variant"]) for r in rows]
    expected = {(seed, v) for seed in DEVELOPMENT_SEEDS for v in VARIANTS}
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("Need exactly one validation row per seed and variant.")
    means = {v: float(np.mean([r["mae"] for r in rows if r["variant"] == v]))
             for v in VARIANTS}
    if not all(np.isfinite(list(means.values()))):
        raise ValueError("Validation scores must be finite.")
    path = args.out / "selection.json"
    if path.exists():
        raise FileExistsError("Selection is already frozen.")
    write_json(path, dict(selected=min(means, key=means.get),
                          validation_mean_mae=means, validation=rows))


def fresh_test(args, protocol):
    """Generate and persist independent test windows, without model feedback."""
    if hashlib.sha256(RECIPE.read_bytes()).hexdigest() != protocol["recipe_sha256"]:
        raise ValueError("Physical recipe changed after protocol was frozen.")
    test_seed = TEST_SEEDS[DEVELOPMENT_SEEDS.index(args.seed)]
    root = args.out / str(args.seed)
    path = root / "fresh_test.npz"
    if path.exists():
        return load_dataset(path)
    recipe = load_recipe(RECIPE)
    runs = []
    for start in range(0, protocol["n_test"], 10):
        runs.extend(runner.run(recipe, protocol["n_test"], test_seed,
                              indices=range(start, min(start + 10, protocol["n_test"]))))
        print(f"test_seed={test_seed} generated={len(runs)}/{protocol['n_test']}", flush=True)
    ds = to_dataset(
        runs, window_length=20, horizon=1.0, samples_per_trajectory=5,
        train_ratio=0.70, val_ratio=0.15, min_window_gap=20, include_censored=False,
        rng=np.random.default_rng(np.random.SeedSequence(test_seed, spawn_key=(2,))))
    ds = ds.as_test_only()
    save_dataset(path, ds, dict(test_seed=test_seed, role="fresh_test"))
    return ds


def evaluate(args):
    selection = json.loads((args.out / "selection.json").read_text())
    protocol = json.loads((args.out / "protocol.json").read_text())
    dataset = fresh_test(args, protocol)
    root = args.out / str(args.seed)
    store = PickleModelStore(root / "models")
    idx = backtest.test_indices(dataset)
    actual, groups = dataset.t_decoh_abs[idx], dataset.trajectory_id[idx]
    resamples = stats.group_resample_indices(groups, 2000, np.random.default_rng(args.seed))
    predictions = {}
    for variant in VARIANTS:
        transformed = feature_spec(variant).dataset(dataset)
        predictions[variant], _ = backtest.predict_windows(store.load(variant), transformed, idx)
    rows = []
    baseline_error = np.abs(predictions["raw"] - actual)
    # Bin boundaries are learned from development train, never from test targets.
    development = development_dataset(load_dataset(SOURCE / str(args.seed) / "dataset.npz"))
    train = development.train_idx
    _, first = np.unique(development.trajectory_id[train], return_index=True)
    bounds = np.quantile(development.t_decoh_abs[train[first]], [.25, .5, .75])
    for variant, pred in predictions.items():
        delta = np.abs(pred - actual) - baseline_error
        row = dict(seed=args.seed, variant=variant, selected=selection["selected"] == variant,
                   n_test_trajectories=len(np.unique(groups)), n_test_windows=len(idx),
                   **score(actual, pred), delta_mae=float(delta.mean()),
                   trajectory_equal_mae=float(np.mean([
                       np.abs(pred[groups == g] - actual[groups == g]).mean()
                       for g in np.unique(groups)])),
                   delta_mae_ci=stats.percentile_interval(
                       np.array([delta[r].mean() for r in resamples])),
                   mae_ci=stats.percentile_interval(stats.bootstrap_values(
                       metrics.mae, resamples, actual, pred)),
                   train_time_quartile_boundaries=bounds.tolist(), by_time=[])
        for b in range(4):
            mask = np.digitize(actual, bounds) == b
            if mask.sum() > 1:
                row["by_time"].append(dict(bin=b, n_windows=int(mask.sum()),
                    n_trajectories=len(np.unique(groups[mask])),
                    **score(actual[mask], pred[mask])))
        rows.append(row)
    np.savez_compressed(root / "test_predictions.npz", actual=actual,
                        trajectory_id=groups, t_obs=dataset.t_obs[idx], **predictions)
    write_json(root / "test.json", rows)
    print(json.dumps(rows, indent=2), flush=True)


def summarize(args):
    rows = [r for seed in DEVELOPMENT_SEEDS for r in
            json.loads((args.out / str(seed) / "test.json").read_text())]
    summary = {}
    for variant in VARIANTS:
        summary[variant] = {key: dict(zip(("mean", "std"), stats.mean_std(
            [r[key] for r in rows if r["variant"] == variant])))
            for key in ("mae", "r2", "bias", "delta_mae")}
    result = dict(protocol=json.loads((args.out / "protocol.json").read_text()),
                  selection=json.loads((args.out / "selection.json").read_text()),
                  summary=summary, test=rows)
    write_json(args.out / "results.json", result)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("init", "fit", "freeze", "test", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=DEVELOPMENT_SEEDS, default=DEVELOPMENT_SEEDS[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=120)
    args = parser.parse_args()
    if args.epochs < 1 or args.n_test < 20:
        parser.error("Require epochs >= 1 and n-test >= 20.")
    torch.set_num_threads(1)
    {"init": init_protocol, "fit": fit, "freeze": freeze,
     "test": evaluate, "summarize": summarize}[args.stage](args)


if __name__ == "__main__":
    main()
