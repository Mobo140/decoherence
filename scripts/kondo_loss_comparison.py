"""Frozen Kondo loss comparison: development, selection, then fresh tests.

Raw measured inputs and the auxiliary alarm BCE stay fixed. A median control
separates the change of loss family from lower-quantile asymmetry. The chosen
3:1 decision cost is exploratory and carries no hardware safety guarantee.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import development_only, load_dataset
from src.data.recipe_dataset import to_dataset
from src.evaluation import backtest, stats
from src.evaluation.asymmetric import alarm_counts, timing_errors
from src.models import registry
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore
from src.training import trainer

SEEDS = (20261220, 20261221, 20261222)
TEST_SEEDS = (20261240, 20261241, 20261242)
ARMS = {"huber": "huber", "q50": "quantile_0.5",
        "q25": "quantile_0.25", "q10": "quantile_0.1"}
SOURCE = Path("experiments/results/kondo_learning_curve_20261212")
RECIPE = Path("static/recipes/kondo_xxz_ml.json")
IMPLEMENTATION = ("scripts/kondo_loss_comparison.py", "src/evaluation/asymmetric.py",
                  "src/training/losses.py", "src/models/transformer.py",
                  "src/training/loop.py", "src/data/archives.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol(args):
    """Lock hypotheses and costs before fitting; do not silently overwrite."""
    path = args.out / "protocol.json"
    if path.exists():
        raise FileExistsError("Use a new experiment directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(
        arms=ARMS, development_seeds=SEEDS, test_seeds=TEST_SEEDS,
        source=str(SOURCE), source_sha256={str(s): digest(SOURCE / str(s) / "dataset.npz") for s in SEEDS},
        recipe=json.loads(RECIPE.read_text()), recipe_sha256=digest(RECIPE),
        implementation_sha256={p: digest(p) for p in IMPLEMENTATION},
        model=dict(alias="transformer", d_model=32, n_heads=2, n_layers=1, dim_ff=64, dropout=0.),
        epochs=args.epochs, n_test=args.n_test, batch_size=32, lr=.001,
        over_weight=3., selection="minimum mean validation weighted_cost; all four arms eligible",
        checkpoints="best combined regression plus unchanged unit-weight BCE validation loss",
        inputs="15 raw finite-shot means; no hidden parameters; train-only scaling",
        test_policy="new physical trajectories after selection; all fixed arms evaluated",
        alarm_horizon=1., n_boot=2000,
        limitations="Exploratory 3:1 cost. Pre-crossing window eligibility retained; not a prospective alarm validation."))


def read_protocol(args):
    p = json.loads((args.out / "protocol.json").read_text())
    if p["arms"] != ARMS:
        raise ValueError("Loss arms differ from the frozen protocol.")
    expected_hashes = p["implementation_sha256"]
    revision_path = args.out / "inference_revision.json"
    if revision_path.exists():
        revision = json.loads(revision_path.read_text())
        if revision["protocol_sha256"] != digest(args.out / "protocol.json"):
            raise ValueError("Inference revision belongs to another protocol.")
        expected_hashes = revision["implementation_sha256"]
    if any(digest(path) != expected for path, expected in expected_hashes.items()):
        raise ValueError("Implementation changed after protocol freeze.")
    return p


def development(seed, p):
    path = Path(p["source"]) / str(seed) / "dataset.npz"
    if digest(path) != p["source_sha256"][str(seed)]:
        raise ValueError("Development archive changed.")
    return development_only(load_dataset(path))


def fit(args):
    p = read_protocol(args)
    ds = development(args.seed, p)
    root = args.out / str(args.seed)
    root.mkdir(exist_ok=True)
    if (root / "validation.json").exists():
        raise FileExistsError("Validation already complete for this seed.")
    rows = []
    store = PickleModelStore(root / "models")
    for arm, loss in ARMS.items():
        config = {k: v for k, v in p["model"].items() if k != "alias"}
        model = registry.build_model(p["model"]["alias"], **config,
                                    t_max=float(ds.t_decoh_abs[ds.train_idx].max()))
        print(f"seed={args.seed} arm={arm}", flush=True)
        trainer.train(model, ds, epochs=p["epochs"], batch_size=p["batch_size"],
                      lr=p["lr"], seed=args.seed, loss=loss, verbose=True)
        predicted, _ = backtest.predict_windows(model, ds, ds.val_idx)
        store.save(model, arm)
        restored, _ = backtest.predict_windows(store.load(arm), ds, ds.val_idx)
        np.testing.assert_array_equal(predicted, restored)
        actual = ds.t_decoh_abs[ds.val_idx]
        np.savez_compressed(root / f"validation_{arm}.npz", predicted=predicted,
                            actual=actual, trajectory_id=ds.trajectory_id[ds.val_idx])
        rows.append(dict(seed=args.seed, arm=arm,
                         **timing_errors(actual, predicted, over_weight=p["over_weight"]),
                         alarm=alarm_counts(actual, predicted, ds.t_obs[ds.val_idx])))
        print(json.dumps(rows[-1]), flush=True)
    write_json(root / "validation.json", rows)


def freeze(args):
    """Validation only; neither test archives nor test scores are read here."""
    p = read_protocol(args)
    rows = [r for seed in p["development_seeds"] for r in
            json.loads((args.out / str(seed) / "validation.json").read_text())]
    pairs = [(r["seed"], r["arm"]) for r in rows]
    expected = {(seed, arm) for seed in p["development_seeds"] for arm in ARMS}
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("Need one validation score per seed and arm.")
    means = {arm: float(np.mean([r["weighted_cost"] for r in rows if r["arm"] == arm])) for arm in ARMS}
    if not np.isfinite(list(means.values())).all():
        raise ValueError("Validation costs must be finite.")
    path = args.out / "selection.json"
    if path.exists():
        raise FileExistsError("Selection is already frozen.")
    write_json(path, dict(selected=min(means, key=means.get),
                          mean_validation_cost=means, validation=rows,
                          protocol_sha256=digest(args.out / "protocol.json")))


def fresh_test(args, p):
    """Generate common measurements from unused seeds after selection is fixed."""
    if digest(RECIPE) != p["recipe_sha256"]:
        raise ValueError("Physical recipe changed.")
    root = args.out / str(args.seed)
    path = root / "fresh_test.npz"
    if path.exists():
        return load_dataset(path)
    seed = p["test_seeds"][p["development_seeds"].index(args.seed)]
    runs = []
    recipe = load_recipe(RECIPE)
    for start in range(0, p["n_test"], 10):
        runs.extend(runner.run(recipe, p["n_test"], seed,
                              indices=range(start, min(start + 10, p["n_test"]))))
        print(f"fresh seed={seed} trajectories={len(runs)}/{p['n_test']}", flush=True)
    ds = to_dataset(runs, window_length=20, horizon=1., samples_per_trajectory=5,
                    train_ratio=.7, val_ratio=.15, min_window_gap=20, include_censored=False,
                    rng=np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))).as_test_only()
    save_dataset(path, ds, dict(test_seed=seed, role="fresh_loss_test"))
    return ds


def evaluate(args):
    p = read_protocol(args)
    selection = json.loads((args.out / "selection.json").read_text())
    if selection["protocol_sha256"] != digest(args.out / "protocol.json"):
        raise ValueError("Protocol differs from validation selection.")
    root = args.out / str(args.seed)
    if (root / "test.json").exists():
        raise FileExistsError("Test scores already exist; do not overwrite.")
    ds = fresh_test(args, p)
    idx = backtest.test_indices(ds)
    actual, groups = ds.t_decoh_abs[idx], ds.trajectory_id[idx]
    store = PickleModelStore(root / "models")
    predictions = {arm: backtest.predict_windows(store.load(arm), ds, idx)[0] for arm in ARMS}
    resamples = stats.group_resample_indices(groups, p["n_boot"], np.random.default_rng(args.seed))
    train = development(args.seed, p)
    _, first = np.unique(train.trajectory_id[train.train_idx], return_index=True)
    bounds = np.quantile(train.t_decoh_abs[train.train_idx[first]], [.25, .5, .75])
    rows = []
    def per_window(pred):
        e = pred - actual
        return p["over_weight"] * np.maximum(e, 0) + np.maximum(-e, 0)
    baseline = per_window(predictions["huber"])
    for arm, predicted in predictions.items():
        cost = per_window(predicted)
        mae_delta = np.abs(predicted-actual) - np.abs(predictions["huber"]-actual)
        delta = cost - baseline
        row = dict(seed=args.seed, arm=arm, selected=arm == selection["selected"],
                   n_test_trajectories=len(np.unique(groups)), n_test_windows=len(idx),
                   **timing_errors(actual, predicted, over_weight=p["over_weight"]),
                   alarm=alarm_counts(actual, predicted, ds.t_obs[idx]),
                   delta_cost=float(delta.mean()), delta_mae=float(mae_delta.mean()),
                   delta_cost_ci=stats.percentile_interval(np.array([delta[r].mean() for r in resamples])),
                   delta_mae_ci=stats.percentile_interval(np.array([mae_delta[r].mean() for r in resamples])),
                   trajectory_equal_cost=float(np.mean([cost[groups == g].mean() for g in np.unique(groups)])),
                   train_quartiles=bounds.tolist(), by_time=[])
        for b in range(4):
            mask = np.digitize(actual, bounds) == b
            if mask.sum() > 1:
                row["by_time"].append(dict(bin=b, n_windows=int(mask.sum()),
                    **timing_errors(actual[mask], predicted[mask], over_weight=p["over_weight"])))
        rows.append(row)
    np.savez_compressed(root / "test_predictions.npz", actual=actual,
                        trajectory_id=groups, t_obs=ds.t_obs[idx], **predictions)
    write_json(root / "test.json", rows)
    print(json.dumps(rows, indent=2), flush=True)


def summarize(args):
    p = read_protocol(args)
    rows = [r for seed in p["development_seeds"] for r in
            json.loads((args.out / str(seed) / "test.json").read_text())]
    keys = ("mae", "r2", "bias", "over_rate", "mean_over", "mean_under", "weighted_cost", "delta_cost", "delta_mae")
    summary = {arm: {k: dict(zip(("mean", "std"), stats.mean_std([r[k] for r in rows if r["arm"] == arm])))
                     for k in keys} for arm in ARMS}
    write_json(args.out / "results.json", dict(protocol=p,
        selection=json.loads((args.out / "selection.json").read_text()), summary=summary, test=rows,
        inference_revision=json.loads((args.out / "inference_revision.json").read_text())
        if (args.out / "inference_revision.json").exists() else None))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("init", "fit", "freeze", "test", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=120)
    args = parser.parse_args()
    if args.epochs < 1 or args.n_test < 20:
        parser.error("Require epochs >= 1 and n-test >= 20.")
    torch.set_num_threads(1)
    {"init": protocol, "fit": fit, "freeze": freeze,
     "test": evaluate, "summarize": summarize}[args.stage](args)


if __name__ == "__main__":
    main()
