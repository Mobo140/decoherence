"""Generate finite-shot qubit windows and train a small predictor from scratch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.single_matched import dataset, simulate
from scripts.single_qubit_initial_window import as_dataset
from src import pipeline
from src.persistence.stores import PickleModelStore


def run(output: Path, *, channel: str = "B", n_train: int = 48,
        n_validation: int = 12, n_test: int = 20, epochs: int = 3,
        seed: int = 271828) -> dict:
    """Train and evaluate on independent physical trajectories.

    The numbers are deliberately small for a runnable example. They are
    not the training sizes or performance estimates reported in the paper.
    """
    if channel not in ("B", "C"):
        raise ValueError("channel must be B or C")
    if min(n_train, n_validation, n_test, epochs) < 1:
        raise ValueError("sample sizes and epochs must be positive")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    # Independent random streams provide physical cases for development and
    # the held-out test. The split uses trajectory index, never its target.
    seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint32)
    development = simulate(n_train + n_validation, int(seeds[0]))
    dev = dataset(development, channel)
    training = as_dataset(dev, channel, split_seed=int(seeds[1]), n_train=n_train)
    if training.censored.any():
        raise ValueError("this training loss does not support censored targets")
    np.savez_compressed(output / "development.npz",
                        windows=training.sequences, crossing=training.t_decoh_abs,
                        times=training.t_obs, censored=training.censored,
                        trajectory_id=training.trajectory_id,
                        train_idx=training.train_idx, validation_idx=training.val_idx)

    config = pipeline.ExperimentConfig(
        pipeline.ArchiveDataSpec(str(output / "development.npz")),
        "lstm_only", epochs=epochs, batch_size=16,
        model_overrides=(("hidden_size", 16), ("num_layers", 1),
                         ("dropout", 0.0), ("beta", 0.0)),
    )
    model = pipeline.fit_model(config, training, int(seeds[2]))
    validation, _ = pipeline.validation_scores(model, training)
    store = PickleModelStore(output / "models")
    store.save(model, "bilstm")

    # Test cases are generated only after training. The test target and hidden
    # physical parameters are used to report metrics, never to select a window.
    test = simulate(n_test, int(seeds[3]))
    held_out = dataset(test, channel)
    restored = store.load("bilstm")
    predictions = np.asarray([
        restored.predict(window, float(t_obs), 1.0).t_decoh_predicted
        for window, t_obs in zip(held_out["windows"], held_out["times"])
    ])
    truth = held_out["crossing"]
    errors = predictions - truth
    np.savez_compressed(output / "test.npz", windows=held_out["windows"],
                        crossing=truth, predictions=predictions,
                        times=held_out["times"], censored=held_out["censored"],
                        trajectory_id=held_out["trajectory_id"])
    result = {
        "purpose": "small demonstration, not a publication benchmark",
        "channel": channel,
        "training_trajectories": n_train,
        "validation_trajectories": n_validation,
        "test_trajectories": n_test,
        "epochs": epochs,
        "seed": seed,
        "development_seed": int(seeds[0]),
        "split_seed": int(seeds[1]),
        "model_seed": int(seeds[2]),
        "test_seed": int(seeds[3]),
        "measurement_times": [float(x) for x in np.arange(20) * .1],
        "observation_time": 2.0,
        "shots_per_axis_time": 1000,
        "validation_mae": float(validation["mae"]),
        "test_mae": float(np.mean(np.abs(errors))),
        "test_bias": float(np.mean(errors)),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/quickstart"))
    parser.add_argument("--channel", choices=("B", "C"), default="B",
                        help="B: amplitude damping, C: dephasing")
    parser.add_argument("--train", type=int, default=48)
    parser.add_argument("--validation", type=int, default=12)
    parser.add_argument("--test", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    result = run(args.output, channel=args.channel, n_train=args.train,
                 n_validation=args.validation, n_test=args.test,
                 epochs=args.epochs, seed=args.seed)
    print(json.dumps(result, indent=2))
    print(f"Outputs saved in {args.output}")


if __name__ == "__main__":
    main()
