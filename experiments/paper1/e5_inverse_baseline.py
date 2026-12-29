"""E5: compare direct time regression with supervised rate reconstruction.

This numerical control uses exact ensemble observables in scenario B.
It is not a finite-shot or single-record experiment and is not a full
reproduction of any external inverse-dynamics method. Each window is
associated with its source configuration through an explicit trajectory ID.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils import data as torch_data

from experiments import common
from src.application import backtest
from src.application import train_model
from src.data import scenarios as scenario_lib
from src.data import windows
from src.evaluation import backtest as evaluation_backtest
from src.domain import value_objects
from src.evaluation import metrics
from src.models import registry
from src.simulation import simulator as simulator_lib

COLUMNS = ("method", "window_fraction", "mae", "rmse", "r2", "auroc")
FRACTIONS = (0.10, 0.15, 0.20, 0.30, 0.50)
N_COEFFS = 5


class GammaReconstructorPredictor:
    """Two-step baseline: reconstruct γ coefficients, then integrate.

    Step 1: a small MLP is trained (supervised) to map a window to
    Bernstein coefficients. The targets are the true γ coefficients stored
    in the SystemConfig of each trajectory.

    Step 2: given the reconstructed coefficients, the Lindblad equation is
    forward-simulated with QuTiP and T₂ is read off.

    Only training trajectories supply coefficient targets. Forecasts use
    reconstructed coefficients and the known system definition, without
    access to the true rate coefficients of a test trajectory.
    """

    def __init__(self, simulator: simulator_lib.QuTipSimulator) -> None:
        """Creates an untrained reconstructor.

        Args:
            simulator: Forward-simulates the reconstructed systems.
        """
        self._simulator = simulator
        self._mlp = None
        self._mean = None
        self._std = None

    def train_gamma_reconstruction(
        self,
        sequences: np.ndarray,
        gamma_targets: np.ndarray,
        n_epochs: int = 100,
        lr: float = 1e-3,
        verbose: bool = True,
        t_obs: np.ndarray | None = None,
    ) -> None:
        """Trains the MLP window -> γ Bernstein coefficients.

        Args:
            sequences: Windows, shape (N, T, F).
            gamma_targets: True coefficients, shape (N, n_coeffs).
            n_epochs: Training epochs.
            lr: AdamW learning rate.
            verbose: Whether to print the loss every 20 epochs.
            t_obs: Known observation times, normalized using training rows only.
        """
        n_windows = sequences.shape[0]
        flat = sequences.reshape(n_windows, -1).astype(np.float32)
        self._uses_t_obs = t_obs is not None
        if self._uses_t_obs:
            flat = np.column_stack((flat, np.asarray(t_obs, dtype=np.float32)))
        self._mean = flat.mean(axis=0)
        self._std = flat.std(axis=0) + 1e-8
        normed = (flat - self._mean) / self._std

        self._mlp = nn.Sequential(
            nn.Linear(normed.shape[1], 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),
            # Softplus keeps the coefficients non-negative.
            nn.Linear(128, gamma_targets.shape[1]), nn.Softplus(),
        )
        optimizer = torch.optim.AdamW(
            self._mlp.parameters(), lr=lr, weight_decay=1e-3)
        loader = torch_data.DataLoader(
            torch_data.TensorDataset(
                torch.tensor(normed, dtype=torch.float32),
                torch.tensor(gamma_targets, dtype=torch.float32)),
            batch_size=64, shuffle=True)
        criterion = nn.HuberLoss(delta=0.5)

        for epoch in range(1, n_epochs + 1):
            self._mlp.train()
            total = 0.0
            for batch_x, batch_y in loader:
                loss = criterion(self._mlp(batch_x), batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
            if verbose and epoch % 20 == 0:
                print(f"  [GammaReconstructor] Epoch {epoch}/{n_epochs}  "
                      f"loss={total / len(loader):.4f}")

    def predict_t2(
        self,
        window: np.ndarray,
        system_config: value_objects.SystemConfig,
        t_obs: float = 0.,
    ) -> float:
        """Reconstructs γ(t), forward-simulates and returns T₂.

        Args:
            window: One observation window, shape (T, F).
            system_config: The system whose dissipator is replaced by the
                reconstructed one.
            t_obs: Known time at the end of the observation window.

        Returns:
            The decoherence time of the simulated system.

        Raises:
            RuntimeError: If the MLP has not been trained.
        """
        if self._mlp is None:
            raise RuntimeError("Not trained.")
        flat = window.flatten()[np.newaxis]
        if getattr(self, "_uses_t_obs", False):
            flat = np.column_stack((flat, [t_obs]))
        normed = (flat - self._mean) / self._std
        self._mlp.eval()
        with torch.no_grad():
            coeffs = self._mlp(
                torch.tensor(normed, dtype=torch.float32)).numpy()[0]

        dissipator = value_objects.DissipatorConfig.time_dependent(
            tuple(float(c) for c in coeffs),
            system_config.dissipator.operator_type,
        )
        new_config = value_objects.SystemConfig(
            n_qubits=system_config.n_qubits,
            omega=system_config.omega,
            dissipator=dissipator,
            interaction_type=system_config.interaction_type,
            J=system_config.J,
            t_max=system_config.t_max,
            dt=system_config.dt,
            decoherence_criterion=system_config.decoherence_criterion,
            decoherence_threshold=system_config.decoherence_threshold,
        )
        return self._simulator.simulate(new_config).t_decoh


def _extract_gamma_targets(
    configs: Sequence[value_objects.SystemConfig],
    n_coeffs: int = N_COEFFS,
) -> np.ndarray:
    """Reads Bernstein coefficients from the supplied source configurations.

    A constant γ is replicated to `n_coeffs` values; a shorter coefficient
    list is padded with its last value.
    """
    targets = []
    for config in configs:
        dissipator = config.dissipator
        if dissipator.gamma_const is not None:
            targets.append([dissipator.gamma_const] * n_coeffs)
        elif dissipator.gamma_coeffs is not None:
            coeffs = list(dissipator.gamma_coeffs)
            if len(coeffs) >= n_coeffs:
                targets.append(coeffs[:n_coeffs])
            else:
                targets.append(
                    coeffs + [coeffs[-1]] * (n_coeffs - len(coeffs)))
        else:
            targets.append([0.0] * n_coeffs)
    return np.array(targets, dtype=np.float32)


def _direct_row(dataset, fraction: float, seed: int, n_epochs: int,
                on_prediction=None) -> dict:
    """Trains physics + LSTM on the windows and scores it."""
    direct = registry.build_model(
        "physics_lstm", t_max=float(dataset.t_decoh_abs[dataset.train_idx].max()))
    train_model.TrainModelUseCase(direct).execute(
        train_model.TrainModelCommand(
            dataset=dataset, n_epochs=n_epochs, batch_size=32,
            verbose=True, seed=seed))
    result = backtest.BacktestUseCase(direct).execute(
        backtest.BacktestCommand(dataset=dataset, horizon=1.0))
    print(f"  Direct: {result.summary()}")
    if on_prediction is not None:
        on_prediction("direct_physics_lstm", fraction, dataset, result.predictions, 0)
    return {
        "method": "direct_physics_lstm",
        "window_fraction": fraction,
        "mae": result.mae,
        "rmse": result.rmse,
        "r2": result.r2,
        "auroc": result.risk_auroc,
    }


def trajectory_indices(dataset, indices, n_configs):
    """Resolve source configurations; never infer identity from a window row."""
    ids = np.asarray(dataset.trajectory_id)
    if (len(ids) != len(dataset.sequences) or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= n_configs)):
        raise ValueError("Every window needs a valid explicit source trajectory ID.")
    return ids[indices]


def _inverse_row(simulator, configs, dataset, fraction: float,
                 n_epochs: int, *, seed=42,
                 on_prediction=None) -> dict:
    """Train on matched source rates and score the same test rows as direct."""
    train_ids = trajectory_indices(dataset, dataset.train_idx, len(configs))
    test_idx = evaluation_backtest.test_indices(dataset)
    test_ids = trajectory_indices(dataset, test_idx, len(configs))
    # Test configurations never supply rate labels to the learner.
    train_gamma = _extract_gamma_targets([configs[int(i)] for i in train_ids])
    torch.manual_seed(seed)
    reconstructor = GammaReconstructorPredictor(simulator)
    reconstructor.train_gamma_reconstruction(
        dataset.sequences[dataset.train_idx], train_gamma,
        n_epochs=n_epochs, verbose=True, t_obs=dataset.t_obs[dataset.train_idx])
    cap = float(dataset.t_decoh_abs[dataset.train_idx].max())
    fallback = float(np.median(dataset.t_decoh_abs[dataset.train_idx]))
    predictions, failures = [], 0
    for idx, source_id in zip(test_idx, test_ids):
        try:
            predicted = reconstructor.predict_t2(
                dataset.sequences[idx], configs[int(source_id)], float(dataset.t_obs[idx]))
            if not np.isfinite(predicted):
                raise FloatingPointError("Nonfinite reconstructed forecast.")
        except (RuntimeError, ValueError, FloatingPointError):
            predicted = fallback
            failures += 1
        t_obs = float(dataset.t_obs[idx])
        predictions.append(float(np.clip(predicted, t_obs, max(t_obs, cap))))
    predictions = np.asarray(predictions)
    actuals = dataset.t_decoh_abs[test_idx].astype(np.float64)
    if on_prediction is not None:
        on_prediction("inverse_gamma_reconstruct", fraction, dataset, predictions, failures)
    row = dict(method="inverse_gamma_reconstruct", window_fraction=fraction,
               mae=metrics.mae(actuals, predictions), rmse=metrics.rmse(actuals, predictions),
               r2=metrics.r2(actuals, predictions), auroc=float("nan"), failures=failures)
    print(f"  Inverse: MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} "
          f"R2={row['r2']:.4f}, fallbacks={failures}", flush=True)
    return row


def run(
    *,
    seed: int = 42,
    n_per: int = 80,
    n_epochs: int = 100,
    recon_epochs: int = 80,
    on_prediction=None,
) -> list[dict[str, object]]:
    """Compares the direct and the inverse predictor on scenario B.

    Args:
        seed: Seed of the configurations, dataset and training.
        n_per: Trajectories of scenario B.
        n_epochs: Training epochs of the direct predictor.
        recon_epochs: Training epochs of the γ reconstructor.

    Returns:
        Two rows (direct, inverse) per window fraction, with the keys of
        `COLUMNS`.
    """
    simulator = simulator_lib.QuTipSimulator()
    # Time-dependent γ only: the hardest case for the inverse approach.
    configs = scenario_lib.build_configs(
        n_per_scenario=n_per, seed=seed)["B"]

    np.random.seed(seed + 100000)
    pilot_configs = scenario_lib.build_configs(
        n_per_scenario=20, seed=seed + 100000)["B"]
    pilot_t2 = [simulator.simulate(cfg).t_decoh for cfg in pilot_configs]
    median_t2 = float(np.median(pilot_t2))
    dt = float(configs[0].dt)
    print(f"Median T₂ (pilot): {median_t2:.2f},  dt={dt}")

    np.random.seed(seed)
    trajectories = [simulator.simulate(cfg) for cfg in configs]
    rows = []
    for fraction in FRACTIONS:
        window_length = max(5, int(round(fraction * median_t2 / dt)))
        print(f"\n{'=' * 60}\nWindow fraction f={fraction:.2f}  "
              f"window_length={window_length}\n{'=' * 60}")
        dataset = windows.build_dataset(
            trajectories, window_length=window_length, horizon=1.0,
            samples_per_trajectory=5, train_ratio=.7, val_ratio=.1,
            min_window_gap=0, include_censored=False, seed=seed,
            rng=np.random.default_rng(seed))
        rows.append(_direct_row(dataset, fraction, seed, n_epochs, on_prediction))
        rows.append(_inverse_row(
            simulator, configs, dataset, fraction, recon_epochs,
            seed=seed, on_prediction=on_prediction))
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """Runs E5 and writes its CSV."""
    args = common.parse_args(__doc__, argv=argv, seeds=None)
    sizes = (
        {"n_per": 20, "n_epochs": 10, "recon_epochs": 10} if args.fast
        else {})
    rows = run(**sizes)
    path = common.results_path("e5_inverse_baseline", args)
    common.write_results(
        rows, path, columns=COLUMNS, seeds=[42],
        config={"fractions": FRACTIONS, **sizes})
    print(f"\nResults saved to {path}")
    print(f"\n{'Method':<28} {'f':>5} {'R²':>8} {'MAE':>8}")
    print("-" * 54)
    for row in rows:
        print(f"{row['method']:<28} {row['window_fraction']:>5.2f} "
              f"{row['r2']:>8.4f} {row['mae']:>8.4f}")


if __name__ == "__main__":
    main()
