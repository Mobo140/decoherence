"""Compare nonsecular Kondo Redfield evolution with the Davies baseline."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import qutip as qt

from src.blocks import system
from src.physics import kondo_bath


def _initial(seed: int) -> qt.Qobj:
    """Returns one reproducible pure two-qubit state."""
    return qt.ket2dm(qt.rand_ket([2, 2], seed=seed))


def compare(
    interaction: str, spacing: float, seed: int, *, t_max: float, dt: float,
) -> dict[str, object]:
    """Evolves one matched Davies/Redfield pair and records validity checks."""
    if t_max <= 0.0 or dt <= 0.0:
        raise ValueError("t_max and dt must be positive.")
    sys = system.two_qubit(0.8, interaction)
    kwargs = dict(rho_J=0.1, kT=0.2, k_F=1.0, dim=2)
    positions = sys.positions * spacing
    times = np.linspace(0.0, t_max, int(round(t_max / dt)) + 1)
    rho0 = _initial(seed)
    davies = qt.mesolve(
        sys.H, rho0, times,
        kondo_bath.kondo_collapse_operators(sys.H, sys.spin_ops, positions,
                                            **kwargs), e_ops=[]).states
    redfield = qt.mesolve(
        kondo_bath.kondo_redfield_tensor(
            sys.H, sys.spin_ops, positions, secular=False, **kwargs),
        rho0, times, e_ops=[]).states
    differences = [float((left - right).norm())
                   for left, right in zip(redfield, davies)]
    traces = [abs(float(state.tr().real) - 1.0) + abs(float(state.tr().imag))
              for state in redfield]
    hermiticity = [float((state - state.dag()).norm()) for state in redfield]
    minimum = min(float(np.linalg.eigvalsh(state.full()).min())
                  for state in redfield)
    return {
        "interaction": interaction, "kF_d": spacing, "seed": seed,
        "t_max": t_max, "max_state_distance": max(differences),
        "final_state_distance": differences[-1],
        "max_trace_error": max(traces),
        "max_hermiticity_error": max(hermiticity),
        "min_redfield_eigenvalue": minimum,
        "positive": minimum >= -1e-9,
    }


def sweep(
    points: int, seeds: list[int], *, t_max: float = 200.0, dt: float = 1.0,
) -> list[dict[str, object]]:
    """Returns the matched K3 grid, with emphasis on TFIM."""
    if points < 1:
        raise ValueError("points must be positive.")
    rows = []
    for interaction in ("TFIM", "XXZ"):
        for spacing in np.linspace(0.0, 2 * math.pi, points):
            for seed in seeds:
                rows.append(compare(interaction, float(spacing), seed,
                                    t_max=t_max, dt=dt))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=9)
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--t-max", type=float, default=200.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        seeds = [int(value) for value in args.seeds.split(",")]
        rows = sweep(args.points, seeds, t_max=args.t_max, dt=args.dt)
    except ValueError as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
