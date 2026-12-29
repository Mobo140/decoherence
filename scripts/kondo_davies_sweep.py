"""Sweep Kondo spacing and modulation while recording Davies margins.

The output has one row per (interaction, profile, spacing, seed), including
the trajectory's ``T2E`` and the worst realised Kondo-Davies indicators.
It intentionally reports, rather than hides, censored targets and marginal
secular ratios.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.blocks.recipe import Recipe, block
from src.blocks.runner import run


def _recipe(interaction: str, spacing: float, profile: str) -> Recipe:
    channels = [block(
        "channels.kondo_bath", rho_J=0.1, kT=0.2, k_F=1.0, dim=2,
        spacing=spacing)]
    if profile == "bernstein":
        channels.append(block(
            "channels.bernstein_profile", coeffs=(0.5, 1.2, 0.6)))
    elif profile == "ou":
        channels.append(block("channels.ou_modulation", s=0.3, tau=1.0))
    return Recipe(
        system=block("system.two_qubit", J=0.8, interaction=interaction),
        channels=tuple(channels), initial=block("initial.random_pure"),
        observe=(block("observe.pauli_means"), block("observe.purity"),
                 block("observe.coherence_l1")),
        target=block("target.energy_basis_crossing", threshold=1 / math.e),
        t_max=800.0, dt=1.0)


def sweep(points: int, seeds: list[int]) -> list[dict[str, object]]:
    """Runs the XXZ/TFIM spacing sweep for constant, Bernstein and OU rates."""
    rows = []
    for interaction in ("XXZ", "TFIM"):
        for profile in ("constant", "bernstein", "ou"):
            for spacing in np.linspace(0.0, 2 * math.pi, points):
                recipe = _recipe(interaction, float(spacing), profile)
                for seed in seeds:
                    result = run(recipe, 1, seed)[0]
                    assert result.diagnostics is not None
                    rows.append({
                        "interaction": interaction,
                        "profile": profile,
                        "kF_d": spacing,
                        "seed": seed,
                        "T2E": result.target.time,
                        "censored": result.target.censored,
                        **result.diagnostics,
                    })
    return rows


def main() -> int:
    """Writes the sweep table to stdout or an explicitly supplied CSV path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=9)
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.points < 1:
        parser.error("--points must be positive")
    try:
        seeds = [int(part) for part in args.seeds.split(",")]
    except ValueError as error:
        parser.error(f"--seeds must be comma-separated integers: {error}")
    rows = sweep(args.points, seeds)
    if args.out is None:
        writer = csv.DictWriter(__import__("sys").stdout, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
