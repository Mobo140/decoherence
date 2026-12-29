"""Compare bare and flat-band reactive Kondo models on one fixed grid."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.blocks.recipe import Recipe, block
from src.blocks.runner import run


def _recipe(
    interaction: str, spacing: float, bandwidth: float | None
) -> Recipe:
    """Builds a bare or reactive two-qubit Kondo recipe at one grid point."""
    if bandwidth is None:
        system = block("system.two_qubit", J=0.8, interaction=interaction)
    else:
        system = block(
            "system.two_qubit_kondo_reactive", J=0.8,
            interaction=interaction, rho_J=0.1, kT=0.2, k_F=1.0,
            spacing=spacing, bandwidth=bandwidth,
            short_distance_cutoff=0.1)
    return Recipe(
        system=system,
        channels=(block(
            "channels.kondo_bath", rho_J=0.1, kT=0.2, k_F=1.0, dim=2,
            spacing=spacing),),
        initial=block("initial.random_pure"),
        observe=(block("observe.pauli_means"), block("observe.purity"),
                 block("observe.coherence_l1")),
        target=block("target.energy_basis_crossing", threshold=1 / math.e),
        t_max=800.0, dt=1.0)


def sweep(
    points: int, seeds: list[int], bandwidths: list[float]
) -> list[dict[str, object]]:
    """Returns matched baseline/reactive rows for XXZ and TFIM."""
    rows = []
    for interaction in ("XXZ", "TFIM"):
        for spacing in np.linspace(0.0, 2 * math.pi, points):
            bare_recipe = _recipe(interaction, float(spacing), None)
            for seed in seeds:
                bare = run(bare_recipe, 1, seed)[0]
                assert bare.target is not None and bare.diagnostics is not None
                rows.append({
                    "interaction": interaction, "kF_d": spacing,
                    "seed": seed, "model": "dissipative", "bandwidth": "",
                    "T2E": bare.target.time, "delta_T2E": 0.0,
                    "censored": bare.target.censored, **bare.diagnostics,
                })
                for bandwidth in bandwidths:
                    reactive = run(_recipe(interaction, float(spacing), bandwidth),
                                   1, seed)[0]
                    assert (reactive.target is not None
                            and reactive.diagnostics is not None)
                    rows.append({
                        "interaction": interaction, "kF_d": spacing,
                        "seed": seed, "model": "reactive",
                        "bandwidth": bandwidth, "T2E": reactive.target.time,
                        "delta_T2E": reactive.target.time - bare.target.time,
                        "censored": reactive.target.censored,
                        **reactive.diagnostics,
                    })
    return rows


def main() -> int:
    """Writes the matched K2 table to an explicitly chosen CSV file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=9)
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--bandwidths", default="10,30,100")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.points < 1:
        parser.error("--points must be positive")
    try:
        seeds = [int(x) for x in args.seeds.split(",")]
        bandwidths = [float(x) for x in args.bandwidths.split(",")]
    except ValueError as error:
        parser.error(f"invalid comma-separated numeric list: {error}")
    if not all(x > 0.0 for x in bandwidths):
        parser.error("all bandwidths must be positive")
    rows = sweep(args.points, seeds, bandwidths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
