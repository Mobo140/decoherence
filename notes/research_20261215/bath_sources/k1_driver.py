"""Sweep the Kondo bath distance under fixed intensity modulations (K1).

Each row is one trajectory. Conditions sharing interaction, kF_d and seed
use the same initial-state stream; only the common intensity multiplier of
the collective Kondo Davies channels differs. This makes the CSV suitable
for paired intervals across modulation conditions.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.blocks.recipe import Recipe, block
from src.blocks.runner import run

_PROFILES = {
    "static": (),
    "bernstein_decay": (
        block("channels.bernstein_profile", coeffs=(1.2, 0.8, 0.5)),
    ),
    "bernstein_rise": (
        block("channels.bernstein_profile", coeffs=(0.5, 0.8, 1.2)),
    ),
    "ou_s03_tau2": (
        block("channels.ou_modulation", s=0.3, tau=2.0),
    ),
}


def profile_names() -> tuple[str, ...]:
    """Returns the supported fixed modulation conditions."""
    return tuple(_PROFILES)


def _recipe(interaction: str, spacing: float, profile: str, *,
            t_max: float, dt: float) -> Recipe:
    """Builds one two-qubit Kondo recipe with a common intensity profile."""
    if profile not in _PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {profile_names()}")
    return Recipe(
        system=block("system.two_qubit", J=0.8, interaction=interaction),
        channels=(
            block("channels.kondo_bath", rho_J=0.1, kT=0.2, k_F=1.0,
                  dim=2, spacing=spacing),
            *_PROFILES[profile],
        ),
        initial=block("initial.random_pure"),
        observe=(block("observe.pauli_means"),),
        target=block("target.energy_basis_crossing", threshold=1 / math.e),
        t_max=t_max, dt=dt,
    )


def sweep(points: int, seeds: list[int], profiles: list[str], *,
          t_max: float = 800.0, dt: float = 1.0) -> list[dict[str, object]]:
    """Returns matched K1 rows over interaction, distance, seed and profile."""
    if points < 1:
        raise ValueError("points must be positive.")
    if not seeds:
        raise ValueError("seeds must not be empty.")
    if not profiles:
        raise ValueError("profiles must not be empty.")
    if not all(name in _PROFILES for name in profiles):
        raise ValueError(f"profiles must be among {profile_names()}.")
    rows: list[dict[str, object]] = []
    for interaction in ("XXZ", "TFIM"):
        for spacing in np.linspace(0.0, 2 * math.pi, points):
            for seed in seeds:
                for profile in profiles:
                    result = run(
                        _recipe(interaction, float(spacing), profile,
                                t_max=t_max, dt=dt),
                        1, seed)[0]
                    assert result.target is not None
                    assert result.diagnostics is not None
                    rows.append({
                        "interaction": interaction,
                        "kF_d": float(spacing),
                        "seed": seed,
                        "profile": profile,
                        "T2E": result.target.time,
                        "censored": result.target.censored,
                        **result.diagnostics,
                    })
    return rows


def main() -> int:
    """Run the K1 grid and write a self-contained CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=9)
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--profiles", default=",".join(profile_names()))
    parser.add_argument("--t-max", type=float, default=800.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        seeds = [int(value) for value in args.seeds.split(",")]
        profiles = [value for value in args.profiles.split(",") if value]
    except ValueError as error:
        parser.error(f"invalid comma-separated list: {error}")
    try:
        rows = sweep(args.points, seeds, profiles, t_max=args.t_max, dt=args.dt)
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
