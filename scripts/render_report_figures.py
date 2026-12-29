"""Replot report checks from retained CSV/JSON; no new stochastic experiments."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.physics.kondo_bath import pair_kernel
from src.visualization.publication import PALETTE, apply_publication_style, save_publication_figure

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures_refresh"
R28 = ROOT / "experiments/results/r28"


def exchange_checks():
    data = pd.read_csv(R28 / "r28_surfsci.csv")
    kinds = ["korringa"] + [k for k in data.kind.unique() if k != "korringa"]
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.3))
    for ax, kind in zip(axes.flat, kinds):
        part = data[data.kind == kind].sort_values("x")
        ax.plot(part.x, part.reference, "--", color=PALETTE[1], label="Формула источника")
        ax.plot(part.x, part.value, "o", color=PALETTE[0], markersize=3,
                markerfacecolor="none", label="Расчёт")
        if kind == "korringa":
            ax.set(xscale="log", yscale="log", xlabel=r"$\Delta/(k_BT)$",
                   ylabel=r"$\Gamma$", title="Закон Корринги")
        else:
            ax.set(xlabel=r"$\rho J$", ylabel=r"$\widetilde\Delta/\Delta_0$",
                   title=kind.replace("shift ", "").replace(" meV", " мэВ"))
    save_publication_figure(fig, OUT / "exchange_checks.pdf")


def spin_waves():
    data = pd.read_csv(R28 / "r28_swave.csv")
    coeff = pd.read_csv(R28 / "r28_swave_coefficients_n8.csv")
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2))
    for ax, col, title, colour in zip(axes[0], ["C_sw1", "C_sw2"],
                                     ["SW1, N=8", "SW2, N=8"], PALETTE):
        ax.bar(coeff.site, coeff[col], color=colour)
        ax.set(xlabel="Узел i", ylabel="Амплитуда C(i)", title=title, xticks=coeff.site)
    for ax, col, title in zip(axes[1], ["sw1", "sw2"], ["SW1", "SW2"]):
        for n, part in data.groupby("N"):
            ax.plot(part.kFd_over_pi, part[col], label=f"N={n}")
        ax.set(xlabel=r"$k_Fd/\pi$", ylabel=r"$\Gamma/\Gamma_0$", title=title)
    save_publication_figure(fig, OUT / "spin_waves.pdf")


def distance_check():
    data = json.loads((ROOT / "paper/report_2026-11/numbers_kondo_demo.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, system in zip(axes, ["XXZ", "TFIM"]):
        for dim, colour in zip((1, 2, 3), PALETTE):
            cells = sorted([c for c in data["cells"] if c["system"] == system and c["dim"] == dim],
                           key=lambda c: c["x_over_pi"])
            x = [c["x_over_pi"] for c in cells]
            ax.fill_between(x, [c["t2e"]["ci_low"] for c in cells],
                            [c["t2e"]["ci_high"] for c in cells], color=colour, alpha=.12)
            ax.plot(x, [c["t2e"]["median"] for c in cells], "o-", color=colour, label=f"{dim}D")
        ax.set(xlabel=r"$k_Fd/\pi$", ylabel=r"Медиана $T_2^E$", title=system)
    save_publication_figure(fig, OUT / "distance_check.pdf")


def dimer_kernel():
    x = np.linspace(0, 40 + np.pi, 40001)
    width = int(round(np.pi / (x[1]-x[0])))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for dim, colour in zip((1, 2, 3), PALETTE):
        y = 1 - pair_kernel(dim, x)
        ax.plot(x, y, color=colour, label=f"{dim}D: $1-K_{dim}$")
        smoothed = np.convolve(y, np.ones(width)/width, mode="same")
        keep = (x > np.pi/2) & (x < 40)
        ax.plot(x[keep], smoothed[keep], "--", color=colour,
                label=f"{dim}D: среднее за период")
    ax.axhline(.5, linestyle=":", color="0.5")
    ax.axhline(1, linestyle=":", color="0.5")
    ax.set(xlim=(0, 40), ylim=(0, 1.25), xlabel="$k_Fd$", ylabel=r"$\Gamma/\Gamma_0=1-K_d$")
    save_publication_figure(fig, OUT / "dimer_kernel.pdf")


def main():
    apply_publication_style()
    for render in (exchange_checks, spin_waves, distance_check, dimer_kernel):
        render()


if __name__ == "__main__":
    main()
