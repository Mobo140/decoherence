"""Figures for Paper 1 built from the replicated results (R13, R15, R16, R18).

    python paper/paper_1/figures/replicated_figures.py

Reads experiments/results/{r13_trajectory_audit,r15_noise_variants,
r16_noise_aware_training,r18_alarm_timing_bins}.csv and writes
fig_r13_independent.pdf, fig_r15_noise.pdf, fig_r16_noise_aware.pdf and
fig_r18_timing.pdf next to this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RES = ROOT / "experiments" / "results"
OUT = Path(__file__).parent
from src.visualization.publication import apply_publication_style, save_publication_figure, MODEL_COLOURS
apply_publication_style()

LABELS = {
    "physics_only": "physics_only",
    "stretched_exp": "stretched_exp",
    "lstm_only": "lstm_only",
    "physics_feature": "physics_feature",
    "physics_lstm": "physics_lstm",
    "transformer": "transformer",
}


def fig_r13() -> None:
    d = pd.read_csv(RES / "r13_trajectory_audit.csv")
    g = d.groupby(["scenario", "variant"])["r2"].agg(["mean", "std"])
    variants = list(LABELS)
    names = ["Slope estimate", "Stretched exponential", "BiLSTM", "BiLSTM + slope", "Residual BiLSTM", "Transformer"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    positions = np.arange(len(variants))[::-1]
    for ax, sc, title in zip(axes, "BC", ["A  Amplitude damping", "B  Dephasing"]):
        for position, variant in zip(positions, variants):
            value = g.loc[(sc, variant)]
            ax.errorbar(value["mean"], position, xerr=value["std"], fmt="o",
                        color=MODEL_COLOURS[variant], capsize=3, markersize=5)
        ax.set(xlabel="$R^2$", title=title, ylim=(-.6, 5.6))
        ax.set_yticks(positions, names)
    axes[1].tick_params(labelleft=False)
    save_publication_figure(fig, OUT / "fig_r13_independent.pdf")



def fig_r15() -> None:
    d = pd.read_csv(RES / "r15_noise_variants.csv")
    g = d.groupby(["variant", "sigma"])["r2"]
    sig = sorted(d.sigma.unique())
    pos = np.arange(len(sig))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for variant, style in [("lstm_only", "s-"), ("physics_lstm", "D-"), ("transformer", "^-")]:
        axes[0].plot(pos, g.mean()[variant].values, style, label=variant)
    axes[1].plot(pos, g.mean()["physics_only"].values, "o-", label="physics_only")
    for ax, title in zip(axes, ["A  Learned predictors", "B  Slope reference"]):
        ax.set_xticks(pos, [f"{x:g}" for x in sig])
        ax.set(xlabel=r"noise $\sigma$", ylabel="$R^2$", title=title)
    axes[0].set_ylim(0, 1.02)
    axes[1].axhline(0, color=".6", linestyle=":", linewidth=.8)
    save_publication_figure(fig, OUT / "fig_r15_noise.pdf")



def fig_r16() -> None:
    d = pd.read_csv(RES / "r16_noise_aware_training.csv")
    g = d.groupby(["arm", "sigma"])["r2"].mean()
    sig = sorted(d.sigma.unique())
    pos = np.arange(len(sig))
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for arm, style, label in [
        ("physics_lstm", "D--", "physics_lstm, clean training"),
        ("physics_lstm_aug", "D-", "physics_lstm, noise-aware"),
        ("transformer", "^--", "transformer, clean training"),
        ("transformer_aug", "^-", "transformer, noise-aware"),
        ("lstm_only_aug", "s-", "lstm_only, noise-aware"),
    ]:
        ax.plot(pos, g[arm].values, style, ms=3, label=label)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{x:g}" for x in sig])
    ax.set_xlabel(r"noise $\sigma$")
    ax.set_ylabel("$R^2$")
    ax.set_ylim(0.2, 0.9)
    ax.legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    save_publication_figure(fig, OUT / "fig_r16_noise_aware.pdf")


def fig_r18() -> None:
    d = pd.read_csv(RES / "r18_alarm_timing_bins.csv")
    g = d.groupby(["scenario", "model", "p_lo"])["frac_within_10pct"].mean()
    bins = sorted(d.p_lo.unique())
    labels = ["<0.4"] + [f"{lo:.1f}-{lo + 0.1:.1f}" for lo in bins[1:]]
    pos = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, sc, title in zip(axes, "BC", ["B: amplitude damping", "C: dephasing"]):
        for m, style in [("physics_only", "o-"), ("stretched_exp", "v-"), ("lstm_only", "s-"),
                         ("physics_lstm", "D-"), ("transformer", "^-")]:
            ax.plot(pos, [g[(sc, m, b)] for b in bins], style, ms=3, label=m)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set_xlabel(r"elapsed fraction $t_\mathrm{obs}/T_2$")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("trajectories within 10%")
    axes[1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    save_publication_figure(fig, OUT / "fig_r18_timing.pdf")


def fig_r21() -> None:
    d = pd.read_csv(RES / "r21_stochastic_gamma_ar1.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    noise = d[d.test == "noise"]
    styles = {"lstm_only": "s-", "physics_lstm": "D--", "physics_lstm_aug": "D-",
              "transformer": "^-", "physics_lstm_sto": "D:"}
    labels = {"lstm_only": "lstm_only", "physics_lstm": "physics_lstm, clean",
              "physics_lstm_aug": "physics_lstm, noise-aware",
              "transformer": "transformer", "physics_lstm_sto": "physics_lstm, stochastic-$\\gamma$"}
    colors = {"lstm_only": "C0", "physics_lstm": "C1", "physics_lstm_aug": "C2",
              "transformer": "C3", "physics_lstm_sto": "C4"}
    phis = [0.0, 0.5, 0.9]
    for arm in ["lstm_only", "physics_lstm", "physics_lstm_aug", "transformer"]:
        g = noise[(noise.arm == arm) & (noise.sigma == 0.05)].groupby("phi")["r2"].mean()
        a1.plot(range(3), [g[f] for f in phis], styles[arm], ms=3, label=labels[arm],
                color=colors[arm])
    a1.set_xticks(range(3))
    a1.set_xticklabels([f"{f:g}" for f in phis])
    a1.set_xlabel(r"noise correlation $\varphi$ ($\sigma = 0.05$)")
    a1.set_ylabel("$R^2$")
    a1.set_title("(a) AR(1) measurement noise", fontsize=8)
    a1.legend(fontsize=5.5, loc="upper right")
    gam = d[d.test == "gamma"]
    for arm in ["lstm_only", "physics_lstm", "physics_lstm_sto", "transformer"]:
        g = gam[gam.arm == arm].groupby(["s", "tau"])["r2"].mean()
        for tau, ls, lab in [(0.5, "-", labels[arm]), (2.0, "--", None)]:
            a2.plot(range(3), [g[(0.0, 0.5)], g[(0.3, tau)], g[(0.6, tau)]],
                    styles[arm][0] + ls, ms=3, label=lab, color=colors[arm])
    a2.set_xticks(range(3))
    a2.set_xticklabels(["0", "0.3", "0.6"])
    a2.set_xlabel(r"fluctuation strength $s$ (solid $\tau = 0.5$, dashed $\tau = 2$)")
    a2.set_title(r"(b) stochastic $\gamma(t)$", fontsize=8)
    a2.legend(fontsize=5.5, loc="lower left")
    a1.set_ylim(0.2, 1.05)
    fig.tight_layout()
    save_publication_figure(fig, OUT / "fig_r21_correlated_noise.pdf")


if __name__ == "__main__":
    fig_r13()
    fig_r15()
    fig_r16()
    fig_r18()
    fig_r21()
