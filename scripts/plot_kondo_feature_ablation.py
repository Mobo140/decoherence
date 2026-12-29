"""Original plotting code for the predeclared Kondo feature comparison.

Reads frozen results only. Points expose all three repetitions; uncertainty
between repetitions is kept distinct from paired trajectory-bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.visualization.publication import apply_publication_style


def plot(result_path: Path, output: Path):
    result = json.loads(result_path.read_text())
    variants = ("raw", "differences", "statistics")
    labels = ("Исходные\nсредние", "+ разности", "+ оконные\nстатистики")
    colours = ("#0F4D92", "#B64342", "#42949E")
    seeds = result["protocol"]["development_seeds"]
    apply_publication_style(11.5)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.0, "pdf.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.8),
                                     gridspec_kw={"width_ratios": [1, 1.3]})
    rows = result["test"]
    for seed in seeds:
        values = [next(r["mae"] for r in rows
                       if r["variant"] == v and r["seed"] == seed) for v in variants]
        left.plot(range(3), values, color="0.75", linewidth=0.8, zorder=1)
    for x, (v, colour) in enumerate(zip(variants, colours)):
        values = [r["mae"] for r in rows if r["variant"] == v]
        left.scatter(np.full(3, x), values, s=35, color=colour, zorder=3)
        mean = result["summary"][v]["mae"]
        left.errorbar(x + .13, mean["mean"], yerr=mean["std"],
                      fmt="D", markersize=5, color="black", capsize=4,
                      label="Среднее ± s" if x == 0 else None, zorder=4)
    left.set(xticks=range(3), xticklabels=labels, ylabel="MAE, ед. времени",
             ylim=(0, 27), title="A  Ошибка прогноза")
    left.legend(loc="lower right", fontsize=10)
    left.grid(axis="y", alpha=.18)
    right.axvline(0, color="0.45", linestyle="--", linewidth=1)
    tick_labels = []
    for group, (variant, colour) in enumerate(zip(variants[1:], colours[1:])):
        for repeat, seed in enumerate(seeds):
            row = next(r for r in rows if r["variant"] == variant and r["seed"] == seed)
            value = row["delta_mae"]
            lo, hi = row["delta_mae_ci"]
            y = group * 4 + repeat
            right.errorbar(value, y, xerr=[[value-lo], [hi-value]],
                           fmt="o", color=colour, capsize=4, markersize=5)
            tick_labels.append((y, f"{'Разности' if group == 0 else 'Статистики'}: {repeat+1}"))
    right.set(yticks=[x[0] for x in tick_labels],
              yticklabels=[x[1] for x in tick_labels],
              xlabel="Изменение MAE, ед. времени",
              title="B  Парное изменение MAE")
    right.invert_yaxis()
    right.grid(axis="x", alpha=.18)
    fig.subplots_adjust(left=.085, right=.98, bottom=.24, top=.86, wspace=.75)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        path = output.with_suffix("." + extension)
        fig.savefig(path, dpi=300, facecolor="white")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, default=Path(
        "experiments/results/kondo_feature_ablation_20261212/results.json"))
    parser.add_argument("--output", type=Path, default=Path(
        "experiments/results/kondo_feature_ablation_20261212/feature_comparison"))
    args = parser.parse_args()
    plot(args.results, args.output)


if __name__ == "__main__":
    main()
