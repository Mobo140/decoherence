"""Plot validation learning curves and test error diagnostics from a frozen run."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from src.visualization.publication import apply_publication_style, save_publication_figure


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    data = json.loads((args.root / "results.json").read_text())
    apply_publication_style(11)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    sizes = data["sizes"]
    for policy, label in (("capped", "Training-maximum cap"), ("uncapped", "No upper cap")):
        for ax, split in zip(axes[:2], ("validation", "test")):
            values = [np.array([r["mae"] for r in data[split]
                                if r["train_trajectories"] == n and r["policy"] == policy])
                      for n in sizes]
            ax.errorbar(sizes, [x.mean() for x in values],
                        yerr=[x.std(ddof=1) for x in values], marker="o", label=label)
            ax.set(xlabel="Training trajectories", ylabel="MAE (simulation time)",
                   title=f"{split.capitalize()}: mean and SD across seeds")
            ax.grid(alpha=0.25)
    n, policy = data["selected"].split("_", 1)
    bins = [r["by_true_time_quartile"] for r in data["test"]
            if r["train_trajectories"] == int(n) and r["policy"] == policy]
    for i, b in enumerate(bins):
        axes[2].plot([x["bin"] + 1 for x in b], [x["bias"] for x in b],
                     marker="o", label=f"Repeat {i + 1}")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set(xlabel="True-time quartile (within each test split)",
                ylabel="Mean predicted minus true time",
                title="Selected model: signed test error", xticks=[1, 2, 3, 4])
    axes[2].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    save_publication_figure(fig, args.root / "learning_curve.pdf")


if __name__ == "__main__":
    main()
