"""Rebuild the active paper figures with shared styling and unchanged data."""
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.publication import apply_publication_style, save_publication_figure


def main():
    root = Path(__file__).resolve().parents[1]
    for paper in ("paper_1", "paper_2"):
        runpy.run_path(str(root / "paper" / paper / "figures" / "replicated_figures.py"),
                       run_name="__main__")
    apply_publication_style()
    data = np.genfromtxt(root / "paper/description_ru_data/physics_validation.dat", names=True)
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.plot([0, 21], [0, 21], "--", color="0.5", label="Exact agreement")
    ax.scatter(data["true"], data["pred"], s=14, color="#0F4D92", alpha=.7)
    ax.set(xlabel="True $T_2$", ylabel="Slope estimate of $T_2$", xlim=(0, 21), ylim=(0, 21))
    save_publication_figure(fig, root / "paper/paper_1/figures/fig_physics_validation.pdf")


if __name__ == "__main__":
    main()
