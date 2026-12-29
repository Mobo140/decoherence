"""Shared, original Matplotlib styling for the papers and report.

Follows the typography/spacing recommendations of scientific-figure-making.
It changes presentation only; data aggregation and uncertainty stay in callers.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
import numpy as np
from cycler import cycler

MODEL_COLOURS = {
    "physics_only": "#767676", "stretched_exp": "#B08223",
    "lstm_only": "#42949E", "physics_feature": "#9A4D8E",
    "physics_lstm": "#0F4D92", "transformer": "#B64342",
}

PALETTE = ("#0F4D92", "#B64342", "#42949E", "#9A4D8E", "#767676", "#B08223")
LABELS = {
    "physics_only": "Slope estimate", "stretched_exp": "Stretched exponential",
    "lstm_only": "BiLSTM", "physics_feature": "BiLSTM + slope",
    "physics_lstm": "Residual BiLSTM", "transformer": "Transformer",
    "physics_lstm, clean training": "Residual: clean",
    "physics_lstm, noise-aware": "Residual: noisy",
    "transformer, clean training": "Transformer: clean",
    "transformer, noise-aware": "Transformer: noisy",
    "lstm_only, noise-aware": "BiLSTM: noisy",
    "physics_lstm, clean": "Residual: clean",
    "physics_lstm, stochastic-$\\gamma$": "Residual: random rate",
}


def _model_colour(label):
    for prefix, colour in MODEL_COLOURS.items():
        if label.startswith(prefix):
            return colour
    return None


def apply_publication_style(font_size=9):
    """Set portable fonts, print-friendly colours and vector text export."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": font_size,
        "axes.titlesize": font_size + 1, "axes.labelsize": font_size,
        "axes.prop_cycle": cycler(color=PALETTE),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.0, "legend.frameon": False,
        "axes.axisbelow": True, "lines.solid_capstyle": "round",
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
    })


def save_publication_figure(fig, path: Path):
    """Separate legends from data, keep labels readable and reveal clipped lines."""
    handles, labels = [], []
    for ax in fig.axes:
        found, names = ax.get_legend_handles_labels()
        for handle, name in zip(found, names):
            colour = _model_colour(name)
            if colour is not None:
                if isinstance(handle, BarContainer):
                    for bar in handle.patches:
                        bar.set_facecolor(colour)
                elif hasattr(handle, "set_color"):
                    handle.set_color(colour)
            name = LABELS.get(name, name)
            if name not in labels:
                handles.append(handle)
                labels.append(name)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.tick_params(labelsize=8.5, direction="out")
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.title.set_fontsize(10)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for tick in ax.get_xticklabels():
            tick.set_text(LABELS.get(tick.get_text(), tick.get_text()))
        # Numeric tick locations are left untouched; replace only explicit labels.
        ticks = ax.get_xticks()
        names = [LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()]
        if any(name in LABELS.values() for name in names):
            ax.set_xticks(ticks, names, fontsize=8.5)
        for line in ax.lines:
            line.set_linewidth(max(1.3, line.get_linewidth()))
            if line.get_marker() not in (None, "None", "", " "):
                line.set_markersize(max(4, line.get_markersize()))
        for patch in ax.patches:
            if hasattr(patch, "get_height"):
                patch.set_edgecolor("0.25")
                patch.set_linewidth(.6)
        bars = [p for c in ax.containers if isinstance(c, BarContainer) for p in c.patches]
        if bars:
            low, high = ax.get_ylim()
            ax.set_ylim(min(0, low, min(p.get_y() + p.get_height() for p in bars)), high)
        # Several old R2 figures hid negative points below fixed y limits.
        # Include every plotted finite value; preserve logarithmic axes.
        if ax.get_yscale() == "linear":
            values = [np.asarray(line.get_ydata(), dtype=float).ravel() for line in ax.lines]
            if values:
                y = np.concatenate(values)
                y = y[np.isfinite(y)]
                if y.size:
                    lower, upper = ax.get_ylim()
                    span = max(float(np.ptp(y)), .1)
                    ax.set_ylim(min(lower, float(y.min()) - .05 * span),
                                max(upper, float(y.max()) + .05 * span))
        horizontal_errors = any(getattr(c, "has_xerr", False) for c in ax.containers)
        ax.grid(axis="x" if horizontal_errors else "y", alpha=.15, linewidth=.6)
    width, height = fig.get_size_inches()
    columns = min(3 if width > 5 else 2, max(1, len(labels)))
    if width < 5 and labels and max(map(len, labels)) > 24:
        columns = 1
    rows = math.ceil(len(labels) / columns) if labels else 0
    extra = .25 * rows + .15 if rows else 0
    fig.set_size_inches(width, height + extra)
    top = 1 - extra / (height + extra)
    fig.tight_layout(pad=1.3, rect=(0, 0, 1, top))
    if labels:
        fig.legend(handles, labels, loc="upper center", ncol=columns,
                   fontsize=8.5, bbox_to_anchor=(.5, .99), columnspacing=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
