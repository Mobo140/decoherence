"""Render frozen timing-cost results; no fitting or test selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.publication import PALETTE, apply_publication_style


def plot(source: Path, output: Path):
    data = json.loads(source.read_text())
    arms = ('huber', 'q50', 'q25', 'q10')
    labels = ('Huber', 'q = 0.50', 'q = 0.25', 'q = 0.10')
    apply_publication_style(10)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.2))
    for i, arm in enumerate(arms):
        rows = [r for r in data['test'] if r['arm'] == arm]
        points = [r['weighted_cost'] for r in rows]
        a.scatter(np.full(len(points), i)-.07, points, color=PALETTE[i], s=22)
        avg = data['summary'][arm]['weighted_cost']
        a.errorbar(i+.08, avg['mean'], yerr=avg['std'], fmt='D', color='black',
                   markersize=4, capsize=3)
    a.set(xticks=range(4), xticklabels=labels, ylabel='Стоимость ошибки, ед. времени',
          title='A  Штраф за завышение 3:1', ylim=(0, None))
    over = [data['summary'][arm]['mean_over']['mean'] for arm in arms]
    under = [data['summary'][arm]['mean_under']['mean'] for arm in arms]
    b.bar(range(4), under, color=PALETTE[0], label='Занижение', edgecolor='white')
    b.bar(range(4), over, bottom=under, color=PALETTE[1], label='Завышение', edgecolor='white')
    b.set(xticks=range(4), xticklabels=labels, ylabel='MAE, ед. времени',
          title='B  Состав абсолютной ошибки')
    b.legend(loc='upper left', bbox_to_anchor=(0, 1.02), fontsize=8)
    for ax in (a, b):
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=8, rotation=20)
    fig.tight_layout(w_pad=2.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(output.with_suffix('.'+extension), dpi=300, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('root', type=Path)
    args=parser.parse_args()
    plot(args.root/'results.json', args.root/'loss_comparison')


if __name__ == '__main__':
    main()
