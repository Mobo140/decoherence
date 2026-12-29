#!/usr/bin/env python3
"""Draw the individual and shared-calibration comparisons from final archives.

The summaries are checked against the hashed arrays, including their paired
bootstrap intervals. Output is reserved in a new directory; inputs are read only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from scripts.render_output_paths import require_external_temporary
from scripts.verify_joint_budget import archive, file_in, require, sha, summary_check
from scripts.verify_shared_budget import verify_summary
from src.visualization.publication import PALETTE, apply_publication_style

JOINT_SEEDS = (153111, 153112, 153113)
SHARED_SEEDS = (153211, 153212, 153213)


def load_final(root, seeds, *, shared):
    root = Path(root)
    manifest = json.loads(file_in(root, 'manifest.json').read_text())
    require(manifest['phase'] == 'final', 'expected final data')
    require(tuple(manifest['seeds']) == seeds, 'unexpected seeds')
    if shared:
        require(manifest['budget_per_target'] == 63000 and manifest['budget_per_block'] == 252000
                and manifest['members_per_block'] == 4, 'wrong shared budget')
        require(manifest['scenario_order'] == ['stable', 'drift']
                and manifest['method_order'] == ['L', 'P', 'S'], 'wrong shared design')
    else:
        require(manifest['budgets'] == [6300, 63000], 'wrong joint budgets')
    expected = {f'seed_{seed}.npz' for seed in seeds}
    require(set(manifest['raw_sha256']) == expected, 'wrong archive list')
    summary_path = file_in(root, 'summary.json')
    require(sha(summary_path) == manifest['summary_sha256'], 'summary hash mismatch')
    rows = {seed: archive(root, f'seed_{seed}.npz', manifest['raw_sha256'][f'seed_{seed}.npz'])
            for seed in seeds}
    summary = json.loads(summary_path.read_text())
    if shared:
        verify_summary(rows, summary)
    else:
        summary_check(rows, summary, 'final')
    return summary


def prepare(joint, shared):
    first = load_final(joint, JOINT_SEEDS, shared=False)
    second = load_final(shared, SHARED_SEEDS, shared=True)
    contrasts = first['budgets']['63000']['contrasts']
    a = [contrasts[x] for x in ('known_reduced7_minus_full7',
                                 'paid7_minus_known_reduced7', 'paid7_minus_full7')]
    b = [second['contrasts'][scenario][method]
         for scenario in ('stable', 'drift') for method in ('P_minus_L', 'S_minus_L')]
    return a, b


def number(x, language):
    value = f'{x:+.3f}'.replace('-', '−')
    return value.replace('.', ',') if language == 'ru' else value


def plot(data, language, out, preview=False):
    a, b = data
    labels = {
        'en': (['Fewer copies', 'Estimated $J,k$', 'Combined'],
               ['Stable $k$ · 40%', 'Stable $k$ · 25%', 'Drifting $k$ · 40%', 'Drifting $k$ · 25%'],
               'A   Individual calibration', 'B   Pooled − separate calibration',
               r'$\Delta$MAE (95% confidence interval)'),
        'ru': (['Меньше целевых пар', 'Оценка $J,k$', 'Суммарно'],
               ['Постоянный $k$ · 40\u202f%', 'Постоянный $k$ · 25\u202f%',
                'Дрейф $k$ · 40\u202f%', 'Дрейф $k$ · 25\u202f%'],
               'A   Индивидуальная калибровка', 'B   Общая − раздельная калибровка',
               r'$\Delta$MAE (95% ДИ)'),
    }
    left_labels, right_labels, title_a, title_b, xlabel = labels[language]
    fig, axes = plt.subplots(2, 1, figsize=(17/2.54, 10.4/2.54),
                             gridspec_kw={'height_ratios': [3, 4]})
    fig.subplots_adjust(left=.25, right=.875, top=.93, bottom=.13, hspace=.61)
    for ax, records, row_labels, title in zip(axes, (a, b), (left_labels, right_labels), (title_a, title_b)):
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold', pad=9)
        ax.axvline(0, color='0.5', linewidth=.8, linestyle=':')
        lows, highs = [0.], [0.]
        for i, record in enumerate(records):
            estimate = float(record['estimate'])
            lo, hi = map(float, record['ci95'])
            require(np.isfinite([estimate, lo, hi]).all() and lo <= hi, 'invalid confidence interval')
            color = PALETTE[i % 2] if ax is axes[1] else PALETTE[i]
            ax.plot([lo, hi], [i, i], color=color, lw=1.3, marker='|', markersize=6)
            ax.plot(estimate, i, color=color, marker=(('o', 's', 'o', 's')[i] if ax is axes[1] else ('o', 's', 'D')[i]),
                    linestyle='none', markersize=4.5)
            ax.text(1.025, i, number(estimate, language), transform=ax.get_yaxis_transform(),
                    ha='left', va='center', fontsize=9, color=color, clip_on=False)
            lows.append(lo)
            highs.append(hi)
        span = max(max(highs)-min(lows), .05)
        ax.set_xlim(min(lows)-.08*span, max(highs)+.08*span)
        ax.set_yticks(range(len(records)), row_labels)
        ax.set_ylim(len(records)-.45, -.55)
        ax.tick_params(axis='both', labelsize=8.5)
        ax.tick_params(axis='y', length=0, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if language == 'ru':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'.replace('-', '−').replace('.', ',')))
        ax.set_xlabel(xlabel, fontsize=9, labelpad=5)
    fig.savefig(out/f'dimer_joint_budget_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'dimer_joint_budget_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(joint, shared, out, preview=False):
    out = Path(out)
    if preview:
        require_external_temporary(out)
    require(not out.exists() and not out.is_symlink(), 'output directory must be new')
    data = prepare(joint, shared)
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    for language in ('en', 'ru'):
        plot(data, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint', required=True, type=Path)
    parser.add_argument('--shared', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.joint, args.shared, args.out, args.preview)


if __name__ == '__main__':
    main()
