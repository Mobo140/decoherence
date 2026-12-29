#!/usr/bin/env python3
"""Plot the prespecified R20/T20 comparison from verified final archives.

Input summaries and their paired bootstrap are reconstructed from archived
predictions. No physical fit is repeated.  Output must be a new directory in
an external temporary location; all output PDFs retain the full 155 mm width.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from scripts.render_output_paths import require_external_temporary
from scripts.verify_dimer_target_only import METHODS, SEEDS, verify_summary
from scripts.verify_joint_budget import archive, compare_tree, file_in, require, sha
from src.visualization.publication import PALETTE, apply_publication_style


def load_data(root):
    root = Path(root)
    manifest = json.loads(file_in(root, 'manifest.json').read_text())
    expected = {'phase': 'final', 'seeds': list(SEEDS['final']), 'n_per_stratum_seed': 48,
                'budget': 63000, 'methods': list(METHODS),
                'outcome_order': ['++', '+-', '-+', '--'],
                'design': {'R20': [3600, 3780, 34020], 'T20': [4127, 4873], 'T9': [7000],
                           'R160': [5400, 2520, 22680], 'Known': [9000]},
                'shots_time': {'R20': 682290, 'T20': 682220, 'T9': 42000,
                               'R160': 3630060, 'Known': 0},
                'delay_max': {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0},
                'boundary_tolerance': 1e-8, 'g': .1, 'theta': .2}
    for key, value in expected.items():
        compare_tree(value, manifest[key], 'manifest/'+key)
    names = {f'seed_{seed}.npz' for seed in SEEDS['final']}
    require(set(manifest['raw_sha256']) == names, 'archive list')
    summary_path = file_in(root, 'summary.json')
    require(sha(summary_path) == manifest['summary_sha256'], 'summary hash')
    rows, seen = {}, set()
    expected_strata = np.repeat(np.array([(j, k) for j in range(3) for k in range(3)]), 48, axis=0)
    for seed in SEEDS['final']:
        name = f'seed_{seed}.npz'
        data = archive(root, name, manifest['raw_sha256'][name])
        n = 432
        require(data['truth'].shape == (n,) and data['states'].shape == (n, 4, 4)
                and data['predictions'].shape == (n, 5)
                and all(data[key].shape == (n, 5) for key in ('J_hat', 'k_hat', 'fallback', 'converged')),
                'case count or shape')
        require(data['fallback'].dtype == data['converged'].dtype == np.bool_, 'invalid flags')
        require(np.array_equal(data['strata'], expected_strata)
                and np.array_equal(data['state_index'], np.tile(np.arange(48), 9)), 'case identities')
        for key in ('truth', 'predictions', 'J_hat', 'k_hat'):
            require(np.all(np.isfinite(data[key])), key+' nonfinite')
        require(np.all(data['truth'] > 0) and np.all(data['predictions'] > 0), 'nonpositive times')
        require(np.all(np.isfinite(data['states'])), 'nonfinite states')
        ids = [hashlib.sha256(np.ascontiguousarray(s).tobytes()).digest() for s in data['states']]
        require(len(set(ids)) == n and not seen.intersection(ids), 'repeated states')
        seen.update(ids)
        rows[seed] = data
    verify_summary(rows, json.loads(summary_path.read_text()))
    truth = np.concatenate([data['truth'] for data in rows.values()])
    predictions = np.concatenate([data['predictions'][:, :2] for data in rows.values()])
    require(len(truth) == 1296, 'expected 1296 paired trajectories')
    return np.abs(predictions-truth[:, None])


def tick_values(maximum):
    ticks = [x for x in (0, 1, 10, 100, 1000, 10000) if x <= maximum]
    if maximum < 10:
        ticks = [x for x in (0, .1, 1, 5) if x <= maximum]
    return ticks if len(ticks) >= 2 else [0, maximum]


def plot(errors, language, out, preview=False):
    errors = np.asarray(errors, dtype=float)
    require(errors.ndim == 2 and errors.shape[1] == 2 and len(errors) > 0
            and np.all(np.isfinite(errors)) and np.all(errors >= 0), 'invalid paired errors')
    labels = {
        'en': ('A   Error distribution', 'B   Paired errors',
               'Absolute error in time', 'Fraction of states',
               'With references', 'Target only',
               'With references', 'Target only'),
        'ru': ('A   Распределение ошибок', 'B   Парные ошибки',
               'Абсолютная ошибка времени', 'Доля состояний',
               'С эталонами', 'Без эталонов',
               'С эталонами', 'Без эталонов'),
    }
    title_a, title_b, xlabel, fraction, reference, target, xpair, ypair = labels[language]
    fig, (a, b) = plt.subplots(1, 2, figsize=(155/25.4, 3.15))
    fig.subplots_adjust(left=.10, right=.985, bottom=.22, top=.87, wspace=.43)
    maximum = max(float(errors.max()), 1e-3)
    bound = np.expm1(np.log1p(maximum)*1.045)
    ticks = tick_values(maximum)
    for ax in (a, b):
        ax.set_xscale('function', functions=(np.log1p, np.expm1))
        ax.set_xlim(0, bound)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',' if language == 'ru' else '.')))
        ax.tick_params(labelsize=8.5)
    a.set_title(title_a, loc='left', fontsize=9.5, fontweight='bold', pad=8)
    for i, label in enumerate((reference, target)):
        x = np.sort(errors[:, i])
        a.step(np.r_[0, x, bound], np.r_[0, np.arange(1, len(x)+1)/len(x), 1],
               where='post', color=PALETTE[i], ls=('-', '--')[i], lw=1.5, label=label)
    a.set_ylim(0, 1.02)
    a.set_yticks(np.linspace(0, 1, 6))
    if language == 'ru':
        a.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.1f}'.replace('.', ',')))
    a.set_xlabel(xlabel, fontsize=9)
    a.set_ylabel(fraction, fontsize=9)
    a.legend(loc='lower right', fontsize=8.5, handlelength=2.2, borderaxespad=.3)
    b.set_title(title_b, loc='left', fontsize=9.5, fontweight='bold', pad=8)
    b.set_yscale('function', functions=(np.log1p, np.expm1))
    b.set_ylim(0, bound)
    b.yaxis.set_major_locator(FixedLocator(ticks))
    b.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',' if language == 'ru' else '.')))
    b.plot([0, bound], [0, bound], color='0.35', lw=1, ls=':')
    b.scatter(errors[:, 0], errors[:, 1], s=6, color=PALETTE[0], alpha=.3,
              linewidths=0, rasterized=True)
    b.set_xlabel(xpair, fontsize=9)
    b.set_ylabel(ypair, fontsize=9)
    fig.savefig(out/f'dimer_target_only_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'dimer_target_only_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def descriptive_summary(errors):
    """Paired sign counts use exact comparisons, including exact ties."""
    errors = np.asarray(errors, dtype=float)
    require(errors.ndim == 2 and errors.shape[1] == 2 and len(errors) > 0
            and np.all(np.isfinite(errors)) and np.all(errors >= 0), 'invalid paired errors')
    difference = errors[:, 1]-errors[:, 0]
    return {'n': len(errors), 'R20_strictly_better': int(np.sum(difference > 0)),
            'T20_strictly_better': int(np.sum(difference < 0)), 'ties': int(np.sum(difference == 0)),
            'median_abs_error_R20': float(np.median(errors[:, 0])),
            'median_abs_error_T20': float(np.median(errors[:, 1])),
            'median_paired_difference_T20_minus_R20': float(np.median(difference))}

def render(source, out, preview=False):
    out = Path(out)
    require_external_temporary(out)
    require(not out.exists() and not out.is_symlink(), 'output directory must be new')
    errors = load_data(source)
    out.mkdir(parents=True, exist_ok=False)
    (out/'dimer_target_comparison.json').write_text(
        json.dumps(descriptive_summary(errors), indent=2, allow_nan=False)+'\n')
    apply_publication_style(font_size=9)
    for language in ('en', 'ru'):
        plot(errors, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.source, args.out, args.preview)


if __name__ == '__main__':
    main()
