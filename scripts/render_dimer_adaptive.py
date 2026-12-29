"""Render bilingual two-stage adaptive dimer readout figures.

The allocation bars are statewise 10–90 percentiles, not confidence intervals.
The paired MAE contrasts bootstrap complete states within each seed/J/k cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from src.visualization.publication import PALETTE, apply_publication_style
from scripts.render_output_paths import require_external_temporary

WIDTH = 17/2.54
CELLS = ('XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV')
COLORS = (PALETTE[0], PALETTE[1], PALETTE[2])
MARKERS = ('o', 's', '^')
TEXT = {
    'en': {'alloc_title': 'A  Seven settings',
           'alloc_xlabel': 'Share of 63,000 shots (%)', 'adaptive': 'Adaptive median',
           'span': 'Adaptive median, state P10–P90', 'prior': 'Fixed-plan median', 'uniform': 'Equal shares',
           'effect_title': 'B  Adaptive − fixed', 'effect_xlabel': 'Paired MAE difference (95% CI)',
           'pooled': 'Pooled', 'cohort': r'$J$', 'legend': r'$k$'},
    'ru': {'alloc_title': 'A  Распределение измерений',
           'alloc_xlabel': 'Доля от 63 000 измерений (%)', 'adaptive': 'Медиана адаптивного',
           'span': 'По данным, медиана и P10–P90', 'prior': 'Фиксированный план, медиана', 'uniform': 'Равные доли',
           'effect_title': 'B  Эффект адаптации', 'effect_xlabel': 'Разность MAE (95 % ДИ)',
           'pooled': 'Общая оценка', 'cohort': r'$J$', 'legend': r'$k$'},
}


def _json(path):
    return json.loads(path.read_text())


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def paired_interval(strata, *, seed, draws=5000):
    """Return equal-stratum estimate and paired whole-state percentile interval."""
    if not strata or any(np.asarray(x).ndim != 1 or len(x) == 0 or not np.isfinite(x).all() for x in strata):
        raise ValueError('empty or invalid paired stratum')
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for x in strata:
        x = np.asarray(x)
        indexes = rng.integers(0, len(x), (draws, len(x)))
        boot += np.mean(x[indexes], axis=1)
    return float(np.mean([np.mean(x) for x in strata])), np.quantile(boot/len(strata), [.025, .975])


def prepare(folder: Path, phase: str):
    """Validate and summarize the specified pilot or final acquisition."""
    manifest, summary = _json(folder/'manifest.json'), _json(folder/'summary.json')
    if (manifest['phase'] != phase or 63000 not in manifest['budgets']
            or manifest['bootstrap_seed'] != 152719 or manifest['bootstrap_resamples'] != 5000):
        raise ValueError('unexpected phase, budget or bootstrap protocol')
    seeds = manifest['seeds']
    js, ks = manifest['J'], manifest['k']
    if len(js) != 3 or len(ks) != 3:
        raise ValueError('expected three J and k values')
    policies = manifest['policies']
    adaptive, prior = policies.index('adaptive'), policies.index('prior')
    datasets = [_load(folder/f'seed_{seed}.npz') for seed in seeds]
    if not datasets:
        raise ValueError('no adaptive cohorts')
    allocations, fixed = [], []
    grouped = [[[] for _ in ks] for _ in js]
    all_strata = []
    for data in datasets:
        truth, strata = data['truth'], data['strata']
        plans = data['plans_seven_b63000']
        prediction = data['prediction_seven_b63000']
        n = len(truth)
        if (strata.shape != (n, 2) or plans.shape != (n, len(policies), 7)
                or prediction.shape != (n, len(policies))
                or not np.isfinite(truth).all() or not np.isfinite(prediction).all()
                or not np.isfinite(plans).all() or np.any(plans < 0)
                or not np.all(plans.sum(axis=-1) == 63000)):
            raise ValueError('invalid shot plans or paired forecasts')
        allocations.append(plans[:, adaptive, :]/63000.)
        fixed.append(plans[:, prior, :]/63000.)
        delta = np.abs(prediction[:, adaptive]-truth)-np.abs(prediction[:, prior]-truth)
        for j in range(len(js)):
            for k in range(len(ks)):
                group = delta[(strata[:, 0] == j) & (strata[:, 1] == k)]
                if len(group) != manifest['n_per_stratum']:
                    raise ValueError('missing or incomplete paired state stratum')
                grouped[j][k].append(group)
                all_strata.append(group)
    allocations, fixed = np.concatenate(allocations), np.concatenate(fixed)
    spread = np.quantile(allocations, [.1, .5, .9], axis=0)
    prior_median = np.median(fixed, axis=0)
    pooled = paired_interval(all_strata, seed=152719)
    record = summary['63000']['contrasts']['seven_adaptive_minus_seven_prior']
    if (not np.isclose(pooled[0], record['estimate'], rtol=0, atol=1e-8)
            or not np.allclose(pooled[1], record['percentile_95'], rtol=0, atol=1e-8)):
        raise ValueError('pooled paired effect disagrees with runner summary')
    per_group = [[paired_interval(grouped[j][k], seed=np.random.SeedSequence(152719, spawn_key=(j, k)))
                  for k in range(len(ks))] for j in range(len(js))]
    return {'J': js, 'k': ks, 'spread': spread, 'prior_median': prior_median,
            'per_group': per_group, 'pooled': pooled, 'n': len(allocations)}


def _num(value, lang):
    value = f'{value:g}'
    return value.replace('.', ',') if lang == 'ru' else value


def plot(data, language, out: Path, preview=False):
    text = TEXT[language]
    fig = plt.figure(figsize=(WIDTH, 3.8), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .28), width_ratios=(1, 1.1))
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    left_legend, right_legend = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    left_legend.axis('off'); right_legend.axis('off')
    left.set_title(text['alloc_title'], loc='left')
    for i, cell in enumerate(CELLS):
        lo, median, hi = 100*data['spread'][:, i]
        left.plot([lo, hi], [i, i], color=COLORS[0], lw=1.6)
        left.plot(median, i, marker='o', color=COLORS[0], ms=3.5)
        left.plot(100*data['prior_median'][i], i, marker='D', mfc='white',
                  mec=COLORS[1], color=COLORS[1], ms=4.5, linestyle='none')
    left.axvline(100/7, color='0.45', ls='--', lw=1)
    left.set_yticks(range(7), CELLS)
    left.set_ylim(6.6, -.6)
    left.set_xlabel(text['alloc_xlabel'])
    left.set_xlim(left=0)
    handles = [Line2D([0], [0], color=COLORS[0], lw=1.6, marker='o', ms=3.5, label=text['span']),
               Line2D([0], [0], marker='D', color=COLORS[1], mfc='white', lw=0, ms=4.5, label=text['prior']),
               Line2D([0], [0], color='0.45', ls='--', lw=1, label=text['uniform'])]
    left_legend.legend(handles=handles, loc='center left', fontsize=8.5, handlelength=2)
    right.set_title(text['effect_title'], loc='left')
    offsets = (-.19, 0., .19)
    for j in range(3):
        for k in range(3):
            estimate, ci = data['per_group'][j][k]
            y = j+offsets[k]
            right.plot(ci, [y, y], color=COLORS[k], lw=1, marker='|', ms=5)
            right.plot(estimate, y, marker=MARKERS[k], color=COLORS[k], ms=4, linestyle='none')
    estimate, ci = data['pooled']
    right.plot(ci, [3.3, 3.3], color='black', lw=1.4, marker='|', ms=5)
    right.plot(estimate, 3.3, marker='D', color='black', ms=4.5, linestyle='none')
    right.axvline(0, color='0.45', ls=':', lw=1)
    right.set_yticks([0, 1, 2, 3.3], [f'J = {_num(j, language)}' for j in data['J']]+[text['pooled']])
    right.set_ylim(3.8, -.5)
    right.set_xlabel(text['effect_xlabel'])
    k_handles = [Line2D([0], [0], marker=MARKERS[i], color=COLORS[i], lw=0, ms=4,
                        label=f'{text["legend"]} = {_num(k, language)}') for i, k in enumerate(data['k'])]
    right_legend.legend(handles=k_handles, loc='center left', fontsize=8.5, ncol=1)
    if language == 'ru':
        for ax in (left, right):
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _num(value, language)))
    fig.savefig(out/f'dimer_adaptive_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'dimer_adaptive_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(root: Path, phase: str, out: Path, preview=False):
    if phase not in ('pilot', 'final'):
        raise ValueError('phase must be pilot or final')
    root, out = Path(root), Path(out)
    if preview:
        require_external_temporary(out)
    data = prepare(root/('adaptive_pilot' if phase == 'pilot' else 'adaptive'), phase)
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'legend.fontsize': 8.5, 'pdf.fonttype': 42})
    for language in ('en', 'ru'):
        plot(data, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/dimer_readout_20261215'))
    parser.add_argument('--phase', choices=('pilot', 'final'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, args.phase, args.out, args.preview)


if __name__ == '__main__':
    main()
