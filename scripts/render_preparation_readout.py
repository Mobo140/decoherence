"""Render H: depolarized-pure readout MAE with seed/J/k bootstrap intervals.

Intervals are per-method 95% case bootstrap intervals, not paired-difference
intervals. Each method uses the same fixed seed and matched stratum ordering;
whole underlying states are resampled within each seed/J/k stratum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from src.visualization.publication import PALETTE, apply_publication_style
from scripts.render_output_paths import require_temporary_or_paper

BUDGETS = (6300, 63000)
LEVELS = (0., .1, .3)
METHODS = ('three_pure', 'four', 'seven', 'nine')
MARKERS = ('o', 's', '^', 'D')
COLORS = (PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4])
INTERVAL_SEED = 152819
TEXT = {
    'en': {'title': ('A  6,300 shots', 'B  63,000 shots'), 'axis': 'MAE (95% bootstrap CI)',
           'rows': 'Depolarization ε · method',
           'methods': ('3: purity assumed', '4: estimate ε', '7: linear FGLS', '9: FGLS')},
    'ru': {'title': ('A  6 300 измерений', 'B  63 000 измерений'), 'axis': 'MAE (95 % ДИ бутстрепа)',
           'rows': 'Деполяризация ε · метод',
           'methods': ('3: чистое состояние', '4: оценка ε', '7: линейный FGLS', '9: FGLS')},
}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path):
    return json.loads(path.read_text())


def _interval(strata, seed, draws):
    if not strata or any(not len(x) or not np.isfinite(x).all() for x in strata):
        raise ValueError('invalid whole-state bootstrap stratum')
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for x in strata:
        indices = rng.integers(0, len(x), (draws, len(x)))
        boot += np.mean(x[indices], axis=1)
    return float(np.mean([x.mean() for x in strata])), np.quantile(boot/len(strata), [.025, .975])


def analyze(folder, draws=5000):
    """Authenticate inputs and recompute pooled means and new marginal CIs."""
    folder = Path(folder)
    manifest, summary = _json(folder/'manifest.json'), _json(folder/'summary.json')
    if (manifest['phase'] != 'final' or manifest['budgets'] != list(BUDGETS)
            or not np.array_equal(manifest['levels'], LEVELS)):
        raise ValueError('unexpected final study design')
    if _hash(folder/'summary.json') != manifest['summary_sha256']:
        raise ValueError('summary hash mismatch')
    hashes = manifest['raw_sha256']
    names = [f'seed_{seed}.npz' for seed in manifest['seeds']]
    if set(hashes) != {'control.npz', *names}:
        raise ValueError('incomplete raw archive inventory')
    for name, expected in hashes.items():
        if Path(name).name != name or _hash(folder/name) != expected:
            raise ValueError(f'raw hash mismatch: {name}')
    cohorts = []
    for name in names:
        with np.load(folder/name, allow_pickle=False) as archive:
            cohorts.append({key: archive[key] for key in archive.files
                            if key in ('strata', 'truth') or key.startswith('prediction_b')})
    result = {'bootstrap_seed': INTERVAL_SEED, 'resamples': draws,
              'interval_type': 'per-method whole-state 95% percentile bootstrap, equally weighted by seed/J/k',
              'budgets': {}}
    for budget in BUDGETS:
        result['budgets'][str(budget)] = {}
        for level_index, e in enumerate(LEVELS):
            record = {}
            for method in METHODS:
                strata = []
                for data in cohorts:
                    groups = data['strata']
                    for j in range(len(manifest['J'])):
                        for k in range(len(manifest['k'])):
                            mask = (groups[:, 0] == j) & (groups[:, 1] == k)
                            truth = data['truth'][mask, level_index]
                            forecast = data[f'prediction_b{budget}_{method}'][mask, level_index]
                            if len(truth) != manifest['n_per_stratum']:
                                raise ValueError('incomplete J/k stratum')
                            strata.append(abs(forecast-truth))
                point, ci = _interval(strata, INTERVAL_SEED, draws)
                stored = summary['budgets'][str(budget)]['levels'][str(e)]['methods'][method]
                n = sum(map(len, strata))
                if stored['n'] != n or not np.isclose(point, stored['mae'], atol=1e-8, rtol=0):
                    raise ValueError('pooled MAE disagrees with saved summary')
                record[method] = {'estimate': point, 'interval_95': ci.tolist(), 'n': n}
            result['budgets'][str(budget)][str(e)] = record
    return result


def _format(value, language):
    text = f'{value:.3f}'
    return text.replace('.', ',') if language == 'ru' else text


def plot(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(17/2.54, 4.8), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .13))
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    legend_ax = fig.add_subplot(grid[1, :]); legend_ax.axis('off')
    max_value = max(data['budgets'][str(b)][str(e)][m]['interval_95'][1]
                    for b in BUDGETS for e in LEVELS for m in METHODS)
    for ax, budget, title in zip(axes, BUDGETS, text['title']):
        ax.set_title(title, loc='left')
        y = 0.; ticks = []; labels = []
        for e in LEVELS:
            for i, method in enumerate(METHODS):
                row = data['budgets'][str(budget)][str(e)][method]
                point, ci = row['estimate'], row['interval_95']
                ax.plot(ci, [y, y], color=COLORS[i], lw=1.1, marker='|', ms=5)
                ax.plot(point, y, marker=MARKERS[i], color=COLORS[i], ms=3.5, ls='none')
                ax.annotate(_format(point, language), (ci[1], y), xytext=(3, 0),
                            textcoords='offset points', ha='left', va='center', fontsize=8.5)
                ticks.append(y); labels.append(f'{int(e*100)}% · {(3, 4, 7, 9)[i]}')
                y += 1
            y += .55
        ax.set_yticks(ticks, labels, fontsize=8.5)
        ax.set_ylim(y-.05, -.6)
        ax.set_xlim(0, max_value*1.25)
        ax.set_xlabel(text['axis'])
        if language == 'ru':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',')))
    axes[0].set_ylabel(text['rows'])
    handles = [Line2D([0], [0], color=COLORS[i], marker=MARKERS[i], lw=0, ms=4,
                      label=text['methods'][i]) for i in range(4)]
    legend_ax.legend(handles=handles, loc='center', ncol=2, fontsize=8.5)
    fig.savefig(out/f'dimer_preparation_readout_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'dimer_preparation_readout_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(folder, out, preview=False):
    out = Path(out)
    require_temporary_or_paper(out, preview=preview)
    data = analyze(folder)
    out.mkdir(parents=True, exist_ok=False)
    (out/'dimer_preparation_readout_intervals.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'pdf.fonttype': 42})
    for language in ('en', 'ru'):
        plot(data, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/dimer_readout_20261215/preparation_readout_final'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, args.out, args.preview)


if __name__ == '__main__':
    main()
