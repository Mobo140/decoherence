"""Render the authenticated, matched dimer-assumption sensitivity results."""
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
from scripts.render_output_paths import require_external_temporary

ARMS = ('nominal', 'impure', 'dephasing')
TEXT = {
    'en': {'arms': ('Nominal', r'10% $I/4$', r'Added $F_z$ dephasing'),
           'a': 'A  Mean absolute error', 'b': 'B  Fit − Transformer',
           'mae': 'MAE', 'difference': 'Paired MAE difference (95% CI)',
           'fit': 'Pure-state fit', 'transformer': 'Transformer (mean loss)', 'slope': 'Log slope'},
    'ru': {'arms': ('Исходное', r'10% $I/4$', r'Дефазировка $F_z$'),
           'a': 'A  Средняя абсолютная ошибка', 'b': 'B  Подгонка − Transformer',
           'mae': 'MAE', 'difference': 'Парная разность MAE (95 % ДИ)',
           'fit': 'Подгонка чистого состояния', 'transformer': 'Transformer (средняя ошибка)', 'slope': 'Логарифмический наклон'},
}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap(strata, seed, draws):
    if not strata or any(len(x) == 0 or not np.isfinite(x).all() for x in strata):
        raise ValueError('empty or invalid paired cohort')
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for x in strata:
        indices = rng.integers(0, len(x), (draws, len(x)))
        boot += np.mean(x[indices], axis=1)
    return float(np.mean([x.mean() for x in strata])), np.quantile(boot/len(strata), [.025, .975])


def prepare(folder):
    """Verify raw SHA-256 and recompute matched-case MAEs and intervals."""
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    if manifest['arms'] != list(ARMS) or manifest['bootstrap_resamples'] != 5000:
        raise ValueError('unexpected condition or resampling schema')
    losses = []
    for seed in manifest['seeds']:
        name = f'seed_{seed}.npz'
        if name not in manifest['raw_sha256'] or _hash(folder/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'raw hash mismatch: {name}')
        with np.load(folder/name, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ('continuous', 'continuous_defined', 'continuous_censored',
                                                  'window_fit', 'large3200', 'physics_large')}
        mask = np.all(data['continuous_defined'] & ~data['continuous_censored'] &
                      np.isfinite(data['continuous']), axis=1)
        truth = data['continuous'][mask]
        if not len(truth) or data['large3200'].shape != (len(mask), 3, 3):
            raise ValueError('invalid cohort or Transformer shape')
        fit = np.abs(data['window_fit'][mask]-truth)
        slope = np.abs(data['physics_large'][mask]-truth)
        transformer = np.abs(data['large3200'][mask]-truth[..., None]).mean(axis=-1)
        if not all(np.isfinite(x).all() for x in (fit, slope, transformer)):
            raise ValueError('nonfinite paired predictions')
        losses.append((fit, transformer, slope))
    means = np.mean([[np.mean(part, axis=0) for part in cohort] for cohort in losses], axis=0)
    intervals = []
    for i, arm in enumerate(ARMS):
        expected = summary['aggregate']['arms'][arm]
        for method, name in enumerate(('window_fit', 'large3200_mean_individual', 'physics_large')):
            if not np.isclose(means[method, i], expected[name]['mae'], atol=1e-8, rtol=0):
                raise ValueError('MAE disagrees with saved summary')
        result = _bootstrap([fit[:, i]-model[:, i] for fit, model, _ in losses],
                            manifest['bootstrap_seed'], manifest['bootstrap_resamples'])
        saved = summary['within_arm_fit_contrasts'][arm]['mean_individual_loss']
        if (not np.isclose(result[0], saved['estimate'], atol=1e-8, rtol=0)
                or not np.allclose(result[1], saved['percentile_95'], atol=1e-8, rtol=0)):
            raise ValueError('paired interval disagrees with saved summary')
        intervals.append(result)
    return {'mae': means, 'intervals': intervals}


def plot(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(17/2.54, 3.35), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .24), width_ratios=(1, 1.05))
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    legend_ax = fig.add_subplot(grid[1, :]); legend_ax.axis('off')
    axes[0].set_title(text['a'], loc='left'); axes[1].set_title(text['b'], loc='left')
    markers, colors = ('o', 's', '^'), (PALETTE[0], PALETTE[1], PALETTE[2])
    for method, offset in enumerate((-.16, 0., .16)):
        axes[0].scatter(data['mae'][method], np.arange(3)+offset, marker=markers[method],
                        color=colors[method], s=23, zorder=3)
    for i, (estimate, ci) in enumerate(data['intervals']):
        axes[1].plot(ci, [i, i], color=PALETTE[0], lw=1.3, marker='|', ms=6)
        axes[1].plot(estimate, i, color=PALETTE[0], marker='o', ms=4, ls='none')
    axes[1].axvline(0, color='0.45', ls=':', lw=1)
    for ax in axes:
        ax.set_ylim(2.55, -.55)
        ax.set_yticks(range(3), text['arms'])
        if language == 'ru':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',')))
    axes[0].set_xlabel(text['mae']); axes[1].set_xlabel(text['difference'])
    axes[1].tick_params(axis='y', labelleft=False, length=0)
    handles = [Line2D([0], [0], color=colors[i], marker=markers[i], lw=0, ms=5,
                      label=text[name]) for i, name in enumerate(('fit', 'transformer', 'slope'))]
    legend_ax.legend(handles=handles, loc='center', ncol=2, fontsize=8.5)
    fig.savefig(out/f'dimer_assumptions_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'dimer_assumptions_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(folder, out, preview=False):
    out = Path(out)
    if preview:
        require_external_temporary(out)
    data = prepare(folder)
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'pdf.fonttype': 42})
    for language in ('en', 'ru'):
        plot(data, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/dimer_readout_20261215/assumptions'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, args.out, args.preview)


if __name__ == '__main__':
    main()
