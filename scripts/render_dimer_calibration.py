"""Bilingual figures for frozen calibration and preparation sensitivity.

All displayed pooled estimates and seed-stratified 95% case bootstrap intervals
are recomputed from locally hash-checked arrays and compared with summaries.
Hashes establish local consistency, not external provenance.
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

TEXT = {
    'en': {'curve': 'A  Frozen correction', 'effect': 'B  Correction − comparator',
           'k': r'Fitted $\hat{k}$', 'percent': 'Fractional correction (%)',
           'diff': 'Paired MAE difference (95% CI)',
           'base': ('Prior', 'Raw fit', 'Median shift'),
           'prep_a': 'A  Mean absolute error', 'prep_b': 'B  Unknown ε − comparator',
           'conditions': ('Pure', r'10% $I/4$'), 'mae': 'MAE',
           'methods': ('Pure-state fit', 'Unknown-ε fit', 'Transformer, mean loss'),
           'comparators': ('vs pure-state fit', 'vs Transformer')},
    'ru': {'curve': 'A  Фиксированная поправка', 'effect': 'B  Поправка − сравнение',
           'k': r'Оценка $\hat{k}$', 'percent': 'Относительная поправка (%)',
           'diff': 'Парная разность MAE (95 % ДИ)',
           'base': ('Априорная оценка', 'Исходная подгонка', 'Сдвиг медианы'),
           'prep_a': 'A  Средняя абсолютная ошибка', 'prep_b': 'B  Неизвестная ε − сравнение',
           'conditions': ('Чистое', r'10% $I/4$'), 'mae': 'MAE',
           'methods': ('Модель чистого состояния', 'Модель с неизвестной ε', 'Transformer, средняя ошибка'),
           'comparators': ('к чистой модели', 'к Transformer')},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path):
    return json.loads(path.read_text())


def _source(folder, row_key):
    """Authenticate declared raw archives and saved summary against manifest."""
    folder = Path(folder)
    manifest = _json(folder/'manifest.json')
    if manifest['bootstrap_resamples'] != 5000:
        raise ValueError('expected 5000 bootstrap resamples')
    if digest(folder/'summary.json') != manifest['summary_sha256']:
        raise ValueError('summary hash mismatch')
    hashes = manifest[row_key]
    names = [f'seed_{seed}.npz' for seed in manifest['seeds']]
    if set(names) != set(hashes):
        raise ValueError('seed archive set mismatch')
    arrays = []
    for name in names:
        path = folder/name
        if digest(path) != hashes[name]:
            raise ValueError(f'raw hash mismatch: {name}')
        with np.load(path, allow_pickle=False) as archive:
            arrays.append({key: archive[key] for key in archive.files})
    return manifest, _json(folder/'summary.json'), arrays


def _interval(strata, seed, draws):
    if not strata or any(not len(x) or not np.isfinite(x).all() for x in strata):
        raise ValueError('empty or invalid paired stratum')
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for x in strata:
        index = rng.integers(0, len(x), (draws, len(x)))
        boot += np.mean(x[index], axis=1)
    return float(np.mean([x.mean() for x in strata])), np.quantile(boot/len(strata), [.025, .975])


def _check_interval(got, saved):
    if (not np.isclose(got[0], saved['estimate'], rtol=0, atol=1e-8)
            or not np.allclose(got[1], saved['interval'], rtol=0, atol=1e-8)):
        raise ValueError('paired bootstrap disagrees with saved summary')


def calibration_data(root):
    root = Path(root)
    training, final = root/'calibration_training', root/'calibration'
    manifest, summary, arrays = _source(final, 'rows_sha256')
    train_manifest = _json(training/'manifest.json')
    model_path = training/'model.json'
    if (digest(model_path) != train_manifest['model_sha256']
            or digest(training/'manifest.json') != manifest['frozen_training_manifest_sha256']
            or digest(model_path) != manifest['frozen_training_model_sha256']
            or digest(final/'model.json') != manifest['model_sha256']
            or manifest['model_sha256'] != manifest['frozen_training_model_sha256']):
        raise ValueError('frozen calibration model authentication failed')
    model = _json(model_path)
    knots, coeff = np.asarray(model['knots'], float), np.asarray(model['calibrator']['coefficients'], float)
    if (knots.shape != (9,) or coeff.shape != (9,) or not np.isfinite(knots).all()
            or not np.isfinite(coeff).all() or np.any(np.diff(knots) <= 0)
            or knots[0] != 0 or knots[-1] != 1):
        raise ValueError('invalid calibration curve')
    outputs = []
    for base in ('prior', 'raw', 'median_shift'):
        strata = []
        for d in arrays:
            mask = d['defined'] & ~d['censored'] & np.isfinite(d['truth'])
            truth = d['truth'][mask]
            value = abs(d['pred_piecewise'][mask]-truth)-abs(d[f'pred_{base}'][mask]-truth)
            strata.append(value)
        result = _interval(strata, manifest['bootstrap_seed'], manifest['bootstrap_resamples'])
        saved = summary['paired'][f'piecewise_minus_{base}']
        if saved['n'] != sum(map(len, strata)):
            raise ValueError('paired case count mismatch')
        _check_interval(result, saved)
        outputs.append(result)
    return {'knots': knots, 'coeff': coeff, 'intervals': outputs}


def preparation_data(root):
    manifest, summary, arrays = _source(Path(root)/'preparation_final', 'raw_sha256')
    losses = []
    for d in arrays:
        mask = np.all(d['continuous_defined'] & ~d['continuous_censored'] & np.isfinite(d['continuous']), axis=1)
        truth = d['continuous'][mask]
        if d['large3200'].shape != (len(mask), 2, 3):
            raise ValueError('expected three individual Transformer fits')
        pure = abs(d['window_fit'][mask]-truth)
        nuisance = abs(d['prep_capped'][mask]-truth)
        transformer = np.mean(abs(d['large3200'][mask]-truth[..., None]), axis=-1)
        if not all(np.isfinite(x).all() for x in (pure, nuisance, transformer)):
            raise ValueError('invalid matched prediction')
        losses.append((pure, nuisance, transformer))
    means = np.mean([[np.mean(part, axis=0) for part in cohort] for cohort in losses], axis=0)
    for i, arm in enumerate(('nominal', 'impure')):
        for method, name in enumerate(('pure', 'nuisance', 'network_individual_mean')):
            expected = summary['aggregate'][arm][name]
            if expected['n'] != sum(len(x[method]) for x in losses) or not np.isclose(means[method, i], expected['mae'], rtol=0, atol=1e-8):
                raise ValueError('preparation MAE disagrees with summary')
    intervals = []
    for i, arm in enumerate(('nominal', 'impure')):
        row = []
        for other, label in ((0, 'pure'), (2, 'network_individual_mean')):
            strata = [nuisance[:, i]-cohort[other][:, i] for cohort in losses for nuisance in [cohort[1]]]
            result = _interval(strata, manifest['bootstrap_seed'], manifest['bootstrap_resamples'])
            saved = summary['paired'][f'{arm}/nuisance_minus_{label}']
            if saved['n'] != sum(map(len, strata)):
                raise ValueError('preparation paired case count mismatch')
            _check_interval(result, saved)
            row.append(result)
        intervals.append(row)
    return {'means': means, 'intervals': intervals}


def _number(value, language):
    text = f'{value:.2f}'
    return text.replace('.', ',') if language == 'ru' else text


def _ticks(ax, language, *, x=True, y=True):
    if language == 'ru':
        fmt = FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ','))
        if x: ax.xaxis.set_major_formatter(fmt)
        if y: ax.yaxis.set_major_formatter(fmt)


def _forest(ax, point, ci, y, color, marker='o'):
    ax.plot(ci, [y, y], color=color, lw=1.2, marker='|', ms=6)
    ax.plot(point, y, color=color, marker=marker, ms=4.5, ls='none')


def plot_calibration(data, language, out, preview):
    text = TEXT[language]
    fig, axes = plt.subplots(1, 2, figsize=(17/2.54, 3.2), layout='constrained')
    axes[0].set_title(text['curve'], loc='left')
    axes[0].axhline(0, color='0.5', lw=1, ls=':')
    axes[0].plot(data['knots'], 100*data['coeff'], color=PALETTE[0], marker='o', ms=4)
    axes[0].set(xlabel=text['k'], ylabel=text['percent'], xlim=(-.025, 1.025))
    axes[1].set_title(text['effect'], loc='left')
    ends = []
    for i, (point, ci) in enumerate(data['intervals']):
        _forest(axes[1], point, ci, i, PALETTE[0] if i == 0 else PALETTE[1], 'D' if i == 0 else 'o')
        ends.extend([*ci, 0.])
        axes[1].annotate(_number(point, language), (point, i), xytext=(0, -12),
                         textcoords='offset points', ha='center', va='top', fontsize=8.5)
    low, high = min(ends), max(ends); span = max(high-low, .1)
    axes[1].set_xlim(low-.08*span, high+.25*span)
    axes[1].axvline(0, color='0.45', ls=':', lw=1)
    axes[1].set_yticks(range(3), text['base']); axes[1].set_ylim(2.5, -.5)
    axes[1].set_xlabel(text['diff'])
    _ticks(axes[0], language); _ticks(axes[1], language, y=False)
    _save(fig, out, 'dimer_calibration', language, preview)


def plot_preparation(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(17/2.54, 3.65), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .32), width_ratios=(1, 1.05))
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    leg1, leg2 = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    leg1.axis('off'); leg2.axis('off')
    left.set_title(text['prep_a'], loc='left'); right.set_title(text['prep_b'], loc='left')
    markers = ('o', 's', '^'); colors = (PALETTE[0], PALETTE[1], PALETTE[2])
    for m, offset in enumerate((-.15, 0, .15)):
        left.scatter(data['means'][m], np.arange(2)+offset, marker=markers[m], color=colors[m], s=23)
    for arm in range(2):
        for j, offset in enumerate((-.12, .12)):
            point, ci = data['intervals'][arm][j]
            _forest(right, point, ci, arm+offset, (PALETTE[1], PALETTE[2])[j], ('s', '^')[j])
    right.axvline(0, color='0.45', ls=':', lw=1)
    for ax in (left, right):
        ax.set_ylim(1.6, -.6); ax.set_yticks([0, 1], text['conditions'])
        _ticks(ax, language, y=False)
    right.tick_params(axis='y', labelleft=False, length=0)
    left.set_xlabel(text['mae']); right.set_xlabel(text['diff'])
    leg1.legend(handles=[Line2D([0], [0], color=colors[i], marker=markers[i], lw=0, ms=5,
                               label=text['methods'][i]) for i in range(3)], loc='center left', fontsize=8.5)
    leg2.legend(handles=[Line2D([0], [0], color=(PALETTE[1], PALETTE[2])[i], marker=('s', '^')[i],
                               lw=0, ms=5, label=text['comparators'][i]) for i in range(2)],
                loc='center left', fontsize=8.5, title='95% CI' if language == 'en' else '95 % ДИ', title_fontsize=8.5)
    _save(fig, out, 'dimer_preparation', language, preview)


def _save(fig, out, name, language, preview):
    fig.savefig(out/f'{name}_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'{name}_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(root, out, preview=False):
    root, out = Path(root), Path(out)
    require_temporary_or_paper(out, preview=preview)
    calibration, preparation = calibration_data(root), preparation_data(root)
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'pdf.fonttype': 42})
    for language in ('en', 'ru'):
        plot_calibration(calibration, language, out, preview)
        plot_preparation(preparation, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/dimer_readout_20261215'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, args.out, args.preview)


if __name__ == '__main__':
    main()
