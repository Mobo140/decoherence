#!/usr/bin/env python3
"""Render bilingual alternatives for the authenticated Dec 13 fixed-window studies.

Dots and bars in the MAE figure show the mean and sample SD of three physical
cohort MAEs; small ticks show those cohort MAEs. Paired-effect intervals are
fixed-training percentile bootstrap summaries, not new independent evidence.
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

from scripts.aggregate_fixed_contrasts import bootstrap_contrast, load_cohorts
from scripts.replay_frozen_predictions import ROOT, STUDIES, digest, preflight
from scripts.render_output_paths import require_external_temporary
from src.visualization.publication import MODEL_COLOURS, PALETTE, apply_publication_style

WIDTH = 17/2.54
ARMS = ('physics', 'lstm_only', 'physics_feature', 'physics_lstm')
COLORS = (MODEL_COLOURS['physics_only'], MODEL_COLOURS['lstm_only'],
          MODEL_COLOURS['physics_feature'], MODEL_COLOURS['physics_lstm'])
SINGLE_PAIRS = (('physics_feature', 'lstm_only'), ('physics_lstm', 'physics_feature'))
DIMER_PAIRS = (('large3200', 'physics_large3200'), ('large3200', 'control480'))
TEXT = {
    'en': {'models': ('Measured slope', 'BiLSTM', 'BiLSTM + input', 'BiLSTM + residual'),
           'scenario': ('A  Constant\n    damping', 'B  Varying\n    damping', 'C  Varying\n    dephasing'),
           'mae': r'MAE of the estimated $T_2$', 'mean_sd': 'Mean ± SD',
           'mae_note': 'Dots mean   ·   bars sample SD across 3 cohorts   ·   ticks individual cohorts',
           'effects': ('Input − reference', 'Residual − input'),
           'delta': 'Paired difference in MAE', 'effect_note': 'Thick 95% CI   ·   thin Bonferroni 99.17% CI',
           'cohorts': 'A  Three test cohorts', 'training': 'Training trajectories',
           'paired': 'B  Paired differences',
           'dimer_pairs': ('3200 − slope', '3200 − 480'),
           'dimer_note': 'Lines join the same cohort; means over model initializations',
           'dimer_interval': 'Thick 95% CI   ·   thin Bonferroni 97.5% CI', 'cohort': 'Cohort'},
    'ru': {'models': ('Оценка наклона', 'BiLSTM', 'BiLSTM + вход', 'BiLSTM + остаток'),
           'scenario': ('A  Постоянная\n    релаксация', 'B  Переменная\n    релаксация', 'C  Переменная\n    дефазировка'),
           'mae': r'MAE оценки $T_2$', 'mean_sd': 'Среднее ± SD',
           'mae_note': 'Точки — среднее   ·   линии — SD трёх наборов   ·   штрихи — отдельные наборы',
           'effects': ('Вход − базовая', 'Остаток − вход'),
           'delta': 'Парная разность MAE', 'effect_note': 'Толстая линия — 95 % ДИ   ·   тонкая — 99,17 % ДИ Бонферрони',
           'cohorts': 'A  Три тестовых набора', 'training': 'Обучающие траектории',
           'paired': 'B  Разности по 600 траекториям',
           'dimer_pairs': ('3200 − наклон', '3200 − 480'),
           'dimer_note': 'Линии соединяют одну когорту; среднее по инициализациям модели',
           'dimer_interval': 'Толстая линия — 95 % ДИ   ·   тонкая — 97,5 % ДИ Бонферрони', 'cohort': 'Набор'},
}


def num(value, language, digits=3):
    text = f'{value:.{digits}f}'
    return text.replace('.', ',') if language == 'ru' else text


def load_json(path):
    return json.loads(path.read_text())


def check_effect(record, cohorts, pair, confidence):
    deltas = [row['losses'][pair[0]]-row['losses'][pair[1]] for row in cohorts]
    actual = bootstrap_contrast(deltas, [row['ids'] for row in cohorts], confidence)
    for key in ('estimate', 'percentile_95', 'bonferroni_confidence', 'bonferroni_interval'):
        if not np.allclose(actual[key], record[key], rtol=0, atol=1e-10):
            raise ValueError(f'fixed contrast disagrees with raw predictions: {pair}, {key}')


def prepare(fixed_path):
    """Authenticate input archives and cross-check plotted values and intervals."""
    single_root, sd, sm, _ = preflight(STUDIES[0])
    dimer_root, dd, dm, _ = preflight(STUDIES[1])
    fixed = load_json(fixed_path)
    if fixed['bootstrap_seed'] != 152781 or fixed['resamples'] != 30000:
        raise ValueError('unexpected fixed-contrast bootstrap protocol')
    for name, root in (('single', single_root), ('dimer', dimer_root)):
        if fixed['evidence_manifest_sha256'][name] != digest(root/'evidence_manifest.json'):
            raise ValueError('fixed summary evidence manifest mismatch')
    for name, expected in fixed['inputs_sha256'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f'fixed summary source hash mismatch: {name}')
    if 'summary.json' not in sm or 'summary.json' not in dm:
        raise ValueError('published summaries are not authenticated')
    single_summary = load_json(single_root/'summary.json')
    dimer_summary = load_json(dimer_root/'summary.json')
    single = {}
    for scenario in ('A', 'B', 'C'):
        cohorts, _ = load_cohorts(single_root, sd, sm, scenario, list(ARMS))
        records = []
        for arm in ARMS:
            values = np.array([row['losses'][arm].mean() for row in cohorts])
            reference = single_summary['aggregates'][scenario][arm]['mae']
            mean, std = float(values.mean()), float(values.std(ddof=1))
            if (not np.allclose(values, reference['per_cohort'], atol=1e-10, rtol=0)
                    or not np.isclose(mean, reference['mean'], atol=1e-10, rtol=0)
                    or not np.isclose(std, reference['physical_sd'], atol=1e-10, rtol=0)):
                raise ValueError('single cohort MAE does not match authenticated summary')
            records.append({'cohorts': values, 'mean': mean, 'sd': std})
        effects = fixed['single_qubit'][scenario]['primary']
        for pair in SINGLE_PAIRS:
            check_effect(effects[f'{pair[0]}_minus_{pair[1]}'], cohorts, pair, 1-.05/6)
        single[scenario] = {'records': records, 'effects': effects}
    names = ('large3200', 'control480', 'physics_large3200')
    cohorts, _ = load_cohorts(dimer_root, dd, dm, None, list(names))
    sizes = {name: np.array([row['losses'][name].mean() for row in cohorts]) for name in names}
    for name in names:
        expected = dimer_summary['aggregates'][name]['mae']
        if (not np.allclose(sizes[name], expected['per_cohort'], atol=1e-10, rtol=0)
                or not np.isclose(sizes[name].mean(), expected['mean'], atol=1e-10, rtol=0)):
            raise ValueError('dimer cohort MAE does not match authenticated summary')
    dimer_effects = fixed['dimer']['contrasts']
    for pair in DIMER_PAIRS:
        check_effect(dimer_effects[f'{pair[0]}_minus_{pair[1]}'], cohorts, pair, 1-.05/2)
    return {'single': single, 'dimer': sizes, 'dimer_effects': dimer_effects}


def grid_panel(fig, gs, title, labels, language, records, *, effects=False, show_labels=True):
    chart = fig.add_subplot(gs[0])
    numbers = fig.add_subplot(gs[1], sharey=chart)
    numbers.axis('off')
    chart.set_title(title, loc='left', fontsize=9.5)
    chart.set_yticks(range(len(labels)), labels if show_labels else ['']*len(labels))
    chart.set_ylim(len(labels)-.5, -.5)
    if effects:
        chart.axvline(0, color='0.5', lw=.8, ls=':')
        extents = [0.]
        for i, record in enumerate(records):
            lo99, hi99 = record['bonferroni_interval']
            lo95, hi95 = record['percentile_95']
            color = (PALETTE[0], PALETTE[2])[i % 2]
            chart.plot([lo99, hi99], [i, i], color=color, lw=.9)
            chart.plot([lo95, hi95], [i, i], color=color, lw=2.2)
            chart.plot(record['estimate'], i, 'o', color=color, ms=4)
            numbers.text(.05, i, num(record['estimate'], language), va='center', fontsize=8.5)
            extents.extend([lo99, hi99])
        span = max(np.ptp(extents), .01)
        chart.set_xlim(min(extents)-.1*span, max(extents)+.1*span)
    else:
        extents = []
        for i, record in enumerate(records):
            mean, sd = record['mean'], record['sd']
            chart.plot([mean-sd, mean+sd], [i, i], color=COLORS[i], lw=1.5)
            chart.plot(record['cohorts'], np.full(3, i), '|', color='0.25', ms=6, mew=.8, linestyle='none')
            chart.plot(mean, i, 'o', color=COLORS[i], ms=4)
            numbers.text(.04, i, num(mean, language), va='center', fontsize=8.5)
            extents.extend([mean-sd, mean+sd, *record['cohorts']])
        span = max(np.ptp(extents), .05)
        chart.set_xlim(max(0, min(extents)-.12*span), max(extents)+.1*span)
    chart.grid(axis='x', alpha=.15, lw=.5)
    if language == 'ru':
        chart.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',')))
    return chart


def plot_single_mae(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(WIDTH, 3.45))
    grid = fig.add_gridspec(1, 3, left=.19, right=.985, bottom=.26, top=.86, wspace=.20)
    for i, scenario in enumerate(('A', 'B', 'C')):
        sub = grid[i].subgridspec(1, 2, width_ratios=(1, .52), wspace=.03)
        grid_panel(fig, sub, text['scenario'][i], text['models'], language,
                   data['single'][scenario]['records'], show_labels=i == 0)
    fig.text(.53, .14, text['mae'], ha='center', fontsize=9)
    fig.text(.53, .055, text['mae_note'], ha='center', fontsize=8.3)
    save(fig, out, 'single_mae', language, preview)


def plot_single_effects(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(WIDTH, 3.25))
    grid = fig.add_gridspec(1, 3, left=.19, right=.985, bottom=.28, top=.86, wspace=.20)
    for i, scenario in enumerate(('A', 'B', 'C')):
        sub = grid[i].subgridspec(1, 2, width_ratios=(1, .34), wspace=.03)
        effects = data['single'][scenario]['effects']
        records = [effects[f'{a}_minus_{b}'] for a, b in SINGLE_PAIRS]
        grid_panel(fig, sub, text['scenario'][i], text['effects'], language,
                   records, effects=True, show_labels=i == 0)
    fig.text(.53, .14, text['delta'], ha='center', fontsize=9)
    fig.text(.53, .055, text['effect_note'], ha='center', fontsize=8.3)
    save(fig, out, 'single_effects', language, preview)


def plot_dimer_size(data, language, out, preview):
    text = TEXT[language]
    fig = plt.figure(figsize=(WIDTH, 3.65))
    grid = fig.add_gridspec(1, 2, left=.13, right=.97, bottom=.29, top=.86, wspace=.44, width_ratios=(.82, 1))
    left = fig.add_subplot(grid[0])
    left.set_title(text['cohorts'], loc='left', fontsize=9.5)
    for i in range(3):
        values = [data['dimer']['control480'][i], data['dimer']['large3200'][i]]
        left.plot([0, 1], values, marker='o', ms=3.8, lw=1.1, color=COLORS[i+1],
                  label=f"{text['cohort']} {i+1}")
        for x, y in enumerate(values):
            left.annotate(num(y, language, 1), (x, y), xytext=(-5, 3) if x == 0 else (5, 3),
                          ha='right' if x == 0 else 'left', textcoords='offset points', fontsize=8)
    left.set_xticks([0, 1], ['480', '3200'])
    left.set_xlim(-.40, 1.28)
    left.set_xlabel(text['training'])
    left.set_ylabel('MAE')
    left.grid(axis='y', alpha=.15, lw=.5)
    left.legend(loc='lower left', bbox_to_anchor=(-.05, -.54), ncol=1, fontsize=8, handlelength=1.5)
    if language == 'ru':
        left.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('.', ',')))
    sub = grid[1].subgridspec(1, 2, width_ratios=(1, .35), wspace=.03)
    effects = data['dimer_effects']
    records = [effects[f'{a}_minus_{b}'] for a, b in DIMER_PAIRS]
    right = grid_panel(fig, sub, text['paired'], text['dimer_pairs'], language, records, effects=True)
    right.set_xlabel(text['delta'])
    fig.text(.69, .075, text['dimer_interval'], ha='center', fontsize=8.1)
    save(fig, out, 'dimer_size', language, preview)


def save(fig, out, name, language, preview):
    fig.savefig(out/f'{name}_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'{name}_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def render(out, preview=False, fixed_path=ROOT/'notes/research_20261215/fixed_contrasts.json'):
    out = Path(out)
    if preview:
        require_external_temporary(out, root=ROOT)
    if any(out.resolve().is_relative_to((ROOT/'experiments/results'/study).resolve())
           for study in STUDIES):
        raise ValueError('output cannot be inside a frozen study')
    if out.exists():
        raise FileExistsError(out)
    data = prepare(fixed_path)
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'pdf.fonttype': 42})
    for language in ('en', 'ru'):
        plot_single_mae(data, language, out, preview)
        plot_single_effects(data, language, out, preview)
        plot_dimer_size(data, language, out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--fixed-contrasts', type=Path,
                        default=ROOT/'notes/research_20261215/fixed_contrasts.json')
    args = parser.parse_args()
    render(args.out, args.preview, args.fixed_contrasts)


if __name__ == '__main__':
    main()
