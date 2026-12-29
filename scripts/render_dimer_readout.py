"""Render bilingual dimer readout figures from frozen result files.

No result is selected based on its effect. Forest intervals use paired
whole-state/trajectory resampling and the ECDF averages individual model
ECDFs, not ensemble predictions. Only an explicitly new output directory is
created. Pilot export is restricted to the temporary directory.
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

from src.physics.dimer_modes import coherence_coordinates, coherence_decay, dimer_rates, threshold_time
from src.visualization.publication import PALETTE, apply_publication_style
from scripts.render_output_paths import require_external_temporary

WIDTH = 17/2.54
COLORS = (PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3])
MARKERS = ('o', 's', '^', 'D')
STYLES = ('-', '--', '-.', ':')
TEXT = {
    'en': {'mixed': 'Mixed states', 'pure': 'Pure states', 'budget': 'Total shots',
           'time': 'Time', 'ratio': r'$C_E(t)/C_E(0)$', 'error': 'Absolute error',
           'diff': 'Paired MAE difference (95% CI)', 'cdf': 'Fraction of errors ≤ x',
           'fit': 'Physical fit', 'slope': 'Slope estimate', 'transformer': 'Transformer',
           'pooled': 'Pooled', 'cohort': 'Cohort', 'constant': 'Constant clock', 'ou': 'OU clock',
           'five': '5 GLS vs 9', 'six': '6 GLS vs 9', 'seven': '7 GLS vs 9', 'three': '3 pure vs 9',
           'alias': 'A  Same XX, YY, ZZ', 'future': 'B  Same past, different future',
           'state1': 'State 1', 'state2': 'State 2', 'observed': 'Observed',
           'eta_low': r'$\eta=1/2$ for $t>20$', 'eta_high': r'$\eta=2$ for $t>20$',
           'forecast_dist': 'A  Error distribution', 'forecast_pair': 'B  Fit − Transformer',
           'probe_axis': 'Free − unit clock MAE (95% CI)', 'budget_axis': 'MAE difference (95% CI)'},
    'ru': {'mixed': 'Смешанные состояния', 'pure': 'Чистые состояния', 'budget': 'Число измерений',
           'time': 'Время', 'ratio': r'$C_E(t)/C_E(0)$', 'error': 'Абсолютная ошибка',
           'diff': 'Парная разность MAE (95% ДИ)', 'cdf': 'Доля ошибок ≤ x',
           'fit': 'Физическая подгонка', 'slope': 'Оценка наклона', 'transformer': 'Transformer',
           'pooled': 'Общая оценка', 'cohort': 'Набор', 'constant': 'Постоянная интенсивность', 'ou': 'Модуляция OU',
           'five': '5 GLS и 9', 'six': '6 GLS и 9', 'seven': '7 GLS и 9', 'three': '3 чист. и 9',
           'alias': 'A  Одинаковые XX, YY, ZZ', 'future': 'B  Общее прошлое, разное будущее',
           'state1': 'Состояние 1', 'state2': 'Состояние 2', 'observed': 'Наблюдение',
           'eta_low': r'$\eta=1/2$ при $t>20$', 'eta_high': r'$\eta=2$ при $t>20$',
           'forecast_dist': 'A  Распределение ошибок', 'forecast_pair': 'B  Подгонка − трансформер',
           'probe_axis': 'Разность MAE (95% ДИ)', 'budget_axis': 'Разность MAE (95% ДИ)'},
}


def _number(value, language):
    text = f'{value:g}'
    return text.replace('.', ',') if language == 'ru' else text


def _budget_label(value, language):
    return f'{value:,}'.replace(',', '\u2009' if language == 'ru' else ',')


def _crossing_label(value, language):
    text = f'{value:.2f}'
    return text.replace('.', ',') if language == 'ru' else text


def _decimal_ticks(ax, language, *, x=True, y=True):
    if language == 'ru':
        if x:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _number(value, language)))
        if y:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _number(value, language)))


def _json(path):
    return json.loads(path.read_text())


def _arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _finish(fig, out, stem, language, preview):
    fig.savefig(out/f'{stem}_{language}.pdf', facecolor='white')
    if preview:
        fig.savefig(out/f'{stem}_{language}.png', dpi=180, facecolor='white')
    plt.close(fig)


def _energy_states():
    a = np.eye(4, dtype=complex)/4
    a[0, 1] = a[1, 0] = .06
    b = a.copy()
    b[1, 3], b[3, 1] = .09j, -.09j
    return a, b


def plot_limits(theory, out, lang, preview=False):
    from scipy.optimize import brentq
    from scripts.check_dimer_observability import dense_map, energy_coherence, generator
    from src.physics.dimer_modes import ENERGY_BASIS

    text = TEXT[lang]
    rates = dimer_rates(.8, .1, .2, .5)
    t = np.linspace(0, 280, 1001)
    coords = [coherence_coordinates(a) for a in _energy_states()]
    computed = [float(threshold_time(a, rates)) for a in coords]
    recorded = theory['counterexamples']['parallel_thresholds']
    if not np.allclose(computed, recorded, atol=1e-7, rtol=0):
        raise ValueError('parallel-state threshold differs from theory')
    gen = generator(.8, .5)
    for matrix, expected in zip(_energy_states(), computed):
        rho = ENERGY_BASIS @ matrix @ ENERGY_BASIS.conj().T
        initial = energy_coherence(rho)
        dense_root = brentq(lambda x: energy_coherence(dense_map(rho, gen, x, x))/initial - 1/np.e,
                            0., 500., xtol=1e-9)
        if abs(dense_root-expected) > 1e-7:
            raise ValueError('parallel-state dense threshold differs from analytic result')
    witness = theory['future_intensity_witness']
    if witness['J'] != .8 or witness['k'] != .5 or witness['horizon'] != 20.:
        raise ValueError('unexpected witness parameters')
    if max(witness['prefix_density_max_differences']) > 1e-9:
        raise ValueError('witness histories are not identical')
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), layout='constrained')
    axes[0].set_title(text['alias'], loc='left')
    for i, coord in enumerate(coords):
        y = coherence_decay(coord, rates, t)/coherence_decay(coord, rates, 0.)
        axes[0].plot(t, y, color=COLORS[i], ls=STYLES[i], label=text[f'state{i+1}'])
        axes[0].plot(computed[i], 1/np.e, marker=MARKERS[i], color=COLORS[i], ms=5)
        axes[0].annotate(_crossing_label(computed[i], lang), (computed[i], 1/np.e),
                         xytext=(0, 9) if i == 0 else (-8, -15), textcoords='offset points',
                         ha='center' if i == 0 else 'right', fontsize=8.5, color=COLORS[i])
    axes[1].set_title(text['future'], loc='left')
    axes[1].axvspan(0, 20, color='0.88', label=text['observed'], zorder=0)
    for i, path in enumerate(witness['paths']):
        eta = path['future_eta']
        root = 20+(computed[1]-20)/eta
        if not (abs(root-path['threshold_time']) < 1e-7 and abs(root-path['dense_root']) < 1e-7):
            raise ValueError('future threshold disagrees with dense or analytic theory')
        exposure = np.minimum(t, 20)+eta*np.maximum(t-20, 0)
        y = coherence_decay(coords[1], rates, exposure)/coherence_decay(coords[1], rates, 0.)
        axes[1].plot(t, y, color=COLORS[i], ls=STYLES[i], label=text['eta_low' if eta == .5 else 'eta_high'])
        axes[1].plot(root, 1/np.e, marker=MARKERS[i], color=COLORS[i], ms=5)
        axes[1].annotate(_crossing_label(root, lang), (root, 1/np.e),
                         xytext=(-6, 18) if i == 0 else (-8, -15), textcoords='offset points',
                         ha='right', fontsize=8.5, color=COLORS[i])
    for ax in axes:
        ax.axhline(1/np.e, color='0.4', ls=':', lw=1)
        ax.text(4, 1/np.e+.02, r'$1/e$', color='0.35', fontsize=8.5)
        ax.set(xlabel=text['time'], ylabel=text['ratio'], xlim=(0, 280), ylim=(0, 1.03))
        ax.legend(loc='upper right', fontsize=8.5)
        _decimal_ticks(ax, lang)
    _finish(fig, out, 'dimer_limits', lang, preview)


def paired_interval(strata, rng, draws=5000):
    """Equal-stratum paired mean with whole-row percentile bootstrap."""
    if not strata or any(len(x) == 0 or not np.isfinite(x).all() for x in strata):
        raise ValueError('paired strata must be nonempty and finite')
    values = np.array([np.mean(x) for x in strata])
    boot = np.zeros(draws)
    for x in strata:
        boot += np.mean(x[rng.integers(0, len(x), (draws, len(x)))], axis=1)
    return float(values.mean()), np.quantile(boot/len(strata), [.025, .975])


def budget_contrasts(folder, draws=5000):
    manifest = _json(folder/'manifest.json')
    summary = _json(folder/'summary.json')
    budgets = [int(x) for x in manifest['budgets']]
    data = [_arrays(p) for p in sorted(folder.glob('seed_*.npz'))]
    if not data or not budgets:
        raise ValueError('missing budget data')
    out = {}
    for ensemble, label in enumerate(('pure', 'mixed')):
        methods = ('five_gls', 'six_gls', 'seven_gls', 'three_pure') if label == 'pure' else ('five_gls', 'six_gls', 'seven_gls')
        out[label] = {}
        for budget in budgets:
            out[label][budget] = {}
            for method in methods:
                strata = []
                for d in data:
                    groups = d['strata']
                    for j in np.unique(groups[:, 1]):
                        for k in np.unique(groups[:, 2]):
                            mask = (groups[:, 0] == ensemble) & (groups[:, 1] == j) & (groups[:, 2] == k)
                            truth = d['truth'][mask]
                            delta = abs(d[f'prediction_b{budget}_{method}'][mask]-truth)-abs(d[f'prediction_b{budget}_nine_gls'][mask]-truth)
                            strata.append(delta)
                errors = [abs(d[f'prediction_b{budget}_{method}'][d['strata'][:, 0] == ensemble]
                              - d['truth'][d['strata'][:, 0] == ensemble]) for d in data]
                archived = summary['metrics'][str(budget)]['ensemble'][label][method]
                observed = np.concatenate(errors)
                if archived['n'] != len(observed) or not np.isclose(archived['mae'], observed.mean(), atol=1e-8, rtol=0):
                    raise ValueError('budget summary disagrees with saved predictions')
                rng = np.random.default_rng(np.random.SeedSequence(152603, spawn_key=(30, budget, ensemble)))
                estimate, interval = paired_interval(strata, rng, draws)
                if method == 'five_gls' and draws == 5000:
                    saved = summary['metrics'][str(budget)]['five_gls_minus_nine_gls'][label]
                    if (not np.isclose(estimate, saved['estimate'], rtol=0, atol=1e-8)
                            or not np.allclose(interval, saved['percentile_95'], rtol=0, atol=1e-8)):
                        raise ValueError('budget paired interval disagrees with saved summary')
                out[label][budget][method] = estimate, interval
    return budgets, out


def plot_budget(folder, out, lang, preview=False):
    text = TEXT[lang]
    budgets, values = budget_contrasts(folder)
    fig, axes = plt.subplots(len(budgets), 2, figsize=(WIDTH, 11.8/2.54),
                             layout='constrained', squeeze=False)
    for row, budget in enumerate(budgets):
        endpoints = [0.]
        for ensemble in ('mixed', 'pure'):
            for estimate, ci in values[ensemble][budget].values():
                endpoints.extend((estimate, *ci))
        low, high = min(endpoints), max(endpoints)
        padding = max((high-low)*.08, .01)
        for col, ensemble in enumerate(('mixed', 'pure')):
            ax = axes[row, col]
            methods = list(values[ensemble][budget])
            ax.set_title(f'{_budget_label(budget, lang)} · {text[ensemble]}', loc='left')
            for y, method in enumerate(methods):
                estimate, ci = values[ensemble][budget][method]
                i = ('five_gls', 'six_gls', 'seven_gls', 'three_pure').index(method)
                _forest(ax, estimate, ci, y, COLORS[i], MARKERS[i])
            ax.axvline(0, color='0.45', ls=':', lw=1)
            ax.set_yticks(range(len(methods)), ['3 − 9' if m == 'three_pure' else f'{m.split("_")[0].replace("five", "5").replace("six", "6").replace("seven", "7")} − 9' for m in methods], fontsize=8.5)
            ax.set_xlim(low-padding, high+padding)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_ylim(len(methods)-.45, -.45)
            _decimal_ticks(ax, lang, y=False)
            if row == len(budgets)-1:
                ax.set_xlabel(text['budget_axis'])
    _finish(fig, out, 'dimer_budget', lang, preview)


def forecast_data(folder, draws=5000):
    paths = sorted(folder.glob('seed_*.npz'))
    datasets = [_arrays(p) for p in paths]
    if not datasets:
        raise ValueError('missing forecast seed arrays')
    # Require the saved summary as well as arrays, even though curves and
    # contrasts are recomputed from per-trajectory data.
    summary = _json(folder/'summary.json')
    cohorts, all_errors = [], []
    for data in datasets:
        mask = (data['continuous_defined'].astype(bool) & ~data['continuous_censored'].astype(bool)
                & np.isfinite(data['continuous']))
        truth = data['continuous'][mask]
        if not len(truth):
            raise ValueError('a forecast cohort has no observed continuous targets')
        fit = np.abs(data['window_fit'][mask]-truth)
        slope = np.abs(data['physics_large'][mask]-truth)
        transformer = np.abs(data['large3200'][mask]-truth[:, None])
        if transformer.shape != (len(truth), 3):
            raise ValueError('expected three individual Transformer fits')
        if not all(np.isfinite(x).all() for x in (fit, slope, transformer)):
            raise ValueError('nonfinite scored forecasts')
        delta = fit-transformer.mean(axis=1)
        cohorts.append({'fit': fit, 'slope': slope, 'transformer': transformer, 'delta': delta})
        all_errors.extend((fit, slope, transformer.ravel()))
    x = np.unique(np.r_[0., *all_errors])
    def cdf(array):
        return np.searchsorted(np.sort(array), x, side='right')/len(array)
    curves = {'fit': np.mean([cdf(d['fit']) for d in cohorts], axis=0),
              'slope': np.mean([cdf(d['slope']) for d in cohorts], axis=0),
              'transformer': np.mean([cdf(d['transformer'][:, i]) for d in cohorts for i in range(3)], axis=0)}
    per = [paired_interval([d['delta']], np.random.default_rng(152660+i), draws)
           for i, d in enumerate(cohorts)]
    pooled = paired_interval([d['delta'] for d in cohorts], np.random.default_rng(152659), draws)
    saved = summary['targets']['continuous']['paired_window_fit_minus_large_mean_loss']
    if saved['estimate'] is None or not np.isclose(pooled[0], saved['estimate'], rtol=0, atol=1e-8):
        raise ValueError('forecast summary disagrees with saved predictions')
    if draws == 5000 and not np.allclose(pooled[1], saved['percentile_95'], rtol=0, atol=1e-8):
        raise ValueError('forecast interval disagrees with saved summary')
    return x, curves, per, pooled, [p.stem.removeprefix('seed_') for p in paths]


def _forest(ax, estimate, interval, y, color, marker):
    ax.plot(interval, [y, y], color=color, lw=1.2, marker='|', markersize=5)
    ax.plot(estimate, y, marker=marker, color=color, ms=3, ls='none')


def plot_forecast(folder, out, lang, preview=False):
    text = TEXT[lang]
    x, curves, per, pooled, seeds = forecast_data(folder)
    fig = plt.figure(figsize=(WIDTH, 3.8), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .24), width_ratios=(1.12, 1))
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    legend_ax = fig.add_subplot(grid[1, :]); legend_ax.axis('off')
    axes[0].set_title(text['forecast_dist'], loc='left')
    for i, method in enumerate(('fit', 'slope', 'transformer')):
        axes[0].step(x, curves[method], where='post', color=COLORS[i], ls=STYLES[i], label=text[method])
    axes[0].set_xscale('symlog', linthresh=1)
    axes[0].set(xlabel=text['error'], ylabel=text['cdf'], ylim=(0, 1.03), xlim=(0, max(100., float(x[-1]))))
    axes[0].set_xticks([0, 1, 10, 100], ['0', '1', '10', '100'])
    _decimal_ticks(axes[0], lang, x=False)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc='center', ncol=2, fontsize=8.5)
    axes[1].set_title(text['forecast_pair'], loc='left')
    for i, (point, interval) in enumerate(per):
        _forest(axes[1], point, interval, i, COLORS[0], 'o')
    _forest(axes[1], pooled[0], pooled[1], len(per), COLORS[1], 'D')
    axes[1].axvline(0, color='0.45', ls=':', lw=1)
    axes[1].set_yticks(range(len(per)+1), [f'{text["cohort"]} {i+1}' for i in range(len(seeds))]+[text['pooled']])
    axes[1].invert_yaxis(); axes[1].set_xlabel(text['diff'])
    _decimal_ticks(axes[1], lang, y=False)
    _finish(fig, out, 'dimer_forecast', lang, preview)


def plot_probe(folder, out, lang, preview=False):
    text = TEXT[lang]
    groups = _json(folder/'metrics.json')['groups']
    available = sorted({int(k.split('/')[2]) for k in groups if k.endswith('/five/all')})
    if not available:
        raise ValueError('missing five-cell probe metrics')
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.25), layout='constrained', sharey=True)
    for ax, ensemble in zip(axes, ('mixed', 'pure')):
        ax.set_title(text[ensemble], loc='left')
        for i, path in enumerate(('constant', 'ou')):
            rows = [groups[f'{ensemble}/{path}/{budget}/five/all'] for budget in available]
            y = np.array([r['paired_delta_mae_free_minus_unit'] for r in rows])
            ci = np.array([r['paired_delta_percentile_95'] for r in rows])
            if not (np.isfinite(y).all() and np.isfinite(ci).all()):
                raise ValueError('invalid probe intervals')
            positions = np.arange(len(available)) + (-.045 if i == 0 else .045)
            ax.plot(positions, y, color=COLORS[i], ls=STYLES[i], marker=MARKERS[i], ms=4, label=text[path])
            for pos, low, high in zip(positions, ci[:, 0], ci[:, 1]):
                ax.plot([pos, pos], [low, high], color=COLORS[i], lw=1)
        ax.axhline(0, color='0.45', ls=':', lw=1)
        ax.set_xticks(range(len(available)), [_budget_label(x, lang) for x in available])
        ax.set_xlabel(text['budget'])
        _decimal_ticks(ax, lang, x=False)
    axes[0].set_ylabel(text['probe_axis'])
    axes[1].legend(loc='best', fontsize=8.5)
    _finish(fig, out, 'dimer_probe', lang, preview)


def render(root, theory, out, phase, preview=False):
    root, out = Path(root), Path(out)
    if phase not in ('pilot', 'final'):
        raise ValueError('phase must be pilot or final')
    if phase == 'pilot' or preview:
        require_external_temporary(out)
    folders = {name: root/(name+'_pilot' if phase == 'pilot' else name)
               for name in ('calibrated', 'probe', 'window')}
    # Fail before creating any output if a required source is missing.
    for path in (theory, folders['calibrated']/'summary.json', folders['calibrated']/'manifest.json',
                 folders['probe']/'metrics.json', folders['window']/'summary.json'):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if not list(folders['calibrated'].glob('seed_*.npz')) or not list(folders['window'].glob('seed_*.npz')):
        raise ValueError('missing seed archives')
    payload = _json(Path(theory))
    out.mkdir(parents=True, exist_ok=False)
    apply_publication_style(font_size=9)
    plt.rcParams.update({'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
                         'lines.linewidth': 1.4, 'pdf.fonttype': 42})
    for lang in ('en', 'ru'):
        plot_limits(payload, out, lang, preview)
        plot_budget(folders['calibrated'], out, lang, preview)
        plot_forecast(folders['window'], out, lang, preview)
        plot_probe(folders['probe'], out, lang, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/dimer_readout_20261215'))
    parser.add_argument('--theory', type=Path, default=Path('notes/research_20261215/theory.json'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('pilot', 'final'))
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.root, args.theory, args.out, args.phase, args.preview)


if __name__ == '__main__':
    main()
