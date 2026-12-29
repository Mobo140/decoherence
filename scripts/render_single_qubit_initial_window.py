"""Export the prespecified single-qubit comparison without fitting or selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.render_kondo_physics_comparison import table
from scripts.single_qubit_initial_window import ROOT, SCENARIOS
from src.persistence.json_io import write_json

ARMS = ('physics', 'lstm_only', 'physics_feature', 'physics_lstm', 'median')
LABELS = {'physics': 'Measured decay fit', 'lstm_only': 'BiLSTM without estimate',
          'physics_feature': 'BiLSTM + estimate', 'physics_lstm': 'Residual BiLSTM',
          'median': 'Train median'}
RU = {'physics': 'Физическая оценка', 'lstm_only': 'BiLSTM без оценки',
      'physics_feature': 'BiLSTM с оценкой', 'physics_lstm': 'Остаточная BiLSTM',
      'median': 'Медиана train'}
PRIMARY = (('physics_feature', 'lstm_only'), ('physics_lstm', 'physics_feature'))


def aggregates(result):
    output = {}
    for scenario in SCENARIOS:
        rows = [r for r in result['summaries'] if r['scenario'] == scenario]
        seeds = sorted({r['physical_seed'] for r in rows})
        output[scenario] = {}
        for arm in ARMS:
            output[scenario][arm] = {}
            for metric in ('mae', 'r2', 'bias', 'cost3', 'overestimate_fraction'):
                values = np.array([np.mean([r[metric] for r in rows
                                   if r['arm'] == arm and r['physical_seed'] == seed]) for seed in seeds])
                output[scenario][arm][metric] = dict(mean=float(values.mean()),
                    physical_sd=float(values.std(ddof=1)), per_cohort=values.tolist())
    return output


def contrast_summary(result):
    rows = []
    for scenario in SCENARIOS:
        pairs = sorted({(c['a'], c['b']) for c in result['contrasts']})
        for a, b in pairs:
            selected = [c for c in result['contrasts'] if c['scenario'] == scenario and (c['a'], c['b']) == (a, b)]
            rows.append(dict(scenario=scenario, a=a, b=b, n=len(selected),
                mean_delta_mae=float(np.mean([c['delta_mae'] for c in selected])),
                n_negative=int(sum(c['delta_mae'] < 0 for c in selected)),
                n_ci_below_zero=int(sum(c['ci95'][1] < 0 for c in selected)),
                n_ci_above_zero=int(sum(c['ci95'][0] > 0 for c in selected)),
                n_ci_contains_zero=int(sum(c['ci95'][0] <= 0 <= c['ci95'][1] for c in selected))))
    return rows


def _article_float(text):
    return text.replace(r'\begin{table}[htbp]', r'\begin{table*}[t]').replace(r'\end{table}', r'\end{table*}')


def render():
    result = json.loads((ROOT/'results.json').read_text())
    data = aggregates(result)
    summary = contrast_summary(result)

    def cell(scenario, arm, metric, digits=2):
        x = data[scenario][arm][metric]
        return rf"${x['mean']:.{digits}f}\pm{x['physical_sd']:.{digits}f}$"

    for language in ('ru', 'en'):
        ru = language == 'ru'
        labels = RU if ru else LABELS
        headers = ['Сценарий', 'Метод', 'MAE', r'$R^2$', r'$C_3$'] if ru else ['Scenario', 'Predictor', 'MAE', r'$R^2$', r'$C_3$']
        rows = [[s, labels[a], cell(s, a, 'mae', 3), cell(s, a, 'r2', 3), cell(s, a, 'cost3', 3)]
                for s in SCENARIOS for a in ARMS]
        caption = ('Одно заранее заданное начальное окно, одинаковые конечностатистические измерения. Среднее и выборочное SD трёх новых физических наборов после усреднения метрик трёх инициализаций внутри набора.' if ru else
                   'One prescribed initial window and identical finite-shot measurements. Means and sample SDs over three fresh physical cohorts after averaging metrics over three initializations within each cohort.')
        body = table(headers, rows, caption, f'tab:single_initial_{language}')
        Path('paper/single_qubit_initial_summary_ru.tex' if ru else 'paper/paper_1/single_initial_summary.tex').write_text(body if ru else _article_float(body))
        headers = ['Сценарий', 'Метод', 'Смещение', r'Завышения, \%'] if ru else ['Scenario', 'Predictor', 'Bias', r'Overestimates, \%']
        rows = [[s, labels[a], cell(s, a, 'bias', 3),
                 f"${100*data[s][a]['overestimate_fraction']['mean']:.1f}$"] for s in SCENARIOS for a in ARMS]
        caption = ('Дополнительные показатели: смещение (среднее и SD физических наборов) и усреднённая доля завышений. Они не использовались для выбора по новому тесту.' if ru else
                   'Secondary measures: bias (physical-cohort mean and SD) and mean overestimation fraction. They do not select a model on the new test.')
        body = table(headers, rows, caption, f'tab:single_initial_bias_{language}')
        Path('paper/single_qubit_initial_bias_ru.tex' if ru else 'paper/paper_1/single_initial_bias.tex').write_text(body if ru else _article_float(body))
        validation_rows = []
        for scenario in SCENARIOS:
            selection = json.loads((ROOT/f'physical_selection_{scenario}.json').read_text())
            for candidate in selection['candidates']:
                name = ('Исходная' if ru else 'Original') if candidate['policy'] == 'legacy' else rf"Median, $R^2\geq{candidate['minimum_r2']:g}$"
                chosen = candidate == selection['selected']
                validation_rows.append([scenario, name, f"${candidate['validation_mae']:.3f}$",
                    f"${100*candidate['valid_fraction']:.1f}$", ('да' if ru else 'yes') if chosen else '--'])
        headers = ['Сценарий', 'Процедура', 'Validation MAE', r'Допустимые, \%', 'Выбрана'] if ru else ['Scenario', 'Procedure', 'Validation MAE', r'Valid, \%', 'Selected']
        caption = ('Все заранее заданные кандидаты физического ориентира. Выбор по validation выполнен до генерации нового теста; неустойчивые окна сохраняются с предусмотренной заменой.' if ru else
                   'All prespecified physical-control candidates. Selection uses validation before fresh test generation; unstable windows remain with the specified fallback.')
        body = table(headers, validation_rows, caption, f'tab:single_initial_validation_{language}')
        Path('paper/single_qubit_initial_validation_ru.tex' if ru else 'paper/paper_1/single_initial_validation.tex').write_text(body if ru else _article_float(body))
        for scenario in SCENARIOS:
            contrasts = [c for c in result['contrasts'] if c['scenario'] == scenario and (c['a'], c['b']) in PRIMARY]
            seeds = sorted({c['physical_seed'] for c in contrasts})
            models = sorted({c['model_seed'] for c in contrasts})
            rows = [[str(seeds.index(c['physical_seed'])+1), str(models.index(c['model_seed'])+1),
                     'Input' if c['a'] == 'physics_feature' else 'Residual', f"${c['delta_mae']:.3f}$",
                     rf"$[{c['ci95'][0]:.3f},\ {c['ci95'][1]:.3f}]$"] for c in contrasts]
            headers = ['Набор', 'Обучение', 'Контраст', r'$\Delta$MAE', r'95\%-интервал'] if ru else ['Cohort', 'Init.', 'Contrast', r'$\Delta$MAE', r'95\% interval']
            caption = (f'Сценарий {scenario}. Input: оценка на входе минус вариант без неё; Residual: остаточный выход минус оценка только на входе. 2000 парных пересэмплирований траекторий при фиксированных сетях, без поправки на множественность.' if ru else
                       f'Scenario {scenario}. Input: estimate as input minus without it; Residual: residual output minus estimate as input. 2000 paired trajectory resamples with fixed networks, without multiplicity adjustment.')
            body = table(headers, rows, caption, f'tab:single_initial_pairs_{scenario}_{language}')
            Path(f'paper/single_qubit_initial_pairs_{scenario}_ru.tex' if ru else f'paper/paper_1/single_initial_pairs_{scenario}.tex').write_text(body if ru else _article_float(body))
    write_json(ROOT/'summary.json', dict(aggregates=data, contrasts=summary, coverage=result['coverage']))
    plot(data)
    plot_contrasts(result)


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.publication import PALETTE, apply_publication_style, save_publication_figure

    apply_publication_style(9)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.4), sharey=True)
    titles = ('A  Constant damping', 'B  Variable damping', 'C  Variable dephasing')
    shown = ARMS[:-1]  # The train median is reported separately in the caption and table.
    for ax, scenario, title in zip(axes, SCENARIOS, titles):
        for i, arm in enumerate(shown):
            row = data[scenario][arm]['mae']
            ax.errorbar(row['mean'], 3-i, xerr=row['physical_sd'], color=PALETTE[i],
                        marker='o', markersize=3.5, elinewidth=1.5, capsize=3,
                        capthick=1.2, zorder=3)
            ax.plot(row['per_cohort'], [3-i-.18, 3-i, 3-i+.18], '|',
                    color=PALETTE[i], markersize=5, alpha=.65, zorder=2)
        lows = [data[scenario][arm]['mae']['mean'] - data[scenario][arm]['mae']['physical_sd'] for arm in shown]
        highs = [data[scenario][arm]['mae']['mean'] + data[scenario][arm]['mae']['physical_sd'] for arm in shown]
        pad = (max(highs)-min(lows))*.13
        ax.set(title=title, xlabel='Absolute-time MAE', xlim=(max(0,min(lows)-pad),max(highs)+pad))
        ax.set_yticks(range(4), [LABELS[a] for a in reversed(shown)])
    fig.subplots_adjust(bottom=.22)
    save_publication_figure(fig, ROOT/'single_initial_comparison.pdf')
    fig.savefig(ROOT/'single_initial_comparison.png', dpi=180, bbox_inches='tight')


def plot_contrasts(result):
    """Display every prespecified paired contrast, retaining intervals crossing zero."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from src.visualization.publication import PALETTE, apply_publication_style, save_publication_figure

    apply_publication_style(9)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 4.1), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        rows = [r for r in result['contrasts'] if r['scenario'] == scenario]
        seeds = sorted({r['physical_seed'] for r in rows})
        models = sorted({r['model_seed'] for r in rows})
        for group, pair in enumerate(PRIMARY):
            selected = [r for r in rows if (r['a'], r['b']) == pair]
            for row in selected:
                cohort = seeds.index(row['physical_seed'])
                init = models.index(row['model_seed'])
                y = 20 - group*11 - cohort*3-init
                lo, hi = row['ci95']; delta = row['delta_mae']
                ax.errorbar(delta, y, xerr=[[delta-lo], [hi-delta]],
                            color=PALETTE[cohort], marker=('o','s','D')[init],
                            markersize=3, capsize=2, elinewidth=1)
        ax.axvline(0, color='.4', linestyle='--', linewidth=1)
        ax.axhline(10.5, color='.8', linewidth=.7)
        ax.set(title=f'Scenario {scenario}', xlabel='Difference in MAE')
        ax.set_yticks([16,5], ['Estimate input\nminus without', 'Residual output\nminus input'])
    fig.legend(handles=[Line2D([], [], color=PALETTE[i], linewidth=2, label=f'Cohort {i+1}') for i in range(3)],
               loc='upper center', ncol=3, bbox_to_anchor=(.6,1.08), frameon=False)
    save_publication_figure(fig, ROOT/'single_initial_contrasts.pdf')
    fig.savefig(ROOT/'single_initial_contrasts.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    render()
