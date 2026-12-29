"""Render completed, frozen comparisons into report and article tables.

This script consumes saved predictions and summaries; it never fits a model,
selects a hypothesis or reads unfinished study results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation import stats


def load(path):
    return json.loads(Path(path).read_text())


def pm(values, digits=3):
    mean, sd = stats.mean_std([float(v) for v in values])
    return rf'${mean:.{digits}f}\pm{sd:.{digits}f}$'


def interval(bounds, digits=3):
    return rf'$[{bounds[0]:.{digits}f},\,{bounds[1]:.{digits}f}]$'


def table(caption, label, headers, rows, *, wide=False):
    kind = 'table*' if wide else 'table'
    columns = '|' + '|'.join('c' for _ in headers) + '|'
    placement = 't' if wide else '!htbp'
    text = [rf'\begin{{{kind}}}[{placement}]', r'\centering', rf'\caption{{{caption}}}',
            rf'\label{{{label}}}', r'\small', r'\setlength{\tabcolsep}{4pt}',
            rf'\begin{{tabular}}{{{columns}}}', r'\hline', ' & '.join(headers) + r' \\', r'\hline']
    for row in rows:
        text.extend([' & '.join(str(x) for x in row) + r' \\', r'\hline'])
    return '\n'.join(text + [r'\end{tabular}', rf'\end{{{kind}}}', ''])


def e5_tables(root):
    data = load(root / 'summary.json')['results']
    protocol = load(root / 'protocol.json')
    seeds = protocol['seeds']
    if (protocol['n_per'] != 800 or protocol['split'] != [.7,.1,.2]
            or protocol['epochs'] != 100 or protocol['recon_epochs'] != 80):
        raise ValueError('This manuscript template describes the frozen 800-trajectory E5 protocol.')
    results = [load(root / str(s) / 'results.json') for s in seeds]
    rows = []
    intervals = []
    counts = []
    for item in data:
        f = item['fraction']
        def values(method, metric):
            return [r[metric] for result in results for r in result['rows']
                    if r['method']==method and r['window_fraction']==f]
        rows.append([f'{f:.2f}', pm(values('direct_physics_lstm','r2')),
                     pm(values('inverse_gamma_reconstruct','r2')),
                     pm(values('direct_physics_lstm','mae')),
                     pm(values('inverse_gamma_reconstruct','mae'))])
        intervals.append([f'{f:.2f}'] + [interval(r['ci95']) for r in item['paired']])
        ns = []
        for seed in seeds:
            with np.load(root / str(seed) / f'{f:.2f}_direct_physics_lstm.npz') as p:
                ns.append((int(p['train_trajectories']),int(p['test_trajectories'])))
        counts.append([f'{f:.2f}'] + [f'{a}/{b}' for a,b in ns])
    ru = table('Прямой прогноз и восстановление скорости: среднее и выборочное '
        'стандартное отклонение по трём независимым повторам. '
        'MAE выражена в единицах времени моделирования.', 'tab:e5_matched',
        ['$f$', '$R^2$, прямой', '$R^2$, обратный', 'MAE, прямой', 'MAE, обратный'], rows)
    ru += table('Парные 95-процентные интервалы для разности MAE прямого и обратного '
        'методов. Отрицательная разность соответствует меньшей ошибке прямого метода. '
        'Интервалы условны по обученным моделям, без поправки на множественные сравнения.',
        'tab:e5_matched_intervals', ['$f$']+[f'Повтор {i+1}' for i in range(len(seeds))], intervals)
    ru += table('Число допустимых обучающих/тестовых физических траекторий для каждой '
        'номинальной длины окна.', 'tab:e5_matched_counts',
        ['$f$']+[f'Повтор {i+1}' for i in range(len(seeds))], counts)
    en = table('Direct time regression and supervised rate reconstruction. Mean $\\pm$ '
        'sample standard deviation across three independent physical/training repeats; '
        'MAE is in simulation time units.', 'tab:e5_matched',
        ['$f$', 'Direct $R^2$', 'Inverse $R^2$', 'Direct MAE', 'Inverse MAE'], rows, wide=True)
    en += table('Paired 95\\% trajectory-bootstrap intervals for direct minus inverse MAE. '
        'Intervals are conditional on fitted predictors, with no multiplicity correction.',
        'tab:e5_matched_intervals', ['$f$']+[f'Repeat {i+1}' for i in range(len(seeds))], intervals, wide=True)
    return ru, en, data, protocol


def render_e5(root):
    ru_tables, en_tables, data, p = e5_tables(root)
    n = p['n_per']
    first_test = ', '.join(str(r['n_test_trajectories']) for r in data[0]['paired'])
    last_test = ', '.join(str(r['n_test_trajectories']) for r in data[-1]['paired'])
    last_train = []
    for seed in p['seeds']:
        with np.load(root / str(seed) / f"{data[-1]['fraction']:.2f}_direct_physics_lstm.npz") as archive:
            last_train.append(str(int(archive['train_trajectories'])))
    last_train_text = ', '.join(last_train)
    differences = [r['delta_mae_direct_minus_inverse'] for x in data for r in x['paired']]
    resolved = sum(r['ci95'][1] < 0 for x in data for r in x['paired'])
    total = len(differences)
    fallbacks = sum(r['inverse_fallbacks'] for x in data for r in x['paired'])
    positive = sum(d<0 for d in differences)
    ru = rf'''\section{{Прямая и обратная задачи}}
\label{{sec:e5}}

\paragraph{{Вопрос.}} Сравниваются непосредственный прогноз $T_2$ и двухшаговый
прогноз: оценка коэффициентов скорости $\gamma(t)$, затем решение уравнения
Линдблада с этой скоростью. Это численный контроль для сценария B с точными
ансамблевыми наблюдаемыми, а не эксперимент с конечными измерениями.
Он не является воспроизведением внешней работы по восстановлению динамики.

\paragraph{{Данные и обучение.}} В каждом из трёх независимых повторов
генерируются {n} однокубитных траекторий с амплитудным затуханием и
скоростью, заданной полиномом Бернштейна. Разбиение 70/10/20\,\% выполняется по траекториям;
цензурированные и слишком короткие случаи исключаются. По одной траектории
отбирается не более пяти окон. Их длительность равна
$W=\max(5,\operatorname{{round}}(f\widetilde T_{{2,\rm pilot}}/\Delta t))$
шагов, где $\Delta t=0.1$, а $\widetilde T_{{2,\rm pilot}}$ --- медиана
на отдельной пилотной выборке из 20 траекторий. Номинальная доля $f$
не означает, что известна длительность жизни конкретной тестовой системы.
Окна расположены в случайных допустимых позициях до пересечения порога;
результат относится к этому условному распределению.

Прямой метод --- BiLSTM с физической оценкой и обучаемой поправкой.
Обратный метод --- полносвязная сеть с двумя скрытыми слоями 256 и 128,
GELU, dropout 0.1 и положительным выходом Softplus. Она получает то же окно
и известный момент $t_{{\rm obs}}$, а при обучении --- пять истинных
Bernstein-коэффициентов только своих обучающих траекторий. Соответствие
окна и конфигурации задаётся явным идентификатором траектории.
Нормировка оценивается по train. Для прямого метода предел составляет
100 эпох с прежней ранней остановкой; для обратного --- 80 эпох,
AdamW~\cite{{LoshchilovHutter2019}} с шагом $10^{{-3}}$ и
Huber-потеря~\cite{{Huber1964}} с параметром 0.5.
Архитектуры, обучающие цели и вычислительные бюджеты различаются;
сравнение относится к этим двум процедурам.

Оба прогноза ограничиваются интервалом
$[t_{{\rm obs}},\max(t_{{\rm obs}},M)]$, где $M$ --- максимальный обучающий
$T_2$. При отказе обратного решателя используется медиана обучающих меток,
без удаления тестовых окон. Всего таких замен: {fallbacks}.

{ru_tables}
\paragraph{{Статистика и результат.}} На одинаковых тестовых окнах
прямой метод имеет меньшую MAE в {positive} из {total} сравнений.
В {resolved} сравнениях верхняя граница парного интервала ниже нуля.
Бутстреп~\cite{{Efron1993}} включает 2000 пересэмплирований целых тестовых траекторий при
фиксированных обученных моделях. Разброс между повторами и эти интервалы
описывают разные источники неопределённости.

Это сравнение конкретных процедур не устанавливает превосходство
над всеми методами восстановления
генератора. Для известного полиномиального семейства вопрос единственности
восстановления следует отличать от численной обусловленности и точности
обучения. Само сравнение не доказывает нехватку информации в окне.
'''
    en = rf'''\subsection{{Direct prediction and rate reconstruction}}
\label{{sec:e5_matched}}

We compare direct time regression with an explicitly supervised two-stage
baseline on scenario B. Each of three independent repeats generates {n}
trajectories, split 70/10/20\% by trajectory. Exact ensemble observables
are used; this is a numerical control rather than a finite-shot or
single-record experiment. Censored and too-short trajectories are excluded. At $f={data[0]['fraction']:.2f}$ the eligible test counts
are {first_test}; at $f={data[-1]['fraction']:.2f}$ they are {last_test},
with {last_train_text} training trajectories, respectively. Comparisons
across $f$ therefore also reflect changes in the eligible cohort.
At most five eligible pre-crossing windows are drawn per trajectory.
The window length is $\max(5,\operatorname{{round}}(f\widetilde T_{{2,\rm pilot}}/0.1))$
steps, with the pilot median estimated from 20 separate trajectories.
The nominal fraction $f$ does not use a test trajectory's lifetime.

The direct predictor is the physics-residual BiLSTM. The inverse predictor
is an MLP with hidden widths 256 and 128, GELU, dropout 0.1 and positive
Softplus outputs, trained on the five true Bernstein coefficients of its
training trajectories. It receives the same window and known observation
time. Explicit trajectory IDs associate windows with source configurations;
test rate coefficients are never used as supervision. Scaling is trained
on training rows only. The direct predictor has a 100-epoch ceiling and
the established early-stopping rule; the inverse MLP uses 80 epochs of
AdamW at $10^{{-3}}$, with Huber parameter 0.5. Architectures, objectives
and compute budgets differ, so this comparison concerns these procedures,
not the entire class of inverse methods or a reproduction of another paper.

Both outputs obey $[t_{{\rm obs}},\max(t_{{\rm obs}},M)]$, with $M$ the
largest training time. Inverse solver failures fall back to the median
training label without dropping rows; there were {fallbacks} such cases.
The normalized one-qubit coherence threshold is independent of the random
initial state's nonzero coherence in this amplitude-damping setting.

{en_tables}
Direct MAE is lower in {positive} of {total} paired comparisons;
{resolved} intervals have upper endpoints below zero. Each interval uses
2000 whole-trajectory resamples~\cite{{Efron1993}} conditional on the fitted predictors.
The sample standard deviation across repeats is reported separately.
This comparison does not establish a ranking against all
generator-reconstruction methods.
Uniqueness for a known polynomial family must be distinguished from
numerical conditioning and learning error; this comparison does not
prove that the window lacks the information required for reconstruction.
'''
    # Pack the two short tables on a float page without stretching their gap.
    ru = (r'\begingroup'+'\n'+r'\makeatletter'+'\n'
          +r'\setlength{\@fptop}{0pt}'+'\n'
          +r'\setlength{\@fpsep}{18pt}'+'\n'
          +r'\setlength{\@fpbot}{0pt plus 1fil}'+'\n'
          +r'\makeatother'+'\n'+ru+r'\clearpage'+'\n'+r'\endgroup'+'\n')
    Path('paper/e5_matched_comparison_ru.tex').write_text(ru)
    Path('paper/paper_1/e5_matched_comparison.tex').write_text(en)


def plot_large(root, data, n_train):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.publication import PALETTE, apply_publication_style

    apply_publication_style(9)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    seeds = [int(s) for s in data['protocol']['source']]
    for i, seed in enumerate(seeds):
        rows = {r['arm']: r for r in data['test'] if r['seed']==seed}
        large = rows['large']
        color = PALETTE[i]
        a.plot([0, 1], [rows['control560']['mae'], large['mae']],
               '-o', color=color, markersize=4, label=f'Repeat {i+1}')
        lo, hi = large['delta_mae_ci']
        b.hlines(i+1, lo, hi, color=color, linewidth=2)
        b.plot(large['delta_mae'], i+1, 'o', color=color, markersize=4)
    a.set(xticks=[0, 1], xticklabels=['560', str(n_train)],
          xlabel='Training trajectories', ylabel='Test MAE (time units)',
          title='A  Same held-out trajectories', xlim=(-.15, 1.15))
    a.legend(fontsize=8, loc='best')
    a.grid(axis='y', alpha=.15)
    b.axvline(0, color='.5', linestyle='--', linewidth=1)
    b.set(yticks=[1, 2, 3], yticklabels=['1', '2', '3'], ylim=(.5, 3.5),
          xlabel='Full minus control MAE (time units)', ylabel='Training repeat',
          title='B  Paired 95% trajectory intervals')
    b.grid(axis='x', alpha=.15)
    fig.tight_layout(w_pad=2.2)
    for extension in ('png', 'pdf'):
        fig.savefig(root / f'large_training_comparison.{extension}', dpi=300,
                    bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def render_large(root):
    data = load(root / 'study/results.json')
    audit = load(root / 'dataset_audit.json')
    counts = audit['eligible_trajectories']
    seeds = [int(s) for s in data['protocol']['source']]
    rows, paired = [], []
    for arm, label in [('control560','560'),('large',str(counts['train']))]:
        test = [r for r in data['test'] if r['arm']==arm]
        validation = [r for r in data['selection']['validation'] if r['arm']==arm]
        rows.append([label, f"{np.mean([r['mae'] for r in validation]):.2f}",
            pm([r['mae'] for r in test],2),pm([r['r2'] for r in test]),
            pm([r['weighted_cost'] for r in test],2)])
    for seed in seeds:
        r = next(r for r in data['test'] if r['seed']==seed and r['arm']=='large')
        paired.append([str(seeds.index(seed)+1), f"{r['delta_mae']:.2f}",interval(r['delta_mae_ci'],2)])
    # Summaries are descriptive across training seeds on ONE common test pool.
    captions = dict(ru='Вложенные обучающие наборы при одном общем тесте. '
        'Среднее и выборочное стандартное отклонение относятся к трём обучениям, '
        'а не к трём независимым тестовым ансамблям.',
        en='Nested training sets evaluated on one shared held-out ensemble. '
        'Means and sample standard deviations are across three training repeats, '
        'not three independent physical test ensembles.')
    tab_ru = table(captions['ru'],'tab:kondo_large_training',
        ['Train','Validation MAE','Test MAE','Test $R^2$','$C_3$'],rows)
    tab_en = table(captions['en'],'tab:kondo_large_training',
        ['Train','Validation MAE','Test MAE','Test $R^2$','$C_3$'],rows,wide=True)
    tab_ru += table('Разность MAE большого и малого обучающих наборов и парный '
        '95-процентный интервал по общим тестовым траекториям. Интервалы условны '
        'по обученным моделям, без поправки на множественные сравнения.',
        'tab:kondo_large_paired',['Обучение',r'$\Delta\mathrm{MAE}$',r'95\% интервал'],paired)
    tab_en += table('Large minus control MAE and paired 95\\% whole-trajectory '
        'bootstrap intervals on the shared test set; conditional on fitted '
        'models, with no multiplicity correction.','tab:kondo_large_paired',
        ['Repeat',r'$\Delta\mathrm{MAE}$',r'95\% interval'],paired,wide=True)
    larger = [r for r in data['test'] if r['arm']=='large']
    wins = sum(r['delta_mae']<0 for r in larger)
    resolved = sum(r['delta_mae_ci'][1]<0 for r in larger)
    generated = len(audit['trajectories'])
    excluded = {k:sum(r['excluded']==k for r in audit['trajectories']) for k in ('censored','too_short')}
    common_ru = rf'''Сгенерированы {generated} независимых физических траекторий
XXZ-системы с прежними Kondo--Davies-каналами и OU-модуляцией.
Из регрессии исключены цензурированные случаи ({excluded['censored']}) и
слишком короткие траектории ({excluded['too_short']}). Допустимые наборы
содержат {counts['train']} обучающих, {counts['val']} проверочных и
{counts['test']} тестовых траекторий. Сохранены пятнадцать измеренных
средних, 1000 повторов на каждую из девяти настроек, окно в 20 моментов
и не более пяти окон на траекторию с разрывом не менее 20 шагов.
Физические параметры среды и точная матрица плотности не являются входами.

Обычный Transformer имеет один слой энкодера ширины 32, две головы
внимания, полносвязный блок ширины 64 и нулевой dropout. Используются только
Huber-потеря регрессии, AdamW с шагом $10^{{-3}}$, размер пакета 32 и предел
100 эпох с прежней ранней остановкой. Для каждого из трёх обучений
контрольные 560 траекторий выбираются как вложенное подмножество полного
train; validation и test общие. Нормировки и верхняя граница прогноза
оцениваются по своему train. Поэтому сравнивается влияние объёма данных
на весь обучающий конвейер, включая оценку масштабов и границы выхода.
Число градиентных обновлений при одинаковом пределе эпох различается.

Выбор объёма по средней validation-MAE фиксируется до оценки test.
Три обучения используют один и тот же физический ансамбль; у контроля
меняются подвыборка и случайность обучения, у полного набора --- только
случайность обучения. Усредняются метрики отдельных сетей, а не их прогнозы.
Тестовые {counts['test']} траекторий нельзя считать тремя независимыми
наборами или утраивать их число. Парные интервалы используют 2000
пересэмплирований целых общих тестовых траекторий, условно по обученным сетям.
'''
    ru = rf'''\section{{Расширение обучающей выборки}}
\label{{sec:kondo_large_training}}

\paragraph{{Вопрос и протокол.}} Проверяется, улучшает ли увеличение
объёма обучения прогноз при прежних измерениях, цели и архитектуре.
{common_ru}
{tab_ru}
\paragraph{{Результат.}} MAE полного набора ниже контроля в {wins} из трёх
обучений; в {resolved} из трёх условных интервалов верхняя граница ниже нуля.
Это сравнение относится к одному физическому разбиению. Значения MAE из
других серий с другими тестами не образуют общую кривую улучшения.
'''
    en = rf'''\subsection{{Larger training ensemble}}
\label{{sec:kondo_large_training}}

A frozen comparison tests data volume at fixed measurement and model
specifications. Of {generated} generated XXZ Kondo trajectories,
{excluded['censored']} censored and {excluded['too_short']} too-short cases
are excluded. Eligible trajectory counts are {counts['train']} training,
{counts['val']} validation and {counts['test']} test. The fifteen finite-shot
Pauli means, 1000 repetitions per each of nine settings, window length 20
and maximum five windows with minimum gap 20 are unchanged.
The ordinary Transformer has one encoder layer of width 32, two attention
heads, feed-forward width 64 and zero dropout. Huber regression alone,
AdamW at $10^{{-3}}$, batch size 32, the 100-epoch ceiling and the established
early-stopping rule are fixed. The 560-trajectory control is nested within
the full training pool in each repeat. Feature scales and prediction caps
are estimated from each arm's own training rows; thus the comparison
concerns the full training procedure, with different gradient-update counts.

All three fits share one physical validation/test ensemble. The control
repeats vary the nested subset and training randomness; full-data repeats
vary training randomness only. Metrics, rather than predictions, are
averaged. There are {counts['test']} physical test trajectories, not three
times that number. Data-volume selection uses mean validation MAE before
test evaluation; intervals use 2000 paired whole-trajectory resamples
conditional on fitted networks.

{tab_en}
Full-data MAE is lower in {wins} of three training repeats, and {resolved}
intervals have upper endpoints below zero. This concerns one physical
split. Absolute scores from earlier studies on different test ensembles
must not be interpreted as a common improvement curve.
'''
    control_windows = []
    cap_hits = {'control560':0, 'large':0}
    above_caps = 0
    for seed in seeds:
        val = {r['arm']:r for r in data['selection']['validation'] if r['seed']==seed}
        control_windows.append(val['control560']['train_windows'])
        with np.load(root / 'study' / str(seed) / 'test_predictions.npz') as predictions:
            for arm in cap_hits:
                cap = val[arm]['prediction_cap']
                cap_hits[arm] += int(np.sum(predictions[arm] >= cap-1e-7))
                above_caps += int(np.sum(predictions['actual'] > cap))
    control_window_text = ', '.join(str(n) for n in control_windows)
    write_audit = dict(control_training_windows=control_windows,
                      cap_hits=cap_hits, comparisons_above_training_caps=above_caps)
    (root / 'report_audit.json').write_text(json.dumps(write_audit,indent=2)+'\n')

    extra_rows = []
    for arm, label in [('control560','560'),('large',str(counts['train']))]:
        rows = [r for r in data['test'] if r['arm']==arm]
        extra_rows.append([label, pm([r['trajectory_equal_mae'] for r in rows],2),
            pm([r['by_time'][3]['mae'] for r in rows],2),
            pm([100*r['over_rate'] for r in rows],1)])
    ru += table('Дополнительные показатели на том же тесте. Равный вес траекторий '
        'означает усреднение сначала внутри траектории, затем между траекториями. '
        'Верхний квартиль задан по полному обучающему пулу и общий для обоих вариантов.',
        'tab:kondo_large_details',['Train','MAE по траекториям','MAE верхнего квартиля',r'Завышения, \%'],extra_rows)
    en += table('Additional metrics on the same test. Equal-trajectory MAE first '
        'averages errors within each trajectory. The upper-quartile boundary is '
        'defined by the full training pool and common to both arms.',
        'tab:kondo_large_details',['Train','Equal-trajectory MAE','Upper-quartile MAE',r'Overestimates, \%'],extra_rows,wide=True)
    ru += rf'''
Большой train содержит {audit['windows']['train']} окон, validation ---
{audit['windows']['val']}, test --- {audit['windows']['test']}. В контроле
число обучающих окон составляет {control_window_text}. Проверка меток
относительно границы каждой обученной сети даёт {above_caps} превышений.
Число прогнозов на верхней границе: {cap_hits['control560']} у контроля и
{cap_hits['large']} у полного train. Само насыщение выхода не объясняет
общий выигрыш.

\begin{{figure}}[t]
\centering
\includegraphics[width=\textwidth]{{../{root}/large_training_comparison.pdf}}
\caption{{Слева --- парные MAE для вложенных обучающих наборов. Справа ---
разность ошибок полного и контрольного наборов с условными 95-процентными
интервалами по общим тестовым траекториям. Каждый цвет соответствует
одному обучению; все цвета используют один и тот же тест.}}
\label{{fig:kondo_large_training}}
\end{{figure}}
'''
    en += rf'''
There are {audit['windows']['train']} full-training windows,
{audit['windows']['val']} validation windows and {audit['windows']['test']}
test windows; control training-window counts are {control_window_text}.
There are {above_caps} cases of a test label exceeding the corresponding
model's training cap. Cap-hit counts are {cap_hits['control560']} control
forecasts and {cap_hits['large']} full-data forecasts. Output saturation
itself does not explain the overall gain.

\begin{{figure*}}[t]
\centering
\includegraphics[width=.98\textwidth]{{../../{root}/large_training_comparison.pdf}}
\caption{{Paired MAEs (left) and full-minus-control MAE with conditional
95\% trajectory-bootstrap intervals (right). Colors identify training
repeats on one shared held-out ensemble.}}
\label{{fig:kondo_large_training}}
\end{{figure*}}
'''

    plot_large(root, data, counts['train'])
    Path('paper/kondo_large_training_ru.tex').write_text(ru)
    Path('paper/paper_2/kondo_large_training.tex').write_text(en)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('study', choices=('e5','large'))
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    (render_e5 if args.study=='e5' else render_large)(args.root)


if __name__ == '__main__': main()
