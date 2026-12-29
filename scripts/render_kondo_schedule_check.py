"""Export only the saved fixed-schedule predictions; never train or select."""
import json
from pathlib import Path

import numpy as np

from scripts.render_kondo_physics_comparison import table
from src.persistence.json_io import write_json

ROOT = Path('experiments/results/kondo_schedule_check_20261213')
ARMS = ('raw', 'time', 'clock_ols', 'train_median', 'zero_remaining')
NAMES = dict(raw='Transformer', time='Transformer + time', clock_ols='Time only',
             train_median='Train median', zero_remaining='Zero remaining')


def physical_means(rows, arm, metric, observation_time=None):
    selected = [r for r in rows if r['arm']==arm and r['observation_time']==observation_time]
    seeds = sorted({r['physical_seed'] for r in selected})
    return np.array([np.mean([r[metric] for r in selected if r['physical_seed']==seed
                            and r[metric] is not None]) for seed in seeds])


def value(values):
    return rf'${np.mean(values):.2f}\pm{np.std(values, ddof=1):.2f}$'


def render(root=ROOT):
    result = json.loads((root/'results.json').read_text())
    rows = result['summaries']
    times = sorted({r['observation_time'] for r in rows if r['observation_time'] is not None})
    summary_rows = [[NAMES[arm], *[value(physical_means(rows, arm, metric)) for metric in
                                 ('remaining_mae', 'pre_event_mae', 'post_event_mae')]] for arm in ARMS]
    count_rows = []
    counts = []
    for time in times:
        unique = [r for r in rows if r['observation_time']==time and r['arm']=='time'
                  and r['model_seed']==20261220]
        count = {key:sum(r[key] for r in unique) for key in ('n_rows','n_pre_event','n_post_event','n_censored')}
        counts.append(count)
        count_rows.append([f'{time:g}', str(count['n_pre_event']), str(count['n_post_event']),
            str(count['n_censored']), value(physical_means(rows,'time','remaining_mae',time)),
            value(physical_means(rows,'clock_ols','remaining_mae',time))])
    contrasts = [r for r in result['contrasts'] if r['b']=='clock_ols']
    physical = sorted({r['physical_seed'] for r in contrasts})
    models = sorted({r['model_seed'] for r in contrasts})
    contrast_rows = [[str(physical.index(r['physical_seed'])+1), str(models.index(r['model_seed'])+1), f"${r['delta_mae']:.2f}$",
                      rf"$[{r['ci95'][0]:.2f},\ {r['ci95'][1]:.2f}]$"] for r in contrasts]
    outputs = {}
    for language in ('ru','en'):
        ru = language=='ru'
        captions = [
            'Оставшееся время при фиксированном расписании. Средние и SD по трём физическим наборам после усреднения метрик трёх инициализаций внутри каждого набора; SD не является доверительным интервалом.' if ru else
            'Fixed-schedule remaining-time MAE. Means and sample SDs across three physical cohorts, after averaging metrics over three initializations within each cohort. SD is not a confidence interval.',
            'Число окон до и после события и ошибки по времени наблюдения. Счётчики относятся к 600 физическим траекториям, а не к числу повторных прогнозов.' if ru else
            'Event strata and remaining-time MAEs by observation time. Counts refer to 600 physical trajectories, not repeated model evaluations.',
            'Основной контраст: Transformer со временем минус ориентир только по времени. Парные 95-процентные интервалы по траекториям условны по сетям, без поправки на множественные сравнения.' if ru else
            'Primary contrast: time-context Transformer minus time-only control. Paired 95% trajectory-bootstrap intervals are conditional on fitted networks, without multiplicity adjustment.']
        headers = [(['Метод','Все окна','До события','После события'] if ru else ['Predictor','All observed events','Before event','After event']),
                   (['Время','До','После','Ценз.','Сеть + время','Только время'] if ru else ['Time','Before','After','Censored','Network + time','Time only']),
                   (['Набор','Обучение','Разность MAE',r'95\%-интервал'] if ru else ['Cohort','Init.',r'$\Delta$MAE',r'95\% interval'])]
        labels = [f'tab:schedule_{kind}_{language}' for kind in ('summary','counts','contrasts')]
        blocks = [table(h, body, cap, label) for h,body,cap,label in
                  zip(headers,(summary_rows,count_rows,contrast_rows),[c.replace('%',r'\%') for c in captions],labels)]
        if not ru:
            blocks = [s.replace(r'\begin{table}[htbp]',r'\begin{table*}[t]').replace(r'\end{table}',r'\end{table*}') for s in blocks]
        outputs[language] = blocks
    Path('paper/kondo_schedule_results_ru.tex').write_text(''.join(outputs['ru']))
    Path('paper/paper_2/kondo_schedule_summary.tex').write_text(outputs['en'][0])
    Path('paper/paper_2/kondo_schedule_details.tex').write_text(''.join(outputs['en'][1:]))
    aggregates = {arm:{metric:dict(mean=float(np.mean(physical_means(rows,arm,metric))),
                 physical_sd=float(np.std(physical_means(rows,arm,metric),ddof=1)))
                 for metric in ('remaining_mae','pre_event_mae','post_event_mae','absolute_event_mae')}
                 for arm in ARMS}
    write_json(root/'summary.json',dict(aggregates=aggregates,counts=counts,times=times,
        primary_contrasts=contrasts, physical_n=600, repeated_model_predictions_are_not_new_trajectories=True))
    plot(root, rows, counts, times)


def plot(root, rows, counts, times):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.publication import apply_publication_style, save_publication_figure, PALETTE

    apply_publication_style(9)
    fig, axes = plt.subplots(1,2,figsize=(7.1,3.0))
    positions = np.arange(len(times))
    before = np.array([c['n_pre_event'] for c in counts])
    after = np.array([c['n_post_event'] for c in counts])
    censored = np.array([c['n_censored'] for c in counts])
    axes[0].bar(positions,before,color=PALETTE[0],label='Before event',edgecolor='white')
    axes[0].bar(positions,after,bottom=before,color=PALETTE[2],label='After event',edgecolor='white')
    axes[0].bar(positions,censored,bottom=before+after,color='0.5',label='Censored',edgecolor='white')
    for arm,colour,marker in [('raw',PALETTE[0],'o'),('time',PALETTE[1],'s'),
                              ('clock_ols',PALETTE[2],'D'),('zero_remaining','0.5','^')]:
        values = np.stack([physical_means(rows,arm,'remaining_mae',t) for t in times])
        axes[1].errorbar(positions,values.mean(axis=1),yerr=values.std(axis=1,ddof=1),
                         color=colour,marker=marker,label=NAMES[arm],capsize=2)
    for ax in axes:
        ax.set_xticks(positions,[f'{t:g}' for t in times])
        ax.set_xlabel('Scheduled observation time')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
    axes[0].set(title='A  All trajectories retained',ylabel='Physical trajectories',ylim=(0,640))
    axes[1].set(title='B  Future waiting-time error',ylabel='Remaining-time MAE')
    axes[0].legend(loc='upper right',fontsize=7.5)
    axes[1].legend(loc='upper right',fontsize=7.5)
    save_publication_figure(fig, root/'schedule_comparison.pdf')
    fig.savefig(root/'schedule_comparison.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    render()
