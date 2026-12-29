"""Publish the fixed-initial-window comparison without fitting or selecting."""
import json
from pathlib import Path

import numpy as np

from scripts.render_kondo_physics_comparison import table
from src.persistence.json_io import write_json

ROOT=Path('experiments/results/kondo_initial_window_20261213')
ARMS=('transformer','physical','median')
NAMES=dict(transformer='Transformer',physical='Measured slope',median='Train median')


def render():
    result=json.loads((ROOT/'results.json').read_text())
    rows=result['summaries'];seeds=sorted({r['physical_seed'] for r in rows})
    models=sorted({r['model_seed'] for r in rows})
    aggregates={}
    for arm in ARMS:
        aggregates[arm]={}
        for metric in ('mae','r2','bias','cost3','overestimate_fraction'):
            values=np.array([np.mean([r[metric] for r in rows if r['arm']==arm and r['physical_seed']==seed]) for seed in seeds])
            aggregates[arm][metric]=dict(mean=float(values.mean()),physical_sd=float(values.std(ddof=1)),per_cohort=values.tolist())
    def formatted(arm,key,digits=2):
        x=aggregates[arm][key]
        return rf"${x['mean']:.{digits}f}\pm{x['physical_sd']:.{digits}f}$"
    summary_rows=[[NAMES[a],formatted(a,'mae'),formatted(a,'r2',3),formatted(a,'bias'),formatted(a,'cost3')] for a in ARMS]
    pair_rows=[[str(seeds.index(c['physical_seed'])+1),str(models.index(c['model_seed'])+1),
                NAMES[c['other']],f"${c['delta_mae']:.2f}$",rf"$[{c['ci95'][0]:.2f},\ {c['ci95'][1]:.2f}]$"] for c in result['contrasts']]
    for language in ('ru','en'):
        ru=language=='ru'
        headers=['Метод','MAE',r'$R^2$','Смещение',r'$C_3$'] if ru else ['Predictor','MAE',r'$R^2$','Bias',r'$C_3$']
        caption=('Прогноз абсолютного времени по одному фиксированному начальному окну. Средние и SD по трём физическим наборам после усреднения метрик трёх инициализаций внутри каждого набора.' if ru else
                 'Absolute-time prediction from one prescribed initial window. Means and sample SDs across three physical cohorts after averaging metrics over three initializations within each cohort.')
        summary=table(headers,summary_rows,caption,f'tab:initial_window_{language}')
        headers2=(['Набор','Обучение','Ориентир','Разность MAE',r'95\%-интервал'] if ru else ['Cohort','Init.','Control',r'$\Delta$MAE',r'95\% interval'])
        caption2=('Парные разности MAE: Transformer минус ориентир; 2000 пересэмплирований траекторий при фиксированных сетях, без поправки на множественные сравнения.' if ru else
                  'Paired MAE differences: Transformer minus control, with 2000 trajectory resamples conditional on fitted networks and no multiplicity correction.')
        pairs=table(headers2,pair_rows,caption2,f'tab:initial_window_pairs_{language}')
        if not ru:
            summary=summary.replace(r'\begin{table}[htbp]',r'\begin{table*}[t]').replace(r'\end{table}',r'\end{table*}')
            pairs=pairs.replace(r'\begin{table}[htbp]',r'\begin{table*}[t]').replace(r'\end{table}',r'\end{table*}')
        Path('paper/kondo_initial_window_results_ru.tex' if ru else 'paper/paper_2/kondo_initial_window_summary.tex').write_text(summary)
        Path('paper/kondo_initial_window_pairs_ru.tex' if ru else 'paper/paper_2/kondo_initial_window_pairs.tex').write_text(pairs)
    write_json(ROOT/'summary.json',dict(aggregates=aggregates,contrasts=result['contrasts'],coverage=result['coverage']))
    plot(result)


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.publication import apply_publication_style,save_publication_figure,PALETTE

    apply_publication_style(9)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.0))
    rows=result['summaries'];seeds=sorted({r['physical_seed'] for r in rows})
    models=sorted({r['model_seed'] for r in rows})
    for i,seed in enumerate(seeds):
        means=[np.mean([r['mae'] for r in rows if r['physical_seed']==seed and r['arm']==a]) for a in ARMS]
        axes[0].plot(np.arange(3),means,marker=('o','s','D')[i],color=PALETTE[i],label=f'Physical cohort {i+1}')
        for j,model in enumerate(models):
            c=next(c for c in result['contrasts'] if c['physical_seed']==seed and c['model_seed']==model and c['other']=='physical')
            y=i*4+j
            axes[1].errorbar(c['delta_mae'],y,xerr=[[c['delta_mae']-c['ci95'][0]],[c['ci95'][1]-c['delta_mae']]],
                             color=PALETTE[i],marker=('o','s','D')[j],capsize=2)
    axes[0].set_xticks(range(3),[NAMES[a] for a in ARMS])
    axes[0].set(title='A  Fixed initial window',ylabel='Absolute-time MAE')
    axes[1].axvline(0,color='0.5',ls='--',lw=1)
    axes[1].set_yticks([i*4+1 for i in range(3)],[str(i+1) for i in range(3)])
    axes[1].set(title='B  Paired trajectory intervals',xlabel='Transformer minus measured-slope MAE',ylabel='Physical cohort')
    save_publication_figure(fig,ROOT/'initial_window_comparison.pdf')
    fig.savefig(ROOT/'initial_window_comparison.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':render()
