"""Export the matched learning-size study; no fitting or test-driven selection."""
import json
from pathlib import Path

import numpy as np

from scripts.render_kondo_physics_comparison import table
from src.persistence.json_io import write_json

ROOT=Path('experiments/results/kondo_initial_size_20261213')
ARMS=('control480','large3200','physics_control480','physics_large3200','median_control480','median_large3200')
LABELS=dict(control480='Transformer, 480',large3200='Transformer, 3200',
            physics_control480='Measured slope, 480',physics_large3200='Measured slope, 3200',
            median_control480='Train median, 480',median_large3200='Train median, 3200')
LABELS_RU=dict(control480='Transformer, 480',large3200='Transformer, 3200',
               physics_control480='Физическая оценка, 480',physics_large3200='Физическая оценка, 3200',
               median_control480='Медиана train, 480',median_large3200='Медиана train, 3200')


def aggregates(result):
    seeds=sorted({r['physical_seed'] for r in result['summaries']})
    output={}
    for arm in ARMS:
        output[arm]={}
        for metric in ('mae','r2','bias','cost3','overestimate_fraction'):
            vals=np.array([np.mean([r[metric] for r in result['summaries'] if r['arm']==arm and r['physical_seed']==s]) for s in seeds])
            output[arm][metric]=dict(mean=float(vals.mean()),physical_sd=float(vals.std(ddof=1)),per_cohort=vals.tolist())
    return output


def render():
    result=json.loads((ROOT/'results.json').read_text());data=aggregates(result)
    def cell(arm,key,digits=2):
        x=data[arm][key]
        return rf"${x['mean']:.{digits}f}\pm{x['physical_sd']:.{digits}f}$"
    seeds=sorted({c['physical_seed'] for c in result['contrasts']})
    models=sorted({c['model_seed'] for c in result['contrasts']})
    primary=[c for c in result['contrasts'] if c['other']=='physics_large3200']
    size=[c for c in result['contrasts'] if c['other']=='control480']
    for language in ('ru','en'):
        ru=language=='ru'
        labels=LABELS_RU if ru else LABELS
        summary_rows=[[labels[a],cell(a,'mae'),cell(a,'r2',3),cell(a,'bias'),cell(a,'cost3')] for a in ARMS]
        contrast_rows=[[str(seeds.index(c['physical_seed'])+1),str(models.index(c['model_seed'])+1),
                        ('Физическая оценка' if ru else 'Measured slope') if c['other']=='physics_large3200' else 'Transformer 480',
                        f"${c['delta_mae']:.2f}$",rf"$[{c['ci95'][0]:.2f},\ {c['ci95'][1]:.2f}]$"] for c in primary+size]
        headers=['Метод, train','MAE',r'$R^2$','Смещение',r'$C_3$'] if ru else ['Predictor, train','MAE',r'$R^2$','Bias',r'$C_3$']
        caption=('Общее начальное окно, validation и новые тестовые наборы. Среднее и SD по трём физическим наборам после усреднения метрик инициализаций внутри каждого набора.' if ru else
                 'Matched initial-window protocol, validation set and fresh test cohorts. Means and sample SDs across three physical cohorts after averaging metrics over initializations within each cohort.')
        summary=table(headers,summary_rows,caption,f'tab:initial_size_{language}')
        headers2=['Набор','Обучение','Контраст','Разность MAE',r'95\%-интервал'] if ru else ['Cohort','Init.','Control',r'$\Delta$MAE',r'95\% interval']
        caption2=('Парные разности MAE: сеть с 3200 обучающими траекториями минус указанный ориентир. 2000 пересэмплирований траекторий, условно по обученным сетям, без поправки на множественность.' if ru else
                  'Paired MAE differences: the larger network minus the indicated control. 2000 trajectory resamples conditional on fitted networks, without multiplicity adjustment.')
        pairs=table(headers2,contrast_rows,caption2,f'tab:initial_size_pairs_{language}')
        if not ru:
            summary=summary.replace(r'\begin{table}[htbp]',r'\begin{table*}[t]').replace(r'\end{table}',r'\end{table*}')
            pairs=pairs.replace(r'\begin{table}[htbp]',r'\begin{table*}[t]').replace(r'\end{table}',r'\end{table*}')
        Path('paper/kondo_initial_size_results_ru.tex' if ru else 'paper/paper_2/kondo_initial_size_summary.tex').write_text(summary)
        Path('paper/kondo_initial_size_pairs_ru.tex' if ru else 'paper/paper_2/kondo_initial_size_pairs.tex').write_text(pairs)
    write_json(ROOT/'summary.json',dict(aggregates=data,coverage=result['coverage'],contrasts=result['contrasts']))
    plot(result)


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.publication import apply_publication_style,save_publication_figure,PALETTE

    apply_publication_style(9);fig,axes=plt.subplots(1,2,figsize=(7.1,3.5))
    rows=result['summaries'];seeds=sorted({r['physical_seed'] for r in rows})
    models=sorted({r['model_seed'] for r in rows})
    for i,seed in enumerate(seeds):
        means=[np.mean([r['mae'] for r in rows if r['physical_seed']==seed and r['arm']==a]) for a in ('control480','large3200')]
        axes[0].plot([0,1],means,marker=('o','s','D')[i],color=PALETTE[i],label=f'Physical cohort {i+1}')
        for j,model in enumerate(models):
            c=next(c for c in result['contrasts'] if c['physical_seed']==seed and c['model_seed']==model and c['other']=='physics_large3200')
            axes[1].errorbar(c['delta_mae'],4*i+j,
                xerr=[[c['delta_mae']-c['ci95'][0]],[c['ci95'][1]-c['delta_mae']]],
                color=PALETTE[i],marker=('o','s','D')[j],markersize=4,elinewidth=1.3,capsize=3)
    axes[0].set_xticks([0,1],['480','3200'])
    axes[0].set(title='A  Fixed initial window',xlabel='Training trajectories',ylabel='Absolute-time MAE')
    axes[1].axvline(0,color='0.5',ls='--',lw=1)
    axes[1].set_yticks([4*i+1 for i in range(3)],[str(i+1) for i in range(3)])
    axes[1].set(title='B  Transformer vs. slope fit',xlabel='Difference in MAE (95% interval)',ylabel='Physical cohort')
    for j, marker in enumerate(('o', 's', 'D')):
        axes[1].plot([], [], color='0.25', marker=marker, linestyle='None',
                     markersize=4, label=f'Init. {j+1}')
    save_publication_figure(fig,ROOT/'initial_size_comparison.pdf')
    fig.savefig(ROOT/'initial_size_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':render()
