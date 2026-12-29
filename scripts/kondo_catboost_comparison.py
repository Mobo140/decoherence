"""One tabular baseline, with a regression-only neural control and common measurements."""
import argparse
from pathlib import Path
import torch
from src import pipeline,studies
from src.persistence.json_io import write_json
from importlib.metadata import version

SEEDS=(20261220,20261221,20261222)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('stage',choices=('init','fit','freeze','test','summarize'))
    p.add_argument('--out',type=Path,default=Path('experiments/results/kondo_catboost_comparison_20261212'))
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    args=p.parse_args();torch.set_num_threads(1)
    if args.stage=='init':
        data=pipeline.RecipeDataSpec('static/recipes/kondo_xxz_ml.json',n_trajectories=120)
        placeholder=pipeline.ArchiveDataSpec('')
        common=(('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),('dropout',0.))
        configs={a:pipeline.ExperimentConfig(placeholder,'transformer',epochs=100,
                    model_overrides=common+(('risk_weight',beta),))
                 for a,beta in [('transformer_bce',1.),('transformer_regression',0.)]}
        configs.update({f'catboost_depth{depth}':pipeline.ExperimentConfig(
            placeholder,'catboost',epochs=1000,learning_rate=.03,
            model_overrides=(('depth',depth),)) for depth in (4,6)})
        catboost_version=version('catboost')
        studies.initialize(args.out,source={s:Path(f'experiments/results/kondo_learning_curve_20261212/{s}/dataset.npz') for s in SEEDS},
            data_spec=data,configs=configs,test_seeds=dict(zip(SEEDS,(20261260,20261261,20261262))),
            implementation=['src/studies.py','src/pipeline.py','src/models/transformer.py','src/models/catboost.py','src/training/targets.py',__file__],
            baseline='transformer_bce')
        write_json(args.out/'environment.json',dict(catboost=catboost_version,torch=torch.__version__,
            note='All regression losses use training-standardized remaining time; CatBoost has no auxiliary BCE.'))
    elif args.stage in ('fit','test'):
        (studies.fit if args.stage=='fit' else studies.evaluate)(args.out,args.seed)
    elif args.stage=='freeze':studies.freeze(args.out)
    else:print(studies.summarize(args.out))


if __name__=='__main__':main()
