"""Identity versus log1p remaining time, through the common study stages."""
import argparse
from pathlib import Path
import torch
from src import pipeline, studies

ROOT=Path('experiments/results/kondo_target_comparison_20261212')
SEEDS=(20261220,20261221,20261222)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('stage',choices=('init','fit','freeze','test','summarize'))
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    args=p.parse_args();torch.set_num_threads(1)
    if args.stage=='init':
        data=pipeline.RecipeDataSpec('static/recipes/kondo_xxz_ml.json',n_trajectories=120)
        placeholder=pipeline.ArchiveDataSpec('')
        common=(('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),('dropout',0.))
        configs={a:pipeline.ExperimentConfig(placeholder,'transformer',epochs=100,
                    model_overrides=common+(('target_transform',a),)) for a in ('identity','log1p')}
        studies.initialize(args.out,source={s:Path(f'experiments/results/kondo_learning_curve_20261212/{s}/dataset.npz') for s in SEEDS},
            data_spec=data,configs=configs,test_seeds=dict(zip(SEEDS,(20261250,20261251,20261252))),
            implementation=['src/studies.py','src/pipeline.py','src/models/transformer.py','src/training/targets.py',__file__],
            baseline='identity',protect_time_bins=True)
    elif args.stage in ('fit','test'):
        (studies.fit if args.stage=='fit' else studies.evaluate)(args.out,args.seed)
    elif args.stage=='freeze':studies.freeze(args.out)
    else:print(studies.summarize(args.out))


if __name__=='__main__':main()
