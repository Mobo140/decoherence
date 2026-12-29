"""Frozen measured-physics ablation on common Kondo development and fresh test data."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from src import pipeline, reproducibility, studies
from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import load_dataset
from src.data.recipe_streaming import concatenate, window_chunk
from src.data.kondo_physics_features import PAULI_NAMES
from src.evaluation import stats
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore

ROOT=Path('experiments/results/kondo_physics_comparison_20261213')
SOURCE=Path('experiments/results/kondo_large_training_20261213/dataset.npz')
SEEDS=(20261220,20261221,20261222)
TEST_SEED=20261320
CONTRASTS=(('physics','time'),('residual','physics'),('time','raw'),('residual','raw'))
FILES=('src/models/transformer.py','src/models/physics_transformer.py',
       'src/data/kondo_physics_features.py','src/models/registry.py','src/persistence/stores.py',
       'src/pipeline.py','src/studies.py','src/training/loop.py','src/training/standardize.py',
       'src/blocks/runner.py','src/blocks/observe.py','src/blocks/channels.py',
       'src/physics/kondo_bath.py','src/data/recipe_streaming.py','src/data/recipe_dataset.py',
       'src/data/windows.py',__file__)


def initialize(root):
    root.mkdir(parents=True,exist_ok=False)
    recipe=json.loads(Path('experiments/results/kondo_large_training_20261213/recipe.json').read_text())
    write_json(root/'recipe.json',recipe)
    spec=pipeline.RecipeDataSpec(str(root/'recipe.json'),n_trajectories=400,train_ratio=0.,val_ratio=0.)
    write_json(root/'design.json',dict(source=str(SOURCE),source_sha256=studies.digest(SOURCE),
        seeds=SEEDS,test_seed=TEST_SEED,test_spec=dataclasses.asdict(spec),
        implementation_sha256={f:studies.digest(f) for f in FILES},
        stage='fresh common held-out archive generated before fitting, never scored before validation freeze',
        primary_contrast='physics minus time-control MAE',contrasts=CONTRASTS,
        observation='Same fifteen finite-shot Pauli windows. Linear inversion, no PSD projection; L1 coherence has shot-noise bias.',
        basis='Fixed np.linalg.eigh(XX+YY+ZZ); positive J changes only scale; no hidden trajectory Hamiltonian.',
        approximation='OLS log-coherence fit, SE quality proxy, r2>=0.7, decay>1e-6; known 800-unit proxy cap; no true initial coherence.',
        capacity='Time/features/residual share parameter count and initial encoder/head weights. Raw is the unchanged ordinary model; counts reported.',
        inference='One common fresh physical test of 400, shared by three training repeats; not 1200 independent test trajectories.',
        selection='Minimum mean validation MAE, 100 epochs per arm, no learning-rate search.',
        uncertainty='2000 paired whole-trajectory bootstrap resamples conditional on fitted models, no multiplicity correction.',
        environment=reproducibility.environment_info()))
    (root/'.gitignore').write_text('fresh_test.npz\ntest_chunks/\nstudy/*/models/\n*.log\n')


def design(root):
    p=json.loads((root/'design.json').read_text())
    for path,digest in p['implementation_sha256'].items():
        if studies.digest(path)!=digest:raise ValueError(f'Implementation changed after freeze: {path}')
    if studies.digest(SOURCE)!=p['source_sha256']:raise ValueError('Development source changed.')
    return p


def generate_test(root):
    p=design(root);spec=pipeline.RecipeDataSpec(**p['test_spec'])
    recipe=load_recipe(Path(spec.recipe));out=root/'test_chunks';out.mkdir(exist_ok=True)
    parts=[]
    for start in range(0,400,20):
        path=out/f'{start:04d}.npz'
        if path.exists():
            ds=load_dataset(path)
        else:
            runs=runner.run(recipe,400,TEST_SEED,indices=range(start,start+20))
            ds,_=window_chunk(spec,runs,TEST_SEED)
            temporary=path.with_name(path.stem+'.partial.npz')
            save_dataset(temporary,ds,{});temporary.replace(path)
        parts.append(ds)
        print(f'fresh test generated {start+20}/400',flush=True)
    ds=concatenate(parts,{'dt':1.,'test_seed':TEST_SEED})
    ds=dataclasses.replace(ds,trajectory_id=ds.trajectory_id+4000)
    if len(ds.train_idx) or len(ds.val_idx) or tuple(ds.feature_names)!=PAULI_NAMES:
        raise ValueError('Fresh held-out schema or roles changed.')
    temporary=root/'fresh_test.partial.npz'
    save_dataset(temporary,ds,{});temporary.replace(root/'fresh_test.npz')
    write_json(root/'test_manifest.json',dict(archive_sha256=studies.digest(root/'fresh_test.npz'),
        n_trajectories=len(np.unique(ds.trajectory_id)),n_windows=len(ds.sequences),test_seed=TEST_SEED,trajectory_id_offset=4000))


def prepare(root):
    p=design(root)
    common=(('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),('dropout',0.),('risk_weight',0.))
    arms={'raw':pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(''),'transformer',epochs=100,model_overrides=common)}
    for arm,mode in [('time','time'),('physics','features'),('residual','residual')]:
        arms[arm]=pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(''),'physics_transformer',epochs=100,
            model_overrides=common+(('physics_mode',mode),('n_shots',1000),('time_horizon',800.)))
    studies.initialize(root/'study',source={s:SOURCE for s in SEEDS},
        data_spec=pipeline.RecipeDataSpec(**p['test_spec']),configs=arms,
        test_seeds={s:TEST_SEED for s in SEEDS},implementation=list(FILES),baseline='raw',
        test_source={s:root/'fresh_test.npz' for s in SEEDS})


def evaluate(root,seed):
    # Inspect schema only after frozen selection; never use the old 400 test rows.
    heldout=studies.fresh_test(root/'study',seed)
    development=studies.development(root/'study',seed)
    if heldout.feature_names!=development.feature_names:
        raise ValueError('Training and test observation schemas differ.')
    studies.evaluate(root/'study',seed)


def summarize(root):
    p=design(root);studies.summarize(root/'study');contrasts=[];counts=[]
    for seed in SEEDS:
        with np.load(root/'study'/str(seed)/'test_predictions.npz') as predictions:
            actual=predictions['actual'];groups=predictions['trajectory_id']
            resamples=stats.group_resample_indices(groups,2000,np.random.default_rng(seed))
            for a,b in CONTRASTS:
                delta=np.abs(predictions[a]-actual)-np.abs(predictions[b]-actual)
                contrasts.append(dict(seed=seed,a=a,b=b,delta_mae=float(delta.mean()),
                    ci95=stats.percentile_interval(np.array([delta[r].mean() for r in resamples]))))
        store=PickleModelStore(root/'study'/str(seed)/'models')
        for arm in ('raw','time','physics','residual'):
            model=store.load(arm)
            counts.append(dict(seed=seed,arm=arm,n_parameters=sum(x.numel() for x in model.net.parameters())))
    write_json(root/'contrasts.json',dict(contrasts=contrasts,parameter_counts=counts,
        primary=p['primary_contrast'],shared_test=True,n_boot=2000,multiplicity='none'))
    result=json.loads((root/'study/results.json').read_text())
    print(json.dumps(result['summary'],indent=2),flush=True)
    print(json.dumps(contrasts,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('init','generate','prepare','fit','freeze','test','summarize'))
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    a=parser.parse_args();torch.set_num_threads(1)
    if a.stage=='init':initialize(a.out)
    elif a.stage=='generate':generate_test(a.out)
    elif a.stage=='prepare':prepare(a.out)
    elif a.stage=='fit':studies.fit(a.out/'study',a.seed)
    elif a.stage=='freeze':studies.freeze(a.out/'study')
    elif a.stage=='test':evaluate(a.out,a.seed)
    else:summarize(a.out)


if __name__=='__main__':main()
