"""Matched 480/3200 learning-size comparison with one label-independent prefix."""
import argparse
import dataclasses
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from scripts import kondo_initial_window as initial
from src import pipeline, reproducibility, studies
from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import load_dataset
from src.data.dataset import Dataset
from src.data.kondo_physics_features import PAULI_NAMES
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore
from src.evaluation import stats

ROOT=Path('experiments/results/kondo_initial_size_20261213')
SCRIPT=Path('scripts/kondo_initial_size.py')
DEV_SEED=20261353
SPLIT_SEED=20261354
TEST_SEEDS=(20261360,20261361,20261362)
MODEL_SEEDS=initial.MODEL_SEEDS
ARMS=('control480','large3200')


def initialize(root):
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'recipe.json',json.loads((initial.ROOT/'recipe.json').read_text()))
    paths=sorted(Path('src').rglob('*.py'))+[SCRIPT,Path('scripts/kondo_initial_window.py'),
        Path('scripts/kondo_schedule_check.py'),Path('scripts/kondo_physics_comparison.py'),
        Path('notes/kondo_initial_size_protocol_20261213.md'),initial.ROOT/'development.npz',root/'recipe.json']
    write_json(root/'design.json',dict(implementation_sha256={str(p):studies.digest(p) for p in paths},
        development_seed=DEV_SEED,split_seed=SPLIT_SEED,model_seeds=MODEL_SEEDS,test_seeds=TEST_SEEDS,
        acquisition='One prefix 0..19 at known time20, in all splits, no target-dependent eligibility.',
        source_development=str(initial.ROOT/'development.npz'),n_additional_development=3000,
        sizes=[480,3200],n_validation=400,n_test_per_cohort=200,
        primary='large3200 minus physics_large3200 MAE',
        secondary='large3200 minus control480 and median_large3200 MAE',
        uncertainty='2000 paired whole-trajectory bootstraps per physical cohort and model initialization; no multiplicity correction.',
        training='Same Transformer configuration and epoch ceiling; own-train scales/caps and different update counts.',
        environment=reproducibility.environment_info()))
    for p in sorted(Path('src').rglob('*.py'))+[SCRIPT,Path('scripts/kondo_initial_window.py'),Path('scripts/kondo_schedule_check.py'),Path('scripts/kondo_physics_comparison.py')]:
        out=root/'source_snapshot'/p;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out)
    (root/'.gitignore').write_text('development_chunks/\ntest_chunks/\nsource_snapshot/\ndevelopment.npz\nmodels/\n*.log\n')


def read(root):
    design=json.loads((root/'design.json').read_text())
    for name,digest in design['implementation_sha256'].items():
        if studies.digest(name)!=digest:raise ValueError(f'Frozen size protocol changed: {name}')
    return design


def _generate(root,folder,n,seed,start,stop):
    if start%10 or stop%10 or not 0<=start<stop<=n:
        raise ValueError('Chunk ranges must be aligned multiples of ten inside the ensemble.')
    recipe=load_recipe(root/'recipe.json');folder.mkdir(parents=True,exist_ok=True)
    for first in range(start,stop,10):
        path=folder/f'{first:04d}.npz'
        if path.exists():continue
        runs=runner.run(recipe,n,seed,cache_dir=None,indices=range(first,first+10))
        rows=[]
        for run in runs:
            if tuple(run.observations.series)!=PAULI_NAMES or run.target is None:
                raise ValueError('Measurement/label schema changed.')
            x=np.column_stack([run.observations.series[k] for k in PAULI_NAMES])
            w,t=initial.SCHEDULE.extract(run.observations.times,x)
            rows.append((w[0],float(t[0]),run.target.time,run.target.censored,
                         run.index,float(run.observations.times[-1])))
        names=('windows','times','crossing','censored','trajectory_id','end')
        temporary=path.with_suffix('.partial.npz')
        np.savez_compressed(temporary,**{name:np.asarray([row[i] for row in rows]) for i,name in enumerate(names)})
        temporary.replace(path)
        write_json(path.with_suffix('.json'),dict(sha256=studies.digest(path),seed=seed,first=first,n=10))
        print(f'{seed}: {first+10}/{n}',flush=True)


def generate_development(root,start,stop):
    p=read(root);_generate(root,root/'development_chunks',p['n_additional_development'],p['development_seed'],start,stop)


def _load(folder,n):
    parts=[]
    for first in range(0,n,10):
        path=folder/f'{first:04d}.npz'
        record=json.loads(path.with_suffix('.json').read_text())
        if studies.digest(path)!=record['sha256']:raise ValueError('Input shard changed.')
        with np.load(path) as ar:parts.append({k:ar[k] for k in ar.files})
    data={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    if not np.array_equal(data['trajectory_id'],np.arange(n)) or not np.all(data['times']==20.):
        raise ValueError('Need one prescribed initial window per distinct trajectory.')
    return data


def prepare(root):
    p=read(root)
    if (root/'development.npz').exists():raise FileExistsError('Development already frozen.')
    old=load_dataset(Path(p['source_development']));new=_load(root/'development_chunks',3000)
    if old.censored.any() or new['censored'].any():
        raise ValueError('Censored development requires a censor-aware training loss, not event imputation.')
    order=np.random.default_rng(p['split_seed']).permutation(3000)+len(old.sequences)
    train=np.concatenate([old.train_idx,order[:2720]])
    val=np.concatenate([old.val_idx,order[2720:]])
    absolute=np.concatenate([old.t_decoh_abs,new['crossing']]).astype(np.float32)
    obs=np.concatenate([old.t_obs,new['times']]).astype(np.float32)
    ds=Dataset(sequences=np.concatenate([old.sequences,new['windows']]).astype(np.float32),
        t_obs=obs,t_decoh_abs=absolute,remaining_time=absolute-obs,
        risk_labels=(absolute-obs<=1).astype(np.float32),train_idx=train,val_idx=val,test_idx=np.array([],int),
        feature_names=list(PAULI_NAMES),metadata=dict(dt=1.,control_train_indices=old.train_idx.tolist()),
        context={},censored=np.zeros(len(obs),bool),trajectory_id=np.arange(len(obs)))
    settings={}
    for arm in ARMS:
        selected=arm_dataset(ds,arm);idx=selected.train_idx
        base=dict(median=float(np.median(ds.t_decoh_abs[idx])),cap=float(ds.t_decoh_abs[idx].max()))
        candidates=[]
        for threshold in (0.,.7):
            candidate=dict(base,minimum_r2=threshold)
            pred,valid=initial.physical_prediction(ds.sequences[val],ds.t_obs[val],candidate)
            candidates.append(dict(**candidate,validation_mae=float(np.mean(np.abs(pred-absolute[val]))),
                                   validation_valid_fraction=float(valid.mean())))
        settings[arm]=dict(candidates=candidates,selected=min(candidates,key=lambda x:x['validation_mae']))
    save_dataset(root/'development.npz',ds,{})
    write_json(root/'physical_selection.json',settings)
    write_json(root/'development_manifest.json',dict(dataset_sha256=studies.digest(root/'development.npz'),
        physical_selection_sha256=studies.digest(root/'physical_selection.json'),
        n_total=len(obs),n_train=len(train),n_control=len(old.train_idx),n_validation=len(val)))


def arm_dataset(ds,arm):
    if arm not in ARMS:raise ValueError('Unknown training arm.')
    return dataclasses.replace(ds,train_idx=np.asarray(ds.metadata['control_train_indices'],dtype=int)) if arm=='control480' else ds


def development(root):
    read(root);manifest=json.loads((root/'development_manifest.json').read_text())
    for name,key in [('development.npz','dataset_sha256'),('physical_selection.json','physical_selection_sha256')]:
        if studies.digest(root/name)!=manifest[key]:raise ValueError('Development changed after preparation.')
    return load_dataset(root/'development.npz')


def fit(root,seed):
    p=read(root)
    if seed not in p['model_seeds']:raise ValueError('Unknown model seed.')
    if (root/f'validation_{seed}.json').exists():raise FileExistsError('Repeat already complete.')
    ds=development(root);store=PickleModelStore(root/'models');scores=[]
    for arm in ARMS:
        data=arm_dataset(ds,arm)
        cfg=pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(str(root/'development.npz')),'transformer',epochs=100,
            model_overrides=(('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),('dropout',0.),('risk_weight',0.)))
        started=perf_counter();model=pipeline.fit_model(cfg,data,seed);seconds=perf_counter()-started
        score,pred=pipeline.validation_scores(model,data)
        store.save(model,f'{arm}_{seed}')
        np.savez_compressed(root/f'validation_predictions_{arm}_{seed}.npz',predicted=pred,
                             actual=ds.t_decoh_abs[ds.val_idx],trajectory_id=ds.trajectory_id[ds.val_idx])
        scores.append(dict(arm=arm,n_train=len(data.train_idx),n_val=len(data.val_idx),seconds=seconds,**score))
        print(seed,arm,score,flush=True)
    write_json(root/f'validation_{seed}.json',dict(seed=seed,rows=scores))


def freeze(root):
    p=read(root);development(root)
    for seed in p['model_seeds']:
        if not (root/f'validation_{seed}.json').exists():raise ValueError('All fits required before test.')
    files=list((root/'models').iterdir())+[root/f'validation_{s}.json' for s in p['model_seeds']]
    files += [root/'development.npz',root/'physical_selection.json',root/'development_manifest.json']
    if (root/'frozen_models.json').exists():raise FileExistsError('Already frozen.')
    write_json(root/'frozen_models.json',{str(f):studies.digest(f) for f in files})


def verify_models(root):
    for name,digest in json.loads((root/'frozen_models.json').read_text()).items():
        if studies.digest(name)!=digest:raise ValueError('Frozen models or data changed.')


def generate_test(root,seed):
    p=read(root);verify_models(root)
    if seed not in p['test_seeds']:raise ValueError('Unknown held-out seed.')
    _generate(root,root/'test_chunks'/str(seed),200,seed,0,200)


def evaluate(root):
    p=read(root);verify_models(root)
    if (root/'results.json').exists():raise FileExistsError('Test already evaluated.')
    settings={k:v['selected'] for k,v in json.loads((root/'physical_selection.json').read_text()).items()}
    store=PickleModelStore(root/'models');summaries=[];contrasts=[];coverage=[]
    for seed in p['test_seeds']:
        d=_load(root/'test_chunks'/str(seed),200);known=~d['censored']
        controls={}
        for arm in ARMS:
            pred,valid=initial.physical_prediction(d['windows'],d['times'],settings[arm]);controls['physics_'+arm]=pred
            controls['median_'+arm]=np.clip(np.full(200,settings[arm]['median']),20.,settings[arm]['cap'])
            coverage.append(dict(physical_seed=seed,arm=arm,n=200,n_early=int((known&(d['crossing']<=20)).sum()),
                n_censored=int((~known).sum()),n_above_cap=int((known&(d['crossing']>settings[arm]['cap'])).sum()),
                valid_physical_fraction=float(valid.mean())))
        resamples=stats.group_resample_indices(d['trajectory_id'],2000,np.random.default_rng(seed))
        for model_seed in p['model_seeds']:
            predictions=dict(controls)
            for arm in ARMS:
                model=store.load(f'{arm}_{model_seed}')
                predictions[arm]=np.array([model.predict(w,float(t),1.).t_decoh_predicted for w,t in zip(d['windows'],d['times'])])
            for name,pred in predictions.items():
                arm='control480' if name.endswith('control480') else 'large3200'
                summaries.append(dict(physical_seed=seed,model_seed=model_seed,arm=name,n_scored=int(known.sum()),
                    n_cap_hits=int(np.isclose(pred,settings[arm]['cap']).sum()),
                    censored_shortfall=(float(np.mean(np.maximum(d['end'][~known]-pred[~known],0))) if (~known).any() else None),
                    **(initial._score(d['crossing'][known],pred[known]) if known.any() else {})))
            for other in ('physics_large3200','control480','median_large3200'):
                delta=np.abs(predictions['large3200']-d['crossing'])-np.abs(predictions[other]-d['crossing'])
                boot=[float(delta[r][known[r]].mean()) for r in resamples if known[r].any()]
                contrasts.append(dict(physical_seed=seed,model_seed=model_seed,other=other,
                    delta_mae=float(delta[known].mean()) if known.any() else None,
                    ci95=stats.percentile_interval(np.array(boot)) if boot else None))
            np.savez_compressed(root/f'predictions_{seed}_{model_seed}.npz',**predictions,
                                 **{k:d[k] for k in ('crossing','times','censored','trajectory_id')})
            print('evaluated',seed,model_seed,flush=True)
    write_json(root/'results.json',dict(summaries=summaries,contrasts=contrasts,coverage=coverage))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('init','generate-development','prepare','fit','freeze','generate-test','evaluate'))
    parser.add_argument('--out',type=Path,default=ROOT);parser.add_argument('--seed',type=int)
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=3000)
    a=parser.parse_args();torch.set_num_threads(1)
    if a.stage=='init':initialize(a.out)
    elif a.stage=='generate-development':generate_development(a.out,a.start,a.stop)
    elif a.stage=='prepare':prepare(a.out)
    elif a.stage=='fit':fit(a.out,a.seed)
    elif a.stage=='freeze':freeze(a.out)
    elif a.stage=='generate-test':generate_test(a.out,a.seed)
    else:evaluate(a.out)


if __name__=='__main__':main()
