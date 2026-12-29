"""Absolute T2 forecast from a fixed initial prefix, with fresh held-out cohorts."""
import argparse
import dataclasses
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from scripts import kondo_schedule_check as transfer
from src import pipeline, reproducibility, studies
from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import load_dataset
from src.data.dataset import Dataset
from src.data.kondo_physics_features import KondoPhysicsFeatures, PAULI_NAMES
from src.data.scheduled_windows import ObservationSchedule
from src.evaluation import metrics, stats
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore

ROOT = Path('experiments/results/kondo_initial_window_20261213')
SCRIPT = Path('scripts/kondo_initial_window.py')
MODEL_SEEDS = (20261350, 20261351, 20261352)
TEST_SEEDS = (20261341, 20261342, 20261343)
SPLIT_SEED = 20261339
SCHEDULE = ObservationSchedule((20.,), 20)


def make_development(source):
    """Use a time-only row selector and label-independent group splits."""
    design = transfer.read_design(source)
    parts, train, val = [], [], []
    offset = 0
    for cohort, seed in enumerate(design['physical_seeds']):
        data = transfer.load_cohort(source, seed, design)
        idx = np.flatnonzero(data['times']==20.)
        if len(idx)!=200 or len(np.unique(data['trajectory_id'][idx]))!=200:
            raise ValueError('Need one fixed initial window per development trajectory.')
        parts.append({k:v[idx] for k,v in data.items()})
        order = np.random.default_rng(np.random.SeedSequence(SPLIT_SEED, spawn_key=(cohort,))).permutation(200)
        train.extend((offset+order[:160]).tolist())
        val.extend((offset+order[160:]).tolist())
        offset += 200
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    absolute = data['crossing'].astype(np.float32)
    time = data['times'].astype(np.float32)
    return Dataset(sequences=data['windows'].astype(np.float32), t_obs=time,
        t_decoh_abs=absolute, remaining_time=absolute-time,
        risk_labels=(absolute-time<=1.).astype(np.float32),
        train_idx=np.asarray(train), val_idx=np.asarray(val), test_idx=np.array([],dtype=int),
        feature_names=list(PAULI_NAMES), metadata=dict(dt=1.,fixed_initial_window=True),
        censored=data['censored'], trajectory_id=np.arange(len(time)), context={})


def physical_prediction(windows, time, settings):
    feature = KondoPhysicsFeatures(n_shots=1000, time_horizon=800., minimum_r2=settings['minimum_r2'])
    context = feature.transform(windows, PAULI_NAMES, time, 1.)
    valid = context[:,8].astype(bool)
    prediction = np.where(valid, context[:,6], settings['median'])
    return np.clip(prediction, time, np.maximum(time, settings['cap'])), valid


def initialize(root):
    root.mkdir(parents=True, exist_ok=False)
    ds = make_development(transfer.ROOT)
    if ds.censored.any():
        raise ValueError('Censored development needs a censor-aware training loss; no exact imputation is allowed.')
    save_dataset(root/'development.npz', ds, {})
    recipe = json.loads((transfer.ROOT/'recipe.json').read_text())
    write_json(root/'recipe.json', recipe)
    settings = dict(median=float(np.median(ds.t_decoh_abs[ds.train_idx])),
                    cap=float(ds.t_decoh_abs[ds.train_idx].max()))
    candidates = []
    for threshold in (0., .7):
        options = dict(settings,minimum_r2=threshold)
        pred, valid = physical_prediction(ds.sequences[ds.val_idx],ds.t_obs[ds.val_idx],options)
        candidates.append(dict(**options,validation_mae=float(np.mean(np.abs(pred-ds.t_decoh_abs[ds.val_idx]))),
                               validation_valid_fraction=float(valid.mean())))
    write_json(root/'physical_selection.json', dict(candidates=candidates,
        selected=min(candidates,key=lambda x:x['validation_mae'])))
    files = sorted(Path('src').rglob('*.py'))+[SCRIPT,Path('notes/kondo_initial_window_protocol_20261213.md'),
        root/'development.npz',root/'recipe.json',root/'physical_selection.json']
    write_json(root/'design.json',dict(model_seeds=MODEL_SEEDS,physical_seeds=TEST_SEEDS,
        n_test_per_cohort=200,t_obs=20.,window_length=20,n_train=480,n_validation=120,
        implementation_sha256={str(p):studies.digest(p) for p in files},
        source_development=str(transfer.ROOT),
        acquisition='One initial window at fixed time 20 for every trajectory; no T2-dependent eligibility.',
        target='Absolute T2, with signed T2-20 training targets. Predictions constrained to [20,max_train_T2].',
        censoring='Preserve all rows; no exact imputation for censored events. Development censoring causes an explicit stop.',
        selection='One fixed Transformer configuration; early stopping uses validation only. Physical R2 gate chosen among 0 and .7 by validation MAE.',
        primary='Transformer minus selected measured-slope approximation MAE',
        secondary='Transformer minus training median MAE',
        uncertainty='2000 paired whole-trajectory bootstraps per physical cohort and model initialization; no multiplicity correction.',
        environment=reproducibility.environment_info()))
    for p in sorted(Path('src').rglob('*.py'))+[SCRIPT]:
        out=root/'source_snapshot'/p
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,out)
    (root/'.gitignore').write_text('development.npz\nchunks/\nsource_snapshot/\nmodels/\n*.log\n')


def read_design(root):
    design=json.loads((root/'design.json').read_text())
    for name,digest in design['implementation_sha256'].items():
        if studies.digest(name)!=digest:
            raise ValueError(f'Frozen prefix protocol changed: {name}')
    return design


def fit(root, seed):
    design=read_design(root)
    if seed not in design['model_seeds']:
        raise ValueError('Unknown model seed.')
    result=root/f'validation_{seed}.json'
    if result.exists():
        raise FileExistsError('This training repeat is already complete.')
    ds=load_dataset(root/'development.npz')
    cfg=pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(str(root/'development.npz')),'transformer',
        epochs=100,model_overrides=(('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),
                                    ('dropout',0.),('risk_weight',0.)))
    model=pipeline.fit_model(cfg,ds,seed)
    score,pred=pipeline.validation_scores(model,ds)
    PickleModelStore(root/'models').save(model,str(seed))
    np.savez_compressed(root/f'validation_predictions_{seed}.npz',predicted=pred,
                         actual=ds.t_decoh_abs[ds.val_idx],trajectory_id=ds.trajectory_id[ds.val_idx])
    write_json(result,dict(seed=seed,metrics=score))
    print(seed,score,flush=True)


def freeze(root):
    design=read_design(root)
    for seed in design['model_seeds']:
        if not (root/f'validation_{seed}.json').exists():
            raise ValueError('All training repeats must finish before testing.')
    files=list((root/'models').iterdir())+[root/f'validation_{s}.json' for s in design['model_seeds']]
    path=root/'frozen_models.json'
    if path.exists():
        raise FileExistsError('Models already frozen.')
    write_json(path,{str(p):studies.digest(p) for p in files})


def verify_models(root):
    for name,digest in json.loads((root/'frozen_models.json').read_text()).items():
        if studies.digest(name)!=digest:
            raise ValueError('Weights changed after validation freeze.')


def generate(root, seed):
    design=read_design(root);verify_models(root)
    if seed not in design['physical_seeds']:
        raise ValueError('Unknown physical seed.')
    recipe=load_recipe(root/'recipe.json')
    folder=root/'chunks'/str(seed);folder.mkdir(parents=True,exist_ok=True)
    for start in range(0,200,10):
        path=folder/f'{start:04d}.npz'
        if path.exists():
            continue
        runs=runner.run(recipe,200,seed,cache_dir=None,indices=range(start,start+10))
        rows=[]
        for run in runs:
            if tuple(run.observations.series)!=PAULI_NAMES or run.target is None:
                raise ValueError('Unexpected measurement contract.')
            x=np.column_stack([run.observations.series[k] for k in PAULI_NAMES])
            w,t=SCHEDULE.extract(run.observations.times,x)
            rows.append((w[0],float(t[0]),run.target.time,run.target.censored,
                         run.index,float(run.observations.times[-1])))
        names=('windows','times','crossing','censored','trajectory_id','end')
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,**{name:np.asarray([row[i] for row in rows]) for i,name in enumerate(names)})
        tmp.replace(path)
        print(f'{seed}: {start+10}/200',flush=True)
    write_json(folder/'manifest.json',{str(p):studies.digest(p) for p in sorted(folder.glob('*.npz'))})


def _score(actual,pred):
    error=pred-actual
    return dict(mae=float(np.mean(np.abs(error))),r2=float(metrics.r2(actual,pred)),
        bias=float(error.mean()),cost3=float(np.mean(3*np.maximum(error,0)+np.maximum(-error,0))),
        overestimate_fraction=float(np.mean(error>0)))


def evaluate(root):
    design=read_design(root);verify_models(root)
    if (root/'results.json').exists():
        raise FileExistsError('Held-out evaluation already complete.')
    settings=json.loads((root/'physical_selection.json').read_text())['selected']
    summaries,contrasts,coverage=[],[],[]
    store=PickleModelStore(root/'models')
    for seed in design['physical_seeds']:
        folder=root/'chunks'/str(seed)
        manifest=json.loads((folder/'manifest.json').read_text())
        for name,digest in manifest.items():
            if studies.digest(name)!=digest:raise ValueError('Test chunk changed.')
        chunks=[]
        for start in range(0,200,10):
            with np.load(folder/f'{start:04d}.npz') as ar:chunks.append({k:ar[k] for k in ar.files})
        data={k:np.concatenate([p[k] for p in chunks]) for k in chunks[0]}
        known=~data['censored'];early=known&(data['crossing']<=20.)
        assert len(data['times'])==200 and len(np.unique(data['trajectory_id']))==200
        assert np.all(data['times']==20.)
        physical,valid=physical_prediction(data['windows'],data['times'],settings)
        median=np.clip(np.full(200,settings['median']),20.,settings['cap'])
        coverage.append(dict(physical_seed=seed,n_total=200,n_censored=int((~known).sum()),
            n_early=int(early.sum()),valid_physical_fraction=float(valid.mean()),
            n_true_above_training_cap=int((known&(data['crossing']>settings['cap'])).sum())))
        resamples=stats.group_resample_indices(data['trajectory_id'],2000,np.random.default_rng(seed))
        for model_seed in design['model_seeds']:
            model=store.load(str(model_seed))
            prediction=np.asarray([model.predict(w,float(t),1.).t_decoh_predicted
                                   for w,t in zip(data['windows'],data['times'])])
            predictions=dict(transformer=prediction,physical=physical,median=median)
            for name,pred in predictions.items():
                summaries.append(dict(physical_seed=seed,model_seed=model_seed,arm=name,
                    n_scored=int(known.sum()),n_cap_hits=int(np.isclose(pred,settings['cap']).sum()),
                    censored_shortfall=(float(np.mean(np.maximum(data['end'][~known]-pred[~known],0)))
                                         if (~known).any() else None),
                    **(_score(data['crossing'][known],pred[known]) if known.any() else {})))
            for other in ('physical','median'):
                delta=np.abs(prediction-data['crossing'])-np.abs(predictions[other]-data['crossing'])
                boot=[float(np.mean(delta[r][known[r]])) for r in resamples if known[r].any()]
                contrasts.append(dict(physical_seed=seed,model_seed=model_seed,other=other,
                    delta_mae=float(np.mean(delta[known])) if known.any() else None,
                    ci95=stats.percentile_interval(np.asarray(boot)) if boot else None))
            np.savez_compressed(root/f'predictions_{seed}_{model_seed}.npz',**predictions,
                                 **{k:data[k] for k in ('crossing','times','censored','trajectory_id')})
            print('evaluated',seed,model_seed,flush=True)
    write_json(root/'results.json',dict(summaries=summaries,contrasts=contrasts,coverage=coverage,
        target='Absolute T2, one prescribed initial window, no event-dependent row selection.'))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('init','fit','freeze','generate','evaluate'))
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int)
    a=parser.parse_args();torch.set_num_threads(1)
    if a.stage=='init':initialize(a.out)
    elif a.stage=='fit':fit(a.out,a.seed)
    elif a.stage=='freeze':freeze(a.out)
    elif a.stage=='generate':generate(a.out,a.seed)
    else:evaluate(a.out)


if __name__=='__main__':main()
