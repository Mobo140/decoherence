"""Frozen study stages built on pipeline.ExperimentConfig and Dataset.

This module owns experiment bookkeeping, not a second model/data registry.
Selection consumes validation only; fresh tests require a frozen selection.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src import pipeline
from src.blocks.cli import save_dataset
from src.data.archives import load_dataset
from src.evaluation import backtest, stats
from src.evaluation.asymmetric import timing_errors
from src.evaluation.selection import select_validation
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize(root, *, source, data_spec, configs, test_seeds, implementation,
               baseline, n_boot=2000, protect_time_bins=False, comparison_groups=None,
               test_source=None):
    """Freeze all hypotheses, sources, budgets and source-code hashes."""
    groups=comparison_groups or {}
    if test_source is not None and set(test_source) != set(source):
        raise ValueError('Held-out archive sources must cover every training repeat.')
    if groups:
        members=[a for arms in groups.values() for a in arms]
        if (not all(groups.values()) or len(members)!=len(set(members))
                or set(members)!=set(configs) or baseline not in configs):
            raise ValueError('Comparison groups must partition all arms and include the baseline.')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('Study already exists.')
    write_json(root/'protocol.json',dict(
        source={str(s):str(p) for s,p in source.items()},
        source_sha256={str(s):digest(p) for s,p in source.items()},
        data_spec=dataclasses.asdict(data_spec),recipe_sha256=digest(data_spec.recipe),
        configs={arm:dataclasses.asdict(c) for arm,c in configs.items()},
        test_seeds={str(s):int(test_seeds[s]) for s in source},
        implementation_sha256={p:digest(p) for p in implementation},
        baseline=baseline,n_boot=n_boot,protect_time_bins=protect_time_bins,
        comparison_groups=groups,
        test_source={str(s):str(p) for s,p in (test_source or {}).items()},
        test_source_sha256={str(s):digest(p) for s,p in (test_source or {}).items()},
        selection='minimum mean validation MAE in physical time units',
        time_bin_rule='if enabled: upper training quartile MAE no worse than baseline; lowest quartile MAE <= 1.10 baseline',
        sampling='pre-crossing eligible windows; censored trajectories excluded from regression'))


def read(root):
    root=Path(root);p=json.loads((root/'protocol.json').read_text())
    for path,h in p['implementation_sha256'].items():
        if digest(path)!=h:raise ValueError(f'Implementation changed after freeze: {path}')
    if digest(p['data_spec']['recipe'])!=p['recipe_sha256']:
        raise ValueError('Recipe changed after freeze.')
    return p


def development(root,seed):
    p=read(root);path=p['source'][str(seed)]
    if digest(path)!=p['source_sha256'][str(seed)]:raise ValueError('Source archive changed.')
    return pipeline.generate(pipeline.ArchiveDataSpec(path,development_only=True),seed,{})


def config(p,arm,seed):
    fields=dict(p['configs'][arm]);fields['data']=pipeline.ArchiveDataSpec(p['source'][str(seed)],True)
    fields['model_overrides']=tuple(tuple(x) for x in fields['model_overrides'])
    # Study stages own evaluation; these historical scenario-only fields stay unused.
    fields.pop('tests');fields.pop('train_data');fields.pop('augmentation')
    fields['tags']=tuple(tuple(x) for x in fields['tags'])
    return pipeline.ExperimentConfig(**fields)


def quartiles(ds):
    idx=ds.train_idx
    _,first=np.unique(ds.trajectory_id[idx],return_index=True)
    return np.quantile(ds.t_decoh_abs[idx[first]],[.25,.5,.75])


def describe(ds,idx,pred,bounds):
    actual=ds.t_decoh_abs[idx]
    result=timing_errors(actual,pred)
    result['by_time']=[]
    for b in range(4):
        mask=np.digitize(actual,bounds)==b
        result['by_time'].append(dict(bin=b,n_windows=int(mask.sum()),
            **timing_errors(actual[mask],pred[mask])) if mask.any() else dict(bin=b,n_windows=0,mae=None))
    return result


def fit(root,seed):
    root=Path(root);p=read(root);ds=development(root,seed)
    out=root/str(seed);out.mkdir(exist_ok=True)
    if (out/'validation.json').exists():raise FileExistsError('Validation already complete.')
    store=PickleModelStore(out/'models');rows=[];bounds=quartiles(ds)
    for arm in p['configs']:
        c=config(p,arm,seed)
        print(f'seed={seed} arm={arm}',flush=True)
        started=perf_counter()
        model=pipeline.fit_model(c,ds,seed)
        training_seconds=perf_counter()-started
        _,pred=pipeline.validation_scores(model,ds)
        store.save(model,arm)
        restored,_=backtest.predict_windows(store.load(arm),ds,ds.val_idx)
        np.testing.assert_array_equal(pred,restored)
        np.savez_compressed(out/f'validation_{arm}.npz',predicted=pred,
            actual=ds.t_decoh_abs[ds.val_idx],trajectory_id=ds.trajectory_id[ds.val_idx])
        used=pipeline.training_subset(ds,c.train_trajectories,seed)
        rows.append(dict(seed=seed,arm=arm,training_seconds=training_seconds,
                         train_trajectories=len(np.unique(used.trajectory_id[used.train_idx])),
                         train_windows=len(used.train_idx), prediction_cap=float(model.t_max),
                         **describe(ds,ds.val_idx,pred,bounds)))
        print(rows[-1],flush=True)
    write_json(out/'validation.json',rows)


def freeze(root):
    root=Path(root);p=read(root)
    if (root/'selection.json').exists():raise FileExistsError('Selection already frozen.')
    rows=[r for s in p['source'] for r in json.loads((root/s/'validation.json').read_text())]
    chosen=select_validation(rows,tuple(p['configs']),tuple(int(s) for s in p['source']))
    base=p['baseline']
    if p.get('comparison_groups'):
        means=chosen['validation_means']
        by_group={g:min(arms,key=means.get) for g,arms in p['comparison_groups'].items()}
        base_group=next(g for g,arms in p['comparison_groups'].items() if base in arms)
        base=by_group[base_group]
        chosen.update(selected_by_group=by_group,baseline=base)
    arm=chosen['selected'];chosen['time_bin_guard_passed']=True
    if p['protect_time_bins'] and arm!=base:
        def avg(a,b):
            values=[r['by_time'][b]['mae'] for r in rows if r['arm']==a]
            return np.mean(values) if all(v is not None for v in values) else float('inf')
        passed=avg(arm,3)<=avg(base,3) and avg(arm,0)<=1.1*avg(base,0)
        if not passed:chosen['selected']=base;chosen['time_bin_guard_passed']=False
    write_json(root/'selection.json',dict(**chosen,protocol_sha256=digest(root/'protocol.json'),validation=rows))


def fresh_test(root,seed):
    root=Path(root);p=read(root)
    selection=json.loads((root/'selection.json').read_text())
    if selection['protocol_sha256']!=digest(root/'protocol.json'):raise ValueError('Protocol changed after selection.')
    if p.get('test_source'):
        path=Path(p['test_source'][str(seed)])
        if digest(path)!=p['test_source_sha256'][str(seed)]:
            raise ValueError('Held-out archive changed after protocol freeze.')
        ds=load_dataset(path)
        if len(ds.train_idx) or len(ds.val_idx) or len(ds.test_idx)!=len(ds.sequences):
            raise ValueError('Held-out archive must contain test rows only.')
        return ds
    out=root/str(seed);path=out/'fresh_test.npz'
    if path.exists():return load_dataset(path)
    spec_fields=dict(p['data_spec']);spec_fields['context_keys']=tuple(spec_fields['context_keys'])
    spec=pipeline.RecipeDataSpec(**spec_fields);test_seed=p['test_seeds'][str(seed)]
    ds=pipeline.generate(spec,test_seed,{}).as_test_only()
    save_dataset(path,ds,dict(test_seed=test_seed,role='fresh independent study test'))
    return ds


def evaluate(root,seed):
    root=Path(root);p=read(root);ds=fresh_test(root,seed)
    path=root/str(seed)/'test.json'
    if path.exists():raise FileExistsError('Test already evaluated.')
    idx=backtest.test_indices(ds);groups=ds.trajectory_id[idx];actual=ds.t_decoh_abs[idx]
    modelstore=PickleModelStore(root/str(seed)/'models')
    predictions={a:backtest.predict_windows(modelstore.load(a),ds,idx)[0] for a in p['configs']}
    resamples=stats.group_resample_indices(groups,p['n_boot'],np.random.default_rng(seed))
    bounds=quartiles(development(root,seed));rows=[]
    selection=json.loads((root/'selection.json').read_text())
    base=selection.get('baseline',p['baseline'])
    baseline=np.abs(predictions[base]-actual)
    for arm,pred in predictions.items():
        delta=np.abs(pred-actual)-baseline
        rows.append(dict(seed=seed,arm=arm,n_windows=len(idx),n_trajectories=len(np.unique(groups)),
            **describe(ds,idx,pred,bounds),delta_mae=float(delta.mean()),
            delta_mae_ci=stats.percentile_interval(np.array([delta[r].mean() for r in resamples])),
            trajectory_equal_mae=float(np.mean([np.abs(pred[groups==g]-actual[groups==g]).mean() for g in np.unique(groups)]))))
    np.savez_compressed(root/str(seed)/'test_predictions.npz',actual=actual,trajectory_id=groups,t_obs=ds.t_obs[idx],**predictions)
    write_json(path,rows);print(rows,flush=True)


def summarize(root):
    root=Path(root);p=read(root)
    rows=[r for s in p['source'] for r in json.loads((root/s/'test.json').read_text())]
    summary={a:{k:dict(zip(('mean','std'),stats.mean_std([r[k] for r in rows if r['arm']==a])))
                for k in ('mae','r2','bias','delta_mae')} for a in p['configs']}
    write_json(root/'results.json',dict(protocol=p,selection=json.loads((root/'selection.json').read_text()),summary=summary,test=rows))
    return summary
