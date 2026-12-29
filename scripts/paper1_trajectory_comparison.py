"""Recompute the original Paper 1 ablation with explicit trajectory provenance."""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch

from experiments.paper1.r13_independent_test import arms
from src import pipeline
from src.evaluation import backtest, metrics, stats
from src.persistence.json_io import write_json


PAIRS=(("physics_feature","lstm_only"),("physics_lstm","lstm_only"),
       ("physics_lstm","physics_feature"),("transformer","physics_lstm"))


def run(root, seed, epochs=100):
    root=root/str(seed);root.mkdir(parents=True,exist_ok=True)
    if (root/'results.json').exists():raise FileExistsError('Seed already completed.')
    cache={};rows=[]
    def save(config, seed, spec, ds, scores):
        tags=dict(config.tags);idx=backtest.test_indices(ds)
        np.savez_compressed(root/f"{tags['scenario']}_{tags['variant']}.npz",
            actual=scores.actuals,predicted=scores.predictions,
            trajectory_id=ds.trajectory_id[idx],t_obs=ds.t_obs[idx])
    for config in arms(100,400,2000,epochs):
        print(f'seed={seed} {dict(config.tags)}',flush=True)
        rows.extend(pipeline.run_experiment(config,seed,cache,on_evaluation=save))
        print(rows[-1],flush=True)
    paired=[]
    for scenario in ('A','B','C'):
        for a,b in PAIRS:
            x=np.load(root/f'{scenario}_{a}.npz');y=np.load(root/f'{scenario}_{b}.npz')
            for k in ('actual','trajectory_id','t_obs'):np.testing.assert_array_equal(x[k],y[k])
            delta=np.abs(x['predicted']-x['actual'])-np.abs(y['predicted']-y['actual'])
            resamples=stats.group_resample_indices(x['trajectory_id'],2000,np.random.default_rng(seed))
            paired.append(dict(seed=seed,scenario=scenario,a=a,b=b,delta_mae=float(delta.mean()),
                delta_mae_ci=stats.percentile_interval(np.array([delta[r].mean() for r in resamples]))))
    write_json(root/'results.json',dict(seed=seed,epochs=epochs,train_per_scenario=100,
        independent_per_scenario=400,bootstrap='2000 whole explicit trajectory IDs',rows=rows,paired=paired))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.out,args.seed)


if __name__=='__main__':main()
