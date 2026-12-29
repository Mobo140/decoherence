"""Streaming boundaries cannot change windows, groups or finite-shot outcomes."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from src import pipeline
from src.blocks.runner import Run
from src.blocks.observe import Observations, finite_shots
from src.blocks.evolve import States
from src.data.recipe_streaming import window_chunk, concatenate
from src.evaluation.backtest import predict_windows


def runs(n=8):
    times=np.arange(21,dtype=float)
    return [Run(i, {'latent':float(i)}, {'omega':1.}, 'system.single_qubit','sigma_minus',
                Observations(times,{'sigma_x':np.exp(-.2*times),'sigma_y':times*0}),
                SimpleNamespace(time=15.,censored=False)) for i in range(n)]


def test_streaming_boundaries_and_order_are_invariant():
    spec=pipeline.RecipeDataSpec('unused',n_trajectories=8,window_length=3,
        samples_per_trajectory=2,min_window_gap=3,train_ratio=.5,val_ratio=.25)
    whole,a=window_chunk(spec,runs(),7)
    parts=[window_chunk(spec,part,7)[0] for part in (runs()[:3],runs()[3:])]
    joined=concatenate(parts)
    for key in ('sequences','trajectory_id','t_obs','remaining_time','train_idx','val_idx','test_idx'):
        np.testing.assert_array_equal(getattr(whole,key),getattr(joined,key))
    reversed_ds,_=window_chunk(spec,list(reversed(runs())),7)
    for i in range(8):
        np.testing.assert_array_equal(whole.sequences[whole.trajectory_id==i],
                                      reversed_ds.sequences[reversed_ds.trajectory_id==i])
    groups=[set(whole.trajectory_id[idx]) for idx in (whole.train_idx,whole.val_idx,whole.test_idx)]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert whole.context=={} and all('latent_parameters' in row for row in a)
    with pytest.raises(ValueError,match='disjoint'):
        concatenate([whole,whole])


def test_ineligible_trajectories_remain_in_audit():
    spec=pipeline.RecipeDataSpec('unused',n_trajectories=8,window_length=3)
    original=runs()
    bad=[dataclasses.replace(r,target=SimpleNamespace(time=1.,censored=i%2==0)) for i,r in enumerate(original)]
    ds,a=window_chunk(spec,bad,7)
    assert len(ds.sequences)==0 and len(a)==8
    assert {r['excluded'] for r in a}=={'censored','too_short'}


@pytest.mark.parametrize('qubits',[1,2])
def test_skipping_unused_reconstruction_preserves_measurements_and_rng(qubits):
    rho=np.eye(2**qubits,dtype=complex)/(2**qubits)
    states=States(np.arange(4,dtype=float),[rho]*4)
    a,b=np.random.default_rng(7),np.random.default_rng(7)
    full=finite_shots(states,100,'tomography',a)
    measured=finite_shots(states,100,'tomography',b,reconstruct=False)
    assert not {'purity','coherence_l1'}.intersection(measured.series)
    for key,values in measured.series.items():np.testing.assert_array_equal(values,full.series[key])
    np.testing.assert_array_equal(a.integers(100,size=10),b.integers(100,size=10))


def test_training_subset_is_nested_and_cannot_use_unselected_labels(toy_dataset,single_thread):
    ds=toy_dataset;ds.trajectory_id=np.arange(len(ds.sequences))
    small=pipeline.training_subset(ds,5,7);large=pipeline.training_subset(ds,10,7)
    assert set(small.train_idx)<=set(large.train_idx)<=set(ds.train_idx)
    bad=dataclasses.replace(ds,remaining_time=ds.remaining_time.copy(),t_decoh_abs=ds.t_decoh_abs.copy())
    unused=np.setdiff1d(ds.train_idx,small.train_idx)
    bad.remaining_time[unused]=np.nan;bad.t_decoh_abs[unused]=np.nan
    config=pipeline.ExperimentConfig(pipeline.ArchiveDataSpec('unused'),'transformer',epochs=1,
        train_trajectories=5,model_overrides=(('d_model',16),('n_heads',2),('n_layers',1),('dim_ff',32),('dropout',0.)))
    clean_model=pipeline.fit_model(config,ds,7);bad_model=pipeline.fit_model(config,bad,7)
    np.testing.assert_array_equal(predict_windows(clean_model,ds,ds.val_idx)[0],
                                  predict_windows(bad_model,ds,ds.val_idx)[0])
    assert clean_model.t_max==pytest.approx(ds.t_decoh_abs[small.train_idx].max())
