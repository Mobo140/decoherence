"""Recipe/archive stages share the existing predictor and training contracts."""
import dataclasses
from pathlib import Path
import numpy as np
import pytest
import torch

from src import pipeline
from src.blocks.cli import save_dataset
from src.data.archives import development_only
from src.evaluation.backtest import predict_windows
from src.models.registry import build_model
from src.persistence.stores import PickleModelStore
from src.training import trainer

SMALL=(('d_model',16),('n_heads',2),('n_layers',1),('dim_ff',32),('dropout',0.))


def test_archive_public_fit_matches_manual_training(tmp_path,toy_dataset):
    ds=dataclasses.replace(toy_dataset,trajectory_id=np.arange(len(toy_dataset.sequences)))
    path=tmp_path/'data.npz';save_dataset(path,ds,{})
    spec=pipeline.ArchiveDataSpec(str(path),development_only=True)
    got=pipeline.generate(spec,7,{})
    expected=development_only(ds)
    np.testing.assert_array_equal(got.sequences,expected.sequences)
    config=pipeline.ExperimentConfig(spec,'transformer',model_overrides=SMALL,epochs=2)
    model=pipeline.fit_model(config,got,7)
    manual=build_model('transformer',**dict(SMALL),t_max=float(expected.t_decoh_abs[expected.train_idx].max()))
    trainer.train(manual,expected,epochs=2,batch_size=32,lr=.001,seed=7)
    np.testing.assert_array_equal(pipeline.validation_scores(model,got)[1],
                                  predict_windows(manual,expected,expected.val_idx)[0])


def test_log_target_scaling_is_train_only_and_checkpoint_restores_inverse(tmp_path,toy_dataset):
    model=build_model('transformer',**dict(SMALL),target_transform='log1p',risk_weight=0.)
    trainer.train(model,toy_dataset,epochs=1,batch_size=32,lr=.001,seed=7)
    assert model.target_scaler.mean == pytest.approx(np.log1p(toy_dataset.remaining_time[toy_dataset.train_idx]).mean())
    store=PickleModelStore(tmp_path);store.save(model,'log');loaded=store.load('log')
    assert loaded.target_transform=='log1p' and loaded.risk_weight==0
    np.testing.assert_array_equal(predict_windows(model,toy_dataset,toy_dataset.val_idx)[0],
                                  predict_windows(loaded,toy_dataset,toy_dataset.val_idx)[0])


def test_bootstrap_distinguishes_trajectories_with_equal_targets():
    from src.domain.value_objects import BacktestMetrics
    from src.evaluation import backtest
    from tests.support import toy_dataset
    ds=toy_dataset();ds.trajectory_id=np.arange(len(ds.sequences))
    model=build_model('physics_only')
    scores=backtest.evaluate(model,ds)
    # All actual labels equal, but four independently identified trajectories.
    scores.actuals[:]=10.
    got=pipeline._interval(scores,pipeline.Bootstrap('mae',20),7,ds.trajectory_id[ds.test_idx])
    assert got['n_groups']==len(ds.test_idx)
