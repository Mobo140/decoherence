import numpy as np

from scripts import kondo_initial_window as experiment


def test_prefix_and_split_do_not_depend_on_crossing_labels(monkeypatch):
    monkeypatch.setattr(experiment.transfer,'read_design',lambda _: {'physical_seeds':[1,2,3]})
    data=dict(windows=np.zeros((400,20,15),dtype=np.float32),times=np.tile([20.,40.],200),
              crossing=np.repeat(np.arange(1.,201.),2),censored=np.zeros(400,dtype=bool),
              end=np.full(400,800.),trajectory_id=np.repeat(np.arange(200),2))
    monkeypatch.setattr(experiment.transfer,'load_cohort',lambda *args: data)
    original=experiment.make_development(None)
    assert len(original.sequences)==600
    assert len(original.train_idx)==480 and len(original.val_idx)==120
    assert np.sum(original.t_decoh_abs<=20)==60  # Early events are retained.
    data['crossing']+=1000
    data['censored'][::4]=True
    changed=experiment.make_development(None)
    np.testing.assert_array_equal(original.sequences,changed.sequences)
    np.testing.assert_array_equal(original.train_idx,changed.train_idx)
    np.testing.assert_array_equal(original.val_idx,changed.val_idx)
    np.testing.assert_array_equal(changed.t_obs,np.full(600,20.))
    assert changed.censored.any()


def test_invalid_physical_fit_uses_only_training_fallback():
    windows=np.zeros((3,20,15),dtype=np.float32)
    predicted,valid=experiment.physical_prediction(windows,np.full(3,20.),
        dict(median=123.,cap=500.,minimum_r2=.7))
    np.testing.assert_array_equal(predicted,[123.,123.,123.])
    assert not valid.any()


def test_censored_training_cannot_silently_use_the_horizon_as_an_event(tmp_path, monkeypatch):
    import dataclasses
    import pytest
    from tests import support

    ds=support.toy_dataset()
    ds=dataclasses.replace(ds,censored=np.ones(len(ds.sequences),dtype=bool))
    monkeypatch.setattr(experiment,'make_development',lambda _:ds)
    with pytest.raises(ValueError,match='censor-aware'):
        experiment.initialize(tmp_path/'study')
    assert not (tmp_path/'study/development.npz').exists()
