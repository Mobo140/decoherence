import numpy as np
import pytest

from scripts import kondo_initial_size as study
from src.blocks.cli import save_dataset
from src.data.archives import load_dataset
from src.data.dataset import Dataset


def _source(tmp_path):
    n=600
    absolute=np.linspace(100,300,n,dtype=np.float32)
    ds=Dataset(sequences=np.zeros((n,20,15),np.float32),t_obs=np.full(n,20.),
        t_decoh_abs=absolute,remaining_time=absolute-20,risk_labels=np.zeros(n),
        train_idx=np.arange(480),val_idx=np.arange(480,n),test_idx=np.array([],int),
        feature_names=list(study.PAULI_NAMES),metadata={'dt':1.},context={},
        censored=np.zeros(n,bool),trajectory_id=np.arange(n))
    path=tmp_path/'old.npz';save_dataset(path,ds,{})
    new=dict(windows=np.zeros((3000,20,15),np.float32),times=np.full(3000,20.),
             crossing=np.linspace(100,500,3000),censored=np.zeros(3000,bool),
             trajectory_id=np.arange(3000),end=np.full(3000,800.))
    return path,new


def test_training_sizes_are_nested_and_share_validation_without_target_selection(tmp_path,monkeypatch):
    old,new=_source(tmp_path)
    monkeypatch.setattr(study,'read',lambda _:dict(source_development=str(old),split_seed=42))
    monkeypatch.setattr(study,'_load',lambda *args:new)
    a=tmp_path/'a';a.mkdir();study.prepare(a);first=load_dataset(a/'development.npz')
    small=study.arm_dataset(first,'control480');large=study.arm_dataset(first,'large3200')
    assert len(small.train_idx)==480 and len(large.train_idx)==3200
    assert len(small.val_idx)==len(large.val_idx)==400
    np.testing.assert_array_equal(small.val_idx,large.val_idx)
    assert set(small.train_idx).issubset(set(large.train_idx))
    assert not set(large.train_idx)&set(large.val_idx)
    new['crossing'][:]=1.  # Even all events before observation cannot alter selection.
    b=tmp_path/'b';b.mkdir();study.prepare(b);second=load_dataset(b/'development.npz')
    np.testing.assert_array_equal(first.train_idx,second.train_idx)
    np.testing.assert_array_equal(first.val_idx,second.val_idx)
    assert len(second.sequences)==3600


def test_censored_new_development_stops_before_supervised_archive(tmp_path,monkeypatch):
    old,new=_source(tmp_path);new['censored'][0]=True
    monkeypatch.setattr(study,'read',lambda _:dict(source_development=str(old),split_seed=42))
    monkeypatch.setattr(study,'_load',lambda *args:new)
    root=tmp_path/'study';root.mkdir()
    with pytest.raises(ValueError,match='censor-aware'):
        study.prepare(root)
    assert not (root/'development.npz').exists()


def test_each_arm_uses_only_its_training_labels_for_cap_and_fallback(tmp_path,monkeypatch):
    import json

    old,new=_source(tmp_path)
    source=load_dataset(old)
    source.t_decoh_abs[source.val_idx]=1e6
    save_dataset(old,source,{})
    order=np.random.default_rng(42).permutation(3000)
    new['crossing'][order[2720:]]=1e6
    monkeypatch.setattr(study,'read',lambda _:dict(source_development=str(old),split_seed=42))
    monkeypatch.setattr(study,'_load',lambda *args:new)
    root=tmp_path/'study';root.mkdir();study.prepare(root)
    ds=load_dataset(root/'development.npz')
    settings=json.loads((root/'physical_selection.json').read_text())
    for arm in study.ARMS:
        train=study.arm_dataset(ds,arm).train_idx
        for candidate in settings[arm]['candidates']:
            assert candidate['cap']==float(ds.t_decoh_abs[train].max())
            assert candidate['median']==float(np.median(ds.t_decoh_abs[train]))
            assert candidate['cap']<1e6


def test_development_shard_tampering_is_rejected(tmp_path):
    import json
    from src import studies

    path=tmp_path/'0000.npz'
    np.savez_compressed(path,windows=np.zeros((10,20,15)))
    path.with_suffix('.json').write_text(json.dumps({'sha256':studies.digest(path)}))
    np.savez_compressed(path,windows=np.ones((10,20,15)))
    with pytest.raises(ValueError,match='shard changed'):
        study._load(tmp_path,10)
