"""Eviction is restricted to canonical cache entries, with dry-run safety."""
import os
import time
from pathlib import Path
import pytest
from src.blocks.cache_policy import prune


def test_size_eviction_keeps_recent_entries_and_never_touches_results(tmp_path):
    old=tmp_path/('a'*40+'.npz');new=tmp_path/('b'*40+'.npz')
    old.write_bytes(b'old');new.write_bytes(b'new')
    os.utime(old,(time.time()-50,time.time()-50))
    foreign=tmp_path/'dataset.npz';foreign.write_bytes(b'important')
    folder=tmp_path/'models';folder.mkdir();(folder/'model.pt').write_bytes(b'weights')
    report=prune(tmp_path,max_bytes=3,min_free_bytes=0,max_age_seconds=1000)
    assert report['files']==1 and old.exists()
    prune(tmp_path,max_bytes=3,min_free_bytes=0,max_age_seconds=1000,apply=True)
    assert not old.exists() and new.exists() and foreign.exists() and (folder/'model.pt').exists()


def test_retention_and_symlinks_are_safe(tmp_path):
    real=tmp_path/'dataset.npz';real.write_bytes(b'important')
    linked=tmp_path/('b'*40+'.npz');linked.symlink_to(real)
    old=tmp_path/('a'*40+'.npz');old.write_bytes(b'cache')
    os.utime(old,(1,1))
    prune(tmp_path,max_bytes=100,min_free_bytes=0,max_age_seconds=10,apply=True)
    assert real.exists() and linked.is_symlink() and not old.exists()


def test_refuses_symlink_root(tmp_path):
    actual=tmp_path/'actual';actual.mkdir()
    link=tmp_path/'linked';link.symlink_to(actual,target_is_directory=True)
    with pytest.raises(ValueError):prune(link,apply=True)


def test_nested_namespaces_share_the_budget_and_active_entry_is_protected(tmp_path):
    nested=tmp_path/'study';nested.mkdir()
    old=nested/('c'*40+'.npz');old.write_bytes(b'old')
    active=tmp_path/('d'*40+'.npz');active.write_bytes(b'active')
    report=prune(tmp_path,max_bytes=0,min_free_bytes=0,apply=True,protected=active)
    assert report['files']==1 and active.exists() and not old.exists()


def test_full_disk_does_not_destroy_computed_states(tmp_path,monkeypatch):
    import errno
    import numpy as np
    from src.blocks import cache
    from src.blocks.evolve import States
    states=States(np.array([0.]),[np.eye(2,dtype=complex)/2])
    def fail(*args,**kwargs):raise OSError(errno.ENOSPC,'full disk')
    monkeypatch.setattr(cache.np,'savez',fail)
    cache.store(tmp_path,'e'*40,states)
    assert len(states.rho)==1 and not list(tmp_path.glob('*.tmp'))
    assert not list(tmp_path.glob('*.npz'))
