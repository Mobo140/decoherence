"""Measured physics must neither substitute hidden state nor inspect other rows."""
import dataclasses

import numpy as np
import pytest
import torch

from src.data.dataset import Dataset
from src.data.kondo_physics_features import (
    PAULI_NAMES, _OPERATORS, KondoPhysicsFeatures, measured_energy_coherence)
from src.models.physics_transformer import ContextTransformerNet, PhysicsTransformerPredictor
from src.models.transformer import TransformerNet
from src.blocks.target import energy_basis_coherence
from src.physics.lindblad_systems import two_qubit_hamiltonian
from src.persistence.stores import PickleModelStore, infer_predictor_kind
from src.training.standardize import Standardizer


def observations(rho):
    return np.einsum('...ij,kji->...k',rho,_OPERATORS).real.astype(np.float32)


def windows(n=24):
    rng=np.random.default_rng(7)
    t=np.arange(20)
    result=[]
    for i in range(n):
        psi=rng.normal(size=4)+1j*rng.normal(size=4);psi/=np.linalg.norm(psi)
        pure=np.outer(psi,psi.conj())
        decay=np.exp(-(.015+.001*i)*t)
        rho=np.eye(4)/4+decay[:,None,None]*(pure-np.eye(4)/4)
        result.append(observations(rho))
    return np.stack(result)


@pytest.fixture
def measured_dataset():
    x=windows();obs=np.linspace(20,40,len(x)).astype(np.float32)
    remaining=np.linspace(10,60,len(x)).astype(np.float32)
    return Dataset(x,obs,obs+remaining,remaining,np.zeros(len(x),np.float32),
        np.arange(16),np.arange(16,20),np.arange(20,24),list(PAULI_NAMES),
        {'dt':1.},trajectory_id=np.arange(len(x)))


def model(mode):
    return PhysicsTransformerPredictor(physics_mode=mode,d_model=16,n_heads=2,n_layers=1,
        dim_ff=32,dropout=0.,risk_weight=0.,t_max=800.)


def test_fixed_basis_matches_target_across_positive_J_and_degeneracy():
    rng=np.random.default_rng(2)
    a=rng.normal(size=(6,4,4))+1j*rng.normal(size=(6,4,4))
    rho=a@a.conj().transpose(0,2,1);rho/=np.trace(rho,axis1=1,axis2=2)[:,None,None]
    actual=measured_energy_coherence(observations(rho),PAULI_NAMES)
    for j in np.linspace(.4,1.2,31):
        expected=energy_basis_coherence(two_qubit_hamiltonian(j,'XXZ').full(),rho)
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0)


def test_column_order_and_missing_or_oracle_channels():
    x=windows(2);order=np.random.default_rng(1).permutation(15)
    feature=KondoPhysicsFeatures()
    a=feature.transform(x,PAULI_NAMES,[20.,30.],1.)
    b=feature.transform(x[...,order],[PAULI_NAMES[i] for i in order],[20.,30.],1.)
    np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError,match='exactly'):
        feature.transform(x[...,:6],PAULI_NAMES[:6],[20.,30.],1.)
    with pytest.raises(ValueError,match='exactly'):
        feature.transform(np.concatenate([x,x[...,:1]],-1),[*PAULI_NAMES,'coherence_l1'],[20.,30.],1.)


def test_exponential_proxy_and_no_future_access():
    full=windows(1)[0]
    feature=KondoPhysicsFeatures()
    a=feature.transform(full,PAULI_NAMES,30.,1.)
    assert a[3]==pytest.approx(-.015,abs=1e-6)
    assert a[6]==pytest.approx(1/.015,abs=.001)
    assert a[7]==pytest.approx(1/.015-30.,abs=.001)
    assert a[8]==1 and a[4]==pytest.approx(1.,abs=1e-5)
    extended=np.concatenate([full,np.ones_like(full)],axis=0)
    extended[20:]=np.nan
    np.testing.assert_array_equal(a,feature.transform(extended[:20],PAULI_NAMES,30.,1.))
    flat=np.zeros((20,15),np.float32)
    bad=feature.transform(flat,PAULI_NAMES,30.,1.)
    assert bad[8]==0 and bad[7]==0 and np.isfinite(bad).all()


@pytest.mark.parametrize('mode',['time','features','residual'])
def test_train_only_preprocessing_and_checkpoint(mode,measured_dataset,tmp_path,single_thread):
    ds=measured_dataset
    bad=dataclasses.replace(ds,sequences=ds.sequences.copy(),remaining_time=ds.remaining_time.copy(),
        t_decoh_abs=ds.t_decoh_abs.copy(),metadata={'dt':1.,'J':999.,'rho_exact':'forbidden'},
        context={'kF_d':np.full(len(ds.sequences),999.)})
    bad.sequences[bad.test_idx]=np.nan
    bad.remaining_time[bad.test_idx]=np.nan;bad.t_decoh_abs[bad.test_idx]=np.nan
    a,b=model(mode),model(mode)
    a.train(ds,n_epochs=2,seed=8,batch_size=8,verbose=False)
    b.train(bad,n_epochs=2,seed=8,batch_size=8,verbose=False)
    for scaler in ('feature_scaler','target_scaler','context_scaler'):
        np.testing.assert_array_equal(getattr(a,scaler).mean,getattr(b,scaler).mean)
        np.testing.assert_array_equal(getattr(a,scaler).std,getattr(b,scaler).std)
    idx=ds.val_idx[0]
    actual=a.predict(ds.sequences[idx],float(ds.t_obs[idx]),1.)
    assert actual==b.predict(ds.sequences[idx],float(ds.t_obs[idx]),1.)
    store=PickleModelStore(tmp_path);store.save(a,'model')
    assert store.load('model').predict(ds.sequences[idx],float(ds.t_obs[idx]),1.)==actual
    assert infer_predictor_kind(a.state_bytes())=='PhysicsTransformerPredictor'


def test_context_does_not_use_any_labels(measured_dataset):
    ds=measured_dataset
    bad=dataclasses.replace(ds,remaining_time=np.full(len(ds.sequences),999.),
        t_decoh_abs=np.full(len(ds.sequences),999.),metadata={'dt':1.,'ou_s':99.})
    a,b=model('features'),model('features')
    a._prepare_fit(ds);b._prepare_fit(bad)
    np.testing.assert_array_equal(a.context_scaler.mean,b.context_scaler.mean)
    np.testing.assert_array_equal(a.context_scaler.std,b.context_scaler.std)


def test_residual_correction_remains_signed(measured_dataset,single_thread):
    m=model('residual');m.train(measured_dataset,n_epochs=1,seed=4,verbose=False)
    with torch.no_grad():
        m.net.regression_head[-1].weight.zero_();m.net.regression_head[-1].bias.zero_()
    m.target_scaler=Standardizer(-10.,1.)
    context=m._context(measured_dataset.sequences[0],30.)
    result=m.predict(measured_dataset.sequences[0],30.,1.)
    assert result.t_decoh_predicted==pytest.approx(30.+float(context[7])-10.,abs=1e-5)


def test_context_starts_as_same_ordinary_encoder_and_head(single_thread):
    torch.manual_seed(7);ordinary=TransformerNet(15,16,2,1,32,0.)
    torch.manual_seed(7);context=ContextTransformerNet(15,16,2,1,32,0.)
    ordinary.eval();context.eval();x=torch.randn(3,20,15)
    with torch.no_grad():
        expected=ordinary(x)
        actual=context(x,torch.randn(3,10))
    for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
