import numpy as np
import pytest
from src.evaluation.single_likelihood import build_bank, predict, _integrals


def test_constant_exposure_and_lifetime():
    a=_integrals(np.array([0.,5.,20.]))
    np.testing.assert_allclose(a.sum(axis=1),[0,5,20])
    bank=build_bank(11,8,'A')
    np.testing.assert_allclose(bank.exposure[:,10],1/bank.lifetime,rtol=1e-10)


def test_window_only_and_deterministic():
    counts=np.full((1,20,3),500,dtype=int)
    bank=build_bank(11,8)
    first=predict(counts,'C',18,bank)
    second=predict(counts.copy(),'C',18,bank)
    np.testing.assert_array_equal(first,second)
    assert 2<=first[0][0]<=18
    assert 1<=first[1][0]<=48.000001
    with pytest.raises(ValueError):predict(np.full((1,21,3),500),'C',18,bank)


def test_censored_bank_mass_is_retained(monkeypatch):
    monkeypatch.setattr('src.evaluation.single_likelihood.bernstein_coeffs', lambda *args: (.05,)*5)
    bank=build_bank(12,2,'B')
    assert np.isinf(bank.lifetime).all()
    value, _ = predict(np.full((1,20,3),500), 'B', 15., bank)
    assert value[0] == 15.


def test_exact_dynamics_respect_frequency_and_channel():
    from src.evaluation.single_likelihood import nuisance, TIMES
    z0, phase, omega, rate = -.4, .7, 1.2, .17
    a=np.sqrt(1-z0*z0)*np.exp(-rate*TIMES)
    x=a*np.cos(phase+2*omega*TIMES)
    y=a*np.sin(phase+2*omega*TIMES)
    for channel,z in [('B',(1+z0)*np.exp(-2*rate*TIMES)-1),('C',np.full(20,z0))]:
        means=np.stack((x,y,z),axis=-1)
        n=np.rint((means+1)*500)
        fitted=nuisance(n,channel,1000)
        np.testing.assert_allclose(fitted[[0,2,3]],[z0,omega,rate],atol=.003)
