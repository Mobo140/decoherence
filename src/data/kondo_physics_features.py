"""Measured-window physics summaries for the positive-J XXZ protocol.

Linear Pauli inversion is used without a positivity projection. Matrix elements
are unbiased estimates; their absolute-value coherence is generally biased by
finite shots. The fixed eigenbasis is a protocol convention, not a per-trajectory
Hamiltonian lookup. No initial-state or future-coherence normalization is used.
"""
from __future__ import annotations

import dataclasses
import numpy as np

_AXES = 'xyz'
_I = np.eye(2, dtype=complex)
_PAULI = (np.array([[0,1],[1,0]],complex), np.array([[0,-1j],[1j,0]],complex),
          np.diag([1.,-1.]).astype(complex))
PAULI_NAMES = tuple([f'sigma_{a}1' for a in _AXES]+[f'sigma_{a}2' for a in _AXES]
                   +[f'corr_{a}{b}' for a in _AXES for b in _AXES])
_OPERATORS = np.stack([np.kron(p,_I) for p in _PAULI]+[np.kron(_I,p) for p in _PAULI]
                      +[np.kron(a,b) for a in _PAULI for b in _PAULI])
_H0 = sum(np.kron(p,p) for p in _PAULI)
_BASIS = np.linalg.eigh(_H0)[1]
CONTEXT_NAMES = ('t_obs','log_coherence_first','log_coherence_last','slope','ols_r2',
                 'slope_se_proxy','tau_proxy','remaining_proxy','decay_valid','floor_fraction')
CONTEXT_SCALE_FLOORS = np.array([1.,.05,.05,1e-4,.05,1e-4,1.,1.,.05,.05])


def measured_energy_coherence(windows, feature_names):
    """Estimate energy-basis L1 coherence from precisely the fifteen Pauli means."""
    names = tuple(feature_names)
    if len(names)!=15 or set(names)!=set(PAULI_NAMES):
        raise ValueError('XXZ physics features require exactly the fifteen named tomography channels.')
    x = np.asarray(windows, dtype=float)
    if x.ndim not in (2,3) or x.shape[-1]!=15 or x.shape[-2]<3:
        raise ValueError('Expected windows with at least three times and fifteen channels.')
    if not np.isfinite(x).all() or np.max(np.abs(x))>1+1e-6:
        raise ValueError('Measured Pauli expectations must be finite and in [-1,1].')
    x = x[..., [names.index(n) for n in PAULI_NAMES]]
    rho = (np.eye(4)+np.einsum('...k,kij->...ij', x, _OPERATORS))/4.
    energy = np.einsum('ia,...ij,jb->...ab', _BASIS.conj(), rho, _BASIS)
    diagonal = np.diagonal(energy,axis1=-2,axis2=-1)
    return np.maximum(np.abs(energy).sum(axis=(-2,-1))-np.abs(diagonal).sum(axis=-1),0.)


@dataclasses.dataclass(frozen=True)
class KondoPhysicsFeatures:
    """A deterministic approximation, not an exact multiqubit lifetime formula.

    OLS residual slope SE is a fit-quality proxy, not a calibrated uncertainty
    interval for OU dynamics. An unobserved rho(0) is never reconstructed from
    labels. Invalid decay fits give a zero baseline and an explicit validity flag.
    The fixed time cap is the public simulation horizon, not a training/test label.
    """
    n_shots: int = 1000
    time_horizon: float = 800.
    minimum_r2: float = .7
    minimum_decay_rate: float = 1e-6

    def __post_init__(self):
        if isinstance(self.n_shots,bool) or not isinstance(self.n_shots,int) or self.n_shots<1:
            raise ValueError('n_shots must be a positive integer.')
        if not np.isfinite(self.time_horizon) or self.time_horizon<=0:
            raise ValueError('time_horizon must be finite and positive.')
        if not 0<=self.minimum_r2<=1 or not self.minimum_decay_rate>0:
            raise ValueError('Invalid fixed decay-fit thresholds.')

    def transform(self, windows, feature_names, t_obs, dt):
        """One context vector per supplied window; no dataset or trajectory access."""
        if not np.isfinite(dt) or dt<=0:
            raise ValueError('Known measurement spacing must be positive.')
        x = np.asarray(windows)
        if x.ndim==3 and len(x)>256:
            obs = np.asarray(t_obs).reshape(-1)
            if len(obs)!=len(x):
                raise ValueError('Need one observation time per window.')
            return np.concatenate([self.transform(x[i:i+256],feature_names,obs[i:i+256],dt)
                                   for i in range(0,len(x),256)])
        coherence = measured_energy_coherence(windows, feature_names)
        single = coherence.ndim==1
        if single: coherence=coherence[None,:]
        obs = np.asarray(t_obs,float).reshape(-1)
        if len(obs)!=len(coherence) or not np.isfinite(obs).all() or (obs<0).any():
            raise ValueError('Need one known nonnegative observation time per window.')
        floor = 1/np.sqrt(self.n_shots)
        y = np.log(np.maximum(coherence,floor))
        t = np.arange(y.shape[1],dtype=float)*dt
        t -= t.mean(); denominator=float(t@t)
        centered = y-y.mean(axis=1,keepdims=True)
        slope = (centered@t)/denominator
        residual = centered-slope[:,None]*t
        sse = np.sum(residual**2,axis=1); sst=np.sum(centered**2,axis=1)
        r2 = np.zeros(len(y)); np.divide(sse,sst,out=r2,where=sst>1e-12)
        r2 = np.where(sst>1e-12,np.clip(1-r2,0,1),0.)
        se = np.sqrt(sse/((y.shape[1]-2)*denominator))
        valid = ((slope < -self.minimum_decay_rate)&(r2>=self.minimum_r2)
                 &np.all(coherence>floor,axis=1))
        tau = np.zeros(len(y))
        tau[valid] = np.minimum(-1/slope[valid],self.time_horizon)
        remaining = np.where(valid,np.maximum(tau-obs,0.),0.)
        context = np.column_stack((obs,y[:,0],y[:,-1],slope,r2,se,tau,remaining,
                                   valid.astype(float),(coherence<=floor).mean(axis=1))).astype(np.float32)
        return context[0] if single else context
