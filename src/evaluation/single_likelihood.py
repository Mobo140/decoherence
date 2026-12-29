"""Finite-shot likelihood using a fixed prior bank of rate profiles.

The nuisance estimates are obtained from the observed prefix alone. This is a
plug-in likelihood, not a fully marginalized posterior over initial states.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.special import betainc, logsumexp
from src.data.scenarios import bernstein_coeffs

SHAPES = ('random','monotone_increasing','monotone_decreasing','peak','step_up','step_down')
TIMES = np.arange(20)*0.1

@dataclass(frozen=True)
class Bank:
    exposure: np.ndarray
    lifetime: np.ndarray


def _integrals(t):
    t = np.asarray(t, dtype=float)
    x = np.clip(t / 20, 0, 1)
    return np.stack([4 * betainc(j+1, 5-j, x) for j in range(5)], axis=-1)


def build_bank(seed, per_shape=1024, scenario='matched'):
    rng = np.random.default_rng(seed)
    if scenario == 'A':
        gamma = rng.uniform(.1,.8,per_shape*6)
        rates = np.repeat((gamma/2)[:,None],5,axis=1)
    else:
        maximum = .8 if scenario == 'B' else .2
        factor = .5 if scenario == 'B' else 2.
        rates = np.array([bernstein_coeffs(shape,rng,maximum) for shape in SHAPES for _ in range(per_shape)]) * factor
    exposure = rates @ _integrals(TIMES).T
    lo = np.zeros(len(rates)); hi = np.full(len(rates),20.)
    for _ in range(44):
        mid = (lo+hi)/2
        v = np.sum(_integrals(mid)*rates,axis=1)
        lo = np.where(v<1,mid,lo); hi = np.where(v<1,hi,mid)
    hit = np.sum(_integrals(np.full(len(rates),20.))*rates,axis=1)>=1
    return Bank(exposure, np.where(hit,(lo+hi)/2,np.inf))


def nuisance(counts, channel, shots):
    obs=2*np.asarray(counts,dtype=float)/shots-1
    # Smooth bounded physical initial state, frequency, and a local positive rate.
    def means(p):
        z, phase, omega, rate = p
        amp=np.sqrt(max(0.,1-z*z))*np.exp(-rate*TIMES)
        return np.stack([amp*np.cos(phase+2*omega*TIMES),amp*np.sin(phase+2*omega*TIMES),
              np.full(20,z) if channel=='C' else (1+z)*np.exp(-2*rate*TIMES)-1],axis=1)
    phase=np.angle(obs[0,0]+1j*obs[0,1]); z=np.clip(obs[:3,2].mean(),-.98,.98)
    # Frequency grid guards against local oscillatory minima.
    best=None
    for omega in (.6,1.,1.4,1.8):
        p=least_squares(lambda x:(means(x)-obs).ravel(),[z,phase,omega,.2],
            bounds=([-.999999,-7,.5,0],[.999999,7,2,.8]),max_nfev=100)
        if best is None or p.cost<best.cost: best=p
    return best.x


def predict(counts, channel, cap, bank, shots=1000):
    counts=np.asarray(counts)
    if counts.ndim!=3 or counts.shape[1:]!=(20,3) or not np.isfinite(counts).all() or np.any((counts<0)|(counts>shots)) or np.any(counts!=np.round(counts)):
        raise ValueError('counts must contain 20 by 3 binomial counts per window')
    if channel not in ('A','B','C') or not np.isfinite(cap) or cap<2:
        raise ValueError('invalid channel or training cap')
    out=np.empty(len(counts)); ess=np.empty(len(counts))
    for i,c in enumerate(counts):
        z,phase,omega,_=nuisance(c,channel,shots)
        transverse=np.sqrt(max(0,1-z*z))*np.exp(-bank.exposure)
        angle=phase+2*omega*TIMES
        mx=transverse*np.cos(angle); my=transverse*np.sin(angle)
        mz=np.broadcast_to(z, mx.shape) if channel=='C' else (1+z)*np.exp(-2*bank.exposure)-1
        means=np.stack((mx,my,mz),axis=-1)
        p=np.clip((1+means)/2,1e-12,1-1e-12)
        logp=np.sum(c[None]*np.log(p)+(shots-c[None])*np.log1p(-p),axis=(1,2))
        w=np.exp(logp-logsumexp(logp)); ess[i]=1/np.sum(w*w)
        # Clip before taking the median so right-censored candidates remain in the distribution.
        values=np.clip(bank.lifetime,2,cap); order=np.argsort(values)
        out[i]=values[order[np.searchsorted(np.cumsum(w[order]),.5)]]
    return out,ess
