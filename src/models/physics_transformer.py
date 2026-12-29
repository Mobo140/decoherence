"""Transformer with measured physics scalars after pooling.

The ordinary encoder and shared training loop are retained. The time control
and both physics arms have identical parameter counts and common initial
encoder/head weights; additional scalar weights start at zero. Only their
information and the explicitly declared residual output differ.
"""
from __future__ import annotations

import dataclasses
import io
import numpy as np
import torch
from torch import nn

from src.data.kondo_physics_features import (
    KondoPhysicsFeatures, PAULI_NAMES, CONTEXT_NAMES, CONTEXT_SCALE_FLOORS)
from src.domain.value_objects import PredictionResult
from src.models.transformer import TransformerNet, TransformerPredictor
from src.models.physics_prior import remaining_to_risk
from src.training.standardize import Standardizer


class ContextTransformerNet(TransformerNet):
    def __init__(self, n_features, d_model, n_heads, n_layers, dim_ff, dropout):
        super().__init__(n_features,d_model,n_heads,n_layers,dim_ff,dropout)
        for head in (self.regression_head,self.risk_head):
            previous = head[0]
            extended = nn.Linear(d_model+len(CONTEXT_NAMES),previous.out_features)
            with torch.no_grad():
                extended.weight.zero_()
                extended.weight[:,:d_model].copy_(previous.weight)
                extended.bias.copy_(previous.bias)
            head[0] = extended

    def forward(self, x, context):
        h = self.encoder(self.pos_enc(self.input_proj(x))).mean(dim=1)
        combined = torch.cat((h,context),dim=-1)
        return self.regression_head(combined).squeeze(-1), self.risk_head(combined).squeeze(-1)


@dataclasses.dataclass
class PhysicsTransformerPredictor(TransformerPredictor):
    """Time-only, measurement-derived features, or features plus residual.

    This port supports only the declared positive-J XXZ tomography protocol.
    It has no argument for an exact density matrix, a latent bath parameter,
    an initial coherence, or a full trajectory.
    """
    physics_mode: str = 'features'
    n_shots: int = 1000
    time_horizon: float = 800.
    feature_names: tuple[str,...] = dataclasses.field(default=(),init=False)
    context_scaler: Standardizer = dataclasses.field(default_factory=Standardizer,init=False,repr=False)

    def __post_init__(self):
        super().__post_init__()
        if self.physics_mode not in ('time','features','residual'):
            raise ValueError('physics_mode must be time, features or residual.')
        if self.target_transform!='identity':
            raise ValueError('Signed physics residuals require the identity target transform.')
        KondoPhysicsFeatures(self.n_shots,self.time_horizon)

    def _build_net(self, n_features):
        return ContextTransformerNet(n_features,self.d_model,self.n_heads,
                                     self.n_layers,self.dim_ff,self.dropout)

    def _context(self, windows, t_obs):
        if self.physics_mode=='time':
            x=np.asarray(windows)
            out=np.zeros((*x.shape[:-2],len(CONTEXT_NAMES)),dtype=np.float32)
            out[...,0]=t_obs
            return out
        return KondoPhysicsFeatures(self.n_shots,self.time_horizon).transform(
            windows,self.feature_names,t_obs,self.dt)

    def _prepare_fit(self, ds):
        if len(ds.feature_names)!=15 or set(ds.feature_names)!=set(PAULI_NAMES):
            raise ValueError('Physics Transformer requires the declared fifteen-channel tomography schema.')
        self.feature_names=tuple(ds.feature_names)
        self.dt=float(ds.metadata.get('dt',float('nan')))
        if not np.isfinite(self.dt) or self.dt<=0:
            raise ValueError('The dataset must declare its known measurement spacing dt.')
        values=self._context(ds.sequences[ds.train_idx],ds.t_obs[ds.train_idx])
        self.context_scaler=Standardizer(values.mean(axis=0),
            np.maximum(values.std(axis=0),CONTEXT_SCALE_FLOORS))

    def _regression_values(self, ds, idx):
        target=ds.remaining_time[idx]
        if self.physics_mode=='residual':
            target=target-self._context(ds.sequences[idx],ds.t_obs[idx])[...,7]
        if not np.isfinite(target).all():
            raise ValueError('Regression targets must be finite.')
        return target

    def _batch_arrays(self, ds, idx):
        return (*super()._batch_arrays(ds,idx),
                self.context_scaler.apply(self._context(ds.sequences[idx],ds.t_obs[idx])))

    def _batch_loss(self, batch, reg_loss, bce):
        xb,yb,rb,context=(x.to(self.device) for x in batch)
        predicted,risk=self.net(xb,context)
        return reg_loss(predicted,yb)+self.risk_weight*bce(risk,rb)

    def predict(self, window, t_obs, horizon):
        if self.net is None:
            raise RuntimeError('PhysicsTransformerPredictor is not trained.')
        context=self._context(window,t_obs)
        self.net.eval()
        with torch.no_grad():
            scalar=torch.tensor(self.context_scaler.apply(context),dtype=torch.float32,
                                device=self.device).unsqueeze(0)
            value,_=self.net(self._standardise_window(window),scalar)
            remaining=float(value.item())*self.target_scaler.std+self.target_scaler.mean
            if self.physics_mode=='residual': remaining+=float(context[7])
            remaining=max(0.,remaining)
            predicted=float(np.clip(t_obs+remaining,max(0.,t_obs),max(0.,t_obs,self.t_max)))
        return PredictionResult(predicted,remaining_to_risk(remaining,horizon),horizon)

    def _checkpoint_options(self):
        return dict(physics_context_version=1,physics_mode=self.physics_mode,n_shots=self.n_shots,
                    time_horizon=self.time_horizon,feature_names=self.feature_names,
                    context_mean=self.context_scaler.mean,context_std=self.context_scaler.std)

    @classmethod
    def _restore_options(cls, checkpoint):
        if checkpoint.get('physics_context_version')!=1:
            raise ValueError('Unknown measured-physics feature contract.')
        return {k:checkpoint[k] for k in ('physics_mode','n_shots','time_horizon')}

    @classmethod
    def from_bytes(cls, data):
        model=super().from_bytes(data)
        checkpoint=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
        model.feature_names=tuple(checkpoint['feature_names'])
        model.context_scaler=Standardizer(checkpoint['context_mean'],checkpoint['context_std'])
        return model
