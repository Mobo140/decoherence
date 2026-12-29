"""Alternative window encoders with the existing scaling, loss and prediction contract.

Depth recurrence is a computation on one observed window, not additional
physical evolution or access to future measurements.
"""
from __future__ import annotations

import dataclasses

import torch
from torch import nn

from src.models.transformer import SinusoidalPE, TransformerNet, TransformerPredictor


class DepthTransformerNet(TransformerNet):
    """One shared layer or an untied stack, with identical fixed step encodings."""

    def __init__(self, n_features, d_model, n_heads, dim_ff, dropout, passes, tied):
        super().__init__(n_features, d_model, n_heads, 1 if tied else passes,
                         dim_ff, dropout)
        self.passes = passes
        self.tied = tied
        # This code is fixed, has no trained parameters, and is exactly zero
        # at step 0. One pass therefore retains the original network mapping.
        code = SinusoidalPE(d_model, passes).pe
        self.register_buffer("step_code", code - code[:, :1])

    def forward(self, x):
        if self.passes == 1:
            return super().forward(x)
        h = self.pos_enc(self.input_proj(x))
        for k in range(self.passes):
            layer = self.encoder.layers[0 if self.tied else k]
            h = layer(h + self.step_code[:, k:k + 1])
        pooled = h.mean(dim=1)
        return (self.regression_head(pooled).squeeze(-1),
                self.risk_head(pooled).squeeze(-1))


class TemporalBlock(nn.Module):
    """Depthwise temporal convolution followed by channel mixing and a residual."""

    def __init__(self, width, hidden, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, groups=width),
            nn.Conv1d(width, hidden, 1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, width, 1), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.mix(self.norm(x).transpose(1, 2)).transpose(1, 2)


class TemporalConvNet(nn.Module):
    """Small TCN control; four dilations cover a 31-point receptive field.

    Symmetric convolutions use only the supplied past window. This is a
    sequence-to-scalar model, not an autoregressive forecasting model.
    """

    def __init__(self, n_features, d_model, dim_ff, dropout):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = SinusoidalPE(d_model)
        self.blocks = nn.Sequential(*(TemporalBlock(d_model, dim_ff, d, dropout)
                                      for d in (1, 2, 4, 8)))
        self.regression_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(),
                                            nn.Dropout(dropout), nn.Linear(64, 1))
        self.risk_head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        pooled = self.blocks(self.pos_enc(self.input_proj(x))).mean(dim=1)
        return (self.regression_head(pooled).squeeze(-1),
                self.risk_head(pooled).squeeze(-1))


@dataclasses.dataclass
class WindowEncoderPredictor(TransformerPredictor):
    """Swap only the encoder; inherit the tested train/validation and I/O stages."""

    encoder_kind: str = "looped"
    passes: int = 1
    n_layers: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.encoder_kind not in ("looped", "untied", "tcn"):
            raise ValueError("encoder_kind must be looped, untied or tcn.")
        if not isinstance(self.passes, int) or isinstance(self.passes, bool) or self.passes < 1:
            raise ValueError("passes must be a positive integer.")
        if self.n_layers != 1:
            raise ValueError("Use passes for encoder depth; n_layers must remain 1.")
        if self.encoder_kind == 'tcn' and self.passes != 1:
            raise ValueError('TCN has a fixed convolution stack; passes must be 1.')

    def _build_net(self, n_features):
        if self.encoder_kind == "tcn":
            return TemporalConvNet(n_features, self.d_model, self.dim_ff, self.dropout)
        return DepthTransformerNet(n_features, self.d_model, self.n_heads,
                                   self.dim_ff, self.dropout, self.passes,
                                   tied=self.encoder_kind == "looped")

    def _checkpoint_options(self):
        return dict(window_encoder_kind=self.encoder_kind, passes=self.passes)

    @classmethod
    def _restore_options(cls, checkpoint):
        return dict(encoder_kind=checkpoint["window_encoder_kind"], passes=checkpoint["passes"])
