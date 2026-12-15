"""Compact recurrent and convolutional encoders of completed transition pairs.

They replace the transformer encoder when ``TransformerConfig.architecture`` is
``"gru"``, ``"lstm"`` or ``"tcn"``, so predictor architectures can be compared
under the same training objective and MPC.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalTemporalEncoder(nn.Module):
    """Two-tap dilated residual convolutions with no right padding."""
    def __init__(self, inputs: int, width: int, depth: int):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.layers = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size=2, dilation=2**i)
            for i in range(depth)
        )

    def forward(self, pairs):
        history = self.input(pairs).transpose(1, 2)
        for layer in self.layers:
            left = layer.dilation[0]
            history = history + F.gelu(layer(F.pad(history, (left, 0))))
        return history.transpose(1, 2)


class CausalHistoryPredictor(nn.Module):
    """Use completed pairs to condition a differentiable query readout.

    The prediction at prefix i reads only pairs before i, including during
    prefix supervision. The fixed-context decoder is shared by training and MPC.
    """
    def __init__(self, cfg, architecture):
        super().__init__()
        self.cfg = cfg
        self.architecture = architecture
        inputs = cfg.dim_x + cfg.dim_y
        if architecture == "tcn":
            self.encoder = CausalTemporalEncoder(inputs, cfg.d_model, cfg.n_layers)
        elif architecture in ("gru", "lstm"):
            layer = nn.GRU if architecture == "gru" else nn.LSTM
            self.encoder = layer(inputs, cfg.d_model, num_layers=cfg.n_layers, batch_first=True)
        else:
            raise ValueError(f"Unsupported causal encoder: {architecture}")
        self.readout = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.dim_x, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.dim_y),
        )

    def _prefix_states(self, xs, ys):
        zero = xs.new_zeros((len(xs), 1, self.cfg.d_model))
        if xs.shape[1] == 0:
            return zero
        encoded = self.encoder(torch.cat((xs, ys), dim=-1))
        if self.architecture != "tcn":
            encoded = encoded[0]
        return torch.cat((zero, encoded), dim=1)

    def encode_training_context(self, xs, ys):
        return self._prefix_states(xs, ys)[:, -1]

    def encode_context(self, xs, ys):
        return self.encode_training_context(xs, ys)

    def predict_with_context(self, context, x_query):
        return self.readout(torch.cat((context, x_query), dim=-1))

    def forward(self, xs, ys, x_query):
        states = self._prefix_states(xs, ys)
        queries = torch.cat((xs, x_query.unsqueeze(1)), dim=1)
        values = self.predict_with_context(states, queries)
        return values[:, -1], values[:, :-1]
