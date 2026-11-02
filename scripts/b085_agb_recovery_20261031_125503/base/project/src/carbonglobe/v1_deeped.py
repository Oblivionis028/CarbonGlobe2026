"""PyTorch adaptation of upstream MM_LSTM_Age_v2 (not a TF checkpoint port).

Source: zhwang0/carbon-globe@a99036367b76a2a7c738bc0e8530a5e57415c2dc
LSTM-LSTNet-DeepED/models/model.py lines 207-268.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn


class SigmoidAttentionLSTM(nn.Module):
    """Seven independent Keras-style LSTMs with activation='sigmoid'.

    Both candidate and cell-output activations are sigmoid; gate activation is
    sigmoid too. A default torch LSTM would silently implement another model.
    """
    def __init__(self, inputs, hidden, branches=7):
        super().__init__()
        self.hidden = hidden
        self.wx = nn.Parameter(torch.empty(branches, inputs, 4 * hidden))
        self.wh = nn.Parameter(torch.empty(branches, hidden, 4 * hidden))
        self.bias = nn.Parameter(torch.zeros(branches, 1, 4 * hidden))
        nn.init.uniform_(self.wx, -1 / math.sqrt(hidden), 1 / math.sqrt(hidden))
        nn.init.uniform_(self.wh, -1 / math.sqrt(hidden), 1 / math.sqrt(hidden))
        with torch.no_grad():
            self.bias[:, :, hidden:2 * hidden].fill_(1)

    def forward(self, x):
        # x: (branch,batch,month,feature); weights remain branch-specific.
        n, b, t, _ = x.shape
        gates = torch.bmm(x.reshape(n, b * t, -1), self.wx).reshape(n, b, t, -1)
        h = x.new_zeros(n, b, self.hidden)
        c = torch.zeros_like(h)
        outputs = []
        for k in range(t):
            i, f, g, o = (gates[:, :, k] + torch.bmm(h, self.wh) + self.bias).chunk(4, -1)
            c = f.sigmoid() * c + i.sigmoid() * g.sigmoid()
            h = o.sigmoid() * c.sigmoid()
            outputs.append(h)
        return torch.stack(outputs, 2)


class DeepED(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.ecos = nn.LSTM(151, hidden, batch_first=True)
        self.data = nn.ModuleList(nn.LSTM(hidden + 4, hidden, batch_first=True) for _ in range(7))
        self.attention = SigmoidAttentionLSTM(hidden + 4, hidden)
        self.temporal = nn.ModuleList(nn.LSTM(hidden, hidden, batch_first=True) for _ in range(7))
        dense = hidden // 4
        self.head = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                               nn.Linear(hidden, dense), nn.ReLU()) for _ in range(7))
        self.final = nn.ModuleList(nn.Linear(dense + 3, 1) for _ in range(7))
        # Match the Keras unit forget-bias convention. Initialization otherwise
        # uses PyTorch defaults and is an explicitly documented difference.
        for layer in [self.ecos, *self.data, *self.temporal]:
            with torch.no_grad():
                layer.bias_ih_l0.zero_()
                layer.bias_hh_l0.zero_()
                layer.bias_ih_l0[hidden:2 * hidden].fill_(1)

    def forward(self, climate, state, age):
        ecosystem, _ = self.ecos(torch.cat([climate, age[:, None, :].expand(-1, 12, -1)], -1))
        branch = []
        for j in range(7):
            triplet = age[:, [0, 1 + j, 8 + j]]
            initial = torch.cat([state[:, j:j + 1], triplet], -1)
            branch.append(torch.cat([initial[:, None, :].expand(-1, 12, -1), ecosystem], -1))
        att = self.attention(torch.stack(branch))
        out = []
        for j in range(7):
            sequence, _ = self.data[j](branch[j])
            temporal, _ = self.temporal[j](sequence * att[j])
            dense = self.head[j](temporal[:, -1])
            delta = self.final[j](torch.cat([dense, branch[j][:, -1, 1:4]], -1))
            out.append(state[:, j:j + 1] + delta)
        return torch.cat(out, -1)


def cumulative_loss(prediction, truth, trajectories, weight=0.6):
    """Official one-year MSE plus five-year overlapping error-sum penalty."""
    diff = (prediction.float() - truth.float()).reshape(trajectories, 40, 7)
    mse = diff.square().mean()
    window = diff.unfold(1, 5, 1).sum(-1).square().mean()
    return mse + weight * window, mse, window


def apply_height_rule(next_raw, current_raw, enabled=True):
    # Official evaluation postprocessing; no change to other targets.
    if enabled:
        next_raw = next_raw.clone()
        next_raw[:, 0] = torch.where(current_raw[:, 0] < 1, 0., next_raw[:, 0])
    return next_raw


def age_features(indices, year, stats):
    from .core import AGES
    index = np.asarray(indices)
    current = (AGES[index] + np.asarray(year)) / 500.
    # Upstream normalizes slope with the same (slope - y_mean) / y_std formula.
    mean = (stats['age_mean'][index] - stats['y_mean']) / (stats['y_std'] + 1e-10)
    slope = (stats['age_slope'][index] - stats['y_mean']) / (stats['y_std'] + 1e-10)
    return np.concatenate([current.reshape(-1, 1), mean, slope], -1).astype(np.float32)
