"""Matched hierarchical GRUs for direct-state and recursive-change forecasting."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .core import AGES, SCALE


class TemporalGRU(nn.Module):
    def __init__(self, monthly_hidden=128, annual_hidden=256):
        super().__init__()
        self.monthly = nn.GRU(136, monthly_hidden, batch_first=True)
        self.initial = nn.Linear(8, annual_hidden)
        # Monthly embedding + all 7 initial states + current age + year fraction
        # + two feedback slots. Direct forecasting zeros only the feedback slots.
        self.annual = nn.GRUCell(monthly_hidden + 11, annual_hidden)
        self.head = nn.Sequential(nn.Linear(annual_hidden, 128), nn.SiLU(), nn.Linear(128, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, climate, initial_z, initial_scaled, initial_age, mode):
        if mode not in {'direct', 'recursive'}:
            raise ValueError('Unknown forecast strategy')
        b, years, months, features = climate.shape
        if months != 12 or features != 136:
            raise ValueError('Expected monthly forcing, not repeated ecological labels')
        monthly, _ = self.monthly(climate.reshape(b * years, months, features))
        annual = monthly[:, -1].reshape(b, years, -1)
        h = torch.tanh(self.initial(torch.cat([initial_z, torch.log1p(initial_age)[:, None] / np.log(501.)], -1)))
        current = initial_scaled.float()
        outputs = []
        for year in range(years):
            age = ((initial_age + year) / 500.)[:, None]
            fraction = torch.full_like(age, (year + 1.) / 40.)
            feedback = current if mode == 'recursive' else torch.zeros_like(current)
            inputs = torch.cat([annual[:, year], initial_z, age, fraction, feedback], -1)
            h = self.annual(inputs, h)
            change = self.head(h).float()
            current = current + change if mode == 'recursive' else initial_scaled.float() + change
            outputs.append(current)
        return torch.stack(outputs, 1)


def matched_loss(prediction, truth, endpoint_weight=.5):
    # Same targets and weights for both arms. No true future state enters forward.
    sq = (prediction.float() - truth.float()).square()
    return endpoint_weight * sq[:, -1].mean() + (1-endpoint_weight) * sq.mean()


def normalize_initial(initial_raw, stats):
    z = (initial_raw - stats['y_mean']) / (stats['y_std'] + 1e-10)
    scaled = initial_raw[:, :2] / SCALE
    return z.astype('float32'), scaled.astype('float32')
