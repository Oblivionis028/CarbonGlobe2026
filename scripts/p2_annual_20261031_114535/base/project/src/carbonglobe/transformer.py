"""Hierarchical monthly/yearly Transformer with a known-initial-state anchor."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def positions(length: int, width: int) -> torch.Tensor:
    """Fixed positions keep a 20-year prefix identical to a 40-year prefix."""
    if width % 2:
        raise ValueError('Positional width must be even')
    time = torch.arange(length, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    result = torch.empty(length, width)
    result[:, 0::2] = torch.sin(time * frequency)
    result[:, 1::2] = torch.cos(time * frequency)
    return result


class AttentionBlock(nn.Module):
    """Pre-normalization attention with PyTorch SDPA; no attention across sites."""

    def __init__(self, width: int, heads: int, feedforward: int):
        super().__init__()
        if width % heads:
            raise ValueError('Attention width must be divisible by head count')
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(), nn.Linear(feedforward, width))

    def forward(self, x: torch.Tensor, *, causal: bool) -> torch.Tensor:
        b, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        attended = attended.transpose(1, 2).contiguous().reshape(b, length, width)
        x = x + self.output(attended)
        return x + self.ff(self.norm2(x))


class ProfileTransformer(nn.Module):
    """12 monthly tokens per year, followed by causal attention over 1-40 years.

    The initial_z input has own seven variables then 30 known sibling-age values.
    Training control/profile arms have identical parameters; control zeros the
    context slots outside the model. Future ecological labels never enter forward.
    """

    def __init__(self, monthly_width=64, annual_width=128, heads=4,
                 monthly_layers=1, annual_layers=2, monthly_ff=128, annual_ff=384):
        super().__init__()
        if monthly_layers < 1 or annual_layers < 1:
            raise ValueError('Both temporal levels need at least one attention layer')
        self.monthly_projection = nn.Linear(136, monthly_width)
        self.monthly_blocks = nn.ModuleList(
            AttentionBlock(monthly_width, heads, monthly_ff) for _ in range(monthly_layers))
        self.monthly_norm = nn.LayerNorm(monthly_width)
        self.annual_projection = nn.Linear(monthly_width + 37 + 2, annual_width)
        self.annual_blocks = nn.ModuleList(
            AttentionBlock(annual_width, heads, annual_ff) for _ in range(annual_layers))
        self.annual_norm = nn.LayerNorm(annual_width)
        self.head = nn.Sequential(nn.Linear(annual_width, 128), nn.SiLU(), nn.Linear(128, 2))
        self.register_buffer('month_position', positions(12, monthly_width))
        self.register_buffer('year_position', positions(40, annual_width))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, climate, initial_z, initial_scaled, initial_age, mode='anchored'):
        if mode != 'anchored':
            raise ValueError('V3 first experiment keeps the initial-state anchor')
        if climate.ndim != 4:
            raise ValueError('Expected batch x years x months x features')
        b, years, months, features = climate.shape
        if months != 12 or features != 136 or not 1 <= years <= 40:
            raise ValueError('Expected 1-40 years of actual monthly forcing')
        if initial_z.shape != (b, 37) or initial_scaled.shape != (b, 2) or initial_age.shape != (b,):
            raise ValueError('Initial state/context/age shapes differ from the climate batch')
        z = self.monthly_projection(climate.reshape(b * years, 12, 136))
        z = z + self.month_position.to(dtype=z.dtype)
        for layer in self.monthly_blocks:
            z = layer(z, causal=False)
        annual = self.monthly_norm(z).mean(dim=1).reshape(b, years, -1)
        year = torch.arange(years, dtype=initial_z.dtype, device=climate.device)
        current_age = (initial_age[:, None] + year[None]) / 500.0
        fraction = ((year + 1.0) / 40.0).expand(b, years)
        context = initial_z[:, None].expand(-1, years, -1)
        z = self.annual_projection(torch.cat([annual, context, current_age[..., None], fraction[..., None]], -1))
        z = z + self.year_position[:years].to(dtype=z.dtype)
        for layer in self.annual_blocks:
            z = layer(z, causal=True)
        return initial_scaled[:, None].float() + self.head(self.annual_norm(z)).float()


def build_model(cfg):
    keys = ['monthly_width', 'annual_width', 'heads', 'monthly_layers',
            'annual_layers', 'monthly_ff', 'annual_ff']
    return ProfileTransformer(**{k: cfg[k] for k in keys})
