"""Shared monthly encoders, age-conditioned annual dynamics, free residuals."""
from __future__ import annotations
import math
import torch
from torch import nn
from carbonglobe.core import AGES
from carbonglobe.transformer import AttentionBlock, positions


class AGBReferenceGRU(nn.Module):
    """Encode each site's climate once; all 15 ages retain their own annual state."""
    def __init__(self, monthly_hidden=128, annual_hidden=256):
        super().__init__()
        self.monthly = nn.GRU(136, monthly_hidden, batch_first=True)
        self.initial = nn.Linear(66, annual_hidden)
        self.annual = nn.GRU(monthly_hidden+65+7+2+2, annual_hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(annual_hidden, 128), nn.SiLU(), nn.Linear(128, 1))
        self.register_buffer('ages', torch.tensor(AGES, dtype=torch.float32))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, climate, context, ref_z, ref_scaled):
        b, years, months, features = climate.shape
        if (months, features) != (12, 136) or context.shape != (b, 15, 65):
            raise ValueError('GRU site, month or known-age context dimensions invalid')
        monthly, _ = self.monthly(climate.reshape(b*years, 12, 136))
        annual = monthly[:, -1].reshape(b, years, -1)
        age = self.ages[None, :, None].expand(b, -1, years)
        t = torch.arange(1, years+1, device=climate.device, dtype=climate.dtype)
        time_features = torch.stack([(age+t[None, None])/500.,
                                     (t/40.)[None, None].expand(b, 15, -1)], dim=-1)
        annual = annual[:, None].expand(-1, 15, -1, -1)
        values = torch.cat([annual, context[:, :, None].expand(-1, -1, years, -1),
                            ref_z, ref_scaled, time_features], -1).reshape(b*15, years, -1)
        logage = torch.log1p(self.ages)/math.log(501.)
        h = torch.tanh(self.initial(torch.cat([context, logage[None, :, None].expand(b, -1, -1)], -1)))
        hidden, _ = self.annual(values, h.reshape(1, b*15, -1).contiguous())
        return ref_scaled[..., 1:2].float()+self.head(hidden).reshape(b, 15, years, 1).float()


class FullAgeTemporalAttention(nn.Module):
    """Monthly attention -> causal annual attention -> same-year age attention.

    No operation attends across sites. Annual causal masking prevents future
    climate affecting an earlier output. Cross-age inputs are known initial
    states or computed hidden states, never teacher-forced ecological labels.
    """
    def __init__(self, monthly_width=64, annual_width=128, heads=4):
        super().__init__()
        self.monthly_projection = nn.Linear(136, monthly_width)
        self.monthly_block = AttentionBlock(monthly_width, heads, 128)
        self.monthly_norm = nn.LayerNorm(monthly_width)
        self.context_projection = nn.Linear(66, annual_width)
        self.initial_age_block = AttentionBlock(annual_width, heads, 256)
        self.annual_projection = nn.Linear(monthly_width+annual_width+7+2+2, annual_width)
        self.annual_blocks = nn.ModuleList([AttentionBlock(annual_width, heads, 384) for _ in range(2)])
        self.yearly_age_block = AttentionBlock(annual_width, heads, 256)
        self.final_norm = nn.LayerNorm(annual_width)
        self.head = nn.Sequential(nn.Linear(annual_width, 128), nn.SiLU(), nn.Linear(128, 2))
        self.register_buffer('ages', torch.tensor(AGES, dtype=torch.float32))
        self.register_buffer('month_position', positions(12, monthly_width))
        self.register_buffer('year_position', positions(40, annual_width))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, climate, context, ref_z, ref_scaled):
        b, years, months, features = climate.shape
        if (months, features) != (12, 136) or context.shape != (b, 15, 65):
            raise ValueError('Attention input dimensions invalid')
        z = self.monthly_projection(climate.reshape(b*years, 12, 136))
        z = self.monthly_block(z+self.month_position.to(z.dtype), causal=False)
        climate_annual = self.monthly_norm(z).mean(1).reshape(b, years, -1)
        logage = torch.log1p(self.ages)/math.log(501.)
        age_context = self.context_projection(torch.cat([context, logage[None, :, None].expand(b, -1, -1)], -1))
        age_context = self.initial_age_block(age_context, causal=False)
        t = torch.arange(1, years+1, device=climate.device, dtype=climate.dtype)
        age = self.ages[None, :, None].expand(b, -1, years)
        time_features = torch.stack([(age+t[None, None])/500.,
                                     (t/40.)[None, None].expand(b, 15, -1)], -1)
        z = self.annual_projection(torch.cat([
            climate_annual[:, None].expand(-1, 15, -1, -1),
            age_context[:, :, None].expand(-1, -1, years, -1), ref_z, ref_scaled, time_features], -1))
        z = z.reshape(b*15, years, -1)+self.year_position[:years].to(z.dtype)
        for block in self.annual_blocks: z = block(z, causal=True)
        z = z.reshape(b, 15, years, -1).permute(0, 2, 1, 3).reshape(b*years, 15, -1)
        z = self.yearly_age_block(z, causal=False)
        z = z.reshape(b, years, 15, -1).permute(0, 2, 1, 3)
        return ref_scaled.float()+self.head(self.final_norm(z)).float()


def build_model(kind, cfg):
    if kind == 'gru': return AGBReferenceGRU(cfg['monthly_hidden'], cfg['annual_hidden'])
    if kind == 'attention': return FullAgeTemporalAttention(cfg['monthly_width'], cfg['annual_width'], cfg['heads'])
    raise ValueError('Unknown neural family')


def loss_value(prediction, truth, kind):
    if kind == 'gru': truth = truth[..., 1:2]
    sq = (prediction.float()-truth.float()).square()
    return .5*sq.mean()+.5*sq[:, :, -1].mean()
