"""Annual conditional generation adapted from EcoDiffusion; no attention."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.mix = nn.Linear(width, width)
        self.padding = 2*dilation

    def forward(self, value):
        hidden = self.norm(value).transpose(1, 2)
        hidden = self.conv(F.pad(hidden, (self.padding, 0))).transpose(1, 2)
        return (value+self.mix(F.silu(hidden)))/math.sqrt(2)


class AnnualModel(nn.Module):
    def __init__(self, width=96, diffusion_steps=64):
        super().__init__()
        self.monthly = nn.GRU(136, 64, batch_first=True)
        self.history = nn.GRU(64, 128, batch_first=True)
        # Climate128 + own7 + all15*7 initial105 + reference7 + age2 + horizon1.
        self.condition = nn.Sequential(nn.Linear(250, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(width+2+32, width)
        self.blocks = nn.Sequential(*(CausalBlock(width, d) for d in (1, 2, 4, 8)))
        self.output = nn.Linear(width, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.steps = diffusion_steps
        edges = torch.arange(diffusion_steps+1, dtype=torch.float64)/diffusion_steps
        curve = torch.cos((edges+.008)/1.008*math.pi/2).square()
        beta = (1-curve[1:]/curve[:-1]).clamp(max=.999)
        self.register_buffer('alpha_bar', (1-beta).cumprod(0).float())

    def encode(self, climate, initial, reference, age):
        sites, years, months, channels = climate.shape
        if (months, channels) != (12, 136) or initial.shape != (sites, 15, 7):
            raise ValueError('Invalid monthly forcing or initial-state dimensions')
        if reference.shape != (sites, 15, years, 7) or age.shape != (sites, 15):
            raise ValueError('Invalid annual context dimensions')
        monthly, _ = self.monthly(climate.reshape(sites*years, 12, 136))
        history, _ = self.history(monthly[:, -1].reshape(sites, years, 64))
        elapsed = torch.arange(1, years+1, device=climate.device, dtype=torch.float32)
        current_age = age[:, :, None]+elapsed
        features = torch.cat([
            history[:, None].expand(-1, 15, -1, -1),
            initial[:, :, None].expand(-1, -1, years, -1),
            initial.flatten(1)[:, None, None].expand(-1, 15, years, -1),
            reference,
            current_age[..., None]/500.,
            torch.log1p(current_age)[..., None]/math.log(501),
            (elapsed/40.)[None, None, :, None].expand(sites, 15, -1, -1)
        ], -1)
        return self.condition(features).reshape(sites*15, years, -1)

    def denoise(self, condition, noisy, timestep):
        frequency = torch.exp(torch.arange(16, device=condition.device)*(-math.log(10000)/15))
        angle = timestep[:, None].float()*frequency[None]
        embedding = torch.cat([angle.sin(), angle.cos()], -1)
        combined = torch.cat([condition, noisy, embedding[:, None].expand(-1, condition.shape[1], -1)], -1)
        return self.output(self.blocks(self.input(combined))).float()

    def training_prediction(self, inputs, clean, kind):
        condition = self.encode(**inputs)
        if kind == 'direct':
            timestep = torch.full((len(clean),), self.steps-1, device=clean.device, dtype=torch.long)
            noisy = torch.zeros_like(clean)
        else:
            timestep = torch.randint(self.steps, (len(clean),), device=clean.device)
            alpha = self.alpha_bar[timestep, None, None]
            noisy = alpha.sqrt()*clean+(1-alpha).sqrt()*torch.randn_like(clean)
        return self.denoise(condition, noisy, timestep)

    def predict(self, inputs, kind, generator, samples=4, sampling_steps=8):
        condition = self.encode(**inputs)
        shape = (*condition.shape[:2], 2)
        if kind == 'direct':
            return self.denoise(condition, torch.zeros(shape, device=condition.device),
                                torch.full((shape[0],), self.steps-1, device=condition.device, dtype=torch.long))
        if samples != 4:
            raise ValueError('The registered point estimate uses exactly four antithetic draws')
        draws = [torch.randn(shape, device=condition.device, generator=generator) for _ in range(2)]
        times = torch.linspace(self.steps-1, 0, sampling_steps, device=condition.device).round().long()
        total = torch.zeros(shape, device=condition.device)
        for initial_noise in (draws[0], -draws[0], draws[1], -draws[1]):
            value = initial_noise
            for index, time in enumerate(times):
                timestep = time.expand(shape[0])
                clean = self.denoise(condition, value, timestep)
                if index == len(times)-1:
                    value = clean
                else:
                    alpha = self.alpha_bar[time]
                    next_alpha = self.alpha_bar[times[index+1]]
                    noise = (value-alpha.sqrt()*clean)/(1-alpha).sqrt()
                    value = next_alpha.sqrt()*clean+(1-next_alpha).sqrt()*noise
            total += value
        return total/samples


def objective(prediction, truth, ratio):
    errors = ((prediction-truth)*ratio).square()
    return .5*errors.mean()+.5*errors[:, -1].mean()
