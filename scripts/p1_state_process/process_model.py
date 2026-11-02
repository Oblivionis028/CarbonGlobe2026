"""Paper-inspired physical-state feedback; no attention or supplied actions."""
from __future__ import annotations
import torch
from torch import nn


class StateProcess(nn.Module):
    """Shared forcing history, explicit four-state rollout, paired height coupling.

    Both arms have identical parameters. The only paired difference is whether
    the remaining-state decoder receives predicted next height or a zero slot.
    No true future state or intervention is an argument of forward().
    """
    def __init__(self, coupled=False):
        super().__init__(); self.coupled = coupled
        self.monthly = nn.GRU(136, 64, batch_first=True)
        self.climate_history = nn.GRU(64, 128, batch_first=True)
        self.transition = nn.Sequential(nn.Linear(164, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.height_delta = nn.Linear(128, 1)
        self.remaining_delta = nn.Sequential(nn.Linear(129, 128), nn.SiLU(), nn.Linear(128, 3))
        nn.init.zeros_(self.height_delta.weight); nn.init.zeros_(self.height_delta.bias)
        nn.init.zeros_(self.remaining_delta[-1].weight); nn.init.zeros_(self.remaining_delta[-1].bias)

    def forward(self, climate, initial, profile, age):
        n, years, months, drivers = climate.shape
        if (months, drivers) != (12, 136) or initial.shape != (n,15,4) or profile.shape != (n,30) or age.shape != (n,15):
            raise ValueError('Unexpected state-process input dimensions')
        monthly, _ = self.monthly(climate.reshape(n*years,12,136))
        history, _ = self.climate_history(monthly[:,-1].reshape(n,years,64))
        state = initial.float(); outputs=[]
        for t in range(years):
            current_age=age+t
            features=torch.cat([history[:,t,None].expand(-1,15,-1),state,
                profile[:,None].expand(-1,15,-1),current_age[...,None]/500.,
                torch.log1p(current_age)[...,None]/6.2166061010848646],-1)
            z=self.transition(features)
            next_h=state[...,:1]+self.height_delta(z).float()
            condition=next_h if self.coupled else torch.zeros_like(next_h)
            other=state[...,1:]+self.remaining_delta(torch.cat([z,condition],-1)).float()
            state=torch.cat([next_h,other],-1)
            outputs.append(state)
        return torch.stack(outputs,2)


def objective(prediction,truth,scale_ratio):
    main=((prediction[...,:2]-truth[...,:2])*scale_ratio).square()
    aux=(prediction[...,2:4]-truth[...,2:4]).square().mean()
    return .5*main.mean()+.5*main[:,:,-1].mean()+.1*aux
