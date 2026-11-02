"""Portable FT5 checkpoint loader; use the inference policy, not bare state_dict.

The release keeps the original package under source/base. Inputs to model.forward
MUST already use the copied training normalization; physical CO2 must never be
zeroed before normalization. Only the new masked seed26 member ignores columns8:32.
The retained old GRU27/28 members keep their original unmasked inference policy.
"""
from pathlib import Path
import sys
import numpy as np
import torch

BASE=Path(__file__).resolve().parent/'source/base'
sys.path[:0]=[str(BASE/'src'),str(BASE/'scripts/resilient_v2')]
from carbonglobe.profile_gru import ProfileGRU
from carbonglobe.profile_data import initial_features,restore_future
from carbonglobe.core import AGES


def normalize_monthly(raw_monthly,statistics):
    """Unchanged original normalization. No physical-unit CO2 replacement."""
    x=np.array(raw_monthly,dtype='float32',copy=True)
    if x.ndim!=4 or x.shape[2:]!=(12,136):raise ValueError('Expected site,year,month,136')
    x-=statistics['x_mean'];x/=statistics['x_std']+np.float32(1e-10)
    if not np.isfinite(x).all():raise ValueError('Nonfinite normalized climate')
    return x


def apply_normalized_policy(climate,policy):
    if policy=='control':return climate
    if policy!='CO2_ignored':raise ValueError('Explicit policy must be control or CO2_ignored')
    result=climate.clone()
    result[...,8:32]=0.
    return result


class FT5PolicyGRU(ProfileGRU):
    def __init__(self,policy):
        if policy not in ('control','CO2_ignored'):raise ValueError('Unknown policy')
        super().__init__(monthly_hidden=128,annual_hidden=256)
        self.ft5_policy=policy

    def forward(self,climate_normalized,initial_z,initial_scaled,initial_age,arm='anchored'):
        if arm!='anchored':raise ValueError('FT5 was trained with the anchored output')
        climate=apply_normalized_policy(climate_normalized,self.ft5_policy)
        return super().forward(climate,initial_z,initial_scaled,initial_age,arm)


def load_ft5_model(checkpoint_path,*,policy,device='cpu'):
    """policy is required because the plain checkpoint does not store the mask."""
    if policy not in ('control','CO2_ignored'):raise ValueError('Explicit FT5 policy is required')
    blob=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    expected={'control':'control','CO2_ignored':'profile'}[policy]
    if blob.get('arm')!=expected:raise ValueError('Checkpoint arm and inference policy disagree')
    if blob.get('years')!=40 or blob.get('seed')!=20261026:raise ValueError('Unexpected FT5 checkpoint scope')
    model=FT5PolicyGRU(policy)
    model.load_state_dict(blob['state_dict'],strict=True)
    return model.to(device).eval()


def initial_context(raw_initial,statistics):
    """Both policies use the real37-value profile, including logical control."""
    initial=np.asarray(raw_initial,dtype='float32')
    if initial.ndim!=3 or initial.shape[1:]!=(15,7):raise ValueError('Expected site,15ages,7')
    context,base=initial_features(initial,statistics,'profile')
    return context,base,np.tile(AGES,len(initial)).astype('float32')


def restore_provided_initial(provided_y0):
    """Existing empirical R2 only; no new correction and no clipping of all7 states."""
    return restore_future(provided_y0)
