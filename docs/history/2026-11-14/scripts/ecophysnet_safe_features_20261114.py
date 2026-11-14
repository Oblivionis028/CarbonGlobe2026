"""Prepare site-only PCHIP and H-to-AGB references without future labels.

Inputs are established read-only year-zero profile caches, not the external
notebook. Outputs are new small feature caches under this workspace. Neither a
model nor its predictions are trained or changed by this script.
"""
from datetime import datetime
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path('D:/KAGGLE/CarbonGlobe2026')
PROFILE = PROJECT / 'artifacts/runs/20261028_011929_15age_profile_full'
TARGET = PROJECT / 'artifacts/cache/cg_expanded_31ca48c962b56939'
FUTURE = ROOT / 'outputs/P0040_T5_full_20261102/derived/future_state.npy'
OUT = ROOT / 'outputs/EcoPhysNet安全特征_20261114'
SCALE = np.array([10.90645, 3.39567], dtype=np.float64)
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500], dtype=np.float64)


def age_reference(state):
    """Year-zero H/AGB -> adapted log-age PCHIP reference at +40."""
    raw = np.asarray(state, dtype=np.float64).copy()
    assert raw.ndim == 3 and raw.shape[1:] == (15,2) and np.isfinite(raw).all()
    # Keep the nonnegative constraint for height/AGB but do not assume that
    # the public notebook's 35 m height ceiling is universally valid.
    raw[:,:,0] = np.maximum(raw[:,:,0], 0)
    raw[:,:,1] = np.maximum(raw[:,:,1], 0)
    grid = np.log(AGES)
    wanted = np.log(AGES + 40)
    idx = np.clip(np.searchsorted(grid,wanted)-1, 0, 13)
    w = (wanted-grid[idx])/(grid[idx+1]-grid[idx])
    w = np.where(wanted > grid[-1], 1+.25*(w-1), w)
    linear = raw[:,idx] + w[None,:,None]*(raw[:,idx+1]-raw[:,idx])
    pchip = PchipInterpolator(grid, raw.transpose(1,0,2), axis=0, extrapolate=True)(wanted).transpose(1,0,2)
    pchip[:,-1,:] = .5*(pchip[:,-1,:]+linear[:,-1,:])
    pchip[:,:,0] = np.maximum(pchip[:,:,0],0)
    pchip[:,:,1] = np.maximum(pchip[:,:,1],0)
    return pchip


def site_allometry(state, target_height):
    """Empirical AGB(H) interpolation using only each site's 15 initial ages."""
    state = np.asarray(state, dtype=np.float64)
    h = np.maximum(state[:,:,0], 0)
    a = np.maximum(state[:,:,1], 0)
    h_target = np.asarray(target_height, dtype=np.float64)
    assert h.shape == a.shape == h_target.shape and h.shape[1] == 15
    order = np.argsort(h, axis=1, kind='stable')
    hs = np.take_along_axis(h,order,axis=1)
    agbs = np.take_along_axis(a,order,axis=1)
    n = len(h)
    output = np.empty_like(h)
    for j in range(15):
        hi = h_target[:,j]
        idx = np.clip(np.sum(hs <= hi[:,None],axis=1)-1,0,13)
        rows = np.arange(n)
        hlo,hhi = hs[rows,idx],hs[rows,idx+1]
        alo,ahi = agbs[rows,idx],agbs[rows,idx+1]
        dh = hhi-hlo
        weight = np.full(n,.5,dtype=np.float64)
        np.divide(hi-hlo,dh+1e-6,out=weight,where=dh>1e-4)
        weight = np.clip(weight,-.25,1.35)
        output[:,j] = np.maximum(alo+weight*(ahi-alo),0)
    return output


def feature_block(state):
    ref = age_reference(state)
    agb_h = site_allometry(state,ref[:,:,0])
    features = np.concatenate([ref,agb_h[...,None]],axis=2).astype(np.float32)
    assert features.shape == (len(state),15,3) and np.isfinite(features).all()
    assert (features >= 0).all()
    return features


def hash_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checks():
    zeros = np.zeros((3,15,2),dtype=np.float64)
    assert np.array_equal(feature_block(zeros),np.zeros((3,15,3),dtype=np.float32))
    h = np.arange(1,16,dtype=np.float64)
    state = np.stack([h,2*h],axis=1)[None]
    got = site_allometry(state,h[None])
    np.testing.assert_allclose(got,2*h[None],atol=2.1e-6)
    ties = np.ones((2,15,2),dtype=np.float64)
    assert np.isfinite(feature_block(ties)).all()
    print('passed zero, exact height/biomass and repeated-height checks',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks()
    record = {'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),
        'features':['pchip_reference_height_raw','pchip_reference_AGB_raw','site_AGB_given_pchip_reference_height_raw'],
        'source':'same-site initial H/AGB only; no year40 labels or future hidden states',
        'future_initial':'previous empirical R2 restoration, not officially confirmed',
        'height_reference_upper_limit':None,
        'feature_model_training':False,'candidate_created':False,'outputs':{}}
    for split,n in (('train',52814),('val',338),('holdout',1000),('future',12342)):
        src = FUTURE if split == 'future' else PROFILE/f'{split}_profile.npy'
        inp = np.load(src,mmap_mode='r',allow_pickle=False)
        assert not inp.flags.writeable
        if split == 'future':
            assert inp.shape == (n,15,2)
        else:
            assert inp.shape == (n,30)
            # Profiles are raw H/AGB; cached initial features preserve age order.
            features = np.load(TARGET/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
            for i in [0,n-1]:
                np.testing.assert_allclose(inp[i,:15],features[15*i:15*(i+1),408],rtol=1e-6,atol=1e-5)
                np.testing.assert_allclose(inp[i,15:],features[15*i:15*(i+1),409],rtol=1e-6,atol=1e-5)
        dest = np.lib.format.open_memmap(OUT/f'{split}_features.npy',mode='w+',dtype='float32',shape=(n,15,3))
        for start in range(0,n,512):
            end = min(start+512,n)
            if split == 'future':
                initial = np.asarray(inp[start:end],dtype=np.float64)*SCALE
            else:
                p = np.asarray(inp[start:end],dtype=np.float64)
                initial = np.stack([p[:,:15],p[:,15:]],axis=2)
            dest[start:end] = feature_block(initial)
        dest.flush()
        assert np.isfinite(dest).all()
        record['outputs'][split] = {'sites':n,'source':str(src),'source_sha256':hash_file(src),
            'sha256':hash_file(OUT/f'{split}_features.npy'),
            'min':np.min(dest,axis=(0,1)).tolist(),'max':np.max(dest,axis=(0,1)).tolist()}
        print(split,n,'sites prepared',flush=True)
        del dest
    (OUT/'feature_provenance.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('complete',flush=True)


if __name__ == '__main__':
    main()
