"""Prepare or train a full-site AGB feature-only controlled comparison.

Default is a read-only preflight, not training.  --train explicitly trains one
CPU LightGBM and checks available RAM first.  All outputs are new workspace
files; raw arrays, P8, frozen baselines, and Kaggle remain untouched.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path('D:/KAGGLE/CarbonGlobe2026')
CACHE = PROJECT / 'artifacts/cache/cg_expanded_31ca48c962b56939'
PROFILE = PROJECT / 'artifacts/runs/20261028_011929_15age_profile_full'
FROZEN = PROJECT / 'artifacts/releases/20261028_011929_15age_profile_full_archive/lgb_seed20261026'
EXTRA = ROOT / 'outputs/EcoPhysNet安全特征_20261114'
REPLAY = ROOT / 'outputs/LB3_historical_replay_20261102'
OUT = ROOT / 'outputs/EcoPhysNet安全特征AGB全量_20261114_retry1'
SCALE = np.array([10.90645,3.39567],dtype=np.float64)
N = {'train':52814,'val':338,'holdout':1000,'future':12342}
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from carbonglobe.profile_data import future_tree_blocks, restore_future, age_profile  # noqa: E402
from carbonglobe.data import climate_summary, zip_memmap  # noqa: E402
from ecophysnet_safe_features_20261114 import feature_block  # noqa: E402


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, value):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def save_model_text(path, model, num_iteration):
    """Use Python's Unicode-safe file handling on Windows."""
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(model.model_to_string(num_iteration=num_iteration),encoding='utf-8')
    temp.replace(path)


def mmap(path):
    x=np.load(path,mmap_mode='r',allow_pickle=False)
    assert not x.flags.writeable
    return x


def available_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),
                  ('available',ctypes.c_ulonglong),('total_page',ctypes.c_ulonglong),
                  ('available_page',ctypes.c_ulonglong),('total_virtual',ctypes.c_ulonglong),
                  ('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
    m=MemoryStatus();m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError('Cannot check physical RAM; refusing to start full training.')
    return int(m.available)


class Rows(lgb.Sequence):
    batch_size=4096
    def __init__(self,base,profile,extra):
        self.base,self.profile,self.extra=base,profile,extra
    def __len__(self):
        return len(self.base)
    def __getitem__(self,index):
        if isinstance(index,slice):
            index=np.arange(*index.indices(len(self)))
        scalar=np.ndim(index)==0
        rows=np.asarray(index,dtype=np.int64).reshape(-1)
        x=np.empty((len(rows),449),dtype=np.float64)
        x[:,:416]=self.base[rows]
        x[:,416:446]=self.profile[rows//15]
        x[:,446:]=self.extra.reshape(-1,3)[rows]
        assert np.isfinite(x).all()
        return x[0] if scalar else x


def preflight():
    pointer=json.loads((ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_text(encoding='utf-8'))
    assert sha(pointer['CSV_path'])==pointer['CSV_sha256']
    provenance=json.loads((EXTRA/'feature_provenance.json').read_text(encoding='utf-8'))
    data={}
    for split,n in N.items():
        extra=mmap(EXTRA/f'{split}_features.npy')
        assert extra.shape==(n,15,3) and sha(EXTRA/f'{split}_features.npy')==provenance['outputs'][split]['sha256']
        if split=='future':continue
        base=mmap(CACHE/f'{split}_features.npy')
        prof=mmap(PROFILE/f'{split}_profile.npy')
        target=mmap(CACHE/f'{split}_target.npy')
        ids=mmap(CACHE/f'{split}_ids.npy')
        assert base.shape==(n*15,416) and prof.shape==(n,30) and target.shape==(n*15,2) and ids.shape==(n,)
        data[split]={'base':base,'profile':prof,'target':target,'extra':extra,'ids':ids}
    assert len(np.unique(np.concatenate([data[s]['ids'] for s in ('train','val','holdout')])))==54152
    v=data['val']; rows=Rows(v['base'],v['profile'],v['extra'])
    x=rows[:240]
    frozen=lgb.Booster(model_file=str(FROZEN/'profile_agb.txt'))
    pred=frozen.predict(x[:,:446],num_threads=2)+np.asarray(v['base'][:240,409])/SCALE[1]
    stored=mmap(FROZEN/'profile_val_endpoint.npy')[:240,1]
    np.testing.assert_allclose(pred,stored,rtol=2e-6,atol=1e-6)
    i=np.array([0,14,15,len(rows)-1])
    assert rows[i].shape==(4,449) and rows[0].shape==(449,)
    np.testing.assert_array_equal(rows[0][446:],v['extra'][0,0])
    cfg=json.loads((PROJECT/'configs/profile_full.json').read_text(encoding='utf-8'))
    stored_future=mmap(FROZEN/'profile_future_raw_scaled.npy')
    future_extra=mmap(EXTRA/'future_features.npy')
    future_state=mmap(ROOT/'outputs/P0040_T5_full_20261102/derived/future_state.npy')
    for si,scenario in enumerate(('ssp126','ssp585')):
        path=Path(cfg['test_dir'])/f'test_{scenario}.npz'
        x=zip_memmap(path,'test_x.npy');y=zip_memmap(path,'test_y0.npy')
        initial=restore_future(y[:2])
        climate=climate_summary(x[:2])
        fb=np.empty((2,15,416),dtype=np.float32)
        fb[:,:,:408]=climate[:,None];fb[:,:,408:415]=initial
        fb[:,:,415]=np.log1p([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])[None]
        profile=age_profile(initial)
        first=si*6171
        ex=np.asarray(future_extra[first:first+2])
        np.testing.assert_allclose(initial[:,:,:2]/SCALE,future_state[first:first+2],rtol=2e-6,atol=2e-6)
        np.testing.assert_allclose(feature_block(initial[:,:,:2]),ex,rtol=2e-5,atol=2e-5)
        pred=frozen.predict(Rows(fb.reshape(-1,416),profile,ex)[:][:,:446],num_threads=2)
        pred=pred+initial[:,:,1].reshape(-1)/SCALE[1]
        np.testing.assert_allclose(pred,stored_future[si*92565:si*92565+30,1],rtol=2e-6,atol=1e-6)
    print('Preflight passed: shapes, site-age order, source hashes, frozen historical and both future scenario replays.',flush=True)
    return data,pointer


def train(data,pointer):
    available=available_ram()
    if available < 4*1024**3:
        raise RuntimeError(f'Only {available/1024**3:.2f} GiB RAM available; full training requires at least 4 GiB free.')
    if OUT.exists():
        raise FileExistsError(f'Experiment path already exists: {OUT}')
    OUT.mkdir(parents=True)
    start=time.perf_counter()
    params=dict(objective='regression_l2',metric='l2',learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,
        bagging_freq=1,lambda_l2=1.,num_threads=4,verbosity=-1,deterministic=True,
        force_col_wise=True,seed=20261026)
    write(OUT/'protocol.json',dict(training_sites=52814,training_trajectories=792210,
        age_count=15,validation_sites=338,holdout_sites=1000,site_disjoint=True,
        target='normalized year40 AGB minus normalized initial AGB',
        feature_change='original 446 plus 3 year-zero age/reference features',
        features_are_from_initial_state_only=True,baseline='frozen same-seed profile LightGBM',
        no_stage1_predicted_height=True,params=params,max_rounds=1500,patience=100,
        retry_of='EcoPhysNet安全特征AGB全量_20261114: LightGBM save to Unicode path failed',
        checkpoint_interval_rounds=300,memory_before_training_gib=available/1024**3,future_hidden_labels_used=False,
        automatic_submission=False,P8_sha256=pointer['CSV_sha256'],source_sha256=sha(__file__)))
    tr,va=data['train'],data['val']
    seq=Rows(tr['base'],tr['profile'],tr['extra'])
    vx=Rows(va['base'],va['profile'],va['extra'])[:]
    y=np.asarray(tr['target'][:,1],dtype=np.float64)-np.asarray(tr['base'][:,409],dtype=np.float64)/SCALE[1]
    vy=np.asarray(va['target'][:,1],dtype=np.float64)-np.asarray(va['base'][:,409],dtype=np.float64)/SCALE[1]
    train_set=lgb.Dataset(seq,label=y,params=params)
    validation=lgb.Dataset(vx,label=vy,reference=train_set,params=params)
    last=[time.perf_counter()]
    def progress(env):
        now=time.perf_counter()
        if (env.iteration+1)%300==0:
            save_model_text(OUT/'checkpoint.txt',env.model,env.iteration+1)
            write(OUT/'checkpoint.json',dict(iteration=env.iteration+1,
                model_sha256=sha(OUT/'checkpoint.txt'),elapsed_seconds=now-start))
            print({'stage':'checkpoint','iteration':env.iteration+1},flush=True)
        if env.iteration==0 or now-last[0]>30:
            record=dict(stage='training',iteration=env.iteration+1,
                validation_residual_MSE=float(env.evaluation_result_list[0][2]),
                elapsed_seconds=now-start,training_sites=52814)
            write(OUT/'progress.json',record)
            print(record,flush=True)
            last[0]=now
    progress.order=20
    model=lgb.train(params,train_set,num_boost_round=1500,valid_sets=[validation],
                    callbacks=[lgb.early_stopping(100,verbose=False),progress])
    save_model_text(OUT/'model.txt',model,model.best_iteration)
    reload=lgb.Booster(model_str=(OUT/'model.txt').read_text(encoding='utf-8'))
    np.testing.assert_array_equal(model.predict(vx[:32],num_threads=4),reload.predict(vx[:32],num_threads=4))
    history={}
    for split in ('val','holdout'):
        d=data[split];r=Rows(d['base'],d['profile'],d['extra'])
        p=np.empty(len(r),dtype=np.float32)
        for i in range(0,len(r),4096):
            j=min(i+4096,len(r)); pred=reload.predict(r[i:j],num_threads=4)
            p[i:j]=np.maximum(pred+np.asarray(d['base'][i:j,409],dtype=np.float64)/SCALE[1],0)
        np.save(OUT/f'{split}_AGB_scaled.npy',p,allow_pickle=False)
        old=np.maximum(np.asarray(mmap(FROZEN/f'profile_{split}_endpoint.npy')[:,1],dtype=np.float64),0)
        base=np.maximum(np.asarray(mmap(REPLAY/f'{split}_raw_history_LB3.npy')[:,1],dtype=np.float64),0)
        truth=np.asarray(d['target'][:,1],dtype=np.float64)
        mse=lambda z:float(np.mean((z-truth)**2))
        history[split]=dict(frozen_tree_AGB_MSE=mse(old),new_AGB_MSE=mse(p),
            LB3_AGB_MSE=mse(base),LB3_plus_10pct_tree_delta_MSE=mse(np.maximum(base+.1*(p-old),0)),
            LB3_plus_25pct_tree_delta_MSE=mse(np.maximum(base+.25*(p-old),0)))
    write(OUT/'progress.json',dict(stage='historical_checks_complete',history=history,
                                   elapsed_seconds=time.perf_counter()-start))
    print('Historical comparisons:',history,flush=True)
    cfg=json.loads((PROJECT/'configs/profile_full.json').read_text(encoding='utf-8'))
    future_extra=mmap(EXTRA/'future_features.npy')
    future_state=mmap(ROOT/'outputs/P0040_T5_full_20261102/derived/future_state.npy')
    dest=np.lib.format.open_memmap(OUT/'future_AGB_scaled.npy',mode='w+',dtype='float32',shape=(185130,))
    for scenario,first,base,profile,initial in future_tree_blocks(cfg,size=64):
        n=len(profile); first_site=first//15
        assert first%15==0 and initial.shape==(n,15,7)
        expected=np.asarray(future_state[first_site:first_site+n],dtype=np.float64)
        np.testing.assert_allclose(initial[:,:,:2]/SCALE,expected,rtol=2e-6,atol=2e-6)
        extra=np.asarray(future_extra[first_site:first_site+n])
        if first in (0,92565):
            np.testing.assert_allclose(feature_block(initial[:,:,:2]),extra,rtol=2e-5,atol=2e-5)
        pred=reload.predict(Rows(base,profile,extra)[:],num_threads=4)
        dest[first:first+n*15]=np.maximum(pred+initial[:,:,1].reshape(-1)/SCALE[1],0)
    dest.flush()
    assert np.isfinite(dest).all() and (dest>=0).all()
    best=sha(pointer['CSV_path'])==pointer['CSV_sha256']
    assert best
    result=dict(complete=True,best_iteration=reload.current_iteration(),model_sha256=sha(OUT/'model.txt'),
        history=history,future_rows=len(dest),future_prediction_sha256=sha(OUT/'future_AGB_scaled.npy'),
        P8_unchanged=best,public_score=None,automatic_submission=False,
        candidate_created=False,elapsed_seconds=time.perf_counter()-start)
    write(OUT/'results.json',result)
    write(OUT/'progress.json',dict(stage='complete',elapsed_seconds=result['elapsed_seconds']))
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true',help='start full 52,814-site CPU training')
    args=parser.parse_args()
    data,pointer=preflight()
    if args.train:
        train(data,pointer)
    else:
        print('Preflight only. Full training has NOT started.',flush=True)


if __name__=='__main__':
    main()
