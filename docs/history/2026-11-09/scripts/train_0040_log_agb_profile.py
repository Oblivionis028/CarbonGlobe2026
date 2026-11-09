"""Full-site nonnegative AGB endpoint model with log1p target.

Reads frozen CG/K sources, writes model and diagnostics only to this workspace.
"""
import gc
import os
import sys
import time
import traceback
from datetime import datetime

import lightgbm as lgb
import numpy as np

from carbonglobe_feedback import ROOT, PROJECT, read, write, sha

sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from carbonglobe.profile_data import tree_features, future_tree_blocks
from carbonglobe.profile_lgb import ContextSequence

OUT=ROOT/'outputs/P0040_log_AGB_profile_full_20261109'
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
ARCH=PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive'
START=time.perf_counter()


def status(stage,**extra):
    v=dict(stage=stage,at=datetime.now().astimezone().isoformat(timespec='seconds'),
           elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**extra)
    write(OUT/'progress.json',v)
    print(v,flush=True)


def mse(p,y):return float(np.mean((p-y)**2))


def data(split,sites):
    base=np.load(CACHE/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
    profile=np.load(ARCH/f'{split}_profile.npy',mmap_mode='r',allow_pickle=False)
    target=np.load(CACHE/f'{split}_target.npy',mmap_mode='r',allow_pickle=False)
    assert base.shape==(sites*15,416) and profile.shape==(sites,30) and target.shape==(sites*15,2)
    assert not any(a.flags.writeable for a in (base,profile,target))
    return dict(base=base,profile=profile,target=target)


def predict(model,d):
    p=np.empty(len(d['base']),dtype='float64')
    for first in range(0,len(p),4096):
        last=min(first+4096,len(p))
        x=tree_features(d['base'],d['profile'],np.arange(first,last),'profile')
        p[first:last]=np.expm1(model.predict(x,num_threads=4))
    return np.maximum(p,0)


def main():
    OUT.mkdir(exist_ok=False)
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    d={s:data(s,n) for s,n in [('train',52814),('val',338),('holdout',1000)]}
    protocol=dict(training_sites=52814,training_rows=792210,ages=15,features=446,
                  train_target='log1p(year40_AGB/3.39567), not delta',
                  validation_unit='whole site',future_labels_used=False,
                  actual_public_score=None,automatic_submission=False,
                  best_P8_sha256=best['CSV_sha256'],source_sha256=sha(__file__))
    write(OUT/'protocol.json',protocol)
    state_path=ROOT/'outputs/24小时冲刺_当前任务.json'
    state=read(state_path);state.update(training_active=True,active_training=str(OUT),
                                        training_pid=os.getpid(),log_AGB_profile_status='training')
    write(state_path,state)
    tr,va=d['train'],d['val']
    sequence=ContextSequence(tr['base'],tr['profile'],'profile')
    y=np.log1p(np.asarray(tr['target'][:,1],dtype='float32'))
    vx=tree_features(va['base'],va['profile'],np.arange(len(va['base'])),'profile')
    vy=np.log1p(np.asarray(va['target'][:,1],dtype='float32'))
    params=dict(objective='regression_l2',metric='l2',learning_rate=.05,
                num_leaves=63,min_data_in_leaf=50,max_bin=127,feature_fraction=1.,
                bagging_fraction=.9,bagging_freq=1,lambda_l2=1.,num_threads=4,
                verbosity=-1,deterministic=True,force_col_wise=True,seed=20261109)
    write(OUT/'parameters.json',params)
    trainset=lgb.Dataset(sequence,label=y,params=params)
    validset=lgb.Dataset(vx,label=vy,reference=trainset,params=params)
    last=[time.perf_counter()]
    def heartbeat(env):
        if time.perf_counter()-last[0]>25 or env.iteration==0:
            status('training_round',iteration=env.iteration+1,
                   val_logMSE=float(env.evaluation_result_list[0][2]))
            last[0]=time.perf_counter()
    heartbeat.order=20
    status('training',rows=len(y),max_rounds=2200)
    model=lgb.train(params,trainset,num_boost_round=2200,valid_sets=[validset],
                    callbacks=[lgb.early_stopping(130,verbose=False),heartbeat])
    model.save_model(str(OUT/'model.txt'),num_iteration=model.best_iteration)
    loaded=lgb.Booster(model_file=str(OUT/'model.txt'))
    np.testing.assert_array_equal(model.predict(vx[:16]),loaded.predict(vx[:16]))
    del sequence,y,vx,vy,trainset,validset,model
    gc.collect()
    report=dict(complete=False,model_sha256=sha(OUT/'model.txt'),
                best_iteration=loaded.current_iteration(),public_score=None,
                automatic_submission=False)
    for split in ('val','holdout'):
        p=predict(loaded,d[split]);t=np.asarray(d[split]['target'][:,1],dtype='float64')
        old=np.maximum(np.load(ARCH/f'lgb_seed20261026/profile_{split}_endpoint.npy',mmap_mode='r')[:,1],0)
        np.save(OUT/f'{split}_AGB_scaled.npy',p,allow_pickle=False)
        report[split]=dict(new_AGB_MSE=mse(p,t),old_profile_AGB_MSE=mse(old,t),
                           new_zero_rows=int((p==0).sum()),old_zero_rows=int((old==0).sum()))
        status('evaluated',split=split,**report[split])
    cfg=read(PROJECT/'configs/profile_full.json')
    future=np.empty(185130,dtype='float64')
    for scenario,first,base,profile,initial in future_tree_blocks(cfg):
        x=tree_features(base,profile,np.arange(len(base)),'profile')
        future[first:first+len(base)]=np.maximum(np.expm1(loaded.predict(x,num_threads=4)),0)
        status('future_block',scenario=scenario,first=first)
    assert np.isfinite(future).all() and future.min()>=0
    np.save(OUT/'future_AGB_scaled.npy',future,allow_pickle=False)
    assert sha(best['CSV_path'])==best['CSV_sha256']
    report.update(complete=True,future_zero_rows=int((future==0).sum()),
                  P8_preserved=True,seconds=time.perf_counter()-START)
    write(OUT/'results.json',report)
    state=read(state_path);state.update(training_active=False,active_training=None,
                                       training_pid=None,log_AGB_profile_status='complete_needs_review',
                                       log_AGB_profile_output=str(OUT))
    write(state_path,state)
    status('complete',results=report)


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            status('failed')
            p=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(p)
            state.update(training_active=False,active_training=None,training_pid=None,
                         log_AGB_profile_status='failed')
            write(p,state)
        raise
