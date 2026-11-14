"""Continue the saved full-site AGB experiment to at most 3,000 trees.

Uses the original site split, 449 features, label and parameters. Compares with
the already frozen 3,000-tree baseline. No uploads or original-data changes.
"""
from pathlib import Path
from datetime import datetime
import json
import time

import lightgbm as lgb
import numpy as np

import train_ecophysnet_safe_agb_20261114 as base

ROOT=base.ROOT
INITIAL=base.OUT
CONTROL=ROOT/'outputs/P0040_EXT_profile_full_20261108'
OUT=ROOT/'outputs/EcoPhysNet安全特征AGB续训3000_20261114'


def main():
    data,pointer=base.preflight()
    ram=base.available_ram()
    if ram < 4*1024**3:
        raise RuntimeError(f'Only {ram/1024**3:.2f} GiB RAM available; need at least 4 GiB.')
    if OUT.exists():raise FileExistsError(OUT)
    source=json.loads((INITIAL/'results.json').read_text(encoding='utf-8'))
    protocol=json.loads((INITIAL/'protocol.json').read_text(encoding='utf-8'))
    control=json.loads((CONTROL/'results.json').read_text(encoding='utf-8'))
    assert source['complete'] and base.sha(INITIAL/'model.txt')==source['model_sha256']
    assert control['complete'] and base.sha(CONTROL/'profile_agb.txt')==control['targets']['agb']['model_sha256']
    initial=lgb.Booster(model_str=(INITIAL/'model.txt').read_text(encoding='utf-8'))
    assert initial.num_trees()==source['best_iteration']==1494
    OUT.mkdir(parents=True)
    start=time.perf_counter()
    params=protocol['params']
    tr,va=data['train'],data['val']
    seq=base.Rows(tr['base'],tr['profile'],tr['extra'])
    vx=base.Rows(va['base'],va['profile'],va['extra'])[:]
    vy=np.asarray(va['target'][:,1],dtype=np.float64)-np.asarray(va['base'][:,409],dtype=np.float64)/base.SCALE[1]
    y=np.asarray(tr['target'][:,1],dtype=np.float64)-np.asarray(tr['base'][:,409],dtype=np.float64)/base.SCALE[1]
    replay=np.maximum(initial.predict(vx,num_threads=4)+np.asarray(va['base'][:,409])/base.SCALE[1],0.)
    np.testing.assert_allclose(replay,base.mmap(INITIAL/'val_AGB_scaled.npy'),atol=5e-7,rtol=2e-6)
    base.write(OUT/'protocol.json',dict(created_at=datetime.now().astimezone().isoformat(timespec='seconds'),
        training_sites=52814,training_trajectories=792210,age_count=15,
        previous_model_sha256=source['model_sha256'],previous_trees=initial.num_trees(),
        maximum_total_trees=3000,early_stopping_patience=100,params=params,
        same_inputs_labels_and_split=True,control_model_sha256=control['targets']['agb']['model_sha256'],
        future_hidden_labels_used=False,automatic_submission=False,P8_sha256=pointer['CSV_sha256'],
        source_sha256=base.sha(__file__)))
    train_set=lgb.Dataset(seq,label=y,params=params)
    valid_set=lgb.Dataset(vx,label=vy,reference=train_set,params=params)
    last=[time.perf_counter()]
    def progress(env):
        now=time.perf_counter()
        if (env.iteration+1)%300==0:
            base.save_model_text(OUT/'checkpoint.txt',env.model,env.iteration+1)
            base.write(OUT/'checkpoint.json',dict(iteration=env.iteration+1,
                sha256=base.sha(OUT/'checkpoint.txt'),elapsed_seconds=now-start))
            print({'stage':'checkpoint','iteration':env.iteration+1},flush=True)
        if env.iteration==1494 or now-last[0]>=30:
            v=dict(stage='training',total_trees=env.iteration+1,
                validation_residual_MSE=float(env.evaluation_result_list[0][2]),
                elapsed_seconds=now-start)
            base.write(OUT/'progress.json',v);print(v,flush=True);last[0]=now
    progress.order=20
    m=lgb.train(params,train_set,num_boost_round=3000-initial.num_trees(),
                valid_sets=[valid_set],init_model=initial,
                callbacks=[lgb.early_stopping(100,verbose=False),progress])
    base.save_model_text(OUT/'model.txt',m,m.best_iteration)
    model=lgb.Booster(model_str=(OUT/'model.txt').read_text(encoding='utf-8'))
    np.testing.assert_array_equal(m.predict(vx[:32],num_threads=4),model.predict(vx[:32],num_threads=4))
    assert 1494 < model.num_trees() <= 3000
    history={}
    for split in ('val','holdout'):
        d=data[split];rows=base.Rows(d['base'],d['profile'],d['extra']);n=len(rows)
        pred=np.empty(n,dtype=np.float32)
        for startrow in range(0,n,4096):
            end=min(startrow+4096,n)
            pred[startrow:end]=np.maximum(model.predict(rows[startrow:end],num_threads=4)
                +np.asarray(d['base'][startrow:end,409],dtype=np.float64)/base.SCALE[1],0)
        np.save(OUT/f'{split}_AGB_scaled.npy',pred,allow_pickle=False)
        old=np.maximum(np.asarray(base.mmap(CONTROL/f'{split}_scaled.npy')[:,1],dtype=np.float64),0)
        prior=np.asarray(base.mmap(INITIAL/f'{split}_AGB_scaled.npy'),dtype=np.float64)
        ensemble=np.maximum(np.asarray(base.mmap(base.REPLAY/f'{split}_raw_history_LB3.npy')[:,1],dtype=np.float64),0)
        truth=np.asarray(d['target'][:,1],dtype=np.float64)
        mse=lambda z:float(np.mean((z-truth)**2))
        history[split]=dict(frozen3000_AGB_MSE=mse(old),previous1494_AGB_MSE=mse(prior),
            new_AGB_MSE=mse(pred),LB3_AGB_MSE=mse(ensemble),
            LB3_plus_10pct_delta_MSE=mse(np.maximum(ensemble+.1*(pred-old),0)),
            LB3_plus_25pct_delta_MSE=mse(np.maximum(ensemble+.25*(pred-old),0)))
    base.write(OUT/'progress.json',dict(stage='historical_checks_complete',history=history,
                                       elapsed_seconds=time.perf_counter()-start))
    print('Historical comparisons:',history,flush=True)
    cfg=json.loads((base.PROJECT/'configs/profile_full.json').read_text(encoding='utf-8'))
    features=base.mmap(base.EXTRA/'future_features.npy')
    states=base.mmap(ROOT/'outputs/P0040_T5_full_20261102/derived/future_state.npy')
    dest=np.lib.format.open_memmap(OUT/'future_AGB_scaled.npy',mode='w+',dtype='float32',shape=(185130,))
    for scenario,first,x,profile,initial_state in base.future_tree_blocks(cfg,size=64):
        n=len(profile);firstsite=first//15
        np.testing.assert_allclose(initial_state[:,:,:2]/base.SCALE,states[firstsite:firstsite+n],rtol=2e-6,atol=2e-6)
        extra=np.asarray(features[firstsite:firstsite+n])
        if first in (0,92565):
            np.testing.assert_allclose(base.feature_block(initial_state[:,:,:2]),extra,rtol=2e-5,atol=2e-5)
        prediction=model.predict(base.Rows(x,profile,extra)[:],num_threads=4)
        dest[first:first+n*15]=np.maximum(prediction+initial_state[:,:,1].reshape(-1)/base.SCALE[1],0)
    dest.flush()
    assert np.isfinite(dest).all() and (dest>=0).all() and base.sha(pointer['CSV_path'])==pointer['CSV_sha256']
    gain=model.feature_importance(importance_type='gain');splits=model.feature_importance(importance_type='split')
    result=dict(complete=True,total_trees=model.num_trees(),previous_trees=1494,
        model_sha256=base.sha(OUT/'model.txt'),control3000_model_sha256=control['targets']['agb']['model_sha256'],
        history=history,future_rows=len(dest),future_prediction_sha256=base.sha(OUT/'future_AGB_scaled.npy'),
        extra_feature_gain_fraction=(gain[446:449]/gain.sum()).tolist(),extra_feature_splits=splits[446:449].tolist(),
        P8_unchanged=True,public_score=None,automatic_submission=False,candidate_created=False,
        elapsed_seconds=time.perf_counter()-start)
    base.write(OUT/'results.json',result)
    base.write(OUT/'progress.json',dict(stage='complete',elapsed_seconds=result['elapsed_seconds']))
    print(result,flush=True)


if __name__=='__main__':main()
