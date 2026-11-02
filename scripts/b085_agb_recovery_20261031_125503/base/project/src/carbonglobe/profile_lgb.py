"""Paired full-data LightGBM change predictors with bounded Sequence reads."""
from __future__ import annotations
import gc
from pathlib import Path
import time
import numpy as np
import lightgbm as lgb
from .core import AGES, SCALE, now, sha256
from .profile_data import (ARMS, status, endpoint, tree_features, future_tree_blocks,
                           distribution, source_preserved, read_json, write_json, replace_retry)


class ContextSequence(lgb.Sequence):
    batch_size = 4096
    def __init__(self, base, profiles, arm):
        self.base, self.profiles, self.arm = base, profiles, arm
        self.largest_read = 0
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        if isinstance(index,slice):
            index = np.arange(*index.indices(len(self)))
        a = tree_features(self.base,self.profiles,index,self.arm)
        if a.ndim == 2:
            self.largest_read = max(self.largest_read,len(a))
        return a


def run(cfg,suite,seed=None):
    suite, cache = Path(suite), Path(cfg['cache'])
    seed = cfg['seed'] if seed is None else seed
    root = suite/('lgb_seed'+str(seed))
    root.mkdir(exist_ok=True)
    if (root/'metrics.json').exists():
        return read_json(root/'metrics.json')
    started = time.perf_counter()
    params = dict(objective='regression_l2',metric='l2',learning_rate=.05,
        num_leaves=63,min_data_in_leaf=50,max_bin=127,feature_fraction=1.,
        bagging_fraction=.9,bagging_freq=1,lambda_l2=1.,num_threads=cfg['lgb_threads'],
        verbosity=-1,deterministic=True,force_col_wise=True,seed=seed)
    data = {s:{'x':np.load(cache/(s+'_features.npy'),mmap_mode='r'),
               'y':np.load(cache/(s+'_target.npy'),mmap_mode='r'),
               'profile':np.load(suite/(s+'_profile.npy'),mmap_mode='r')}
            for s in ['train','val','holdout']}
    results, models = {}, {}
    for arm in ARMS:
        predictions = {s:np.empty_like(data[s]['y']) for s in ['val','holdout']}
        models[arm], iterations = [], {}
        for j,target in enumerate(['height','agb']):
            saved = root/(arm+'_'+target+'.txt')
            sequence = ContextSequence(data['train']['x'],data['train']['profile'],arm)
            if not saved.exists():
                train_base = np.asarray(data['train']['x'][:,408+j],dtype='float64')/SCALE[j]
                val_base = np.asarray(data['val']['x'][:,408+j],dtype='float64')/SCALE[j]
                label = np.asarray(data['train']['y'][:,j],dtype='float64')-train_base
                vx = tree_features(data['val']['x'],data['val']['profile'],np.arange(5070),arm)
                training = lgb.Dataset(sequence,label=label,params=params)
                validation = lgb.Dataset(vx,label=np.asarray(data['val']['y'][:,j])-val_base,
                                         reference=training,params=params)
                last = [time.perf_counter()]
                def callback(env):
                    if time.perf_counter()-last[0]>=25 or env.iteration==0:
                        status(suite,'lgb','training',seed=seed,arm=arm,target=target,
                               iteration=env.iteration+1,validation_delta_mse=float(env.evaluation_result_list[0][2]),
                               train_sites=52814,train_rows=792210)
                        last[0] = time.perf_counter()
                callback.order = 20
                booster = lgb.train(params,training,num_boost_round=cfg['lgb_rounds'],
                    valid_sets=[validation],callbacks=[lgb.early_stopping(cfg['lgb_patience'],verbose=False),callback])
                temporary = saved.with_suffix('.txt.tmp')
                booster.save_model(str(temporary),num_iteration=booster.best_iteration)
                replace_retry(temporary,saved)
                del training,validation,label,vx,booster
                gc.collect()
            booster = lgb.Booster(model_file=str(saved))
            models[arm].append(booster)
            iterations[target] = booster.current_iteration()
            for split in ['val','holdout']:
                d=data[split]
                for start in range(0,len(d['x']),4096):
                    rows=np.arange(start,min(start+4096,len(d['x'])))
                    feature=tree_features(d['x'],d['profile'],rows,arm)
                    base=np.asarray(d['x'][rows,408+j],dtype='float64')/SCALE[j]
                    values=booster.predict(feature,num_threads=cfg['lgb_threads'])+base
                    predictions[split][rows,j]=values
                np.save(root/(arm+'_'+split+'_endpoint.npy'),predictions[split],allow_pickle=False)
        results[arm]={'validation':endpoint(predictions['val'],data['val']['y'],np.tile(AGES,338)),
            'historical_check':endpoint(predictions['holdout'],data['holdout']['y'],np.tile(AGES,1000)),
            'best_iterations':iterations,'model_sha256':{t:sha256(root/(arm+'_'+t+'.txt')) for t in ['height','agb']}}
    future = {arm:np.lib.format.open_memmap(root/(arm+'_future_raw_scaled.npy'),mode='w+',dtype='float32',shape=(185130,2)) for arm in ARMS}
    status(suite,'lgb','future_prediction',seed=seed)
    last=time.perf_counter()
    for scenario,first,base,prof,initial in future_tree_blocks(cfg):
        rows=np.arange(len(base))
        initial_scaled=initial[:,:,:2].reshape(-1,2)/SCALE
        for arm in ARMS:
            features=tree_features(base,prof,rows,arm)
            p=initial_scaled+np.stack([m.predict(features,num_threads=cfg['lgb_threads']) for m in models[arm]],1)
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite future tree output')
            future[arm][first:first+len(p)]=p
        if time.perf_counter()-last>=25:
            status(suite,'lgb','future_prediction',seed=seed,scenario=scenario,rows_written=first+len(base))
            last=time.perf_counter()
    for arm,p in future.items():
        p.flush()
        results[arm]['future']={s:distribution(p[i*92565:(i+1)*92565]) for i,s in enumerate(['ssp126','ssp585'])}
        # Independent reload verification on real bounded historical inputs.
        feature=tree_features(data['val']['x'],data['val']['profile'],np.arange(240),arm)
        reloaded=np.stack([lgb.Booster(model_file=str(root/(arm+'_'+t+'.txt'))).predict(feature,num_threads=cfg['lgb_threads']) for t in ['height','agb']],1)
        reloaded+=np.asarray(data['val']['x'][:240,408:410],dtype='float64')/SCALE
        np.testing.assert_allclose(reloaded,np.load(root/(arm+'_val_endpoint.npy'),mmap_mode='r')[:240],rtol=2e-6,atol=1e-6)
        results[arm]['reload_verified']=True
    result={'finished_at':now(),'seed':seed,'results':results,'seconds':time.perf_counter()-started,
        'scope':'52814 sites, 792210 trajectories, both arms and both targets',
        'label':'scaled year40 minus scaled known initial value',
        'params':params,'source_preservation':source_preserved(cfg,suite),'uploaded':False}
    write_json(root/'metrics.json',result)
    status(suite,'lgb','complete',seed=seed,results={a:results[a]['validation']['nonnegative']['score'] for a in ARMS})
    return result
