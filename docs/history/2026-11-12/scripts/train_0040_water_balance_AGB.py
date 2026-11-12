"""Full-site AGB ablation using monthly water-availability proxies."""

from datetime import datetime
import os
import shutil
import sys
import time

import lightgbm as lgb
import numpy as np

from carbonglobe_feedback import AGES, PROJECT, ROOT, read, sha, write
from train_0040_reference_weather import CACHE, OLD, PROFILE, RAW, SPLITS, TASK

sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from carbonglobe.data import climate_summary, zip_memmap
from carbonglobe.profile_data import age_profile, restore_future, tree_features


OUT = ROOT/'outputs/P0040_water_balance_AGB_full_20261112'
REFERENCE = ROOT/'outputs/P0040_reference_forcing_full_20261112/results.json'
RAIN = ROOT/'outputs/P0040_precipitation_inverse_20261112'
REPLAY = ROOT/'outputs/LB3_historical_replay_20261102'
SCALE = 3.39567
MONTH_DAYS = np.array([31,28.25,31,30,31,30,31,31,30,31,30,31])
START = time.perf_counter()
FEATURE_NAMES = ['annual_rain_mean','annual_rain_sd','warm_month_rain_mean','warm_month_low_rain_fraction',
                 'radiation_temperature_demand_mean','rain_over_demand','rain_demand_correlation','warm_month_fraction']
for capacity_label in ('75mm','225mm','soil_proxy'):
    FEATURE_NAMES += [f'{capacity_label}_decade{i}_{name}' for i in range(1,5)
                      for name in ('unmet_demand_fraction','demand_weighted_storage')]
    FEATURE_NAMES += [f'{capacity_label}_{name}' for name in ('annual_unmet_p90','annual_unmet_sd','longest_deficit_months')]


def status(stage, **fields):
    item = dict(stage=stage,at=datetime.now().astimezone().isoformat(timespec='seconds'),
                elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**fields)
    write(OUT/'progress.json',item)
    print(item,flush=True)


def task_status(stage, active):
    task = read(TASK)
    task.update(water_balance_AGB_status=stage,water_balance_AGB_output=str(OUT),training_active=active,
                active_training=str(OUT) if active else None,training_pid=os.getpid() if active else None,
                updated_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    write(TASK,task)


def ratio(numerator,denominator):
    return np.divide(numerator,denominator,out=np.zeros_like(numerator,dtype=np.float64),where=denominator>1e-10)


def bucket(rain,demand,capacity):
    n,years,_ = rain.shape
    p,d = rain.reshape(n,-1),demand.reshape(n,-1)
    unmet = np.empty((n,p.shape[1],capacity.shape[1]),dtype=np.float64)
    storage_fraction = np.empty_like(unmet)
    stored = capacity*.5
    run = np.zeros(capacity.shape,dtype=np.int32)
    longest = np.zeros_like(run)
    for step in range(-24,p.shape[1]):
        month = step if step>=0 else step%12
        available = stored+p[:,month,None]
        shortfall = np.maximum(d[:,month,None]-available,0.)
        stored = np.minimum(np.maximum(available-d[:,month,None],0.),capacity)
        if step>=0:
            unmet[:,step] = shortfall
            storage_fraction[:,step] = stored/capacity
            run = np.where((shortfall>5.)&(d[:,month,None]>10.),run+1,0)
            longest = np.maximum(longest,run)
    return unmet.reshape(n,years,12,-1),storage_fraction.reshape(n,years,12,-1),longest


def extra_features(temperature,rain,solar,soil):
    temperature = np.asarray(temperature,dtype=np.float64)
    rain = np.maximum(np.asarray(rain,dtype=np.float64),0.)
    solar = np.maximum(np.asarray(solar,dtype=np.float64),0.)
    assert temperature.shape==rain.shape==solar.shape and temperature.shape[1:]==(40,12)
    # Half of incident shortwave is an illustrative energy share for this
    # proxy. The temperature multiplier suppresses demand in cold months.
    demand = .5*solar*MONTH_DAYS*86400./2.45e6*np.clip((temperature-268.15)/25.,0.,1.4)
    warm = temperature>283.15
    annual = rain.sum(2)
    p_center = rain-rain.mean((1,2),keepdims=True)
    d_center = demand-demand.mean((1,2),keepdims=True)
    correlation = ratio((p_center*d_center).mean((1,2)),rain.std((1,2))*demand.std((1,2)))
    values = [annual.mean(1),annual.std(1),ratio((rain*warm).sum((1,2)),warm.sum((1,2))),
              ratio(((rain<30.)&warm).sum((1,2)),warm.sum((1,2))),demand.mean((1,2)),
              ratio(rain.sum((1,2)),demand.sum((1,2))),correlation,warm.mean((1,2))]
    soil_capacity = np.clip((soil[:,1]-soil[:,2])*np.clip(soil[:,6],0.,1200.),20.,350.)
    capacity = np.column_stack([np.full(len(rain),75.),np.full(len(rain),225.),soil_capacity])
    unmet,storage,longest = bucket(rain,demand,capacity)
    for j in range(capacity.shape[1]):
        for decade in range(4):
            window = slice(10*decade,10*(decade+1))
            d = demand[:,window]
            values += [ratio(unmet[:,window,:,j].sum((1,2)),d.sum((1,2))),
                       ratio((storage[:,window,:,j]*d).sum((1,2)),d.sum((1,2)))]
        annual_unmet = ratio(unmet[...,j].sum(2),demand.sum(2))
        values += [np.quantile(annual_unmet,.9,axis=1),annual_unmet.std(1),longest[:,j]]
    output = np.column_stack(values).astype(np.float32)
    assert output.shape==(len(rain),len(FEATURE_NAMES)) and np.isfinite(output).all()
    return output


def native_features(x):
    return extra_features(x[...,0],x[...,1],x[...,35:129:4].mean(axis=-1,dtype=np.float64),x[:,0,0,129:136])


class Rows(lgb.Sequence):
    batch_size = 4096

    def __init__(self,base,profile,extras):
        self.base,self.profile,self.extras = base,profile,extras

    def __len__(self):
        return len(self.base)

    def __getitem__(self,index):
        if isinstance(index,slice):
            index = np.arange(*index.indices(len(self)))
        arr = np.asarray(index,dtype=np.int64)
        ids = np.atleast_1d(arr)
        features = np.column_stack([tree_features(self.base,self.profile,ids,'profile'),self.extras[ids//15]])
        return features[0] if arr.ndim==0 else features


def prepare(source,split,count):
    ids = np.load(CACHE/f'{split}_ids.npy',mmap_mode='r',allow_pickle=False)
    base = np.load(CACHE/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
    profile = np.load(PROFILE/f'{split}_profile.npy',mmap_mode='r',allow_pickle=False)
    truth = np.load(CACHE/f'{split}_target.npy',mmap_mode='r',allow_pickle=False)[:,1]
    assert ids.shape==(count,) and base.shape==(count*15,416) and profile.shape==(count,30)
    assert not any(a.flags.writeable for a in (ids,base,profile,truth))
    extras = np.empty((count,len(FEATURE_NAMES)),dtype=np.float32)
    order = np.argsort(ids)
    for first in range(0,count,96):
        rows = order[first:first+96]
        extras[rows] = native_features(source[ids[rows]])
        if split=='train' and first%12288==0:
            status('preparing',sites_done=first+len(rows),sites_total=count)
    return dict(ids=ids,base=base,profile=profile,truth=truth,extras=extras)


def score(prediction,truth,mask):
    squared = (np.asarray(prediction,dtype=np.float64)-truth)**2
    return float(squared[mask].mean())


def historical(model,old,datasets,matched):
    result = {}
    for split in ('val','holdout'):
        d = datasets[split]
        x = Rows(d['base'],d['profile'],d['extras'])[:]
        y0 = np.asarray(d['base'][:,409],dtype=np.float64)/SCALE
        raw_old = y0+old.predict(x[:,:446],num_threads=4)
        archived = np.load(OLD/f'profile_{split}_endpoint.npy',mmap_mode='r',allow_pickle=False)[:,1]
        np.testing.assert_allclose(raw_old,archived,rtol=0.,atol=2e-6)
        baseline = np.maximum(raw_old,0.)
        new = np.maximum(y0+model.predict(x,num_threads=4),0.)
        np.save(OUT/f'{split}_AGB_scaled.npy',new,allow_pickle=False)
        lb3 = np.maximum(np.load(REPLAY/f'{split}_raw_history_LB3.npy',mmap_mode='r',allow_pickle=False).reshape(-1,2)[:,1],0.)
        result[split] = {}
        for label,sites in [('all',np.ones(len(d['ids']),bool)),('K_matched',np.isin(d['ids'],matched))]:
            rows = np.repeat(sites,15)
            y = d['truth']
            delta = ((new-y)**2-(baseline-y)**2).reshape(-1,15).mean(1)[sites]
            rng = np.random.default_rng(20261112)
            draws = rng.integers(0,len(delta),size=(3000,len(delta)))
            result[split][label] = dict(sites=int(sites.sum()),original_AGB_MSE=score(baseline,y,rows),
                new_AGB_MSE=score(new,y,rows),delta_site_bootstrap_95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                LB3_AGB_MSE=score(lb3,y,rows),LB3_plus_25_percent_new_tree_delta=score(np.maximum(lb3+.25*(new-baseline),0.),y,rows))
        status('historical_checked',split=split,groups=result[split])
    return result


def future(model,best):
    rain = read(RAIN/'results.json')
    assert rain['P8_sha256']==best['CSV_sha256']
    solar = read(REFERENCE)['scenarios']
    solar_scale = read(ROOT/'outputs/P0040_reference_weather_full_20261112/results.json')['solar_shared_factor']
    static = read(ROOT/'outputs/P0040_static_input_inverse_20261108/results.json')
    static_a,static_b = (np.array(static[k]) for k in ('coefficients_a','coefficients_b'))
    slope_options = {'scale085':.85,'scale087':.87,'scale089':.89}
    output = {key:np.empty(185130,dtype=np.float64) for key in slope_options}
    for si,scenario in enumerate(('ssp126','ssp585')):
        path = PROJECT/'data/competition/public'/f'test_{scenario}.npz'
        x,y0 = zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
        s = solar[scenario]
        hour_a = np.array(s['solar_hour_relative_scales'])*solar_scale
        hour_b = np.array(s['solar_zero_offsets'])
        for first in range(0,6171,96):
            end = min(first+96,6171)
            raw = x[first:end]
            initial = restore_future(y0[first:end])
            profile = age_profile(initial)
            summary = climate_summary(raw)
            radiation = ((raw[...,35:129:4]-hour_b)/hour_a).mean(-1)
            soil = (raw[:,0,0,129:136]-static_b)/static_a
            base = np.empty((len(raw),15,416),dtype=np.float32)
            base[:,:,:408] = summary[:,None]
            base[:,:,408:415] = initial
            base[:,:,415] = np.log1p(AGES)[None]
            start = np.asarray(initial[:,:,1],dtype=np.float64).reshape(-1)/SCALE
            for name,scale in slope_options.items():
                base[:,:,1] = ((summary[:,1]-rain['floor'])/scale)[:,None]
                base[:,:,137] = (summary[:,137]/scale)[:,None]
                base[:,:,273] = (summary[:,273]/scale)[:,None]
                extras = extra_features(raw[...,0],(raw[...,1]-rain['floor'])/scale,radiation,soil)
                rows = Rows(base.reshape(-1,416),profile,extras)
                output[name][si*92565+first*15:si*92565+end*15] = np.maximum(start+model.predict(rows[:],num_threads=4),0.)
        status('future_checked',scenario=scenario,sites=6171)
    archived = np.maximum(np.load(OLD/'profile_future_raw_scaled.npy',mmap_mode='r',allow_pickle=False)[:,1],0.)
    summary = {}
    for name,value in output.items():
        assert np.isfinite(value).all() and value.min()>=0.
        old_delta = np.load(RAIN/f'tree_{name}_delta.npy',mmap_mode='r',allow_pickle=False)[:,1]
        change = value-archived-old_delta
        path = OUT/f'future_{name}_AGB_scaled.npy'
        np.save(path,value,allow_pickle=False)
        summary[name] = dict(change_from_rain_corrected_frozen_tree_RMS=float(np.sqrt(np.mean(change**2))),
                             change_mean=float(change.mean()),prediction_sha256=sha(path))
    return summary


def main():
    OUT.mkdir(exist_ok=False)
    best = read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    dry,_,run = bucket(np.zeros((1,3,12)),np.full((1,3,12),60.),np.array([[75.,225.,350.]]))
    wet,_,_ = bucket(np.full((1,3,12),500.),np.full((1,3,12),60.),np.array([[75.,225.,350.]]))
    assert (dry==60.).all() and (run==36).all() and not wet.any()
    shutil.copy2(__file__,OUT/'source.py')
    task_status('preparing',True)
    params = dict(objective='regression_l2',metric='l2',learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,bagging_freq=1,
        lambda_l2=1.,num_threads=4,verbosity=-1,deterministic=True,force_col_wise=True,seed=20261026)
    write(OUT/'protocol.json',dict(training_sites=52814,training_rows=792210,original_feature_count=446,
        added_features=FEATURE_NAMES,water_storage_is_proxy=True,original_CG_units='monthly precipitation mm, air temperature K, solar W m^-2',
        rainfall_floor_empirical=True,rainfall_scale_estimated=True,solar_absolute_scale_estimated=True,
        matched_control_model_sha256=sha(OLD/'profile_agb.txt'),parameters=params,P8_sha256=best['CSV_sha256'],
        hidden_future_labels_used=False,automatic_submission=False))
    source = np.load(RAW,mmap_mode='r',allow_pickle=False)
    assert source.shape==(54152,40,12,136) and not source.flags.writeable
    datasets = {split:prepare(source,split,count) for split,count in SPLITS.items()}
    assert len(np.unique(np.concatenate([d['ids'] for d in datasets.values()])))==54152
    del source
    tr,va = datasets['train'],datasets['val']
    sequence = Rows(tr['base'],tr['profile'],tr['extras'])
    valid_features = Rows(va['base'],va['profile'],va['extras'])[:]
    y = tr['truth'].astype(np.float64)-tr['base'][:,409].astype(np.float64)/SCALE
    vy = va['truth'].astype(np.float64)-va['base'][:,409].astype(np.float64)/SCALE
    trainset = lgb.Dataset(sequence,label=y,params=params)
    valset = lgb.Dataset(valid_features,label=vy,reference=trainset,params=params)
    task_status('training',True)
    status('training_start',rows=len(sequence),features=446+len(FEATURE_NAMES))
    last = [time.perf_counter()]

    def heartbeat(env):
        now = time.perf_counter()
        if env.iteration==0 or now-last[0]>=35:
            status('training',round=env.iteration+1,validation_delta_MSE=float(env.evaluation_result_list[0][2]))
            last[0] = now

    heartbeat.order=20
    model = lgb.train(params,trainset,num_boost_round=1500,valid_sets=[valset],
                      callbacks=[lgb.early_stopping(100,verbose=False),heartbeat])
    model_path = OUT/'model.txt'
    model.save_model(str(model_path),num_iteration=model.best_iteration)
    loaded = lgb.Booster(model_file=str(model_path))
    np.testing.assert_array_equal(model.predict(valid_features[:32]),loaded.predict(valid_features[:32]))
    del trainset,valset,sequence
    mapping = np.load(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
    mask = np.load(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
    history = historical(loaded,lgb.Booster(model_file=str(OLD/'profile_agb.txt')),datasets,mapping[mask])
    write(OUT/'historical.json',history)
    forecasts = future(loaded,best)
    assert sha(best['CSV_path'])==best['CSV_sha256']
    write(OUT/'results.json',dict(best_round=int(model.best_iteration),model_sha256=sha(model_path),historical=history,
        future=forecasts,elapsed_seconds=time.perf_counter()-START,P8_sha256=best['CSV_sha256'],
        hidden_future_labels_used=False,automatic_submission=False,actual_public_score=None))
    task_status('complete_pending_review',False)
    status('complete')


if __name__=='__main__':
    main()
