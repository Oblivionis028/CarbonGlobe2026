"""Full-site 40-year tree models with the wind/solar structure found in K."""

import os
import shutil
import sys
import time
from datetime import datetime

import lightgbm as lgb
import numpy as np

from carbonglobe_feedback import ROOT, PROJECT, read, write, sha

sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from carbonglobe.profile_data import tree_features, future_tree_blocks


OUT = ROOT / 'outputs/P0040_reference_weather_full_20261112'
CACHE = PROJECT / 'artifacts/cache/cg_expanded_31ca48c962b56939'
PROFILE = PROJECT / 'artifacts/runs/20261028_011929_15age_profile_full'
OLD = PROJECT / 'artifacts/releases/20261028_011929_15age_profile_full_archive/lgb_seed20261026'
RAW = PROJECT / 'data/carbonglobe/data_global/glob_X_fea.npy'
VERIFY = ROOT / 'outputs/P0040_reference_forcing_full_20261112/results.json'
TASK = ROOT / 'outputs/24小时冲刺_当前任务.json'
SCALE = np.array([10.90645, 3.39567])
TARGETS = ('height', 'agb')
SPLITS = {'train': 52814, 'val': 338, 'holdout': 1000}
SOLAR = np.arange(35, 129, 4)
WIND = np.arange(36, 129, 4)
WEATHER = np.concatenate([np.r_[SOLAR, WIND] + block for block in (0, 136, 272)])
# K has one globally shared CO2 series per scenario and a duplicate soil layer.
OMIT = np.concatenate([np.r_[7, 8:32] + block for block in (0, 136, 272)])
START = time.perf_counter()


def progress(stage, **details):
    item = dict(stage=stage, elapsed_seconds=time.perf_counter()-START, pid=os.getpid(),
                at=datetime.now().astimezone().isoformat(timespec='seconds'), **details)
    write(OUT/'progress.json',item)
    print(item,flush=True)


def task_status(status, training):
    state = read(TASK)
    state.update(reference_weather_status=status, reference_weather_output=str(OUT),
                 training_active=training, active_training=str(OUT) if training else None,
                 training_pid=os.getpid() if training else None,
                 updated_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    write(TASK,state)


def summarize_projected_weather(block):
    # block begins at original column 35. Restore a fixed diurnal shape from
    # the same ten years the test data use, preserving each monthly solar total.
    solar = np.asarray(block[...,0::4],dtype=np.float64)
    solar_template = solar[:,29:39].mean(axis=1)
    monthly_total = solar.sum(axis=-1)
    template_total = solar_template.sum(axis=-1)
    valid = template_total > 1e-10
    amplitude = np.divide(monthly_total,template_total[:,None,:],out=np.zeros_like(monthly_total),
                          where=valid[:,None,:])
    projected = amplitude[...,None]*solar_template[:,None,:,:]
    projected = np.where(valid[:,None,:,None],projected,solar)
    max_error = float(np.max(abs(projected.sum(-1)-monthly_total)))
    assert max_error < 1e-6
    wind = block[:,29:39,...,1::4].mean(axis=1,dtype=np.float64)
    summary = np.concatenate([projected.mean((1,2)), wind.mean(1),
        projected[:,-5:].mean((1,2))-projected[:,:5].mean((1,2)), np.zeros((len(block),24)),
        projected.std(axis=2).mean(axis=1), wind.std(axis=1)],axis=1).astype(np.float32)
    assert summary.shape == (len(block),144) and np.isfinite(summary).all()
    return summary, max_error


def projected_weather(source, ids, split):
    order = np.argsort(ids)
    output = np.empty((len(ids),144),dtype=np.float32)
    max_error = 0.
    for first in range(0,len(ids),64):
        rows = order[first:first+64]
        block = source[ids[rows],:,:,35:129]
        output[rows], error = summarize_projected_weather(block)
        max_error = max(max_error,error)
        if split=='train' and first%8192==0:
            progress('preparing_weather',sites_done=first+len(rows),sites_total=len(ids))
    np.save(OUT/f'{split}_projected_weather.npy',output,allow_pickle=False)
    return output, max_error


class ProjectedTreeSequence(lgb.Sequence):
    batch_size = 4096

    def __init__(self, base, profile, weather):
        self.base = base
        self.profile = profile
        self.weather = weather

    def __len__(self):
        return len(self.base)

    def __getitem__(self, indices):
        if isinstance(indices,slice):
            indices = np.arange(*indices.indices(len(self)))
        rows = np.asarray(indices,dtype=np.int64)
        features = tree_features(self.base,self.profile,rows,'profile')
        features[...,WEATHER] = self.weather[rows//15]
        features[...,OMIT] = 0.
        return features


def open_split(source, split, count):
    ids = np.load(CACHE/f'{split}_ids.npy',mmap_mode='r',allow_pickle=False)
    base = np.load(CACHE/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
    truth = np.load(CACHE/f'{split}_target.npy',mmap_mode='r',allow_pickle=False)
    profile = np.load(PROFILE/f'{split}_profile.npy',mmap_mode='r',allow_pickle=False)
    assert ids.shape==(count,) and base.shape==(15*count,416) and profile.shape==(count,30)
    assert truth.shape==(15*count,2) and not any(x.flags.writeable for x in (ids,base,truth,profile))
    weather, error = projected_weather(source,ids,split)
    return dict(ids=ids,base=base,truth=truth,profile=profile,weather=weather,max_monthly_solar_total_change=error)


def predict(models, x, initial):
    raw = np.column_stack([model.predict(x,num_threads=4) for model in models]) + initial
    return np.maximum(raw,0.)


def metrics(pred, truth):
    error = np.asarray(pred,dtype=np.float64)-truth
    return dict(MSE=float(np.mean(error**2)), target_MSE=np.mean(error**2,axis=0).tolist(),
                bias=error.mean(axis=0).tolist())


def bootstrap_difference(new, old, truth):
    difference = ((new-truth)**2-(old-truth)**2).reshape(-1,15,2).mean(axis=(1,2))
    rng = np.random.default_rng(20261112)
    resamples = rng.integers(0,len(difference),size=(2500,len(difference)))
    return np.quantile(difference[resamples].mean(axis=1),[.025,.975]).tolist()


def historical(models, frozen, split, data, matched_ids):
    base,profile,truth = data['base'],data['profile'],data['truth']
    initial = np.asarray(base[:,408:410],dtype=np.float64)/SCALE
    indices = np.arange(len(base))
    original = tree_features(base,profile,indices,'profile')
    original_prediction = predict(frozen,original,initial)
    archived = np.maximum(np.load(OLD/f'profile_{split}_endpoint.npy',mmap_mode='r',allow_pickle=False),0.)
    replay_error = float(np.max(abs(archived-original_prediction)))
    assert replay_error < 1e-5, replay_error
    original[:,WEATHER] = data['weather'][indices//15]
    frozen_projected = predict(frozen,original,initial)
    original[:,OMIT] = 0.
    new = predict(models,original,initial)
    np.save(OUT/f'{split}_new_scaled.npy',new.astype(np.float32),allow_pickle=False)
    report = dict(frozen_replay_max_abs=replay_error, groups={})
    for name, mask in {'all':np.ones(len(base),bool), 'K_matched':np.repeat(np.isin(data['ids'],matched_ids),15)}.items():
        y = truth[mask]
        old,fproj,newp = original_prediction[mask],frozen_projected[mask],new[mask]
        report['groups'][name] = dict(sites=int(mask.sum()//15),original=metrics(old,y),
            frozen_with_projected_weather=metrics(fproj,y),new_with_projected_weather=metrics(newp,y),
            new_minus_original_site_bootstrap_95=bootstrap_difference(newp,old,y),
            new_minus_projected_frozen_site_bootstrap_95=bootstrap_difference(newp,fproj,y))
    return report


def decode(x, columns, slope, offset):
    x[:,columns] = (x[:,columns]-offset)/slope
    x[:,136+columns] /= slope
    x[:,272+columns] /= slope


def future(models, frozen, evidence, solar_scale):
    config = read(PROJECT/'configs/profile_full.json')
    static = read(ROOT/'outputs/P0040_static_input_inverse_20261108/results.json')
    static_slope, static_offset = (np.array(static[k]) for k in ('coefficients_a','coefficients_b'))
    variants = ('original_frozen', 'wind_only_frozen', 'new', 'new_solar_scale_low', 'new_solar_scale_high')
    result = {variant:np.empty((185130,2),dtype=np.float32) for variant in variants}
    for scenario, first, base, profile, initial in future_tree_blocks(config,size=128):
        raw = tree_features(base,profile,np.arange(len(base)),'profile')
        start = np.asarray(initial[:,:,:2],dtype=np.float64).reshape(-1,2)/SCALE
        known = evidence['scenarios'][scenario]
        wind_a, wind_b = (np.array(known[k]) for k in ('wind_slopes','wind_offsets'))
        solar_a, solar_b = (np.array(known[k]) for k in ('solar_hour_relative_scales','solar_zero_offsets'))
        rows = slice(first,first+len(base))
        result['original_frozen'][rows] = predict(frozen,raw,start)
        decode(raw,WIND,wind_a,wind_b)
        result['wind_only_frozen'][rows] = predict(frozen,raw,start)
        decode(raw,np.arange(129,136),static_slope,static_offset)
        raw[:,OMIT] = 0.
        for variant,factor in (('new',1.),('new_solar_scale_low',.92),('new_solar_scale_high',1.08)):
            x = raw.copy()
            decode(x,SOLAR,solar_a*solar_scale*factor,solar_b)
            result[variant][rows] = predict(models,x,start)
        if first%15360==0:
            progress('future_inference',rows_done=first+len(base),rows_total=185130)
    report = {}
    original = result['original_frozen'].astype(np.float64)
    archived = np.maximum(np.load(OLD/'profile_future_raw_scaled.npy',mmap_mode='r',allow_pickle=False),0.)
    replay_error = float(np.max(abs(original-archived)))
    assert replay_error < 1e-5, replay_error
    for variant, pred in result.items():
        assert np.isfinite(pred).all() and np.min(pred)>=0.
        np.save(OUT/f'future_{variant}_scaled.npy',pred,allow_pickle=False)
        delta = pred-original
        report[variant] = dict(mean=pred.mean(axis=0,dtype=np.float64).tolist(),zero_fraction=(pred==0).mean(0).tolist(),
                               delta_RMS=np.sqrt(np.mean(delta**2,axis=0)).tolist(),delta_mean=delta.mean(0).tolist())
    return dict(original_frozen_replay_max_abs=replay_error,variants=report)


def main():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__,OUT/'source.py')
    best = read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    evidence = read(VERIFY)
    assert evidence['matched_sites']==5994
    solar_scale = float(np.sqrt(np.prod([r['solar_amplitude']['first_5_year_median']
                                         for r in evidence['scenarios'].values()])))
    task_status('building_projected_features',True)
    write(OUT/'protocol.json',dict(training_sites=SPLITS['train'],training_rows=SPLITS['train']*15,
        whole_site_splits=SPLITS, reference_years_one_based=[30,39],
        historical_wind='repeat 10-year monthly climatology',
        historical_solar='preserve each monthly total and apply the 10-year diurnal shape',
        omit_channels_zero_based=list(range(7,32)),
        future_wind='exact affine from independently checked 10-year climatology',
        future_solar='verified relative hour factors and offsets; shared absolute factor assumed',
        solar_shared_factor=solar_scale, solar_factor_assumption='make median first-five-year relative amplitude near one',
        solar_sensitivity_factors=[.92,1.,1.08],
        training_data_and_future_hidden_labels_used={'CG':True,'K_hidden':False},
        automatic_submission=False, P8_sha256=best['CSV_sha256'],source_sha256=sha(__file__)))
    source = np.load(RAW,mmap_mode='r',allow_pickle=False)
    assert source.shape==(54152,40,12,136) and not source.flags.writeable
    data = {split:open_split(source,split,count) for split,count in SPLITS.items()}
    del source
    ids = np.concatenate([d['ids'] for d in data.values()])
    assert len(np.unique(ids))==54152
    train, val = data['train'],data['val']
    seq = ProjectedTreeSequence(train['base'],train['profile'],train['weather'])
    valid_seq = ProjectedTreeSequence(val['base'],val['profile'],val['weather'])
    valid_features = valid_seq[np.arange(len(valid_seq))]
    y_train = np.asarray(train['truth'],dtype=np.float64)-train['base'][:,408:410]/SCALE
    y_val = np.asarray(val['truth'],dtype=np.float64)-val['base'][:,408:410]/SCALE
    parameters = dict(objective='regression_l2',metric='l2',learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,bagging_freq=1,
        lambda_l2=1.,num_threads=4,verbosity=-1,deterministic=True,force_col_wise=True,seed=20261026)
    train_set = lgb.Dataset(seq,label=y_train[:,0],params=parameters)
    val_set = lgb.Dataset(valid_features,label=y_val[:,0],reference=train_set,params=parameters)
    models, records = [], {}
    task_status('training_full_both_targets',True)
    for col, target in enumerate(TARGETS):
        train_set.set_label(y_train[:,col])
        val_set.set_label(y_val[:,col])
        progress('training_start',target=target,rows=len(seq))
        last = [time.perf_counter()]

        def report_iteration(env):
            now = time.perf_counter()
            if env.iteration==0 or now-last[0]>=35:
                progress('training',target=target,round=env.iteration+1,
                         val_increment_MSE=float(env.evaluation_result_list[0][2]))
                last[0] = now

        report_iteration.order = 20
        model = lgb.train(parameters,train_set,num_boost_round=1500,valid_sets=[val_set],
                          callbacks=[lgb.early_stopping(100,verbose=False),report_iteration])
        model_file = OUT/f'{target}.txt'
        model.save_model(str(model_file),num_iteration=model.best_iteration)
        restored = lgb.Booster(model_file=str(model_file))
        np.testing.assert_array_equal(model.predict(valid_features[:32]),restored.predict(valid_features[:32]))
        models.append(restored)
        records[target] = dict(best_round=model.best_iteration,sha256=sha(model_file))
        progress('training_finished',target=target,round=model.best_iteration)
    del seq, valid_seq, train_set, val_set, y_train, y_val
    frozen = [lgb.Booster(model_file=str(OLD/f'profile_{target}.txt')) for target in TARGETS]
    mapping = np.load(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
    confirmed = np.load(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
    check = {split:historical(models,frozen,split,data[split],mapping[confirmed]) for split in ('val','holdout')}
    write(OUT/'historical.json',check)
    progress('historical_complete',holdout_MSE=check['holdout']['groups']['all']['new_with_projected_weather']['MSE'])
    task_status('future_inference',True)
    forecast = future(models,frozen,evidence,solar_scale)
    assert sha(best['CSV_path'])==best['CSV_sha256']
    write(OUT/'results.json',dict(parameters=parameters,models=records,historical=check,future=forecast,
        training_sites=SPLITS['train'],training_rows=SPLITS['train']*15,solar_shared_factor=solar_scale,
        maximum_historical_solar_total_error={k:v['max_monthly_solar_total_change'] for k,v in data.items()},
        elapsed_seconds=time.perf_counter()-START,actual_public_score=None,
        candidate_created=False,automatic_submission=False,raw_data_modified=False,P8_sha256=best['CSV_sha256']))
    task_status('completed_pending_comparison',False)
    progress('complete')


if __name__=='__main__':
    main()
