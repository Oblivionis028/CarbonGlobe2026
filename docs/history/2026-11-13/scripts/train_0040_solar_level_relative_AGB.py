"""Test historical solar level and scale-invariant future variation on AGB."""

from datetime import datetime
import os
import shutil
import time

import lightgbm as lgb
import numpy as np

from audit_0040_disjoint_decade_matched_panel import bootstrap_blocks, matched_sites
from carbonglobe_feedback import ROOT, read, sha, write
from train_0040_disjoint_decade_transfer import (
    AGE, CACHE, EARLY, LATE, OUT as CONTROL, RAW, SCALE, SOLAR, YEARS,
    WindowSequence, age_profile, climate_summary, prior_decade_weather,
)
from train_0040_reference_weather import SPLITS, TASK


OUT = ROOT/'outputs/P0040_solar_level_relative_AGB_full_20261113'
SOLAR_SUMMARIES = np.r_[0:24,48:72,96:120]
SOLAR_FEATURES = np.concatenate([SOLAR+offset for offset in (0,136,272)])
SCALE_OPTIONS = (.92,1.,1.08)
START = time.perf_counter()


def status(stage, **details):
    record = dict(stage=stage,pid=os.getpid(),at=datetime.now().astimezone().isoformat(timespec='seconds'),
                  elapsed_seconds=time.perf_counter()-START,**details)
    write(OUT/'progress.json',record)
    print(record,flush=True)


def task_state(stage, active):
    task = read(TASK)
    task.update(solar_level_relative_AGB_status=stage,solar_level_relative_AGB_output=str(OUT),
                training_active=active,active_training=str(OUT) if active else None,
                training_pid=os.getpid() if active else None,
                updated_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    write(TASK,task)


def anchor(values, reference_level, mean_columns):
    """Replace mean solar level using the prior climate, retaining the shape."""
    forecast_level = values[:,mean_columns].mean(1,dtype=np.float64)
    assert np.min(forecast_level)>1e-7 and np.min(reference_level)>1e-7
    return values*(reference_level/forecast_level)[:,None]


def verify_anchor():
    rng = np.random.default_rng(20261113)
    original = rng.uniform(1,300,size=(8,72))
    reference = rng.uniform(20,250,size=len(original))
    adjusted = anchor(original,reference,slice(0,24))
    np.testing.assert_allclose(adjusted[:,:24].mean(1),reference,rtol=1e-12)
    for multiplier in SCALE_OPTIONS:
        np.testing.assert_allclose(anchor(original*multiplier,reference,slice(0,24)),adjusted,rtol=1e-12)


def prepare(source, split, origin, positions=None):
    ids = np.load(CACHE/f'{split}_ids.npy',mmap_mode='r',allow_pickle=False)
    states = np.load(CACHE/f'{split}_y.npy',mmap_mode='r',allow_pickle=False)
    assert len(ids)==SPLITS[split] and states.shape==(len(ids),15,41,7)
    rows = np.arange(len(ids)) if positions is None else positions
    ids = ids[rows]
    climate = np.empty((len(rows),408),dtype=np.float32)
    weather = np.empty((len(rows),144),dtype=np.float32)
    reference_level = np.empty(len(rows),dtype=np.float64)
    order = np.argsort(ids)
    for first in range(0,len(rows),96):
        local = order[first:first+96]
        block = source[ids[local],origin-YEARS:origin+YEARS]
        reference,forcing = block[:,:YEARS],block[:,YEARS:]
        climate[local] = climate_summary(forcing)
        weather[local],_ = prior_decade_weather(forcing,reference)
        reference_level[local] = reference[...,SOLAR].mean((1,2,3),dtype=np.float64)
        if split=='train' and origin==EARLY and first%12288==0:
            status('preparing',sites_done=first+len(local),sites_total=len(ids))
    anchored = weather.copy()
    anchored[:,SOLAR_SUMMARIES] = anchor(weather[:,SOLAR_SUMMARIES],reference_level,slice(0,24))
    np.testing.assert_allclose(anchored[:,:24].mean(1,dtype=np.float64),reference_level,rtol=3e-7)
    initial = np.array(states[rows,:,origin],dtype=np.float32)
    truth = np.array(states[rows,:,origin+YEARS,:2],dtype=np.float32).reshape(-1,2)/SCALE
    baseline = initial[...,:2].reshape(-1,2)/SCALE
    assert all(np.isfinite(a).all() for a in (climate,weather,anchored,initial,truth))
    return dict(ids=ids,climate=climate,weather=weather,anchored=anchored,initial=initial,
                profile=age_profile(initial),age=np.log1p(AGE+origin),truth=truth,baseline=baseline)


def rows(data, anchored):
    return WindowSequence({**data,'weather':data['anchored'] if anchored else data['weather']},'prior_decade_weather')


def fit(training, validation, params):
    train_rows = rows(training,True)
    xval = rows(validation,True)[:]
    train_y = training['truth'][:,1]-training['baseline'][:,1]
    val_y = validation['truth'][:,1]-validation['baseline'][:,1]
    train = lgb.Dataset(train_rows,label=train_y,params=params)
    val = lgb.Dataset(xval,label=val_y,reference=train,params=params)
    last = [0.]

    def heartbeat(env):
        now = time.perf_counter()
        if env.iteration==0 or now-last[0]>=40:
            status('training',round=env.iteration+1,early_validation_AGB_MSE=float(env.evaluation_result_list[0][2]))
            last[0] = now

    heartbeat.order = 20
    status('training_start',sites=len(training['ids']),rows=len(train_rows),max_rounds=1500)
    model = lgb.train(params,train,num_boost_round=1500,valid_sets=[val],
                      callbacks=[lgb.early_stopping(100,verbose=False),heartbeat])
    path = OUT/'model.txt'
    model.save_model(str(path),num_iteration=model.best_iteration)
    reload = lgb.Booster(model_file=str(path))
    np.testing.assert_array_equal(model.predict(xval[:32]),reload.predict(xval[:32]))
    return reload,int(model.best_iteration),sha(path)


def review(data, control, anchored):
    ordinary,adjusted = rows(data,False),rows(data,True)
    shape = data['truth'].shape[0]
    names = ['anchored', 'control_on_anchored']+[f'absolute_{scale:g}' for scale in SCALE_OPTIONS]
    predictions = {name:np.empty(shape,dtype=np.float64) for name in names}
    for first in range(0,len(ordinary),15*512):
        block = slice(first,min(first+15*512,len(ordinary)))
        before,after = ordinary[block],adjusted[block]
        y0 = data['baseline'][block,1]
        predictions['anchored'][block] = np.maximum(y0+anchored.predict(after,num_threads=4),0.)
        predictions['control_on_anchored'][block] = np.maximum(y0+control.predict(after,num_threads=4),0.)
        for scale in SCALE_OPTIONS:
            x = before.copy()
            x[:,SOLAR_FEATURES] *= scale
            predictions[f'absolute_{scale:g}'][block] = np.maximum(y0+control.predict(x,num_threads=4),0.)
    baseline = predictions['absolute_1']
    for weight in (.25,.5):
        predictions[f'blend_{weight:g}'] = (1-weight)*baseline+weight*predictions['anchored']
    truth = data['truth'][:,1]
    baseline_loss = (baseline-truth)**2
    report = {}
    for name,pred in predictions.items():
        error = (pred-truth)**2
        change = (error-baseline_loss).reshape(-1,15)
        paired = np.stack([np.zeros_like(change),change],axis=-1)
        report[name] = dict(AGB_MSE=float(error.mean()),difference=float(change.mean()),
                            geographic_block_95=bootstrap_blocks(paired,data['ids'])['by_target_95'][1])
    return report


def main():
    verify_anchor()
    best = read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert sha(best['CSV_path'])==best['CSV_sha256']
    old = read(CONTROL/'results.json')
    control_path = CONTROL/'prior_decade_weather_agb.txt'
    assert sha(control_path)==old['models']['prior_decade_weather']['agb']['sha256']
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__,OUT/'source.py')
    protocol = dict(sites=SPLITS,ages=15,training_ys=[10,20],late_check_ys=[30,40],
                    solar_formula='prior-decade mean * (forecast hourly solar / mean forecast solar)',
                    absolute_solar_scale_identifiability_test_passed=True,parameters=old['protocol']['parameters'],
                    control_sha256=sha(control_path),source_sha256=sha(__file__),P8_sha256=best['CSV_sha256'])
    write(OUT/'protocol.json',protocol)
    task_state('preparing',True)
    try:
        source = np.load(RAW,mmap_mode='r',allow_pickle=False)
        assert source.shape==(54152,40,12,136) and not source.flags.writeable
        training = prepare(source,'train',EARLY)
        validation = prepare(source,'val',EARLY)
        task_state('training',True)
        model,rounds,checkpoint_sha = fit(training,validation,protocol['parameters'])
        del training
        control = lgb.Booster(model_file=str(control_path))
        matched_rows,_ = matched_sites()
        report = {}
        for name,split,positions in [('val','val',None),('holdout','holdout',None),('K_matched','train',matched_rows)]:
            data = prepare(source,split,LATE,positions)
            report[name] = dict(sites=len(data['ids']),scores=review(data,control,model))
            status('evaluated',group=name,scores={key:round(value['AGB_MSE'],8)
                                                 for key,value in report[name]['scores'].items()})
        assert sha(best['CSV_path'])==best['CSV_sha256']
        write(OUT/'results.json',dict(protocol=protocol,rounds=rounds,model_sha256=checkpoint_sha,
              evaluation=report,elapsed_seconds=time.perf_counter()-START,future_labels_used=False,
              candidate_created=False,automatic_submission=False))
    except Exception as exc:
        status('failed',error=type(exc).__name__)
        task_state('failed',False)
        raise
    task_state('complete_pending_review',False)
    status('complete')


if __name__=='__main__':
    main()
