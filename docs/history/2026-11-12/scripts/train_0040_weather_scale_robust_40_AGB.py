"""Evaluate bounded climate-scale perturbations for the 40-year AGB endpoint."""

from datetime import datetime
import os
import shutil
import time

import lightgbm as lgb
import numpy as np

from audit_0040_disjoint_decade_matched_panel import bootstrap_blocks
from audit_0040_joint_input_representation import FLOOR, STATIC, VERIFY, coefficients, decoded
from carbonglobe_feedback import PROJECT, ROOT, read, sha, write
from train_0040_reference_weather import CACHE, OMIT, OUT as CONTROL, PROFILE, SCALE, SPLITS, TASK, ProjectedTreeSequence, future_tree_blocks, tree_features
from train_0040_weather_scale_robust_AGB import EVALUATION_INPUTS, RAIN_RANGE, SOLAR_RANGE, perturb


OUT = ROOT/'outputs/P0040_weather_scale_robust_40_AGB_full_20261112'
REPLAY = ROOT/'outputs/LB3_historical_replay_20261102'
START = time.perf_counter()


def status(stage, **details):
    record = dict(stage=stage,pid=os.getpid(),at=datetime.now().astimezone().isoformat(timespec='seconds'),
                  elapsed_seconds=time.perf_counter()-START,**details)
    write(OUT/'progress.json',record)
    print(record,flush=True)


def task_state(stage, active):
    task = read(TASK)
    task.update(weather_scale_robust_40_AGB_status=stage,weather_scale_robust_40_AGB_output=str(OUT),
                training_active=active,active_training=str(OUT) if active else None,training_pid=os.getpid() if active else None,
                updated_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    write(TASK,task)


class ScaledRows(lgb.Sequence):
    batch_size = 4096

    def __init__(self, sequence, rain, solar):
        self.sequence,self.rain,self.solar = sequence,rain,solar

    def __len__(self):
        return len(self.sequence)

    def __getitem__(self, indices):
        if isinstance(indices,slice):
            indices = np.arange(*indices.indices(len(self)))
        index = np.asarray(indices,dtype=np.int64)
        rows = np.atleast_1d(index)
        sites = rows//15
        result = perturb(self.sequence[rows],self.rain[sites],self.solar[sites])
        return result[0] if index.ndim==0 else result


def load_split(split):
    ids = np.load(CACHE/f'{split}_ids.npy',mmap_mode='r',allow_pickle=False)
    base = np.load(CACHE/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
    profile = np.load(PROFILE/f'{split}_profile.npy',mmap_mode='r',allow_pickle=False)
    weather = np.load(CONTROL/f'{split}_projected_weather.npy',mmap_mode='r',allow_pickle=False)
    truth = np.load(CACHE/f'{split}_target.npy',mmap_mode='r',allow_pickle=False)[:,1]
    assert ids.shape==(SPLITS[split],) and base.shape==(len(ids)*15,416) and weather.shape==(len(ids),144)
    assert profile.shape==(len(ids),30) and truth.shape==(len(ids)*15,)
    assert not any(x.flags.writeable for x in (ids,base,profile,weather,truth))
    return dict(ids=ids,sequence=ProjectedTreeSequence(base,profile,weather),truth=truth,
                initial=base[:,409].astype(np.float64)/SCALE[1])


def fit(training, validation, params):
    n = len(training['ids'])
    rng = np.random.default_rng(20261112)
    chosen = rng.permutation(n)[:n//2]
    rain,solar = np.ones(n),np.ones(n)
    rain[chosen] = rng.uniform(*RAIN_RANGE,size=len(chosen))
    solar[chosen] = rng.uniform(*SOLAR_RANGE,size=len(chosen))
    train = ScaledRows(training['sequence'],rain,solar)
    clean_val = validation['sequence'][:]
    xval = np.concatenate([perturb(clean_val.copy(),a,b) for a,b in EVALUATION_INPUTS.values()])
    dataset = lgb.Dataset(train,label=training['truth']-training['initial'],params=params)
    valid = lgb.Dataset(xval,label=np.tile(validation['truth']-validation['initial'],len(EVALUATION_INPUTS)),
                        reference=dataset,params=params)
    last = [0.]

    def heartbeat(env):
        now = time.perf_counter()
        if env.iteration==0 or now-last[0]>=40:
            status('training',round=env.iteration+1,robust_validation_AGB_MSE=float(env.evaluation_result_list[0][2]))
            last[0] = now

    heartbeat.order = 20
    status('training_start',sites=n,rows=len(train),perturbed_sites=len(chosen),max_rounds=1500)
    model = lgb.train(params,dataset,num_boost_round=1500,valid_sets=[valid],
                      callbacks=[lgb.early_stopping(100,verbose=False),heartbeat])
    path = OUT/'model.txt'
    model.save_model(str(path),num_iteration=model.best_iteration)
    reload = lgb.Booster(model_file=str(path))
    np.testing.assert_array_equal(model.predict(xval[:32]),reload.predict(xval[:32]))
    return reload,int(model.best_iteration),sha(path)


def historical(split, data, prior, model, matched):
    native = data['sequence'][:]
    lb3 = np.maximum(np.load(REPLAY/f'{split}_raw_history_LB3.npy',mmap_mode='r',allow_pickle=False).reshape(-1,2)[:,1],0.)
    y = data['truth']
    result = {name:{} for name in ('all','K_matched')}
    for label,(rain,solar) in EVALUATION_INPUTS.items():
        x = perturb(native.copy(),rain,solar)
        before = np.maximum(data['initial']+prior.predict(x,num_threads=4),0.)
        after = np.maximum(data['initial']+model.predict(x,num_threads=4),0.)
        if label=='central':
            archive = np.load(CONTROL/f'{split}_new_scaled.npy',mmap_mode='r',allow_pickle=False).reshape(-1,2)[:,1]
            np.testing.assert_allclose(before,archive,rtol=0.,atol=2e-6)
        variants = {'LB3':lb3,'prior':before,'augmented':after,
                    'LB3_plus_25_percent_difference':np.maximum(lb3+.25*(after-before),0.),
                    'LB3_with_25_percent_augmented':.75*lb3+.25*after}
        for group,mask in {'all':np.ones(len(data['ids']),bool),'K_matched':np.isin(data['ids'],matched)}.items():
            errors = {key:((values-y)**2).reshape(-1,15)[mask] for key,values in variants.items()}
            differences = {}
            for name,new,old in [('model','augmented','prior'),('fusion_difference','LB3_plus_25_percent_difference','LB3')]:
                d = errors[new]-errors[old]
                block_input = np.stack([np.zeros_like(d),d],axis=-1)
                differences[name] = dict(change=float(d.mean()),geo_block_95=bootstrap_blocks(block_input,data['ids'][mask])['by_target_95'][1])
            result[group][label] = dict(sites=int(mask.sum()),MSE={name:float(e.mean()) for name,e in errors.items()},changes=differences)
    return result


def future(prior, model, evidence):
    static = read(STATIC)
    setup = dict(evidence=read(VERIFY),solar_scale=evidence['solar_shared_factor'],rainfall=read(FLOOR),
                 static_slope=np.array(static['coefficients_a']),static_offset=np.array(static['coefficients_b']))
    predictions = np.empty((2,len(EVALUATION_INPUTS),185130),dtype=np.float32)
    config = read(PROJECT/'configs/profile_full.json')
    for scenario,first,base,profile,initial in future_tree_blocks(config,size=192):
        raw = tree_features(base,profile,np.arange(len(base)),'profile')
        raw[:,OMIT] = 0.
        central = coefficients(scenario,setup)
        clean = decoded(raw,central['wind_static']+central['rain_solar'])
        start = initial[...,1].astype(np.float64).reshape(-1)/SCALE[1]
        for arm,(rain,solar) in enumerate(EVALUATION_INPUTS.values()):
            rows = slice(first,first+len(base))
            x = perturb(clean.copy(),rain,solar)
            for model_index,booster in enumerate((prior,model)):
                predictions[model_index,arm,rows] = np.maximum(start+booster.predict(x,num_threads=4),0.)
    assert np.isfinite(predictions).all()
    path = OUT/'future_AGB_scaled.npz'
    np.savez(path,prior=predictions[0],augmented=predictions[1],arms=np.array(list(EVALUATION_INPUTS)))
    delta = predictions[1].astype(np.float64)-predictions[0]
    variation = (predictions[:,:,].astype(np.float64)-predictions[:,0:1,:])**2
    return dict(path=str(path),sha256=sha(path),rows=185130,delta_RMS_by_arm=np.sqrt(np.mean(delta**2,axis=1)).tolist(),
                sensitivity_RMS_prior_and_augmented=np.sqrt(variation.mean(2)).tolist())


def main():
    best = read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert sha(best['CSV_path'])==best['CSV_sha256']
    evidence = read(CONTROL/'results.json')
    control_file = CONTROL/'agb.txt'
    assert sha(control_file)==evidence['models']['agb']['sha256']
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__,OUT/'source.py')
    params = evidence['parameters']
    write(OUT/'protocol.json',dict(horizon=40,sites=SPLITS,ages=15,input_scaling_arms=EVALUATION_INPUTS,
          half_sites_perturbed_at_training=True,P8_sha256=best['CSV_sha256'],parameters=params,
          control_file_sha256=sha(control_file),source_sha256=sha(__file__)))
    task_state('training',True)
    try:
        splits = {split:load_split(split) for split in SPLITS}
        assert len(np.unique(np.concatenate([d['ids'] for d in splits.values()])))==54152
        model,rounds,model_sha = fit(splits['train'],splits['val'],params)
        del splits['train']
        prior = lgb.Booster(model_file=str(control_file))
        mapping = ROOT/'work/cg_k_investigation'
        ids = np.load(mapping/'tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
        confidence = np.load(mapping/'ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
        hist = {split:historical(split,d,prior,model,ids[confidence]) for split,d in splits.items()}
        write(OUT/'historical.json',hist)
        status('historical_complete',central_MSE={split:groups['all']['central']['MSE'] for split,groups in hist.items()})
        task_state('future_replay',True)
        projection = future(prior,model,evidence)
        assert sha(best['CSV_path'])==best['CSV_sha256']
        write(OUT/'results.json',dict(rounds=rounds,model_sha256=model_sha,historical=hist,future=projection,
              elapsed_seconds=time.perf_counter()-START,P8_sha256=best['CSV_sha256'],future_labels_used=False,
              automatic_submission=False,candidate_created=False))
    except Exception as exc:
        status('failed',error=type(exc).__name__)
        task_state('failed',False)
        raise
    task_state('complete_pending_review',False)
    status('complete')


if __name__=='__main__':
    main()
