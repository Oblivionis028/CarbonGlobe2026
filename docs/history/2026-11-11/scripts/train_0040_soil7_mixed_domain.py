"""Full-site LightGBM trained on original and K-like deep-soil representations.

Half of historical training sites use a synthetic channel-7 relation observed
in K. This is input-only augmentation and assumes the relation is a change in
representation, not a physical intervention. Historical raw and synthetic
K-like site-disjoint checks gate future use. No automatic Kaggle submission.
"""
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
import lightgbm as lgb
import numpy as np
from carbonglobe_feedback import ROOT,PROJECT,read,write,sha

sys.path[:0]=[str(PROJECT/"src"),str(PROJECT/"scripts/resilient_v2")]
from carbonglobe.profile_data import future_tree_blocks

OUT=ROOT/"outputs/P0040_soil7_mixed_domain_full_20261111"
CACHE=PROJECT/"artifacts/cache/cg_expanded_31ca48c962b56939"
ARCH=PROJECT/"artifacts/releases/20261028_011929_15age_profile_full_archive"
SCALE=np.array([10.90645,3.39567])
START=time.perf_counter()


def status(stage,**more):
    v=dict(stage=stage,at=datetime.now().astimezone().isoformat(timespec="seconds"),
           elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**more)
    write(OUT/"progress.json",v)
    print(v,flush=True)


def relation():
    r=read(ROOT/"outputs/P0040_channel6_7_relation_20261111/results.json")
    x=r["sources"]["ssp126"]
    y=r["sources"]["ssp585"]
    assert x["residual_RMS"]<2e-5 and y["residual_RMS"]<2e-5
    assert abs(x["fit_channel7_from6_slope"]-y["fit_channel7_from6_slope"])<1e-6
    assert abs(x["fit_channel7_from6_intercept"]-y["fit_channel7_from6_intercept"])<1e-4
    return float(x["fit_channel7_from6_slope"]),float(x["fit_channel7_from6_intercept"])


def transform_soil(x,a,b):
    """Set three summary slots to the K channel-7 relation, in-place."""
    x[:,7]=a*x[:,6]+b
    x[:,143]=a*x[:,142]
    x[:,279]=a*x[:,278]


def make_features(base,profile,a,b,synthetic=False):
    rows=len(base)
    assert rows%15==0 and profile.shape==(rows//15,30)
    x=np.empty((rows,447),dtype="float32")
    x[:,:416]=base
    x[:,416:446]=np.repeat(profile,15,axis=0)
    if synthetic:transform_soil(x,a,b)
    x[:,446]=x[:,7]-(a*x[:,6]+b)
    assert np.isfinite(x).all()
    return x


def metric(pred,truth):
    e=(np.maximum(pred,0)-truth)**2
    return dict(MSE=float(e.mean()),by_target=e.mean(0).tolist())


def group_metric(pred,truth,ids,matched):
    out={}
    for key,mask in (("all",np.ones(len(ids),dtype=bool)),
                     ("K_matched",np.isin(ids,matched))):
        rows=np.repeat(mask,15)
        out[key]=dict(sites=int(mask.sum()),**metric(pred[rows],truth[rows]))
    return out


def main():
    OUT.mkdir(exist_ok=False)
    cfg=read(PROJECT/"configs/profile_full.json")
    best=read(ROOT/"outputs/CarbonGlobe_当前最佳公开模型.json")
    assert best["public_score"]==.056 and sha(best["CSV_path"])==best["CSV_sha256"]
    a,b=relation()
    shutil.copy2(__file__,OUT/"source.py")
    data={}
    for split,n in (("train",52814),("val",338),("holdout",1000)):
        base=np.load(CACHE/f"{split}_features.npy",mmap_mode="r",allow_pickle=False)
        profile=np.load(ARCH/f"{split}_profile.npy",mmap_mode="r",allow_pickle=False)
        truth=np.load(CACHE/f"{split}_target.npy",mmap_mode="r",allow_pickle=False)
        ids=np.load(CACHE/f"{split}_ids.npy",mmap_mode="r",allow_pickle=False)
        assert base.shape==(n*15,416) and profile.shape==(n,30)
        assert truth.shape==(n*15,2) and len(ids)==n
        assert not any(x.flags.writeable for x in (base,profile,truth,ids))
        data[split]=dict(base=base,profile=profile,truth=truth,ids=ids)
    assert len(np.unique(np.concatenate([data[s]["ids"] for s in data])))==54152
    rng=np.random.default_rng(20261111)
    training_sites_Klike=rng.random(52814)<.5
    write(OUT/"protocol.json",dict(train_sites=52814,train_rows=792210,
        synthetic_Klike_sites=int(training_sites_Klike.sum()),
        remaining_original_sites=int((~training_sites_Klike).sum()),
        transformation={"slope":a,"intercept":b,"CG_summary_columns":[7,143,279]},
        feature_count=447,extra_feature="channel7 minus affine(channel6), near zero in K",
        labels_unchanged="input-only augmentation; physical correctness unconfirmed",
        validation_sites=338,holdout_sites=1000,split_by_site=True,
        original_and_Klike_historical_evaluation=True,
        future_truth_used=False,automatic_submission=False,P8_sha256=best["CSV_sha256"]))
    statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
    state=read(statepath)
    state.update(updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        training_active=True,active_training=str(OUT),training_pid=os.getpid(),
        soil7_mixed_status="training")
    write(statepath,state)
    tr=data["train"]
    train_x=np.lib.format.open_memmap(OUT/"train_features.npy",mode="w+",dtype="float32",
                                     shape=(792210,447))
    for lo in range(0,52814,1024):
        hi=min(lo+1024,52814)
        rows=slice(lo*15,hi*15)
        train_x[rows]=make_features(tr["base"][rows],tr["profile"][lo:hi],a,b)
        local=np.repeat(training_sites_Klike[lo:hi],15)
        if local.any():
            block=train_x[rows]
            synthetic=np.array(block[local],copy=True)
            transform_soil(synthetic,a,b)
            synthetic[:,446]=synthetic[:,7]-(a*synthetic[:,6]+b)
            block[local]=synthetic
        if lo==0 or hi==52814:status("features_ready",sites=hi)
    train_x.flush()
    assert abs(float(np.median(np.abs(train_x[::15,446][training_sites_Klike]))))<1e-4
    train_y=np.asarray(tr["truth"],dtype="float64")-np.asarray(tr["base"][:,408:410],
                                                               dtype="float64")/SCALE
    va=data["val"]
    val_x=make_features(va["base"],va["profile"],a,b,synthetic=True)
    val_y=np.asarray(va["truth"],dtype="float64")-np.asarray(va["base"][:,408:410],
                                                             dtype="float64")/SCALE
    params=dict(objective="regression_l2",metric="l2",learning_rate=.05,
        num_leaves=63,min_data_in_leaf=50,max_bin=127,
        feature_fraction=1.,bagging_fraction=.9,bagging_freq=1,
        lambda_l2=1.,num_threads=4,verbosity=-1,
        deterministic=True,force_col_wise=True,seed=20261026)
    write(OUT/"parameters.json",params)
    models=[]
    detail={}
    for col,name in enumerate(("height","AGB")):
        status("training_start",target=name,rows=len(train_x))
        last=[time.perf_counter()]
        def heartbeat(env):
            if env.iteration==0 or time.perf_counter()-last[0]>=25:
                status("training",target=name,round=env.iteration+1,
                       Klike_validation_delta_MSE=float(env.evaluation_result_list[0][2]))
                last[0]=time.perf_counter()
        heartbeat.order=20
        trainset=lgb.Dataset(train_x,label=train_y[:,col],params=params)
        validset=lgb.Dataset(val_x,label=val_y[:,col],reference=trainset,params=params)
        model=lgb.train(params,trainset,num_boost_round=1500,valid_sets=[validset],
                        callbacks=[lgb.early_stopping(100,verbose=False),heartbeat])
        path=OUT/f"{name}.txt"
        model.save_model(str(path),num_iteration=model.best_iteration)
        restored=lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(model.predict(val_x[:16]),restored.predict(val_x[:16]))
        models.append(restored)
        detail[name]=dict(rounds=model.best_iteration,model_sha256=sha(path))
        del model,trainset,validset
    old_models=[lgb.Booster(model_file=str(ARCH/f"lgb_seed20261026/profile_{name}.txt"))
                for name in ("height","agb")]
    matched=np.unique(np.asarray(np.load(ROOT/"work/cg_k_investigation/tentative_site_mapping.npy",
                                           mmap_mode="r",allow_pickle=False),dtype="int64"))
    matched=matched[matched>=0]
    result=dict(complete=False,models=detail,historical={},public_score=None,
                future_truth_used=False,automatic_submission=False)
    for split in ("val","holdout"):
        d=data[split]
        result["historical"][split]={}
        for kind,synthetic in (("raw",False),("Klike",True)):
            x=make_features(d["base"],d["profile"],a,b,synthetic=synthetic)
            y0=np.asarray(d["base"][:,408:410],dtype="float64")/SCALE
            new=np.maximum(y0+np.stack([m.predict(x,num_threads=4) for m in models],axis=1),0)
            old=np.maximum(y0+np.stack([m.predict(x[:,:446],num_threads=4)
                                         for m in old_models],axis=1),0)
            truth=np.asarray(d["truth"],dtype="float64")
            result["historical"][split][kind]=dict(
                new=group_metric(new,truth,d["ids"],matched),
                old=group_metric(old,truth,d["ids"],matched),
                change_RMS=np.sqrt(np.mean((new-old)**2,axis=0)).tolist())
            status("historical_checked",split=split,kind=kind,
                   new=result["historical"][split][kind]["new"]["all"]["MSE"],
                   old=result["historical"][split][kind]["old"]["all"]["MSE"])
    future=np.lib.format.open_memmap(OUT/"future_scaled.npy",mode="w+",dtype="float32",
                                    shape=(185130,2))
    for _,first,base,profile,initial in future_tree_blocks(cfg,size=128):
        x=make_features(base,profile,a,b)
        y0=initial[:,:,:2].reshape(-1,2)/SCALE
        pred=np.maximum(y0+np.stack([m.predict(x,num_threads=4) for m in models],axis=1),0)
        future[first:first+len(pred)]=pred
    future.flush()
    assert np.isfinite(future).all() and future.min()>=0
    oldfuture=np.maximum(np.load(ARCH/"lgb_seed20261026/profile_future_raw_scaled.npy",
                                 mmap_mode="r",allow_pickle=False),0)
    result["future"]=dict(rows=185130,change_RMS=np.sqrt(np.mean((future-oldfuture)**2,axis=0)).tolist(),
        change_mean=np.mean(future-oldfuture,axis=0).tolist(),new_mean=np.mean(future,axis=0).tolist(),
        old_mean=np.mean(oldfuture,axis=0).tolist())
    assert sha(best["CSV_path"])==best["CSV_sha256"]
    result.update(complete=True,elapsed_seconds=time.perf_counter()-START,P8_preserved=True)
    write(OUT/"results.json",result)
    state=read(statepath)
    state.update(updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        training_active=False,active_training=None,training_pid=None,
        soil7_mixed_status="complete_needs_review",soil7_mixed_output=str(OUT))
    write(statepath,state)
    status("complete",historical=result["historical"],future=result["future"])


if __name__=="__main__":
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            status("failed")
            statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
            state=read(statepath)
            state.update(training_active=False,active_training=None,training_pid=None,
                         soil7_mixed_status="failed")
            write(statepath,state)
        raise
