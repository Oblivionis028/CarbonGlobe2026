"""Full-site AGB residual to age+40 reference, paired with height experiment."""
import os
import shutil
import time
import traceback
from pathlib import Path

import lightgbm as lgb
import numpy as np

from carbonglobe_feedback import ROOT, PROJECT, read, write, sha
from train_0040_chronoresidual_height import Rows, reference, AGES, SCALE, mse

OUT=ROOT/"outputs/P0040_chronoresidual_AGB_full_20261111"
HEIGHT=ROOT/"outputs/P0040_chronoresidual_height_full_v2_20261111"
CACHE=PROJECT/"artifacts/cache/cg_expanded_31ca48c962b56939"
ARCH=PROJECT/"artifacts/releases/20261028_011929_15age_profile_full_archive"
START=time.perf_counter()


def status(stage,**extra):
    v=dict(stage=stage,at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
           elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**extra)
    write(OUT/"progress.json",v)
    print(v,flush=True)


def main():
    OUT.mkdir(exist_ok=False)
    cfg=read(PROJECT/"configs/profile_full.json")
    best=read(ROOT/"outputs/CarbonGlobe_当前最佳公开模型.json")
    height=read(HEIGHT/"results.json")
    assert best["public_score"]==.056 and sha(best["CSV_path"])==best["CSV_sha256"]
    assert height["complete"] and height["P8_preserved"]
    shutil.copy2(__file__,OUT/"source.py")
    train_x=np.load(HEIGHT/"train_features.npy",mmap_mode="r",allow_pickle=False)
    assert train_x.shape==(792210,448) and not train_x.flags.writeable
    datasets={}
    for split,n in (("train",52814),("val",338),("holdout",1000)):
        base=np.load(CACHE/f"{split}_features.npy",mmap_mode="r",allow_pickle=False)
        profile=np.load(ARCH/f"{split}_profile.npy",mmap_mode="r",allow_pickle=False)
        target=np.load(CACHE/f"{split}_target.npy",mmap_mode="r",allow_pickle=False)
        ids=np.load(CACHE/f"{split}_ids.npy",mmap_mode="r",allow_pickle=False)
        assert base.shape==(n*15,416) and profile.shape==(n,30)
        assert target.shape==(n*15,2) and len(ids)==n
        assert not any(z.flags.writeable for z in (base,profile,target,ids))
        datasets[split]=dict(base=base,profile=profile,ref=reference(profile),target=target,ids=ids)
    assert len(np.unique(np.concatenate([d["ids"] for d in datasets.values()])))==54152
    tr,va=datasets["train"],datasets["val"]
    trainrows=Rows(tr["base"],tr["profile"],tr["ref"])
    valrows=Rows(va["base"],va["profile"],va["ref"])
    np.testing.assert_array_equal(train_x[0],trainrows[0].astype("float32"))
    np.testing.assert_array_equal(train_x[-1],trainrows[-1].astype("float32"))
    write(OUT/"protocol.json",dict(train_sites=52814,train_rows=792210,ages=15,
        site_disjoint=True,reused_training_feature_file=str(HEIGHT/"train_features.npy"),
        reused_feature_file_sha256=sha(HEIGHT/"train_features.npy"),
        target="normalized year40 AGB minus normalized same-site age+40 reference AGB",
        reference_uses="year0 states only, no future target",
        future_initial="existing empirical R2 inverse, not organizer confirmed",
        future_labels_used=False,automatic_submission=False,P8_sha256=best["CSV_sha256"]))
    statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
    state=read(statepath)
    state.update(updated_at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
                 training_active=True,active_training=str(OUT),training_pid=os.getpid(),
                 chronoresidual_AGB_status="training")
    write(statepath,state)
    train_y=np.asarray(tr["target"][:,1],dtype="float64")-tr["ref"].reshape(-1,2)[:,1]/SCALE[1]
    val_y=np.asarray(va["target"][:,1],dtype="float64")-va["ref"].reshape(-1,2)[:,1]/SCALE[1]
    params=dict(objective="regression_l2",metric="l2",learning_rate=.05,num_leaves=63,
                min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,
                bagging_freq=1,lambda_l2=1.,num_threads=4,verbosity=-1,
                deterministic=True,force_col_wise=True,seed=20261026)
    write(OUT/"parameters.json",params)
    trainset=lgb.Dataset(train_x,label=train_y,params=params)
    validset=lgb.Dataset(valrows[:len(valrows)],label=val_y,reference=trainset,params=params)
    last=[time.perf_counter()]
    def heartbeat(env):
        if env.iteration==0 or time.perf_counter()-last[0]>=25:
            status("training",round=env.iteration+1,
                   validation_residual_MSE=float(env.evaluation_result_list[0][2]))
            last[0]=time.perf_counter()
    heartbeat.order=20
    status("train_start",sites=52814,rows=792210,features=448)
    model=lgb.train(params,trainset,num_boost_round=1800,valid_sets=[validset],
                    callbacks=[lgb.early_stopping(120,verbose=False),heartbeat])
    model.save_model(str(OUT/"model.txt"),num_iteration=model.best_iteration)
    loaded=lgb.Booster(model_file=str(OUT/"model.txt"))
    np.testing.assert_array_equal(model.predict(valrows[:20]),loaded.predict(valrows[:20]))
    result=dict(complete=False,selected_round=model.best_iteration,model_sha256=sha(OUT/"model.txt"),
                historical={},public_score=None,automatic_submission=False)
    for split in ("val","holdout"):
        d=datasets[split];seq=Rows(d["base"],d["profile"],d["ref"])
        ref=d["ref"].reshape(-1,2)[:,1]/SCALE[1]
        pred=np.empty(len(seq),dtype="float64")
        for lo in range(0,len(seq),4096):
            hi=min(lo+4096,len(seq))
            pred[lo:hi]=np.maximum(ref[lo:hi]+loaded.predict(seq[lo:hi],num_threads=4),0)
        np.save(OUT/f"{split}_AGB_scaled.npy",pred,allow_pickle=False)
        old=np.maximum(np.load(ARCH/f"lgb_seed20261026/profile_{split}_endpoint.npy",
                               mmap_mode="r",allow_pickle=False)[:,1],0)
        truth=np.asarray(d["target"][:,1],dtype="float64")
        result["historical"][split]=dict(new_AGB_MSE=mse(pred,truth),
                                           old_AGB_MSE=mse(old,truth),
                                           age_reference_MSE=mse(ref,truth),
                                           prediction_RMS_difference_vs_old=float(np.sqrt(mse(pred,old))))
        status("historical_checked",split=split,metrics=result["historical"][split])
    future=np.empty(185130,dtype="float64")
    from carbonglobe.data import climate_summary, zip_memmap
    from carbonglobe.profile_data import restore_future, age_profile
    for si,name in enumerate(("ssp126","ssp585")):
        path=Path(cfg["test_dir"])/f"test_{name}.npz"
        test_x,y0=zip_memmap(path,"test_x.npy"),zip_memmap(path,"test_y0.npy")
        for first in range(0,6171,32):
            last=min(first+32,6171)
            initial=restore_future(y0[first:last])
            climate=climate_summary(test_x[first:last])
            base=np.empty((last-first,15,416),dtype="float32")
            base[:,:,:408]=climate[:,None]
            base[:,:,408:415]=initial
            base[:,:,415]=np.log1p(AGES)[None]
            profile=age_profile(initial)
            ref=reference(profile)
            seq=Rows(base.reshape(-1,416),profile,ref)
            p=np.maximum(ref.reshape(-1,2)[:,1]/SCALE[1]+loaded.predict(seq[:len(seq)],num_threads=4),0)
            offset=si*92565+first*15
            future[offset:offset+len(p)]=p
        status("future_predicted",scenario=name)
    assert np.isfinite(future).all() and future.min()>=0
    np.save(OUT/"future_AGB_scaled.npy",future,allow_pickle=False)
    assert sha(HEIGHT/"train_features.npy")==read(OUT/"protocol.json")["reused_feature_file_sha256"]
    assert sha(best["CSV_path"])==best["CSV_sha256"]
    result.update(complete=True,elapsed_seconds=time.perf_counter()-START,
                  future_AGB_range=[float(future.min()),float(future.max())],
                  P8_preserved=True)
    write(OUT/"results.json",result)
    state=read(statepath)
    state.update(updated_at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
                 training_active=False,active_training=None,training_pid=None,
                 chronoresidual_AGB_status="complete_needs_review",chronoresidual_AGB_output=str(OUT))
    write(statepath,state)
    status("complete",results=result)


if __name__=="__main__":
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            status("failed")
            statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
            state=read(statepath)
            state.update(training_active=False,active_training=None,training_pid=None,
                         chronoresidual_AGB_status="failed")
            write(statepath,state)
        raise
