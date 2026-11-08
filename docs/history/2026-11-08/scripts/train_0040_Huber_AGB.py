"""Full-site robust-loss AGB comparison, selected by the competition's L2 metric."""
import os,sys,time,traceback,shutil
import lightgbm as lgb
import numpy as np
from carbonglobe_feedback import ROOT,PROJECT,read,write,sha

sys.path.insert(0,str(PROJECT/"src"))
sys.path.insert(0,str(PROJECT/"scripts/resilient_v2"))
from carbonglobe.profile_lgb import ContextSequence
from carbonglobe.profile_data import tree_features

OUT=ROOT/"outputs/P0040_Huber_AGB_full_20261108"
CACHE=PROJECT/"artifacts/cache/cg_expanded_31ca48c962b56939"
ARCH=PROJECT/"artifacts/releases/20261028_011929_15age_profile_full_archive"
EXT=PROJECT/"artifacts/releases/P0040_EXT_profile_full_20261108"
START=time.perf_counter();SCALE=3.39567


def status(stage,**kw):
    d=dict(stage=stage,updated_at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
           elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**kw)
    write(OUT/"progress.json",d);print(d,flush=True)


def main():
    OUT.mkdir(exist_ok=False)
    best=read(ROOT/"outputs/CarbonGlobe_当前最佳公开模型.json")
    assert best["public_score"]==.056 and sha(best["CSV_path"])==best["CSV_sha256"]
    data={}
    for split,sites in (("train",52814),("val",338),("holdout",1000)):
        x=np.load(CACHE/f"{split}_features.npy",mmap_mode="r")
        p=np.load(ARCH/f"{split}_profile.npy",mmap_mode="r")
        y=np.load(CACHE/f"{split}_target.npy",mmap_mode="r")
        assert x.shape==(sites*15,416) and p.shape==(sites,30) and y.shape==(sites*15,2)
        assert not any(a.flags.writeable for a in (x,p,y))
        data[split]=(x,p,y)
    write(OUT/"protocol.json",dict(train_sites=52814,train_rows=792210,features=446,
        comparison_model_sha256=sha(EXT/"profile_agb.txt"),
        only_change="AGB LightGBM objective huber alpha=0.9 instead of l2",
        validation_and_early_stopping_metric="l2 in scaled AGB delta",
        target="scaled year40 AGB minus scaled known year0 AGB",
        same_training_and_validation_splits=True,public_score=None,
        future_labels_used=False,automatic_submission=False))
    shutil.copy2(__file__,OUT/"source.py")
    statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
    state=read(statepath);state.update(training_active=True,active_training=str(OUT),
        training_pid=os.getpid(),Huber_AGB_status="training");write(statepath,state)
    tr,va=data["train"],data["val"]
    seq=ContextSequence(tr[0],tr[1],"profile")
    y=np.asarray(tr[2][:,1],dtype="float64")-np.asarray(tr[0][:,409],dtype="float64")/SCALE
    vx=tree_features(va[0],va[1],np.arange(len(va[0])),"profile")
    vy=np.asarray(va[2][:,1],dtype="float64")-np.asarray(va[0][:,409],dtype="float64")/SCALE
    params=dict(objective="huber",alpha=.9,metric="l2",learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,
        bagging_freq=1,lambda_l2=1.,num_threads=4,verbosity=-1,
        deterministic=True,force_col_wise=True,seed=20261026)
    write(OUT/"parameters.json",params)
    ds=lgb.Dataset(seq,label=y,params=params);vs=lgb.Dataset(vx,label=vy,reference=ds,params=params)
    last=[time.perf_counter()]
    def heartbeat(env):
        if time.perf_counter()-last[0]>=25 or env.iteration==0:
            status("training_round",iteration=env.iteration+1,
                   val_delta_L2=float(env.evaluation_result_list[0][2]))
            last[0]=time.perf_counter()
    heartbeat.order=20
    status("training",rows=792210,max_trees=3000)
    started=time.perf_counter()
    model=lgb.train(params,ds,num_boost_round=3000,valid_sets=[vs],
                    callbacks=[lgb.early_stopping(100,verbose=False),heartbeat])
    seconds=time.perf_counter()-started
    model.save_model(str(OUT/"model.txt"),num_iteration=model.best_iteration)
    loaded=lgb.Booster(model_file=str(OUT/"model.txt"))
    np.testing.assert_array_equal(model.predict(vx[:16]),loaded.predict(vx[:16]))
    report=dict(complete=False,trees=loaded.current_iteration(),training_seconds=seconds,
                model_sha256=sha(OUT/"model.txt"),historical={},public_score=None,
                automatic_submission=False)
    for split in ("val","holdout"):
        x,p,t=data[split]
        pred=np.empty(len(x),dtype="float64")
        for first in range(0,len(x),4096):
            lastrow=min(first+4096,len(x))
            feat=tree_features(x,p,np.arange(first,lastrow),"profile")
            pred[first:lastrow]=np.maximum(np.asarray(x[first:lastrow,409],dtype="float64")/SCALE+
                loaded.predict(feat,num_threads=4),0)
        np.save(OUT/f"{split}_AGB_scaled.npy",pred,allow_pickle=False)
        old=np.load(EXT/f"{split}_scaled.npy",mmap_mode="r")[:,1]
        truth=np.asarray(t[:,1],dtype="float64")
        report["historical"][split]=dict(L2_3000_MSE=float(np.mean((old-truth)**2)),
                                         Huber_MSE=float(np.mean((pred-truth)**2)))
        status("predicted",split=split)
    assert sha(best["CSV_path"])==best["CSV_sha256"]
    report.update(complete=True,total_seconds=time.perf_counter()-START,best_preserved=True)
    write(OUT/"results.json",report)
    state=read(statepath);state.update(training_active=False,active_training=None,
        training_pid=None,Huber_AGB_status="complete_needs_review",Huber_AGB_output=str(OUT));write(statepath,state)
    status("complete",results=report)


if __name__=="__main__":
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            status("failed")
        raise
