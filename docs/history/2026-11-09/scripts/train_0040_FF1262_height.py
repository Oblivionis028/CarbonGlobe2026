"""Full-site height LightGBM with 40-year environmental fingerprints."""
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import lightgbm as lgb
import numpy as np
from carbonglobe_feedback import ROOT,PROJECT,read,write,sha

sys.path.insert(0,str(PROJECT/"src"))
sys.path.insert(0,str(PROJECT/"scripts/resilient_v2"))
from carbonglobe.data import zip_memmap
from carbonglobe.profile_data import restore_future,age_profile

OUT=ROOT/"outputs/P0040_FF1262_height_full_20261109"
PREVIOUS=ROOT/"outputs/P0040_FF1262_AGB_full_20261108"
CACHE=PROJECT/"artifacts/cache/cg_expanded_31ca48c962b56939"
ARCH=PROJECT/"artifacts/releases/20261028_011929_15age_profile_full_archive"
SCALE=10.90645
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
START=time.perf_counter()


def status(stage,**kw):
    value=dict(stage=stage,updated_at=__import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
               elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**kw)
    write(OUT/"progress.json",value);print(value,flush=True)


def fingerprint(x):
    """Nine annual/decadal summaries of each of 136 forcing channels."""
    x=np.asarray(x,dtype="float32")
    assert x.ndim==4 and x.shape[1:]==(40,12,136)
    annual=x.mean(axis=2,dtype="float64")
    years=np.arange(40,dtype="float64")-19.5
    early=annual[:,:5].mean(axis=1)
    late=annual[:,-5:].mean(axis=1)
    parts=[annual.mean(axis=1),annual.std(axis=1),
           (annual*years[None,:,None]).sum(axis=1)/(years@years),late]
    parts.extend(annual[:,j:j+10].mean(axis=1) for j in range(0,40,10))
    parts.append(np.clip((late-early)/(np.abs(early)+1e-6),-10,10))
    result=np.concatenate(parts,axis=1).astype("float32")
    assert result.shape==(len(x),1224) and np.isfinite(result).all()
    return result


def climate_arrays(cfg):
    counts=dict(train=52814,val=338,holdout=1000,future=12342)
    if all((PREVIOUS/f"{split}_fingerprints.npy").exists() for split in counts):
        reused={}
        for split,count in counts.items():
            a=np.load(PREVIOUS/f"{split}_fingerprints.npy",mmap_mode="r")
            assert a.shape==(count,1224) and a.dtype==np.float32 and not a.flags.writeable
            assert np.isfinite(a).all()
            reused[split]=a
            status("features_reused",split=split,sites=count)
        return reused
    historical=np.load(PROJECT/"data/carbonglobe/data_global/glob_X_fea.npy",mmap_mode="r")
    assert historical.shape==(54152,40,12,136) and not historical.flags.writeable
    future=[zip_memmap(Path(cfg["test_dir"])/f"test_{name}.npz","test_x.npy")
            for name in ("ssp126","ssp585")]
    assert all(a.shape==(6171,40,12,136) and not a.flags.writeable for a in future)
    result={}
    for split,count in counts.items():
        path=OUT/f"{split}_fingerprints.npy"
        mm=np.lib.format.open_memmap(path,mode="w+",dtype="float32",shape=(count,1224))
        ids=None if split=="future" else np.load(CACHE/f"{split}_ids.npy",mmap_mode="r")
        for first in range(0,count,64):
            last=min(first+64,count)
            if split=="future":
                if first<6171<last:
                    data=np.concatenate((np.asarray(future[0][first:6171]),
                                         np.asarray(future[1][:last-6171])),axis=0)
                else:
                    scenario=first//6171
                    data=np.asarray(future[scenario][first-scenario*6171:last-scenario*6171])
            else:
                data=np.asarray(historical[ids[first:last]])
            mm[first:last]=fingerprint(data)
            if first%8192==0:status("features",split=split,sites_done=last,sites_total=count)
        mm.flush()
        result[split]=np.load(path,mmap_mode="r")
        status("features_complete",split=split,sites=count)
    return result


class Rows(lgb.Sequence):
    batch_size=4096
    def __init__(self,site_climate,base,profile):
        self.site_climate,self.base,self.profile=site_climate,base,profile
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        scalar=np.ndim(index)==0 and not isinstance(index,slice)
        if isinstance(index,slice):index=np.arange(*index.indices(len(self)))
        r=np.asarray(index,dtype="int64").reshape(-1)
        x=np.c_[self.site_climate[r//15],self.base[r,408:416],self.profile[r//15]]
        assert x.shape==(len(r),1262)
        x=x.astype("float64")
        return x[0] if scalar else x


def metric(p,t):return float(np.mean((np.maximum(p,0)-t)**2))


def main():
    OUT.mkdir(exist_ok=False)
    cfg=read(PROJECT/"configs/profile_full.json")
    best=read(ROOT/"outputs/CarbonGlobe_当前最佳公开模型.json")
    assert best["public_score"]==.056 and sha(best["CSV_path"])==best["CSV_sha256"]
    old=ARCH/"lgb_seed20261026/profile_height.txt"
    assert old.exists()
    write(OUT/"protocol.json",dict(training_sites=52814,training_rows=792210,all_ages=15,
        target="normalized year40 height minus known normalized year0 height",
        only_feature_change="replace 408 old climate summaries with 1224 nine-part annual/decadal summaries",
        retained_features="own seven initial states, log1p(age), 30 initial age-profile values",
        source_idea="https://www.kaggle.com/code/giswlh/forestcast-climate-fingerprints-lightgbm",
        fingerprint_cache_from_failed_interface_run=str(PREVIOUS),
        implementation="independent local implementation; public notebook cells were read, not executed",
        same_old_LightGBM_parameters=True,reference_old_model_sha256=sha(old),
        future_initial_policy="empirical R2, still not organizer-confirmed",no_future_labels=True,
        automatic_submission=False,public_score=None))
    shutil.copy2(__file__,OUT/"source.py")
    statepath=ROOT/"outputs/24小时冲刺_当前任务.json"
    state=read(statepath);state.update(training_active=True,active_training=str(OUT),training_pid=os.getpid(),
        FF1262_height_status="features");write(statepath,state)
    climate=climate_arrays(cfg)
    datasets={}
    for split in ("train","val","holdout"):
        datasets[split]=dict(base=np.load(CACHE/f"{split}_features.npy",mmap_mode="r"),
            profile=np.load(ARCH/f"{split}_profile.npy",mmap_mode="r"),
            target=np.load(CACHE/f"{split}_target.npy",mmap_mode="r"))
    tr=datasets["train"];va=datasets["val"]
    assert len(tr["base"])==792210 and tr["profile"].shape==(52814,30)
    trainrows=Rows(climate["train"],tr["base"],tr["profile"])
    y=np.asarray(tr["target"][:,0],dtype="float64")-np.asarray(tr["base"][:,408],dtype="float64")/SCALE
    vx=Rows(climate["val"],va["base"],va["profile"])[slice(0,5070)]
    vy=np.asarray(va["target"][:,0],dtype="float64")-np.asarray(va["base"][:,408],dtype="float64")/SCALE
    params=dict(objective="regression_l2",metric="l2",learning_rate=.05,num_leaves=63,
        min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,bagging_freq=1,
        lambda_l2=1.,num_threads=4,verbosity=-1,deterministic=True,force_col_wise=True,seed=20261026)
    write(OUT/"parameters.json",params)
    status("training",rows=792210,features=1262)
    state=read(statepath);state.update(FF1262_height_status="training");write(statepath,state)
    trainset=lgb.Dataset(trainrows,label=y,params=params)
    validset=lgb.Dataset(vx,label=vy,reference=trainset,params=params)
    start=time.perf_counter()
    model=lgb.train(params,trainset,num_boost_round=1500,valid_sets=[validset],
                    callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(100)])
    seconds=time.perf_counter()-start
    model.save_model(str(OUT/"model.txt"),num_iteration=model.best_iteration)
    loaded=lgb.Booster(model_file=str(OUT/"model.txt"))
    np.testing.assert_array_equal(model.predict(vx[:16]),loaded.predict(vx[:16]))
    result=dict(complete=False,best_iteration=model.best_iteration,training_seconds=seconds,
        model_sha256=sha(OUT/"model.txt"),historical={},public_score=None,automatic_submission=False)
    for split in ("val","holdout"):
        d=datasets[split]
        n=len(d["base"])
        seq=Rows(climate[split],d["base"],d["profile"])
        p=np.empty(n,dtype="float64")
        for first in range(0,n,4096):
            last=min(first+4096,n)
            p[first:last]=np.maximum(np.asarray(d["base"][first:last,408],dtype="float64")/SCALE+
                loaded.predict(seq[slice(first,last)],num_threads=4),0)
        np.save(OUT/f"{split}_height_scaled.npy",p,allow_pickle=False)
        oldp=np.maximum(np.load(ARCH/f"lgb_seed20261026/profile_{split}_endpoint.npy",mmap_mode="r")[:,0],0)
        truth=np.asarray(d["target"][:,0],dtype="float64")
        result["historical"][split]=dict(new_height_MSE=metric(p,truth),old_height_MSE=metric(oldp,truth))
        status("predicted",split=split)
    future=np.empty(185130,dtype="float64")
    for si,name in enumerate(("ssp126","ssp585")):
        path=Path(cfg["test_dir"])/f"test_{name}.npz"
        y0=zip_memmap(path,"test_y0.npy")
        for first in range(0,6171,32):
            last=min(first+32,6171)
            initial=restore_future(y0[first:last])
            profile=age_profile(initial)
            own=np.empty((last-first,15,8),dtype="float32")
            own[:,:,:7]=initial
            own[:,:,7]=np.log1p(AGES)[None]
            features=np.c_[np.repeat(climate["future"][si*6171+first:si*6171+last],15,axis=0),
                own.reshape(-1,8),np.repeat(profile,15,axis=0)]
            assert features.shape==((last-first)*15,1262)
            pred=np.maximum(initial[:,:,0].reshape(-1)/SCALE+loaded.predict(features,num_threads=4),0)
            offset=si*92565+first*15
            future[offset:offset+len(pred)]=pred
        status("predicted",split=name)
    np.save(OUT/"future_height_scaled.npy",future,allow_pickle=False)
    assert sha(best["CSV_path"])==best["CSV_sha256"]
    result.update(complete=True,total_seconds=time.perf_counter()-START,best_preserved=True)
    write(OUT/"results.json",result)
    state=read(statepath);state.update(training_active=False,active_training=None,training_pid=None,
        FF1262_height_status="complete_needs_review",FF1262_height_output=str(OUT));write(statepath,state)
    status("complete",results=result)


if __name__=="__main__":
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            status("failed")
        raise
