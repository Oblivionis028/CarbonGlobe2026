"""Full-site 15-age profile LightGBM height model omitting only CO2 channels."""
import sys
import time
import shutil
import numpy as np
import lightgbm as lgb
from carbonglobe_feedback import ROOT,PROJECT,read,write,sha

sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts/resilient_v2'))
from carbonglobe.profile_data import tree_features,future_tree_blocks

OUT=ROOT/'outputs/P0040_noCO2_height_full_20261109'
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
SUITE=PROJECT/'artifacts/runs/20261028_011929_15age_profile_full'
ARCH=PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive/lgb_seed20261026'
CO2=np.r_[8:32,144:168,280:304]
SCALE=10.90645

class NoCO2Sequence(lgb.Sequence):
    batch_size=4096
    def __init__(self,base,profile):
        self.base,self.profile=base,profile
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        if isinstance(index,slice):index=np.arange(*index.indices(len(self)))
        x=tree_features(self.base,self.profile,index,'profile')
        if x.ndim==1:x[CO2]=0
        else:x[:,CO2]=0
        return x

def score(pred,truth):
    e=np.maximum(pred,0)-truth
    return float(np.mean(e*e))

def predict_split(model,split):
    base=np.load(CACHE/f'{split}_features.npy',mmap_mode='r',allow_pickle=False)
    profile=np.load(SUITE/f'{split}_profile.npy',mmap_mode='r',allow_pickle=False)
    truth=np.load(CACHE/f'{split}_target.npy',mmap_mode='r',allow_pickle=False)
    pred=np.empty(len(base),dtype='float32')
    for start in range(0,len(base),2040):
        stop=min(start+2040,len(base))
        rows=np.arange(start,stop)
        x=tree_features(base,profile,rows,'profile')
        x[:,CO2]=0
        pred[start:stop]=base[start:stop,408]/SCALE+model.predict(x,num_threads=4)
    old=np.load(ARCH/f'profile_{split}_endpoint.npy',mmap_mode='r',allow_pickle=False)
    np.save(OUT/f'{split}_height_scaled.npy',pred,allow_pickle=False)
    return dict(sites=len(profile),rows=len(base),new_height_MSE=score(pred,truth[:,0]),
                old_height_MSE=score(old[:,0],truth[:,0]),
                new_minus_old_RMS=float(np.sqrt(np.mean((np.maximum(pred,0)-np.maximum(old[:,0],0))**2))),
                new_minus_old_mean=float(np.mean(np.maximum(pred,0)-np.maximum(old[:,0],0))),
                new_zero_fraction=float(np.mean(pred<=0)),old_zero_fraction=float(np.mean(old[:,0]<=0)))

def predict_future(model,cfg):
    out=np.lib.format.open_memmap(OUT/'future_height_scaled.npy',mode='w+',dtype='float32',shape=(185130,))
    old=np.load(ARCH/'profile_future_raw_scaled.npy',mmap_mode='r',allow_pickle=False)
    for scenario,first,base,profile,initial in future_tree_blocks(cfg,size=128):
        x=tree_features(base,profile,np.arange(len(base)),'profile')
        x[:,CO2]=0
        p=initial[:,:,0].reshape(-1)/SCALE+model.predict(x,num_threads=4)
        out[first:first+len(p)]=np.maximum(p,0)
    out.flush()
    diff=np.asarray(out,dtype='float64')-np.maximum(np.asarray(old[:,0],dtype='float64'),0)
    return dict(rows=len(out),new_minus_old_RMS=float(np.sqrt(np.mean(diff*diff))),
                new_minus_old_mean=float(np.mean(diff)),new_zero_fraction=float(np.mean(out==0)),
                old_zero_fraction=float(np.mean(old[:,0]<=0)))

def main():
    OUT.mkdir(exist_ok=False)
    start=time.perf_counter()
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.056 and sha(best['CSV_path'])==best['CSV_sha256']
    train_base=np.load(CACHE/'train_features.npy',mmap_mode='r',allow_pickle=False)
    train_profile=np.load(SUITE/'train_profile.npy',mmap_mode='r',allow_pickle=False)
    train_truth=np.load(CACHE/'train_target.npy',mmap_mode='r',allow_pickle=False)
    val_base=np.load(CACHE/'val_features.npy',mmap_mode='r',allow_pickle=False)
    val_profile=np.load(SUITE/'val_profile.npy',mmap_mode='r',allow_pickle=False)
    val_truth=np.load(CACHE/'val_target.npy',mmap_mode='r',allow_pickle=False)
    assert len(train_profile)==52814 and train_base.shape==(792210,416)
    assert val_base.shape==(5070,416) and not train_base.flags.writeable
    label=np.asarray(train_truth[:,0],dtype='float64')-np.asarray(train_base[:,408],dtype='float64')/SCALE
    val_label=np.asarray(val_truth[:,0],dtype='float64')-np.asarray(val_base[:,408],dtype='float64')/SCALE
    val_x=tree_features(val_base,val_profile,np.arange(len(val_base)),'profile')
    val_x[:,CO2]=0
    params=dict(objective='regression_l2',metric='l2',learning_rate=.05,num_leaves=63,
                min_data_in_leaf=50,max_bin=127,feature_fraction=1.,bagging_fraction=.9,
                bagging_freq=1,lambda_l2=1.,num_threads=4,verbosity=-1,
                deterministic=True,force_col_wise=True,seed=20261026)
    sequence=NoCO2Sequence(train_base,train_profile)
    train=lgb.Dataset(sequence,label=label,params=params)
    val=lgb.Dataset(val_x,label=val_label,reference=train,params=params)
    last=[time.perf_counter()]
    def progress(env):
        now=time.perf_counter()
        if env.iteration==0 or now-last[0]>=50:
            record=dict(stage='training',iteration=env.iteration+1,
                        val_growth_MSE=float(env.evaluation_result_list[0][2]),
                        elapsed_seconds=now-start,sites=52814,ages=15)
            write(OUT/'progress.json',record)
            print(record,flush=True)
            last[0]=now
    progress.order=20
    model=lgb.train(params,train,num_boost_round=1500,valid_sets=[val],
                    callbacks=[lgb.early_stopping(100,verbose=False),progress])
    selected_iteration=int(model.best_iteration)
    model.save_model(str(OUT/'model.txt'),num_iteration=selected_iteration)
    model=lgb.Booster(model_file=str(OUT/'model.txt'))
    historical={split:predict_split(model,split) for split in ('val','holdout')}
    future=predict_future(model,read(PROJECT/'configs/profile_full.json'))
    result=dict(training_sites=52814,ages=15,train_rows=792210,
                single_change='remove 24 CO2 channels from mean/trend/seasonal_SD',
                removed_feature_indices=CO2.tolist(),parameters=params,
                best_iteration=selected_iteration,model_sha256=sha(OUT/'model.txt'),
                historical=historical,future=future,elapsed_seconds=time.perf_counter()-start,
                P8_sha256=best['CSV_sha256'],future_truth_used=False,
                candidate_created=False,automatic_submission=False,raw_data_modified=False)
    write(OUT/'results.json',result)
    write(OUT/'progress.json',dict(stage='complete',elapsed_seconds=result['elapsed_seconds']))
    shutil.copy2(__file__,OUT/'source.py')
    assert sha(best['CSV_path'])==best['CSV_sha256']
    print({'stage':'complete','seconds':result['elapsed_seconds'],'historical':historical,'future':future},flush=True)

if __name__=='__main__':main()
