"""Full-site CT20 ablation with explicit origin and thus actual forest ages.

No network, no future labels, no source-array writes, no automatic submission.
"""
import gc,os,shutil,time,traceback
from pathlib import Path
import numpy as np
from catboost import CatBoostRegressor,Pool
import train_0040_catboost_transition as ct
from carbonglobe_feedback import ROOT,read,write,sha

OUT=ROOT/'outputs/P0040_CT20_age_full_20261107'
WINDOW=20
START=time.perf_counter()

def status(stage,**kw):
    v=dict(stage=stage,updated_at=ct.now(),elapsed_seconds=time.perf_counter()-START,pid=os.getpid(),**kw)
    write(OUT/'progress.json',v);print(v,flush=True)

def features(state,climate,static,origin=0):
    assert climate.shape[1:]==(20,7) and state.shape[1:]==(15,2)
    c=np.asarray(climate[:,:,ct.KEEP],dtype='float32')
    x=np.c_[np.asarray(state,dtype='float32').reshape(-1,30),static,
        c.mean(1,dtype='float64'),c.std(1,dtype='float64'),c[:,-1]-c[:,0],np.full(len(state),origin/40.)].astype('float32')
    assert x.shape==(len(state),56) and np.isfinite(x).all()
    return x

def rollout(model,d,trees):
    out=np.empty((d['count'],15,2),dtype='float64')
    for lo in range(0,len(out),512):
        hi=min(lo+512,len(out));state=np.array(d['state'][lo:hi,:,0],dtype='float64')
        for t in (0,20):
            x=features(state,d['climate'][lo:hi,t:t+20],d['static'][lo:hi],origin=t)
            state=np.maximum(state+model.predict(x,ntree_end=trees,thread_count=4).reshape(-1,15,2),0)
        out[lo:hi]=state
    assert np.isfinite(out).all() and out.min()>=0
    return out

def main():
    OUT.mkdir(exist_ok=False)
    data={s:ct.data(s) for s in ('train','val','holdout','future')}
    n=data['train']['count'];assert n==52814
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json');assert sha(best['CSV_path'])==best['CSV_sha256']
    protocol=dict(created_at=ct.now(),sites=n,ages=15,trajectories=n*15,window_years=20,
        origins=list(range(21)),training_rows=n*21,joint_outputs=30,features=56,
        target='normalized Y[t+20]-Y[t]; all sites and all15 ages at every origin',
        supervision_years=list(range(20,41)),earlier_years='input states, not output labels',
        inference='two sequential20-year predictions from a single supplied initial state',
        feature_policy='same CT5 30state+7soil+18climate summaries, noCO2, no uncertain5initial fields',
        only_change_vs_CT20='add origin/40 to identify actual ages AGES+origin; all other training settings held fixed',
        selection='338-site free40-year endpoint MSE;1000-site historical check never selects trees',
        initial_policy='empirical R2 H/AGB, not officially confirmed',
        no_new_blind_validation=True,automatic_submission=False,expected_public_score=None,
        source_sha256=sha(__file__),helper_sha256=sha(ct.__file__))
    write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
    shutil.copy2(ct.__file__,OUT/'CT5_helper.py');write(OUT/'baseline_pointer.json',best)
    x=np.lib.format.open_memmap(OUT/'training_X.npy',mode='w+',dtype='float32',shape=(n*21,56))
    y=np.lib.format.open_memmap(OUT/'training_delta.npy',mode='w+',dtype='float32',shape=(n*21,30))
    d=data['train'];status('preparing_all_windows')
    for t in range(21):
        sl=slice(t*n,(t+1)*n)
        before=np.asarray(d['state'][:,:,t],dtype='float32')
        x[sl]=features(before,d['climate'][:,t:t+20],d['static'],origin=t)
        y[sl]=(np.asarray(d['state'][:,:,t+20],dtype='float64')-before).reshape(n,30)
    x.flush();y.flush()
    for t in (0,10,20):
        np.testing.assert_array_equal(x[t*n:t*n+4,:30],d['state'][:4,:,t].reshape(4,30))
        np.testing.assert_allclose(x[t*n:t*n+4,:30]+y[t*n:t*n+4],
            d['state'][:4,:,t+20].reshape(4,30),atol=2e-7,rtol=1e-7)
    altered=np.array(d['climate'][:4,:20]);altered[:,:,5]+=1e6
    np.testing.assert_array_equal(features(d['state'][:4,:,0],altered,d['static'][:4]),x[:4])
    write(OUT/'engineering.json',dict(window_endpoints_checked=True,CO2_invariance=True,
        sites=n,origins=21,all15ages_joint=True,source_arrays_readonly=True))
    params=dict(loss_function='MultiRMSE',iterations=4000,depth=7,learning_rate=.04,l2_leaf_reg=10.,
        random_seed=20261102,task_type='GPU',devices='0',gpu_ram_part=.63,thread_count=4,
        bootstrap_type='No',border_count=64,use_best_model=False,verbose=200,metric_period=100,
        train_dir=str(OUT/'logs'),allow_writing_files=True,save_snapshot=True,snapshot_interval=60)
    write(OUT/'parameters.json',params)
    sp=ROOT/'outputs/24小时冲刺_当前任务.json';s=read(sp)
    s.update(training_active=True,active_training=str(OUT),training_pid=os.getpid());write(sp,s)
    status('training',rounds=4000,rows=n*21)
    model=CatBoostRegressor(**params);began=time.perf_counter();model.fit(Pool(x,y))
    seconds=time.perf_counter()-began;model.save_model(str(OUT/'model.cbm'))
    del x,y;gc.collect();curve=[];bestn=None;bestscore=float('inf')
    for trees in [100,250]+list(range(500,4001,500)):
        p=rollout(model,data['val'],trees);m=ct.metrics(p,data['val']['state'][:,:,40])
        curve.append(dict(trees=trees,**m));write(OUT/'validation_curve.json',curve)
        if m['MSE']<bestscore:bestscore=m['MSE'];bestn=trees
        status('selecting_by_free40',trees=trees,**m)
    write(OUT/'selection.json',dict(selected_trees=bestn,stored_trees=4000,inference_requires_ntree_end=True))
    restored=CatBoostRegressor();restored.load_model(str(OUT/'model.cbm'))
    probe=features(data['val']['state'][:8,:,0],data['val']['climate'][:8,:20],data['val']['static'][:8])
    np.testing.assert_array_equal(model.predict(probe,ntree_end=bestn),restored.predict(probe,ntree_end=bestn))
    result=dict(selected_trees=bestn,training_seconds=seconds,model_sha256=sha(OUT/'model.cbm'),
        sites=n,ages=15,origin_count=21,historical={},future_public_score=None,automatic_submission=False)
    for split in ('val','holdout','future'):
        p=rollout(restored,data[split],bestn)
        np.save(OUT/(split+'_scaled.npy'),p.reshape(-1,2),allow_pickle=False)
        if split!='future':result['historical'][split]=ct.metrics(p,data[split]['state'][:,:,40])
        status('predicted',split=split)
    assert sha(best['CSV_path'])==best['CSV_sha256']
    result.update(best0056_preserved=True,complete=True,total_seconds=time.perf_counter()-START)
    write(OUT/'results.json',result)
    s=read(sp);s.update(training_active=False,active_training=None,CT20_age_status='complete',CT20_age_output=str(OUT));write(sp,s)
    status('complete',results=result)

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed')
        raise
