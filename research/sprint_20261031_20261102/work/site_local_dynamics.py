"""SLD1: full-site regularized local annual dynamics, CPU-only.

Each site learns annual H/AGB changes, shrunk toward one shared model.  The
20->40 temporal check never fits labels after year20. A separate final fit
uses all40 annual transitions on all52,814 training sites. Original arrays
are read-only; no Kaggle client and no automatic submission.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,csv,hashlib,importlib.util,json,math,os,shutil,time,traceback
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
RAW=PROJECT/'data/carbonglobe/data_global/glob_X_fea.npy'
OUT=ROOT/'outputs/SLD1_full_20261102'
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype='float64')
SCALE=np.array([10.90645,3.39567],dtype='float64')
N=52814;P=22;BLOCK=256
LAMBDA_GLOBAL=.005;LAMBDA_SITE=.05

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False);assert not a.flags.writeable;return a
def status(stage,**extra):
    value={'at':now(),'output':str(OUT),'stage':stage,'training_active':stage in ('annual_preparation','fitting'),**extra}
    write(OUT/'progress.json',value);write(ROOT/'outputs/SLD1_current.json',value)
    print(json.dumps(value,ensure_ascii=True),flush=True)

def annual(x):
    hourly=x[...,33:129].reshape(*x.shape[:3],24,4)
    values=np.stack([x[...,0].mean(2),x[...,1].mean(2),
       hourly[...,0].mean((2,3)),hourly[...,2].mean((2,3)),
       hourly[...,3].mean((2,3)),x[...,8:32].mean((2,3)),
       x[...,0].max(2)-x[...,0].min(2)],axis=-1)
    return np.asarray(values,dtype='float32')

def design(state,climate,static,ages):
    # state B,15,T,2; climate B,T,7; static B,7; ages 15,T
    b,a,t,_=state.shape;h=state[...,0];agb=state[...,1]
    c=np.broadcast_to(climate[:,None],(b,a,t,7))
    fixed=np.broadcast_to(static[:,None,None],(b,a,t,7))
    logage=np.broadcast_to(np.log1p(ages)[None]/math.log(541.),(b,a,t))
    invage=np.broadcast_to(1./(ages[None]+5.),(b,a,t))
    result=np.concatenate([np.ones((b,a,t,1)),state,logage[...,None],invage[...,None],c,fixed,
        (h*c[...,0])[...,None],(agb*c[...,0])[...,None],(agb*c[...,1])[...,None]],axis=-1)
    assert result.shape==(b,a,t,P) and np.isfinite(result).all()
    return result

def prepare_arrays(raw,ids):
    for split in ('train','val','holdout'):
        n=len(ids[split]);dest=np.lib.format.open_memmap(OUT/(split+'_annual.npy'),mode='w+',dtype='float32',shape=(n,40,7))
        static=np.empty((n,7),dtype='float32')
        for a in range(0,n,BLOCK):
            b=min(a+BLOCK,n);x=np.array(raw[ids[split][a:b]],dtype='float32')
            dest[a:b]=annual(x);static[a:b]=x[:,0,0,129:136]
            if a==0:
                np.testing.assert_allclose(dest[0,0,0],x[0,0,:,0].mean(),rtol=1e-6,atol=1e-5)
                np.testing.assert_array_equal(static[0],raw[ids[split][0],0,0,129:136])
            if (a//BLOCK)%40==0:status('annual_preparation',split=split,completed=b,total=n)
        dest.flush();del dest;np.save(OUT/(split+'_static.npy'),static,allow_pickle=False)
        status('annual_ready',split=split,sites=n)
    # Fit normalization only on the early historical input window, for both
    # fits. No late labels enter the temporal check through preprocessing.
    early=np.asarray(mmap(OUT/'train_annual.npy')[:,:20],dtype='float64')
    fixed=np.asarray(mmap(OUT/'train_static.npy'),dtype='float64')
    stats={'clim_mean':early.mean((0,1)),'clim_std':np.maximum(early.std((0,1)),1e-6),
           'static_mean':fixed.mean(0),'static_std':np.maximum(fixed.std(0),1e-6)}
    np.savez(OUT/'normalization.npz',**stats)
    return stats

def normalized(split,stats):
    c=(np.asarray(mmap(OUT/(split+'_annual.npy')),dtype='float64')-stats['clim_mean'])/stats['clim_std']
    st=(np.asarray(mmap(OUT/(split+'_static.npy')),dtype='float64')-stats['static_mean'])/stats['static_std']
    return c,st

def fit_models(ys,clim,static):
    accum={}
    for years in (20,40):
        accum[years]={'xx':np.lib.format.open_memmap(OUT/f'local_xx_{years}.npy',mode='w+',dtype='float64',shape=(N,P,P)),
                      'xy':np.lib.format.open_memmap(OUT/f'local_xy_{years}.npy',mode='w+',dtype='float64',shape=(N,P,2)),
                      'sum_xx':np.zeros((P,P)),'sum_xy':np.zeros((P,2))}
    for a in range(0,N,BLOCK):
        b=min(a+BLOCK,N)
        y=np.asarray(ys[a:b,:,:,:2],dtype='float64')/SCALE
        f=design(y[:,:,:40],clim[a:b],static[a:b],AGES[:,None]+np.arange(40)[None])
        delta=y[:,:,1:]-y[:,:,:-1]
        for years in (20,40):
            X=f[:,:,:years].reshape(b-a,15*years,P);target=delta[:,:,:years].reshape(b-a,15*years,2)
            xx=X.transpose(0,2,1)@X/(15*years);xy=X.transpose(0,2,1)@target/(15*years)
            acc=accum[years];acc['xx'][a:b]=xx;acc['xy'][a:b]=xy
            acc['sum_xx']+=xx.sum(0);acc['sum_xy']+=xy.sum(0)
        if (a//BLOCK)%40==0:status('fitting',completed=a+(b-a),total=N,all15ages=True,all40transitions_final=True)
    penalty=np.eye(P);penalty[0,0]=.2
    fits={}
    for years,acc in accum.items():
        acc['xx'].flush();acc['xy'].flush()
        beta=np.linalg.solve(acc['sum_xx']/N+LAMBDA_GLOBAL*penalty,acc['sum_xy']/N)
        local=np.lib.format.open_memmap(OUT/f'local_coef_{years}.npy',mode='w+',dtype='float64',shape=(N,P,2))
        for a in range(0,N,BLOCK):
            b=min(a+BLOCK,N)
            local[a:b]=np.linalg.solve(acc['xx'][a:b]+LAMBDA_SITE*penalty,
                                       acc['xy'][a:b]+LAMBDA_SITE*penalty@beta)
        local.flush();np.save(OUT/f'global_coef_{years}.npy',beta,allow_pickle=False)
        fits[years]={'global':beta,'local':mmap(OUT/f'local_coef_{years}.npy')}
        status('fit_complete',fitted_years=years,sites=N,rows=N*15*years,coefficient_finite=bool(np.isfinite(local).all()))
    return fits

def rollout(initial,climate,static,coef,origin):
    state=np.asarray(initial,dtype='float64').copy()
    for k in range(climate.shape[1]):
        f=design(state[:,:,None],climate[:,k:k+1],static,AGES[:,None]+origin+k)[:,:,0]
        delta=np.einsum('bap,bpo->bao',f,coef,optimize=True) if coef.ndim==3 else f@coef
        state=np.maximum(state+delta,0.)
        if not np.isfinite(state).all():raise FloatingPointError('Nonfinite unconstrained annual rollout')
    return state

def reference(initial,origin,horizon):
    grid=np.log(AGES+origin);wanted=np.log(AGES+origin+horizon)
    hi=np.searchsorted(grid,wanted).clip(1,14);lo=hi-1
    weight=((wanted-grid[lo])/(grid[hi]-grid[lo])).clip(0,1)
    return initial[:,lo]*(1-weight[None,:,None])+initial[:,hi]*weight[None,:,None]

def metric(pred,truth):
    values=((np.asarray(pred,dtype='float64')-np.asarray(truth,dtype='float64'))**2).mean((0,1))
    return {'total_mse':float(values.mean()),'target_mse':values.tolist()}

def temporal_check(ys,fits,stats):
    results={}
    mapping=mmap(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy')
    confident=mmap(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy').astype(bool)
    mapped=mapping[confident]
    for split in ('train','val','holdout'):
        ids=mmap(CACHE/(split+'_ids.npy'));n=len(ids);clim,static=normalized(split,stats)
        prediction=np.empty((n,15,2));global_prediction=np.empty_like(prediction)
        for a in range(0,n,BLOCK):
            b=min(a+BLOCK,n);initial=np.asarray(ys[split][a:b,:,20,:2],dtype='float64')/SCALE
            global_prediction[a:b]=rollout(initial,clim[a:b,20:],static[a:b],fits[20]['global'],20)
            if split=='train':prediction[a:b]=rollout(initial,clim[a:b,20:],static[a:b],fits[20]['local'][a:b],20)
            else:prediction[a:b]=global_prediction[a:b]
        initial=np.asarray(ys[split][:,:,20,:2],dtype='float64')/SCALE
        truth=np.asarray(ys[split][:,:,40,:2],dtype='float64')/SCALE
        ref=reference(initial,20,20);mask=np.isin(ids,mapped)
        results[split]={'evaluation':'time20->40; local coefficients only for train sites; no late labels fitted',
           'sites':n,'local_or_global':metric(prediction,truth),'global_only':metric(global_prediction,truth),
           'persistence':metric(initial,truth),'age_reference':metric(ref,truth),
           'matched_sites':int(mask.sum()),'matched_local_or_global':metric(prediction[mask],truth[mask]),
           'matched_age_reference':metric(ref[mask],truth[mask])}
        np.save(OUT/(split+'_temporal20_prediction.npy'),prediction,allow_pickle=False)
        status('temporal_check_complete',split=split,metrics=results[split])
    r=results['train'];p=r['local_or_global'];baseline=min(r['global_only']['total_mse'],r['age_reference']['total_mse'])
    overall=p['total_mse']<=.95*baseline
    target=np.all(np.array(p['target_mse'])<=1.02*np.array(r['age_reference']['target_mse']))
    matched=r['matched_local_or_global']['total_mse']<=.95*r['matched_age_reference']['total_mse']
    return results,{'overall_5pct':bool(overall),'targets_within2pct_reference':bool(target),
                    'matched_5pct':bool(matched),'passed':bool(overall and target and matched)}

def engineering():
    state=np.ones((2,15,2));clim=np.zeros((2,20,7));static=np.zeros((2,7))
    zero=np.zeros((P,2));np.testing.assert_array_equal(rollout(state,clim,static,zero,20),state)
    beta=zero.copy();beta[0]=(.001,.002)
    np.testing.assert_allclose(rollout(state,clim,static,beta,20),state+(.020,.040),atol=3e-14,rtol=0)
    f=design(state[:,:,None],clim[:,:1],static,AGES[:,None]+20)
    np.testing.assert_allclose(f[0,:,0,3],np.log1p(AGES+20)/math.log(541.),atol=1e-15,rtol=0)
    assert f.shape==(2,15,1,22)
    return {'zero_model_persistence':True,'constant_increment20steps':True,'age_advances_from_origin':True,
            'columns_H0_AGB1_scaled_once':True,'no_future_labels_in20yr_normalization':True}

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py');start=time.monotonic()
    write(OUT/'protocol.json',{'registered_at':now(),'experiment':'SLD1','device':'CPU','threads':2,
      'training_sites':52814,'ages':AGES.tolist(),'final_annual_transitions':40,
      'temporal_check':'fit0..20 only, true state20 then free rollout20->40; no late labels fitted',
      'current_state_variables':'H and AGB only; auxiliary5 initial transforms not used',
      'environment':'annual T,precip,humidity,radiation,wind,CO2,temperature seasonality; seven static channels',
      'features':'intercept,H,AGB,logage,inverseage,climate7,static7,H*T,AGB*T,AGB*precip',
      'global_ridge':LAMBDA_GLOBAL,'local_shrinkage':LAMBDA_SITE,'local_anchor':'global coefficients',
      'normalization':'training first20 climate years and training static only; physical outputs /official means',
      'projection':'nonnegative H and AGB each step; no upper physical cap',
      'no_automatic_future_inference_or_CSV':True,'new_public_score':None,
      'future_candidate_gate':'train temporal total5pct better than global and age reference, each target<=2pct worse than reference, matched5pct better',
      'original_data_readonly':True,'no_private_or0051_guarantee':True})
    checks=engineering();write(OUT/'engineering_checks.json',checks)
    ids={s:mmap(CACHE/(s+'_ids.npy')) for s in ('train','val','holdout')}
    ys={s:mmap(CACHE/(s+'_y.npy')) for s in ids}
    assert len(ids['train'])==N and len(np.unique(np.concatenate(list(ids.values()))))==54152
    for split,y in ys.items():
        assert y.shape==(len(ids[split]),15,41,7)
        np.testing.assert_allclose(np.asarray(y[:,:,40,:2],dtype='float64').reshape(-1,2)/SCALE,
                                   mmap(CACHE/(split+'_target.npy')),atol=2e-7,rtol=1e-7)
    raw=mmap(RAW);assert raw.shape==(54152,40,12,136)
    stats=prepare_arrays(raw,ids);clim,static=normalized('train',stats)
    fits=fit_models(ys['train'],clim,static)
    results,gate=temporal_check(ys,fits,stats)
    report={'completed_at':now(),'status':'complete','training_sites':N,'all15ages':True,
      'final_fit_years':40,'temporal_fit_years':20,'features':P,'elapsed_seconds':time.monotonic()-start,
      'temporal_results':results,'candidate_gate':gate,'new_public_score':None,'future_inference_done':False,
      'CSV_generated':False,'automatic_submission':False,'official_best_unchanged':.064}
    write(OUT/'results.json',report);status('complete',**report)

if __name__=='__main__':
    try:main()
    except Exception as error:
        if OUT.exists():
            write(OUT/'failure.json',{'at':now(),'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
            status('failed',error_type=type(error).__name__,error=str(error))
        raise
