"""DHT1: full-site direct multi-horizon joint-age residual model.

Original arrays are opened read-only.  All writes stay in this chat workspace.
No Kaggle client, upload, automatic submission, or best-model replacement.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE = PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
RAW = PROJECT/'data/carbonglobe/data_global/glob_X_fea.npy'
TEST = PROJECT/'data/competition/public'
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500], dtype='float32')
SCALE = np.array([10.90645,3.39567], dtype='float64')
COUNTS = {'train':52814, 'val':338, 'holdout':1000, 'future':12342}
SEED = 20261101
POINTER = ROOT/'outputs/DHT1_current.json'

def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def write(p, value):
    p=Path(p); temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(p)
def mmap(p):
    a=np.load(p, mmap_mode='r', allow_pickle=False)
    assert not a.flags.writeable
    return a
def status(out, stage, **extra):
    value={'updated_at':now(), 'output':str(out), 'stage':stage,
           'training_active':stage=='training', **extra}
    write(out/'progress.json',value); write(POINTER,value)
    print(json.dumps(value,ensure_ascii=True),flush=True)
def score(pred, truth):
    mse=((np.asarray(pred,dtype='float64')-np.asarray(truth,dtype='float64'))**2).mean(axis=(0,1))
    return {'height_mse':float(mse[0]),'AGB_mse':float(mse[1]),'total_mse':float(mse.mean())}

def annual_physical(x):
    """Ten explicit annual summaries; all 40 years and 12 months are read.

    Hourly block is [humidity, temperature, radiation, wind], not four
    adjacent monthly scalar drivers.  No inferred correction of climate.
    """
    hourly=x[...,33:129].reshape(*x.shape[:3],24,4)
    t,p=x[...,0],x[...,1]
    q=hourly[...,0].mean(-1); sw=hourly[...,2].mean(-1)
    w=hourly[...,3].mean(-1)
    daily_range=hourly[...,1].max(-1)-hourly[...,1].min(-1)
    return np.stack([t.mean(2),p.mean(2),q.mean(2),sw.mean(2),w.mean(2),
                     daily_range.mean(2),t.max(2)-t.min(2),p.max(2)-p.min(2),
                     sw.max(2)-sw.min(2),np.maximum(t-278.15,0.).mean(2)],-1)

def prefix_features(x):
    a=annual_physical(x).astype('float64')
    cs=np.concatenate([np.zeros((len(x),1,10)),np.cumsum(a,axis=1)],axis=1)
    sq=np.concatenate([np.zeros((len(x),1,10)),np.cumsum(a*a,axis=1)],axis=1)
    h=np.arange(1,41); count=h[None,:,None]
    mean=cs[:,1:]/count
    std=np.sqrt(np.maximum(sq[:,1:]/count-mean*mean,0.))
    first=cs[:,np.minimum(h,5)]/np.minimum(h,5)[None,:,None]
    last=(cs[:,h]-cs[:,np.maximum(h-5,0)])/np.minimum(h,5)[None,:,None]
    static=np.repeat(x[:,0:1,0,129:136],40,axis=1)
    result=np.concatenate([mean,std,last,first,static],axis=-1).astype('float32')
    assert result.shape==(len(x),40,47) and np.isfinite(result).all()
    return result

def interpolation():
    grid=np.log(AGES.astype('float64'))
    target=np.log(AGES[None,:].astype('float64')+np.arange(1,41)[:,None])
    upper=np.searchsorted(grid,target).clip(1,14); lower=upper-1
    weight=(target-grid[lower])/(grid[upper]-grid[lower])
    # Cap only the reference age lookup at age 500, not predictions or height.
    weight=weight.clip(0.,1.)
    return lower,upper,weight.astype('float32')

class DirectProfile(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for k in ('y_mean','y_std','c_mean','c_std'):
            self.register_buffer(k,torch.tensor(stats[k],dtype=torch.float32))
        lo,hi,w=interpolation()
        self.register_buffer('lower',torch.tensor(lo,dtype=torch.long))
        self.register_buffer('upper',torch.tensor(hi,dtype=torch.long))
        self.register_buffer('interp_weight',torch.tensor(w))
        self.register_buffer('scale',torch.tensor(SCALE,dtype=torch.float32))
        self.register_buffer('horizon',torch.arange(1,41,dtype=torch.float32)/40.)
        self.input=nn.Sequential(nn.Linear(184,384),nn.SiLU())
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(384,384),nn.SiLU(),nn.Linear(384,384)) for _ in range(2)])
        self.head=nn.Linear(384,30)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, initial, climate, steps=None):
        # Shapes B,15,7 and B,40,47.  Flattening is site,time,age,target.
        if steps is None: steps=torch.arange(40,device=initial.device)
        n=len(initial); nt=len(steps)
        z=(initial-self.y_mean)/(self.y_std+1e-8)
        own=initial[...,:2]/self.scale
        weight=self.interp_weight[steps][None,:,:,None]
        reference=(initial[:,self.lower[steps],:2]*(1-weight)+
                   initial[:,self.upper[steps],:2]*weight)/self.scale
        c=(climate[:,steps]-self.c_mean)/(self.c_std+1e-8)
        h=self.horizon[steps]
        features=torch.cat([z.flatten(1)[:,None,:].expand(-1,nt,-1),
                            reference.flatten(2),c,
                            h[None,:,None].expand(n,-1,-1),
                            torch.log1p(h*40)[None,:,None].expand(n,-1,-1)/math.log(41.)],dim=-1)
        assert features.shape[-1]==184
        hidden=self.input(features.reshape(n*nt,-1))
        for block in self.blocks: hidden=torch.nn.functional.silu(hidden+block(hidden))
        correction=self.head(hidden).float().reshape(n,nt,15,2)
        return reference+correction*h[None,:,None,None]

def load_zip_helper():
    spec=importlib.util.spec_from_file_location('checked_zip_reader',ROOT/'work/jst40_future_inference.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def prepare(out):
    source=np.load(CACHE/'stats.npz',allow_pickle=False)
    stats={k:np.array(source[k]) for k in ('y_mean','y_std')}
    raw=mmap(RAW); assert raw.shape==(54152,40,12,136)
    zip_helper=load_zip_helper()
    arrays={}; initial={}; true={}; ids={}
    for split,n in COUNTS.items():
        path=out/(split+'_prefix.npy')
        destination=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(n,40,47))
        if split=='future':
            x_sources=[zip_helper.zip_memmap(TEST/f'test_{scenario}.npz','test_x.npy') for scenario in ('ssp126','ssp585')]
            y_sources=[zip_helper.zip_memmap(TEST/f'test_{scenario}.npz','test_y0.npy') for scenario in ('ssp126','ssp585')]
            initial[split]=np.concatenate([zip_helper.restored(y) for y in y_sources])
        else:
            ids[split]=mmap(CACHE/(split+'_ids.npy'))
            y=mmap(CACHE/(split+'_y.npy'))
            assert y.shape==(n,15,41,7)
            initial[split]=np.array(y[:,:,0],dtype='float32')
            true[split]=(np.asarray(y[:,:,1:,:2],dtype='float64')/SCALE).transpose(0,2,1,3).astype('float32')
            endpoint=np.asarray(y[:,:,40,:2],dtype='float64').reshape(-1,2)/SCALE
            np.testing.assert_allclose(endpoint,mmap(CACHE/(split+'_target.npy')),atol=2e-7,rtol=1e-7)
            assert len(np.unique(ids[split]))==n
        for a in range(0,n,128):
            b=min(a+128,n)
            if split=='future':
                positions=np.arange(a,b)
                x=np.empty((len(positions),40,12,136),dtype='float32')
                for j in (0,1):
                    mask=positions//6171==j
                    if mask.any(): x[mask]=x_sources[j][positions[mask]%6171]
            else: x=np.array(raw[ids[split][a:b]],dtype='float32')
            destination[a:b]=prefix_features(x)
            if a==0:
                # Validate prefix means and zero first-year interannual variance.
                np.testing.assert_allclose(destination[0,39,:10],annual_physical(x[:1]).mean(1)[0],rtol=2e-5,atol=1e-4)
                np.testing.assert_allclose(destination[0,0,10:20],np.zeros(10),atol=1e-4,rtol=0)
            if (a//128)%100==0: status(out,'feature_preparation',split=split,completed_sites=b,total_sites=n)
        destination.flush();del destination
        arrays[split]=mmap(path)
        np.save(out/(split+'_initial.npy'),initial[split],allow_pickle=False)
        if split!='future':np.save(out/(split+'_truth.npy'),true[split],allow_pickle=False)
        status(out,'features_ready',split=split,total_sites=n)
    assert len(np.unique(np.concatenate(list(ids.values()))))==54152
    train=np.asarray(arrays['train'],dtype='float64')
    stats['c_mean']=train.mean((0,1)).astype('float32')
    stats['c_std']=np.maximum(train.std((0,1)),1e-5).astype('float32')
    del train
    np.savez(out/'normalization.npz',**stats)
    return stats, arrays, initial, true

@torch.inference_mode()
def evaluate(model,initial,climate,true=None):
    pred=np.empty((len(initial),15,2),dtype='float32')
    model.eval()
    for a in range(0,len(initial),512):
        b=min(a+512,len(initial))
        z=torch.tensor(np.array(initial[a:b]),device='cuda')
        c=torch.tensor(np.array(climate[a:b]),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=model(z,c,torch.tensor([39],device='cuda'))[:,0]
        pred[a:b]=p.float().cpu().numpy()
    final=np.maximum(pred,0.)
    assert np.isfinite(final).all()
    return final, None if true is None else score(final,true[:,39])

def train(out,stats,arrays,initial,true,args):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for full training')
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    model=DirectProfile(stats).cuda()
    if args.warm_start:
        parent=torch.load(args.warm_start,map_location='cpu',weights_only=True)
        model.load_state_dict(parent['model'],strict=True)
        write(out/'warm_start.json',{'path':str(args.warm_start.resolve()),'sha256':sha(args.warm_start),
                                    'parent_epoch':parent['epoch'],'optimizer_reset':True})
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    zi=torch.tensor(initial['train'],device='cuda')
    xc=torch.tensor(np.array(arrays['train']),device='cuda')
    yt=torch.tensor(true['train'],device='cuda')
    steps=torch.tensor([39],device='cuda') if args.endpoint_only else torch.arange(40,device='cuda')
    weights=torch.ones(len(steps),device='cuda');weights[-1]=8.;weights=weights/weights.sum()
    history=[];best=float('inf');best_epoch=0;started=time.monotonic()
    if args.warm_start:
        _,initial_metrics=evaluate(model,initial['val'],arrays['val'],true['val'])
        best=initial_metrics['total_mse']
        torch.save({'model':model.state_dict(),'epoch':0,'seed':SEED,
                    'source_sha256':sha(out/'source.py'),'stats':{k:torch.tensor(v) for k,v in stats.items()}},out/'best.pt')
        write(out/'warm_start_validation.json',initial_metrics)
    n=COUNTS['train'];rng=np.random.default_rng(SEED)
    status(out,'training',epoch=0,max_epochs=args.epochs,training_sites=n,site_horizon_pairs_per_epoch=n*len(steps),
           GPU_allocated_GiB=torch.cuda.memory_allocated()/2**30)
    for epoch in range(1,args.epochs+1):
        model.train();order=rng.permutation(n);loss_sum=0.;epoch_start=time.monotonic();processed=0
        lr=args.learning_rate_min+(args.learning_rate-args.learning_rate_min)*.5*(1+math.cos(math.pi*(epoch-1)/max(args.epochs-1,1)))
        for group in optimizer.param_groups:group['lr']=lr
        for a in range(0,n,args.site_batch):
            rows=torch.tensor(order[a:a+args.site_batch],device='cuda',dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(zi[rows],xc[rows],steps)
            loss=(((prediction-yt[rows][:,steps])**2).mean((0,2,3))*weights).sum()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(loss.detach())*len(rows);processed+=len(rows)
        assert processed==n
        _,val=evaluate(model,initial['val'],arrays['val'],true['val'])
        elapsed=time.monotonic()-epoch_start
        item={'epoch':epoch,'all_sites_seen':processed,'supervised_horizons_per_site':len(steps),'loss':loss_sum/n,
              'val':val,'epoch_seconds':elapsed,'learning_rate':lr}
        history.append(item)
        if val['total_mse']<best:
            best=val['total_mse'];best_epoch=epoch
            torch.save({'model':model.state_dict(),'epoch':epoch,'seed':SEED,
                        'source_sha256':sha(out/'source.py'),'stats':{k:torch.tensor(v) for k,v in stats.items()}},out/'best.pt')
        write(out/'history.json',history)
        status(out,'training',**item,best_epoch=best_epoch,best_val_mse=best,
               max_epochs=args.epochs,estimated_max_remaining_minutes=(args.epochs-epoch)*elapsed/60,
               elapsed_seconds=time.monotonic()-started,GPU_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        if epoch>=args.minimum_epochs and epoch-best_epoch>=args.patience:break
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model']);model.cuda().eval()
    evaluations={}
    for split in ('val','holdout','future'):
        prediction,metrics=evaluate(model,initial[split],arrays[split],true.get(split))
        np.save(out/(split+'_scaled.npy'),prediction.reshape(-1,2),allow_pickle=False)
        evaluations[split]={'metrics':metrics,'prediction_sha256':sha(out/(split+'_scaled.npy')),
                            'min':prediction.min((0,1)).tolist(),'max':prediction.max((0,1)).tolist(),
                            'zero_fraction':(prediction==0).mean((0,1)).tolist()}
    future=mmap(out/'future_scaled.npy')
    sample=TEST/'sample_submission.csv'
    with sample.open(encoding='utf-8-sig',newline='') as f:ids=[r['id'] for r in csv.DictReader(f)]
    expected=[f'{scenario}_{site}_{int(age)}' for scenario in ('ssp126','ssp585') for site in range(6171) for age in AGES]
    assert ids==expected and len(ids)==185130
    candidate=out/'CarbonGlobe_DHT1_full_direct_horizon_profile_nonnegative.csv'
    with candidate.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
        for rid,values in zip(ids,future,strict=True):writer.writerow([rid,format(float(values[0]),'.10g'),format(float(values[1]),'.10g')])
    with candidate.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f);assert next(reader)==['id','height','agb']
        reread=[]
        for i,row in enumerate(reader):
            assert row[0]==ids[i];reread.append([float(row[1]),float(row[2])])
    np.testing.assert_allclose(reread,future,rtol=5e-10,atol=5e-10)
    result={'completed_at':now(),'status':'complete','epochs_completed':len(history),'selected_epoch':best_epoch,
            'training_sites':n,'annual_horizons_per_site':len(steps),'climate_input_years':40,'seed_ages_per_site':15,
            'training_seconds':time.monotonic()-started,'GPU_peak_GiB':torch.cuda.max_memory_allocated()/2**30,
            'evaluations':evaluations,'candidate':str(candidate),'CSV_sha256':sha(candidate),
            'public_score':None,'private_score':None,'automatically_submitted':False,
            'no_prediction_below0051_claim':True}
    write(out/'results.json',result);status(out,'complete',**result)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--site-batch',type=int,default=512)
    parser.add_argument('--prepared',type=Path)
    parser.add_argument('--warm-start',type=Path)
    parser.add_argument('--minimum-epochs',type=int,default=12)
    parser.add_argument('--patience',type=int,default=6)
    parser.add_argument('--endpoint-only',action='store_true')
    parser.add_argument('--learning-rate',type=float,default=3e-4)
    parser.add_argument('--learning-rate-min',type=float,default=5e-5);args=parser.parse_args()
    out=args.out.resolve();assert out.is_relative_to(ROOT/'outputs');out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    protocol={'registered_at':now(),'experiment':'DHT1','source_sha256':sha(out/'source.py'),
              'full_training_sites':52814,'ages':AGES.tolist(),'annual_supervision':[40] if args.endpoint_only else list(range(1,41)),
              'training_examples_per_epoch':52814*(1 if args.endpoint_only else 40),'targets_per_example':30,
              'joint_initial_variables':105,'climate_features':47,'own_initial_scale':'train-only seven-variable z-score',
              'climate_policy':'ten semantic annual summaries; prefix mean/std/first5/last5 plus seven static; raw forcing unchanged',
              'CO2_and_deep_soil_temperature_used':False,'reference':'log-age initial-profile interpolation; no forced monotone growth',
              'reference_beyond500':'lookup capped at last supplied age; learned residual remains unconstrained',
              'architecture':'184 -> 384, two residual blocks, 30 outputs; direct horizon, no autoregressive state',
              'loss':'year40 endpoint MSE; warm parent has full annual supervision' if args.endpoint_only else 'year1..39 weight1,year40 weight8; normalized H/AGB MSE, all15 ages',
              'climate_input_years':40,'learning_rate_max':args.learning_rate,'learning_rate_min':args.learning_rate_min,
              'seed':SEED,'maximum_full_epochs':args.epochs,'site_batch':args.site_batch,
              'selection':f'338-site year40 validation only; minimum{args.minimum_epochs} epochs then patience{args.patience}',
              'prepared_parent':str(args.prepared.resolve()) if args.prepared else None,
              'warm_start':str(args.warm_start.resolve()) if args.warm_start else None,
              'warm_start_sha256':sha(args.warm_start) if args.warm_start else None,
              'holdout_selection':False,'test_labels_used':False,'test_initial_policy':'existing empirical R2 fixed, not organizer-confirmed',
              'final_output':'H/10.90645 and AGB/3.39567 once, floor0; no upper height cap',
              'goal':'seek useful new prediction direction; no guaranteed public or private score',
              'original_data_readonly':True,'automatic_submission':False,'project_best_replacement':False}
    write(out/'protocol.json',protocol)
    try:
        if args.prepared:
            parent=args.prepared.resolve();assert parent.is_relative_to(ROOT/'outputs')
            with np.load(parent/'normalization.npz',allow_pickle=False) as data:stats={k:np.array(data[k]) for k in data.files}
            arrays={s:mmap(parent/(s+'_prefix.npy')) for s in COUNTS}
            initial={s:mmap(parent/(s+'_initial.npy')) for s in COUNTS}
            true={s:mmap(parent/(s+'_truth.npy')) for s in COUNTS if s!='future'}
            for split,n in COUNTS.items():
                assert arrays[split].shape==(n,40,47) and initial[split].shape==(n,15,7)
                if split!='future': assert true[split].shape==(n,40,15,2)
            np.savez(out/'normalization.npz',**stats)
            write(out/'prepared_parent_manifest.json',{'parent':str(parent),'files':{p.name:sha(p) for p in parent.glob('*.npy')
                  if p.name.endswith(('_prefix.npy','_initial.npy','_truth.npy'))},
                  'normalization_sha256':sha(parent/'normalization.npz')})
        else:stats,arrays,initial,true=prepare(out)
        model=DirectProfile(stats).eval()
        with torch.inference_mode():
            z=torch.tensor(initial['train'][:2]);c=torch.tensor(np.array(arrays['train'][:2]))
            p=model(z,c)
            lo,hi,w=interpolation()
            expected=(initial['train'][:2,lo,:2]*(1-w[None,:,:,None])+initial['train'][:2,hi,:2]*w[None,:,:,None])/SCALE
            np.testing.assert_allclose(p.numpy(),expected,atol=2e-6,rtol=2e-6)
            assert p.shape==(2,40,15,2) and np.isfinite(p.numpy()).all()
        write(out/'engineering_checks.json',{'checked_at':now(),'initial_head_equals_reference':True,
                    'horizon_age_target_order':True,'fortieth_year_target_matches_existing_cache':True,
                    'disjoint_site_splits':True,'prefix_counts_and_first_year_variance':True,'raw_data_readonly':True,
                    'prepared_parent_reused':bool(args.prepared)})
        if args.train:train(out,stats,arrays,initial,true,args)
        else:status(out,'prepared_no_training')
    except Exception as error:
        write(out/'failure.json',{'at':now(),'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
        status(out,'failed',error_type=type(error).__name__,error=str(error));raise

if __name__=='__main__':main()
