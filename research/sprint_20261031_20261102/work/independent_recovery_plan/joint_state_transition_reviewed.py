"""JST1: all-site joint105-state annual dynamics. No Kaggle client.

Default is CPU-only indexing/persistence checks. --train explicitly starts the
fixed 3 one-step + 6 five-step full-data epochs; no original arrays are written.
Historical validation selects weights; no future inference or CSV in this worker.
Checkpoint files are safe snapshots only; no resume interface is implemented.
"""
from __future__ import annotations
import argparse
import ctypes
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import numpy as np
import torch
from torch import nn

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
RAW=PROJECT/'data/carbonglobe/data_global/glob_X_fea.npy'
NC1=CHAT/'outputs/NCO2_AGB_full_20261031_173343'
POINTER=CHAT/'outputs/JST1_reviewed_当前任务.json'
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype='float32')
SCALE=np.array([10.90645,3.39567],dtype='float64')
COUNTS={'train':52814,'val':338,'holdout':1000}
SEED=20261026
PHASES=[1]*3+[5]*6
SITE_BLOCK=128
BATCH=2048
BUDGET=2700.

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    assert not a.flags.writeable
    return a
def save(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(v,tmp);tmp.replace(p)
def metric(pred,true):
    d=np.asarray(pred,dtype='float64')-np.asarray(true,dtype='float64')
    v=(d*d).mean(axis=tuple(range(d.ndim-1)))
    return {'height_mse':float(v[0]),'AGB_mse':float(v[1]),'total_mse':float(v.mean())}
def status(out,stage,**extra):
    value={'updated_at':now(),'output':str(out),'stage':stage,
           'training_active':stage=='training',**extra}
    write(out/'progress.json',value);write(POINTER,value)
    print(json.dumps(value,ensure_ascii=True),flush=True)

class Transition(nn.Module):
    def __init__(self,stats):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1752,384),nn.SiLU(),nn.Linear(384,384),nn.SiLU(),
                               nn.Linear(384,384),nn.SiLU(),nn.Linear(384,105))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        for key in ('x_mean','x_std','y_mean','y_std'):
            self.register_buffer(key,torch.tensor(np.array(stats[key]),dtype=torch.float32))
        self.register_buffer('ages',torch.tensor(AGES))
        self.register_buffer('scale',torch.tensor(SCALE,dtype=torch.float32))
    def encode_y(self,y):return (y-self.y_mean)/(self.y_std+1e-10)
    def decode_y(self,z):return z*(self.y_std+1e-10)+self.y_mean
    def project(self,z):
        floor=-self.y_mean[:2]/(self.y_std[:2]+1e-10)
        return torch.cat([torch.maximum(z[...,:2],floor),z[...,2:]],dim=-1)
    def forward(self,z,x,origin):
        if z.shape[1:]!=(15,7) or x.shape[1:]!=(12,136):raise ValueError('Incorrect state/month order')
        age=torch.log1p(self.ages[None]+origin.reshape(-1,1))/math.log(541.)
        features=torch.cat([z.flatten(1),age,x.flatten(1)],dim=1)
        delta=self.net(features).float().reshape(-1,15,7)
        # Stocks/structure evolve by increments. Three fluxes are predicted
        # directly at the next endpoint, rather than accumulated as carbon stocks.
        next_state=torch.cat([z[...,:4].float()+delta[...,:4],delta[...,4:]],dim=-1)
        return self.project(next_state)

def sources():
    stats={k:np.array(v) for k,v in np.load(CACHE/'stats.npz').items()}
    metadata=read(CACHE/'metadata.json');ids={};ys={}
    assert sha(CACHE/'stats.npz')==metadata['sha256']['stats.npz']
    for split,n in COUNTS.items():
        ids[split]=mmap(CACHE/(split+'_ids.npy'));ys[split]=mmap(CACHE/(split+'_y.npy'))
        assert len(ids[split])==n and ys[split].shape==(n,15,41,7)
        for suffix in ('ids.npy','y.npy','target.npy'):
            p=CACHE/(split+'_'+suffix)
            assert sha(p)==metadata['sha256'][p.name],str(p)
    assert len(np.unique(np.concatenate(list(ids.values()))))==54152
    x=mmap(RAW);assert x.shape==(54152,40,12,136)
    return stats,ids,ys,x

def rollout_diagnostics(z,previous,initial,model,summary=None):
    """All7 states: finite checks are mandatory; drift is recorded, not clipped."""
    if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite state during free rollout, including auxiliary variables')
    physical=model.decode_y(z)
    if not torch.isfinite(physical).all():raise FloatingPointError('Nonfinite decoded physical state during free rollout')
    current={'min_standardized':z.amin((0,1)),'max_standardized':z.amax((0,1)),
        'min_physical':physical.amin((0,1)),'max_physical':physical.amax((0,1)),
        'max_abs_change_from_initial_z':(z-initial).abs().amax((0,1)),
        'max_abs_one_step_change_z':(z-previous).abs().amax((0,1)),
        'negative_physical_observations':(physical<0).sum((0,1))}
    count=z.shape[0]*z.shape[1]
    if summary is None:return {**current,'observations_per_variable':count}
    for key,value in current.items():
        if key.startswith('min_'):summary[key]=torch.minimum(summary[key],value)
        elif key=='negative_physical_observations':summary[key]+=value
        else:summary[key]=torch.maximum(summary[key],value)
    summary['observations_per_variable']+=count
    return summary

def engineering(stats,ids,ys,x,out):
    torch.set_num_threads(2);torch.manual_seed(SEED)
    net=Transition(stats).eval()
    # Zero head preserves four slow variables and sets three fluxes to train mean.
    y=torch.tensor(np.array(ys['train'][:2,:,0]),dtype=torch.float32)
    before=y.clone();z=net.encode_y(y);cl=torch.tensor(np.array(x[ids['train'][:2],0]),dtype=torch.float32)
    cl=(cl-net.x_mean)/(net.x_std+1e-10)
    with torch.no_grad():
        for t in range(40):z=net(z,cl,torch.full((2,),float(t)))
    torch.testing.assert_close(net.decode_y(z)[...,:4],before[...,:4],atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(net.decode_y(z)[...,4:],net.y_mean[4:].expand(2,15,3),atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(y,before,atol=0,rtol=0)
    for split in ('train','val','holdout'):
        a=np.asarray(ys[split][:2,:,-1,:2],dtype='float64').reshape(-1,2)/SCALE
        b=mmap(CACHE/(split+'_target.npy'))[:30]
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
    # Known synthetic increment checks free rollout count, age advance, and H/AGB scale.
    z=net.encode_y(y)
    seen=[]
    class Additive(nn.Module):
        def forward(self,s,forcing,origin):
            seen.extend(origin.tolist());return s+torch.ones_like(s)*.001
    fake=Additive()
    for k in range(20):z=fake(z,cl,torch.full((2,),float(20+k)))
    torch.testing.assert_close(net.decode_y(z),before+.020*(net.y_std+1e-10),atol=4e-5,rtol=3e-6)
    assert seen[0]==20 and seen[-1]==39
    for t in (0,20,39):
        indices=np.array(ids['train'][:2]);selected=np.array(x[indices,t])
        for j,gid in enumerate(indices):np.testing.assert_array_equal(selected[j],x[gid,t])
    counts=np.zeros(40)
    for t in range(36):counts[t:t+5]+=1
    per_transition=np.zeros(40)
    for t in range(36):per_transition[t:t+5]+=(36/40)/counts[t:t+5]
    np.testing.assert_allclose(per_transition,np.full(40,.9),rtol=0,atol=1e-15)
    # CPU engineering checks only: no optimizer update and no CUDA call.
    cpu_rng=torch.get_rng_state();rng=np.random.default_rng(SEED)
    checkpoint={'epoch_order':torch.arange(8,dtype=torch.int64),'torch_rng_state':cpu_rng,
        'numpy_rng_state':rng.bit_generator.state,'resume_implemented':False,
        'model':net.state_dict(),'snapshot_only':True}
    save(out/'CPU安全快照检查.pt',checkpoint)
    expected_np=rng.integers(0,100000,size=16);expected_torch=torch.rand(16)
    loaded=torch.load(out/'CPU安全快照检查.pt',map_location='cpu',weights_only=True)
    restored=np.random.default_rng();restored.bit_generator.state=loaded['numpy_rng_state']
    torch.set_rng_state(loaded['torch_rng_state'])
    np.testing.assert_array_equal(restored.integers(0,100000,size=16),expected_np)
    torch.testing.assert_close(torch.rand(16),expected_torch,rtol=0,atol=0)
    torch.testing.assert_close(loaded['epoch_order'],torch.arange(8),rtol=0,atol=0)
    initial=net.encode_y(y)
    diag=rollout_diagnostics(initial,initial,initial,net)
    assert diag['observations_per_variable']==30
    bad=initial.clone();bad[...,4]=float('nan')
    try:rollout_diagnostics(bad,initial,initial,net)
    except FloatingPointError:pass
    else:raise AssertionError('Auxiliary NaN must stop evaluation')
    probe=nn.Parameter(torch.ones(2));probe.grad=torch.full_like(probe,float('inf'))
    try:torch.nn.utils.clip_grad_norm_([probe],1.,error_if_nonfinite=True)
    except RuntimeError:pass
    else:raise AssertionError('Nonfinite gradients must stop before optimizer update')
    receipt={'created_at':now(),'CPU_only':True,'source_arrays_readonly':True,'zero_head_slow_state_persistence_and_mean_flux':True,
        'true_target_columns_H0_AGB1_and_single_scaling':True,'global_id_climate_alignment':True,
        'synthetic_20step_and_actual_age_advancement':True,'five_step_equal_annual_transition_weights':True,
        'weights_only_snapshot_load_checked':True,'CPU_NumPy_RNG_snapshot_restoration_exact':True,
        'auxiliary_nonfinite_rejected':True,'nonfinite_gradient_rejected_without_optimizer_update':True,
        'resume_interface_implemented':False,'no_training':True,'source_sha256':sha(__file__)}
    write(out/'engineering_checks.json',receipt)
    return receipt

def resources():
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True)
    free=int(result.stdout.strip().splitlines()[0])
    class Mem(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('totalPhys','availPhys','totalPageFile','availPageFile','totalVirtual','availVirtual','availExtendedVirtual')]
    m=Mem();m.length=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    receipt={'created_at':now(),'GPU_free_MiB':free,'RAM_available_GiB':m.availPhys/2**30,
             'minimum_GPU_MiB':3072,'minimum_RAM_GiB':3.}
    if free<3072 or m.availPhys<3*2**30:raise RuntimeError('Resources currently below safe start requirement')
    return receipt

@torch.inference_mode()
def evaluate(model,ys,ids,raw,split,origin=0):
    n=len(ids[split]);prediction=np.empty((n,15,2),dtype='float32');years={}
    model.eval();drift=None
    for a in range(0,n,64):
        b=min(n,a+64);nt=b-a
        state=torch.tensor(np.array(ys[split][a:b,:,origin]),device='cuda')
        state=model.encode_y(state)
        initial=state.clone()
        climate=torch.tensor(np.array(raw[ids[split][a:b],origin:]),device='cuda')
        climate=(climate-model.x_mean)/(model.x_std+1e-10)
        for t in range(origin,40):
            previous=state
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=model(state,climate[:,t-origin],torch.full((nt,),float(t),device='cuda'))
            drift=rollout_diagnostics(state,previous,initial,model,drift)
            if origin==0 and t+1 in (1,5,10,20,40):
                years.setdefault(t+1,np.empty_like(prediction))[a:b]=(model.decode_y(state)[...,:2]/model.scale).cpu().numpy()
        prediction[a:b]=(model.decode_y(state)[...,:2]/model.scale).cpu().numpy()
    prediction=np.maximum(prediction,0.)
    if not np.isfinite(prediction).all():raise FloatingPointError('Nonfinite free-rollout endpoint')
    truth=np.asarray(ys[split][:,:,-1,:2],dtype='float64')/SCALE
    scores=metric(prediction,truth)
    scores['all7_rollout_diagnostics']={k:(v.cpu().tolist() if isinstance(v,torch.Tensor) else v) for k,v in drift.items()}
    scores['all7_rollout_diagnostics']['variables']=['height','agb','soil','lai','gpp','npp','rh']
    scores['all7_rollout_diagnostics']['drift_is_descriptive_not_an_automatic_clipping_rule']=True
    if years:
        scores['year_MSE']={str(t):metric(np.maximum(p,0),np.asarray(ys[split][:,:,t,:2],dtype='float64')/SCALE) for t,p in years.items()}
    return prediction,scores

def train(out,stats,ids,ys,raw):
    receipt=resources();write(out/'resource_start.json',receipt)
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    model=Transition(stats).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    generator=np.random.default_rng(SEED);history=[];best=float('inf');started=time.monotonic();last_saved=started
    state_min=np.full(7,np.inf);completed=0
    for epoch,horizon in enumerate(PHASES,1):
        model.train();order=generator.permutation(COUNTS['train']);origins=41-horizon
        occurrence=torch.zeros(40,device='cuda')
        for t in range(origins):occurrence[t:t+horizon]+=1
        consumed=0;weighted_loss=0.;epoch_start=time.monotonic()
        for a in range(0,len(order),SITE_BLOCK):
            indices=order[a:a+SITE_BLOCK];global_ids=ids['train'][indices]
            physical=np.array(ys['train'][indices],dtype='float32').transpose(0,2,1,3)
            if not np.isfinite(physical).all():raise FloatingPointError('Nonfinite source states')
            state_min=np.minimum(state_min,physical.min(axis=(0,1,2)))
            if (state_min[:2]<-1e-6).any():raise ValueError('Unexpected physical negative height or AGB')
            targets=model.encode_y(torch.tensor(physical,device='cuda'))
            climate=torch.tensor(np.array(raw[global_ids],dtype='float32'),device='cuda')
            climate=(climate-model.x_mean)/(model.x_std+1e-10)
            size=len(indices)*origins;perm=torch.randperm(size,device='cuda');accum=torch.zeros((),device='cuda')
            for j in range(0,size,BATCH):
                ix=perm[j:j+BATCH];site=ix//origins;origin=ix%origins;state=targets[site,origin]
                optimizer.zero_grad(set_to_none=True);loss=torch.zeros((),device='cuda')
                for k in range(horizon):
                    with torch.autocast('cuda',dtype=torch.bfloat16):state=model(state,climate[site,origin+k],origin+k)
                    error=state-targets[site,origin+k+1]
                    per_sample=.1*error.square().mean((1,2))+.9*(error[...,:2]*model.y_std[:2]/model.scale).square().mean((1,2))
                    # Every annual transition has equal total influence across
                    # overlapping windows; boundary transitions remain represented.
                    loss=loss+(per_sample*((origins/40.)/occurrence[origin+k])).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step();accum+=loss.detach()*len(ix)
            consumed+=size;weighted_loss+=float(accum.cpu())
            elapsed=time.monotonic()-started
            if time.monotonic()-last_saved>120 or elapsed>BUDGET:
                # This is a safe block boundary; no partially consumed batch is hidden.
                save(out/'last.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                    'horizon':horizon,'completed_local_sites':a+len(indices),'epoch_order':torch.tensor(order,dtype=torch.int64),
                    'next_block_first':a+len(indices),'numpy_rng_state':generator.bit_generator.state,
                    'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all(),
                    'source_sha256':sha(out/'source.py'),'checkpoint_boundary':'completed site block; original physical indices preserved',
                    'resume_implemented':False,'checkpoint_capability':'weights_optimizer_RNG_progress_snapshot_only',
                    'budget_elapsed_seconds':elapsed,'completed_epochs':completed,'joint_windows_seen':consumed,
                    'weighted_loss_sum':weighted_loss,'history':history,'best_validation_mse':best,
                    'state_min_physical':state_min.tolist()})
                last_saved=time.monotonic()
            if a%(SITE_BLOCK*20)==0:
                status(out,'training',epoch=epoch,horizon=horizon,completed_sites_this_epoch=a+len(indices),
                       train_sites=COUNTS['train'],elapsed_seconds=round(elapsed,2),completed_epochs=completed)
            if elapsed>BUDGET:
                status(out,'budget_stopped',completed_epochs=completed,partial_epoch=epoch,
                       training_complete=False,checkpoint=str(out/'last.pt'))
                return
        assert consumed==COUNTS['train']*origins
        pred,scores=evaluate(model,ys,ids,raw,'val',0)
        row={'epoch':epoch,'horizon':horizon,'joint_windows_seen':consumed,
             'train_loss':weighted_loss/consumed,'validation_0_to_40':scores,
             'epoch_seconds':time.monotonic()-epoch_start}
        history.append(row);completed=epoch
        if scores['total_mse']<best:
            best=scores['total_mse'];save(out/'best.pt',{'state_dict':model.state_dict(),'epoch':epoch,
                'horizon':horizon,'selection':'338-site validation year40 height/AGB total MSE',
                'validation':scores,'input_width':1752,'state_shape':(15,7),'source_sha256':sha(out/'source.py')})
            np.save(out/'best_val_scaled.npy',pred)
        write(out/'history.json',history)
        print(json.dumps({'epoch_complete':row,'best_validation_MSE':best},ensure_ascii=True),flush=True)
        for group in optimizer.param_groups:group['lr']*=.9
        save(out/'last_epoch.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),
             'completed_epoch':epoch,'numpy_rng_state':generator.bit_generator.state,
             'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state_all(),
             'source_sha256':sha(out/'source.py'),'resume_implemented':False,
             'checkpoint_capability':'weights_optimizer_RNG_progress_snapshot_only',
             'budget_elapsed_seconds':time.monotonic()-started,'history':history,'best_validation_mse':best})
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['state_dict'])
    comparisons={}
    for split in ('val','holdout'):
        pred,full=evaluate(model,ys,ids,raw,split,0);late,changed=evaluate(model,ys,ids,raw,split,20)
        np.save(out/(split+'_0to40_scaled.npy'),pred);np.save(out/(split+'_20to40_scaled.npy'),late)
        baseline=mmap(NC1/(split+'_candidate.npy')).reshape(-1,15,2)
        truth=np.asarray(ys[split][:,:,-1,:2],dtype='float64')/SCALE
        base=metric(baseline,truth)
        comparisons[split]={'JST1_0to40':full,'JST1_new_origin_20to40':changed,'NC1_0to40':base,
            'relative_0to40_MSE_vs_NC1':full['total_mse']/base['total_mse']-1,
            'new_origin_calendar_seen_at_other_training_sites':True}
    gate=all(comparisons[s]['JST1_0to40']['total_mse']<=.95*comparisons[s]['NC1_0to40']['total_mse'] for s in ('val','holdout'))
    result={'finished_at':now(),'status':'complete','epochs_completed':completed,'selected_epoch':checkpoint['epoch'],
            'train_sites':52814,'all15ages_all40transitions_retained':True,'state_min_physical':state_min.tolist(),
            'elapsed_seconds':time.monotonic()-started,'comparisons':comparisons,
            'fixed_5percent_historical_gate_passed':gate,'future_CSV_generated':False,
            'not_a_blind_temporal_future_test':True,'Kaggle_score_predicted':False}
    write(out/'results.json',result)
    status(out,'complete',training_complete=True,completed_epochs=completed,selected_epoch=checkpoint['epoch'],
           elapsed_seconds=round(result['elapsed_seconds'],2),historical_gate_passed=gate)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');args=p.parse_args()
    prefix='JST1_reviewed_full_' if args.train else 'JST1_reviewed_CPU_'
    out=CHAT/'outputs'/(prefix+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'));out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/'source.py')
    try:
        stats,ids,ys,raw=sources();np.savez(out/'normalization.npz',**stats)
        metadata={str(p):{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in
                  [RAW,CACHE/'stats.npz',*[CACHE/(s+'_y.npy') for s in COUNTS]]}
        write(out/'original_metadata_before.json',metadata)
        protocol={'registered_at':now(),'train_sites':52814,'validation_sites':338,'historical_check_sites':1000,
            'input':'current15x7 state normalized, actual15logages, all12x136 normalized current-year environment',
            'input_order':'state105 age15 climate1632 monthly-major','output':'4 slow-state standardized residuals and3 direct standardized fluxes per age',
            'phases':PHASES,'all_annual_transition_origins':list(range(40)),'all_five_year_origins':list(range(36)),
            'training_loss':'.9 height/AGB competition-scale MSE + .1 all7 standardized state MSE',
            'overlap_weights':'per-step inverse window occurrence times origins/40; every annual transition has equal total weight',
            'architecture':'1752-384-384-384-105 SiLU; zero residual head initialization',
            'single_step_physical_constraint':'height and AGB >=0; other five states signed without projection',
            'epoch_selection':'338-site free0to40 height/AGB totalMSE only; holdout final diagnostic only',
            'checkpoint_selection_uses_full_history_training_calendar':True,
            '20to40_diagnostic':'new origin at held-out sites, not future calendar unseen in training',
            'future_candidate_gate':'both global sets 0to40 MSE at least5percent below fixedNC1; otherwise no futureCSV',
            'seed':SEED,'batch':BATCH,'site_block':SITE_BLOCK,'budget_seconds':BUDGET,
            'precision':'FP32 states and accumulation, CUDA bfloat16 dense layers',
            'resume_interface_implemented':False,'checkpoint_capability':'safe weights/optimizer/RNG/progress snapshots only; no resume command',
            'gradient_policy':'nonfinite norm raises before optimizer update',
            'evaluation_policy':'check all7 states finite at every free step; record physical/standardized drift without extra clipping',
            'original_arrays_mmap_readonly':True,'no_original_changes_uploads_or_submissions':True,
            'initial_R2_officially_confirmed':False,'source_sha256':sha(out/'source.py')}
        write(out/'protocol.json',protocol)
        engineering(stats,ids,ys,raw,out)
        if args.train:train(out,stats,ids,ys,raw)
        else:status(out,'CPU_preflight_passed',training_complete=False,GPU_used=False)
        for name,before in metadata.items():
            st=Path(name).stat();assert before=={'size':st.st_size,'mtime_ns':st.st_mtime_ns},name
        write(out/'preservation_after.json',{'checked_at':now(),'original_metadata_unchanged':True})
        write(out/'manifest.json',{'files':{p.relative_to(out).as_posix():sha(p)
            for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','progress.json')}})
    except Exception as e:
        write(out/'failure.json',{'failed_at':now(),'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()})
        status(out,'failed',error_type=type(e).__name__)
        raise

if __name__=='__main__':main()
