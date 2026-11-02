"""Full-data warm-start GRU with explicit reliable-input policy.

All52814 sites x15ages x40years each epoch. No CO2, no five uncertain
ecological initial inputs. Monthly sharing and fused annual GRU preserve the
old mathematical forward map before masking, checked against frozen weights.
"""
from pathlib import Path
from datetime import datetime
import ctypes
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.dont_write_bytecode=True
sys.path[:0]=[str(P/'src'),str(P/'scripts/resilient_v2')]
from carbonglobe.profile_gru import ProfileGRU
from carbonglobe.profile_data import initial_features,restore_future
from carbonglobe.data import zip_memmap

CACHE=P/'artifacts/cache/cg_expanded_31ca48c962b56939'
PARENT=P/'artifacts/releases/20261028_011929_15age_profile_full_archive'
PDIR=PARENT/'gru_history40_seed20261026'
OUT=ROOT/'outputs/P0040_NR1_reliable_GRU_full_20261102_a2'
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype='float32')
SCALE=np.array([10.90645,3.39567])
START=time.perf_counter()


def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def save(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');torch.save(x,tmp);os.replace(tmp,p)
def status(stage,**kw):
    r={'updated_at':now(),'stage':stage,'seconds':time.perf_counter()-START,'output':str(OUT),**kw}
    write(OUT/'progress.json',r);write(ROOT/'outputs/P0040_NR1_current.json',r);print(json.dumps(r,ensure_ascii=True),flush=True)
def mmap(p):
    v=np.load(p,mmap_mode='r',allow_pickle=False);assert not v.flags.writeable;return v
def metric(p,y):
    e=(np.asarray(p,dtype='float64')-y)**2
    return {'MSE':float(e.mean()),'height_MSE':float(e[...,0].mean()),'AGB_MSE':float(e[...,1].mean())}


class SharedReliableGRU(nn.Module):
    def __init__(self,masked=True):
        super().__init__();self.masked=masked
        self.monthly=nn.GRU(136,128,batch_first=True)
        self.initial=nn.Linear(38,256)
        self.annual=nn.GRU(169,256,batch_first=True)
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,2))
        self.register_buffer('ages',torch.as_tensor(AGES.copy()),persistent=False)
    def copy_parent(self,old):
        self.monthly.load_state_dict(old.monthly.state_dict())
        self.initial.load_state_dict(old.initial.state_dict());self.head.load_state_dict(old.head.state_dict())
        with torch.no_grad():
            for key in ['weight_ih','weight_hh','bias_ih','bias_hh']:
                getattr(self.annual,key+'_l0').copy_(getattr(old.annual,key))
    def forward(self,climate,context,base):
        b,years,months,features=climate.shape
        assert (months,features)==(12,136) and context.shape==(b,15,37)
        if self.masked:
            climate=climate.clone();climate[...,8:32]=0.
            context=context.clone();context[...,2:7]=0.
        monthly,_=self.monthly(climate.reshape(b*years,12,136))
        annual=monthly[:,-1].reshape(b,years,128)
        logage=(torch.log1p(self.ages)/math.log(501.))[None,:,None].expand(b,-1,-1)
        h=torch.tanh(self.initial(torch.cat([context,logage],-1)))
        t=torch.arange(years,device=climate.device,dtype=climate.dtype)
        age=((self.ages[:,None]+t[None])/500.)[None,:,:,None].expand(b,-1,-1,-1)
        fraction=((t+1.)/40.)[None,None,:,None].expand(b,15,-1,-1)
        zeros=torch.zeros(b,15,years,2,device=climate.device,dtype=climate.dtype)
        inputs=torch.cat([annual[:,None].expand(-1,15,-1,-1),
            context[:,:,None].expand(-1,-1,years,-1),age,fraction,zeros],-1)
        annual,_=self.annual(inputs.reshape(b*15,years,169),h.reshape(1,b*15,256).contiguous())
        return base[:,:,None,:].float()+self.head(annual).reshape(b,15,years,2).float()


def cpu_block(raw,y,ids,positions,norm):
    rows=ids[positions]
    x=np.array(raw[rows],dtype='float32');x-=norm['x_mean'];x/=norm['x_std']+1e-10
    annual=np.array(y[positions],dtype='float32')
    z,base=initial_features(annual[:,:,0],norm,'profile')
    truth=(annual[:,:,1:,:2]/SCALE).astype('float32')
    return x,z.reshape(-1,15,37),base.reshape(-1,15,2),truth


@torch.inference_mode()
def evaluate(model,raw,data,norm):
    model.eval();n=len(data['ids']);pred=np.empty((n,15,2),dtype='float32')
    for start in range(0,n,64):
        stop=min(start+64,n)
        block=cpu_block(raw,data['y'],data['ids'],np.arange(start,stop),norm)
        x,z,base=[torch.as_tensor(v,device='cuda') for v in block[:3]]
        with torch.autocast('cuda',dtype=torch.bfloat16):value=model(x,z,base)[:,:,-1]
        assert torch.isfinite(value).all();pred[start:stop]=value.float().cpu().numpy()
    truth=np.asarray(data['y'][:,:,40,:2],dtype='float64')/SCALE
    return pred,metric(np.maximum(pred,0.),truth)


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(20261102);np.random.seed(20261102)
    assert torch.cuda.is_available()
    bestfile=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json';bestbytes=bestfile.read_bytes()
    meta=read(PARENT/'manifest.json')['files']
    for path in [PDIR/'best_profile.pt',PARENT/'normalization.npz']:
        assert sha(path)==meta[path.relative_to(PARENT).as_posix()]
    with np.load(PARENT/'normalization.npz',allow_pickle=False) as z:norm=dict(z)
    shutil.copy2(PARENT/'normalization.npz',OUT/'normalization.npz');shutil.copy2(__file__,OUT/'source.py')
    raw=mmap(P/'data/carbonglobe/data_global/glob_X_fea.npy')
    data={s:{'ids':mmap(CACHE/(s+'_ids.npy')),'y':mmap(CACHE/(s+'_y.npy'))} for s in ['train','val','holdout']}
    assert [len(data[s]['ids']) for s in data]==[52814,338,1000]
    blob=torch.load(PDIR/'best_profile.pt',map_location='cpu',weights_only=True)
    old=ProfileGRU().cuda().eval();old.load_state_dict(blob['state_dict'],strict=True)
    model=SharedReliableGRU(masked=False).cuda().eval();model.copy_parent(old)
    block=cpu_block(raw,data['train']['y'],data['train']['ids'],np.arange(8),norm)
    x,z,base,truth=[torch.as_tensor(v,device='cuda') for v in block]
    with torch.inference_mode():
        reference=old(x[torch.arange(120,device='cuda')//15],z.reshape(120,37),base.reshape(120,2),
            torch.as_tensor(np.tile(AGES,8),device='cuda'),'anchored').reshape(8,15,40,2)
        shared=model(x,z,base)
    error=float(torch.max(abs(reference-shared)).cpu())
    torch.testing.assert_close(shared,reference,rtol=2e-5,atol=2e-5)
    model.masked=True
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        a=model(x,z,base)
        shifted=x.clone();shifted[...,8:32]+=100.
        shifted_z=z.clone();shifted_z[...,2:7]+=100.
        b=model(shifted,shifted_z,base)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    model.train();model.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=model(x,z,base);sq=(p-truth).square();loss=.5*sq.mean()+.5*sq[:,:,-1].mean()
    loss.backward();assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
    model.zero_grad(set_to_none=True)
    write(OUT/'engineering.json',{'unmasked_forward_max_abs_difference_from_parent_FP32':error,
        'forward_equivalent_within_tolerance':True,'masked_input_invariance_exact':True,
        'real_training_8site_forward_backward_finite':True,'optimizer_step_before_full_training':False})
    del old,x,z,base,truth,p,reference,shared,a,b,shifted,shifted_z;torch.cuda.empty_cache()
    cfg={'created_at':now(),'train_sites':52814,'ages':15,'years':40,'trajectories_per_epoch':792210,
        'all_annual_transitions_per_epoch':31688400,'epochs_max':60,'patience':8,'min_delta':1e-6,
        'batch_sites':64,'site_block':256,'learning_rate':1e-4,'weight_decay':1e-4,'lr_decay':.97,
        'input_policy':'normalized climate columns8:32=0; normalized own initial columns2:7=0; retain15 H/AGB context',
        'all_labels_present_in_training':True,'supervision':'H andAGB, half40-year endpoint halfannualMSE',
        'parent':str(PDIR/'best_profile.pt'),'parent_sha256':sha(PDIR/'best_profile.pt'),
        'normalization_sha256':sha(OUT/'normalization.npz'),'warm_started_not_from_scratch':True,
        'monthly_shared_across_ages':True,'annual_fused_GRU':True,'function_change_before_masking':'FP32 engineering tolerance only',
        'future_y0':'R2 H/AGB retained; five ecological inverse coefficients cannot affect forward',
        'historical_check_reused_not_blind':True,'expected_public_score':None,'automatic_submission':False}
    write(OUT/'protocol.json',cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    history=[];best=float('inf');stale=0;rng=np.random.default_rng(20261102)
    status('full_training_started',epochs_max=60,training_sites=52814)
    for epoch in range(1,61):
        began=time.perf_counter();model.train();order=rng.permutation(52814);seen=0;sumloss=0.
        for first in range(0,len(order),256):
            pos=order[first:first+256];cpu=cpu_block(raw,data['train']['y'],data['train']['ids'],pos,norm)
            gpu=[torch.as_tensor(v,device='cuda') for v in cpu]
            for start in range(0,len(pos),64):
                values=[v[start:start+64] for v in gpu];n=len(values[0])
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction=model(*values[:3]);error=(prediction-values[3]).square()
                    loss=.5*error.mean()+.5*error[:,:,-1].mean()
                assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                seen+=n;sumloss+=float(loss.detach())*n
            if first%4096==0:
                status('training',epoch=epoch,seen_sites=seen,total_sites=52814,best_validation=best if np.isfinite(best) else None)
            del gpu,cpu
        assert seen==52814
        val,score=evaluate(model,raw,data['val'],norm)
        improved=score['MSE']<best-cfg['min_delta']
        if improved:
            best=score['MSE'];stale=0
            save(OUT/'best.pt',{'state_dict':model.state_dict(),'epoch':epoch,'input_policy':cfg['input_policy'],
                'architecture':'SharedReliableGRU','normalization_sha256':cfg['normalization_sha256']})
            np.save(OUT/'val_raw_scaled.npy',val.reshape(-1,2),allow_pickle=False)
        else:stale+=1
        record={'epoch':epoch,'train_loss':sumloss/seen,'validation':score,'best_MSE':best,
            'seen_sites':seen,'trajectories':seen*15,'seconds':time.perf_counter()-began,'learning_rate':optimizer.param_groups[0]['lr']}
        history.append(record);write(OUT/'history.json',history)
        save(OUT/'last.pt',{'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
            'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'CUDA_rng':torch.cuda.get_rng_state_all(),
            'input_policy':cfg['input_policy'],'snapshot_only_not_a_tested_resume_interface':True})
        status('epoch_complete',**record)
        for group in optimizer.param_groups:group['lr']*=cfg['lr_decay']
        if stale>=8:break
    saved=torch.load(OUT/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(saved['state_dict'])
    results={'finished_at':now(),'epochs_run':len(history),'selected_epoch':saved['epoch'],'all52814_sites_each_epoch':True,
        'model_sha256':sha(OUT/'best.pt'),'public_score':None,'automatic_submission':False,'historical':{}}
    for split in ['val','holdout']:
        prediction,score=evaluate(model,raw,data[split],norm);flat=np.maximum(prediction.reshape(-1,2).astype('float64'),0.)
        np.save(OUT/(split+'_raw_scaled.npy'),prediction.reshape(-1,2),allow_pickle=False)
        np.save(OUT/(split+'_scaled.npy'),flat,allow_pickle=False);results['historical'][split]=score
    model.eval();future=np.empty((185130,2),dtype='float32')
    for si,scenario in enumerate(['ssp126','ssp585']):
        path=P/'data/competition/public'/('test_'+scenario+'.npz')
        xm,ym=zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
        for first in range(0,6171,64):
            stop=min(first+64,6171);climate=np.array(xm[first:stop],dtype='float32')
            climate-=norm['x_mean'];climate/=norm['x_std']+1e-10
            context,base=initial_features(restore_future(ym[first:stop]),norm,'profile')
            inputs=[torch.as_tensor(v,device='cuda') for v in [climate,context.reshape(-1,15,37),base.reshape(-1,15,2)]]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):value=model(*inputs)[:,:,-1]
            assert torch.isfinite(value).all()
            a=si*92565+first*15;future[a:a+(stop-first)*15]=value.float().cpu().numpy().reshape(-1,2)
        status('future_prediction',scenario=scenario,sites=6171)
    np.save(OUT/'future_raw_scaled.npy',future,allow_pickle=False)
    np.save(OUT/'future_scaled.npy',np.maximum(future.astype('float64'),0.),allow_pickle=False)
    # Other authorized manual submissions may improve the best during training.
    # Verify the current best artifact, rather than requiring its pointer to be frozen.
    current_best=read(bestfile)
    assert sha(current_best['CSV_path'])==current_best['CSV_sha256']
    results['best_pointer_may_have_improved_during_training']=bestbytes!=bestfile.read_bytes()
    write(OUT/'results.json',results);status('complete',results=results)


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed',error=traceback.format_exc()[-2000:])
        raise
