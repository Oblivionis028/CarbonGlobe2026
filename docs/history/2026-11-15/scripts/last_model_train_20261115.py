"""Full-data annual 7-state model for CarbonGlobe; no submission or upload.

Uses the public autoregressive 40-step / gradually reduced teacher-forcing idea
from https://github.com/Agnuxo1/carbonglobe-emulator-2026 (MIT), independently
implemented here. It adds the complete 15-age initial profile, separated
train-site validation, competition-scaled endpoint emphasis and audited input
handling. Input R2 restoration remains empirical, not organizer-confirmed.
"""
from pathlib import Path
from datetime import datetime
import hashlib, json, math, random, shutil, sys, time
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
TEST=PROJECT/'data/competition/public'
OUT=ROOT/'outputs/LastModel_annual_rollout_20261115'
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts/resilient_v2')]
from carbonglobe.data import zip_memmap
from carbonglobe.profile_data import restore_future

AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype=np.float32)
SCALE=np.array([10.90645,3.39567],dtype=np.float32)
SEED=20261115
BATCH=256
MAX_EPOCHS=36
TF_EPOCHS=18
PATIENCE=8

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def progress(stage,**kw):
    d={'time':datetime.now().astimezone().isoformat(timespec='seconds'),'stage':stage,**kw}
    write(OUT/'progress.json',d);print(json.dumps(d,ensure_ascii=True),flush=True)
def save_torch(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(data,tmp);tmp.replace(path)
def metric(pred,truth):
    err=(np.asarray(pred,dtype=np.float64)-np.asarray(truth,dtype=np.float64))**2
    values=err.mean(axis=(0,1));return {'height_mse':float(values[0]),'agb_mse':float(values[1]),'mean_mse':float(values.mean())}

class AnnualTransition(nn.Module):
    def __init__(self,stats,bounds):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(251,512),nn.GELU(),nn.Linear(512,512),nn.GELU(),
            nn.Linear(512,512),nn.GELU(),nn.Linear(512,7))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        for k in ('x_mean','x_std','y_mean','y_std'):
            self.register_buffer(k,torch.tensor(np.array(stats[k]),dtype=torch.float32))
        self.register_buffer('ages',torch.tensor(AGES))
        self.register_buffer('scale',torch.tensor(SCALE))
        low=np.asarray(bounds['minimum'],dtype=np.float32);high=np.asarray(bounds['maximum'],dtype=np.float32)
        span=high-low;low=low-.25*span;high=high+.25*span
        low[:2]=0.
        self.register_buffer('lower',(torch.tensor(low)-self.y_mean)/self.y_std)
        self.register_buffer('upper',(torch.tensor(high)-self.y_mean)/self.y_std)
    def project(self,z):return torch.maximum(torch.minimum(z,self.upper),self.lower)
    def encode_x(self,x):
        z=(x-self.x_mean)/self.x_std.clamp_min(1e-5)
        # Center each site's 40-year CO2 path, retaining trends but not extrapolating its mean.
        z[:,:,8:32]=(x[:,:,8:32]-x[:,:,8:32].mean(dim=1,keepdim=True))/self.x_std[8:32]
        return z
    def encode_y(self,y):return (y-self.y_mean)/self.y_std
    def decode_y(self,z):return z*self.y_std+self.y_mean
    def step(self,z,forcing,profile,age,t):
        n=len(z);year=torch.full((n,1),t/40.,device=z.device,dtype=z.dtype)
        delta=self.net(torch.cat((z,forcing,profile,age,year),dim=1)).float()
        return self.project(z+delta)
    def forecast(self,x,initial,truth=None,teacher=0.):
        b=x.shape[0];x=self.encode_x(x);z0=self.encode_y(initial)
        # Input height and AGB are physical quantities; auxiliary fluxes retain sign.
        z0=self.project(z0)
        profile=z0.reshape(b,1,105).expand(-1,15,-1).reshape(b*15,105)
        z=z0.reshape(b*15,7);loss=0.;wsum=0.
        for t in range(40):
            forcing=x[:,t,None,:].expand(-1,15,-1).reshape(b*15,136)
            a=(self.ages+t)[None,:].expand(b,-1).reshape(b*15)
            age=torch.stack((a/540.,torch.log1p(a)/math.log(541.)),dim=-1)
            p=self.step(z,forcing,profile,age,t)
            if truth is not None:
                expected=self.encode_y(truth[:,:,t+1,:]).reshape(b*15,7)
                main=((p[:,:2]-expected[:,:2])*self.y_std[:2]/self.scale).square().mean()
                aux=(p[:,2:]-expected[:,2:]).square().mean()
                weight=8. if t==39 else (2. if t>=29 else 1.)
                loss=loss+weight*(.8*main+.2*aux);wsum+=weight
                if teacher>0:
                    z=torch.where(torch.rand((b*15,1),device=p.device)<teacher,expected,p)
                else:z=p
            else:z=p
        if truth is not None:return loss/wsum,p.reshape(b,15,7)
        return self.decode_y(z.reshape(b,15,7))[:,:,:2]/self.scale

def load_data():
    assert read(OUT/'prepare_complete.json')['site_counts']=={'train':52814,'val':338,'holdout':1000}
    stats={k:np.array(v) for k,v in np.load(CACHE/'stats.npz').items()}
    bounds={k:np.array(v) for k,v in np.load(OUT/'state_bounds.npz').items()}
    data={}
    for split,n in (('train',52814),('val',338),('holdout',1000)):
        x=np.load(OUT/f'{split}_annual.npy',mmap_mode='r');y=np.load(CACHE/f'{split}_y.npy',mmap_mode='r')
        assert x.shape==(n,40,136) and y.shape==(n,15,41,7) and not x.flags.writeable and not y.flags.writeable
        data[split]=(x,y)
        gold=np.load(CACHE/f'{split}_target.npy',mmap_mode='r')[:30]
        np.testing.assert_allclose(np.asarray(y[:2,:,40,:2]).reshape(-1,2)/SCALE,gold,rtol=1e-6,atol=1e-6)
    return stats,bounds,data

@torch.inference_mode()
def predict_history(net,x,y,device):
    result=np.empty((len(x),15,2),dtype=np.float32)
    for start in range(0,len(x),BATCH):
        stop=min(start+BATCH,len(x))
        a=torch.from_numpy(np.array(x[start:stop])).to(device)
        b=torch.from_numpy(np.array(y[start:stop,:,0,:])).to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net.forecast(a,b)
        result[start:stop]=p.cpu().numpy()
    assert np.isfinite(result).all() and result.min()>=-1e-5
    return np.maximum(result,0.)

def train():
    assert torch.cuda.is_available() and not (OUT/'training_complete.json').exists()
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    rng=np.random.default_rng(SEED);stats,bounds,data=load_data();device=torch.device('cuda')
    net=AnnualTransition(stats,bounds).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=.000015)
    x,y=data['train']; valx,valy=data['val']; records=[];best=float('inf');best_epoch=0;stale=0;t0=time.perf_counter()
    truth=np.asarray(valy[:,:,40,:2],dtype=np.float64)/SCALE
    progress('training_started',train_sites=len(x),trajectories=len(x)*15,batch_sites=BATCH,
             max_epochs=MAX_EPOCHS,teacher_forcing_epochs=TF_EPOCHS,device=torch.cuda.get_device_name())
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();order=rng.permutation(len(x));seen=0;loss_sum=0.;epoch_start=time.perf_counter()
        tf=max(0.,.65*(1-(epoch-1)/TF_EPOCHS))
        for start in range(0,len(order),BATCH):
            idx=order[start:start+BATCH];seen+=len(idx)
            a=torch.from_numpy(np.array(x[idx])).to(device)
            b=torch.from_numpy(np.array(y[idx])).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=net.forecast(a,b[:,:,0,:],truth=b,teacher=tf)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss in epoch {epoch}, start {start}')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
            loss_sum+=float(loss.detach())*len(idx)
            if start and start%12800==0:
                progress('training',epoch=epoch,sites_done=seen,sites_total=len(x),teacher_forcing=round(tf,3),elapsed_minutes=round((time.perf_counter()-t0)/60,2))
        assert seen==52814 and len(np.unique(order))==seen
        net.eval();v=predict_history(net,valx,valy,device);m=metric(v,truth);scheduler.step()
        record={'epoch':epoch,'teacher_forcing':tf,'training_sites':seen,'training_trajectories':seen*15,
                'train_loss':loss_sum/seen,'validation':m,'elapsed_epoch_s':time.perf_counter()-epoch_start,
                'learning_rate_next':opt.param_groups[0]['lr'],'GPU_peak_GiB':torch.cuda.max_memory_allocated()/2**30}
        records.append(record)
        state={'epoch':epoch,'model':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
               'numpy_rng_state':rng.bit_generator.state,'torch_rng_state':torch.get_rng_state(),
               'cuda_rng_state':torch.cuda.get_rng_state_all(),'records':records,'resume_interface':False}
        save_torch(OUT/'last.pt',state)
        if m['mean_mse']<best-1e-7:
            best=m['mean_mse'];best_epoch=epoch;stale=0
            save_torch(OUT/'best.pt',{'epoch':epoch,'model':net.state_dict(),'validation':m,'source':str(Path(__file__).resolve())})
        else:stale+=1
        write(OUT/'training_log.json',records)
        progress('epoch_complete',**record,best_epoch=best_epoch,best_validation_mse=best,stale_epochs=stale)
        if epoch>=TF_EPOCHS+6 and stale>=PATIENCE:break
    checkpoint=torch.load(OUT/'best.pt',map_location=device,weights_only=True);net.load_state_dict(checkpoint['model']);net.eval()
    final={}
    for split in ('val','holdout'):
        xs,ys=data[split];pred=predict_history(net,xs,ys,device)
        np.save(OUT/f'{split}_prediction.npy',pred,allow_pickle=False)
        truth=np.asarray(ys[:,:,40,:2],dtype=np.float64)/SCALE
        final[split]=metric(pred,truth)
    for sc in ('ssp126','ssp585'):
        fx=np.load(OUT/f'{sc}_annual.npy',mmap_mode='r');fy=zip_memmap(TEST/f'test_{sc}.npz','test_y0.npy')
        pred=np.empty((6171,15,2),np.float32)
        for start in range(0,6171,BATCH):
            stop=min(start+BATCH,6171)
            a=torch.from_numpy(np.array(fx[start:stop])).to(device)
            initial=torch.from_numpy(restore_future(fy[start:stop])).to(device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):p=net.forecast(a,initial)
            pred[start:stop]=p.cpu().numpy()
        assert np.isfinite(pred).all() and pred.min()>=-1e-5
        pred=np.maximum(pred,0.);np.save(OUT/f'{sc}_prediction.npy',pred,allow_pickle=False)
        progress('future_predicted',scenario=sc,rows=len(pred)*15)
    result={'complete':True,'best_epoch':best_epoch,'epochs_completed':len(records),'site_count_each_epoch':52814,
            'trajectories_each_epoch':52814*15,'train_years':40,'history':final,'model_sha256':sha(OUT/'best.pt'),
            'elapsed_minutes':(time.perf_counter()-t0)/60,'model_method':'autoregressive annual 7-state, 15-age initial profile',
            'test_y0':'empirical R2 inverse, not organizer confirmed','test_input':'static and CO2 empirical inverse; CO2 centered per site',
            'metric_warning':'historical validation and holdout have been examined in earlier experiments',
            'full_data_scope':'52814 train sites; validation 338 and holdout 1000 sites excluded for evaluation',
            'trained_without_future_labels':True,'submission_created':False,'originals_modified':False}
    write(OUT/'training_complete.json',result);progress('training_complete',**result)

if __name__=='__main__':train()
