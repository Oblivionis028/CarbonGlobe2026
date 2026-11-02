"""T5: shared cross-age5-year state updates; full-site early/full protocols.

Known H/AGB only; no uncertain five ecological initial inverses. All monthly
forcing contributed to existing7 annual summaries. All sites, ages, and40
years retained for the final model. Always evaluates a full free rollout.
"""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,shutil,sys,time,traceback
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1];P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.dont_write_bytecode=True;sys.path[:0]=[str(P/'src'),str(P/'scripts/resilient_v2')]
from carbonglobe.data import zip_memmap
from carbonglobe.profile_data import restore_future

CACHE=P/'artifacts/cache/cg_expanded_31ca48c962b56939'
ANNUAL=ROOT/'outputs/SLD1_full_20261102'
OUT=ROOT/'outputs/P0040_T5_full_20261102'
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],np.float32)
SCALE=np.array([10.90645,3.39567]);BEGIN=time.perf_counter()


def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(q,p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False);assert not a.flags.writeable;return a
def status(stage,**extra):
    r={'updated_at':now(),'stage':stage,'seconds':time.perf_counter()-BEGIN,'output':str(OUT),**extra}
    write(OUT/'progress.json',r);write(ROOT/'outputs/P0040_T5_current.json',r);print(json.dumps(r,ensure_ascii=True),flush=True)
def save(p,x):
    q=Path(p).with_suffix('.tmp');torch.save(x,q);os.replace(q,p)
def metric(p,y):
    e=(np.asarray(p,dtype='float64')-y)**2
    return {'MSE':float(e.mean()),'height_MSE':float(e[...,0].mean()),'AGB_MSE':float(e[...,1].mean())}


def annual(x):
    # Exact same order as SLD1: Tair,P,q,SW,wind,CO2,Tair monthly range.
    h=x[...,33:129].reshape(*x.shape[:3],24,4)
    return np.stack([x[...,0].mean(2),x[...,1].mean(2),h[...,0].mean((2,3)),h[...,2].mean((2,3)),
        h[...,3].mean((2,3)),x[...,8:32].mean((2,3)),x[...,0].max(2)-x[...,0].min(2)],-1).astype('float32')


class FiveYearOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.site=nn.Sequential(nn.Linear(51,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(262,128),nn.SiLU(),nn.Linear(128,2))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,state,climate5,static,ages):
        b=len(state);assert state.shape==(b,15,2) and climate5.shape==(b,5,7)
        environmental=torch.cat([climate5.mean(1),climate5.std(1,unbiased=False)],-1)
        embedding=self.site(torch.cat([state.reshape(b,30),static,environmental],-1))
        gaps=state.amax(1,keepdim=True)-state
        age=torch.stack([ages/600.,torch.log1p(ages)/np.log(601.)],-1)
        local=torch.cat([embedding[:,None].expand(-1,15,-1),state,gaps,age],-1)
        return state+self.head(local).float()


def prepare():
    derived=OUT/'derived';derived.mkdir()
    original=mmap(P/'data/carbonglobe/data_global/glob_X_fea.npy');sources={}
    for split,n in [('train',52814),('val',338),('holdout',1000)]:
        labels=mmap(CACHE/(split+'_y.npy'));ids=mmap(CACHE/(split+'_ids.npy'))
        assert labels.shape==(n,15,41,7)
        state=np.lib.format.open_memmap(derived/(split+'_state.npy'),mode='w+',shape=(n,15,41,2),dtype='float32')
        for i in range(0,n,256):state[i:i+256]=(np.asarray(labels[i:i+256,:,:,:2],dtype='float64')/SCALE).astype('float32')
        state.flush()
        ac=mmap(ANNUAL/(split+'_annual.npy'));sc=mmap(ANNUAL/(split+'_static.npy'))
        assert ac.shape==(n,40,7) and sc.shape==(n,7)
        # Validate reuse against actual original monthly forcing on a bounded block.
        np.testing.assert_array_equal(ac[:4],annual(np.array(original[ids[:4]],dtype='float32')))
        sources[split]={'states_source':str(CACHE/(split+'_y.npy')),'annual_source':str(ANNUAL/(split+'_annual.npy')),
            'annual_sha256':sha(ANNUAL/(split+'_annual.npy')),'state_cache_sha256':sha(derived/(split+'_state.npy')),
            'state_shape':list(state.shape),'all_sites':n}
        status('compact_data_prepared',split=split,sites=n)
    f=np.lib.format.open_memmap(derived/'future_annual.npy',mode='w+',shape=(12342,40,7),dtype='float32')
    fs=np.empty((12342,7),dtype='float32');fy=np.empty((12342,15,2),dtype='float32')
    for j,scenario in enumerate(['ssp126','ssp585']):
        path=P/'data/competition/public'/('test_'+scenario+'.npz');x,y=zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
        for i in range(0,6171,128):
            end=min(i+128,6171);a=j*6171+i;b=j*6171+end
            chunk=np.array(x[i:end],dtype='float32');f[a:b]=annual(chunk);fs[a:b]=chunk[:,0,0,129:136]
            fy[a:b]=(restore_future(y[i:end])[:,:,:2].astype('float64')/SCALE).astype('float32')
    f.flush();np.save(derived/'future_static.npy',fs,allow_pickle=False);np.save(derived/'future_state.npy',fy,allow_pickle=False)
    write(OUT/'sources.json',sources)


def upload(years):
    train=mmap(ANNUAL/'train_annual.npy')[:,:years]
    cm=train.mean((0,1),dtype='float64').astype('float32');cs=np.maximum(train.std((0,1),dtype='float64'),1e-6).astype('float32')
    s=mmap(ANNUAL/'train_static.npy');sm=s.mean(0,dtype='float64').astype('float32');ss=np.maximum(s.std(0,dtype='float64'),1e-6).astype('float32')
    norm={'clim_mean':cm,'clim_std':cs,'static_mean':sm,'static_std':ss}
    data={}
    for split in ['train','val','holdout']:
        source=mmap(OUT/'derived'/(split+'_state.npy'));n=len(source)
        y=torch.empty((n,15,years+1,2),device='cuda',dtype=torch.float32)
        for i in range(0,n,512):y[i:i+512]=torch.as_tensor(np.array(source[i:i+512,:,:years+1]),device='cuda')
        climate=torch.as_tensor((np.asarray(mmap(ANNUAL/(split+'_annual.npy'))[:,:years])-cm)/cs,device='cuda')
        static=torch.as_tensor((np.asarray(mmap(ANNUAL/(split+'_static.npy')))-sm)/ss,device='cuda')
        data[split]={'y':y,'climate':climate,'static':static}
    return data,norm


def window(data,sites,origins,horizon=5):
    t=origins[:,None]+torch.arange(horizon,device='cuda')[None]
    return data['climate'][sites[:,None],t]


def rollout(model,state,climate,static,age_start=0):
    ages=torch.as_tensor(AGES,device='cuda')[None].expand(len(state),-1)+age_start
    values=[]
    for t in range(0,climate.shape[1],5):
        state=model(state,climate[:,t:t+5],static,ages+t).clamp_min(0.);values.append(state)
    return torch.stack(values,2)


@torch.inference_mode()
def evaluate(model,data,years):
    model.eval();pred=[]
    for i in range(0,len(data['y']),512):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            value=rollout(model,data['y'][i:i+512,:,0],data['climate'][i:i+512],data['static'][i:i+512])[:,:,-1]
        assert torch.isfinite(value).all();pred.append(value.float().cpu().numpy())
    result=np.concatenate(pred)
    truth=np.asarray(data['y'][:,:,years].cpu(),dtype='float64')
    return result,metric(result,truth)


def train(years):
    root=OUT/('early20' if years==20 else 'history40');root.mkdir()
    torch.manual_seed(20261102);data,norm=upload(years);np.savez(root/'normalization.npz',**norm)
    model=FiveYearOperator().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    # Zero-initialized update preserves the input exactly over an arbitrary rollout.
    with torch.inference_mode():
        s=data['train']['y'][:8,:,0];p=rollout(model,s,data['train']['climate'][:8],data['train']['static'][:8])
        torch.testing.assert_close(p,s[:,:,None].expand_as(p),rtol=0,atol=0)
    stages=[('single5',1,5),('closed10',2,6),('closed_full',years//5,20)]
    history=[];best=float('inf');stale=0;epoch=0
    for phase,steps,epochs in stages:
        for _ in range(epochs):
            epoch+=1;start=time.perf_counter();model.train();total=0.;seen=0
            if phase=='closed_full':origins_count=1
            else:origins_count=years-5*steps+1
            count=52814*origins_count;order=torch.randperm(count,device='cuda')
            for first in range(0,count,1024):
                ind=order[first:first+1024];sites=ind//origins_count;origin=ind%origins_count
                if phase=='closed_full':origin.zero_()
                state=data['train']['y'][sites,:,origin];initial_ages=torch.as_tensor(AGES,device='cuda')[None]+origin[:,None]
                losses=[]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    for step in range(steps):
                        t=origin+step*5
                        state_raw=model(state,window(data['train'],sites,t),data['train']['static'][sites],initial_ages+step*5)
                        truth=data['train']['y'][sites,:,t+5]
                        losses.append((state_raw.float()-truth).square().mean())
                        state=state_raw.clamp_min(0.)
                    loss=.5*torch.stack(losses).mean()+.5*losses[-1]
                assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                seen+=len(ind);total+=float(loss.detach())*len(ind)
                if first%(1024*200)==0:status('training',years=years,phase=phase,epoch=epoch,seen_site_windows=seen,total_site_windows=count)
            assert seen==count
            val,score=evaluate(model,data['val'],years)
            improved=score['MSE']<best-1e-6
            if improved:
                best=score['MSE'];stale=0
                save(root/'best.pt',{'state_dict':model.state_dict(),'years':years,'epoch':epoch,'phase':phase})
                np.save(root/'val_scaled.npy',val.reshape(-1,2).astype('float64'),allow_pickle=False)
            elif phase=='closed_full':stale+=1
            rec={'epoch':epoch,'phase':phase,'years':years,'train_loss':total/seen,'full_rollout_validation':score,
                'seen_site_windows':seen,'site_windows_expected':count,'supervised_cohort_updates':seen*15*steps,
                'seconds':time.perf_counter()-start,'best_full_rollout_MSE':best}
            history.append(rec);write(root/'history.json',history);status('epoch_complete',**rec)
            for g in optimizer.param_groups:g['lr']*=.98
            if phase=='closed_full' and stale>=6:break
    saved=torch.load(root/'best.pt',map_location='cuda',weights_only=True);model.load_state_dict(saved['state_dict']);model.eval()
    result={'years':years,'selected_epoch':saved['epoch'],'selected_phase':saved['phase'],'epochs_run':len(history),'historical':{},
        'training_sites_all52814':True,'current_best_not_replaced':True,'public_score':None}
    for split in ['val','holdout']:
        pred,score=evaluate(model,data[split],years);result['historical'][split]=score
        np.save(root/(split+'_scaled.npy'),pred.reshape(-1,2).astype('float64'),allow_pickle=False)
    if years==20:
        # Only true state20 once; no later ecological truth enters the rollout.
        for split in ['val','holdout']:
            s=mmap(OUT/'derived'/(split+'_state.npy'));cl=mmap(ANNUAL/(split+'_annual.npy'))
            static=mmap(ANNUAL/(split+'_static.npy'));pred=[]
            for i in range(0,len(s),512):
                state=torch.as_tensor(np.array(s[i:i+512,:,20]),device='cuda')
                x=torch.as_tensor((np.asarray(cl[i:i+512,20:40])-norm['clim_mean'])/norm['clim_std'],device='cuda')
                st=torch.as_tensor((np.asarray(static[i:i+512])-norm['static_mean'])/norm['static_std'],device='cuda')
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):value=rollout(model,state,x,st,age_start=20)[:,:,-1]
                pred.append(value.float().cpu().numpy())
            pred=np.concatenate(pred);truth=np.asarray(s[:,:,40],dtype='float64')
            result['historical'][split+'_late20']=metric(pred,truth)
            np.save(root/(split+'_late20_scaled.npy'),pred.reshape(-1,2).astype('float64'),allow_pickle=False)
    else:
        fs=mmap(OUT/'derived/future_state.npy');fc=mmap(OUT/'derived/future_annual.npy');st=mmap(OUT/'derived/future_static.npy');pred=[]
        for i in range(0,len(fs),512):
            a=torch.as_tensor(np.array(fs[i:i+512]),device='cuda')
            b=torch.as_tensor((np.asarray(fc[i:i+512])-norm['clim_mean'])/norm['clim_std'],device='cuda')
            c=torch.as_tensor((np.asarray(st[i:i+512])-norm['static_mean'])/norm['static_std'],device='cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):value=rollout(model,a,b,c)[:,:,-1]
            assert torch.isfinite(value).all();pred.append(value.float().cpu().numpy())
        value=np.concatenate(pred).reshape(-1,2).astype('float64');assert value.shape==(185130,2) and (value>=0).all()
        np.save(root/'future_scaled.npy',value,allow_pickle=False)
    write(root/'results.json',result);status('model_complete',**result)
    del data,model,optimizer;torch.cuda.empty_cache()


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    cfg={'created_at':now(),'model':'shared5-year H/AGB state update, 8 free steps for year40',
        'hypothesis':'shorter update and many historical starting states reduce dependence on a single40-year input relationship',
        'known_limits':'H/AGB may not be a complete Markov state; annual summaries lose within-year ordering; causal CO2 response is not identified',
        'input':'15 H/AGB state pairs, actual ages,7 static drivers,7 annual forcing summaries',
        'annual_order':['Tair','precip','humidity','shortwave','wind','CO2','Tair_monthly_range'],
        'original_data_readonly':True,'uses_all_months_in_summaries':True,'training_sites':52814,'all15ages':True,
        'stages':{'single5_epochs':5,'closed10_epochs':6,'closed_full_epochs_max':20,'closed_full_patience':6},
        'two_protocols':'all sites first20 years then held late20 diagnostic; separate all40-year final model',
        'normalization':'CG training inputs in each protocol only','model_selection':'CG validation full free rollout only',
        'historical_check_reused_not_blind':True,'full40_years_not_guaranteed_by20year_check':True,
        'new_forecast_public_score':None,'automatic_submission':False,'originals_never_uploaded':True}
    write(OUT/'protocol.json',cfg);shutil.copy2(__file__,OUT/'source.py')
    prepare()
    for years in [20,40]:train(years)
    status('complete',public_score=None)


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():
            (OUT/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');status('failed',error=traceback.format_exc()[-2000:])
        raise
