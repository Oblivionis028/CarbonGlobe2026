"""Frozen-model, grouped input replacement sensitivity. No training or uploads."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import sys,time
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
a=ap.parse_args();root=a.project.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'src'))
import torch
from carbonglobe.v2 import TemporalGRU,normalize_initial
from carbonglobe.core import AGES,SCALE
torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
assert torch.cuda.is_available()
r=root/'artifacts/runs/20261026_101258_559556_v2_cg_52814';cache=root/'artifacts/cache/cg_expanded_31ca48c962b56939'
ids=np.load(cache/'holdout_ids.npy',mmap_mode='r');selected=np.sort(np.random.default_rng(20261101).choice(len(ids),64,replace=False))
groups={'Temperature':[0,*range(2,8),*range(34,129,4)],'Water':[1,*range(33,129,4)],
    'CO2':list(range(8,32)),'Solar radiation':list(range(35,129,4)),
    'Wind':list(range(36,129,4)),'Soil properties':list(range(129,136))}
protocol=dict(status='running',seed=20261101,sites=64,ages=15,site_ids=ids[selected].tolist(),
    perturbation='Replace a prespecified input group in one 10-year block with its training mean (zero after model standardization). Initial-state tests replace one initial raw state by its training mean and update its dependent initial target base.',
    years=[[1,10],[11,20],[21,30],[31,40]],groups=groups,
    limitation='Sensitivity to constructed replacements, not SHAP, causal effects, or forecast confidence intervals.',models_frozen=True)
(out/'sensitivity_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
started=time.perf_counter()
with np.load(r/'normalization.npz') as z:stats={k:z[k] for k in z.files}
raw=np.load(root/'data/carbonglobe/data_global/glob_X_fea.npy',mmap_mode='r');raw_y=np.load(cache/'holdout_y.npy',mmap_mode='r')
x=np.asarray(raw[ids[selected]],dtype='float32');x=(x-stats['x_mean'])/(stats['x_std']+1e-10)
initial=np.asarray(raw_y[selected,:,0],dtype='float32').reshape(-1,7)
truth=np.asarray(raw_y[selected,:,-1,:2],dtype='float64').reshape(-1,2)/SCALE
z,base=normalize_initial(initial,stats);ages=np.tile(AGES,64).astype('float32')
gpu_x=torch.as_tensor(x,device='cuda');gpu_z=torch.as_tensor(z,device='cuda');gpu_base=torch.as_tensor(base,device='cuda');gpu_age=torch.as_tensor(ages,device='cuda')
models={}
for mode in ['direct','recursive']:
    c=torch.load(r/('best_'+mode+'.pt'),map_location='cpu',weights_only=True)
    m=TemporalGRU(c['monthly_hidden'],c['annual_hidden']).cuda();m.load_state_dict(c['state_dict']);m.eval();models[mode]=m

@torch.inference_mode()
def predict(model,mode,altered_x=None,initial_j=None):
    gx=gpu_x if altered_x is None else altered_x
    iz,ib=gpu_z,gpu_base
    if initial_j is not None:
        iz=gpu_z.clone();iz[:,initial_j]=0
        if initial_j<2:
            ib=gpu_base.clone();ib[:,initial_j]=float(stats['y_mean'][initial_j]/SCALE[initial_j])
    values=[]
    for start in range(0,len(gpu_z),256):
        rows=torch.arange(start,min(start+256,len(gpu_z)),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(gx[rows//15],iz[rows],ib[rows],gpu_age[rows],mode)
        values.append(p[:,-1].float().cpu().numpy())
    return np.maximum(np.concatenate(values).astype('float64'),0)

arrays={'site_ids':ids[selected],'truth':truth};report={}
for mode,model in models.items():
    p0=predict(model,mode);e0=((p0-truth)**2).mean(0);effects=np.empty((6,4,2));change=np.empty_like(effects)
    for i,(name,columns) in enumerate(groups.items()):
        for decade in range(4):
            changed=gpu_x.clone();changed[:,decade*10:(decade+1)*10,:,columns]=0
            p=predict(model,mode,changed)
            effects[i,decade]=(((p-truth)**2).mean(0)-e0)/e0*100
            change[i,decade]=(np.abs(p-p0)*SCALE).mean(0)
        print(mode+': '+name+' complete',flush=True)
    initial_effect=[];initial_change=[]
    for j in range(7):
        p=predict(model,mode,initial_j=j)
        initial_effect.append((((p-truth)**2).mean(0)-e0)/e0*100)
        initial_change.append((np.abs(p-p0)*SCALE).mean(0))
    arrays[mode+'_baseline']=p0;arrays[mode+'_effects']=effects;arrays[mode+'_change_raw']=change
    arrays[mode+'_initial_effects']=np.array(initial_effect);arrays[mode+'_initial_change_raw']=np.array(initial_change)
    report[mode]=dict(baseline_mse=e0.tolist(),all_finite=bool(np.isfinite(effects).all()),max_percent_mse_change=float(effects.max()))
    print(mode+': initial-state sensitivity complete',flush=True)
np.savez_compressed(out/'sensitivity_arrays.npz',**arrays)
protocol.update(status='complete',seconds=time.perf_counter()-started,results=report)
(out/'sensitivity_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'status':'complete','seconds':protocol['seconds'],'results':report}),flush=True)
