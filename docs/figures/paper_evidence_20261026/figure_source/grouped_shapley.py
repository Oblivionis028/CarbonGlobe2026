"""Enumerate a seven-player, empirical interventional Shapley game for all S1-S5.

All 128 coalitions are evaluated, with the same 16 training-background sites at
the foreground's fixed age. This is exact for the defined grouped empirical game,
not an assertion of exact conditional SHAP over all correlated raw variables.
"""
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
a=ap.parse_args();root=a.project.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'src'))
import torch,lightgbm as lgb
from carbonglobe.v2 import TemporalGRU,normalize_initial
from carbonglobe.core import AGES,SCALE
torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
cache=root/'artifacts/cache/cg_expanded_31ca48c962b56939';runs=root/'artifacts/runs'
r1=runs/'20261026_101258_559556_v1_cg_52814';r2=runs/'20261026_101258_559556_v2_cg_52814'
held=np.load(cache/'holdout_ids.npy',mmap_mode='r');train=np.load(cache/'train_ids.npy',mmap_mode='r')
fg_pos=np.sort(np.random.default_rng(20261102).choice(1000,32,replace=False));bg_pos=np.sort(np.random.default_rng(20261103).choice(len(train),16,replace=False))
fg_ids=np.asarray(held[fg_pos]);bg_ids=np.asarray(train[bg_pos]);age_idx=np.array([1,5,8]);assert not np.intersect1d(fg_ids,bg_ids).size
groups=[[0,*range(2,8),*range(34,129,4)],[1,*range(33,129,4)],list(range(8,32)),list(range(35,129,4)),list(range(36,129,4)),list(range(129,136))]
assert sorted(c for g in groups for c in g)==[i for i in range(136) if i!=32]
labels=['Temperature','Water','CO2','Solar radiation','Wind','Soil properties','Initial states (7)']
protocol=dict(status='running',foreground_sites=fg_ids.tolist(),background_training_sites=bg_ids.tolist(),ages=AGES[age_idx].tolist(),
    players=labels,coalitions=128,method='Exact enumeration of seven groups, with empirical marginal/interventional replacement and age fixed.',
    output='Projected year-40 predictions in competition units, converted to physical target units for display.',
    scope='Finite-reference grouped game: not exact conditional SHAP over raw features, not age attribution, not causal effects. Hybrids can violate physical correlations.',
    reproducibility='Foreground seed 20261102; background seed 20261103. Same coalitions and backgrounds for all five candidate models.')
(out/'grouped_shapley_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');start=time.perf_counter()
with np.load(r2/'normalization.npz') as z:stats={k:z[k] for k in z.files}
raw=np.load(root/'data/carbonglobe/data_global/glob_X_fea.npy',mmap_mode='r')
fx=(np.asarray(raw[fg_ids],dtype='float32')-stats['x_mean'])/(stats['x_std']+1e-10)
bx=(np.asarray(raw[bg_ids],dtype='float32')-stats['x_mean'])/(stats['x_std']+1e-10)
assert np.max(np.abs(fx[...,32]-bx[:1,...,32]))<1e-6
fy=np.asarray(np.load(cache/'holdout_y.npy',mmap_mode='r')[fg_pos,:,0][:,age_idx],dtype='float32').reshape(-1,7)
by=np.asarray(np.load(cache/'train_y.npy',mmap_mode='r')[bg_pos,:,0][:,age_idx],dtype='float32').reshape(-1,7)
fz,fb=normalize_initial(fy,stats);bz,bb=normalize_initial(by,stats)
fg_feature_rows=(fg_pos[:,None]*15+age_idx).reshape(-1);bg_feature_rows=(bg_pos[:,None]*15+age_idx).reshape(-1)
ff=np.asarray(np.load(cache/'holdout_features.npy',mmap_mode='r')[fg_feature_rows]);bf=np.asarray(np.load(cache/'train_features.npy',mmap_mode='r')[bg_feature_rows])
nf=96;nb=16;fi=np.repeat(np.arange(nf),nb);bi=np.tile(np.arange(nb),nf);ai=np.repeat(np.arange(nf)%3,nb)
fsite=fi//3;binit=bi*3+ai
fg_x=torch.as_tensor(fx,device='cuda');bg_x=torch.as_tensor(bx,device='cuda')
fg_z=torch.as_tensor(fz,device='cuda');bg_z=torch.as_tensor(bz,device='cuda');fg_b=torch.as_tensor(fb,device='cuda');bg_b=torch.as_tensor(bb,device='cuda')
age=torch.as_tensor(AGES[age_idx][ai].astype('float32'),device='cuda')
models={}
for mode in ['direct','recursive']:
    c=torch.load(r2/('best_'+mode+'.pt'),map_location='cpu',weights_only=True);m=TemporalGRU(c['monthly_hidden'],c['annual_hidden']).cuda();m.load_state_dict(c['state_dict']);m.eval();models[mode]=m
trees=[lgb.Booster(model_file=str(r1/(n+'.txt'))) for n in ['height','agb']]
coalition={n:np.empty((128,nf,2),dtype='float64') for n in ['S1','S2','S3']};half={n:np.empty_like(v) for n,v in coalition.items()}
@torch.inference_mode()
def compute(mask):
    val={m:[] for m in models}
    for offset in range(0,len(fi),256):
        sl=slice(offset,min(offset+256,len(fi)));fidx=fi[sl];bidx=bi[sl];aidx=binit[sl]
        x=bg_x[bidx].clone()
        for k,columns in enumerate(groups):
            if mask&(1<<k):x[...,columns]=fg_x[fsite[sl]][...,columns]
        iz=fg_z[fidx] if mask&64 else bg_z[aidx];ib=fg_b[fidx] if mask&64 else bg_b[aidx]
        for mode,model in models.items():
            with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x,iz,ib,age[sl],mode)
            val[mode].append(np.maximum(p[:,-1].float().cpu().numpy(),0.))
    features=bf[binit].copy()
    for k,columns in enumerate(groups):
        if mask&(1<<k):
            cols=[j*136+c for j in range(3) for c in columns];features[:,cols]=ff[fi][:,cols]
    if mask&64:features[:,408:415]=ff[fi,408:415]
    tree=np.maximum(np.stack([m.predict(features,num_threads=4) for m in trees],axis=1),0.)
    return {'S1':tree,'S2':np.concatenate(val['recursive']),'S3':np.concatenate(val['direct'])}
for mask in range(128):
    val=compute(mask)
    for n,p in val.items():
        p=p.reshape(nf,nb,2);coalition[n][mask]=p.mean(1);half[n][mask]=p[:,:8].mean(1)
    if mask%16==15:print(f'Grouped Shapley: {mask+1}/128 coalitions',flush=True)
for d in [coalition,half]:
    d['S4']=(d['S2']+d['S3'])*.5;d['S5']=d['S1']*.5+(d['S2']+d['S3'])*.25
def shapley(value):
    phi=np.zeros((nf,7,2),dtype='float64')
    for player in range(7):
        for mask in range(128):
            if not mask&(1<<player):phi[:,player]+=(value[mask|(1<<player)]-value[mask])/(7*math.comb(6,mask.bit_count()))
    return phi
arrays={'foreground_site_ids':fg_ids,'foreground_rows':fg_feature_rows,'background_site_ids':bg_ids,'initial_ages':np.tile(AGES[age_idx],32)};checks={}
for n,value in coalition.items():
    phi=shapley(value);phi8=shapley(half[n]);error=float(np.abs(value[0]+phi.sum(1)-value[-1]).max());assert error<1e-8
    arrays[n+'_values']=value;arrays[n+'_phi']=phi*SCALE;arrays[n+'_phi_bg8']=phi8*SCALE;arrays[n+'_base']=value[0]*SCALE;arrays[n+'_endpoint']=value[-1]*SCALE
    importance=np.abs(phi).mean(0);importance8=np.abs(phi8).mean(0)
    checks[n]=dict(additivity_max_abs_scaled=error,mean_abs_contribution_raw=(importance*SCALE).tolist(),
        reference_8_vs_16_relative_L1=(np.abs(importance-importance8).sum(0)/np.maximum(importance.sum(0),1e-10)).tolist())
np.testing.assert_allclose(arrays['S4_phi'],.5*(arrays['S2_phi']+arrays['S3_phi']),atol=1e-8)
np.testing.assert_allclose(arrays['S5_phi'],.5*arrays['S1_phi']+.25*(arrays['S2_phi']+arrays['S3_phi']),atol=1e-8)
np.savez_compressed(out/'grouped_shapley_arrays.npz',**arrays)
protocol.update(status='complete',seconds=time.perf_counter()-start,checks=checks,
    fusion_linearity_verified=True,finite_background_sensitivity='Importance from the first 8 versus all 16 reference sites is retained; reference sensitivity is not hidden.')
(out/'grouped_shapley_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'status':'complete','seconds':protocol['seconds'],'additivity_max':max(c['additivity_max_abs_scaled'] for c in checks.values())}),flush=True)
