"""Audit frozen LB3 on known CG labels, preserving heterogeneous input policies.

No training, future-label inference, CSV generation, or external requests.
Synthetic encoding is conditional on the empirical R2 formula, not official truth.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE = PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
OUT = ROOT/'outputs/LB3_historical_replay_20261102'
SEEDS = [20261026, 20261027, 20261028]
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
OFFSET = np.array([-.900947,-.401412,-.532395,.117938,.259026,.127815,.084656])
FACTOR = np.array([.876341,.876,.8413,.954,.844,.8438,.8588])
PROFILE = PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive'
CLOSE = PROJECT/'artifacts/runs/20261027_005556_v2_closeout_full/runs'
OLDV2 = PROJECT/'artifacts/runs/20261026_101258_559556_v2_cg_52814'
V34 = ROOT/'outputs/V34_完整双路线_20261031_024755/combined'
RINV = ROOT/'outputs/C2初态还原对照_20261027_223047'
PROVENANCE = {}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def arr(p, endpoint=True):
    p = Path(p)
    a = np.load(p,mmap_mode='r',allow_pickle=False)
    assert not a.flags.writeable
    PROVENANCE[str(p)] = {'sha256':sha(p),'shape':list(a.shape),'dtype':str(a.dtype)}
    if endpoint and a.ndim == 3:
        a = a[:,-1]
    a = np.asarray(a,dtype='float64')
    assert np.isfinite(a).all()
    return a


def pos(a):
    return np.maximum(a,0.)


def stats(p,y):
    sq = (p-y)**2
    by = sq.reshape(-1,15,2).mean(0)
    return {'MSE':float(sq.mean()),'height_MSE':float(sq[:,0].mean()),
            'AGB_MSE':float(sq[:,1].mean()),'mean_signed_error':(p-y).mean(0).tolist(),
            'zero_fraction':(p==0).mean(0).tolist(),
            'by_age':{str(a):{'height':float(b[0]),'AGB':float(b[1])} for a,b in zip(AGES,by)}}


def cached(split):
    """Historical raw inputs or actual future inputs, without inventing policies."""
    window = 'validation' if split == 'val' else 'historical_check'
    groups = {'lgb':[],'profile':[],'control':[]}
    for seed in SEEDS:
        for arm in groups:
            d = PROFILE/(('lgb_seed' if arm == 'lgb' else 'gru_history40_seed')+str(seed))
            if split == 'future':
                name = ('profile' if arm == 'lgb' else arm)+'_future_raw_scaled.npy'
            elif arm == 'lgb':
                name = 'profile_'+split+'_endpoint.npy'
            else:
                name = arm+'_'+window+'_trajectory.npy'
            groups[arm].append(pos(arr(d/name)))
    lgb,gru,control = [np.mean(groups[a],axis=0) for a in ['lgb','profile','control']]
    family = .5*lgb+.5*gru
    tfroot = PROJECT/'artifacts/runs/20261028_132647_v3_transformer_full/transformer_history40_seed20261026'
    tf = pos(arr(tfroot/('profile_future_raw_scaled.npy' if split=='future' else 'profile_'+window+'_trajectory.npy')))
    fixedpath = ROOT/'outputs/V31_全量训练_20261029/history40'/('fixed_future_raw_scaled.npy' if split=='future' else 'fixed_'+window+'_trajectory.npy')
    fixed = .5*lgb+.5*np.mean([pos(arr(fixedpath)),groups['profile'][1],groups['profile'][2]],axis=0)
    base = arr(V34/(split+'_benchmark0085.npy'))
    attention = pos(arr(ROOT/'outputs/V33_全量执行_20261030_104945/neural'/(split+'_raw_scaled.npy')))
    nc1 = arr(ROOT/'outputs/NCO2_AGB_full_20261031_173343'/(split+'_candidate.npy'))
    ncw = arr(ROOT/'outputs/NCW5_full_20261101_101951'/(split+'_candidate.npy'))
    c2=[];c3=[]
    for seed in SEEDS:
        d=CLOSE/('history40_seed'+str(seed))
        suffix='_future_raw_scaled.npy' if split=='future' else '_'+window+'_trajectory.npy'
        c2.append(pos(arr(d/('anchored'+suffix))))
        c3.append(pos(arr(d/('unanchored'+suffix))))
    c2,c3=np.mean(c2,axis=0),np.mean(c3,axis=0)
    if split=='future':
        r1=arr(RINV/'raw/inverse_HA_final_mean_scaled.npy')
        r2=arr(RINV/'raw/inverse_7vars_final_mean_scaled.npy')
        corrected=arr(PROJECT/'artifacts/runs/20261028_183711_followup_diagnostics/legacy_corrected/inverse7_4models.npy',endpoint=False)
        u2=pos(corrected[1:]).mean(0)
        s2=pos(arr(PROJECT/'artifacts/releases/CG52814_five_candidates_20261026_142645/recursive_raw_scaled.npy'))
        # The submitted CSV is authoritative for old tree output precision.
        s1=FUTURE[28].reshape(-1,2).copy(); v1=FUTURE[29].reshape(-1,2).copy()
    else:
        r1=r2=c2;u2=c3
        s2=pos(arr(OLDV2/('recursive_validation_trajectory.npy' if split=='val' else 'recursive_historical_check_endpoint.npy')))
        s1=old_tree(split,False,'S1');v1=old_tree(split,False,'V1')
    lb1=.6777977561813744*nc1+.3080275637412966*attention+.014174680077328921*tf
    return {0:ncw,1:nc1,5:arr(V34/('A_single_'+split+'.npy')),6:arr(V34/('B_full_'+split+'.npy')),
            7:base,8:attention,9:fixed,11:tf,13:u2,14:.5*tf+.5*family,
            15:family,16:lgb,17:gru,18:control,19:r2,20:r1,21:c3,22:c2,23:.5*c2+.5*c3,
            27:s2,28:s1,29:v1,30:lb1}


def old_tree(split,encoded,kind):
    import lightgbm as lgb
    run=PROJECT/'artifacts/runs'/('20261026_101258_559556_v1_cg_52814' if kind=='S1' else '20261025_185113_677145_v1_lightgbm')
    features=np.array(np.load(CACHE/(split+'_features.npy'),mmap_mode='r'),copy=True)
    if encoded:
        features[:,408:415]=(features[:,408:415].astype('float64')*FACTOR+OFFSET).astype('float32')
    outputs=[]
    for name in ['height','agb']:
        p=run/(name+'.txt')
        PROVENANCE[str(p)]={'sha256':sha(p),'type':'frozen_lightgbm'}
        model=lgb.Booster(model_str=p.read_text(encoding='utf-8'))
        outputs.append(model.predict(features,num_threads=2))
    prediction=np.stack(outputs,axis=1)
    if kind=='S1' and split=='val' and not encoded:
        # Original fit stored its validation output as float32.
        prediction=prediction.astype('float32').astype('float64')
    if kind=='V1':
        # Original CSV serialized predictions using .9g; retained here only
        # as a negligible documented numeric mismatch on historical replay.
        if split=='val' and not encoded:
            np.testing.assert_allclose(prediction,arr(run/'validation_pred.npy'),rtol=2e-7,atol=2e-7)
    elif not encoded:
        ref=arr(run/('validation_pred.npy' if split=='val' else 'historical_check_pred.npy'))
        np.testing.assert_allclose(prediction,ref,rtol=2e-7,atol=2e-7)
    return pos(prediction)


def mix(members):
    # Preserve every weight whose magnitude could affect any float64 result.
    result=sum(WEIGHTS[i]*members[i] for i in ACTIVE)
    return pos(result),result


def synthetic_legacy(split):
    """Re-run seven old frozen GRUs after a declared synthetic encoding."""
    keys=['S2']+[arm+str(seed) for arm in ['anchored','unanchored'] for seed in SEEDS]+['inverse_HA']
    prior=read(OUT/'results.json') if (OUT/'results.json').exists() else {}
    prior_errors=prior.get('frozen_inference_probe_errors',{}).get(split)
    if prior_errors is not None and all((OUT/(split+'_synthetic_'+key+'.npy')).is_file() for key in keys):
        return {key:arr(OUT/(split+'_synthetic_'+key+'.npy')) for key in keys},prior_errors
    import torch
    sys.path.insert(0,str(PROJECT/'src'))
    from carbonglobe.v2 import TemporalGRU,normalize_initial
    from carbonglobe.v2_closeout import AnchorGRU
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available()
    specs=[('S2',OLDV2/'best_recursive.pt','recursive')]
    for arm in ['anchored','unanchored']:
        specs += [(arm+str(seed),CLOSE/('history40_seed'+str(seed))/('best_'+arm+'.pt'),arm) for seed in SEEDS]
    with np.load(OLDV2/'normalization.npz',allow_pickle=False) as z:
        norm=dict(z)
    models=[]
    for key,path,mode in specs:
        PROVENANCE[str(path)]={'sha256':sha(path),'type':'frozen_GRU'}
        with np.load(path.parent/'normalization.npz',allow_pickle=False) as z:
            for name in ['x_mean','x_std','y_mean','y_std']:
                np.testing.assert_array_equal(z[name],norm[name])
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=(TemporalGRU() if mode=='recursive' else AnchorGRU()).cuda().eval()
        model.load_state_dict(saved['state_dict'],strict=True);model.requires_grad_(False)
        models.append((key,model,mode))
    ids=np.load(CACHE/(split+'_ids.npy'),mmap_mode='r')
    y=np.load(CACHE/(split+'_y.npy'),mmap_mode='r')
    x=np.load(PROJECT/'data/carbonglobe/data_global/glob_X_fea.npy',mmap_mode='r')
    result={key:np.empty((len(ids)*15,2),np.float32) for key,_,_ in models}
    result['inverse_HA']=np.empty((len(ids)*15,2),np.float64)
    probe_errors={}
    def forward(model,mode,climate,initial):
        z,base=normalize_initial(initial.reshape(-1,7),norm)
        climate=torch.as_tensor(climate,device='cuda')
        z=torch.as_tensor(z,device='cuda');base=torch.as_tensor(base,device='cuda')
        age=torch.as_tensor(np.tile(AGES,len(initial)).astype('float32'),device='cuda')
        values=[]
        for start in range(0,len(base),256):
            rr=torch.arange(start,min(start+256,len(base)),device='cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(climate[rr//15],z[rr],base[rr],age[rr],mode)[:,-1]
            values.append(p.float().cpu().numpy())
        return np.concatenate(values)
    for start in range(0,len(ids),32):
        stop=min(start+32,len(ids));sl=slice(start*15,stop*15)
        climate=np.array(x[ids[start:stop]],dtype='float32')
        climate-=norm['x_mean'];climate/=norm['x_std']+1e-10
        raw=np.array(y[start:stop,:,0],copy=True)
        encoded64=raw.astype('float64')*FACTOR+OFFSET
        decoded=((encoded64-OFFSET)/FACTOR).astype('float32')
        # Tiny fluxes near 1e-11 can lose one float32 ULP in affine roundtrip.
        # An exact-equality requirement here would mistake arithmetic for data corruption.
        np.testing.assert_allclose(decoded,raw,rtol=3e-7,atol=2e-12)
        encoded=encoded64.astype('float32')
        partial=encoded64.copy();partial[...,:2]=(partial[...,:2]-OFFSET[:2])/FACTOR[:2]
        partial=partial.astype('float32');ha=[]
        for key,model,mode in models:
            if start==0:
                refpath=(OLDV2/('recursive_validation_trajectory.npy' if split=='val' else 'recursive_historical_check_endpoint.npy') if key=='S2' else
                         CLOSE/('history40_seed'+key[-8:])/(mode+('_validation_trajectory.npy' if split=='val' else '_historical_check_trajectory.npy')))
                ref=np.load(refpath,mmap_mode='r');ref=ref[:,-1] if ref.ndim==3 else ref
                original=forward(model,mode,climate,raw)
                error=float(np.max(np.abs(original-ref[sl])))
                probe_errors[key]=error
                np.testing.assert_allclose(original,ref[sl],rtol=1e-5,atol=2e-6)
            result[key][sl]=forward(model,mode,climate,encoded)
            if mode=='anchored':
                ha.append(pos(forward(model,mode,climate,partial).astype('float64')))
        result['inverse_HA'][sl]=np.mean(ha,axis=0)
        print(json.dumps({'stage':'frozen_inference','split':split,'sites':stop,'total':len(ids)}),flush=True)
    for key,value in result.items():
        np.save(OUT/(split+'_synthetic_'+key+'.npy'),value,allow_pickle=False)
    del models
    torch.cuda.empty_cache()
    return result,probe_errors


def main():
    global WEIGHTS,ACTIVE,FUTURE
    ap=argparse.ArgumentParser();ap.add_argument('--cached-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    started=time.perf_counter()
    bestfile=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=bestfile.read_bytes()
    registry=read(ROOT/'outputs/LB6_evidence_review_20261102/submission_registry.json')
    assert sha(registry['prediction_matrix'])==registry['prediction_matrix_sha256']
    FUTURE=np.load(registry['prediction_matrix'],mmap_mode='r',allow_pickle=False)
    WEIGHTS=np.array(read(ROOT/'outputs/score_priority_0051_20261101/reviewed_bundle/analysis/review.json')['weights32'])
    ACTIVE=np.flatnonzero(abs(WEIGHTS)>1e-12).tolist()
    dropped=[i for i in range(32) if i not in ACTIVE]
    dropped_bound=float(sum(abs(WEIGHTS[i])*np.max(abs(FUTURE[i])) for i in dropped))
    protocol={'public_best':.064,'no_training_or_new_CSV_or_upload':True,
      'raw_history_is_in_domain_only':True,'synthetic_encoding_empirical_not_official':True,
      'historical_labels_are_not_future_labels':True,'weights_frozen_from_existing_public_feedback':True,
      'active_weights':{str(i):float(WEIGHTS[i]) for i in ACTIVE},
      'discarded_weight_future_absolute_bound':dropped_bound,
      'two_submissions_reserved_last_check':'2026-11-02T12:35:08+08:00'}
    write(OUT/'protocol.json',protocol)
    future=cached('future');checks={}
    for i in ACTIVE:
        error=float(np.max(abs(future[i]-FUTURE[i].reshape(-1,2))))
        checks[str(i)]={'filename':registry['entries'][i]['filename'],'max_abs_difference':error}
        assert error<1e-8,(i,error)
    f,raw=mix(future);best=FUTURE[32].reshape(-1,2)
    np.testing.assert_allclose(f,best,rtol=0,atol=1e-13)
    write(OUT/'future_reconstruction_checks.json',{'member_checks':checks,'LB3_max_abs_difference':float(np.max(abs(f-best))),
        'tiny_weight_omission_bound':dropped_bound,'current_best_pointer_unchanged':before==bestfile.read_bytes()})
    report={'protocol':protocol,'future_reconstruction_max_abs_difference':float(np.max(abs(f-best))),
            'raw_history':{},'synthetic_R2_control':{},'frozen_inference_probe_errors':{}}
    for split in ['val','holdout']:
        y=arr(CACHE/(split+'_target.npy'))
        m=cached(split);p,raw=mix(m)
        np.save(OUT/(split+'_raw_history_LB3.npy'),p,allow_pickle=False)
        report['raw_history'][split]={'LB3':stats(p,y),'NC1':stats(m[1],y),'family0088':stats(m[15],y),
            'raw_negative_fraction':(raw<0).mean(0).tolist(),
            'component_metrics':{str(i):stats(m[i],y) for i in ACTIVE}}
        if not args.cached_only:
            s,errors=synthetic_legacy(split)
            m[27]=pos(s['S2'].astype('float64'))
            m[22]=np.mean([pos(s['anchored'+str(seed)].astype('float64')) for seed in SEEDS],axis=0)
            c3encoded=np.mean([pos(s['unanchored'+str(seed)].astype('float64')) for seed in SEEDS],axis=0)
            m[23]=.5*m[22]+.5*c3encoded
            m[20]=s['inverse_HA']
            m[28]=old_tree(split,True,'S1');m[29]=old_tree(split,True,'V1')
            p,raw=mix(m)
            np.save(OUT/(split+'_synthetic_R2_LB3.npy'),p,allow_pickle=False)
            xgbroot=PROJECT/'artifacts/releases/LB4_public0066_20261102_114620/model/sources/XGB174_frozen'
            xgb=arr(xgbroot/(split+'_scaled.npy'))
            dht=arr(ROOT/'outputs/DHT1_endpoint_full_20261101'/(split+'_scaled.npy'))
            lb4=.75*p+.25*xgb
            lb5=p.copy();lb5[:,1]=lb4[:,1]
            lb6=.85*p+.15*dht
            variants={'LB3':p,'LB4':lb4,'LB5':lb5,'LB6':lb6}
            report['synthetic_R2_control'][split]={name:stats(v,y) for name,v in variants.items()}
            report['synthetic_R2_control'][split]['component_metrics']={str(i):stats(m[i],y) for i in ACTIVE}
            report['frozen_inference_probe_errors'][split]=errors
        write(OUT/'results.json',report)
        print(json.dumps({'stage':'split_complete','split':split,'raw_LB3':report['raw_history'][split]['LB3']['MSE'],
                         'synthetic_LB3':report['synthetic_R2_control'].get(split,{}).get('LB3',{}).get('MSE')}),flush=True)
    report['seconds']=time.perf_counter()-started
    report['current_best_pointer_unchanged']=before==bestfile.read_bytes()
    assert report['current_best_pointer_unchanged']
    write(OUT/'results.json',report);write(OUT/'source_provenance.json',PROVENANCE)
    print(json.dumps({'stage':'complete','seconds':report['seconds'],'output':str(OUT)}),flush=True)


if __name__=='__main__':
    main()
