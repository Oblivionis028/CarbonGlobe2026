"""Read-only analysis of frozen CarbonGlobe predictors, plus cross-fitted meta-regression.

Only derived results under --output are written. Large inputs are read with mmap.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
SCALE=np.array([10.90645,3.39567])
MODELS=['S1','S2','S3','S4','S5','Stack']
PAPER='https://proceedings.neurips.cc/paper_files/paper/2025/file/0b82662b6c32e887bb252a74d8cb2d5e-Paper-Datasets_and_Benchmarks_Track.pdf'

def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()
def candidates(a,b,c):
    a,b,c=[np.maximum(np.asarray(v,dtype='float64'),0) for v in (a,b,c)]
    return {'S1':a,'S2':b,'S3':c,'S4':(b+c)*.5,'S5':a*.5+(b+c)*.25}
def metrics(p,t):
    d=np.asarray(p,dtype='float64')-t
    sq=np.mean(d*d,0);raw=d*SCALE
    return dict(mse=float(sq.mean()),target_mse=sq.tolist(),rmse_raw=np.sqrt((raw*raw).mean(0)).tolist(),
        mae_raw=np.abs(raw).mean(0).tolist(),bias_raw=raw.mean(0).tolist(),
        r2=(1-(d*d).sum(0)/np.maximum(((t-t.mean(0))**2).sum(0),1e-15)).tolist())

def feature_dictionary():
    # Paper Table 2 defines variables and counts, NOT the serialized column order.
    # The interleaved hourly layout is checked independently against numerical signatures below.
    rows=[]
    def add(i,name,label,unit,slot=None,group=None):rows.append(dict(column=i,name=name,label=label,unit=unit,slot=slot,group=group or label))
    add(0,'ta_m','Air temperature','K')
    add(1,'pr','Precipitation','mm/month')
    for k,depth in enumerate(['0.0988','0.1952','0.3859','0.7626','1.5071','10']):
        add(2+k,'tsl'+str(k+1),f'Soil temperature {depth} m','K')
    for k in range(24):add(8+k,'co2',f'CO2 slot {k+1:02d}','ppm',k+1,'CO2')
    add(32,'dst','Disturbance rate','1')
    for k in range(24):
        add(33+4*k,'hus',f'Specific humidity slot {k+1:02d}','1',k+1,'Specific humidity')
        add(34+4*k,'ta_h',f'Air temperature slot {k+1:02d}','K',k+1,'Hourly air temperature')
        add(35+4*k,'rsds',f'Solar radiation slot {k+1:02d}','W/m2',k+1,'Solar radiation')
        add(36+4*k,'sfcWind',f'Wind speed slot {k+1:02d}','m/s',k+1,'Wind speed')
    for i,(name,label,unit) in enumerate([('k_sat','Hydraulic conductivity','mm/yr'),('s_theta','Saturated water content','m3/m3'),
        ('r_theta','Residual water content','m3/m3'),('L','Soil parameter L','1'),('n','Soil parameter n','1'),
        ('m','Soil parameter m','1'),('sd','Soil depth','mm')]):add(129+i,name,label,unit)
    rows=sorted(rows,key=lambda r:r['column']);assert [r['column'] for r in rows]==list(range(136))
    groups=[]
    for j,summary in enumerate(['mean','trend','seasonality']):
        for name in dict.fromkeys(r['name'] for r in rows):
            match=[r for r in rows if r['name']==name]
            groups.append(dict(label=match[0]['group']+' ('+summary+')',variable=name,summary=summary,
                columns=[j*136+r['column'] for r in match],unit=match[0]['unit']))
    for j,label in enumerate(['Initial height','Initial AGB','Initial soil carbon','Initial LAI','Initial GPP','Initial NPP','Initial Rh']):
        groups.append(dict(label=label,variable=['height','agb','sc','lai','gpp','npp','rh'][j],summary='initial',columns=[408+j],unit='raw state'))
    groups.append(dict(label='Log initial age',variable='logage',summary='age',columns=[415],unit='log(1+yr)'))
    assert len(groups)==71 and sorted(c for g in groups for c in g['columns'])==list(range(416))
    return rows,groups

def fit_ridge(x,t,alpha=1.):
    mean=x.mean(0);std=x.std(0);std[std<1e-8]=1
    z=np.column_stack([(x-mean)/std,np.ones(len(x))]);penalty=np.eye(z.shape[1])*alpha;penalty[-1,-1]=0
    coef=np.linalg.solve(z.T@z+penalty,z.T@t)
    return mean,std,coef
def ridge_predict(x,fit):
    mean,std,coef=fit
    return np.maximum(np.column_stack([(x-mean)/std,np.ones(len(x))])@coef,0.)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();root=a.project.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/'src'))
    os.environ['OMP_NUM_THREADS']='4'
    import lightgbm as lgb
    from carbonglobe.data import zip_memmap,climate_summary
    cache=root/'artifacts/cache/cg_expanded_31ca48c962b56939'
    r1=root/'artifacts/runs/20261026_101258_559556_v1_cg_52814'
    r2=root/'artifacts/runs/20261026_101258_559556_v2_cg_52814'
    release=root/'artifacts/releases/CG52814_five_candidates_20261026_142645'
    src=root/'data/carbonglobe';future=root/'data/competition/public'
    files=[r1/'height.txt',r1/'agb.txt',r2/'best_direct.pt',r2/'best_recursive.pt',r2/'normalization.npz']
    before={str(p.relative_to(root)):sha(p) for p in files}
    write(out/'analysis_protocol.json',dict(created_at=stamp(),status='running',seed=20261026,
        stacking='Fixed bases fitted on 52814 sites; five site-group folds of the disjoint 1000-site historical check set train/evaluate only the 6-input, 2-output Ridge meta-regressor.',
        stacking_alpha=1.,folds=5,base_refit=False,final_output_floor=0.,
        assessment_limit='Historical-check data were inspected in earlier work; this is a cross-fitted secondary analysis, not a new blind test or a future accuracy estimate.',
        uncertainty='2000 site-cluster bootstrap samples, retaining all 15 ages per site; conditional on frozen predictions, not training-run uncertainty.',
        shap='LightGBM native pred_contrib, unclipped outputs; 96 randomly selected historical-check sites, all 15 ages. Group hourly slots within the same summary using signed sums.',
        shap_seed=20261027,source_model_sha256=before,raw_data_read_only=True))
    started=time.perf_counter();report={};arrays={};pred={};truth={};ids={}
    rows,groups=feature_dictionary()
    write(out/'feature_dictionary.json',dict(source=PAPER,page=24,column_indexing='zero_based',mapping_status='Paper variable definitions plus local numerical/order consistency checks; not an author-supplied serialized-column manifest.',
        hourly_slot_note='Four weather variables are interleaved by slot; absolute UTC/local-hour origin has not been established.',columns=rows,summary_groups=groups))
    import csv
    with (out/'feature_dictionary_136.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    for split,label in [('val','validation'),('holdout','historical_check')]:
        ids[split]=np.asarray(np.load(cache/(split+'_ids.npy'),mmap_mode='r'))
        truth[split]=np.asarray(np.load(cache/(split+'_target.npy'),mmap_mode='r'),dtype='float64')
        p1=np.load(r1/('validation_pred.npy' if split=='val' else 'historical_check_pred.npy'),mmap_mode='r')
        p2=np.load(r2/('recursive_validation_trajectory.npy' if split=='val' else 'recursive_historical_check_endpoint.npy'),mmap_mode='r')
        p3=np.load(r2/('direct_validation_trajectory.npy' if split=='val' else 'direct_historical_check_endpoint.npy'),mmap_mode='r')
        if split=='val':p2,p3=p2[:,-1],p3[:,-1]
        pred[split]=candidates(p1,p2,p3)
        arrays[split+'_truth']=truth[split];arrays[split+'_ids']=ids[split]
        for name,value in pred[split].items():arrays[split+'_'+name]=value
        assert len(ids[split])*15==len(truth[split])
    assert not np.intersect1d(ids['val'],ids['holdout']).size
    fit_ids=np.load(cache/'train_ids.npy',mmap_mode='r');assert not np.intersect1d(fit_ids,ids['holdout']).size
    print('Frozen predictions and historical splits checked.',flush=True)
    # A genuine, small second-stage learning experiment, with no refitting of base models.
    features=np.column_stack([pred['holdout'][k] for k in ['S1','S2','S3']])
    assignment=np.empty(1000,dtype='int64');order=np.random.default_rng(20261026).permutation(1000)
    for fold,selected in enumerate(np.array_split(order,5)):assignment[selected]=fold
    row_fold=np.repeat(assignment,15);stack=np.empty_like(truth['holdout']);folds=[]
    for fold in range(5):
        train=row_fold!=fold;test=~train;fit=fit_ridge(features[train],truth['holdout'][train])
        stack[test]=ridge_predict(features[test],fit)
        folds.append(dict(fold=fold,train_sites=800,evaluation_sites=200,train_site_ids=ids['holdout'][assignment!=fold].tolist(),
            evaluation_site_ids=ids['holdout'][assignment==fold].tolist(),score=metrics(stack[test],truth['holdout'][test]),
            feature_mean=fit[0].tolist(),feature_std=fit[1].tolist(),coefficient=fit[2].tolist()))
    pred['holdout']['Stack']=stack;arrays['holdout_Stack']=stack;arrays['meta_fold_by_site']=assignment
    final_fit=fit_ridge(features,truth['holdout']);np.savez(out/'stacking_meta_model.npz',mean=final_fit[0],std=final_fit[1],coef=final_fit[2])
    report['stacking']=dict(method='Five-fold site-group cross-fitting of a Ridge meta-regressor on held-out base-model predictions',
        alpha=1.,input_order=['S1_height','S1_agb','S2_height','S2_agb','S3_height','S3_agb'],folds=folds,
        no_training_site_overlap=True,all_ages_stay_with_site=True,blind_test=False,
        final_model='stacking_meta_model.npz; fitted on all 1000 historical-check sites for exploratory future inference only')
    print('Cross-fitted stacking experiment complete.',flush=True)
    report['metrics']={s:{k:metrics(v,truth[s]) for k,v in d.items()} for s,d in pred.items()}
    rng=np.random.default_rng(20261028);boot_n=2000
    weights=rng.multinomial(1000,np.full(1000,1/1000),boot_n).astype('float64')/1000
    report['bootstrap']={};site_sq={}
    for name,p in pred['holdout'].items():
        d=(p-truth['holdout']).reshape(1000,15,2);sq=(d*d).mean(1);site_sq[name]=sq
        b=weights@sq
        report['bootstrap'][name]=dict(mse=np.quantile(b.mean(1),[.025,.975]).tolist(),
            rmse_raw=np.quantile(np.sqrt(b)*SCALE,[.025,.975],axis=0).tolist(),
            mae_raw=np.quantile(weights@np.abs(d*SCALE).mean(1),[.025,.975],axis=0).tolist())
    report['paired_mse_differences']={k:dict(mean=float((site_sq[k]-site_sq['S3']).mean()),
        ci95=np.quantile(weights@(site_sq[k]-site_sq['S3']).mean(1),[.025,.975]).tolist()) for k in pred['holdout'] if k!='S3'}
    report['stack_vs_S4']=dict(mean=float((site_sq['Stack']-site_sq['S4']).mean()),
        ci95=np.quantile(weights@(site_sq['Stack']-site_sq['S4']).mean(1),[.025,.975]).tolist())
    report['public_scores']={r['candidate']:r['public_score_display'] for r in json.loads((root/'artifacts/submission_results/CG52814_five_candidates_20261026.json').read_text(encoding='utf-8'))['submissions']}
    report['public_scores']['V1.0.1']='0.275'
    # Full validation trajectories; output projection affects evaluation only, never feedback.
    val_y=np.load(cache/'val_y.npy',mmap_mode='r');true_curve=np.asarray(val_y[:,:,1:,:2],dtype='float64').reshape(-1,40,2)/SCALE
    arrays['trajectory_truth']=true_curve;arrays['trajectory_initial']=np.asarray(val_y[:,:,0,:2]).reshape(-1,2)/SCALE
    curve_weights=np.random.default_rng(20261029).multinomial(338,np.full(338,1/338),1000).astype('float64')/338
    for name,mode in [('S2','recursive'),('S3','direct')]:
        p=np.maximum(np.asarray(np.load(r2/(mode+'_validation_trajectory.npy'),mmap_mode='r'),dtype='float64'),0.)
        arrays['trajectory_'+name]=p
        e=((p-true_curve)*SCALE)**2;per_site=e.reshape(338,15,40,2).mean(1)
        arrays['horizon_'+name+'_rmse']=np.sqrt(per_site.mean(0))
        arrays['horizon_'+name+'_ci']=np.quantile(np.sqrt((curve_weights@per_site.reshape(338,-1)).reshape(-1,40,2)),[.025,.975],axis=0)
    age_index=4;site_error=np.mean([((arrays['trajectory_'+n]-true_curve)**2).reshape(338,15,40,2)[:,age_index].mean((1,2)) for n in ['S2','S3']],axis=0)
    chosen=np.array([np.argmin(np.abs(site_error-np.quantile(site_error,q))) for q in [.1,.5,.9]])
    arrays['case_site_positions']=chosen;arrays['case_site_ids']=ids['val'][chosen];arrays['case_age_index']=np.array(age_index)
    print('Metrics, paired site bootstrap, and 40-year trajectories complete.',flush=True)
    # Native TreeSHAP. Summation checks ensure correct model/output explanations.
    selected=np.sort(np.random.default_rng(20261027).choice(1000,96,replace=False));selected_rows=(selected[:,None]*15+np.arange(15)).reshape(-1)
    xf=np.load(cache/'holdout_features.npy',mmap_mode='r');sample=np.asarray(xf[selected_rows],dtype='float64')
    arrays['shap_rows']=selected_rows;arrays['shap_site_ids']=ids['holdout'][selected];arrays['shap_features']=sample
    group_values=np.column_stack([sample[:,g['columns']].mean(1) for g in groups]);arrays['shap_group_inputs']=group_values
    shap_checks={}
    for target,name in enumerate(['height','agb']):
        model=lgb.Booster(model_file=str(r1/(name+'.txt')))
        contribution=model.predict(sample,pred_contrib=True,num_threads=4)
        plain=model.predict(sample,num_threads=4)
        difference=float(np.max(np.abs(contribution.sum(1)-plain)));assert difference<1e-6
        arrays['shap_'+name]=contribution[:,:-1]*SCALE[target]
        grouped=np.column_stack([contribution[:,g['columns']].sum(1) for g in groups])*SCALE[target]
        arrays['shap_group_'+name]=grouped
        arrays['shap_expected_'+name]=contribution[:,-1]*SCALE[target]
        importance=np.abs(grouped).mean(0);rank=np.argsort(importance)[::-1]
        shap_checks[name]=dict(additivity_max_abs_scaled=difference,top_groups=[dict(label=groups[i]['label'],mean_absolute_shap_raw=float(importance[i])) for i in rank[:20]])
        print('TreeSHAP complete: '+name,flush=True)
    report['shap']=dict(rows=len(sample),sites=96,all_15_ages=True,target_units=['m','kgC/m2'],group_count=len(groups),
        output_explained='Unclipped LightGBM predictions, not the projected or ensemble outputs',
        grouped_definition='Signed sum of SHAP contributions over 24 slots within one variable/summary; importance is mean absolute group contribution.',
        color_definition='Within-group percentile of mean input across its slots; not a causal effect',checks=shap_checks)
    # Numerical checks for the serialized order; unlike Table 2 the hourly fields alternate.
    x=np.load(src/'data_global/glob_X_fea.npy',mmap_mode='r');audit_ids=np.unique(np.linspace(0,len(x)-1,96,dtype='int64'))
    b=np.asarray(x[audit_ids],dtype='float64')
    temp_difference=np.abs(b[:,:,:,0]-b[:,:,:,34:129:4].mean(-1))
    m_difference=np.abs(b[:,:,:,134]-(1-1/b[:,:,:,133]))
    std_time=b.std((1,2));means=b.mean((0,1,2));stds=b.std((0,1,2))
    report['column_order_checks']=dict(sample_sites=len(audit_ids),
        mean_air_temperature_vs_hourly_mean_max_abs=float(temp_difference.max()),
        mean_air_temperature_vs_hourly_mean_mean_abs=float(temp_difference.mean()),
        soil_m_equals_1_minus_1_over_n_max_abs=float(m_difference.max()),
        disturbance_min=float(b[...,32].min()),disturbance_max=float(b[...,32].max()),
        soil_columns_time_std_max=std_time[:,129:].max(0).tolist(),
        hourly_weather_layout='33+4*k humidity, 34+4*k air temperature, 35+4*k solar radiation, 36+4*k wind; k=0..23',
        environmental_means=means.tolist(),environmental_stds=stds.tolist(),
        caveat='Serialized order inferred and checked against units, identity constraints and static behavior; original generation manifest unavailable. No hour-of-day origin assigned.')
    assert temp_difference.mean()<.2 and m_difference.max()<1e-4
    # Dataset shift summaries, from at most 32 raw sites per read.
    with np.load(r2/'normalization.npz',allow_pickle=False) as z:stats={k:z[k] for k in z.files}
    sampled=np.random.default_rng(20261030).choice(np.asarray(fit_ids),384,replace=False)
    shift={};raw_initial={}
    for tag,climate,initial,chosen in [('Historical',x,None,sampled)]+[(s,zip_memmap(future/('test_'+s+'.npz'),'test_x.npy'),zip_memmap(future/('test_'+s+'.npz'),'test_y0.npy'),np.sort(np.random.default_rng(20261031).choice(6171,384,replace=False))) for s in ['ssp126','ssp585']]:
        env=[]
        for start in range(0,len(chosen),32):env.append(climate_summary(np.asarray(climate[chosen[start:start+32]],dtype='float32')))
        env=np.concatenate(env);arrays['shift_'+tag+'_environment']=env
        if initial is None:
            # Seven initial states are already in the cached expanded training feature rows.
            train_features=np.load(cache/'train_features.npy',mmap_mode='r');pos=np.searchsorted(fit_ids,chosen)
            raw_initial[tag]=np.asarray(train_features[(pos[:,None]*15+np.arange(15)).reshape(-1),408:415],dtype='float64')
        else:raw_initial[tag]=np.asarray(initial[chosen],dtype='float64').reshape(-1,7)
        arrays['shift_'+tag+'_initial']=raw_initial[tag]
        shift[tag]=dict(sites=len(chosen),initial_negative_fraction=(raw_initial[tag]<0).mean(0).tolist())
    report['shift']=dict(groups=shift,note='Inputs as provided. Future encodings/units remain unconfirmed; standardized comparisons are diagnostics, not physical corrections.')
    for mode,key in [('v1','v1'),('recursive','recursive'),('direct','direct')]:arrays['future_raw_'+mode]=np.asarray(np.load(release/(key+'_raw_scaled.npy'),mmap_mode='r'),dtype='float64')
    future_pred=candidates(arrays['future_raw_v1'],arrays['future_raw_recursive'],arrays['future_raw_direct'])
    future_pred['Stack']=ridge_predict(np.column_stack([future_pred[n] for n in ['S1','S2','S3']]),final_fit)
    report['future_distributions']={name:{scenario:dict(zero_fraction=(p.reshape(2,6171,15,2)[s]==0).mean((0,1)).tolist(),
        mean_scaled=p.reshape(2,6171,15,2)[s].mean((0,1)).tolist()) for s,scenario in enumerate(['ssp126','ssp585'])} for name,p in future_pred.items()}
    arrays['future_stack_exploratory']=future_pred['Stack']
    # Site identities and source models must remain unmodified.
    assert before=={str(p.relative_to(root)):sha(p) for p in files}
    mask=np.load(src/'data_stats/mask2d.npy',mmap_mode='r');rc=np.argwhere(mask>0)
    assert len(rc)==len(x)
    for s,k in [('train',1),('val',2),('test',3)]:
        original=np.loadtxt(src/(s+'.csv'),dtype='int64');assert np.all(mask[rc[original,0],rc[original,1]]==k)
    arrays['site_rc']=rc;arrays['site_lat']=89.75-.5*rc[:,0];arrays['site_lon']=-179.75+.5*rc[:,1]
    np.savez_compressed(out/'analysis_arrays.npz',**arrays)
    report.update(finished_at=stamp(),seconds=time.perf_counter()-started,source_models_unchanged=True,raw_data_modified=False)
    write(out/'analysis_results.json',report)
    protocol=json.loads((out/'analysis_protocol.json').read_text());protocol.update(status='complete',finished_at=stamp(),seconds=report['seconds']);write(out/'analysis_protocol.json',protocol)
    print(json.dumps({'status':'complete','seconds':round(report['seconds'],1),'stack_mse':report['metrics']['holdout']['Stack']['mse'],'out':str(out)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
