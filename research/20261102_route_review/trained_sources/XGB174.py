"""XGB50: full-site GPU tree family with cross-age growth features.

Ideas: Lucas Bruzzone and Kalidenaiarys public cross-age notebooks.  This is
our independently implemented full-site experiment, not a score reproduction.
All inputs read-only, all outputs in chat workspace.  No Kaggle client.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv
import argparse
import gc
import hashlib
import json
import shutil
import time
import traceback
import numpy as np
import xgboost as xgb

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
DERIVED=ROOT/'outputs/V33_全量执行_20261030_104945/derived'
CLIMATE=ROOT/'outputs/L46_公开特征全量_20261031_172700'
parser=argparse.ArgumentParser();parser.add_argument('--rich',action='store_true');args=parser.parse_args()
OUT=ROOT/('outputs/XGB174_full_20261101' if args.rich else 'outputs/XGB50_full_20261101');OUT.mkdir(exist_ok=False)
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype='float64')
SCALE=np.array([10.90645,3.39567],dtype='float64')
COUNTS={'train':52814,'val':338,'holdout':1000,'future':12342}
START=time.monotonic()

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def status(stage,**extra):
    value={'updated_at':now(),'output':str(OUT),'stage':stage,'training_active':stage=='training',
           'elapsed_seconds':time.monotonic()-START,**extra}
    write(OUT/'progress.json',value);write(ROOT/('outputs/XGB174_current.json' if args.rich else 'outputs/XGB50_current.json'),value)
    print(json.dumps(value,ensure_ascii=True),flush=True)
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False);assert not a.flags.writeable;return a
def features(initial,climate):
    # Site-major, then all 15 ages; no label or year40 state enters features.
    n=len(initial);s=np.asarray(initial[...,:2],dtype='float64')
    own=s.reshape(-1,2);profile=np.repeat(np.concatenate([s[:,:,0],s[:,:,1]],axis=1),15,axis=0)
    age=np.tile(AGES,n)
    wanted=AGES+40;upper=np.searchsorted(AGES,wanted).clip(1,14);lower=upper-1
    weight=((wanted-AGES[lower])/(AGES[upper]-AGES[lower])).clip(0,1)
    reference=s[:,lower]*(1-weight[None,:,None])+s[:,upper]*weight[None,:,None]
    headroom=np.repeat(s.max(axis=1),15,axis=0)-own
    result=np.column_stack([own,np.log(age),np.log(age+40),profile,
                            reference.reshape(-1,2)-own,headroom,np.repeat(climate,15,axis=0)]).astype('float32')
    assert result.shape==(n*15,50) and np.isfinite(result).all()
    return result
def metric(p,y):
    e=(np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64'))**2
    return {'total_mse':float(e.mean()),'target_mse':e.mean(0).tolist()}

def rich_features(initial,climate):
    n=len(initial);s=np.asarray(initial,dtype='float64');own=s.reshape(-1,7)
    age=np.tile(AGES,n);references=[]
    for horizon in (20,40):
        wanted=AGES+horizon;upper=np.searchsorted(AGES,wanted).clip(1,14);lower=upper-1
        weight=((wanted-AGES[lower])/(AGES[upper]-AGES[lower])).clip(0,1)
        reference=s[:,lower,:2]*(1-weight[None,:,None])+s[:,upper,:2]*weight[None,:,None]
        references.append(reference.reshape(-1,2)-own[:,:2])
    result=np.column_stack([own,np.log(age),np.log(age+40),np.repeat(s.reshape(n,105),15,axis=0),
                            *references,np.repeat(s[:,:,:2].max(1),15,axis=0)-own[:,:2],
                            np.repeat(climate,15,axis=0),own/age[:,None]]).astype('float32')
    assert result.shape==(n*15,174) and np.isfinite(result).all()
    return result

AGB_COLUMNS=np.array([0,1,7,8]+[9+age*7+var for age in range(15) for var in (0,1)]+
                     list(range(114,167))+[167,168],dtype='int64')
assert len(AGB_COLUMNS)==89

class Monitor(xgb.callback.TrainingCallback):
    def __init__(self,target):self.target=target;self.last=0.
    def after_iteration(self,model,epoch,evals_log):
        if epoch==0 or (epoch+1)%100==0 or time.monotonic()-self.last>25:
            status('training',target=self.target,round=epoch+1,
                   val_RMSE=float(evals_log['validation']['rmse'][-1]))
            (OUT/(self.target+'_partial.ubj')).write_bytes(model.save_raw(raw_format='ubj'))
            self.last=time.monotonic()
        return False

def main():
    shutil.copy2(__file__,OUT/'source.py')
    params={'objective':'reg:squarederror','eval_metric':'rmse','device':'cuda','tree_method':'hist',
            'max_depth':8 if args.rich else 7,'eta':.04 if args.rich else .045,'max_bin':128,'min_child_weight':20.,'lambda':4.,
            'subsample':.9,'colsample_bytree':.9,'seed':20261101,'nthread':4,'verbosity':1}
    protocol={'registered_at':now(),'source_sha256':sha(OUT/'source.py'),'training_sites':52814,'ages':AGES.tolist(),
              'training_rows_per_target':792210,'climate_years_used':40,'training_target':'scaled year40 minus initial',
              'features':'height174, AGB89: target-specific complete initial profiles and prefix climate47' if args.rich else 'own HA2, logage2, cross-age HA30, interpolated age40 gap2, profile headroom2, climate12',
              'AGB_feature_columns':AGB_COLUMNS.tolist() if args.rich else list(range(50)),
              'climate_policy':'exact reused Lucas46 extraction, raw forcing not corrected, no CO2 or deep soil temperatures',
              'input_state_policy':'same empirical R2 as sealed models, not organizer-confirmed',
              'parameters':params,'maximum_rounds':3000 if args.rich else 2200,'early_stopping_rounds':120,'validation_sites':338,
              'holdout_used_for_selection':False,'test_used_for_selection':False,'final_projection':'floor0 only; no upper cap',
              'xgboost_version':xgb.__version__,'xgboost_build':xgb.build_info(),'automatic_submission':False,
              'public_score':None,'no_claim_of_0051':True,
              'references':['https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060',
                            'https://www.kaggle.com/code/kalidenaiarys/carbonglobe-cross-age-lightgbm-baseline']}
    write(OUT/'protocol.json',protocol)
    data={};sources={}
    for split,n in COUNTS.items():
        ip=DERIVED/(split+'_initial.npy')
        cp=ROOT/('outputs/DHT1_full_20261101_192100/'+split+'_prefix.npy') if args.rich else CLIMATE/(split+'_climate12.npy')
        initial=mmap(ip);climate=mmap(cp)
        if args.rich:climate=climate[:,39]
        assert initial.shape==(n,15,7) and climate.shape==(n,47 if args.rich else 12)
        rows=rich_features(initial,climate) if args.rich else features(initial,climate)
        data[split]={'X':rows,'initial':np.asarray(initial[...,:2],dtype='float64').reshape(-1,2)/SCALE}
        if split!='future':
            y=mmap(CACHE/(split+'_y.npy'))
            np.testing.assert_allclose(np.asarray(y[:,:,0,:2],dtype='float64').reshape(-1,2)/SCALE,
                                       data[split]['initial'],atol=2e-7,rtol=1e-7)
            truth=np.asarray(y[:,:,40,:2],dtype='float64').reshape(-1,2)/SCALE
            data[split]['truth']=truth
            data[split]['delta']=(truth-data[split]['initial']).astype('float32')
            np.testing.assert_allclose(truth,mmap(CACHE/(split+'_target.npy')),atol=2e-7,rtol=1e-7)
        sources[split]={'initial_file':str(ip),'initial_sha256':sha(ip),'climate_file':str(cp),'climate_sha256':sha(cp)}
        status('features_ready',split=split,rows=len(rows),features=174 if args.rich else 50)
    write(OUT/'source_checksums.json',sources)
    predictions={split:np.empty((n*15,2),dtype='float64') for split,n in COUNTS.items() if split!='train'}
    summaries={}
    for v,name in enumerate(('height','AGB')):
        status('quantile_preparation',target=name)
        cols=AGB_COLUMNS if args.rich and v==1 else None
        select=lambda array:array if cols is None else array[:,cols]
        train=xgb.QuantileDMatrix(select(data['train']['X']),label=data['train']['delta'][:,v],max_bin=128,nthread=4)
        valid=xgb.QuantileDMatrix(select(data['val']['X']),label=data['val']['delta'][:,v],max_bin=128,ref=train,nthread=4)
        assert train.num_row()==792210
        booster=xgb.train(params,train,num_boost_round=3000 if args.rich else 2200,evals=[(valid,'validation')],verbose_eval=False,
                          callbacks=[Monitor(name),xgb.callback.EarlyStopping(rounds=120,save_best=True)])
        configuration=json.loads(booster.save_config())
        if not configuration['learner']['generic_param']['device'].startswith('cuda'):
            raise RuntimeError('GPU training silently fell back to CPU')
        path=OUT/(name+'.ubj');path.write_bytes(booster.save_raw(raw_format='ubj'))
        reloaded=xgb.Booster(model_file=bytearray(path.read_bytes()));reloaded.set_param({'device':'cpu','nthread':4})
        booster.set_param({'device':'cpu','nthread':4})
        check=xgb.DMatrix(select(data['val']['X'][:256]),nthread=4)
        np.testing.assert_array_equal(booster.predict(check),reloaded.predict(check))
        for split in predictions:
            dx=xgb.DMatrix(select(data[split]['X']),nthread=4)
            predictions[split][:,v]=np.maximum(data[split]['initial'][:,v]+reloaded.predict(dx),0.)
        summaries[name]={'rounds':booster.num_boosted_rounds(),'sha256':sha(path),'reload_exact':True,
                         'input_features':89 if cols is not None else (174 if args.rich else 50)}
        del train,valid,booster,reloaded;gc.collect()
        status('target_complete',target=name,**summaries[name])
    scores={}
    for split,p in predictions.items():
        assert np.isfinite(p).all() and not (p<0).any()
        np.save(OUT/(split+'_scaled.npy'),p,allow_pickle=False)
        scores[split]={'metrics':None if split=='future' else metric(p,data[split]['truth']),
                       'prediction_sha256':sha(OUT/(split+'_scaled.npy')),
                       'range':[p.min(0).tolist(),p.max(0).tolist()]}
    sample=PROJECT/'data/competition/public/sample_submission.csv'
    with sample.open(encoding='utf-8-sig',newline='') as f:ids=[r['id'] for r in csv.DictReader(f)]
    expected=[f'{scenario}_{site}_{int(age)}' for scenario in ('ssp126','ssp585') for site in range(6171) for age in AGES]
    assert ids==expected
    candidate=OUT/('CarbonGlobe_XGB174_full_crossage_nonnegative.csv' if args.rich else 'CarbonGlobe_XGB50_full_crossage_nonnegative.csv')
    with candidate.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
        for rid,values in zip(ids,predictions['future'],strict=True):writer.writerow([rid,float(values[0]),float(values[1])])
    with candidate.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);back=np.empty_like(predictions['future'])
        for i,row in enumerate(reader):assert row['id']==ids[i];back[i]=float(row['height']),float(row['agb'])
        assert i+1==185130
    np.testing.assert_array_equal(back,predictions['future'])
    result={'completed_at':now(),'status':'complete','models':summaries,'evaluations':scores,
            'training_sites':52814,'training_rows_per_target':792210,'training_seconds':time.monotonic()-START,
            'candidate':str(candidate),'CSV_sha256':sha(candidate),'CSV_rows':185130,'CSV_roundtrip_exact':True,
            'public_score':None,'automatic_submission':False,'private_score':None}
    write(OUT/'results.json',result);status('complete',**result)

try:main()
except Exception as error:
    write(OUT/'failure.json',{'at':now(),'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
    status('failed',error_type=type(error).__name__,error=str(error));raise
