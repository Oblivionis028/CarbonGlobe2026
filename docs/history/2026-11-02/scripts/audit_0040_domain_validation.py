"""Grouped adversarial validation and descriptive historical reweighting.

Only domain membership is fitted, never future ecological targets. Site
mapping groups prevent geographic repeats leaking between domain train/test.
This is diagnosis, not independent forecasting validation or private inference.
"""
from pathlib import Path
import importlib.util
import json
import os
from datetime import datetime

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
P=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=ROOT/'outputs/P0040_domain_validation_20261102';OUT.mkdir(exist_ok=False)
CACHE=P/'artifacts/cache/cg_expanded_31ca48c962b56939'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False);assert not a.flags.writeable;return a


spec=importlib.util.spec_from_file_location('et43_domain_helpers',ROOT/'work/independent_recovery_plan/multi_age_extratrees.py')
et=importlib.util.module_from_spec(spec);spec.loader.exec_module(et)
cfg,climate=et.context()
data={s:et.open_split(cfg,climate,s) for s in ['train','val','holdout','future']}
features={s:et.wide_features(d,np.arange(d['count'])) for s,d in data.items()}
X=np.concatenate([features['train'],features['future']]);labels=np.r_[np.zeros(52814),np.ones(12342)]
trainids=np.asarray(data['train']['ids'])
mapping=mmap(ROOT/'work/cg_k_investigation/tentative_site_mapping.npy')
confidence=mmap(ROOT/'work/cg_k_investigation/ssp126_static_confident.npy')
fgroups=np.where(confidence & (mapping>=0),mapping,np.arange(6171)+54152)
groups=np.r_[trainids,fgroups,fgroups]
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261102).split(X,labels,groups))
assert not np.intersect1d(groups[tr],groups[te]).size
protocol={'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),
    'training_sources':'52814 CG training sites and12342 provided future scenario-sites; unlabelled future covariates only',
    'domain_classifier':'balanced logistic regression, C=.1, grouped80/20 split',
    'feature_set43':'H15,AGB15,maxH,12 climate/static summaries, noCO2',
    'second_feature_set':'same43 plus mean24CO2 channels over40years',
    'holdout_is_repeated_diagnostic':True,'grouped_geographic_duplicates_between_train_test':False,
    'forecast_model_fitted':False,'hidden_future_targets_used':False,
    'weighting':'balanced-domain odds; clipped at10 or50 fixed before reading weighted errors',
    'weights_cannot_correct_label_response_shift_or_unsupported_inputs':True}
write(OUT/'protocol.json',protocol)
report={'protocol':protocol,'classifiers':{}}
base=np.asarray(mmap(ROOT/'outputs/LB3_historical_replay_20261102/val_synthetic_R2_LB3.npy'))
allco2={}
derived=Path(cfg['derived'])
for s in data:
    path=derived/'future_features.npy' if s=='future' else CACHE/(s+'_features.npy')
    f=mmap(path);allco2[s]=np.asarray(f[::15,8:32],dtype='float64').mean(1)
names=[f'H_age{i}' for i in et.AGES]+[f'AGB_age{i}' for i in et.AGES]+['maxH','Tair_mean','Tair_decade_change','precip_mean',
    'shortwave_mean','humidity_mean','Tair_seasonal_range']+[f'static_{i}' for i in range(129,135)]
for addco2 in [False,True]:
    key='without_CO2' if not addco2 else 'with_CO2'
    allX={s:v for s,v in features.items()}
    if addco2:allX={s:np.c_[v,allco2[s]] for s,v in features.items()}
    A=np.concatenate([allX['train'],allX['future']])
    scale=StandardScaler().fit(A[tr]);z=scale.transform(A)
    clf=LogisticRegression(C=.1,class_weight='balanced',solver='lbfgs',max_iter=500).fit(z[tr],labels[tr])
    p=clf.predict_proba(z[te])[:,1];auc=float(roc_auc_score(labels[te],p))
    fnames=names+(['CO2_mean'] if addco2 else [])
    coeff=clf.coef_[0];idx=np.argsort(abs(coeff))[::-1][:10]
    record={'held_group_AUC':auc,'domain_train_rows':len(tr),'domain_test_rows':len(te),
        'feature_coefficient_descriptive_not_causal':[{'feature':fnames[i],'standardized_coefficient':float(coeff[i])} for i in idx],
        'historical_reweighting':{}}
    for split in ['val','holdout']:
        prob=clf.predict_proba(scale.transform(allX[split]))[:,1]
        ratio=prob/np.maximum(1-prob,1e-12)
        b=np.array(mmap(ROOT/'outputs/LB3_historical_replay_20261102'/(split+'_synthetic_R2_LB3.npy')),copy=True)
        y=np.asarray(mmap(CACHE/(split+'_target.npy'))).reshape(-1,15,2)
        xgb=np.asarray(mmap(P/'artifacts/releases/LB4_public0066_20261102_114620/model/sources/XGB174_frozen'/(split+'_scaled.npy')))
        dht=np.asarray(mmap(ROOT/'outputs/DHT1_endpoint_full_20261101'/(split+'_scaled.npy')))
        lb4=.75*b+.25*xgb;lb5=b.copy();lb5[:,1]=lb4[:,1];lb6=.85*b+.15*dht
        p1=b.copy();p1[:,0]*=.9373579093526583
        ps={'LB3':b,'P1':p1,'LB4':lb4,'LB5':lb5,'LB6':lb6}
        measures={}
        for cap in [10.,50.]:
            w=np.minimum(ratio,cap);w/=w.mean();ess=float(w.sum()**2/np.sum(w*w))
            errors={}
            for name,pred in ps.items():
                sq=((pred.reshape(-1,15,2)-y)**2).mean((1,2))
                errors[name]={'MSE_unweighted':float(sq.mean()),'MSE_weighted':float(np.mean(sq*w))}
            measures[str(cap)]={'effective_sites':ess,'sites':len(w),'weight_max':float(w.max()),'models':errors}
        record['historical_reweighting'][split]={'domain_probability_quantiles':np.quantile(prob,[0,.5,.9,.99,1]).tolist(),'fixed_caps':measures}
        np.save(OUT/(key+'_'+split+'_domain_odds.npy'),ratio,allow_pickle=False)
    report['classifiers'][key]=record
    write(OUT/'analysis.json',report)
    print(json.dumps({'stage':'classifier_complete','key':key,'AUC':auc,'val_ESS_cap10':record['historical_reweighting']['val']['fixed_caps']['10.0']['effective_sites']},ensure_ascii=False),flush=True)
print(json.dumps({'output':str(OUT),'complete':True,'future_targets_used':False}))
