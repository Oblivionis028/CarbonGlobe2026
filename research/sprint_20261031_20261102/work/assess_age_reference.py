"""Evaluate an untrained cross-age reference; no CSV or submission."""
from pathlib import Path
import csv,json,shutil
import numpy as np
from site_local_dynamics import reference,SCALE,AGES,metric

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
OUT=ROOT/'outputs/AGEref_full_review_20261102';OUT.mkdir(exist_ok=False)
shutil.copy2(__file__,OUT/'source.py')
report={'untrained_reference':True,'not_a_full_trained_model':True,'new_public_score':None,
        'reference':'log-age interpolation to seed_age+40; lookup capped at last supplied age',
        'future_environment_used_by_reference':False,'no_extra_training_or_submission':True}
for split in ('train','val','holdout'):
    y=np.load(CACHE/(split+'_y.npy'),mmap_mode='r',allow_pickle=False)
    initial=np.asarray(y[:,:,0,:2],dtype='float64')/SCALE
    truth=np.asarray(y[:,:,40,:2],dtype='float64')/SCALE
    report[split]={'reference40':metric(reference(initial,0,40),truth),'persistence':metric(initial,truth)}
predictions=[]
for scenario in ('ssp126','ssp585'):
    with np.load(PROJECT/'data/competition/public'/f'test_{scenario}.npz',allow_pickle=False) as z:
        initial=(z['test_y0'][...,:2].astype('float64')-np.array([-.900947,-.401412]))/np.array([.876341,.876])
    predictions.append(np.maximum(reference(initial/SCALE,0,40),0).reshape(-1,2))
N=np.concatenate(predictions)
best=json.loads((ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_text(encoding='utf-8'))
with Path(best['CSV_path']).open(encoding='utf-8-sig',newline='') as f:
    B=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
registry=json.loads((ROOT/'outputs/LB6_evidence_review_20261102/submission_registry.json').read_text(encoding='utf-8'))
P=np.load(registry['prediction_matrix'],mmap_mode='r',allow_pickle=False)
s=np.array([e['public_score'] for e in registry['entries']]);b=32
D=P-P[b];G=D@D.T/P.shape[1];g=(s-s[b]-np.diag(G))/2
v=N.reshape(-1)-P[b];k=D@v/P.shape[1]
ev,V=np.linalg.eigh(G);keep=ev>ev[-1]*.001
c=V[:,keep]@((V[:,keep].T@k)/ev[keep]);residual=v-c@D
report['future_unscored_reference']={'squared_difference_vs_best':float(np.mean(v*v)),
    'unidentified_energy_fraction':float(np.mean(residual*residual)/np.mean(v*v)),
    'known_projected_error_dot':float(g@c),'new_public_score':None,
    'alpha25_curvature_if_zero_error_dot':float(.25**2*np.mean(v*v)),
    'pred_mean':N.mean(0).tolist(),'pred_range':[N.min(0).tolist(),N.max(0).tolist()],
    'geometry_is_not_accuracy':True}
np.save(OUT/'future_reference_scaled.npy',N,allow_pickle=False)
(OUT/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
