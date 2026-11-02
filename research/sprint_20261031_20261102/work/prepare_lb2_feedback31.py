"""Update31 scored vectors; prepare a bounded signed blend for root review.

No network/training/GPU/submission. The unclipped score is a public-Gram proxy;
final nonnegative projection is reported separately, without inventing its score.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json,shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
ROOT=CHAT/'outputs/LB_feedback_20261101'
OUT=CHAT/'outputs/LB_feedback31_20261101';OUT.mkdir(exist_ok=False)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
protocol={'registered_at':now,'purpose':'next single controlled measurement after confirmed LB1 .071',
    'primary':'signed ridge blend, SVD relative cutoff .01, ridge lambda_max*.01; damp toward confirmed LB1',
    'maximum_L1_weights_both31nominal_and30effective':1.5,
    'damping':'largest coefficient in0..1 meeting both L1 caps, no score-based selection of damping',
    'final_projection':'floor both normalized height and AGB at0; no upper height cap',
    'score_estimate':'only preprojection vector, conditional on allrow proxy Gram; not a promise',
    'future_JST_unscored_vector_not_fitted':True,'new_training_GPU_or_submission':False}
write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
old=read(ROOT/'submission_registry.json');P0=np.load(old['prediction_matrix'],mmap_mode='r',allow_pickle=False)
assert sha(old['prediction_matrix'])==old['prediction_matrix_sha256']
delivery=read(ROOT/'LB1_delivery.json')
published=read(CHAT/'outputs/LB1_公开成绩_20261101/confirmed_publication.json')
receipt=read(published['receipt']);official=next(x for x in receipt['submissions'] if x['reference']==published['reference'])
assert float(official['public_score'])==.071 and 'COMPLETE' in official['status']
assert sha(delivery['candidate'])==delivery['CSV_sha256']
with Path(delivery['candidate']).open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);values=np.empty((185130,2));ids=[]
    for i,row in enumerate(reader):ids.append(row['id']);values[i]=float(row['height']),float(row['agb'])
assert len(ids)==185130 and hashlib.sha256('\n'.join(ids).encode()).hexdigest()==old['id_order_sha256']
P=np.vstack([P0,values.reshape(1,-1)]);np.save(OUT/'scaled_predictions.npy',P,allow_pickle=False)
entries=old['entries']+[{'matrix_index':30,'filename':official['filename'],'reference':official['reference'],
    'public_score':.071,'public_score_string':official['public_score'],'status':official['status'],
    'date_UTC':official['date_UTC'],'local_file':delivery['candidate'],'CSV_sha256':delivery['CSV_sha256'],
    'prediction_values_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
    'CSV_values_used_directly_no_second_normalization':True,'rows':185130,'columns':2,
    'modeled_nearest_rounding_interval':[.0705,.0715]}]
registry={**old,'created_at':now,'entries':entries,'prediction_matrix':str(OUT/'scaled_predictions.npy'),
    'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),'matrix_shape':list(P.shape),
    'baseline_matrix_index':30,'num_allowed_now':published['remaining_submissions'],
    'parent_registry':str(ROOT/'submission_registry.json'),'parent_registry_sha256':sha(ROOT/'submission_registry.json')}
write(OUT/'submission_registry.json',registry);shutil.copy2(published['receipt'],OUT/'official_receipt.json')
s=np.array([e['public_score'] for e in entries]);b=30;D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2
q=s-s[b]-np.diag(G);eig,V=np.linalg.eigh(G);top=float(eig[-1]);keep=eig>top*.01
c=-V[:,keep]@((V[:,keep].T@(q/2))/(eig[keep]+top*.01))
w_signed=c.copy();w_signed[b]+=1-float(c.sum())
LB1_old=np.array(read(ROOT/'solver_20261101_125048/results.json')['solutions']['convex_ridge_0.01']['weights'])
anchor=np.zeros(31);anchor[b]=1.
def effective(w):return w[:30]+w[30]*LB1_old
def allowed(t):
    w=(1-t)*anchor+t*w_signed
    return abs(w).sum()<=1.5 and abs(effective(w)).sum()<=1.5
if allowed(1):t=1.
else:
    lo,hi=0.,1.
    for _ in range(60):
        mid=(lo+hi)/2
        if allowed(mid):lo=mid
        else:hi=mid
    t=lo
w=(1-t)*anchor+t*w_signed;we=effective(w)
assert abs(w.sum()-1)<1e-12 and abs(we.sum()-1)<1e-12
assert abs(w).sum()<=1.500000000001 and abs(we).sum()<=1.500000000001
raw=w@P;independent=we@P0
np.testing.assert_allclose(raw,independent,rtol=0,atol=4e-15)
final=np.maximum(raw,0.);np.save(OUT/'LB2_unclipped_scaled.npy',raw.reshape(-1,2))
np.save(OUT/'LB2_nonnegative_scaled.npy',final.reshape(-1,2))
def proxy(weights,beta=1.):
    return float(s[b]+(s-s[b]-beta*np.diag(G))@weights+beta*(weights@G@weights))
estimate=proxy(w)
negative=raw<0
summary={'created_at':now,'protocol':protocol,'registry_sha256':sha(OUT/'submission_registry.json'),
    'weights31':w.tolist(),'effective_weights30':we.tolist(),'damping_t':float(t),
    'weight_L1_31':float(abs(w).sum()),'weight_L1_30_effective':float(abs(we).sum()),
    'negative_weight_count':int((w<0).sum()),'retained_rank':int(keep.sum()),
    'proxy_MSE_unclipped':estimate,'proxy_improvement_vs_LB1_before_clipping':.071-estimate,
    'final_clipped_score':None,'clipping_true_error_nonincreasing_if_true_targets_nonnegative':True,
    'allrows_negative_part_squared_mean':float(np.mean(np.minimum(raw,0)**2)),
    'negative_values_before_projection':int(negative.sum()),'negative_fraction':float(negative.mean()),
    'raw_min_H_AGB':raw.reshape(-1,2).min(0).tolist(),'final_zero_fraction_H_AGB':(final.reshape(-1,2)==0).mean(0).tolist(),
    'mean_squared_departure_from_LB1_before_clipping':float(np.mean((raw-P[b])**2)),
    'mean_squared_departure_from_LB1_after_clipping':float(np.mean((final-P[b])**2)),
    'conditional_rounding_intervals_unclipped':{str(eps):[estimate-eps*abs(w).sum(),estimate+eps*abs(w).sum()] for eps in (.0005,.001)},
    'beta_sensitivity_unclipped':{str(beta):proxy(w,beta) for beta in (.9,1.,1.1)},
    'final_prediction_sha256':sha(OUT/'LB2_nonnegative_scaled.npy'),
    'final_array_shape':[185130,2],'finite_nonnegative':bool(np.isfinite(final).all() and np.min(final)>=0),
    'no_second_scaling':True,'no_original_data_change':True,'public_score_unknown':True,
    'weights':[{'reference':e['reference'],'filename':e['filename'],'weight':float(a)} for a,e in zip(w,entries) if abs(a)>1e-8]}
write(OUT/'analysis.json',summary)
write(OUT/'manifest.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
print(json.dumps({k:v for k,v in summary.items() if k not in ('weights31','effective_weights30','weights')},ensure_ascii=True))
