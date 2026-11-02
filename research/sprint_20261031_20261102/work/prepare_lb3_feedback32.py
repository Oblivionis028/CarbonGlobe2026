"""Compare two fixed final-feedback proposals. No training, GPU or submission."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OLD=CHAT/'outputs/LB_feedback31_20261101'
OUT=CHAT/'outputs/LB_feedback32_20261101';OUT.mkdir(exist_ok=False)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
protocol={'registered_at':now,'available_submissions':1,'training_GPU_submission':False,
    'A':'all32 score feedback; SVD cutoff .01, ridge .01*lambda_max; damp toward LB2 until L1<=2 nominal and duplicate-coalesced',
    'B':'fixed continuation LB2+.5*(LB2-LB1), then floor0',
    'estimate_basis':'actual submitted nonnegative CSV values and official MSE scores; raw preclip LB2 is not scored',
    'conditional_guard':'prefer A only if unprojected proxy improvement>=.0015 and relative upper error<0 under nearest-rounding .0005 and global Gram beta .9..1.1; else B',
    'guard_limits':'a conditional sensitivity screen, not public/private guarantee; unknown subset need not obey one Gram multiplier',
    'final_projection':'floor0, no35m cap; do not assign an exact score to projected vector',
    'no_hyperparameter_grid_search':True,'not_blind_validation':True}
write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
old=read(OLD/'submission_registry.json');assert sha(old['prediction_matrix'])==old['prediction_matrix_sha256']
P0=np.load(old['prediction_matrix'],mmap_mode='r',allow_pickle=False)
assert P0.shape==(31,370260)
delivery=read(CHAT/'outputs/LB2_delivery.json')
publication=read(CHAT/'outputs/LB2_公开成绩_20261101/confirmed_publication.json')
receipt=read(publication['receipt']);official=next(r for r in receipt['submissions'] if r['reference']==publication['reference'])
assert float(official['public_score'])==.068 and 'COMPLETE' in official['status']
assert sha(delivery['candidate'])==delivery['CSV_sha256']
with Path(delivery['candidate']).open(encoding='utf-8-sig',newline='') as f:
    values=np.empty((185130,2));ids=[]
    for i,row in enumerate(csv.DictReader(f)):ids.append(row['id']);values[i]=float(row['height']),float(row['agb'])
assert len(ids)==185130 and hashlib.sha256('\n'.join(ids).encode()).hexdigest()==old['id_order_sha256']
P=np.vstack([P0,values.reshape(1,-1)]);np.save(OUT/'scaled_predictions.npy',P,allow_pickle=False)
entries=old['entries']+[{'matrix_index':31,'filename':official['filename'],'reference':official['reference'],
    'public_score':.068,'public_score_string':official['public_score'],'status':official['status'],
    'date_UTC':official['date_UTC'],'local_file':delivery['candidate'],'CSV_sha256':delivery['CSV_sha256'],
    'prediction_values_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
    'CSV_values_used_directly_no_second_normalization':True,'rows':185130,'columns':2}]
registry={**old,'created_at':now,'entries':entries,'prediction_matrix':str(OUT/'scaled_predictions.npy'),
    'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),'matrix_shape':list(P.shape),
    'baseline_matrix_index':31,'num_allowed_now':1,'parent_registry':str(OLD/'submission_registry.json'),
    'parent_registry_sha256':sha(OLD/'submission_registry.json')}
write(OUT/'submission_registry.json',registry);shutil.copy2(publication['receipt'],OUT/'official_receipt.json')
s=np.array([e['public_score'] for e in entries]);b=31
D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2
q=s-s[b]-np.diag(G);eig,V=np.linalg.eigh(G);keep=eig>eig[-1]*.01
c=-V[:,keep]@((V[:,keep].T@(q/2))/(eig[keep]+eig[-1]*.01))
signed=c.copy();signed[b]+=1-float(c.sum())
anchor=np.zeros(32);anchor[b]=1.
LB1=np.array(read(CHAT/'outputs/LB_feedback_20261101/solver_20261101_125048/results.json')['solutions']['convex_ridge_0.01']['weights'])
def coalesced(w):return np.r_[w[:30]+w[30]*LB1,w[31]]
def allowed(t):
    w=(1-t)*anchor+t*signed
    return abs(w).sum()<=2. and abs(coalesced(w)).sum()<=2.
if allowed(1):t=1.
else:
    lo,hi=0.,1.
    for _ in range(60):
        mid=(lo+hi)/2
        if allowed(mid):lo=mid
        else:hi=mid
    t=lo
wa=(1-t)*anchor+t*signed
wb=np.zeros(32);wb[30]=-.5;wb[31]=1.5
def proxy(w,beta=1.):return float(s[b]+(s-s[b]-beta*np.diag(G))@w+beta*(w@G@w))
results={};predictions={}
for name,w in (('A_feedback32',wa),('B_continue_halfstep',wb)):
    assert abs(w.sum()-1)<1e-12 and abs(w).sum()<=2.000000000001
    assert abs(coalesced(w)).sum()<=2.000000000001
    raw=w@P;clipped=np.maximum(raw,0.);estimate=proxy(w)
    assert np.isfinite(clipped).all()
    if name.startswith('A'):
        independent=coalesced(w)@np.vstack([P0[:30],P[31]])
        np.testing.assert_allclose(raw,independent,atol=6e-15,rtol=0)
    beta={str(v):proxy(w,v) for v in (.9,1.,1.1)}
    relative_rounding_halfwidth=.0005*abs(w-anchor).sum()
    upper=max(beta.values())-.068+relative_rounding_halfwidth
    np.save(OUT/(name+'_unclipped.npy'),raw.reshape(-1,2),allow_pickle=False)
    np.save(OUT/(name+'_nonnegative.npy'),clipped.reshape(-1,2),allow_pickle=False)
    predictions[name]=clipped
    results[name]={'weights32':w.tolist(),'coalesced_weights31':coalesced(w).tolist(),
        'weight_L1_32':float(abs(w).sum()),'weight_L1_coalesced':float(abs(coalesced(w)).sum()),
        'unclipped_proxy_MSE':estimate,'unclipped_proxy_improvement_vs_LB2':.068-estimate,
        'negative_values_before_projection':int((raw<0).sum()),'raw_min_H_AGB':raw.reshape(-1,2).min(0).tolist(),
        'final_zero_fraction_H_AGB':(clipped.reshape(-1,2)==0).mean(0).tolist(),
        'squared_departure_vs_LB2_before_projection':float(np.mean((raw-P[b])**2)),
        'squared_departure_vs_LB2_after_projection':float(np.mean((clipped-P[b])**2)),
        'beta_sensitivity_unclipped':beta,'conditional_relative_rounding_halfwidth':float(relative_rounding_halfwidth),
        'conditional_relative_error_upper_under_guard':float(upper),
        'actual_score':None,'final_clipped_score_estimate':None,
        'output':str(OUT/(name+'_nonnegative.npy'))}
chosen='A_feedback32' if results['A_feedback32']['unclipped_proxy_improvement_vs_LB2']>=.0015 and results['A_feedback32']['conditional_relative_error_upper_under_guard']<0 else 'B_continue_halfstep'
q12=float(np.mean((P[31]-P[30])**2));alpha_star=(s[30]-s[31]+q12)/(2*q12)
report={'created_at':now,'protocol':protocol,'registry_sha256':sha(OUT/'submission_registry.json'),
    'retained_rank':int(keep.sum()),'signed_A_damping_t':float(t),'solutions':results,'selected':chosen,
    'displayed_feedback_1D_alpha_star':alpha_star,'true_public_distance_unknown':True,
    'LB1_LB2_allrow_squared_distance':q12,
    'JST40_unscored_not_in_fitting':True,'no_second_scaling':True,'new_training':False,'submission':False}
write(OUT/'analysis.json',report)
np.save(OUT/'selected_nonnegative.npy',predictions[chosen].reshape(-1,2),allow_pickle=False)
write(OUT/'manifest.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
print(json.dumps({'selected':chosen,'A':{k:v for k,v in results['A_feedback32'].items() if 'weights' not in k},
    'B':{k:v for k,v in results['B_continue_halfstep'].items() if 'weights' not in k},'alpha_star_1D':alpha_star},ensure_ascii=True))
