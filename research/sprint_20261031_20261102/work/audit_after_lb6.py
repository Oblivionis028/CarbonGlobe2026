"""Evidence review after LB6=.068. No new candidate, training or submissions.

Appends only the actual scored mixed CSV to the tracked registry. Calibration
directions remain unscored, and projected correlations are not hidden labels.
"""
from pathlib import Path
import csv,json,shutil
import numpy as np
from scipy.optimize import minimize
from prepare_lb5_column_control import read_csv,read,write,sha,numeric_sha,now

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/LB6_evidence_review_20261102';OUT.mkdir(exist_ok=False)
OLD=ROOT/'outputs/LB6_after0065_20261102'
BEST=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'

before=BEST.read_bytes();best=read(BEST)
publication=read(ROOT/'outputs/LB6_公开成绩_20261102/confirmed_publication.json')
receipt=read(publication['receipt']);assert publication['confirmed'] and publication['score']==.068
assert best['public_score']==.064 and best['official_submission_reference']==57871428
assert receipt['allowance']['num_allowed_now']==2
archive=Path(publication['archive'])
official=next(x for x in receipt['submissions'] if x['reference']==publication['reference'])
M_file=archive/'candidates'/official['filename']
ids,B=read_csv(best['CSV_path']);mids,M=read_csv(M_file);assert ids==mids
N_file=archive/'model/sources/DHT1_frozen/future_scaled.npy'
N=np.asarray(np.load(N_file,mmap_mode='r',allow_pickle=False),dtype='float64')
np.testing.assert_array_equal(M,.85*B+.15*N)
old=read(OLD/'submission_registry.json');assert sha(old['prediction_matrix'])==old['prediction_matrix_sha256']
P0=np.load(old['prediction_matrix'],mmap_mode='r',allow_pickle=False);assert P0.shape==(35,370260)
P=np.vstack([P0,M.reshape(1,-1)]);np.save(OUT/'scaled_predictions.npy',P,allow_pickle=False)
entry={'matrix_index':35,'reference':publication['reference'],'filename':M_file.name,'public_score':.068,
       'public_score_string':official['public_score'],'status':official['status'],'local_file':str(M_file),
       'CSV_sha256':sha(M_file),'prediction_values_sha256':numeric_sha(M.reshape(-1)),
       'rows':185130,'columns':2,'CSV_values_used_directly_no_second_normalization':True}
registry={**old,'created_at':now(),'entries':old['entries']+[entry],'matrix_shape':list(P.shape),
          'prediction_matrix':str(OUT/'scaled_predictions.npy'),'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),
          'parent_registry_sha256':sha(OLD/'submission_registry.json'),'num_allowed_now':2}
write(OUT/'submission_registry.json',registry);shutil.copy2(publication['receipt'],OUT/'official_receipt.json')
shutil.copy2(__file__,OUT/'source.py')
protocol={'registered_at':now(),'only36_actual_scores_in_registry':True,'best_remains':.064,
          'no_new_candidate_or_submission':True,'no_training':True,
          'feedback_objective':'raw allrow proxy + .0005*L1, sum1 and L1<=5',
          'calibration_directions':'global H scale; global AGB scale; joint scale; young-up old-down H relative scale',
          'projected_error_is_not_full_error':True,'no_private_score_or0051_guarantee':True}
write(OUT/'protocol.json',protocol)
s=np.array([e['public_score'] for e in registry['entries']]);b=32;n=36
D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2;q=s-s[b]-np.diag(G);g=q/2
anchor=np.zeros(n);anchor[b]=1.;x0=np.r_[anchor,anchor]
A=np.block([[-np.eye(n),np.eye(n)],[np.eye(n),np.eye(n)]])
eq=np.r_[np.ones(n),np.zeros(n)];limit=np.r_[np.zeros(n),np.ones(n)]
fit=minimize(lambda x:float(s[b]+q@x[:n]+x[:n]@G@x[:n]+.0005*x[n:].sum()),x0,
    jac=lambda x:np.r_[q+2*G@x[:n],np.full(n,.0005)],method='SLSQP',
    bounds=[(None,None)]*n+[(0,None)]*n,
    constraints=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},
                 {'type':'ineq','fun':lambda x:A@x,'jac':lambda x:A},
                 {'type':'ineq','fun':lambda x:5-limit@x,'jac':lambda x:-limit}],
    options={'ftol':1e-12,'maxiter':3000})
assert fit.success,fit.message
w=fit.x[:n];assert abs(w.sum()-1)<1e-9 and abs(w).sum()<5.0000001
estimate=float(s[b]+q@w+w@G@w)
pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
np.testing.assert_allclose(estimate,w@s-.5*w@pair@w,atol=3e-14,rtol=0)
feedback={'weights36':w.tolist(),'raw_proxy_MSE':estimate,'raw_proxy_gain_vs_best':float(.064-estimate),
          'L1':float(abs(w).sum()),'conditional_rounding_halfwidth':float(.0005*abs(w).sum()),
          'new_public_score':None,'clipped_score_estimate':None}
distance=float(np.mean((N-B)**2));dot=(.068-.064-.15**2*distance)/(.30)
neural={'actual_mixed_score':.068,'mixture_alpha':.15,'allrow_squared_distance':distance,
        'error_dot_using_allrow_proxy':dot,'conditional_rounding_error_dot_interval':[dot-.001/.30,dot+.001/.30],
        'nominal_alpha_star':-dot/distance,'nominal_raw_optimum_score':.064-dot*dot/distance,
        'nominal_correction_requires_negative_neural_weight':True,
        'unscored_standalone_neural_inference':.064+2*dot+distance,
        'inferred_values_are_not_official_scores':True,'unknown_public_Gram_adds_uncertainty':True}

# Inspect simple calibration directions without assigning them fabricated
# scores. The unidentifiable part can correlate with the unknown error.
age=np.array([int(r.rsplit('_',1)[1]) for r in ids]);contrast=np.where(age<=30,1.,np.where(age>=100,-1.,0.))
directions={}
for name,mask in (('height_scale',(1.,0.)),('AGB_scale',(0.,1.)),('joint_scale',(1.,1.))):
    directions[name]=(B*np.array(mask)).reshape(-1)
directions['height_age_contrast']=(B*np.column_stack([contrast,np.zeros(len(B))])).reshape(-1)
eig,V=np.linalg.eigh(G);calibrations={}
for name,d in directions.items():
    stats={'direction_squared_norm_allrows':float(np.mean(d*d)),'official_score':None,'projections':{}}
    for tol in (.001,.0001):
        keep=eig>eig[-1]*tol;k=D@d/P.shape[1]
        c=V[:,keep]@((V[:,keep].T@k)/eig[keep]);projected=c@D
        residual=d-projected
        known_dot=float(g@c)
        score_coefficient=c.copy();score_coefficient[b]-=c.sum()
        rounding=float(.00025*np.abs(score_coefficient).sum())
        known_error_energy=float((V[:,keep].T@g/eig[keep])@(V[:,keep].T@g))
        remaining_error_energy=max(.064-known_error_energy,0.)
        unobserved_cauchy=float(np.sqrt(remaining_error_energy*np.mean(residual*residual)))
        stats['projections'][str(tol)]={'rank':int(keep.sum()),
          'unidentified_energy_fraction':float(np.mean(residual*residual)/np.mean(d*d)),
          'known_component_error_dot':known_dot,'conditional_rounding_halfwidth':rounding,
          'unobserved_component_Cauchy_bound_if_allrow_proxy_exact':unobserved_cauchy,
          'not_an_independent_accuracy_test':True}
    calibrations[name]=stats
report={'created_at':now(),'LB6_confirmed_score':.068,'best_public_score':.064,
        'relative_public_MSE_increase':.068/.064-1,'remaining_submissions_at_receipt':2,
        'receipt_checked_at':receipt['checked_at'],'mixture_exact_reconstruction':True,
        'feedback36':feedback,'neural_direction':neural,'calibration_diagnostics':calibrations,
        'target0051_reached':False,'new_public_score_claimed':False,'automatic_submission':False}
write(OUT/'analysis.json',report)
write(OUT/'manifest.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
assert BEST.read_bytes()==before
print(json.dumps({**report,'feedback36':{k:v for k,v in feedback.items() if k!='weights36'}},ensure_ascii=True,indent=2))
