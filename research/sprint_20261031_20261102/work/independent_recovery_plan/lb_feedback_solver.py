"""CPU-only regularized public-feedback blending; G_all is an explicit proxy.

Uses CSV values already scaled once. No training, GPU, network, CSV creation,
submission, or project writes. Reported scores are conditional proxy estimates.
"""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
INPUT=CHAT/'outputs/LB_feedback_20261101'
RIDGE=(1e-3,1e-2,1e-1)
SVD_TOL=(1e-2,1e-3)
BETA=(.5,.75,1.,1.25,1.5)
SEED=20261101


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def simplex(v):
    u=np.sort(v)[::-1];cs=np.cumsum(u)-1.;j=np.arange(1,len(v)+1)
    rho=np.flatnonzero(u-cs/j>0)[-1]
    return np.maximum(v-cs[rho]/(rho+1),0.)


def convex_qp(G,q,anchor,alpha,max_iter=20000):
    """min w'G w+q'w+alpha||w-e_anchor||^2 on the simplex, FISTA."""
    eye=np.zeros(len(q));eye[anchor]=1.
    A=G+alpha*np.eye(len(q));linear=q-2*alpha*eye
    lipschitz=2*np.linalg.eigvalsh(A)[-1]
    if lipschitz<=0:return eye,0,0.
    w=eye.copy();z=w.copy();t=1.
    for iteration in range(1,max_iter+1):
        nxt=simplex(z-(2*A@z+linear)/lipschitz)
        nt=(1+np.sqrt(1+4*t*t))/2
        if np.linalg.norm(nxt-w,np.inf)<1e-11:
            w=nxt;break
        z=nxt+(t-1)/nt*(nxt-w);w=nxt;t=nt
    residual=float(np.linalg.norm(w-simplex(w-(2*A@w+linear)/lipschitz),np.inf))
    return w,iteration,residual


def proxy(w,G,s,anchor,beta=1.):
    # Exact if and only if the Gram and scores refer to the same evaluation measure.
    return float(s[anchor]+(s-s[anchor]-beta*np.diag(G))@w+beta*(w@G@w))


def main():
    started=time.monotonic()
    # Known-truth engineering check of the exact MSE identity and constrained solver.
    rs=np.random.default_rng(712);sp=rs.normal(size=(5,200));sy=rs.normal(size=200)
    ss=((sp-sy)**2).mean(1);sd=sp-sp[0];sg=sd@sd.T/200
    sw=np.array([.2,.4,-.1,.3,.2])
    np.testing.assert_allclose(proxy(sw,sg,ss,0),np.mean((sw@sp-sy)**2),rtol=0,atol=1e-12)
    sq=ss-ss[0]-np.diag(sg);testw,_,testres=convex_qp(sg,sq,0,.01)
    if np.min(testw)<0 or abs(testw.sum()-1)>1e-10 or testres>1e-8:raise AssertionError('Convex solver check failed')
    registry=read(INPUT/'submission_registry.json')
    entries=sorted(registry['entries'],key=lambda e:e['matrix_index'])
    if [e['matrix_index'] for e in entries]!=list(range(len(entries))):raise ValueError('Matrix indices not contiguous')
    matrix_path=Path(registry['prediction_matrix'])
    if sha(matrix_path)!=registry['prediction_matrix_sha256']:raise ValueError('Prediction matrix changed')
    P=np.load(matrix_path,mmap_mode='r',allow_pickle=False)
    if P.flags.writeable or tuple(P.shape)!=tuple(registry['matrix_shape']) or P.dtype!=np.float64:
        raise ValueError('Expected read-only float64 original scaled CSV matrix')
    for i,e in enumerate(entries):
        if 'COMPLETE' not in e['status']:raise ValueError('Unscored input')
        if hashlib.sha256(np.ascontiguousarray(P[i]).tobytes()).hexdigest()!=e['prediction_values_sha256']:
            raise ValueError('Original CSV numeric hash differs')
        if not np.isfinite(P[i]).all() or (P[i]<0).any():raise ValueError('Input predictions must be finite nonnegative')
    s=np.array([e['public_score'] for e in entries],dtype='float64');anchor=int(registry['baseline_matrix_index'])
    if s[anchor]!=s.min():raise ValueError('Fixed baseline is not a best displayed score')
    D=np.asarray(P)-np.asarray(P[anchor])[None]
    G=D@D.T/P.shape[1];G=(G+G.T)/2
    eigen,V=np.linalg.eigh(G);top=float(eigen[-1])
    if top<=0:raise ValueError('No identifiable prediction directions')
    q=s-s[anchor]-np.diag(G)
    out=INPUT/('solver_'+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'source.py')
    np.save(out/'anchor_Gram_allrows.npy',G,allow_pickle=False)
    protocol={'registered_at':now(),'registry_sha256':sha(INPUT/'submission_registry.json'),
        'matrix_sha256':registry['prediction_matrix_sha256'],'id_order_sha256':registry['id_order_sha256'],
        'anchor_matrix_index':anchor,'anchor_reference':entries[anchor]['reference'],
        'input_values':'exact CSV values already competition-scaled; no second division',
        'G':'all-row proxy Gram; unknown true public subset Gram is not observed',
        'simplex_objective':'proxy MSE+alpha||w-e_anchor||^2; nonnegative sum1 weights',
        'ridge_fractions_of_lambda_max':RIDGE,'predeclared_primary':'convex_ridge_0.01',
        'SVD_tolerances':SVD_TOL,'beta_fit':False,'beta_sensitivity_only':BETA,
        'rounding_halfwidths':(.0005,.001),'nearest_rounding_is_assumption':True,
        'score_noise_draws':32,'score_noise_seed':SEED,'weights_selected_with_all30_public_feedback':True,
        'not_blind_validation':True,'no_public_score_guarantee_or_005_promise':True,
        'no_GPU_training_CSV_project_write_or_submission':True}
    write(out/'protocol.json',protocol)
    duplicate={}
    for e in entries:duplicate.setdefault(e['prediction_values_sha256'],[]).append(e['matrix_index'])
    duplicate=[x for x in duplicate.values() if len(x)>1]
    for group in duplicate:
        if np.ptp(s[group])>.0010000001:raise ValueError('Identical prediction has inconsistent scores')
    report={'created_at':now(),'protocol':protocol,'entries':[{k:e[k] for k in ('matrix_index','reference','public_score','filename','CSV_sha256')} for e in entries],
        'spectrum':{'eigenvalues_ascending':eigen.tolist(),'lambda_max':top,
            'rank_relative_1e3':int((eigen>top*1e-3).sum()),'rank_relative_1e2':int((eigen>top*1e-2).sum()),
            'negative_eigenvalues_numerical':eigen[eigen<0].tolist(),'exact_numeric_duplicate_groups':duplicate},
        'solutions':{},'limits':['public subset Gram is unknown; all-row approximation may bias estimates',
            'rounding intervals below are conditional on proxy Gram and nearest rounding, not total confidence intervals',
            'beta variation is a descriptive Gram-scale sensitivity, not a fitted public-mask model',
            'using all30 scores for optimization is public-feedback fitting, not an independent validation'],
        'GPU_used':False,'training_performed':False,'CSV_generated':False}
    weights={}
    for fraction in RIDGE:
        w,it,res=convex_qp(G,q,anchor,top*fraction)
        weights['convex_ridge_'+str(fraction)]=(w,{'kind':'nonnegative_convex','ridge_fraction':fraction,'iterations':it,'projected_gradient_residual':res})
    for tol in SVD_TOL:
        keep=eigen>tol*top
        for fraction in RIDGE:
            c=-V[:,keep]@((V[:,keep].T@(q/2))/(eigen[keep]+top*fraction))
            w=c.copy();w[anchor]+=1-float(c.sum())
            weights[f'SVD_tol{tol}_ridge{fraction}']=(w,{'kind':'unconstrained_SVD_diagnostic','SVD_tolerance':tol,'ridge_fraction':fraction,'retained_rank':int(keep.sum())})
    for name,(w,details) in weights.items():
        estimate=proxy(w,G,s,anchor);L1=float(np.abs(w).sum())
        prediction=w@P
        if not np.isfinite(prediction).all():raise ValueError('Nonfinite fused vector')
        conditional={str(eps):[estimate-eps*L1,estimate+eps*L1] for eps in (.0005,.001)}
        details.update(weights=w.tolist(),weight_reference_map=[{'matrix_index':i,'reference':entries[i]['reference'],'filename':entries[i]['filename'],'weight':float(x)} for i,x in enumerate(w) if abs(x)>1e-8],
            sum_weights=float(w.sum()),L1_weights=L1,largest_absolute_weight=float(np.max(np.abs(w))),negative_weights=int((w< -1e-12).sum()),
            proxy_MSE_estimate_beta1=estimate,proxy_improvement_vs_anchor=float(s[anchor]-estimate),
            conditional_score_rounding_intervals=conditional,
            beta_sensitivity={str(beta):proxy(w,G,s,anchor,beta) for beta in BETA},
            predicted_negative_values=int((prediction<0).sum()),minimum_prediction=float(prediction.min()),
            mean_squared_departure_from_anchor=float(np.mean((prediction-P[anchor])**2)),
            requires_clipping_before_submission=bool((prediction<0).any()),
            score_formula_applies_to_unclipped_vector=True)
        if details['kind']=='nonnegative_convex':
            if np.min(w)<0 or abs(w.sum()-1)>1e-9 or (prediction<0).any():raise ValueError('Invalid convex combination')
            dest=out/(name+'_scaled_predictions.npy');np.save(dest,prediction.reshape(-1,2),allow_pickle=False)
            details['workspace_prediction_file']=str(dest);details['prediction_sha256']=sha(dest)
        report['solutions'][name]=details
    # Repeat the fixed middle-ridge fit with plausible displayed-score quantization noise.
    primary=weights['convex_ridge_0.01'][0];rng=np.random.default_rng(SEED);noise=[]
    for _ in range(32):
        perturbed=s+rng.uniform(-.0005,.0005,len(s))
        pn=perturbed-perturbed[anchor]-np.diag(G)
        w,it,res=convex_qp(G,pn,anchor,top*.01)
        noise.append({'L1_weight_change':float(np.abs(w-primary).sum()),'weight_max_abs_change':float(np.max(np.abs(w-primary))),
            'proxy_at_original_reported_scores':proxy(w,G,s,anchor),'iterations':it})
    report['fixed_primary_score_rounding_perturbation']={'draws':noise,
        'max_L1_weight_change':max(x['L1_weight_change'] for x in noise),
        'proxy_at_original_scores_range':[min(x['proxy_at_original_reported_scores'] for x in noise),max(x['proxy_at_original_reported_scores'] for x in noise)],
        'not_a_probability_confidence_interval':True}
    report['elapsed_seconds']=time.monotonic()-started
    write(out/'results.json',report)
    lines=['# Public-feedback blending: conditional proxy analysis','',
        'All-row Gram is a proxy for the unknown public subset. These are fitted estimates, not promised leaderboard scores.',
        'CSV values are used directly in competition-scaled units. No second normalization, clipping or CSV submission occurred.','',
        '| Solution | Proxy MSE | Gain vs .084 | L1 weights | Negative weights | Negative predictions |',
        '|---|---:|---:|---:|---:|---:|']
    for name,d in report['solutions'].items():
        lines.append(f"| {name} | {d['proxy_MSE_estimate_beta1']:.6f} | {d['proxy_improvement_vs_anchor']:+.6f} | {d['L1_weights']:.3f} | {d['negative_weights']} | {d['predicted_negative_values']} |")
    lines+=['','The predeclared primary is convex_ridge_0.01. Its weights and conditional rounding/Gram-scale sensitivities are in results.json.',
        'Unconstrained SVD rows are diagnostic; any later clipping changes the vector and invalidates its original quadratic estimate.',
        'Independent known-mixture score checks must accompany this report before treating its proxy as calibrated.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'manifest.json',{'files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    write(INPUT/'solver_latest.json',{'output':str(out),'source_sha256':sha(__file__),'completed_at':now(),'GPU_used':False})
    print(json.dumps({'output':str(out),'elapsed_seconds':report['elapsed_seconds'],'primary':report['solutions']['convex_ridge_0.01']},ensure_ascii=True))


if __name__=='__main__':main()
