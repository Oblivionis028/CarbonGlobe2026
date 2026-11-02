"""Use actual LB3 feedback and prepare one identifiable new-model probe.

Workspace preparation only: no training, network, upload, or best replacement.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,shutil
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/LB_feedback32_20261101'
OUT=ROOT/'outputs/LB4_after0064_20261101';OUT.mkdir(exist_ok=False)
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
XGB=ROOT/'outputs/XGB174_full_20261101'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
protocol={'registered_at':now,'current_best_public':.064,'target':.051,'official_submissions_remaining':0,
          'new_scored_entry':'actual submitted LB3 nonnegative CSV with official .064 score',
          'feedback33':'same rounding-aware .0005 objective, sum1, L1<=5, all-row Gram proxy',
          'new_information_probe':'75% actual scored LB3 +25% new full XGB174/89 model, no final clipping needed',
          'why25pct':'a visible new direction; curvature-only cost inspected, not a promised score',
          'recommendation_rule':'prefer feedback-only if raw proxy gain>=.002, otherwise new-model probe',
          'no_public_score_assigned_to_unscored_models':True,'not_blind_validation':True,
          'training_started':False,'automatic_submission':False,'project_best_changed':False}
write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
bestpath=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=bestpath.read_bytes();best=read(bestpath)
publication=read(ROOT/'outputs/LB3_公开成绩_20261101/confirmed_publication.json')
receipt=read(publication['receipt']);official=next(x for x in receipt['submissions'] if x['reference']==57871428)
assert float(official['public_score'])==.064 and 'COMPLETE' in official['status']
assert best['public_score']==.064 and best['official_submission_reference']==57871428
assert sha(best['CSV_path'])==best['CSV_sha256']
assert receipt['allowance']['num_allowed_now']==0
r=read(OLD/'submission_registry.json');assert sha(r['prediction_matrix'])==r['prediction_matrix_sha256']
previous=np.load(r['prediction_matrix'],mmap_mode='r',allow_pickle=False)
with Path(best['CSV_path']).open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb'];ids=[];values=[]
    for row in reader:ids.append(row['id']);values.append([float(row['height']),float(row['agb'])])
B=np.asarray(values,dtype='float64');assert B.shape==(185130,2)
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==r['id_order_sha256']
P=np.vstack([previous,B.reshape(1,-1)]);np.save(OUT/'scaled_predictions.npy',P,allow_pickle=False)
entry={'matrix_index':32,'reference':57871428,'filename':official['filename'],'public_score':.064,
       'public_score_string':official['public_score'],'status':official['status'],'local_file':best['CSV_path'],
       'CSV_sha256':best['CSV_sha256'],'prediction_values_sha256':hashlib.sha256(B.tobytes()).hexdigest(),
       'rows':185130,'columns':2,'CSV_values_used_directly_no_second_normalization':True}
registry={**r,'created_at':now,'entries':r['entries']+[entry],'prediction_matrix':str(OUT/'scaled_predictions.npy'),
          'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),'matrix_shape':list(P.shape),
          'baseline_matrix_index':32,'num_allowed_now':0,'parent_registry_sha256':sha(OLD/'submission_registry.json')}
write(OUT/'submission_registry.json',registry);shutil.copy2(publication['receipt'],OUT/'official_receipt.json')
s=np.array([x['public_score'] for x in registry['entries']]);b=32;n=33
D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2;q=s-s[b]-np.diag(G)
anchor=np.zeros(n);anchor[b]=1.;x0=np.r_[anchor,anchor]
A=np.block([[-np.eye(n),np.eye(n)],[np.eye(n),np.eye(n)]])
eq=np.r_[np.ones(n),np.zeros(n)];limit=np.r_[np.zeros(n),np.ones(n)]
penalty=.0005
objective=lambda x:float(s[b]+q@x[:n]+x[:n]@G@x[:n]+penalty*x[n:].sum())
jac=lambda x:np.r_[q+2*G@x[:n],np.full(n,penalty)]
fit=minimize(objective,x0,jac=jac,method='SLSQP',bounds=[(None,None)]*n+[(0,None)]*n,
             constraints=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},
                          {'type':'ineq','fun':lambda x:A@x,'jac':lambda x:A},
                          {'type':'ineq','fun':lambda x:5.-limit@x,'jac':lambda x:-limit}],
             options={'ftol':1e-12,'maxiter':3000})
assert fit.success,fit.message
w=fit.x[:n];assert abs(w.sum()-1)<1e-9 and abs(w).sum()<=5.00000001
raw=w@P;F=np.maximum(raw,0).reshape(-1,2)
proxy=float(s[b]+q@w+w@G@w)
pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
np.testing.assert_allclose(proxy,w@s-.5*w@pair@w,atol=3e-14,rtol=0)
new=read(XGB/'results.json');assert new['status']=='complete' and new['training_sites']==52814
N=np.load(XGB/'future_scaled.npy',mmap_mode='r',allow_pickle=False)
assert sha(XGB/'future_scaled.npy')==new['evaluations']['future']['prediction_sha256']
assert N.shape==B.shape and np.isfinite(N).all() and not (N<0).any()
probe=.75*B+.25*N
distance=float(np.mean((N-B)**2));cost=.25**2*distance
assert np.isfinite(probe).all() and not (probe<0).any()
names={'feedback33':'CarbonGlobe_LB4_feedback33_nonnegative.csv',
       'XGB25':'CarbonGlobe_LB4_XGB174_probe25_with_LB3_nonnegative.csv'}
checks={}
for key,pred in (('feedback33',F),('XGB25',probe)):
    file=OUT/names[key]
    with file.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
        for rid,p in zip(ids,pred,strict=True):writer.writerow([rid,float(p[0]),float(p[1])])
    with file.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb'];back=np.empty_like(pred)
        for i,row in enumerate(reader):assert row['id']==ids[i];back[i]=float(row['height']),float(row['agb'])
        assert i+1==185130
    np.testing.assert_array_equal(back,pred)
    checks[key]={'candidate':str(file),'CSV_sha256':sha(file),'rows':185130,'IDs_exact':True,
                 'finite_nonnegative':True,'scaled_once':True,'CSV_roundtrip_exact':True,'public_score':None}
chosen='feedback33' if .064-proxy>=.002 else 'XGB25'
report={'created_at':now,'new_best_public':.064,'target0051_reached':False,
        'feedback33':{'weights':w.tolist(),'weight_L1':float(abs(w).sum()),'raw_proxy_MSE':proxy,
                      'raw_proxy_gain':float(.064-proxy),'final_clipped_score_estimate':None,
                      'conditional_rounding_halfwidth':float(.0005*abs(w).sum()),'iterations':int(fit.nit)},
        'probe':{'weights':{'LB3':.75,'XGB174':.25},'allrow_squared_distance':distance,
                 'curvature_only_cost_if_error_dot_zero':cost,'not_a_guaranteed_loss_bound':True,
                 'new_public_score':None,'hidden_error_correlation_unknown':True,
                 'formula_if_same_scoring_subset':'S(probe)=S(B)+.5*mean((B-y)*(N-B))+.0625*mean((N-B)^2)'},
        'recommended':chosen,'checks':checks,'official_submissions_remaining':0,'automatic_submission':False}
write(OUT/'analysis.json',report)
write(OUT/'delivery_prepared.json',{**checks[chosen],'archive':None,'report':None,'prepared_source':str(OUT),
                                'ready_for_manual_submission_after_allowance':True,'official_allowance_now':0,
                                'current_public_best':.064,'automatic_submission':False,'target0051_reached':False})
write(OUT/'manifest.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
assert bestpath.read_bytes()==before
print(json.dumps(report,ensure_ascii=True,indent=2))
