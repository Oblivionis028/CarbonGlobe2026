"""Numerical review of a stronger scored blend and a new, unscored full model.

No network, training, project writes, or automatic submission.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/score_priority_0051_20261101'
REGISTRY=ROOT/'outputs/LB_feedback32_20261101/submission_registry.json'
DHT=ROOT/'outputs/DHT1_endpoint_full_20261101'
CACHE=Path(r'D:\KAGGLE\CarbonGlobe2026\artifacts\cache\cg_expanded_31ca48c962b56939')
OUT=BASE/'candidate_review';OUT.mkdir(exist_ok=False)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
protocol={'registered_at':now,'scored_blend':'SVD tolerance .001, ridge .001*top eigenvalue; no extra fitted parameters',
          'reason':'performance-first expansion from nine to seventeen usable scored directions',
          'source':'32 actual scored nonnegative CSV vectors, not raw unclipped LB2',
          'new_model':'144 full annual supervised passes, then fixed endpoint fine-tuning; historical338-site selection only',
          'new_model_public_score':None,'optional_probe':'fixed .85 LB3_R17 + .15 new DHT1',
          'projection':'final floor0, no upper height cap','private_score_not_estimated':True,
          'no_assertion_of_reaching0051':True,'public_subset_Gram_unknown':True,
          'test_Geometry_is_not_accuracy_validation':True,'automatic_submission':False}
write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
r=read(REGISTRY);assert sha(r['prediction_matrix'])==r['prediction_matrix_sha256']
P=np.load(r['prediction_matrix'],mmap_mode='r',allow_pickle=False)
assert P.shape==(32,370260) and P.dtype==np.float64 and not P.flags.writeable
s=np.array([entry['public_score'] for entry in r['entries']]);b=31
assert s[b]==.068 and r['entries'][b]['reference']==57861343
for i,entry in enumerate(r['entries']):
    assert hashlib.sha256(np.ascontiguousarray(P[i]).tobytes()).hexdigest()==entry['prediction_values_sha256']
D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2
q=s-s[b]-np.diag(G);eig,V=np.linalg.eigh(G);keep=eig>eig[-1]*.001
c=-V[:,keep]@((V[:,keep].T@(q/2))/(eig[keep]+eig[-1]*.001))
w=c.copy();w[b]+=1-c.sum()
assert abs(w.sum()-1)<1e-12 and int(keep.sum())==17
raw=w@P;final=np.maximum(raw,0).reshape(-1,2)
assert final.shape==(185130,2) and np.isfinite(final).all()
pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
proxy=float(s[b]+q@w+w@G@w)
np.testing.assert_allclose(proxy,w@s-.5*(w@pair@w),rtol=0,atol=2e-14)
np.save(OUT/'LB3_R17_unclipped.npy',raw.reshape(-1,2),allow_pickle=False)
np.save(OUT/'LB3_R17_nonnegative.npy',final,allow_pickle=False)

result={'created_at':now,'registry':str(REGISTRY),'registry_sha256':sha(REGISTRY),
        'prediction_matrix':r['prediction_matrix'],'prediction_matrix_sha256':r['prediction_matrix_sha256'],
        'weights32':w.tolist(),'retained_rank':int(keep.sum()),'L1':float(abs(w).sum()),
        'raw_proxy_MSE':proxy,'raw_proxy_gain_vs_LB2':float(.068-proxy),
        'raw_negative_fraction':float((raw<0).mean()),'final_zero_fraction':(final==0).mean(0).tolist(),
        'final_range_H_AGB':[final.min(0).tolist(),final.max(0).tolist()],
        'mean_squared_departure_vs_LB2':float(np.mean((final.reshape(-1)-P[b])**2)),
        'conditional_nearest_rounding_halfwidth':float(.0005*abs(w).sum()),
        'beta_sensitivity_unclipped':{str(beta):float(s[b]+(s-s[b]-beta*np.diag(G))@w+beta*(w@G@w)) for beta in (.9,1.,1.1)},
        'actual_public_score':None,'private_score':None,'clipped_score_estimate':None,
        'not_blind_validation':True,'target0051_reached':False,'target0051_supported_by_current_evidence':False}

new=read(DHT/'results.json');assert new['status']=='complete'
N=np.load(DHT/'future_scaled.npy',mmap_mode='r',allow_pickle=False).astype('float64').reshape(-1)
assert N.shape==(370260,) and np.isfinite(N).all() and np.min(N)>=0
assert sha(DHT/'future_scaled.npy')==new['evaluations']['future']['prediction_sha256']
delta=N-P[b]
for tol in (.01,.001):
    valid=eig>eig[-1]*tol
    coefficients=V[:,valid]@((V[:,valid].T@(D@delta/P.shape[1]))/eig[valid])
    projected=coefficients@D;novel=delta-projected
    result.setdefault('new_model_geometric_review',{})[str(tol)]={
        'known_direction_projection_rank':int(valid.sum()),
        'squared_departure_vs_LB2':float(np.mean(delta*delta)),
        'unidentified_direction_energy_fraction':float(np.mean(novel*novel)/np.mean(delta*delta)),
        'error_dot_identified_projection_proxy':float((q/2)@coefficients),
        'unknown_error_dot_residual':None,'not_a_public_score_prediction':True}
result['DHT1']={'path':str(DHT),'selected_epoch':new['selected_epoch'],
               'fine_tuning_epochs_completed':new['epochs_completed'],'actual_public_score':None,
               'future_prediction_sha256':sha(DHT/'future_scaled.npy'),'historical':{}}
for split in ('val','holdout'):
    ys=np.load(CACHE/(split+'_y.npy'),mmap_mode='r',allow_pickle=False)
    truth=np.asarray(ys[:,:,40,:2],dtype='float64').reshape(-1,2)/np.array([10.90645,3.39567])
    p=np.load(DHT/(split+'_scaled.npy'),mmap_mode='r',allow_pickle=False)
    baseline=np.maximum(np.load(ROOT/('outputs/NCO2_AGB_full_20261031_173343/'+split+'_candidate.npy'),mmap_mode='r',allow_pickle=False),0)
    per=lambda z: {'total_mse':float(np.mean((z-truth)**2)),'target_mse':np.mean((z-truth)**2,axis=0).tolist()}
    result['DHT1']['historical'][split]={'NC1':per(baseline),'new_model':per(p),
                                      'fixed15pct_blend_with_NC1':per(.85*baseline+.15*p)}

with Path(r['entries'][31]['local_file']).open(encoding='utf-8-sig',newline='') as stream:
    ids=[row['id'] for row in csv.DictReader(stream)]
assert len(ids)==185130 and len(set(ids))==len(ids)
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==r['id_order_sha256']
(OUT/'ordered_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
outputs={}
for name,pred in [('CarbonGlobe_LB3_publicFeedback32_R17_nonnegative.csv',final),
                 ('CarbonGlobe_DHT1_probe15_with_LB3_R17_nonnegative.csv',.85*final+.15*N.reshape(-1,2))]:
    destination=OUT/name
    with destination.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['id','height','agb'])
        for identifier,values in zip(ids,pred,strict=True):writer.writerow([identifier,float(values[0]),float(values[1])])
    with destination.open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream);assert reader.fieldnames==['id','height','agb']
        back=np.empty_like(pred)
        for i,row in enumerate(reader):assert row['id']==ids[i];back[i]=float(row['height']),float(row['agb'])
        assert i+1==185130
    np.testing.assert_array_equal(back,pred);assert np.isfinite(back).all() and not (back<0).any()
    outputs[name]={'path':str(destination),'sha256':sha(destination),'rows':185130,
                   'sample_order_exact':True,'finite_nonnegative':True,'CSV_roundtrip_exact':True,
                   'output_already_scaled_once':True,'public_score':None}
result['outputs']=outputs
result['recommended_next_submission']='CarbonGlobe_LB3_publicFeedback32_R17_nonnegative.csv'
result['recommendation_reason']='uses measured scores only; new DHT1 is retained as an unscored direction, not credited with an invented score'
write(OUT/'review.json',result)
write(OUT/'manifest.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}})
print(json.dumps(result,ensure_ascii=True,indent=2))
