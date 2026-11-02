"""Post-result diagnosis only: sealed predictions, no new fitting or submissions."""
from __future__ import annotations
import contextlib
from datetime import datetime,timezone,timedelta
import io
import itertools
import json
import math
import os
from pathlib import Path
import socket
import sys
import urllib.request
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
suite=Path(pointer['suite']);archive=Path(pointer['archive'])
OUT=CHAT/'outputs/V34_瓶颈复盘_20261031';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(archive/'source'))
from v34_common import AGES,SCALE,metric,reference,read_json,write_json,now,sha256
cfg=read_json(archive/'config.json')
official={'checked_at':now(),'read_only':True,'uploaded':False}
comp='ieee-bigdata-cup-2026-ai-emulation-challenge'
socket.setdefaulttimeout(20)
for key,proxy in urllib.request.getproxies().items():
 if key in ['http','https']:os.environ.setdefault(key+'_proxy',proxy)
try:
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  from kaggle import api
  api.authenticate()
  limits=api.competition_get_submission_limits(comp)
  records=api.competition_submissions(comp,page_size=100)
 selected=[]
 for r in records or []:
  name=getattr(r,'file_name',None) or getattr(r,'fileName',None)
  if '_V34_' not in (name or '') and 'F4height_keep0088AGB' not in (name or ''):continue
  score=getattr(r,'public_score',None)
  if score is None:score=getattr(r,'publicScore',None)
  selected.append({'filename':name,'public_score':str(score),'status':str(getattr(r,'status',None)),
    'reference':getattr(r,'ref',None),'date_api_UTC':str(getattr(r,'date',None))})
 official.update(read_success=True,submissions=selected,allowance={k:getattr(limits,k,None) for k in ['num_today','num_total','num_allowed_now']})
except Exception as error:official.update(read_success=False,error_type=type(error).__name__)
write_json(OUT/'Kaggle_公开结果只读核验.json',official)

def array(p):return np.asarray(np.load(p,mmap_mode='r',allow_pickle=False),dtype='float64')
def avg(paths):return np.mean([np.maximum(array(p),0.) for p in paths],axis=0)
def component(split,kind):
 old=Path(cfg['old_full_archive']);seed=cfg['seeds']
 if kind=='oldtree':
  if split=='future':paths=[Path(cfg['best_archive'])/f'lgb_seed{s}'/'profile_future_raw_scaled.npy' for s in seed]
  else:paths=[old/f'lgb_seed{s}'/f'profile_{split}_endpoint.npy' for s in seed]
  return avg(paths)[:,1]
 if kind=='oldgru':
  if split=='future':return avg([Path(cfg['best_archive'])/f'gru_history40_seed{s}'/'profile_future_raw_scaled.npy' for s in seed])[:,1]
  window='validation' if split=='val' else 'historical_check'
  return np.mean([np.maximum(array(old/f'gru_history40_seed{s}'/f'profile_{window}_trajectory.npy')[:,-1,1],0.) for s in seed],axis=0)
 return avg([archive/'models'/f'{kind}_{s}'/f'{split}_endpoint.npy' for s in seed])[:,0]

analysis={};future_details={}
for split in ['val','holdout','future']:
 base=array(archive/'combined'/f'{split}_benchmark0085.npy')
 a=array(archive/'combined'/f'A_single_{split}.npy')
 b=array(archive/'combined'/f'B_full_{split}.npy')
 ab=array(archive/'combined'/f'AB_fixed_{split}.npy')
 np.testing.assert_array_equal(ab,.5*a+.5*b)
 oldtree,oldgru,newtree,newgru=[component(split,k) for k in ['oldtree','oldgru','tree','gru']]
 np.testing.assert_allclose(.5*oldtree+.5*oldgru,base[:,1],rtol=0.,atol=0.)
 agb_cases={
  'benchmark0085':base[:,1],
  'only_replace_tree':.5*newtree+.5*oldgru,
  'only_replace_GRU3':.5*oldtree+.5*newgru,
  'B_full':b[:,1],
  'only_attention_AGB':a[:,1],
  'half_old_AGB_half_attention_AGB':.5*base[:,1]+.5*a[:,1],
  'half_old_AGB_half_B_AGB':.5*base[:,1]+.5*b[:,1],
  'AB_AGB_keep_old_height':ab[:,1]}
 if split!='future':
  truth=np.load(Path(cfg['cache'])/f'{split}_target.npy',mmap_mode='r')
  ages=np.tile(AGES,len(base)//15)
  scores={}
  for name,agb in agb_cases.items():
   pred=base.copy();pred[:,1]=agb
   scores[name]=metric(pred,truth,ages)
  scores['A_single_full']=metric(a,truth,ages)
  scores['AB_fixed_full']=metric(ab,truth,ages)
  baseline=scores['benchmark0085']
  for name,item in scores.items():
   item['total_change_vs_base']=item['score']/baseline['score']-1
   item['AGB_change_vs_base']=item['agb_mse']/baseline['agb_mse']-1
  analysis[split]=scores
 else:
  initial=np.load(Path(cfg['derived'])/'future_initial.npy',mmap_mode='r').reshape(-1,7)
  heavy=initial[:,1]>3*SCALE[1]
  for name,agb in agb_cases.items():
   future_details[name]={'zero_fraction_AGB':float(np.mean(agb==0.)),
    'mean_AGB_scaled':float(np.mean(agb)),
    'heavy_initial_rows':int(heavy.sum()),
    'heavy_AGB_forecast_initial_ratio_median':float(np.median(agb[heavy]*SCALE[1]/initial[heavy,1])),
    'heavy_AGB_below_half_initial_fraction':float(np.mean(agb[heavy]*SCALE[1]<.5*initial[heavy,1]))}

gates={}
for name in analysis['val']:
 if name=='benchmark0085':continue
 v,h=analysis['val'][name],analysis['holdout'][name]
 gates[name]={'both_local_totals_lower':v['total_change_vs_base']<0 and h['total_change_vs_base']<0,
  'validation_gain_at_least2pct':v['total_change_vs_base']<=-.02,
  'historical_degradation_no_more2pct':h['total_change_vs_base']<=.02,
  'both_targets_validation_degradation_no_more2pct':max(v['height_mse']/analysis['val']['benchmark0085']['height_mse']-1,v['AGB_change_vs_base'])<=.02}
 gates[name]['passes_existing_local_resource_gate']=all(gates[name][k] for k in ['validation_gain_at_least2pct','historical_degradation_no_more2pct','both_targets_validation_degradation_no_more2pct'])

# Quadratic identity valid on the SAME public subset. No use of all-test D as public D.
shown={'A':.119,'B':.086,'AB':.094}
for r in official.get('submissions',[]):
 for k,part in [('A','_V34_A_single_'),('B','_V34_B_full_'),('AB','_V34_AB_fixed_')]:
  if part in r['filename'] and 'COMPLETE' in r['status']:
   shown[k]=float(r['public_score'])
a,b,m=shown['A'],shown['B'],shown['AB']
d=2*a+2*b-4*m;c=2*m-(a+b)/2
weight=(b-c)/d
corners=[]
for da,db,dm in itertools.product([-.0005,.0005],repeat=3):
 aa,bb,mm=a+da,b+db,m+dm
 dd=2*aa+2*bb-4*mm;cc=2*mm-(aa+bb)/2
 if dd>0:corners.append(max(0.,min(1.,(bb-cc)/dd)))
geometry={'displayed_scores':shown,'same_public_subset_MSE_identity_required':True,
 'AB_equal_half_A_half_B_all_rows_exact':True,
 'error_cross_term_using_displayed':c,'error_correlation_using_displayed':c/math.sqrt(a*b),
 'A_weight_algebraic_minimum_using_displayed':max(0.,min(1.,weight)),
 'A_weight_rounding_sensitivity_corners':[min(corners),max(corners)],
 'diagnostic_only_not_new_weight_selection':True,'private_board_implication':None,
 'scores_rounded_3decimals':True,'not_a_statistical_confidence_interval':True}
report={'created_at':now(),'public_results':official,'public_geometry':geometry,
 'component_comparisons':analysis,'future_prediction_behavior_only_not_accuracy':future_details,
 'posthoc_local_gates':gates,'data_originals_modified':False,'new_training':False,
 'new_candidate_CSVs_generated':False,'uploaded':False,
 'scope':'Post-result analysis of previously inspected historical sets; not fresh blind testing.'}
write_json(OUT/'新旧分支逐项诊断.json',report)
summary={'created_at':report['created_at'],'official':official,'public_geometry':geometry,
 'comparisons':{s:{k:{f:v[f] for f in ['score','agb_mse','total_change_vs_base']} for k,v in vals.items()} for s,vals in analysis.items()},
 'local_gate_passers':[k for k,v in gates.items() if v['passes_existing_local_resource_gate']],
 'future_behavior':future_details,'report':str(OUT/'新旧分支逐项诊断.json')}
print(json.dumps(summary,ensure_ascii=True,indent=2))
