"""Read-only official allowance/result query and sealed-candidate verification."""
from __future__ import annotations
import contextlib
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import io
import json
import math
import os
from pathlib import Path
import socket
import urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT=CHAT/'outputs/V34_提交安排_20261031';OUT.mkdir(exist_ok=True)
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
suite=Path(pointer['suite']);archive=Path(pointer['archive'])
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result=read(archive/'完整训练结果.json');manifest=read(archive/'manifest.json')['files']
cfg=read(archive/'config.json')
with (Path(cfg['test_dir'])/'sample_submission.csv').open(newline='',encoding='utf-8-sig') as f:
 sample_ids=[r['id'] for r in csv.DictReader(f)]
checks={}
for key,record in result['candidates'].items():
 p=archive/'提交候选'/Path(record['file']).name
 actual=digest(p)
 if actual!=record['sha256'] or actual!=manifest[p.relative_to(archive).as_posix()]:
  raise ValueError('Sealed CSV changed: '+key)
 n=0;minimum=[float('inf'),float('inf')]
 with p.open(newline='',encoding='utf-8-sig') as f:
  reader=csv.DictReader(f)
  if reader.fieldnames!=['id','height','agb']:raise ValueError('CSV columns changed')
  for n,row in enumerate(reader,1):
   if n>len(sample_ids) or row['id']!=sample_ids[n-1]:raise ValueError('CSV ID/order changed')
   for j,t in enumerate(['height','agb']):
    v=float(row[t])
    if not math.isfinite(v) or v<0:raise ValueError('Invalid CSV value')
    minimum[j]=min(minimum[j],v)
 if n!=185130 or n!=len(sample_ids):raise ValueError('Row count differs')
 checks[key]={'path':str(p),'rows':n,'sha256':actual,'sample_ids_order_exact':True,'finite_nonnegative':True,'minimum_scaled':minimum}
model_checks={}
for root in sorted((archive/'models').iterdir()):
 if not root.is_dir():continue
 m=read(root/'metrics.json');file=root/('model.txt' if root.name.startswith('tree_') else 'best.pt')
 if digest(file)!=m['model_sha256']:raise ValueError('Sealed model changed')
 if not root.name.startswith('tree_'):
  history=read(root/'history.json')
  if any(h['train_sites']!=52814 or h['train_trajectories']!=792210 for h in history):raise ValueError('Incomplete epoch')
  model_checks[root.name]={'epochs_completed':len(history),'best_epoch':m['best_epoch'],'all_epochs_full_coverage':True}
 else:model_checks[root.name]={'train_sites':m['train_sites'],'train_rows':m['train_rows'],'best_iteration':m['best_iteration']}
report={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
 'all_seven_models_verified':len(model_checks)==7,'models':model_checks,'candidates':checks,
 'comparisons':result['comparisons'],'uploaded':False}
(OUT/'候选文件复核.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
official={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
 'competition':'ieee-bigdata-cup-2026-ai-emulation-challenge','read_only':True,'uploaded':False}
socket.setdefaulttimeout(20)
for key,proxy in urllib.request.getproxies().items():
 if key in ['http','https']:os.environ.setdefault(key+'_proxy',proxy)
try:
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  from kaggle import api
  api.authenticate()
  limits=api.competition_get_submission_limits(official['competition'])
  rows=api.competition_submissions(official['competition'],page_size=100)
 submissions=[]
 for row in rows or []:
  score=getattr(row,'public_score',None)
  if score is None:score=getattr(row,'publicScore',None)
  submissions.append({'filename':getattr(row,'file_name',None) or getattr(row,'fileName',None),
   'public_score_api':str(score),'status':str(getattr(row,'status',None)),
   'submission_reference':getattr(row,'ref',None),'date_api_UTC':str(getattr(row,'date',None))})
 official.update(read_success=True,allowance={k:getattr(limits,k,None) for k in ['num_today','num_total','num_allowed_now','limited_by_total']},
                 submissions=submissions,v34_submissions=[r for r in submissions if '_V34_' in (r['filename'] or '')])
 complete=[float(r['public_score_api']) for r in submissions if 'COMPLETE' in r['status'] and r['public_score_api'] not in ['None','']]
 official['best_complete_score_in_recent100']=min(complete) if complete else None
except Exception as error:
 official.update(read_success=False,error_type=type(error).__name__)
(OUT/'Kaggle_只读核验.json').write_text(json.dumps(official,ensure_ascii=False,indent=2),encoding='utf-8')
summary={'candidate_checks':checks,'model_count':len(model_checks),'official':{k:v for k,v in official.items() if k!='submissions'},'review_dir':str(OUT)}
print(json.dumps(summary,ensure_ascii=True,indent=2))
