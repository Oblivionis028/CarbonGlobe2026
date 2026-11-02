"""Record the user's score after checking official submissions; never submit."""
import contextlib
from datetime import datetime, timezone, timedelta
import io
import json
import os
from pathlib import Path
import socket
import urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT=CHAT/'outputs/V34_瓶颈复盘_20261031'
stamp=datetime.now(timezone(timedelta(hours=8)))
record={'checked_at':stamp.isoformat(timespec='seconds'),'user_reported_score':.087,
        'expected_candidate':'T1_new_AGBtree_keep_old_GRU','uploaded_by_agent':False,
        'new_training':False,'new_candidate_generated':False}
socket.setdefaulttimeout(20)
for k,v in urllib.request.getproxies().items():
 if k in ('http','https'):os.environ.setdefault(k+'_proxy',v)
try:
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
  from kaggle import api
  api.authenticate()
  rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
  limits=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
 selected=[];complete=[]
 for r in rows or []:
  name=getattr(r,'file_name',None) or getattr(r,'fileName',None)
  score=getattr(r,'public_score',None)
  if score is None:score=getattr(r,'publicScore',None)
  status=str(getattr(r,'status',None))
  if 'COMPLETE' in status and score not in (None,''):complete.append(float(score))
  if '_V34_' in (name or '') or 'F4height_keep0088AGB' in (name or ''):
   selected.append({'filename':name,'public_score_api':str(score),'status':status,
      'reference':getattr(r,'ref',None),'date_api_UTC':str(getattr(r,'date',None))})
 t1=[r for r in selected if '_T1_new_AGBtree_keep_old_GRU_' in r['filename'] and 'COMPLETE' in r['status']]
 record.update(read_success=True,submissions=selected,T1_confirmed=t1[0] if t1 else None,
   best_complete_score_in_recent100=min(complete) if complete else None,
   allowance={k:getattr(limits,k,None) for k in ['num_today','num_total','num_allowed_now']})
except Exception as error:record.update(read_success=False,error_type=type(error).__name__)
path=OUT/('T1_公开成绩_'+stamp.strftime('%Y%m%d_%H%M%S')+'.json')
path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
t1=record.get('T1_confirmed')
if t1:
 score=float(t1['public_score_api'])
 note='\n\n## T1公开评分更新\n\n核对时间：'+record['checked_at']+'。官方接口确认T1文件分数为'+str(score)+'，原0.085仍保留。\n\n'+\
 '本次验证和历史检查的改善没有延续到未来公开榜。T1不替换0.085；T2暂不推荐，文件仍保留。下一步先核对输入约定及补充针对新分支的跨时期证据，不再据这些历史小收益追加提交或同架构训练。\n\n'+\
 '本更新没有上传、自动选择Kaggle最终候选、启动训练或改变旧封存文件。\n'
 report=OUT/'瓶颈复盘与可执行下一步.md'
 with report.open('a',encoding='utf-8') as f:f.write(note)
record['receipt']=str(path)
print(json.dumps(record,ensure_ascii=True,indent=2))
