"""Read official NC1 results and today's remaining allowance, never submit."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import contextlib
import io
import json
import os
import socket
import urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT=CHAT/'outputs/NC1_公开成绩_20261101';OUT.mkdir(exist_ok=True)
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
record={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'user_reported_score':.084,'uploaded':False,'selection_changed':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
        allowance=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
    recent=[];hits=[]
    for r in rows or []:
        name=getattr(r,'file_name',None) or getattr(r,'fileName',None) or ''
        score=getattr(r,'public_score',None)
        if score is None:score=getattr(r,'publicScore',None)
        item={'filename':name,'reference':getattr(r,'ref',None),'status':str(getattr(r,'status',None)),
              'public_score':str(score),'date_UTC':str(getattr(r,'date',None))}
        if len(recent)<8:recent.append(item)
        if 'CarbonGlobe_NC1_AGB_noCO2_seed26_keep0085height' in name:hits.append(item)
    completed=[r for r in hits if 'COMPLETE' in r['status']]
    record.update(read_success=True,NC1=completed[0] if completed else None,NC1_matches=hits,
                  recent=recent,allowance={k:getattr(allowance,k,None) for k in ('num_today','num_total','num_allowed_now')})
except Exception as error:record.update(read_success=False,error_type=type(error).__name__)
(OUT/'official_receipt.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=True,indent=2))
