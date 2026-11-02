"""Verify the user-reported G1 score without uploading or changing selection."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import contextlib
import io
import json
import os
import socket
import urllib.request

OUT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2\outputs\突破0085_20261031')
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
record={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'user_reported_G1':.085,'uploaded_by_agent':False,'final_selection_changed':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
        limits=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
    hits=[]
    for row in rows or []:
        filename=getattr(row,'file_name',None) or getattr(row,'fileName',None) or ''
        if 'CarbonGlobe_G1_oldAGBtree_newGRU3_keep0085height' not in filename:continue
        score=getattr(row,'public_score',None)
        if score is None:score=getattr(row,'publicScore',None)
        hits.append({'filename':filename,'reference':getattr(row,'ref',None),
                     'status':str(getattr(row,'status',None)),'public_score_api':str(score),
                     'date_UTC':str(getattr(row,'date',None))})
    complete=[hit for hit in hits if 'COMPLETE' in hit['status']]
    record.update(read_success=True,G1_submissions=hits,official_G1=complete[0] if complete else None,
                  allowance={key:getattr(limits,key,None) for key in ('num_today','num_total','num_allowed_now')})
except Exception as error:record.update(read_success=False,error_type=type(error).__name__)
path=OUT/'G1_官方提交结果_20261031.json'
path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=True,indent=2))
