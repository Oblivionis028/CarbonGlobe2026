"""Read only: verify the three scores used by the factorial comparison."""
from datetime import datetime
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
record={'checked_at':datetime.now().astimezone().isoformat(timespec='seconds'),'read_only':True,'uploaded':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
        limits=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
    selected=[]
    for row in rows or []:
        reference=getattr(row,'ref',None)
        if reference not in (57793908,57823138,57823545):continue
        selected.append({'reference':reference,'filename':getattr(row,'file_name',None) or getattr(row,'fileName',None),
                         'score':str(getattr(row,'public_score',None) or getattr(row,'publicScore',None)),
                         'status':str(getattr(row,'status',None))})
    record.update(read_success=True,submissions=selected,allowance={key:getattr(limits,key,None) for key in ('num_today','num_total','num_allowed_now')})
except Exception as error:record.update(read_success=False,error_type=type(error).__name__)
(OUT/'四角比较_官方成绩复核.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=True,indent=2))
