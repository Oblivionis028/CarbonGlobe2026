"""Read competition pages only; never upload or submit."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import contextlib
import io
import json
import os
import socket
import urllib.request

OUT=Path(__file__).resolve().parent
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
record={'checked_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'read_only':True,'uploaded':False,'messages_sent':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        pages=api.competition_list_pages('ieee-bigdata-cup-2026-ai-emulation-challenge')
    record.update(read_success=True,pages=[{'name':p.name,'content':p.content} for p in pages])
except Exception as error:
    record.update(read_success=False,error_type=type(error).__name__)
(OUT/'weighting_rules_nov1.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in record.items() if k!='pages'},ensure_ascii=True))
