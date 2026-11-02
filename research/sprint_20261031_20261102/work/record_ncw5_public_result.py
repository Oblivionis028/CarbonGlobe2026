"""Read official NCW5 feedback, record a tie; never submit or train."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import contextlib
import hashlib
import io
import json
import os
import socket
import urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=CHAT/'outputs/NCW5_公开成绩_20261101';OUT.mkdir(exist_ok=True)
now=datetime.now(timezone(timedelta(hours=8)))
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
record={'checked_at':now.isoformat(timespec='seconds'),'user_screenshot_score':.084,
        'training_started':False,'uploaded':False,'Kaggle_selection_changed':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
        allowance=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
    matches=[]
    for row in rows or []:
        name=getattr(row,'file_name',None) or getattr(row,'fileName',None) or ''
        if not name.startswith(('CarbonGlobe_NCW5_AGB_noCO2_seed26_','CarbonGlobe_NC1_AGB_noCO2_seed26_')):continue
        score=getattr(row,'public_score',None)
        if score is None:score=getattr(row,'publicScore',None)
        matches.append({'filename':name,'reference':getattr(row,'ref',None),
            'status':str(getattr(row,'status',None)),'public_score':str(score),'date_UTC':str(getattr(row,'date',None))})
    complete=[m for m in matches if m['filename'].startswith('CarbonGlobe_NCW5_') and 'COMPLETE' in m['status']]
    record.update(read_success=True,matches=matches,NCW5=complete[0] if complete else None,
        allowance={k:getattr(allowance,k,None) for k in ('num_today','num_total','num_allowed_now')})
except Exception as error:
    record.update(read_success=False,error_type=type(error).__name__)
receipt=OUT/('receipt_'+now.strftime('%H%M%S')+'.json');write(receipt,record)
if not record.get('read_success') or not record.get('NCW5'):
    print(json.dumps({'receipt':str(receipt),'official_NCW5_confirmed':False},ensure_ascii=True));raise SystemExit(0)
official=record['NCW5'];published=read(CHAT/'outputs/NCW5_full_20261101_101951/publication.json')
assert official['filename']==Path(published['candidate']).name
assert sha(published['candidate'])==published['sha256']
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=bestpath.read_bytes();best=read(bestpath)
score=float(official['public_score'])
assert score==.084 and best['public_score']==.084, 'Unexpected new score; inspect before logging tie'
write(OUT/'confirmed_result.json',{'official':official,'receipt':str(receipt),'local_csv_sha256':published['sha256'],
    'remote_file_bytes_independently_verified':False,'same_reported_public_score_as_NC1':True,
    'NC1_kept_as_reference':True,'training_started':False})
statuspath=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(statuspath)
state.update(updated_at=now.isoformat(timespec='seconds'),NCW5_public_score=score,
    NCW5_official_reference=official['reference'],NCW5_score_receipt=str(receipt),
    NCW5_public_verdict='same_reported_score_as_NC1_no_confirmed_improvement',
    next_manual_submission=None,next_submission_unscored=False,
    quota_remaining_at_receipt=record['allowance']['num_allowed_now'],quota_checked_at=record['checked_at'],
    active_training=None,training_active=False,new_training_deferred_by_user=True)
write(statuspath,state)
report=PROJECT/'docs/NCW5_public0084_2026-11-01.md'
report.write_text('\n'.join(['# NCW5公开评分记录','',
    '核实时间：'+record['checked_at'],'',
    'NCW5已完成评分，公开成绩0.084；与NC1显示分数相同。保留NC1为当前比较基准，NCW5作为已评分对照。未更改Kaggle最终选择。','',
    '它检验的是固定站点权重调整。历史整体MSE改善没有带来可见公开改善，目前不继续扩大站点权重或优先提交相似种子版本。相同显示分数不代表逐行预测相同，也无法判断显示精度以下的差异。','',
    '不能由此断言加权在所有模型上都无效，也不能据此确认当前瓶颈原因。新年度状态模型检验的是另一项假设，尚未训练。','',
    '官方提交编号：'+str(official['reference']),'文件：'+published['candidate'],
    'SHA256：'+published['sha256'],'',
    '剩余次数：'+str(record['allowance']['num_allowed_now'])+'（仅截至本次查询）。','',
    '用户选择保留游戏，暂不启动新训练。当前仅记录结果；没有运行GPU、训练或提交动作。',
    '已评分模型沿用原封存：'+published['archive'],'',
    '官方只读回执：'+str(receipt), '']),encoding='utf-8')
assert before==bestpath.read_bytes()
print(json.dumps({'official_NCW5_confirmed':True,'score':score,'reference':official['reference'],
    'remaining_submissions':record['allowance']['num_allowed_now'],'current_baseline':.084,
    'report':str(report),'training_started':False,'best_pointer_unchanged':True},ensure_ascii=True))
