"""Verify official LB1 feedback and freeze a newly confirmed best version."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import contextlib,hashlib,io,json,os,shutil,socket,urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=CHAT/'outputs/LB1_公开成绩_20261101';OUT.mkdir(exist_ok=True)
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
now=datetime.now(timezone(timedelta(hours=8)))
record={'checked_at':now.isoformat(timespec='seconds'),'user_reported_score':.071,
        'training_started':False,'uploaded':False,'selection_changed':False}
try:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        from kaggle import api
        api.authenticate()
        rows=api.competition_submissions('ieee-bigdata-cup-2026-ai-emulation-challenge',page_size=100)
        limits=api.competition_get_submission_limits('ieee-bigdata-cup-2026-ai-emulation-challenge')
    normalized=[]
    for row in rows or []:
        name=getattr(row,'file_name',None) or getattr(row,'fileName',None) or ''
        score=getattr(row,'public_score',None)
        if score is None:score=getattr(row,'publicScore',None)
        normalized.append({'filename':name,'reference':getattr(row,'ref',None),
            'status':str(getattr(row,'status',None)),'public_score':str(score),'date_UTC':str(getattr(row,'date',None))})
    record.update(read_success=True,submissions=normalized,
        allowance={k:getattr(limits,k,None) for k in ('num_today','num_total','num_allowed_now')})
except Exception as e:record.update(read_success=False,error_type=type(e).__name__)
receipt=OUT/('official_receipt_'+now.strftime('%H%M%S')+'.json');write(receipt,record)
delivery=read(CHAT/'outputs/LB_feedback_20261101/LB1_delivery.json')
matches=[r for r in record.get('submissions',[]) if r['filename']==Path(delivery['candidate']).name and 'COMPLETE' in r['status']]
if not matches:
    print(json.dumps({'confirmed':False,'receipt':str(receipt)},ensure_ascii=True));raise SystemExit(0)
official=matches[0];score=float(official['public_score']);assert score==.071,'Inspect unexpected official score'
assert sha(delivery['candidate'])==delivery['CSV_sha256']
source=Path(delivery['archive'])
for rel,digest in read(source/'manifest.json')['files'].items():assert sha(source/rel)==digest,rel
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';old=read(bestpath)
assert score<old['public_score'] or (score==old['public_score'] and old.get('official_submission_reference')==official['reference'])
if old.get('official_submission_reference')==official['reference']:
    print(json.dumps({'already_sealed':True,'best_archive':old['archive']},ensure_ascii=True));raise SystemExit(0)
release=PROJECT/'artifacts/releases'/('LB1_public0071_'+now.strftime('%Y%m%d_%H%M%S'))
release.mkdir(parents=True,exist_ok=False);shutil.copytree(source,release/'model')
(release/'candidates').mkdir();shutil.copy2(delivery['candidate'],release/'candidates'/Path(delivery['candidate']).name)
shutil.copy2(receipt,release/'official_receipt.json');shutil.copy2(__file__,release/'publication_source.py')
benchmark={'created_at':now.isoformat(timespec='seconds'),'public_score':score,
    'official_submission_reference':official['reference'],'filename':official['filename'],
    'CSV_sha256':delivery['CSV_sha256'],'proxy_estimate_before_submission':delivery['proxy_score_estimate'],
    'displayed_score_minus_proxy':score-delivery['proxy_score_estimate'],
    'previous_public_score':old['public_score'],'relative_public_error_reduction':1-score/old['public_score'],
    'source_model_archive':str(source),'sources':delivery['sources'],
    'remote_submission_bytes_independently_verified':False,'Kaggle_final_selection_changed':False,
    'new_training':False,'new_best_confirmed_with_official_API':True}
write(release/'benchmark.json',benchmark)
report=PROJECT/'docs/LB1_public0071_2026-11-01.md'
lines=['# LB1：公开成绩0.071，当前最佳版本','', '核实：'+record['checked_at'],'',
    '官方评分已完成：0.071，低于此前0.084，公开误差降低约15.48%。这一结果登记为当前最佳；旧版本保留。','',
    '提交前的全测试矩阵代理估计为0.071411566，实际显示为0.071，差0.000411566，落在三位小数舍入可以解释的范围内。它支持此次融合方向，但不能证明未来所有组合、负权重外推或私榜结果同样准确。','',
    '组成：67.7797756% NC1、30.8027564%林龄注意力、1.4174680% Transformer。没有重新训练或改动输入数据。','',
    '重要修正：单模型公开分数较差不代表它不能帮助融合；原来0.120的注意力预测在本组合中提供了有用的互补方向。这个结论来自组合的实际评分，不能推广为所有差模型都值得提交。','',
    '官方编号：'+str(official['reference']),'文件：'+official['filename'],
    'SHA256：'+delivery['CSV_sha256'],'当前封存：'+str(release),'',
    '本次查询剩余提交次数：'+str(record['allowance']['num_allowed_now'])+'。后续先更新反馈台账，再选择下一次有信息价值的探索，最后保留一次给校准组合。','',
    '未自动上传、提交或更改Kaggle最终选择。只读原始数据，所有旧模型与旧成绩记录保留。','']
report.write_text('\n'.join(lines),encoding='utf-8');shutil.copy2(report,release/'公开成绩记录.md')
write(release/'manifest.json',{'files':{p.relative_to(release).as_posix():sha(p) for p in release.rglob('*') if p.is_file()}})
for rel,digest in read(release/'manifest.json')['files'].items():assert sha(release/rel)==digest
new={'updated_at':record['checked_at'],'archive':str(release),'public_score':score,
    'CSV_path':str(release/'candidates'/official['filename']),'CSV_sha256':delivery['CSV_sha256'],
    'benchmark':str(release/'benchmark.json'),'official_submission_reference':official['reference'],
    'previous_public_score':old['public_score'],'previous_archive':old['archive'],
    'blend_weights':delivery['sources'],'manually_submitted':True,'official_receipt':str(release/'official_receipt.json')}
write(bestpath,new)
p=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(p)
state.update(updated_at=record['checked_at'],confirmed_best_public_score=score,LB1_actual_public_score=score,
    LB1_official_reference=official['reference'],LB1_confirmed_archive=str(release),LB1_confirmed_report=str(report),
    quota_remaining_at_receipt=record['allowance']['num_allowed_now'],quota_checked_at=record['checked_at'],
    next_manual_submission=None,next_submission_unscored=False,training_active=False,active_training=None)
write(p,state)
result={'confirmed':True,'score':score,'reference':official['reference'],'relative_error_reduction':1-score/old['public_score'],
    'remaining_submissions':record['allowance']['num_allowed_now'],'archive':str(release),'report':str(report),'receipt':str(receipt)}
write(OUT/'confirmed_publication.json',result)
print(json.dumps(result,ensure_ascii=True))
