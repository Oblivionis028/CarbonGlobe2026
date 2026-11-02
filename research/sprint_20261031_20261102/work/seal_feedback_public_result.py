"""Official read-only feedback check and append-only local version publication."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,contextlib,hashlib,io,json,os,shutil,socket,urllib.request

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--experiment',required=True)
ap.add_argument('--expected-score',required=True,type=float);ap.add_argument('--delivery',required=True,type=Path)
a=ap.parse_args();assert a.experiment in ('LB2','LB3','LB4','LB5','LB6')
now=datetime.now(timezone(timedelta(hours=8)))
OUT=CHAT/'outputs'/(a.experiment+'_公开成绩_'+now.strftime('%Y%m%d'));OUT.mkdir(exist_ok=True)
delivery=read(a.delivery);filename=Path(delivery['candidate']).name
socket.setdefaulttimeout(20)
for key,value in urllib.request.getproxies().items():
    if key in ('http','https'):os.environ.setdefault(key+'_proxy',value)
record={'checked_at':now.isoformat(timespec='seconds'),'user_reported_score':a.expected_score,
    'uploaded':False,'training_started':False,'selection_changed':False}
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
        normalized.append({'filename':name,'reference':getattr(row,'ref',None),'status':str(getattr(row,'status',None)),
            'public_score':str(score),'date_UTC':str(getattr(row,'date',None))})
    record.update(read_success=True,submissions=normalized,
        allowance={k:getattr(limits,k,None) for k in ('num_today','num_total','num_allowed_now')})
except Exception as e:record.update(read_success=False,error_type=type(e).__name__)
receipt=OUT/('official_receipt_'+now.strftime('%H%M%S')+'.json');write(receipt,record)
matches=[r for r in record.get('submissions',[]) if r['filename']==filename and 'COMPLETE' in r['status']]
if not matches:
    print(json.dumps({'confirmed':False,'receipt':str(receipt)},ensure_ascii=True));raise SystemExit(0)
official=matches[0];score=float(official['public_score']);assert score==a.expected_score
assert sha(delivery['candidate'])==delivery['CSV_sha256']
source=Path(delivery['archive'])
for rel,digest in read(source/'manifest.json')['files'].items():assert sha(source/rel)==digest,rel
previous_confirmation=OUT/'confirmed_publication.json'
if previous_confirmation.exists():
    previous=read(previous_confirmation)
    if previous.get('reference')==official['reference'] and previous.get('score')==score:
        saved=Path(previous['archive'])
        for rel,digest in read(saved/'manifest.json')['files'].items():assert sha(saved/rel)==digest
        print(json.dumps({'already_sealed':True,'score':score,'archive':str(saved),
                          'remaining_submissions':record['allowance']['num_allowed_now']},ensure_ascii=True))
        raise SystemExit(0)
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';oldbytes=bestpath.read_bytes();old=read(bestpath)
if old.get('official_submission_reference')==official['reference']:
    print(json.dumps({'already_sealed':True,'archive':old['archive']},ensure_ascii=True));raise SystemExit(0)
is_new=score<old['public_score'];tag=f'{score:.3f}'.replace('.','')
release=PROJECT/'artifacts/releases'/(a.experiment+'_public'+tag+'_'+now.strftime('%Y%m%d_%H%M%S'))
release.mkdir(parents=True,exist_ok=False);shutil.copytree(source,release/'model')
(release/'candidates').mkdir();shutil.copy2(delivery['candidate'],release/'candidates'/filename)
shutil.copy2(receipt,release/'official_receipt.json');shutil.copy2(__file__,release/'publication_source.py')
benchmark={'created_at':record['checked_at'],'experiment':a.experiment,'public_score':score,
    'official_submission_reference':official['reference'],'filename':filename,'CSV_sha256':delivery['CSV_sha256'],
    'previous_best_public_score':old['public_score'],'relative_change_vs_previous_best':score/old['public_score']-1,
    'source_model_archive':str(source),'source_delivery_record':str(a.delivery),'new_best':is_new,
    'remote_submission_bytes_independently_verified':False,'Kaggle_final_selection_changed':False,'new_training':False}
write(release/'benchmark.json',benchmark)
report=PROJECT/'docs'/(a.experiment+'_public'+tag+'_'+now.strftime('%Y-%m-%d')+'.md')
submission_description=('本份提交为85%已评分LB3加15%已全量训练的DHT1神经网络预测。DHT1按目标年份直接预测，本次没有重新训练。原始数据、旧模型和旧成绩记录均保留。'
    if a.experiment=='LB6' and delivery.get('experiment_kind')=='DHT1' else
    '本份提交树高完全沿用已评分LB3，AGB完全沿用已评分LB4，用来区分两个目标的影响。原始数据、旧模型和旧成绩记录均保留。'
    if a.experiment=='LB5' else
    '本份提交为75%已评分LB3加25%新增全量GPU树模型。原始数据、旧模型和旧成绩记录均保留。'
    if a.experiment=='LB4' else
    '本份提交由既有预测校正融合得到。同轮新增模型的训练另见来源封存记录；未评分的新增模型没有混入这一主文件。原始数据、旧模型和旧成绩记录均保留。')
if a.experiment=='LB6' and delivery.get('experiment_kind')=='DHT1':
    estimate_description='DHT1未来预测在提交前尚未单独评分，本份受控融合未填写预测公榜成绩。后续只用实际文件与实测反馈判断这个新方向的贡献。'
elif a.experiment=='LB5':
    estimate_description='本次为按实际提交CSV复制列的对照，提交前未填写预测公榜成绩。后续用真实分数判断AGB变化，再结合LB3和LB4分离树高的影响；三位小数的舍入仍有不确定性。'
elif a.experiment=='LB4':
    estimate_description='新增模型提交前尚未评分，本份提交未填写预测公榜成绩。后续一律用实际提交CSV及实测分数。'
else:
    estimate_prefix=('LB2提交前约0.06753的代理值对应裁负前向量。' if a.experiment=='LB2' else
        '本份提交前的代理值约'+str(delivery.get('raw_proxy_estimate','未填写'))+'，对应裁负前向量。')
    estimate_description=estimate_prefix+'实际文件做了非负投影，因此不能把两者差值当作同一向量的严格预测校准。后续一律用实际提交CSV及实测分数。'
lines=['# '+a.experiment+'公开成绩记录','', '核实：'+record['checked_at'],'',
    f"官方成绩{score:.3f}；此前最佳{old['public_score']:.3f}。"+('本次已登记为新最佳。' if is_new else '原最佳继续保留。'),'',
    '相对0.084的累计公开误差下降约'+f'{(1-score/.084):.2%}'+'。成绩是公开部分的反馈，不等于私榜保证。','',
    '官方编号：'+str(official['reference']),'文件：'+filename,'SHA256：'+delivery['CSV_sha256'],
    '封存：'+str(release),'',
    submission_description,'',
    '本次查询剩余次数：'+str(record['allowance']['num_allowed_now'])+'。下一份候选应先纳入本次真实反馈，额度不足时先准备文件，恢复后由用户手动提交。','',
    estimate_description,'',
    '未上传、自动提交、更改Kaggle最终选择或修改原始数据。','']
report.write_text('\n'.join(lines),encoding='utf-8');shutil.copy2(report,release/'公开成绩记录.md')
write(release/'manifest.json',{'files':{p.relative_to(release).as_posix():sha(p) for p in release.rglob('*') if p.is_file()}})
for rel,digest in read(release/'manifest.json')['files'].items():assert sha(release/rel)==digest
assert bestpath.read_bytes()==oldbytes,'Best pointer changed concurrently; inspect before update'
if is_new:
    write(bestpath,{'updated_at':record['checked_at'],'archive':str(release),'public_score':score,
        'CSV_path':str(release/'candidates'/filename),'CSV_sha256':delivery['CSV_sha256'],
        'benchmark':str(release/'benchmark.json'),'official_submission_reference':official['reference'],
        'previous_public_score':old['public_score'],'previous_archive':old['archive'],
        'blend_specification_archive':str(source),'final_output_projection':'nonnegative',
        'manually_submitted':True,'official_receipt':str(release/'official_receipt.json')})
p=CHAT/'outputs/24小时冲刺_当前任务.json';status=read(p)
status.update(updated_at=record['checked_at'],confirmed_best_public_score=min(score,old['public_score']),
    quota_remaining_at_receipt=record['allowance']['num_allowed_now'],quota_checked_at=record['checked_at'],
    next_manual_submission=None,next_submission_unscored=False,training_active=False,active_training=None)
status['score_priority_target_reached']=min(score,old['public_score'])<status.get('score_priority_target',.051)
status[a.experiment+'_actual_public_score']=score;status[a.experiment+'_actual_score']=score
status[a.experiment+'_confirmed_archive']=str(release);status[a.experiment+'_confirmed_report']=str(report)
write(p,status)
result={'confirmed':True,'experiment':a.experiment,'score':score,'reference':official['reference'],
    'new_best':is_new,'relative_improvement_vs_previous':1-score/old['public_score'],
    'remaining_submissions':record['allowance']['num_allowed_now'],'archive':str(release),'report':str(report),'receipt':str(receipt)}
write(OUT/'confirmed_publication.json',result)
print(json.dumps(result,ensure_ascii=True))
