"""Freeze NCW5 and deliver its one checked exploratory CSV, without submission."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,shutil
CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
run=Path(read(CHAT/'outputs/NCW5_当前任务.json')['output'])
r=read(run/'results.json');assert r['status']=='complete'
now=datetime.now(timezone(timedelta(hours=8)));stamp=now.strftime('%Y%m%d_%H%M%S')
sha=lambda p:hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
before=(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
for rel,digest in read(run/'manifest.json')['files'].items():assert sha(run/rel)==digest,rel
src=Path(r['candidate']['file']);assert sha(src)==r['candidate']['sha256']
release=PROJECT/'artifacts/releases'/('NCW5_site_weight_full_'+stamp)
shutil.copytree(run,release)
for rel,digest in read(run/'manifest.json')['files'].items():assert sha(release/rel)==digest,rel
dest=PROJECT/'artifacts/submissions/20261101_NCW5'/src.name;dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists():assert sha(dest)==sha(src)
else:shutil.copy2(src,dest)
report=PROJECT/'docs/NCW5_2026-11-01.md'
text=['# NCW5：下一次固定探索提交','',
      '记录：'+now.isoformat(timespec='seconds')+'。当前最好官方成绩仍为NC1的0.084。NCW5尚无公开分数。','',
      '全部52,814训练站点、15林龄和40年输入保留。唯一改变是更重视静态来源对应测试集的5,844个训练站点：权重比固定5:1，再归一到平均1。没有拿历史终点替代未来答案。','',
      '| 历史集合 | NCW5总MSE | NC1总MSE | 相对变化 |','|---|---:|---:|---:|']
for split,g in r['comparisons'].items():
    a=g['all'];text.append(f"| {split} | {a['weighted_model']['total_mse']:.8f} | {a['strict_NC1_public0084']['total_mse']:.8f} | {a['relative_total_change_vs_NC1']:.2%} |")
text+=['','两个整体历史集合较NC1略好，但固定测试来源子组在验证中略好、历史检查中较差。它仍是一次需要官方评分确认的探索，不是已证实提分。','',
       '建议先用这一份检验站点权重的实际效果，随后根据分数决定是否继续此方向。不要同时提交全部近似文件；原0.084文件继续保留。','',
       '提交文件：'+str(dest),'','SHA256：'+sha(dest),'',
       '已核对185,130行、样例顺序、树高与NC1逐值一致、有限非负、一次缩放和CSV重读一致。没有自动上传或提交，也没有更改当前最好版本或Kaggle最终选择。','',
       '完整权重、预测、训练日志、协议封存：'+str(release),'',
       '## 完整实验记录','',(run/'实验报告.md').read_text(encoding='utf-8')]
report.write_text('\n'.join(text),encoding='utf-8')
record={'published_at':now.isoformat(timespec='seconds'),'candidate':str(dest),'sha256':sha(dest),'report':str(report),
        'archive':str(release),'official_score':None,'current_best_public_score':.084,'automatic_submission':False}
(run/'publication.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
p=CHAT/'outputs/24小时冲刺_当前任务.json';s=read(p);s.update(NCW5_candidate=str(dest),NCW5_archive=str(release),NCW5_report=str(report),
    NCW5_complete=True,training_active=False,GRU_pair_finetune_preparing=True);p.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
assert before==(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
print(json.dumps(record,ensure_ascii=True))
