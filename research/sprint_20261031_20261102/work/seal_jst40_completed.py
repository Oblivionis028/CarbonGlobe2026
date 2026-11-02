"""Seal completed full-data annual/40-year models and fixed diagnostic results."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,shutil
import numpy as np
import torch

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
RUN=CHAT/'outputs/JST40_full_20261101_120254'
DIAG=CHAT/'outputs/JST40_final_CPU_diagnostics_20261101_120254'
OLD_DIAG=CHAT/'outputs/JST1_fixed_branch_numeric_v2_20261101'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verified(root):
    for rel,digest in read(root/'manifest.json')['files'].items():assert sha(root/rel)==digest,rel
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=bestpath.read_bytes()
for root in (RUN,DIAG,OLD_DIAG):verified(root)
result=read(RUN/'results.json');progress=read(RUN/'progress.json');history=read(RUN/'history.json')
assert result['status']==progress['stage']=='complete' and result['epochs_completed']==5
assert [h['epoch'] for h in history]==[1,2,3,4,5]
for h in history:
    assert (h['sites'],h['age_trajectories'],h['joint_transitions'],h['age_transitions'])==(52814,792210,2112560,31688400)
selected=min(history,key=lambda h:h['validation_0_to_40']['total_mse'])['epoch']
checkpoint=torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)
assert checkpoint['epoch']==result['selected_epoch']==selected
assert sha(RUN/'source.py')=='addf5fdc2bd80b2aa8eb8fea4a2c46ddff1e83ab159176dd42ae6adeca0d181c'
assert read(RUN/'GPU_engineering_checks.json')['batch_sites']==512
parent=read(CHAT/'outputs/JST1_full_completion_verification.json')
assert sha(Path(parent['archive'])/'training/best.pt')==result['parent']['warmstart_best_pt_sha256']
diag=read(DIAG/'results.json');assert diag['selected_common_epoch']==selected
for split in ('val','holdout'):
    pure=diag['splits'][split]['models']['JST40_pure'];original=result['comparisons'][split]['JST40_0to40']
    for key in ('height_mse','AGB_mse','total_mse'):assert abs(pure[key]-original[key])<1e-12
now=datetime.now(timezone(timedelta(hours=8)))
archive=PROJECT/'artifacts/releases'/('JST40_closed_loop_full_'+now.strftime('%Y%m%d_%H%M%S'))
archive.mkdir(parents=True,exist_ok=False)
for source,name in ((RUN,'training'),(DIAG,'final_branch_diagnostics'),(OLD_DIAG,'JST1_branch_diagnostics')):
    shutil.copytree(source,archive/name)
shutil.copy2(__file__,archive/'publication_source.py')
shutil.copy2(CHAT/'outputs/JST40_training_launch_20261101_1203.log',archive/'training_console.log')
write(archive/'parent_release_reference.json',parent)
write(archive/'public_baseline_snapshot.json',read(bestpath))
total_minutes=(read(Path(parent['run'])/'results.json')['elapsed_seconds']+result['elapsed_seconds'])/60.
lines=['# 年度生态状态模型：两阶段全量训练结论','', '记录：'+now.isoformat(timespec='seconds'),'','## 结论','',
    '两阶段完整训练和核验已结束。所有训练轮次均保留52,814个站点、15种林龄和40年数据。第一阶段9轮、第二阶段5轮，总计14轮，实际训练及其内置验证用时约'+f'{total_minutes:.2f}'+'分钟。第二阶段在12:06:50结束。', '',
    '这条路线目前没有超过NC1，单独使用树高或AGB分支也未出现历史优势。因此不生成相应Kaggle候选，不消耗剩余提交次数。当前公开最好仍为0.084。', '',
    '## 实际完成的工作','',
    '第一阶段联合预测15林龄×7项生态状态，以完整单年及五年窗口学习年度变化；第二阶段从第一阶段统一选定的第8轮权重出发，完整连续预测40年，只在起点读取真实状态。后续每年均使用自己的7项预测。', '',
    '第二阶段固定5轮，损失包含40年终点H/AGB、全年H/AGB和其他状态。按338站点验证总误差共同选中第'+str(selected)+'轮，未按目标另挑轮次或搜索融合权重。', '',
    '## 历史结果','',
    '下表是历史MSE，越小越好；不是排行榜分数。所有方法使用相同站点、顺序、尺度和真值。', '',
    '| 模型 | 验证集338站 | 历史检查1,000站 |','|---|---:|---:|']
for name,key in (('当前NC1基准','NC1_0to40'),('第一阶段JST1','JST1_0to40'),('完整40年JST40','JST40_0to40')):
    a=result['comparisons']['val'][key]['total_mse'];b=result['comparisons']['holdout'][key]['total_mse']
    lines.append(f'| {name} | {a:.8f} | {b:.8f} |')
lines+=['','## 固定分支检查','','只采用既定的50%树模型＋50%新模型，不另选权重。','',
    '| 方案 | 验证总MSE | 历史检查总MSE |','|---|---:|---:|']
for name,label in (('J1_AGB_only','仅替换AGB'),('J2_H_only','仅替换树高'),('J3_both','同时替换')):
    a=diag['splits']['val']['models'][name]['total_mse'];b=diag['splits']['holdout']['models'][name]['total_mse']
    lines.append(f'| {label} | {a:.8f} | {b:.8f} |')
lines+=['','## 能确定与不能确定的事','',
    '追加完整40年训练后误差下降，但仍不足以超过基准。第一阶段的误差随连续预测年数增大；短期窗口的效果不足以代表40年结果。由于同时增加了训练轮次，本实验不能把全部改善唯一归因于损失改变。', '',
    '目前不能认定这是排行榜瓶颈的唯一原因，也不能据此宣称所有年度状态模型都无效。两个阶段仍是同一固定容量的模型；尚未验证不同容量或进一步训练的收益。下一步应依据新的输入处理证据决定方向，而非直接扩大模型。', '',
    '## 完整性与保存','',
    '已核对完整训练计数、冻结代码、父权重、只读数据保护记录、全部预测与各固定融合公式。最终指标按原Y40和同一尺度独立重算，差异小于1e-12。核验使用保存的CUDA输出，没有宣称CPU重放能逐值复制CUDA推理。', '',
    'CPU与实际512站、40步GPU前向反向检查均通过；GPU工程批次峰值约550MiB，这不是全程显存峰值统计。原始数组只读映射，没有复制原始大数据到封存目录。', '',
    '保存了选定权重、最后轮次、优化器、随机状态、协议、逐轮日志和分支预测。快照没有自动续训接口。', '',
    '封存：'+str(archive),'第一阶段封存：'+parent['archive'],'',
    '没有移动、删除或修改原始数据，没有上传或正式提交，没有改变当前公开最佳模型或Kaggle最终选择。','']
report=PROJECT/'docs/JST_full_training_2026-11-01.md';report.write_text('\n'.join(lines),encoding='utf-8')
shutil.copy2(report,archive/'两阶段完整训练报告.md')
write(archive/'manifest.json',{'created_at':now.isoformat(timespec='seconds'),'contains_original_raw_arrays':False,
    'files':{p.relative_to(archive).as_posix():sha(p) for p in archive.rglob('*') if p.is_file()}})
verified(archive)
assert before==bestpath.read_bytes()
record={'finished_at':now.isoformat(timespec='seconds'),'archive':str(archive),'report':str(report),
    'complete_epochs_total':14,'total_training_minutes':total_minutes,'selected_JST40_epoch':selected,
    'current_public_best':.084,'new_submission_generated':False,'best_pointer_unchanged':True}
write(CHAT/'outputs/JST40_completed_delivery.json',record)
p=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(p)
state.update(updated_at=record['finished_at'],training_active=False,active_training=None,
    JST40_status='complete5epochs_all_fixed_branches_worse_no_candidate',JST40_archive=str(archive),JST40_report=str(report),
    active_readonly_research='official test-input normalization provenance')
write(p,state)
print(json.dumps(record,ensure_ascii=True))
