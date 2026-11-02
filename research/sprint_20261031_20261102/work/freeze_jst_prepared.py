"""Freeze CPU-checked JST1 preparation; training remains deferred by user."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,shutil

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
WORK=CHAT/'work';REVIEW=WORK/'independent_recovery_plan/JST1_reviewed_ready.json'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
r=read(REVIEW);source=Path(r['reviewed_source']);checks=Path(r['cpu_preflight_output'])
assert sha(source)==r['source_sha256']
assert not r['GPU_used'] and not r['training_started'] and not r['automatic_resume_interface']
progress=read(checks/'progress.json');assert progress['stage']=='CPU_preflight_passed' and not progress['GPU_used']
for rel,digest in read(checks/'manifest.json')['files'].items():assert sha(checks/rel)==digest
assert sha(checks/'source.py')==r['source_sha256']
best_before=(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
canonical=WORK/'joint_state_transition.py'
assert sha(canonical)==r['original_source_sha256'], 'Unexpected working edit; preserve and inspect first'
shutil.copy2(canonical,WORK/'joint_state_transition_initial_pre_review.py')
shutil.copy2(source,canonical);assert sha(canonical)==r['source_sha256']
now=datetime.now(timezone(timedelta(hours=8)))
prepared=PROJECT/'artifacts/prepared'/('JST1_joint_annual_CPUchecked_'+now.strftime('%Y%m%d_%H%M%S'))
prepared.mkdir(parents=True,exist_ok=False)
shutil.copy2(canonical,prepared/'joint_state_transition.py')
shutil.copy2(REVIEW,prepared/'review_receipt.json')
shutil.copytree(checks,prepared/'CPU_checks')
shutil.copy2(WORK/'jst_gpu_checks.py',prepared/'GPU_engineering_source_NOT_EXECUTED.py')
text=['# JST1 年度生态状态模型：训练前准备版本','',
    '此目录保存代码和CPU检查证据。没有训练好的模型，没有新排行榜成绩。用户选择保留游戏，正式训练与GPU工程检查均暂缓。', '',
    '## 固定方案','',
    '- 全部52,814训练站点、15林龄、40年；338站点验证、1,000站点历史检查继续保留。',
    '- 每年输入：15林龄的7项当前状态、实际林龄、12个月的全部136项环境变量。所有大型原始数组只读映射，按块读取。',
    '- 前4项结构/存量预测变化量，后3项通量直接预测下一年；只要求树高和AGB非负。',
    '- 固定3轮完整单步训练，再6轮完整五步连续预测；重叠窗口平衡年度权重。',
    '- 选权重看新站点的完整40步终点；完整报告中途误差和7项状态漂移。',
    '- 后20年起点检查属于已见日历年份上的新站点诊断，不是未来时间盲测。', '',
    '## 已通过的检查','',
    '只读与哈希、站点/年份/变量对应、一次缩放、真实林龄推进、五步权重、CPU安全快照读取与随机状态还原、异常梯度/辅助状态阻断。CPU_checks/CPU安全快照检查.pt仅为随机初始化的工程测试，不是训练权重。', '',
    '## 启动前仍须完成','',
    '待用户再次要求启动后，重新检查资源，再运行实际GPU小批工程检查。只有检查通过才执行固定全量训练。45分钟是训练预算上限，不是完成时间承诺；若耗尽则保存进度并明确标记未完成。', '',
    '本版本保存权重、优化器、随机状态与进度快照，但没有自动续训接口。CPU快照检查不能替代GPU优化器恢复检验，也不能证明学习后的40步预测稳定。', '',
    '仅当历史检查达到已登记门槛，才考虑后续未来推理。当前worker没有未来CSV生成或Kaggle提交功能。', '',
    '工作文件：'+str(canonical),'SHA256：'+r['source_sha256'], '',
    '原始数据未修改、移动或删除；本目录不复制原始数组。', '']
(prepared/'README.md').write_text('\n'.join(text),encoding='utf-8')
write(prepared/'manifest.json',{'created_at':now.isoformat(timespec='seconds'),
    'state':'CPU_checked_preparation_only_not_trained','training_authorization_currently_deferred':True,
    'files':{p.relative_to(prepared).as_posix():sha(p) for p in prepared.rglob('*') if p.is_file()}})
for rel,digest in read(prepared/'manifest.json')['files'].items():assert sha(prepared/rel)==digest
p=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(p)
state.update(updated_at=now.isoformat(timespec='seconds'),JST1_status='CPU_checked_prepared_GPU_and_training_deferred_by_user',
    JST1_prepared_archive=str(prepared),JST1_canonical_worker=str(canonical),JST1_source_sha256=r['source_sha256'],
    JST1_progress_pointer=str(CHAT/'outputs/JST1_reviewed_当前任务.json'),training_active=False,
    active_training=None,new_training_deferred_by_user=True)
write(p,state)
report=PROJECT/'docs/Nov1_readonly_checks_2026-11-01.md'
with report.open('a',encoding='utf-8') as stream:
    stream.write('\n\n## 最终准备版本\n\n代码复核和CPU安全检查已完成。准备版本：'+str(prepared)+
        '\n\nGPU工程检查和正式训练均未执行。未训练出新模型，也未生成新提交文件。\n')
assert best_before==(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
record={'prepared_archive':str(prepared),'source_sha256':r['source_sha256'],
        'training_started':False,'GPU_used':False,'report':str(report),'best_pointer_unchanged':True}
write(CHAT/'outputs/JST1_prepared_delivery.json',record)
print(json.dumps(record,ensure_ascii=True))
