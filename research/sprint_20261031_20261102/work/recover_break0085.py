"""Preserve the failed Unicode-save run and restart unchanged model experiments."""
from datetime import datetime,timezone,timedelta
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pointer=CHAT/'outputs/突破0085_当前任务.json'
old_task=read(pointer);old_suite=Path(old_task['suite']);old_state=read(old_suite/'state.json')
if old_state['status']!='failed' or 'not available for writes' not in old_state.get('error',''):
    raise RuntimeError('This recovery only applies to the observed failed Unicode save')
if any((old_suite/'models').glob('*/metrics.json')):raise RuntimeError('Unexpected completed models; reuse needs separate review')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
suite=CHAT/'outputs'/('B085_AGB_full_recovery_'+stamp)
suite.mkdir(exist_ok=False);(suite/'source').mkdir();(suite/'logs').mkdir()
source=CHAT/'work/break0085_trees.py';ast.parse(source.read_text(encoding='utf-8'));shutil.copy2(source,suite/'source'/source.name)
shutil.copytree(old_suite/'source/base',suite/'source/base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
config=read(old_suite/'config.json');config.update(output=str(suite),release=str(PROJECT/'artifacts/releases'/('B085_AGB_comparisons_'+stamp)),
    recovery_of=str(old_suite),recovery_reason='First save failed in LightGBM native Windows Unicode path handling',
    recovery_change='Python UTF8 atomic serialization and model_str reload only; model/data/hyperparameters unchanged')
write(suite/'config.json',config)
write(suite/'source_sha256.json',{p.relative_to(suite/'source').as_posix():sha(p) for p in (suite/'source').rglob('*') if p.is_file()})
protocol=(old_suite/'预先登记方案.md').read_text(encoding='utf-8')
protocol+='''
## 保存故障修复记录

首轮于12:52首次断点保存时中断，未完成任何模型，没有可恢复的成功权重。新脚本漏掉了Windows中文路径的模型保存兼容检查。旧失败目录和日志保留。

本次只修复模型读写：通过model_to_string取得文本，由Python按UTF8原子保存；读取时使用model_str。新增真实中文目录内的轮中断点、最终保存和重载逐值一致检查。训练数据、模型、种子、1500轮上限、早停、候选及门槛保持不变。首个模型从头重跑，不宣称从534轮恢复。
'''
(suite/'预先登记方案.md').write_text(protocol,encoding='utf-8')
project_source=PROJECT/'scripts'/('b085_agb_recovery_'+stamp);shutil.copytree(suite/'source',project_source)
cfg_path=PROJECT/'configs'/('b085_agb_recovery_'+stamp+'.json');write(cfg_path,config)
(PROJECT/'docs'/('b085_agb_recovery_'+stamp+'.md')).write_text(protocol,encoding='utf-8')
record={**old_task,'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
    'suite':str(suite),'status':'launching_recovery','config':str(cfg_path),'recovery_of':str(old_suite),
    'progress_md':str(suite/'训练进度.md')}
for key in ('native_pid','launcher_pid','finished_at','iteration','job','elapsed_seconds','last_update','phase','completed_jobs','validation_AGB_objective_mse'):
    record.pop(key,None)
write(old_suite/'recovery_launch.json',{'recovery_suite':str(suite),'reason':config['recovery_reason']})
write(pointer,record);write(suite/'launch_record.json',record)
env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
    OMP_NUM_THREADS='4',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
with (suite/'logs/stdout.log').open('a',encoding='utf-8') as out,(suite/'logs/stderr.log').open('a',encoding='utf-8') as err:
    child=subprocess.Popen([str(PROJECT/'.venv/Scripts/python.exe'),'-B',str(suite/'source/break0085_trees.py'),str(suite)],
        cwd=PROJECT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
record.update(status='recovery_launched',launcher_pid=child.pid);write(pointer,record);write(suite/'launch_record.json',record)
print(json.dumps(record,ensure_ascii=True,indent=2))
