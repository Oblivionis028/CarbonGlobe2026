"""Launch the checked, immutable seven-model queue without a console window."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
suite=Path(pointer['suite'])
sys.path.insert(0,str(suite/'source'))
from v34_common import read_json,write_json,sha256,check_preservation,now
cfg=read_json(suite/'config.json')
checks=read_json(suite/'preflight_checks.json')
if checks['config_sha256']!=sha256(suite/'config.json') or checks['source_sha256']!=sha256(suite/'source_sha256.json'):
 raise RuntimeError('The preflight does not cover the current config/source')
check_preservation(cfg,suite)
if (suite/'supervisor.lock').exists():raise RuntimeError('Queue lock exists; inspect before another launch')
logs=suite/'logs';logs.mkdir(exist_ok=True)
env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
    PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
py=Path(cfg['project'])/'.venv/Scripts/python.exe'
with (logs/'supervisor.stdout.log').open('a',encoding='utf-8') as out,(logs/'supervisor.stderr.log').open('a',encoding='utf-8') as err:
 p=subprocess.Popen([str(py),'-B',str(suite/'source/v34_queue.py'),str(suite)],
    cwd=cfg['project'],env=env,stdout=out,stderr=err,
    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
record={'launched_at':now(),'supervisor_pid':p.pid,'suite':str(suite),'preflight_passed':True,
    'main_training_tasks':7,'all_52814_sites_15ages_40years':True,'automatic_submission':False,
    'automatic_ablation':False,'data_and_old_models_preserved':True}
write_json(suite/'launch_record.json',record)
doc=Path(cfg['project'])/'docs/v34_full_training_launch_2026-10-31.md'
doc.write_text('# V3.4完整双路线启动记录\n\n'+
 '启动时间：'+record['launched_at']+'。\n\n'+
 '数据与0.085对照核验、时间因果顺序、输入不依赖未来标签、断点继续更新和真实批量检查通过。\n\n'+
 '七个全量任务：3个AGB参考残差LightGBM、3个AGB专用月度—年度GRU、1个包含月度、年度和林龄关联的完整注意力模型。\n\n'+
 '每个模型保留52,814训练站点和15林龄，神经网络每个完整轮次792,210条完整40年轨迹。'+
 '共享气候编码不减少数据。运行中每120秒保存神经网络断点。\n\n'+
 '本次只执行两条完整路线及候选检查、封存，不追加消融或自动提交，不改原始数据和旧封存版本。\n\n'+
 '运行目录：`'+str(suite)+'`。\n\n'+
 '动态进度：`'+str(suite/'训练进度.md')+'`。\n\n'+
 '新模型分数尚未知；完成后报告实际指标。\n',encoding='utf-8')
print(json.dumps(record,ensure_ascii=True,indent=2))
