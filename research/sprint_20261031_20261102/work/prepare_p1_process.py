"""Register a paper-inspired full-site diagnostic and launch the bounded experiment."""
from __future__ import annotations
import ast
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
archive=Path(pointer['archive'])
prior=json.loads((archive/'config.json').read_text(encoding='utf-8'))
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
suite=CHAT/'outputs'/('P1_生态状态跨时期_'+stamp);suite.mkdir(exist_ok=False)
src=suite/'source';src.mkdir()
project_src=PROJECT/'scripts/p1_state_process';project_src.mkdir(exist_ok=True)
for p in (CHAT/'work/p1_state_process').glob('*.py'):
 ast.parse(p.read_text(encoding='utf-8'));shutil.copy2(p,src/p.name)
 if (project_src/p.name).exists():raise RuntimeError('P1 code exists; preserve prior source')
 shutil.copy2(p,project_src/p.name)
cfg={**prior,'base_source':str(archive/'source'),'output':str(suite),'seed':20261031,
 'batch_sites':64,'epochs':40,'patience':8,'learning_rate':.0003,
 'stats_path':str(PROJECT/'artifacts/releases/20261027_005556_v2_closeout_full_archive/models/early20_seed20261026/normalization.npz'),
 'stats_protocol':str(PROJECT/'artifacts/releases/20261027_005556_v2_closeout_full_archive/normalization/protocol.json'),
 'reference_gru':str(PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive/gru_early20_seed20261026'),
 'training_period':[0,20],'validation_checkpoint_period':[0,20],'late_evaluation_period':[20,40],
 'all_training_sites':52814,'all_initial_ages':15,'full_trajectories_each_epoch':792210,
 'automatic_submission':False,'automatic_followup_training':False,
 'architecture':'monthlyGRU64 -> climateHistoryGRU128 -> explicit4state autoregression; no attention',
 'new_paired_arms':'same initialization/parameters/order; remaining-state head receives predicted next height or a zero slot',
 'loss':'0.5mean_annual_H_AGB_MSE +0.5endpoint_H_AGB_MSE +0.1mean_annual_standardized_soil_LAI_MSE',
 'future_resource_gate':'late_holdout total >=10pct better oldGRU and >=5pct better pairedcontrol; each target no more2pct worse oldGRU',
 'paper_inspired_adaptation_not_official_replication':True,'user_request':'读相关论文，试其他途径，争取公开榜低于0.05；不承诺能达到或涌现时间'}
write(suite/'config.json',cfg)
write(suite/'source_sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')})
cfg_path=PROJECT/'configs/p1_process_early20_20261031.json'
if cfg_path.exists():raise RuntimeError('P1 config exists')
write(cfg_path,cfg)
(suite/'预先登记方案.md').write_text('''# P1生态状态转移：全站点跨时期对照

这是受论文启发的改编实验，不是论文官方复现，不是新的40年提交模型。

全部52,814训练站点、15林龄参与，每个完整轮次792,210条20年轨迹。为隔离时期，参数、统计及最佳轮次仅使用前20年训练和前20年验证。后20年仅在训练结束后评价，预测起点只给一次真实生态状态，林龄同步加20。

两组参数、初始权重、样本顺序、40轮上限和早停8轮相同。每年输入真实的12个月、136通道气候，学习树高、AGB、土壤碳和LAI的状态变化，并把预测状态送入下一年。两组唯一区别：其他状态的输出头是否接收本模型预测的下一年树高。没有注意力层，不给真实未来树高或动作。

后20年不是新盲测：这些历史数据在项目中已被查看。它们本轮不参与拟合或轮次选择，只用于诊断和未来资源安排。旧GRU是独立参考，预算与结构不同；两组新模型才是控制条件一致的对照。

资源门槛事先固定：关联组后期总误差相对旧GRU降低至少10%，相对同结构独立输出组降低至少5%；树高、AGB各自相对旧GRU不恶化超过2%。通过也不代表公开榜会低于0.05；不通过则不启动40年版本。

不声称强制碳守恒，不强制逐年增长；四变量反馈是结构假设。负输出仅在评价H/AGB时按既有规则处理，其原始比例另报。

不读取K包隐藏标签、不生成提交文件、不自动提交、不修改原始数据和旧模型。断点每120秒保存，结束或异常本机提醒。
''',encoding='utf-8')
logs=suite/'logs';logs.mkdir();(suite/'runtime_cache').mkdir()
env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
 OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_CACHE_PATH=str(suite/'runtime_cache'))
py=PROJECT/'.venv/Scripts/python.exe'
with (logs/'stdout.log').open('a',encoding='utf-8') as out,(logs/'stderr.log').open('a',encoding='utf-8') as err:
 proc=subprocess.Popen([str(py),'-B',str(src/'process_experiment.py'),str(suite)],cwd=PROJECT,env=env,
  stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
record={'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
 'suite':str(suite),'launcher_pid':proc.pid,'status':'launched_checks_before_training',
 'full_train_sites':52814,'ages':15,'train_years':20,'paired_models':2,
 'uses_attention':False,'config':str(cfg_path),'runtime_state':str(suite/'state.json'),
 'progress':str(suite/'worker_progress.json'),'report_when_complete':str(suite/'实验报告.md'),
 'automatic_submission':False,'automatic_full40_followup':False}
write(CHAT/'outputs/P1_当前任务.json',record);write(suite/'launch_record.json',record)
print(json.dumps(record,ensure_ascii=True,indent=2))
