"""Freeze and launch the new, user-authorized full forty-year comparisons."""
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
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pointer=CHAT/'outputs/突破0085_当前任务.json'
if pointer.exists():raise RuntimeError('Inspect existing task; do not duplicate the training queue')
p2=CHAT/'outputs/P2_年度条件生成_20261031_114535'
prior=read(p2/'config.json')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
suite=CHAT/'outputs'/('B085_AGB全量对照_'+stamp)
suite.mkdir(exist_ok=False);(suite/'source').mkdir();(suite/'logs').mkdir()
code=CHAT/'work/break0085_trees.py';ast.parse(code.read_text(encoding='utf-8'));shutil.copy2(code,suite/'source'/code.name)
shutil.copytree(p2/'source/base',suite/'source/base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
config={key:prior[key] for key in ('project','data_dir','test_dir','artifact_dir','cache','derived_suite','derived',
                                  'best_archive','best_csv','old_full_archive','seeds')}
old_params=read(Path(prior['old_full_archive'])/'lgb_seed20261026/metrics.json')['params']
config.update(output=str(suite),task_pointer=str(pointer),release=str(PROJECT/'artifacts/releases'/('B085_AGB_comparisons_'+stamp)),
              seed=20261026,threads=4,rounds=1500,patience=100,tree_params=old_params,
              automatic_submission=False,all_training_sites=52814,all_ages=15,all_rows=792210,years=40,
              candidate_gate='both historical sets totalMSE at least5pct lower; each target no more2pct worse; choose by338validation only',
              no_public_score_weight_search=True,initial_inverse_officially_confirmed=False,
              original_input_values_preserved=True,user_request='继续，直到找出问题所在，我们今天要攻克0.085的瓶颈')
write(suite/'config.json',config)
write(suite/'source_sha256.json',{p.relative_to(suite/'source').as_posix():digest(p) for p in (suite/'source').rglob('*') if p.is_file()})
protocol='''# B085：直接预测终点与环境特征的全站点对照

用户授权继续定位0.085瓶颈并争取今天突破。目标不构成提分承诺，不自动上传或提交。

## 已完成的依据

0.085并未表现出P2同样的高生物量失败：最高10%非零AGB样本在1,000站点只贡献约18.1% AGB误差，不是P2的64.3%。原GRU的AGB历史误差0.005869，原树三成员平均0.013802，当前固定融合0.008000；不能据此断言未来树分支也差，因为公开榜已经证明两类模型有互补性。

测试初态与CG历史状态并非完全相同。2,000拟合/3,994检查站点的7变量、41年、月度核查没有找到精确的统一线性变换，也没有足够依据更改变量顺序。年0各月是相同初始化，不构成月份选错。当前经验R2还原继续固定，不把拟合关系当官方公式。

## 四个完整40年AGB对照

| 版本 | 输入 | 学习目标 | 对照目的 |
|---|---|---|---|
| T1 | 原446项 | 直接预测归一化AGB终点 | 与原446项增量模型比较，仅改变目标表达 |
| T2 | 56项精简输入 | 预测终点减初态 | 与原模型比较环境表达，再与T3比较目标 |
| T3 | 同样56项 | 直接预测终点 | 检查较少环境特征是否有帮助 |
| T4 | 38项初态与林龄 | 直接预测终点 | 无环境的参考对照，不宣称能够响应未来气候 |

56项=自身7初态+林龄+15林龄H/AGB共30项，以及气温、降水、湿度、太阳辐射、风和CO2各自的均值、变化、季节统计18项。它们来自既有完整40年136通道缓存；组内统计的汇总定义固定，不事后挑选输入。原有深层土壤和土壤参数没有放入精简组；这是一种特征表达选择，不是把真实土壤数值改回历史。

四个版本全部使用52,814训练站点、15林龄、792,210行完整40年终点。338验证与1,000历史检查站点不参与拟合。大数组只读映射，LightGBM分批读取。没有小规模选参；代码检查可用少量数据。

参数与封存原树一致：种子20261026、63叶、最小叶50、学习率0.05、max_bin127、bagging0.9、L2为1、4线程；1500轮上限，338验证100轮早停。保持原始目标空间验证MSE早停规则，避免同时改变早停准则。原种子26的AGB模型必须先用新特征构造原样复现。

## 固定候选与门槛

每个对照只替换AGB树成员均值，仍按50%新树+50%原三个GRU平均。0.085树高逐行保持不变。新单种子与旧三树均值的差别在报告中明示，不把它视为严格唯一差异的性能归因；目标表达的结构对照另看同种子原模型。

仅按338验证总MSE选择四者中的第一名，再检查该第一名是否在两个集合总MSE各改善至少5%，且每个目标不恶化超过2%。不根据1,000站点结果改挑其他版本。所有不利结果保留。历史检查集已被反复查看，不是新盲测，也不证明未来公开分数改善。

第一名通过才生成一个候选：核对185,130行、编号顺序、有限非负、输出缩放、重载、哈希及树高逐值一致。没有公开榜权重搜索，不修改初态经验还原，不改变未来环境值，不使用隐藏未来标签。

每120秒保存可恢复的LightGBM权重、持续保存迭代日志；LightGBM随机抽样的断点继续不宣称下一轮完全相同，进程异常时另行登记恢复方式。四个任务顺序运行，结束或异常本机通知。
'''
(suite/'预先登记方案.md').write_text(protocol,encoding='utf-8')
project_src=PROJECT/'scripts'/('b085_agb_'+stamp);shutil.copytree(suite/'source',project_src)
cfg_path=PROJECT/'configs'/('b085_agb_'+stamp+'.json');write(cfg_path,config)
(PROJECT/'docs'/('b085_agb_protocol_'+stamp+'.md')).write_text(protocol,encoding='utf-8')
record={'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),'suite':str(suite),
        'status':'launching','config':str(cfg_path),'models':4,'training_sites':52814,'ages':15,'rows':792210,'years':40,
        'automatic_submission':False,'progress_md':str(suite/'训练进度.md')}
write(pointer,record);write(suite/'launch_record.json',record)
env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
    OMP_NUM_THREADS='4',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
with (suite/'logs/stdout.log').open('a',encoding='utf-8') as out,(suite/'logs/stderr.log').open('a',encoding='utf-8') as err:
    child=subprocess.Popen([str(PROJECT/'.venv/Scripts/python.exe'),'-B',str(suite/'source/break0085_trees.py'),str(suite)],
        cwd=PROJECT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
record.update(launcher_pid=child.pid,status='launched_checks_before_training');write(pointer,record);write(suite/'launch_record.json',record)
print(json.dumps(record,ensure_ascii=True,indent=2))
