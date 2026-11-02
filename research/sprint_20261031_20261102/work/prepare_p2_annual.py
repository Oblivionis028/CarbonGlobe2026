"""Register and launch the user-authorized conditional full-training queue."""
from __future__ import annotations
import ast
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

pointer = CHAT/'outputs/P2_当前任务.json'
if pointer.exists(): raise RuntimeError('P2 already registered: inspect and resume existing task; never duplicate it')
p1_pointer = read(CHAT/'outputs/P1_当前任务.json'); p1 = Path(p1_pointer['suite'])
state = read(p1/'state.json'); result = read(p1/'results.json')
if state['status'] != 'complete' or result['followup_full40_resource_gate']:
    raise RuntimeError('This queue is only the completed-P1-failed branch')
old = result['old_GRU_profile_late_reference']
if result['results']['independent']['evaluations']['late_holdout']['score'] <= old['score']*.9:
    raise RuntimeError('Review the separately registered strong-independent P1 branch first')
prior = read(p1/'config.json')
stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
suite = CHAT/'outputs'/('P2_年度条件生成_'+stamp)
suite.mkdir(exist_ok=False); (suite/'source').mkdir(); (suite/'logs').mkdir(); (suite/'runtime_cache').mkdir()
config = {key: prior[key] for key in ('project', 'data_dir', 'test_dir', 'artifact_dir', 'cache',
           'derived_suite', 'derived', 'best_archive', 'best_csv', 'old_full_archive', 'stats_protocol', 'reference_gru')}
config.update(output=str(suite), task_pointer=str(pointer), p1_suite=str(p1),
    release=str(PROJECT/'artifacts/releases'/('P2_annual_conditional_'+stamp)),
    early_stats=prior['stats_path'], seeds=[20261026, 20261027, 20261028],
    batch_sites=64, torch_threads=2, epochs=40, patience=8, min_delta=1e-6,
    learning_rate=.0003, weight_decay=.0001, lr_decay=.97, checkpoint_seconds=120,
    diffusion_steps=64, sampling_steps=8, samples=4, sampling_seed=7802026,
    architecture='monthlyGRU64 + causal annualGRU128 + knowninitial105 + age-reference + causalConv96x4',
    training_scope='all52814sites x15ages; early20 paired test, then gated full40',
    train_years_before_gate=20, full_training_years_after_gate=40,
    early_seed=20261031, direct_repeat_seed=20261101, full_seed=20261026,
    automatic_submission=False, automatic_full40_after_registered_gate=True,
    official_EcoDiffusion_replication=False, initial_inverse_officially_confirmed=False,
    papers=['https://ojs.aaai.org/index.php/AAAI/article/view/41233/45194', 'https://arxiv.org/abs/2010.02502'],
    user_request='开始完整训练；沿用上一条判断分支。P1未通过，执行年度条件生成全站点队列。')
for source in (CHAT/'work/p2_annual').glob('*.py'):
    ast.parse(source.read_text(encoding='utf-8')); shutil.copy2(source, suite/'source'/source.name)
shutil.copytree(Path(prior['base_source']), suite/'source/base', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
hashes = {path.relative_to(suite/'source').as_posix(): digest(path) for path in (suite/'source').rglob('*') if path.is_file()}
write(suite/'source_sha256.json', hashes); write(suite/'config.json', config)
protocol = '''# P2年度条件生成：全站点队列与40年进入条件

用户于2026年10月31日授权“开始完整训练”，沿用已说明的判断分支。

## 为什么切换

P1已完成25个完整轮次。后20年历史检查：旧GRU为0.06428560，独立组0.10136239，树高关联组0.09643090。关联组比旧参考误差约高50%，未达到原登记门槛；两个P1模型都不进入40年。P1不利结果独立封存。

## 方法与论文的区别

参考EcoDiffusion的“单初态、未来环境条件、年度非自回归生成”思路，使用原创的因果卷积去噪器和月度/年度GRU。没有注意力，没有月度插补，也没有气候区外部标签；不是官方复现。任务只需要年度终点，因此本轮只生成树高与AGB年度轨迹。

输入包含全部136通道、每年12个月，初态7项及15林龄共105项已知状态。林龄参考只在已知初态之间插值，不含未来真值，不是确定的生长规律。后期评价的初态林龄网格整体加20。

两组使用相同初始化、参数数目、数据顺序和预算：直接预测组不输入噪声，生成组输入扩散噪声并预测干净的参考残差。64步余弦噪声日程，8步确定性DDIM采样；固定两对正负初始噪声，共4次生成取均值。采用干净残差损失，不是原文预测噪声的原样实现。

损失为一半年度平均、一半终点的比赛尺度MSE。生成轨迹多样性不是成功标准；只按固定4次均值的点预测误差比较。本轮不校准或声称不确定区间覆盖率。

## 数据、训练与选择

全部52,814训练站点、15林龄；每个完整轮次792,210条轨迹。数组只读映射，每批64站点。338验证、1,000历史检查站点均不参与拟合。工程检查仅检查实现，不作为小规模选模型实验。

第一阶段仅前20年训练和验证选轮次。后20年只在本轮拟合完毕后评价，起点生态状态只提供一次。所有早期统计仅来自训练站点前20年；完整40年模型另用既有全训练期统计。历史检查集已在项目中多次使用，不能称为新盲测。

各次拟合最多40轮，两组都连续8轮无验证改善则停止。AdamW，学习率0.0003，每轮乘0.97；权重衰减0.0001，梯度限幅1，BF16，每120秒及轮末存断点。不会因后期误差差而追加轮次。

## 预先固定的分支

1. 生成组后期历史检查总MSE比旧GRU低至少10%、比直接预测组低至少5%，两个目标各自比旧GRU不恶化超过2%：自动训练1个全站点、15林龄、40年生成模型，从头初始化。
2. 生成组未通过，但直接组比旧GRU总MSE低至少10%，两个目标各自不恶化超过2%：仅直接组换1个种子复验20年；两个种子都通过才自动训练1个40年直接模型。这不算生成方法成功。
3. 其余情况停止，不生成提交候选。新路线的门槛在训练前固定，不用结果修改。

完整40年模型随机种子20261026，与同种子的封存旧GRU单模型比较。候选用途预先固定为单模型，以及新模型与0.085各占一半的融合。

- 单模型：验证和历史检查各自总MSE比旧单模型低至少5%，两个集合各目标不恶化超过2%。
- 固定融合：验证和历史检查各自总MSE比0.085方案低至少5%，两个集合各目标不恶化超过2%。
- 达标的候选才做未来推理、185,130行及编号、缩放、有限非负、重载和哈希检查；不通过则不占提交机会。这是资源门槛，不是显著性证明或公开榜承诺。

## 保存与通知

不修改原始数据、缓存、P1源代码和旧模型，不自动提交或上传。输入初态经验还原保持R2方案，尚无官方公式确认；不同时改土壤参数。负值仅在最终H/AGB评价与交付时取0，另记录原始负值比例；没有35米上限、强制增长或碳守恒宣称。

保存配置、冻结源代码、校验、断点、每轮日志和最终报告。队列结束或异常后本机弹窗；若门槛不通过，通知会明确说明40年训练未开展。GPU任务依次执行。

参考：[EcoDiffusion原文](https://ojs.aaai.org/index.php/AAAI/article/view/41233/45194)；[DDIM原文](https://arxiv.org/abs/2010.02502)。
'''
(suite/'预先登记方案.md').write_text(protocol, encoding='utf-8')
project_src = PROJECT/'scripts'/('p2_annual_'+stamp)
shutil.copytree(suite/'source', project_src)
cfg_path = PROJECT/'configs'/('p2_annual_'+stamp+'.json'); write(cfg_path, config)
doc_path = PROJECT/'docs'/('p2_annual_protocol_'+stamp+'.md'); doc_path.write_text(protocol, encoding='utf-8')
shutil.copy2(CHAT/'outputs/判断分支任务_20261031/判断分支任务单.md', PROJECT/'docs/decision_branch_tasks_2026-10-31.md')
p1_release = PROJECT/'artifacts/releases'/('P1_state_process_'+p1.name.rsplit('_', 2)[-2]+'_'+p1.name.rsplit('_', 1)[-1])
if not p1_release.exists():
    shutil.copytree(p1, p1_release, ignore=shutil.ignore_patterns('logs', 'runtime_cache', 'last.pt', '*.tmp', 'notice.py', '工程检查断点.pt'))
    write(p1_release/'manifest.json', {'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'files': {path.relative_to(p1_release).as_posix(): digest(path) for path in p1_release.rglob('*') if path.is_file()}, 'uploaded': False})
record = {'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
          'suite': str(suite), 'status': 'launching', 'config': str(cfg_path),
          'full_train_sites': 52814, 'initial_ages': 15, 'active_training_years': 20,
          'full40_conditional_on_registered_gate': True, 'automatic_submission': False,
          'progress_md': str(suite/'训练进度.md'), 'p1_archive': str(p1_release)}
write(pointer, record); write(suite/'launch_record.json', record)
env = os.environ.copy(); env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
    PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    CUDA_CACHE_PATH=str(suite/'runtime_cache'))
with (suite/'logs/stdout.log').open('a', encoding='utf-8') as stdout, (suite/'logs/stderr.log').open('a', encoding='utf-8') as stderr:
    child = subprocess.Popen([str(PROJECT/'.venv/Scripts/python.exe'), '-B', str(suite/'source/annual_run.py'), str(suite)],
                             cwd=PROJECT, env=env, stdout=stdout, stderr=stderr,
                             creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
record.update(launcher_pid=child.pid, status='launched_checks_before_training')
write(pointer, record); write(suite/'launch_record.json', record)
print(json.dumps(record, ensure_ascii=True, indent=2))
