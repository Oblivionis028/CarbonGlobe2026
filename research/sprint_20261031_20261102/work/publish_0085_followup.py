"""Seal the G1 result and three completed audits; preserve all older archives."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import shutil

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
OUTPUTS = CHAT / 'outputs'
ROOT = OUTPUTS / '突破0085_20261031'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
now = datetime.now(timezone(timedelta(hours=8)))
STAMP = now.strftime('%Y%m%d_%H%M%S')
LOCAL = OUTPUTS / ('0085_后续核查汇总_' + STAMP)
LOCAL.mkdir(exist_ok=False)
RELEASE = PROJECT / 'artifacts/releases' / ('B085_followup_' + STAMP)
DOC = PROJECT / 'docs/b085_followup_diagnostics_2026-10-31.md'


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def copy_checked(origin, rel):
    origin = Path(origin)
    target = LOCAL / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(origin, target)
    assert sha(origin) == sha(target)


best_path = OUTPUTS / 'CarbonGlobe_当前最佳公开模型.json'
best_before = best_path.read_bytes()
receipt = read(ROOT / 'G1_官方提交结果_20261031.json')
assert float(receipt['official_G1']['public_score_api']) == .085
raw_dir = Path(read(OUTPUTS / '0085_原始输入复核当前任务.json')['output'])
soil_dir = sorted(OUTPUTS.glob('0085_静态土壤表示对照_*/results.json'))[-1].parent
forcing_dir = sorted(OUTPUTS.glob('CG_K_逐列驱动变换复核_*/results.json'))[-1].parent
raw, soil, forcing = [read(p / 'results.json') for p in (raw_dir, soil_dir, forcing_dir)]
assert raw['status'] == 'passed_no_processing_mismatch_found'
assert soil['status'] == forcing['status'] == 'complete'
assert not soil['both_sets_deteriorate_at_least5pct']
for scenario in ('ssp126', 'ssp585'):
    assert forcing['scenarios'][scenario]['exact_affine_nonconstant_columns'] == list(range(129, 136))
summary = {
    'created_at': now.isoformat(timespec='seconds'), 'status': 'diagnostics_complete_no_confirmed_public_gain',
    'current_best_public_score': .085, 'G1_public_score': .085, 'G1_reference': 57827509,
    'G1_result_is_tie_at_displayed_precision': True, 'public_improvement_confirmed': False,
    'training_active': False, 'new_training_this_followup': False,
    'candidate_created_this_followup': False, 'automatic_submission': False,
    'raw_semantic_audit': str(raw_dir), 'soil_representation_audit': str(soil_dir),
    'aligned_forcing_affine_audit': str(forcing_dir),
    'raw_cache_mismatch_found': False, 'empirical_R2_officially_confirmed': False,
    'soil_relative_MSE_increase_synthetic': {s: r['relative_total_MSE_change'] for s, r in soil['historical_comparisons'].items()},
    'single_cause_of_public0085_confirmed': False,
    'best_model_pointer_unchanged': True,
    'daily_remaining_at_official_receipt': receipt['allowance']['num_allowed_now'],
    'quota_receipt_checked_at': receipt['checked_at'],
    'report': str(DOC), 'archive': str(RELEASE),
    'next_priority': 'A paired test of future-environment robustness with a fixed baseline; no new leaderboard-derived coefficient search',
}
lines = [
    '# 0.085之后的核查结果', '',
    '记录时间：' + summary['created_at'], '',
    '**目前仍未突破0.085。** G1的官方成绩为0.085，与原最好成绩在显示的三位小数上持平。原最好模型、文件与版本指针保持不变。本轮完成三项进一步核查，没有新增训练或新提交文件。', '',
    '## 1. G1已经得到真实结果', '',
    '| AGB树分支 | AGB GRU分支 | 官方公开分数 |',
    '|---|---|---:|', '| 旧三树 | 旧三个GRU | 0.085 |',
    '| 新三树 | 新三个GRU | 0.086 |', '| 新三树 | 旧三个GRU | 0.087 |',
    '| 旧三树 | 新三个GRU，G1 | 0.085 |', '',
    '四组树高完全相同，树和GRU各占50%，所有复用模型均已完成52,814训练站点、15林龄、40年训练。G1提交编号57827509，状态COMPLETE。这个对照补齐了此前遗漏的一格，但没有显示明确提分。', '',
    '此前约0.0839的估计不是实际成绩，依赖未知公开子集交叉项的近似和三位小数舍入。实际0.085未证实该点估计对应的改善。不能据此继续猜测公开榜融合比例；也不能把三位小数持平理解为逐行预测完全等效。', '',
    '官方回执时间为' + receipt['checked_at'] + '；当时今天已用5次，剩余0次。没有自动上传、提交或更改Kaggle最终选择。', '',
    '## 2. 原始数组到输入的全量数值复核', '',
    '这次重新计算数值含义，而非仅比较文件哈希。原始大文件使用只读内存映射，环境按64站点、年度状态按256站点分批处理。核查耗时约' + f"{raw['elapsed_seconds']:.1f}" + '秒。', '',
    '| 内容 | 核查范围 | 结果 |', '|---|---|---|',
    '| 环境均值、首末5年差、月际季节变化 | 全部54,152历史站点及12,342未来情景站点，全部40年、12个月、136列 | 与缓存逐值一致 |',
    '| 林龄与初态 | 全部历史站点、15林龄、7变量；两个未来情景全部初态 | 顺序及现有R2计算一致 |',
    '| 年度状态 | 全部54,152站点、15林龄、41年，原流程使用的第12月 | 与年度缓存逐值一致 |',
    '| 第40年目标 | 全部历史站点、15林龄、树高及AGB | 除指定尺度一次后的目标逐值一致 |',
    '| 训练归一化统计 | 仅52,814训练站点；约2,535万条逐月环境记录及3,248万条年龄年度状态记录 | 独立重算均值及标准差，转float32后逐值一致 |',
    '| 提交顺序 | 样例、原0.085与G1全部185,130行 | 情景、站点、林龄编号一致；G1树高逐值等于原0.085 |', '',
    '原始文件的大小和修改时间在核查前后保持一致。这里的年度状态核对针对模型实际使用的每年第12月，并非重新对所有月度标签做全文件校验。', '',
    '训练中恒定的第32列在两个完整测试情景归一化后仍为0，没有出现“用极小标准差放大常量差异”的问题。所有未来逐月归一化输入均有限。少量降水等观测的标准化幅度很大，但这不足以认定数据错误，没有据此裁剪输入。', '',
    '**边界：**这证明现有处理与原始数据、已登记规则相符。R2是经验初态还原，计算无误不等于物理含义已由官方确认；读取顺序无误也不等于模型能适应未来。', '',
    '## 3. 静态土壤差异的实际影响', '',
    '用现有静态指纹对应的5,994个站点，再次核实7项静态参数的CG→K线性关系。按既有公式逆算后，两情景各列的最大残差低于约1.6×10^-6个训练标准差。只使用公开输入，没有使用未来生态标签。站点对应本身是此前根据同组静态特征推断的，不能称为官方确认的经纬度映射或独立验证。', '',
    '随后把同样的7项变化施加到历史环境输入，保持生态初态和已知标签不变，用真正0.085的9个封存权重推理。原始模型重载探针与封存GRU预测逐值一致。两组均覆盖全部40年与15林龄。', '',
    '| 集合 | 原0.085组合MSE | 施加土壤表示变化后MSE | 相对增加 |', '|---|---:|---:|---:|',
]
for split, label in (('val', '338站点验证'), ('holdout', '1,000站点历史检查')):
    r = soil['historical_comparisons'][split]
    lines.append(f"| {label} | {r['baseline']['total_mse']:.8f} | {r['synthetic_soil_format']['total_mse']:.8f} | {r['relative_total_MSE_change']:.2%} |")
lines += ['',
    '事前标准为：两个集合均恶化至少5%，才优先考虑一项土壤逆变换的未来对照。结果未达到标准，因此这条线索目前降为次要。这个结论仅针对两个历史集合中的人工表示变化，不能换算成未来误差比例，也不能保证土壤在未来一定不重要。', '',
    '土壤诊断首轮在读取历史检查预测时遇到旧文件命名差异，日志已保留；按封存目录的备用路径补充读取后完整重跑。没有改动模型、数据或实验参数。', '',
    '## 4. 能否把整个K包按线性公式还原为CG？', '',
    '在5,994个已有对应站点中，固定3,000站点拟合、2,994站点检查，使用全部40年和12个月，逐列拟合K=a×CG+b。这个实验只检查相同年序、月序的逐列线性关系，没有搜索时间偏移或列交换。', '',
    '两个情景中，只有第129—135列这7项静态参数符合接近浮点精度的对应；其他128项非恒定环境输入均不满足精确线性关系。第32列为恒定列，单独处理。', '',
    '因此，不能把土壤参数的对应推广为整段未来气候的统一“纠错公式”。这个结果也不能证明未来气候有问题：历史与未来本就可能不同；它只排除了本次检验的简单线性复制假设。', '',
    '## 5. 现在还没有解决什么', '',
    '1. 测试初态的官方生成约定仍未获得确认。没有隐藏真值，不能唯一确定经验R2是否最合适。',
    '2. 历史空间验证与未来40年预测并非同一条件。此前观察到的CO2趋势和季节统计覆盖差异仍存在，本轮未把未来环境强行改成历史均值。',
    '3. 20年训练、后20年检查能检验跨时期能力，但同时改变初态年份、林龄与预测跨度，不能冒充独立的40年未来真值。',
    '4. 已有四个新增全40年树模型全部完成且未通过各自事前门槛；G1也未证实提分。不能将失败结果隐去后继续宣称下一种架构必然有效。', '',
    '尚未定位一个能解释全部公开误差的处理错误，也没有找到已验证能低于0.085的新模型。', '',
    '## 6. 下一项训练应如何收紧', '',
    '优先检验“对未来环境变化是否更稳”，保持当前GRU结构和已知初态信息，不同时更换网络、标签、初态系数及融合权重。一个可明确区分效果的方案，是配对训练普通GRU与训练时随机遮蔽少量环境组的GRU：遮蔽只作为训练扰动，推理仍使用真实测试输入。其作用是减少对单个环境组的过度依赖，不是声称缺失环境等于真实未来。', '',
    '如果执行，训练站点和15林龄均保留全部；分别用完整40年检查历史拟合能力，另用仅早20年训练的独立模型检查后20年表现。两种检验都要保留同预算的普通GRU对照。提前固定扰动强度、预算和判断条件，避免依据公开榜反复试比例。', '',
    '这只是下一项待登记的实验设计，本轮没有启动。现有证据不足以给出可信的排行榜点预测，更不能承诺0.05以下。今天已无提交额度，即使得到新模型，也需要下一次官方评分才能确认是否突破。', '',
    '## 可复查记录', '',
    '- 原始输入核查：' + str(raw_dir),
    '- 土壤表示对照：' + str(soil_dir),
    '- 逐列气候变换核查：' + str(forcing_dir),
    '- G1官方回执：' + str(ROOT / 'G1_官方提交结果_20261031.json'),
    '- 本轮独立封存：' + str(RELEASE), '',
]
report = LOCAL / '0.085后续核查报告.md'
report.write_text('\n'.join(lines), encoding='utf-8')
write(LOCAL / 'summary.json', summary)
for p, rel in ((raw_dir, 'raw_pipeline'), (soil_dir, 'soil_representation'), (forcing_dir, 'aligned_forcing')):
    for name in ('protocol.json', 'results.json', 'progress.json'):
        copy_checked(p / name, Path(rel) / name)
for name in ('val_baseline.npy', 'val_synthetic_soil_format.npy', 'holdout_baseline.npy', 'holdout_synthetic_soil_format.npy'):
    copy_checked(soil_dir / name, Path('soil_representation') / name)
for name in ('G1_官方提交结果_20261031.json', 'G1_候选检查与比较.json', 'G1结果与下一步_20261031.md'):
    copy_checked(ROOT / name, Path('G1') / name)
for name in ('record_g1_result.py', 'read_g1_public_result.py', 'audit_0085_raw_pipeline.py',
             'audit_0085_soil_sensitivity.py', 'audit_cg_k_aligned_forcing_map.py', 'publish_0085_followup.py'):
    copy_checked(CHAT / 'work' / name, Path('source') / name)
copy_checked(best_path, 'reference_best_model_pointer.json')
manifest = {p.relative_to(LOCAL).as_posix(): sha(p) for p in LOCAL.rglob('*') if p.is_file() and p.name != 'manifest.json'}
write(LOCAL / 'manifest.json', {'created_at': summary['created_at'], 'files': manifest,
                              'contains_no_original_data': True, 'uploaded': False})
shutil.copytree(LOCAL, RELEASE)
for relative, expected in manifest.items(): assert sha(RELEASE / relative) == expected
shutil.copy2(report, DOC)
assert sha(report) == sha(DOC)
for dest in (OUTPUTS / '突破0085_提交当前任务.json', ROOT / '当前进度.json'):
    status = read(dest)
    status.update(summary)
    status['prior_G1_pre_submission_archive'] = r'D:\KAGGLE\CarbonGlobe2026\artifacts\releases\B085_investigation_20261031_130758'
    write(dest, status)
write(OUTPUTS / '0085_后续核查当前任务.json', summary)
root_manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name != 'manifest.json'}
write(ROOT / 'manifest.json', {'updated_at': summary['created_at'], 'files': root_manifest,
                             'mutable_working_bundle': True, 'older_sealed_copies_unchanged': True,
                             'uploaded': False})
assert best_before == best_path.read_bytes()
print(json.dumps({'status': summary['status'], 'report': str(DOC), 'release': str(RELEASE),
                  'files_verified': len(manifest), 'best_pointer_unchanged': True}, ensure_ascii=True))
