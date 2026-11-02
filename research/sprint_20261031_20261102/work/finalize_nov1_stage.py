"""Write a current, read-only-result handoff; never train or submit."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
sha = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
best = read(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json')
ft = read(CHAT/'work/independent_recovery_plan/FT5_publication.json')
ncw = read(CHAT/'outputs/NCW5_full_20261101_101951/publication.json')
nc3 = read(CHAT/'outputs/NC3_full_20261101_101209/assembly/publication.json')
assert ft['FT_status'] == 'complete_verified'
for item in ft['FT_candidate_checks'].values():
    assert sha(item['published_file']) == item['sha256']
for release in (Path(ft['archive']), Path(ncw['archive']), Path(nc3['archive'])):
    for rel, digest in read(release/'manifest.json')['files'].items():
        assert sha(release/rel) == digest, str(release/rel)
assert sha(best['CSV_path']) == best['CSV_sha256']
path = CHAT/'outputs/24小时冲刺_当前任务.json'
state = read(path)
state.update(updated_at=now, training_active=False, active_training=None,
    GRU_pair_finetune_preparing=False, GRU_pair_finetune_complete=True,
    FT5_archive=ft['archive'], FT5_report=ft['report'],
    active_readonly_research='same-site historical growth transfer temporal backtest',
    next_manual_submission=ncw['candidate'],
    next_submission_unscored=True, no_automatic_submission=True,
    no_public_best_pointer_change_by_unscored_candidates=True,
    leader_score_at_receipt=.036, leader_checked_at='2026-11-01T10:08:41+08:00',
    quota_remaining_at_receipt=4, quota_checked_at='2026-11-01T10:57:13+08:00')
path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
out = CHAT/'outputs/20261101_阶段交付.md'
lines = ['# 11月1日阶段交付', '', '记录：'+now, '',
    '## 已确认与已完成', '',
    '- 当前最好公开成绩：NC1，0.084，官方提交编号57857279。原0.085版本继续保留。',
    '- NC3：完成另外两个完整训练集的树模型，与原种子固定求均值。',
    '- NCW5：完成完整训练集的站点加权树模型，所有训练站点保留。',
    '- FT5：普通与忽略CO2两组GRU，从同一旧权重出发，全部52,814训练站点、15林龄、40年轨迹，各续训5轮。它是全量微调，不是从头重训。',
    '- 三类新候选尚未获得公开成绩，不能写成已经超过0.084。', '',
    '## 下一次手动提交', '',
    '优先NCW5：'+ncw['candidate'], '', 'SHA256：'+ncw['sha256'], '',
    '理由：验证与历史检查的整体MSE分别较NC1降低约2.96%和1.15%。但固定来源子组的方向不一致，因此只安排一次公开检验；不能把这两个比例当作排行榜改善幅度。', '',
    '10:57只读查询：今天已用1次，剩4次。提交后先读取结果，再安排后续文件。保留次数给新的有效假设；不把全部近似文件一次交完。', '',
    '## 暂缓优先提交', '',
    'NC3历史变化很小；FT5三份固定组合均无一致历史优势，先完整封存，不优先消耗提交次数。若后续公开对照能提供新依据，再决定是否提交。', '',
    '## 报告与版本', '',
    '- NC1报告：D:\\KAGGLE\\CarbonGlobe2026\\docs\\NC1_public0084_2026-11-01.md',
    '- NC3报告：'+nc3['report'], '- NCW5报告：'+ncw['report'],
    '- 完整微调及汇总报告：'+ft['report'], '- FT5封存：'+ft['archive'], '',
    '全部新CSV已核对185,130行、样例ID顺序、有限非负值、一次缩放、数组与CSV逐值相同。AGB-only文件的树高与NC1逐值相同。', '',
    'FT5加载器绑定输入处理政策；遮蔽组必须先按原统计归一化，再将第8—31列设为0，只作用于新种子26。旧种子27、28不变。默认CPU加载用于验证政策与权重；要逐值重放已存GPU预测，需遵循冻结worker的CUDA bfloat16与批量设置。未宣称CPU/GPU预测逐值相同。', '',
    '## 正在核查的新路线', '',
    '用同一地点过去的生长变化，辅助预测后一个时段。先用0—20年作参考，预测20—40年；预测规则不能读取40年答案。该路线享有额外同地点历史资料，报告必须明确这一条件，不能和只有当前初态的空间留出模型宣称完全相同的输入条件。', '',
    '只有这项回测显示值得继续，才生成相应未来候选。静态来源对应不等于发现未来标签；不会把CG历史终点直接当K测试答案。', '',
    '原始数据未移动、删除或改写；没有上传原始数据，没有自动Kaggle提交，没有用未评分候选替换公开最佳记录。', '']
out.write_text('\n'.join(lines), encoding='utf-8')
print(json.dumps({'handoff': str(out), 'FT5_archive':ft['archive'], 'all_new_release_hashes_verified':True},ensure_ascii=True))
