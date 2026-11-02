"""Record failed growth-transfer evidence and the user's deferred training choice."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,shutil

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
RUN=CHAT/'work/public_method_gap/historical_growth_transfer/backtest_20261101_105925'
OUT=CHAT/'outputs/20261101_只读核查';OUT.mkdir(exist_ok=True)
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
write=lambda p,v:Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
r=read(RUN/'results.json');assert r['status']=='complete'
assert not r['future_CSV_generated'] and r['original_metadata_unchanged']
assert all(r['dominated_by_GRU_and_reference_on_both_sets'].values())
labels={'A_age_aligned_past_delta':'A：历史增长平移','B_profile_scaled_past_delta':'B：再按当前存量调整',
        'old_GRU_early20_to_late20':'旧早20年GRU','current_initial_age_reference':'仅当前初态的林龄参考',
        'persistence':'保持当前状态'}
split_labels={'val':'验证集（338站）','holdout':'历史检查集（1,000站）'}
group_labels={'all':'全体','static_matched_to_K':'来源对应测试集的站点','current_age_le500':'当前林龄不超过500年'}
lines=['# 历史生长迁移核查与新模型准备状态','', '记录：'+now, '',
    '## 结论','',
    '历史生长直接平移这条路线停止扩展，不生成相应Kaggle文件。A、B在两个整体历史集合上，均差于旧GRU和仅当前初态的林龄参考。按当前存量缩放没有修复问题。', '',
    '用户已明确选择保留KSP游戏，暂不启动新训练。下述年度状态模型仅准备与核查，不得因显存后来空闲而自动启动。', '',
    '## 实际检验了什么','',
    '使用同一地点第0至20年已知的生长变化，按第20年的实际林龄对齐，预测第20至40年；第二种规则另根据已知初态计算非负比例。计算规则没有用第40年答案拟合参数。训练集合52,814站点、验证338站点、历史检查1,000站点及每站15林龄全部核查。', '',
    '这些规则比普通空间留出模型多得到同地点的过去轨迹。额外资料仍未带来整体优势。表中均为历史MSE、越小越好；不能直接等同排行榜分数。', '',
    '| 集合 | 范围 | 方法 | 树高MSE | AGB MSE | 总MSE |', '|---|---|---|---:|---:|---:|']
for split in ('val','holdout'):
    for group in ('all','static_matched_to_K','current_age_le500'):
        for name,label in labels.items():
            m=r['splits'][split]['groups'][group][name]
            lines.append(f"| {split_labels[split]} | {group_labels[group]} | {label} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} |")
g=r['splits']['holdout']['groups']['all']
true_growth=-g['persistence']['bias_physical_H_AGB'][1]
growth={n:g[n]['bias_physical_H_AGB'][1]+true_growth for n in labels}
lines+=['', '## 为什么停止','',
    f"历史检查中，真实后20年平均AGB变化为{true_growth:+.3f} kgC/m²；A预计{growth['A_age_aligned_past_delta']:+.3f}，B预计{growth['B_profile_scaled_past_delta']:+.3f}。平均增减方向也不一致。", '',
    '排除当前林龄超过500年的组后，结论仍未改变；静态来源对应测试集的100个历史检查站点上，A、B也均差于两个主要对照。因此不能把失效仅归于年龄边界，也不能把静态对应关系当成未来答案。', '',
    '## 新年度状态模型：尚未训练','',
    '保留全部训练站点和40年。每次联合读取15林龄×7生态状态、15项实际林龄和当年12个月×136项环境，预测下一年；随后将自己的预测继续向前推进。前4项结构/存量预测变化量，后3项通量直接预测下一状态，避免将通量像碳库存量一样累加。只约束树高和AGB非负。', '',
    '固定流程：3轮完整单年配对训练，再6轮完整五年连续预测训练。重叠的五年窗口按出现次数平衡，40个年度转移都保留；不会只报告单步误差。', '',
    'CPU已核对：数据只读、站点与环境对应、H/AGB列及一次缩放、实际林龄推进、零输出头的预期行为、五步年度权重。GPU工程检查因资源条件未满足而未执行；正式训练也未开始。保存权重、优化器和进度不等于已经实现自动恢复；本准备版本没有自动续训接口，也未验证GPU续训。', '',
    '支持这一实验的证据仅限于：训练中逐年度CO₂均值范围覆盖两个测试情景的逐年度值，而40年均值的范围不覆盖SSP126的均值。这是一个输入表示的线索，不代表全部环境联合分布都已覆盖，更不等于找到了当前成绩差距的原因。', '',
    '从第20年初态继续预测的检查使用了训练站点也出现过的日历年份；它检验的是新站点上的不同起点，不能称作从未见过的未来时间盲测。', '',
    '待用户再次授权启动后，先完成实际GPU检查，再全量运行；根据真实首轮耗时估算结束时间。新模型完成与历史检查通过之前，不承诺排行榜分数。', '',
    '## 已有可提交文件','',
    '当前公开最好仍为NC1的0.084。优先探索文件为NCW5，未评分：', '',
    r'D:\KAGGLE\CarbonGlobe2026\artifacts\submissions\20261101_NCW5\CarbonGlobe_NCW5_AGB_noCO2_seed26_CG52814_R2initial_nonnegative.csv', '',
    '10:57只读查询显示今天剩4次；没有自动提交、上传原始数据或更改Kaggle最终选择。', '']
report=OUT/'历史生长迁移与年度模型准备.md';report.write_text('\n'.join(lines),encoding='utf-8')
for name in ('source.py','protocol.json','results.json','engineering_checks.json'):
    shutil.copy2(RUN/name,OUT/('growth_'+name))
shutil.copy2(CHAT/'work/model_design_audit/annual_transition_support_audit.json',OUT/'annual_transition_support_audit.json')
write(OUT/'manifest.json',{'created_at':now,'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'},
    'model_training_started':False,'future_CSV_generated_for_growth_transfer':False})
p=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(p)
state.update(updated_at=now,training_active=False,active_training=None,active_readonly_research=None,
    growth_transfer_status='complete_failed_fixed_rules_no_futureCSV',growth_transfer_report=str(report),
    JST1_status='CPU_checks_passed_GPU_checks_not_started_resource_gate',
    new_training_deferred_by_user=True,user_resource_preference='keep KSP running; checks only; no new training',
    resource_release_alone_does_not_authorize_new_training=True)
write(p,state)
project_report=PROJECT/'docs/Nov1_readonly_checks_2026-11-01.md'
shutil.copy2(report,project_report)
print(json.dumps({'report':str(project_report),'workspace_evidence':str(OUT),'training_active':False},ensure_ascii=True))
