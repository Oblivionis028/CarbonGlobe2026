"""Seal current evidence and hand the fully checked exploratory G1 to the user."""
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import shutil

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=CHAT/'outputs/突破0085_20261031'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as handle:
        while block:=handle.read(8*1024*1024):h.update(block)
    return h.hexdigest()

task=read(CHAT/'outputs/突破0085_当前任务.json');suite=Path(task['suite'])
state=read(suite/'state.json')
if state['status']!='complete':raise ValueError('Wait for all four full comparisons')
comparison=read(suite/'候选比较.json')
g1=read(OUT/'G1_候选检查与比较.json')
file=Path(g1['file_checks']['file']);expected=g1['file_checks']['sha256']
if sha(file)!=expected:raise ValueError('Candidate changed')
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
candidate_dir=PROJECT/'artifacts/submissions/20261031_G1';candidate_dir.mkdir(parents=True,exist_ok=True)
candidate=candidate_dir/file.name
if candidate.exists() and sha(candidate)!=expected:raise ValueError('Preserve a differing existing delivery file')
if not candidate.exists():shutil.copy2(file,candidate)
if sha(candidate)!=expected:raise ValueError('Delivery copy differs')
report=OUT/'0.085瓶颈追查与今日提交.md'
notes=['# 0.085瓶颈追查与今日提交', '', '记录：'+datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'), '',
    '当前确认最好公开成绩仍为0.085。四个新增全站点40年模型均已完成，未通过原历史改进门槛。本轮另补齐一个已有全量模型的缺失组合G1，等待用户手动探索提交。尚未确认突破0.085。', '',
    '## 已确认的问题与没有确认的解释', '',
    '1. P2的失败模式不能直接代表0.085。0.085历史AGB误差主要来自中等生物量样本；最高10%非零AGB仅贡献约18.1%，P2则为64.3%。',
    '2. 历史验证与未来测试的输入覆盖明显不同。比如CO2变化统计的训练均值为56.93，测试ssp126为6.59、ssp585为26.02，所有测试值都落在训练范围之外；最深土层温度的季节统计也有约88%的测试值超出历史范围。这证明输入分布不同，不证明应改写测试输入。',
    '3. 用CG前20年训练、后20年检查，包含初态整体变为第20年生态状态，且预测跨度只有20年。它不是比赛40年未来任务的等价替身，不能独自决定未来哪个模型最好。',
    '4. 初态与历史原始状态的变量、41年和月份配对核查没有找到精确统一转换；年0的各月份本身相同。没有证据支持月份选错或简单交换变量。场景初态不完全相同，也不能强行把两者拉成一致。经验R2公式仍未经官方确认。',
    '5. 已有公开比较漏了“旧AGB树＋新AGB GRU”这一格，容易错误归因究竟是新树还是新GRU有效。这个流程缺口已补成G1。', '',
    '尚未找出一个能够确认解释全部0.085公开误差的单一数据或代码错误。不能将输入敏感度、历史局部改善或代理分数当成未来提分证明。', '',
    '## 四个新全站点40年对照', '',
    '全部52,814训练站点、15林龄、792,210行终点任务。1500轮上限、验证早停100轮，种子20261026。树高及原三个GRU保持封存；只比较AGB树目标表达和环境特征。', '',
    '| 对照 | 验证总MSE | 历史检查总MSE | 原门槛 |','|---|---:|---:|---|',
    '| 0.085基准 | 0.00504219 | 0.00968513 | 基准 |']
for name,row in comparison['comparisons'].items():
    notes.append(f"| {name} | {row['validation']['total_mse']:.8f} | {row['holdout']['total_mse']:.8f} | {'通过' if row['candidate_gate'] else '未通过'} |")
notes += ['', 'T1为原446项直接预测AGB终点；T2为56项环境统计预测增量；T3为同样56项直接预测终点；T4为38项初态与林龄、无环境参考。未根据历史检查改挑版本，没有为它们生成提交文件。', '',
    '首轮于12:52在第一次断点保存时中断：新脚本遗漏了LightGBM的Windows中文路径兼容检查。已保留失败目录，并只修复文本读写。新流程验证了中文断点、最终模型保存和重载逐值一致；12:55从头重跑、13:02完成四个模型。没有宣称从534轮恢复。', '',
    '## G1：补齐固定权重的分支比较', '',
    '四种组合的树高完全相同，均为0.085的封存输出。下表只改变AGB搭配：', '',
    '| AGB树分支 | AGB GRU分支 | 公开分数 |','|---|---|---:|',
    '| 旧三树 | 旧三个GRU | 0.085 |','| 新三树 | 新三个GRU | 0.086 |','| 新三树 | 旧三个GRU | 0.087 |',
    '| 旧三树 | 新三个GRU | G1，尚未提交 |', '',
    'G1不搜索权重：始终50%旧树三成员均值＋50%新GRU三成员均值。所有复用模型均已完成全站点、15林龄、40年训练。', '',
    'G1的本地验证总误差约增加9.95%，历史检查约增加9.30%，没有通过先前的5%本地门槛。它是依据已有公开对照准备的一次独立探索，不是历史验证成功，也没有改判四个新树的失败结果。', '',
    '需要修订的是此前把历史门槛当成所有提交的唯一判断：历史验证用于控制常规训练和候选投入；已有公开对照支持的缺失分支，可以明确标注风险、固定用途后单列探索。不能把两者混写成同一种证据。', '',
    'MSE四角恒等式已在两个有真值的历史集合验证，重建与直接计算差异低于10^-12。未来公开子集未知，用全部测试行的预测差乘积作为近似，G1点估计约0.0839。仅三位小数舍入带来的条件范围约0.0824—0.0854；子集组成会再增加不确定性。这不是保证区间，G1仍可能持平或变差。', '',
    '## 今日最后一次提交', '',
    '13:02官方只读接口确认今天已用4次，还剩1次。建议将它用于G1这个固定组合的探索。只有官方新成绩更低才替换当前0.085。', '',
    '文件：'+str(candidate),'','SHA256：'+expected,'',
    '已核对185,130行、样例编号顺序、有限非负、一次缩放、CSV重读逐值一致。候选分别由封存成员预测及已评分文件的四角关系重建，两路径最大差异3.6×10^-15；树高与0.085逐值一致。', '',
    '没有自动上传或提交，也没有改变Kaggle最终选择。等待用户手动提交的公开结果；在此之前不把估计0.084登记为成绩。', '',
    '## 下一步按真实结果分支', '',
    '- G1低于0.085：记录官方分数与文件哈希，封存新的组合；接着核查不同情景与林龄的预测差异，再决定下一轮针对训练。',
    '- G1显示持平：保留0.085，记录三位小数的分辨率限制，不称为已提分。',
    '- G1变差：保留0.085；这条缺失分支假设未获支持，不继续搜索公开榜比例。', '',
    '## 证据位置', '',
    '- 四个新树完整日志与结果：'+str(suite),
    '- 新模型封存：'+str(read(suite/'config.json')['release']),
    '- 当前目录的测试初态核查、0.085分组误差、历史覆盖统计、官方成绩复核和G1检查JSON。',
    '- 作者仓库本轮只读刷新：最新提交仍为a99036367b76a2a7c738bc0e8530a5e57415c2dc（2026-07-06），公开issue为0；未取得新的K包公式确认。[作者仓库](https://github.com/zhwang0/carbon-globe)。', '']
report.write_text('\n'.join(notes),encoding='utf-8')
source=OUT/'source';source.mkdir(exist_ok=True)
for name in ('break0085_audit.py','break0085_support.py','break0085_trees.py','prepare_break0085.py','recover_break0085.py',
             'read_b085_public_receipt.py','prepare_missing_gru_candidate.py','publish_break0085.py'):
    shutil.copy2(CHAT/'work'/name,source/name)
write(OUT/'作者仓库刷新.json',{'checked_at':'2026-10-31T12:40+08:00','repository':'https://github.com/zhwang0/carbon-globe',
    'latest_commit':'a99036367b76a2a7c738bc0e8530a5e57415c2dc','latest_commit_UTC':'2026-07-06T20:39:58Z','public_issues':0,
    'source':'GitHub connector read-only repository metadata, commits and all issues'})
release=PROJECT/'artifacts/releases'/('B085_investigation_'+stamp)
project_report=PROJECT/'docs'/('b085_investigation_'+stamp+'.md')
shutil.copy2(report,project_report)
status={'updated_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'status':'awaiting_user_manual_public_result','all_four_new_full40_models_complete':True,
        'all_four_failed_historical_gate':True,'training_active':False,'public_improvement_confirmed':False,
        'current_best_public_score':.085,'candidate':str(candidate),'candidate_sha256':expected,
        'report':str(project_report),'archive':str(release),'automatic_submission':False}
write(OUT/'当前进度.json',status)
manifest={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}
write(OUT/'manifest.json',{'created_at':status['updated_at'],'files':manifest,'uploaded':False})
shutil.copytree(OUT,release)
for relative,digest in manifest.items():
    if sha(release/relative)!=digest:raise ValueError('Investigation archive differs')
write(CHAT/'outputs/突破0085_提交当前任务.json',status)
print(json.dumps(status,ensure_ascii=True,indent=2))
