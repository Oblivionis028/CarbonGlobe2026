"""Publish verified sprint experiments and a concrete, limited submission handoff."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import shutil

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
O=CHAT/'outputs'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
now=datetime.now(timezone(timedelta(hours=8)))
stamp=now.strftime('%Y%m%d_%H%M%S')
local=O/('Sprint24_阶段交付_'+stamp);local.mkdir(exist_ok=False)
release=PROJECT/'artifacts/releases'/('Sprint24_fast_models_'+stamp)
report=PROJECT/'docs/sprint24_2026-10-31.md'
l46=Path(read(O/'L46_当前任务.json')['output'])
nc=Path(read(O/'NCO2_当前任务.json')['output'])
et=Path(read(O/'ET43_当前任务.json')['output'])
lr,nr,er=[read(p/'results.json') for p in (l46,nc,et)]
assert all(r['status']=='complete' for r in (lr,nr,er))
mlp_pointer=O/'JointMLP43_当前任务.json'
mlp=None;mr=None
if mlp_pointer.exists():
    mlp=Path(read(mlp_pointer)['output'])
    if (mlp/'results.json').exists():mr=read(mlp/'results.json')
best=O/'CarbonGlobe_当前最佳公开模型.json';best_before=best.read_bytes()
leader=read(CHAT/'work/public_method_gap/current_leaderboard.json')
quota=read(O/'突破0085_20261031/G1_官方提交结果_20261031.json')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()


def write(p,d):
    Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def cp(p,relative):
    p=Path(p);q=local/relative;q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,q)
    assert sha(p)==sha(q)


for root,group,files in (
    (l46,'L46',['protocol.json','results.json','source.py','source_reference.json','height.txt','agb.txt',
                  'val_raw_scaled.npy','holdout_raw_scaled.npy','future_raw_scaled.npy',
                  'A_both_val.npy','A_both_holdout.npy','B_agb_only_val.npy','B_agb_only_holdout.npy']),
    (nc,'NC1',['protocol.json','results.json','source/no_co2_agb.py','model.txt','history.json','preflight.json',
              'candidate_checks.json','val_candidate.npy','holdout_candidate.npy','future_candidate.npy','实验报告.md']),
    (et,'ET43',['protocol.json','results.json','source.py','fit_result.json','checkpoint_0256.joblib',
               'val_half_oldGRU3.npy','holdout_half_oldGRU3.npy','future_half_oldGRU3.npy','训练结果.md'])):
    for name in files:cp(root/name,Path(group)/name)
if mr and mr.get('status')=='complete':
    for p in mlp.iterdir():
        if p.is_file() and p.suffix in ('.json','.md','.py','.pt','.npz','.npy') and p.name not in ('last.pt',):
            cp(p,Path('JointMLP43')/p.name)
    cp(mlp/'source/joint_age_mlp.py','JointMLP43/source/joint_age_mlp.py')
for sub,files in (
    ('public_method_gap',['review_20261031.md','index.json','current_leaderboard.json','L46_independent_function_checks.json','public_scored_kernels.json']),
    ('model_design_audit',['review.md','NC1_matched_validation.json','NC1_matched_validation.md']),
    ('independent_recovery_plan',['independent_review.md','matched_site_historical_validation.json','matched_site_historical_validation.md','et43_ready.json'])):
    for name in files:cp(CHAT/'work'/sub/name,Path('independent_reviews')/sub/name)
for name in ('carbonglobe-from-0-142-to-0-060.ipynb','kernel-metadata.json','pull_receipt.json'):
    cp(CHAT/'work/public_method_gap/refreshed'/name,Path('public_sources')/name)
cp(CHAT/'outputs/Lucas公开方案阅读_20261027/source/notebook_reference_code.txt','public_sources/notebook_reference_code.txt')
if mr and mr.get('status')=='complete':
    cp(CHAT/'work/model_design_audit/joint_age_mlp_review.md','independent_reviews/model_design_audit/joint_age_mlp_review.md')
cp(best,'reference_best0085.json')
cp(O/'突破0085_20261031/G1_官方提交结果_20261031.json','official_quota_receipt.json')
nc_file=Path(nr['candidate']['file'])
assert sha(nc_file)==nr['candidate']['sha256']
destdir=PROJECT/'artifacts/submissions/sprint24_20261031';destdir.mkdir(parents=True,exist_ok=True)
delivery=destdir/nc_file.name
if delivery.exists():assert sha(delivery)==sha(nc_file)
else:shutil.copy2(nc_file,delivery)
cp(nc_file,Path('exploratory_candidates')/nc_file.name)
write(local/'NC1_探索候选检查.json',{**nr['candidate'],'delivery_file':str(delivery),
       'priority':'single fixed exploration after allowance returns; not a validated better model',
       'global_advisory_passed':False,'new_best_model':False})
summary={'recorded_at':now.isoformat(timespec='seconds'),'deadline_Beijing':'2026-11-01T17:00:00+08:00',
         'user_requested_window':'within24hours','confirmed_best_public_score':.085,
         'leader_score_at_receipt':float(leader['top5'][0]['score']),'leader_checked_at':leader['checked_at'],
         'new_public_improvement_confirmed':False,'completed_fast_experiments':['L46','NC1','ET43']+(['JointMLP43'] if mr and mr.get('status')=='complete' else []),
         'joint_MLP_status':mr.get('status') if mr else ('not_started' if mlp is None else 'running_or_pending'),
         'training_active':bool(mlp and not mr),'NC1_delivery':str(delivery),'NC1_sha256':sha(delivery),
         'quota_remaining_at_receipt':quota['allowance']['num_allowed_now'],'quota_checked_at':quota['checked_at'],
         'no_automatic_submission':True,'no_public_best_pointer_change':True,'report':str(report),'archive':str(release)}
lines=['# 24小时冲刺：执行记录与提交安排','',
       '记录：'+summary['recorded_at']+'。用户要求未来24小时内冲刺。本轮将截止时间收紧至北京时间11月1日17:00，留出文件核验与手动提交缓冲。','',
       '目标是用剩余时间争取更低的官方分数。17:29官方榜首为0.037，我方确认最好为0.085；达到0.05也不等于第一。本轮没有把尚未评分的文件登记为提分。','',
       '## 已经完成的快速实验','',
       '全部使用52,814训练站点、15种林龄及完整40年环境输入，保留338验证和1,000历史检查站点。树模型监督40年终点；联合林龄模型每站点一行、同时监督30个输出，仍包含792,210条林龄轨迹。原始大数组只读分批访问。','',
       '| 模型/固定组合 | 验证MSE | 历史检查MSE | 当前判断 |','|---|---:|---:|---|',
       '| 原0.085 | 0.00504219 | 0.00968513 | 继续保留 |']
for key,label in [('A_both','L46双目标树＋旧GRU'),('B_agb_only','L46仅替换AGB')]:
    lines.append(f"| {label} | {lr['comparisons']['val'][key]['total_mse']:.8f} | {lr['comparisons']['holdout'][key]['total_mse']:.8f} | 未通过历史优先条件 |")
lines.append(f"| NC1仅删除AGB树的CO2摘要 | {nr['comparisons']['val']['new_noCO2_seed26_tree1_GRU3']['total_mse']:.8f} | {nr['comparisons']['holdout']['new_noCO2_seed26_tree1_GRU3']['total_mse']:.8f} | 保留一次固定探索，不追加种子 |")
lines.append(f"| ET43联合15林龄＋旧GRU | {er['comparisons']['val']['all']['ET43_half_oldGRU3']['total_mse']:.8f} | {er['comparisons']['holdout']['all']['ET43_half_oldGRU3']['total_mse']:.8f} | 停止追加，不优先提交 |")
if mr and mr.get('status')=='complete':
    lines.append(f"| 联合15林龄短MLP＋旧GRU | {mr['comparisons']['val']['all']['MLP43_half_oldGRU3']['total_mse']:.8f} | {mr['comparisons']['holdout']['all']['MLP43_half_oldGRU3']['total_mse']:.8f} | 历史优先条件：{mr['historical_priority_gate']} |")
lines+=['',f"L46运行约{lr['seconds']:.0f}秒；NC1约{nr['seconds']:.0f}秒；ET43的256棵树训练和断点约{er['fit']['training_and_checkpoint_seconds']:.0f}秒。以上不包括实现、独立审查及准备环境的时间。",'',
        'L46完整复现了公开演示中的46项特征与树参数，再扩大到全部训练站点。它不是作者0.060完整方案的复现；作者该分数还依赖未公开的31份预测及校准。我们保留既有R2初态和最终非负规则，没有加35米树高上限。','',
        'NC1只删去原AGB树的72项CO2摘要，374项其余输入、目标和同种子参数保持一致。旧单树全部验证预测逐值重现后才开训。它相对同种子旧单树的全局AGB误差增加19.38%和6.67%，故不追加种子。与原0.085的三树平均比较，还改变了树成员数量，不能把全部差异都归给CO2。','',
        '## 为什么NC1仍保留一次探索','',
        '既定静态来源对应分组中，50个验证站点、100个历史检查站点的AGB误差，相对同种子旧单树分别下降5.44%和9.78%；两个集合方向一致。但相对真正0.085组合，总误差分别增加约0.48%和下降约4.65%，并非稳定胜出。分组依据只来自公开输入，不能代表未来真值。','',
        '这说明总体历史分数不足以独自决定针对未来测试的选择。NC1有一个明确、事前固定的输入假设，值得保留为一次探索；这不是将全局失败改判为验证成功。','',
        '## 最后一个短模型','',
        '在相同43项站点输入、30项联合林龄输出上，补一个简洁神经网络，与联合树模型保持相同任务。训练数据全部保留，150轮上限、验证早停15轮、完整轮次边界5分钟预算，不作参数搜索。仅用训练集拟合输入均值和标准差。机器显存不足时使用CPU4线程，并在实际协议中记录设备。','']
if mr:
    lines+=['该模型已保存结果：'+str(mlp/'results.json')+'。状态：'+str(mr.get('status'))+'。',
            f"实际设备为{mr['device']}，完成{mr['epochs_completed']}个完整轮次、最佳第{mr['best_epoch']}轮；训练约{mr['training_seconds']:.1f}秒。全局历史优先条件：{mr['historical_priority_gate']}。尚无公开评分。",'']
else:lines+=['该模型当前尚未完成，不能称已训练成功。','']
lines+=['## 剩余时间的判断分支','',
        '1. 额度恢复后，先用一个有明确目的的固定候选检验未来表现。NC1为当前已完成的探索备选；短模型若有更完整支持，再据已记录结果调整顺序并说明原因。原0.085始终保留。','',
        '2. 若新候选官方分数确实更低，优先补同配置种子及检查互补性。若持平或变差，停止该路线，不继续试一串相近权重。至少预留两次正式评分机会处理后续反馈。','',
        '3. 暂缓新的长时间注意力、扩散或大型时序队列；先完成这些短实验的官方验证。局部历史改善、论文结果和估计分数均不替代比赛评分。','',
        '## 已可交付的探索文件','',str(delivery),'','SHA256：'+sha(delivery),'',
        '已核对185,130行、编号顺序、有限非负、一次尺度转换和CSV重读一致；树高与0.085逐值一致。它尚无公开成绩，不建议在未评分前选为最终版本。','',
        '官方额度回执为'+quota['checked_at']+'，当时今日已用5次、剩余0次；恢复时间以官方接口实际可用额度为准。本轮没有上传或自动提交。','',
        '## 封存与来源','',
        '本轮权重、预测、协议、代码和三个独立审查记录另存：'+str(release),'',
        '[官方排行榜](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/leaderboard)；[公开46项输入来源](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060)。最新公开代码已经官方只读接口刷新，与10月27日版本逐字节相同。','']
doc=local/'24小时冲刺记录.md';doc.write_text('\n'.join(lines),encoding='utf-8')
write(local/'summary.json',summary)
cp(__file__,'source/publish_sprint24.py')
manifest={p.relative_to(local).as_posix():sha(p) for p in local.rglob('*') if p.is_file() and p.name!='manifest.json'}
write(local/'manifest.json',{'created_at':summary['recorded_at'],'files':manifest,'uploaded':False,'raw_original_data_included':False})
shutil.copytree(local,release)
for name,digest in manifest.items():assert sha(release/name)==digest
shutil.copy2(doc,report);assert sha(doc)==sha(report)
write(O/'24小时冲刺_当前任务.json',summary)
assert best_before==best.read_bytes()
print(json.dumps(summary,ensure_ascii=True))
