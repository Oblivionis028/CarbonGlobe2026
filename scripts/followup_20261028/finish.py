"""Assemble all four follow-up deliverables after independent jobs finish."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json


def sha(f):
    with Path(f).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args()
    suite=args.suite;out=Path(read_json(suite/'followup_config.json')['output'])
    legacy=read_json(suite/'legacy_corrected/complete.json');analysis=read_json(suite/'analysis/complete.json')
    early=suite/'chronological/transformer_early20_seed20261026';tf=read_json(early/'metrics.json')
    old=P/'artifacts/releases/20261028_011929_15age_profile_full_archive'
    rows=[]
    for family,path in [('GRU',old/'gru_early20_seed20261026/metrics.json'),('LightGBM',old/'lgb_early20_seed20261026/metrics.json'),('Transformer',early/'metrics.json')]:
        m=read_json(path)
        for arm in ['control','profile']:
            v=m['results'][arm]
            rows.append({'family':family,'arm':arm,'early_validation':v['validation']['endpoint']['nonnegative']['score'],
                'early_historical_check':v['historical_check']['endpoint']['nonnegative']['score'],
                'late_validation':v['late_validation']['endpoint']['nonnegative']['score'],
                'late_historical_check':v['late_historical_check']['endpoint']['nonnegative']['score']})
    baseline=next(x for x in rows if x['family']=='GRU' and x['arm']=='profile')
    new=next(x for x in rows if x['family']=='Transformer' and x['arm']=='profile')
    relation='低于' if new['late_historical_check']<baseline['late_historical_check'] else '高于或等于'
    conclusion=f"Transformer有新增信息组的后期历史检查MSE{relation}同起点GRU；本次仅一个随机起点，且批次不同，只作完整方法比较。"
    lines=['# 全量补充诊断：四项任务完成','',
        '完成内容：旧S2/C3统一初态后的完整预测、Transformer前20年全站点配对训练及后20年检查、历史分项误差与未来分布分析、生物学限制依据核查。公开榜工作基准仍为0.088。','',
        '## 跨时期结果','',
        '三类方法都只用前20年训练，并在后20年起点提供一次真实初态、将初始林龄增加20年，之后不使用真实中间生态状态。Transformer的训练统计只来自52,814训练站点的前20年；选择轮次使用前期338站点验证。','',
        '| 模型 | 新增林龄信息 | 前期验证MSE | 前期历史检查MSE | 后期验证MSE | 后期历史检查MSE |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['family']} | {'有' if r['arm']=='profile' else '无'} | {r['early_validation']:.6f} | {r['early_historical_check']:.6f} | {r['late_validation']:.6f} | {r['late_historical_check']:.6f} |")
    lines+=['',conclusion,'',
        '后期误差同时受到时期、初态和林龄变化影响，不能全部归因于气候。此前40年实验已经查看过后期数据，因此该诊断不是新的研究盲测，也不等同于竞赛40年未来任务。20年模型不生成40年提交文件。','',
        '## 旧模型候选','',
        '| 候选 | 内容 | 检查 |','|---|---|---|',
        '| U1 | 原S2逐年反馈GRU，仅采用R2七项初态还原 | 全185,130行；原预测逐元素复现 |',
        '| U2 | 原C3取消初态相加GRU，三个起点平均，仅采用R2还原 | 全185,130行；原预测逐元素复现 |','',
        '初次复现发现S2与C3原推理采用不同分块和归一化位置；已分别沿用各自原实现并通过全量逐元素检查。未重训、未重新拟合统计、未增加35米限幅。R2仍是尚未官方确认的经验处理。','',
        '## 分项诊断与生物学规则','',
        '详细结果见同目录的“分项诊断.md”和“生物学规则核查.md”。历史数据有真实标签，可计算分目标和分林龄误差；未来情景只有输入及预测，不能把分布差异解释成已知未来误差。','']
    lines+=analysis['report_findings']+['',
        '## 明日检验顺序','',
        '优先采用能够回答明确问题的候选：U1检验初态还原对逐年反馈模型的影响；U2检验同处理下的无初态相加结构。Transformer单独版本若提交，可区分单模型表现与既有50/50融合退步，不据此连续搜索细小融合比例。','',
        '0.088仍为已确认最佳，0.096作为失败对照保留。根据本轮跨时期和生物学核查结果再决定新训练，不自动扩大架构或追加两个40年随机起点。新候选没有公开榜成绩，不能承诺排名提升。','',
        '## 归档与限制','',
        f'运行目录：{suite}。候选位于：{out / "明日候选"}。全部原始数据与旧封存包保留；代理没有上传数据或正式提交Kaggle。','']
    text='\n'.join(lines)
    (out/'完整补充诊断报告.md').write_text(text,encoding='utf-8')
    archive=P/'artifacts/releases'/(suite.name+'_archive');archive.mkdir(exist_ok=True)
    for base in [suite,out]:
        for source in sorted(base.rglob('*')):
            if not source.is_file() or source.suffix=='.tmp' or 'preflight_checks' in source.parts:continue
            if source.name in {'supervisor.lock','supervisor.lock.tmp'}:continue
            rel=source.relative_to(base);dest=archive/('run' if base==suite else 'outputs')/rel
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    files={f.relative_to(archive).as_posix():sha(f) for f in sorted(archive.rglob('*')) if f.is_file() and f!=archive/'manifest.json'}
    write_json(archive/'manifest.json',{'files':files,'original_data_copied':False,'uploaded':False})
    for rel,digest in files.items():assert sha(archive/rel)==digest
    summary={'all_four_tasks_complete':True,'scope':'52814 training sites, all 15 ages; new pair trains first20 only',
        'chronological_rows':rows,'chronological_conclusion':conclusion,'legacy_candidates':legacy['candidates'],
        'analysis_findings':analysis['report_findings'],'archive':str(archive),'archive_files_verified':len(files),
        'archive_manifest_sha256':sha(archive/'manifest.json'),'best_public_mse_unchanged':.088,'uploaded_by_agent':False}
    write_json(out/'完整补充结果.json',summary)
    shutil.copy2(out/'完整补充诊断报告.md',P/'docs/followup_diagnostics_2026-10-28.md')
    shutil.copy2(out/'生物学规则核查.md',P/'docs/biological_rules_audit_2026-10-28.md')
    readme=P/'README.md';content=readme.read_text(encoding='utf-8-sig')
    start='**补充诊断进行中：旧GRU初态对照、Transformer跨时期训练、分项分析及生物学规则核查。**'
    if start in content:
        content=content.replace(start,'**四项补充诊断已完成。** 旧S2/C3原样预测完整复现，两份还原候选核验通过；Transformer前20年全站点训练与后20年检查完成。',1)
    elif 'docs/followup_diagnostics_2026-10-28.md' not in content:
        content=content.replace('# CarbonGlobe 2026\n\n','# CarbonGlobe 2026\n\n**四项补充诊断已完成。** 见[报告](docs/followup_diagnostics_2026-10-28.md)。\n\n',1)
    readme.write_text(content,encoding='utf-8')
    paths=['README.md','docs/followup_diagnostics_2026-10-28.md','docs/biological_rules_audit_2026-10-28.md']
    subprocess.run(['git','add','--',*paths],cwd=P,check=True,capture_output=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=P,check=True,capture_output=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=P,text=True,encoding='utf-8').splitlines()
    if set(staged).issubset(set(paths)):
        subprocess.run(['git','commit','-m','Record completed chronological and biological follow-up diagnostics'],cwd=P,check=True,capture_output=True)
        summary['results_git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=P,text=True).strip()
        write_json(out/'完整补充结果.json',summary)
    print(json.dumps({'all_four_tasks_complete':True,'archive':str(archive),'archive_files_verified':len(files),'chronological_conclusion':conclusion},ensure_ascii=True))


if __name__=='__main__':main()
