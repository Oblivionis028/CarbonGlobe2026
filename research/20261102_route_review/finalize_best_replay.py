"""Publish the completed frozen replay audit; preserve the actual public best."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=ROOT/'outputs/LB3_historical_replay_20261102'
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    best=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=best.read_bytes()
    r=read(OUT/'results.json');checks=read(OUT/'future_reconstruction_checks.json')
    assert set(r['synthetic_R2_control'])=={'val','holdout'}
    ids={s:np.load(CACHE/(s+'_ids.npy'),mmap_mode='r') for s in ['train','val','holdout']}
    assert [len(ids[s]) for s in ids]==[52814,338,1000]
    for a,b in [('train','val'),('train','holdout'),('val','holdout')]:
        assert len(np.intersect1d(ids[a],ids[b]))==0
    meta=read(CACHE/'metadata.json')
    verified={}
    for split in ids:
        for suffix in (['ids.npy'] if split=='train' else ['ids.npy','target.npy','y.npy','features.npy']):
            name=split+'_'+suffix;digest=sha(CACHE/name)
            assert digest==meta['sha256'][name],name
            verified[name]=digest
    write(OUT/'split_and_cache_checks.json',{'counts':{s:len(v) for s,v in ids.items()},
        'pairwise_disjoint':True,'verified_against_cache_manifest':verified})
    lines=['# 0.064版本复查：历史验证为什么没能筛出更好的候选','',
        '本次没有训练新模型，没有生成提交CSV，也没有上传。当前正式公榜最佳仍为LB3的0.064，0.051目标尚未达到。', '',
        '复查得到的主要结论是：最近三个候选在现有历史检查中都优于LB3，实际公榜却全部退步。因此，这套历史检查不足以单独决定下一次提交。这个结果还不能确定未来误差的具体来源。','',
        '## 检查怎样进行','',
        '固定LB3原有权重和逐成员负值置零、再融合、最后置零的顺序。先用已保存的真实测试预测重建LB3，最大数值差为'
        f"{checks['LB3_max_abs_difference']:.3g}，仅为浮点求和量级。各有效成员的未来预测均已逐值核对。",'',
        '历史数据分两种方式检查。第一种直接使用CG原始初态，只用于了解历史环境内的表现。第二种先按经验R2公式编码历史初态，再依照各成员实际规则原样读取、还原两项或还原七项，尽可能复现提交时的输入处理。这两种结果不能混为一谈。','',
        '第二种是有真实历史标签的模拟检查，但以R2公式成立为前提；它并不证明主办方使用了这个公式，也不是未来或私榜成绩。输入编码使用双精度、各模型入口转单精度，未额外模拟测试文件保存时可能存在的量化误差。','',
        '七个旧GRU分别复跑了338个验证站点和1000个历史检查站点。每个模型先用原始初态重跑前32个站点，与其原保存预测逐元素一致，再计算完整编码对照。旧LightGBM也核对了原始输入的重载预测。模型权重和标准化统计均未重训。','',
        '## 固定候选的实际比较','',
        '所有本地指标均为已按比赛常数缩放后的树高、AGB两项平均MSE，越低越好。未再次除以缩放常数。下表使用第二种模拟检查；它与公榜处于不同数据环境，数值大小不能直接换算。','',
        '| 版本 | 338站点模拟MSE | 1000站点模拟MSE | 实际公榜MSE |',
        '|---|---:|---:|---:|']
    scores={'LB3':.064,'LB4':.066,'LB5':.065,'LB6':.068}
    for n,s in scores.items():
        lines.append(f"| {n} | {r['synthetic_R2_control']['val'][n]['MSE']:.8f} | {r['synthetic_R2_control']['holdout'][n]['MSE']:.8f} | {s:.3f} |")
    lines += ['', 'LB4加入XGBoost并同时改变两个目标；LB5只保留其中AGB的变化；LB6加入15%的DHT1。LB4与LB6的历史树高和AGB误差均改善；LB5的树高保持LB3不变，仅AGB误差改善。三个版本的公榜总误差均增加。公榜只有合并成绩，无法据此精确拆出每一项公榜误差。','',
        '## LB3自身的误差','',
        '| 检查 | 站点数 | 树高MSE | AGB MSE | 平均MSE |','|---|---:|---:|---:|---:|']
    for kind,label in [('raw_history','原始历史输入'),('synthetic_R2_control','按成员规则处理的R2模拟输入')]:
        for split,count in [('val',338),('holdout',1000)]:
            m=r[kind][split]['LB3']
            lines.append(f"| {label} | {count} | {m['height_MSE']:.8f} | {m['AGB_MSE']:.8f} | {m['MSE']:.8f} |")
    lines += ['',
        '模拟输入下误差变大，说明这些输入规则能明显影响历史预测。但LB3的不同输入成员及负权重是当前已提交融合的一部分，不能仅凭这张表把它认定为代码错误，或认定统一输入后未来就会改善。原始历史输入下LB3也优于旧NC1对照；此前用NC1比较新成员，确实没有完整回答“是否优于当前最佳”。','',
        '## 接下来的判断顺序','',
        '1. 先核查哪些可见输入差异会改变候选排序：未来环境变量的范围、初态处理、林龄组。使用现有预测和已知历史标签，分别检查；不把测试预测的零值率直接当错误率。',
        '2. 复用已经完成的时间外推实验，检查是否能比普通历史留站点验证更好地识别这三次退步。1000站点检查已经多次被查看，属于重复使用的检查集，不再称为未接触的最终测试集。',
        '3. 若仍不能解释候选排序，优先保留0.064，停止仅凭历史总分或公榜公式的微小估算收益推荐提交。需要新训练时，先说明要验证的假设和失败后的停止条件。', '',
        '当前没有新候选达到可推荐提交的证据要求。上次官方查询为11月2日12:35，剩余两次提交；本次未消耗。不能承诺0.051或冠军。','',
        '## 可复核文件','',
        '- `results.json`：逐目标、逐林龄、逐成员误差。',
        '- `future_reconstruction_checks.json`：实际测试预测重建核对。',
        '- `source_provenance.json`：已使用预测和旧模型的路径与SHA-256。',
        '- `split_and_cache_checks.json`：三组站点互不重叠、关键历史缓存哈希核对。',
        '- `*_synthetic_*.npy`：本次模拟检查生成的预测，仅为分析缓存。','',
        '工程记录：极小通量在双精度仿射变换回转后出现一次约5.2×10⁻¹⁸的数值差。检查改为明确的浮点容差，未改动初态值、生态标签或模型；不能把这次数值断言失败解释为原始数据损坏。','']
    report=OUT/'LB3_复查结论.md';report.write_text('\n'.join(lines),encoding='utf-8')
    for name in ['replay_best_historical.py','finalize_best_replay.py']:
        shutil.copy2(ROOT/'work'/name,OUT/name)
    archive=PROJECT/'artifacts/releases/LB3_historical_replay_20261102'
    if archive.exists():raise FileExistsError('Audit release already exists; preserve it')
    shutil.copytree(OUT,archive)
    manifest={p.relative_to(archive).as_posix():sha(p) for p in sorted(archive.rglob('*')) if p.is_file()}
    write(archive/'manifest.json',{'created_at':datetime.now().astimezone().isoformat(timespec='seconds'),'files':manifest,
        'new_training':False,'new_submission':False,'new_public_score':None})
    for name,digest in manifest.items():assert sha(archive/name)==digest
    doc=PROJECT/'docs/LB3_historical_replay_2026-11-02.md'
    assert not doc.exists(),'Preserve existing audit report'
    shutil.copy2(report,doc)
    pointer=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(pointer)
    state.update({'updated_at':datetime.now().astimezone().isoformat(timespec='seconds'),
        'LB3_historical_replay_status':'complete_no_new_training_or_submission',
        'LB3_historical_replay_report':str(doc),'LB3_historical_replay_archive':str(archive),
        'candidate_selection_finding':'LB4/LB5/LB6 improve historical control yet worsen actual public MSE',
        'training_active':False,'active_training':None,'next_manual_submission':None,
        'reserve_remaining_submissions':True})
    write(pointer,state)
    assert before==best.read_bytes()
    record={'report':str(doc),'archive':str(archive),'files_verified':len(manifest),
            'best_pointer_unchanged':True,'new_training':False,'new_CSV':False,'uploaded':False}
    write(OUT/'publication.json',record)
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':main()
