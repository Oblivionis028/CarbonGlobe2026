"""Verify and archive all9 completed JST1 epochs; no GPU or submission."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse
import hashlib
import json
import shutil
import numpy as np
import torch

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
SCALE=np.array([10.90645,3.39567])
EXPECTED='9e17b935a9a6839004df364fd1367c9d9311cbebd4444ec47e85ccd3c1e0d7d7'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metric(p,y):
    m=((np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64'))**2).mean((0,1))
    return {'height_mse':float(m[0]),'AGB_mse':float(m[1]),'total_mse':float(m.mean())}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=CHAT/'outputs/JST1_reviewed_full_20261101_115141')
    ap.add_argument('--publish',action='store_true');args=ap.parse_args();run=args.run.resolve()
    assert run.is_relative_to(CHAT/'outputs')
    before=(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
    progress=read(run/'progress.json');result=read(run/'results.json');history=read(run/'history.json')
    assert progress['stage']=='complete' and progress['training_complete'] and progress['completed_epochs']==9
    assert result['status']=='complete' and result['epochs_completed']==9
    assert [r['epoch'] for r in history]==list(range(1,10))
    assert [r['horizon'] for r in history]==[1]*3+[5]*6
    assert sha(run/'source.py')==EXPECTED
    for rel,digest in read(run/'manifest.json')['files'].items():assert sha(run/rel)==digest,rel
    assert read(run/'GPU_engineering_checks.json')['worker_sha256']==EXPECTED
    assert read(run/'preservation_after.json')['original_metadata_unchanged']
    for row in history:assert row['joint_windows_seen']==52814*(41-row['horizon'])
    best=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    epoch=min(history,key=lambda r:r['validation_0_to_40']['total_mse'])['epoch']
    assert best['epoch']==result['selected_epoch']==epoch
    tail=torch.load(run/'last_epoch.pt',map_location='cpu',weights_only=True);assert tail['completed_epoch']==9
    checks={}
    for split,n in (('val',338),('holdout',1000)):
        y=np.load(CACHE/(split+'_y.npy'),mmap_mode='r',allow_pickle=False)
        truth=np.asarray(y[:,:,-1,:2],dtype='float64')/SCALE
        for origin,key in ((0,'JST1_0to40'),(20,'JST1_new_origin_20to40')):
            p=np.load(run/(split+('_0to40_scaled.npy' if origin==0 else '_20to40_scaled.npy')),mmap_mode='r',allow_pickle=False)
            assert p.shape==(n,15,2) and np.isfinite(p).all() and (p>=0).all()
            got=metric(p,truth);saved=result['comparisons'][split][key]
            for name,value in got.items():assert abs(value-saved[name])<1e-12,(split,key,name)
            checks[split+'_'+str(origin)+'to40']=got
    now=datetime.now(timezone(timedelta(hours=8)))
    summary={'checked_at':now.isoformat(timespec='seconds'),'run':str(run),'verified_complete_epochs':9,
        'train_sites':52814,'ages':15,'all40annual_transitions_retained':True,
        'selected_epoch':epoch,'recomputed_metrics':checks,
        'fivepercent_pure_history_gate_passed':result['fixed_5percent_historical_gate_passed'],
        'source_sha256':EXPECTED,'automatic_submission':False,'new_public_score':None,
        'best_pointer_unchanged':True,'publish':args.publish}
    lines=['# JST1完整年度状态模型训练结果','', '记录：'+summary['checked_at'],'',
        '当前公开最好仍为NC1的0.084；本报告不把历史误差写成排行榜成绩。', '',
        '## 是否完成','',
        '全部9轮完成：3轮单年配对、6轮五年连续预测。每轮均包含52,814个训练站点和15林龄；40个年度转移保留。单年每轮2,112,560个联合窗口，五年每轮1,901,304个联合窗口；窗口之间相关，不能当作相同数量的独立站点。', '',
        '训练用时：'+f"{result['elapsed_seconds']/60:.2f}"+'分钟；按338站点完整40年终点误差选中第'+str(epoch)+'轮。两个目标共用同一轮权重，没有按各目标另选轮次。', '',
        '## 模型做了什么','',
        '每年联合读取15种林龄的7项生态状态、实际林龄、当年全部12个月×136项环境，预测下一年。前4项结构/存量预测变化量，GPP/NPP/Rh直接预测下一年的通量；仅树高和AGB限制非负。连续预测时不读取后续真实生态状态。', '',
        '## 历史结果','', '| 集合 | 方案 | 树高MSE | AGB MSE | 总MSE |','|---|---|---:|---:|---:|']
    for split,label in (('val','验证集338站'),('holdout','历史检查1,000站')):
        for key,name in (('NC1_0to40','NC1固定基准'),('JST1_0to40','JST1完整40年'),('JST1_new_origin_20to40','JST1从第20年初态继续')):
            m=result['comparisons'][split][key]
            lines.append(f"| {label} | {name} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} |")
    lines+=['', '所有误差均按竞赛尺度计算，越小越好；20年与40年任务不同，不应直接以分数大小比较优劣。第20年起点诊断检验新站点与不同起点，训练已见相同日历年份，不能称为未来时间盲测。', '',
        '## 各轮与40步误差积累','', '| 轮次 | 连续预测步数 | 用时秒 | 40年验证总MSE |','|---:|---:|---:|---:|']
    for r in history:lines.append(f"| {r['epoch']} | {r['horizon']} | {r['epoch_seconds']:.1f} | {r['validation_0_to_40']['total_mse']:.8f} |")
    selected=history[epoch-1]['validation_0_to_40']
    lines+=['', '| 预测年份 | 验证树高MSE | 验证AGB MSE | 总MSE |','|---:|---:|---:|---:|']
    for year,m in selected['year_MSE'].items():lines.append(f"| {year} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} |")
    lines+=['', '## 核查和局限','',
        '已核对训练缓存哈希、冻结源代码和9轮完整样本计数；原始大型数组保持只读，文件大小和修改时间未改变。独立重算了两个集合、两个起点的最终H/AGB指标，差异小于1e-12。GPU工程检查通过，用于评分的H/AGB预测有限且非负。', '',
        '逐步记录7项状态的范围与漂移；没有用限幅掩盖辅助状态发散。完整数值保存在训练结果与history中。已保存权重、优化器、随机状态和进度快照；当前没有自动续训接口。', '',
        '原先登记的纯模型门槛：两个整体历史集合较NC1至少降低5% MSE。结果：'+('通过。' if result['fixed_5percent_historical_gate_passed'] else '未通过。这只描述指定历史门槛，不等于知道未来排行榜分数。'), '',
        '固定树模型组合与单独H/AGB分支另作探索诊断；不据此重选本模型的轮次或搜索融合权重。正式未来推理与提交文件需要结合这些证据再决定。本发布不自动生成或提交Kaggle文件。', '']
    report=CHAT/'outputs/JST1_full_result_20261101.md';report.write_text('\n'.join(lines),encoding='utf-8')
    if args.publish:
        archive=PROJECT/'artifacts/releases'/('JST1_joint_state_full_'+now.strftime('%Y%m%d_%H%M%S'))
        archive.mkdir(parents=True,exist_ok=False);shutil.copytree(run,archive/'training')
        shutil.copy2(__file__,archive/'publication_source.py')
        shutil.copy2(report,archive/'完整训练报告.md')
        log=CHAT/'outputs/JST1_training_launch_20261101_1151.log'
        if log.exists():shutil.copy2(log,archive/'training_console.log')
        write(archive/'verification.json',summary)
        write(archive/'manifest.json',{'created_at':summary['checked_at'],'contains_raw_data':False,
            'files':{p.relative_to(archive).as_posix():sha(p) for p in archive.rglob('*') if p.is_file()}})
        for rel,digest in read(archive/'manifest.json')['files'].items():assert sha(archive/rel)==digest
        dest=PROJECT/'docs/JST1_full_2026-11-01.md';shutil.copy2(report,dest)
        summary.update(archive=str(archive),project_report=str(dest))
        p=CHAT/'outputs/24小时冲刺_当前任务.json';stage=read(p)
        stage.update(training_active=False,active_training=None,JST1_status='full9epochs_complete_archived',
            JST1_archive=str(archive),JST1_report=str(dest),JST1_selected_epoch=epoch)
        write(p,stage)
    assert before==(CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json').read_bytes()
    write(CHAT/'outputs/JST1_full_completion_verification.json',summary)
    print(json.dumps(summary,ensure_ascii=True))

if __name__=='__main__':main()
