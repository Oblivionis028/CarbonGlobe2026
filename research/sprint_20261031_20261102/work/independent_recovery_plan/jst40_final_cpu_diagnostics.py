"""Validate finalized JST40 and reconstruct the three previously fixed branches.

CPU only. No inference, training, future arrays, CSV, project writes or submission.
This supplemental diagnostic was requested after two PhaseB epochs were observed;
it is exploratory, not blind preregistration. Epoch and weights are never searched.
"""
from __future__ import annotations
from datetime import datetime,timezone,timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
import torch

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
WORK=Path(__file__).resolve().parent
SUITE=CHAT/'outputs/JST40_full_20261101_120254'
OUT=CHAT/'outputs/JST40_final_CPU_diagnostics_20261101_120254'
PROTOCOL=WORK/'JST40_final_diagnostic_protocol.json'
SOURCE_SHA='addf5fdc2bd80b2aa8eb8fea4a2c46ddff1e83ab159176dd42ae6adeca0d181c'
PARENT_SHA='9e17b935a9a6839004df364fd1367c9d9311cbebd4444ec47e85ccd3c1e0d7d7'
PARENT_WEIGHT_SHA='2cef62c6db1ff4432b7dec02cb5888ac2a2fd0234d7d2818e865774bf66f1aa1'
SCALE=np.array([10.90645,3.39567],dtype='float64')


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    if a.flags.writeable:raise ValueError('Expected read-only source array')
    return a
def metric(p,y):
    e=(np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64'))**2
    return {'height_mse':float(e[:,0].mean()),'AGB_mse':float(e[:,1].mean()),'total_mse':float(e.mean())}


def main():
    if not PROTOCOL.exists():
        write(PROTOCOL,{'recorded_at':now(),'suite':str(SUITE),'postprocess_source_sha256':sha(__file__),
            'exploratory_after_two_PhaseB_epochs_observed':True,'not_blind_preregistration':True,
            'formulas_reused_from_JST1':{'J1_AGB_only':'NC1 H unchanged; .5 NC1 noCO2 AGB tree + .5 JST40 AGB',
             'J2_H_only':'.5 mean3 F4 H trees + .5 JST40 H; NC1 AGB unchanged',
             'J3_both':'.5 fixed targetwise tree vector + .5 JST40'},
            'same_pure_total_val_selected_epoch_for_all_targets':True,'no_weight_or_epoch_search':True,
            'truth':'original Y40 cast float64 then divided by official SCALE once',
            'no_future_prediction_CSV_or_automatic_candidate_selection':True})
    protocol=read(PROTOCOL)
    if protocol['postprocess_source_sha256']!=sha(__file__):raise ValueError('Diagnostic source changed')
    if not (SUITE/'manifest.json').exists() or not (SUITE/'results.json').exists():
        print(json.dumps({'status':'pending','protocol':str(PROTOCOL),'no_training_or_GPU':True}));return
    result=read(SUITE/'results.json');progress=read(SUITE/'progress.json');index=read(SUITE/'manifest.json')['files']
    if result['status']!='complete' or not result['training_complete'] or result['epochs_completed']!=5 or progress['stage']!='complete':
        raise RuntimeError('Refuse incomplete/budget-stopped PhaseB')
    for rel,h in index.items():
        if sha(SUITE/rel)!=h:raise ValueError('Changed PhaseB artifact: '+rel)
    if index['source.py']!=SOURCE_SHA or index['parent_source.py']!=PARENT_SHA:
        raise ValueError('Frozen worker/parent source identity differs')
    parent=result['parent'];parent_path=Path(parent['suite'])
    if parent['source_sha256']!=PARENT_SHA or parent['warmstart_best_pt_sha256']!=PARENT_WEIGHT_SHA:
        raise ValueError('Warmstart provenance differs')
    if sha(parent_path/'source.py')!=PARENT_SHA or sha(parent_path/'best.pt')!=PARENT_WEIGHT_SHA:
        raise ValueError('Original warmstart changed')
    history=read(SUITE/'history.json')
    if [r['epoch'] for r in history]!=[1,2,3,4,5]:raise ValueError('Five complete epochs required')
    for r in history:
        for key,value in {'sites':52814,'age_trajectories':792210,'joint_transitions':2112560,'age_transitions':31688400}.items():
            if r[key]!=value:raise ValueError('Incomplete site/age/transition coverage')
    selected=min(history,key=lambda r:r['validation_0_to_40']['total_mse'])['epoch']
    checkpoint=torch.load(SUITE/'best.pt',map_location='cpu',weights_only=True)
    if selected!=result['selected_epoch'] or checkpoint['epoch']!=selected or checkpoint['source_sha256']!=SOURCE_SHA or checkpoint['parent']!=parent:
        raise ValueError('One shared pure-total-validation epoch/provenance mismatch')
    for tensor in checkpoint['state_dict'].values():
        if tensor.device.type!='cpu' or not torch.isfinite(tensor).all():raise ValueError('Invalid CPU-loaded weights')
    for p,metadata in read(SUITE/'original_metadata_before.json').items():
        st=Path(p).stat()
        if metadata!={'size':st.st_size,'mtime_ns':st.st_mtime_ns}:raise ValueError('Original source metadata changed')
    preservation=read(SUITE/'preservation_after.json')
    if not all(preservation[k] for k in ('original_metadata_unchanged','parent_source_and_selected_weights_unchanged')):
        raise ValueError('Source preservation check failed')
    helper_path=WORK/'jst1_fixed_branch_diagnostics.py'
    if sha(helper_path)!='86973bdae844bcbd60626ff7f15964335c177ace0cea08ac7c7db5195b7a5971':
        raise ValueError('Original historical component helper changed')
    spec=importlib.util.spec_from_file_location('fixed_jst_components',helper_path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    comp,verified=helper.historical_components()
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py');shutil.copy2(PROTOCOL,OUT/'protocol.json')
    report={'checked_at':now(),'suite':str(SUITE),'suite_source_sha256':SOURCE_SHA,
        'checkpoint_sha256':index['best.pt'],'parent':parent,'selected_common_epoch':selected,
        'all5epochs_full52814sites15ages40years':True,'all_source_manifest_files_verified':len(index),
        'original_metadata_and_parent_unchanged':True,'historical_components_NC1_reconstruction_exact':True,
        'exploratory_after_two_epochs_not_blind':True,'verified_historical_sources':verified,
        'verification_scope':'saved CUDA output arrays, CPU-loaded checkpoint identity, exact branch reconstruction and float64 metric recalculation; no CPU replay of CUDA inference',
        'GPU_used':False,'training_or_future_inference_or_CSV_performed':False,'splits':{}}
    for split,n in {'val':338,'holdout':1000}.items():
        p=helper.CACHE/(split+'_y.npy');md=read(helper.CACHE/'metadata.json')['sha256']
        if sha(p)!=md[p.name]:raise ValueError('Original Y source hash differs')
        y=np.asarray(mmap(p)[:,:,-1,:2],dtype='float64').reshape(-1,2)/SCALE
        jst=np.asarray(mmap(SUITE/(split+'_0to40_scaled.npy')),dtype='float64').reshape(n*15,2)
        if not np.isfinite(jst).all() or (jst<0).any():raise ValueError('Invalid finalized pure endpoint')
        c=comp[split];base=c['baseline'];both=.5*c['trees']+.5*jst
        a=base.copy();a[:,1]=both[:,1]
        h=base.copy();h[:,0]=both[:,0]
        np.testing.assert_array_equal(a[:,0],base[:,0]);np.testing.assert_array_equal(h[:,1],base[:,1])
        actual=metric(jst,y)
        for k,v in actual.items():np.testing.assert_allclose(v,result['comparisons'][split]['JST40_0to40'][k],rtol=0,atol=1e-12)
        baseline=metric(base,y)
        for k,v in baseline.items():np.testing.assert_allclose(v,result['comparisons'][split]['NC1_0to40'][k],rtol=0,atol=1e-12)
        models={'NC1_official0084':base,'JST40_pure':jst,'J1_AGB_only':a,'J2_H_only':h,'J3_both':both}
        report['splits'][split]={'sites':n,'ages':15,'rows':n*15,'models':{}}
        for name,value in models.items():
            if name!='NC1_official0084':
                dest=OUT/(name+'_'+split+'.npy');np.save(dest,value,allow_pickle=False)
                np.testing.assert_array_equal(mmap(dest),value)
            scores=metric(value,y);scores['relative_total_MSE_change_vs_NC1']=scores['total_mse']/baseline['total_mse']-1
            scores['paired_total_MSE_difference_vs_NC1']=scores['total_mse']-baseline['total_mse']
            report['splits'][split]['models'][name]=scores
    report['descriptive_comparisons_not_public_score_predictions']={}
    for name in ('JST40_pure','J1_AGB_only','J2_H_only','J3_both'):
        global_better=all(report['splits'][s]['models'][name]['total_mse']<report['splits'][s]['models']['NC1_official0084']['total_mse'] for s in report['splits'])
        target_safe=all(report['splits'][s]['models'][name][k]<=report['splits'][s]['models']['NC1_official0084'][k] for s in report['splits'] for k in ('height_mse','AGB_mse'))
        report['descriptive_comparisons_not_public_score_predictions'][name]={'both_global_sets_improve':global_better,'neither_target_worsens_on_either_set':target_safe}
    write(OUT/'results.json',report)
    lines=['# JST40最终CPU核验与固定分支诊断','',
        '本补充诊断在已查看前两轮结果后安排，不是盲预注册，也不是未来真值验证。',
        f'统一使用纯模型总验证误差选定的第{selected}轮；三种分支公式沿用JST1，不搜索权重。',
        '已核对全部5轮完整站点、林龄和时间计数、权重来源、原始文件保护记录及全部封存哈希。',
        '仅重算保存的预测和融合结果，未重放CUDA推理、生成未来预测或提交文件。','',
        '| 集合 | 模型 | 树高MSE | AGB MSE | 总MSE | 相对NC1总误差 |','|---|---|---:|---:|---:|---:|']
    for split,value in report['splits'].items():
        for name,m in value['models'].items():
            lines.append(f"| {split} | {name} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} | {m['relative_total_MSE_change_vs_NC1']:+.2%} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'manifest.json',{'files':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    print(json.dumps({'status':'complete_verified','output':str(OUT),'selected_epoch':selected,
       'comparisons':report['descriptive_comparisons_not_public_score_predictions'],'GPU_used':False},ensure_ascii=True))


if __name__=='__main__':main()
