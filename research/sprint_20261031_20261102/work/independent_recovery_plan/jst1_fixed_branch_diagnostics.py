"""CPU postprocessing of one completed JST1 checkpoint, with fixed branch formulas.

No torch import, training, future inference, CSV, model/weight search, or publication.
--preflight records the exploratory protocol and verifies old historical components.
Default refuses until the frozen nine-epoch suite has finalized its manifest.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
WORK=Path(__file__).resolve().parent
SUITE=CHAT/'outputs/JST1_reviewed_full_20261101_115141'
OUT=WORK/'JST1_fixed_diagnostics_20261101_115141'
PROTOCOL=WORK/'JST1_fixed_diagnostic_protocol.json'
NC1=PROJECT/'artifacts/releases/NC1_noCO2_AGB_public0084_20261101_100749'
NC_ORIGIN=CHAT/'outputs/NCO2_AGB_full_20261031_173343'
BEST085=PROJECT/'artifacts/releases/V33_height_only_public0085_20261030_133258'
CACHE=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
OLD=PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive'
EXPECTED_WORKER='9e17b935a9a6839004df364fd1367c9d9311cbebd4444ec47e85ccd3c1e0d7d7'
SEEDS=(20261026,20261027,20261028)
COUNTS={'val':338,'holdout':1000}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def mmap(p):
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    if a.flags.writeable:raise ValueError('Source array must be read-only')
    return a
def scores(p,y):
    e=(np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64'))**2
    return {'height_mse':float(e[:,0].mean()),'AGB_mse':float(e[:,1].mean()),'total_mse':float(e.mean())}


def register():
    worker=sha(SUITE/'source.py')
    if worker!=EXPECTED_WORKER:raise ValueError('Frozen JST1 source differs')
    if PROTOCOL.exists():
        protocol=read(PROTOCOL)
        if protocol['postprocess_source_sha256']!=sha(__file__):raise ValueError('Registered postprocess source changed')
        return protocol
    if (SUITE/'results.json').exists():raise RuntimeError('Refuse retrospective registration after final results')
    p={'recorded_at':now(),'suite':str(SUITE),'worker_source_sha256':worker,
       'postprocess_source_sha256':sha(__file__),
       'analysis_type':'exploratory branch diagnosis arranged after observing epoch1 and before finalized checkpoint',
       'not_blind_preregistration':True,'not_future_validation':True,
       'epoch':'the single pure-total-338-site-validation selected epoch from canonical best.pt; no per-target reselection',
       'weights_fixed_before_final_result':True,'weight_search':False,
       'formulas':{
           'J1_AGB_only':'keep NC1 height exactly; AGB=.5*clipped NC1 noCO2 tree+.5*pure JST AGB',
           'J2_height_only':'keep NC1 AGB exactly; height=.5*mean3(clipped F4 height trees)+.5*pure JST height',
           'J3_both':'.5*targetwise clipped tree vector(F4 height mean3, NC1 noCO2 AGB single tree)+.5*pure JST'},
       'all_site_all_age_evaluation':{'val_sites':338,'holdout_sites':1000,'ages':15,'endpoint_year':40},
       'already_scaled_once':True,'component_floor_before_averaging':True,'no_height_cap':True,
       'no_future_inference_or_CSV_or_best_pointer_update':True}
    write(PROTOCOL,p)
    return p


def historical_components():
    verified={}
    def checked(root,rel,index):
        p=root/rel;actual=sha(p)
        if actual!=index[rel]:raise ValueError('Changed frozen source: '+str(p))
        verified[str(p)]=actual
        return mmap(p)
    ncindex=read(NC_ORIGIN/'manifest.json')['files']
    nci=read(NC1/'manifest.json')['files']
    if sha(NC_ORIGIN/'model.txt')!=nci['noCO2_AGB_seed20261026/model.txt']:
        raise ValueError('NC1 historical model differs from official .084 archive')
    verified[str(NC_ORIGIN/'model.txt')]=nci['noCO2_AGB_seed20261026/model.txt']
    if sha(BEST085/'benchmark.json')!=read(BEST085/'manifest.json')['files']['benchmark.json']:
        raise ValueError('Original height benchmark changed')
    v33=Path(read(BEST085/'benchmark.json')['source_primary_archive'])
    vi=read(v33/'manifest.json')['files'];oi=read(OLD/'manifest.json')['files']
    ci=read(CACHE/'metadata.json')['sha256'];answer={}
    for split,n in COUNTS.items():
        target=np.asarray(checked(CACHE,split+'_target.npy',ci),dtype='float64')
        ids=np.asarray(checked(CACHE,split+'_ids.npy',ci))
        baseline=np.asarray(checked(NC_ORIGIN,split+'_candidate.npy',ncindex),dtype='float64')
        agb=np.maximum(np.asarray(checked(NC_ORIGIN,split+'_tree_raw_scaled.npy',ncindex),dtype='float64').reshape(-1),0.)
        heights=[];grus=[]
        for seed in SEEDS:
            rel=f'models/F4_seed{seed}/pooled_height_{split}.npy'
            if rel in vi:h=checked(v33,rel,vi)
            else:h=checked(v33,f'models/F4_seed{seed}/{split}_raw_scaled.npy',vi)[:,0]
            heights.append(np.maximum(np.asarray(h,dtype='float64').reshape(-1),0.))
            window='validation' if split=='val' else 'historical_check'
            rel=f'gru_history40_seed{seed}/profile_{window}_trajectory.npy'
            grus.append(np.maximum(np.asarray(checked(OLD,rel,oi)[:,-1],dtype='float64'),0.))
        tree=np.column_stack([np.mean(heights,axis=0),agb])
        gru=np.mean(grus,axis=0)
        reconstructed=.5*tree+.5*gru
        if target.shape!=(n*15,2) or baseline.shape!=target.shape or tree.shape!=target.shape:
            raise ValueError('Site-major age-major shape differs')
        np.testing.assert_array_equal(reconstructed,baseline)
        if len(np.unique(ids))!=n:raise ValueError('Repeated source site')
        if not all(np.isfinite(v).all() for v in (target,baseline,tree,gru)):
            raise ValueError('Nonfinite historical component')
        answer[split]={'truth':target,'baseline':baseline,'trees':tree,'ids':ids}
    return answer,verified


def run():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preflight',action='store_true');args=p.parse_args()
    protocol=register();components,verified=historical_components()
    if args.preflight:
        receipt={'checked_at':now(),'protocol':str(PROTOCOL),'source_sha256':sha(__file__),
           'NC1_historical_reconstruction_exact_all_rows':True,'no_training_GPU_or_future_inference':True,
           'verified_historical_sources':verified,'postprocessing_started':False}
        write(WORK/'JST1_fixed_diagnostic_preflight.json',receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k!='verified_historical_sources'},ensure_ascii=True));return
    if not (SUITE/'results.json').exists() or not (SUITE/'manifest.json').exists():
        raise RuntimeError('JST1 pending: final nine-epoch result and manifest required')
    results=read(SUITE/'results.json');progress=read(SUITE/'progress.json');index=read(SUITE/'manifest.json')['files']
    if results['status']!='complete' or results['epochs_completed']!=9 or progress['stage']!='complete':
        raise RuntimeError('Full fixed nine-epoch suite did not complete')
    for rel in ('source.py','protocol.json','history.json','best.pt','results.json','preservation_after.json'):
        if sha(SUITE/rel)!=index[rel]:raise ValueError('Changed JST1 finalization file: '+rel)
    history=read(SUITE/'history.json')
    if [x['horizon'] for x in history]!=[1,1,1,5,5,5,5,5,5]:raise ValueError('Fixed training phases changed')
    selected=min(history,key=lambda x:x['validation_0_to_40']['total_mse'])['epoch']
    if selected!=results['selected_epoch']:raise ValueError('Canonical total-validation epoch selection mismatch')
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,OUT/'source.py');shutil.copy2(PROTOCOL,OUT/'protocol.json')
    report={'created_at':now(),'analysis_protocol':protocol,'selected_epoch_all_targets':selected,
       'canonical_pure_5percent_gate':results['fixed_5percent_historical_gate_passed'],
       'NC1_exact_all_rows_reconstructed':True,'verified_sources':verified,'splits':{},
       'not_blind_or_future_validation':True,'no_candidate_priority_or_weights_selected':True,
       'future_inference_performed':False,'GPU_used':False,'CSV_generated':False}
    for split,n in COUNTS.items():
        rel=split+'_0to40_scaled.npy'
        if sha(SUITE/rel)!=index[rel]:raise ValueError('Changed final pure JST prediction')
        jst=np.asarray(mmap(SUITE/rel),dtype='float64').reshape(n*15,2)
        if not np.isfinite(jst).all() or (jst<0).any():raise ValueError('Invalid canonical final prediction')
        c=components[split];base=c['baseline'];tree=c['trees'];y=c['truth']
        both=.5*tree+.5*jst
        only_agb=base.copy();only_agb[:,1]=both[:,1]
        only_h=base.copy();only_h[:,0]=both[:,0]
        models={'NC1_official0084':base,'JST1_pure':jst,
            'J1_AGB_only':only_agb,'J2_height_only':only_h,'J3_both':both}
        np.testing.assert_array_equal(only_agb[:,0],base[:,0])
        np.testing.assert_array_equal(only_h[:,1],base[:,1])
        actual=scores(jst,y);expected=results['comparisons'][split]['JST1_0to40']
        for k,v in actual.items():np.testing.assert_allclose(v,expected[k],rtol=0,atol=1e-12)
        report['splits'][split]={'sites':n,'ages':15,'rows':n*15,'models':{}}
        base_scores=scores(base,y)
        for name,value in models.items():
            if name.startswith(('J1_','J2_','J3_')):
                file=OUT/(name+'_'+split+'.npy');np.save(file,value,allow_pickle=False)
                np.testing.assert_array_equal(mmap(file),value)
            m=scores(value,y)
            m['relative_total_MSE_change_vs_NC1']=m['total_mse']/base_scores['total_mse']-1
            m['paired_total_MSE_difference_vs_NC1']=m['total_mse']-base_scores['total_mse']
            report['splits'][split]['models'][name]=m
    write(OUT/'results.json',report)
    lines=['# JST1固定分支诊断','',
        '这是看到首轮结果后、最终权重产生前安排的探索性分析，不是盲测或未来验证。',
        f'所有目标沿用纯模型总验证误差选定的同一轮：{selected}；不重选轮次或融合权重。',
        '仅比较固定50%树模型＋50%JST，未生成未来预测或提交文件。','',
        '| 集合 | 模型 | 树高MSE | AGB MSE | 总MSE | 相对NC1总误差 |',
        '|---|---|---:|---:|---:|---:|']
    for split,s in report['splits'].items():
        for name,m in s['models'].items():
            lines.append(f"| {split} | {name} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} | {m['relative_total_MSE_change_vs_NC1']:+.2%} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'manifest.json',{'files':{p.relative_to(OUT).as_posix():sha(p)
        for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    print(json.dumps({'output':str(OUT),'selected_epoch':selected,'all_3_fixed_combinations_written':True,
        'no_GPU_training_future_inference_or_CSV':True},ensure_ascii=True))


if __name__=='__main__':run()
