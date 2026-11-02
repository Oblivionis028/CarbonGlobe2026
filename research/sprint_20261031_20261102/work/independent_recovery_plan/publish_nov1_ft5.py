"""Read Nov1 actual results; --publish seals completed FT5 only.

Default writes a workspace preview. Pending FT5 explicitly refuses publishing.
No training, CUDA calls, submissions, weight selection, or best-pointer updates.
Project writes are made only by an explicit --publish call from the root agent.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
WORK=Path(__file__).resolve().parent
DEFAULT_FT=CHAT/'outputs/GRU_CO2_FT5_full_20261101_103009'
NC1=PROJECT/'artifacts/releases/NC1_noCO2_AGB_public0084_20261101_100749'
NC_ORIGIN=CHAT/'outputs/NCO2_AGB_full_20261031_173343'
NC3_ASSEMBLY=CHAT/'outputs/NC3_full_20261101_101209/assembly'
NCW5=PROJECT/'artifacts/releases/NCW5_site_weight_full_20261101_102803'
BEST_POINTER=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json'
NAMES=('unmasked_AGB_only','CO2_ignored_AGB_only','CO2_ignored_both')
COUNTS={'val':338,'holdout':1000,'future':12342}
AGES=(1,10,20,30,50,70,100,150,200,250,300,350,400,450,500)
FIXED_GROUPS=WORK/'matched_site_historical_validation.json'


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def load(p):return np.load(p,mmap_mode='r',allow_pickle=False)


def normalized_metric(value):
    targets=value.get('target_mse')
    if targets is None:targets=[value['height_mse'],value.get('AGB_mse',value.get('agb_mse'))]
    return {'height_mse':float(targets[0]),'AGB_mse':float(targets[1]),'total_mse':float(value['total_mse'])}


def metric(prediction,truth):
    error=np.asarray(prediction,dtype='float64')-np.asarray(truth,dtype='float64')
    return {'height_mse':float((error[:,0]**2).mean()),'AGB_mse':float((error[:,1]**2).mean()),
            'total_mse':float((error**2).mean())}


def fixed_matched_analysis(ft,cfg):
    """Use the old exact membership; never derive a new group from FT outcomes."""
    old=read(FIXED_GROUPS);origin_index=read(NC_ORIGIN/'manifest.json')['files']
    members={s:old['splits'][s]['matched_global_site_ids'] for s in ('val','holdout')}
    answer={'membership_source':str(FIXED_GROUPS),'membership_source_sha256':sha(FIXED_GROUPS),
        'fixed_global_site_ids':members,
        'membership_only_sha256':hashlib.sha256(json.dumps(members,sort_keys=True).encode()).hexdigest(),
        'analysis_type':'post-training descriptive analysis of previously fixed input-only groups',
        'previously_inspected_sets':True,'new_group_selection_performed':False,
        'groups_used_to_select_epoch_or_weight':False,'not_blind_or_future_validation':True,
        'no_public_score_prediction':True,'splits':{}}
    for split,n in (('val',338),('holdout',1000)):
        ids=np.asarray(load(Path(cfg['cache'])/(split+'_ids.npy')))
        selected=np.isin(ids,np.asarray(members[split],dtype='int64'))
        if int(selected.sum())!={'val':50,'holdout':100}[split]:raise ValueError('Fixed matched count changed')
        np.testing.assert_array_equal(np.sort(ids[selected]),np.sort(members[split]))
        truth=np.asarray(load(Path(cfg['cache'])/(split+'_target.npy')),dtype='float64')
        bp=NC_ORIGIN/(split+'_candidate.npy')
        if sha(bp)!=origin_index[bp.name]:raise ValueError('Historical NC1 baseline changed')
        baseline=np.asarray(load(bp),dtype='float64')
        models={'NC1_official0084':baseline,**{name:np.asarray(load(ft/(name+'_'+split+'.npy')),dtype='float64') for name in NAMES}}
        groups={'all':np.ones(n,dtype=bool),'static_matched_to_K':selected,'remaining_historical_sites':~selected}
        answer['splits'][split]={}
        for group,mask in groups.items():
            g={'sites':int(mask.sum()),'rows':int(mask.sum()*15),'models':{}}
            target=truth.reshape(n,15,2)[mask].reshape(-1,2)
            base=baseline.reshape(n,15,2)[mask].reshape(-1,2)
            be=(base-target)**2
            for name,prediction in models.items():
                pred=prediction.reshape(n,15,2)[mask].reshape(-1,2)
                scores=metric(pred,target);difference=(pred-target)**2-be
                scores.update(paired_total_MSE_difference_vs_NC1=float(difference.mean()),
                    paired_height_MSE_difference_vs_NC1=float(difference[:,0].mean()),
                    paired_AGB_MSE_difference_vs_NC1=float(difference[:,1].mean()),
                    relative_total_MSE_change_vs_NC1=float(((pred-target)**2).mean()/be.mean()-1),
                    fraction_sites_lower_total_error=float(np.mean(difference.reshape(-1,15,2).mean((1,2))<0)))
                g['models'][name]=scores
            answer['splits'][split][group]=g
    return answer


def candidates_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=['id','height','agb']:raise ValueError('Wrong CSV columns')
        rows=list(reader)
    return [r['id'] for r in rows],np.array([[float(r['height']),float(r['agb'])] for r in rows]),[r['height'] for r in rows]


def static_phase(ft):
    anchor=read(NC1/'benchmark.json')
    if anchor['public_score']!=.084 or anchor['official_submission_reference']!=57857279:raise ValueError('Fixed NC1 receipt differs')
    if sha(NC1/'candidates'/anchor['filename'])!=anchor['CSV_sha256']:raise ValueError('NC1 candidate differs')
    nc3=read(NC3_ASSEMBLY/'results.json');weighted=read(NCW5/'results.json')
    if nc3['status']!=weighted['status'] or nc3['status']!='complete':raise ValueError('Prior tree comparisons incomplete')
    table={}
    for split in ('val','holdout'):
        table[split]={
            'NC1_official0084':normalized_metric(nc3['comparisons'][split]['NC1_official0084']),
            'NC3':normalized_metric(nc3['comparisons'][split]['NC3_three_NC_trees']),
            'NCW5':normalized_metric(weighted['comparisons'][split]['all']['weighted_model'])}
    progress=read(ft/'progress.json') if (ft/'progress.json').exists() else {'stage':'not_found'}
    complete=(ft/'results.json').exists() and read(ft/'results.json').get('status')=='complete' and progress.get('status')=='complete' and (ft/'manifest.json').exists()
    return {'created_at':now(),'fixed_official_baseline':{'score':.084,'reference':57857279,'archive':str(NC1),
                'candidate_sha256':anchor['CSV_sha256']},
            'current_best_pointer_snapshot':read(BEST_POINTER),
            'FT_status':'complete' if complete else 'pending','FT_progress':progress,'FT_output':str(ft),
            'historical_global':table,'prior_NC3_publication':read(NC3_ASSEMBLY/'publication.json'),
            'prior_NCW5_archive':str(NCW5),'NCW5_results_sha256':sha(NCW5/'results.json'),
            'no_public_score_assigned_to_new_candidates':True,'best_pointer_updated':False,
            'automatic_submission':False,'no_weight_or_epoch_selection_by_this_script':True}


def check_complete_ft(ft,summary):
    if summary['FT_status']!='complete':raise RuntimeError('FT5仍为pending；拒绝发布或把中途训练当作完成')
    result=read(ft/'results.json');protocol=read(ft/'protocol.json');cfg=read(ft/'config.json')
    progress=read(ft/'progress.json')
    if result.get('epochs_run')!=5 or progress.get('completed_epochs')!=5 or progress.get('budget_stopped') is not False:
        raise ValueError('FT5 did not finish all five registered epochs')
    if set(result['candidates'])!=set(NAMES):raise ValueError('Exactly the3 registered candidates are required')
    if protocol['baseline_public_score']!=.084 or protocol['epochs_max']!=5:raise ValueError('Unexpected FT5 protocol')
    if protocol['train_sites']!=52814 or protocol['train_ages']!=15 or protocol['years']!=40:raise ValueError('FT5 scope differs')
    if not result.get('current_baseline_remains_fixed_NC1') or result.get('automatic_submission'):raise ValueError('Baseline or submission policy differs')
    for rel,expected in read(ft/'source_sha256.json').items():
        if sha(ft/rel)!=expected:raise ValueError('FT frozen code changed: '+rel)
    for rel,expected in read(ft/'manifest.json')['files'].items():
        if sha(ft/rel)!=expected:raise ValueError('Completed FT artifact changed: '+rel)
    if sha(ft/'normalization.npz')!=protocol['normalization_sha256']:raise ValueError('Normalization differs')
    ncindex=read(NC1/'manifest.json')['files']
    def checked(root,rel,index):
        if sha(root/rel)!=index[rel]:raise ValueError('Immutable source changed: '+str(root/rel))
        return np.asarray(load(root/rel),dtype='float64')
    sample=Path(cfg['test_dir'])/'sample_submission.csv'
    sample_ids,_,_=candidates_csv(sample)
    expected_ids=[f'{scene}_{site}_{age}' for scene in ('ssp126','ssp585') for site in range(6171) for age in AGES]
    if sample_ids!=expected_ids:raise ValueError('Scenario/site/age ordering differs')
    anchorfile=NC1/'candidates'/read(NC1/'benchmark.json')['filename']
    anchor_ids,anchor_values,anchor_text=candidates_csv(anchorfile)
    if anchor_ids!=sample_ids:raise ValueError('NC1 order differs from sample')
    oldgrus=[np.maximum(checked(NC1,f'gru_history40_seed{seed}/profile_future_raw_scaled.npy',ncindex),0.) for seed in (20261026,20261027,20261028)]
    heights=[np.maximum(checked(NC1,f'lgb_seed{seed}/height_future_raw_scaled.npy',ncindex).reshape(-1),0.) for seed in (20261026,20261027,20261028)]
    htree=np.mean(heights,axis=0)
    ntree=np.maximum(checked(NC1,'noCO2_AGB_seed20261026/future_tree_raw_scaled.npy',ncindex),0.)
    canonical=np.stack([.5*htree+.5*np.mean(oldgrus,axis=0)[:,0],.5*ntree+.5*np.mean(oldgrus,axis=0)[:,1]],axis=1)
    np.testing.assert_array_equal(canonical,anchor_values)
    members={}
    for logical,arm in (('unmasked','control'),('CO2_ignored','profile')):
        raw=np.asarray(load(ft/(logical+'_future_raw_scaled.npy')),dtype='float32')
        native=load(ft/'gru_history40_seed20261026'/(arm+'_future_raw_scaled.npy'))
        np.testing.assert_array_equal(raw,native)
        members[logical]=np.maximum(raw.astype('float64'),0.)
    reconstruct={}
    for logical in members:
        mean=np.mean([members[logical],oldgrus[1],oldgrus[2]],axis=0)
        both=np.stack([.5*htree+.5*mean[:,0],.5*ntree+.5*mean[:,1]],axis=1)
        only=anchor_values.copy();only[:,1]=both[:,1]
        reconstruct[logical+'_AGB_only']=only
        if logical=='CO2_ignored':reconstruct['CO2_ignored_both']=both
    checks={}
    for name in NAMES:
        record=result['candidates'][name];file=Path(record['file']).resolve()
        if not file.is_relative_to(ft.resolve()) or sha(file)!=record['sha256']:raise ValueError('Candidate location or hash differs')
        ids,values,height_text=candidates_csv(file)
        if ids!=sample_ids or values.shape!=(185130,2):raise ValueError('CSV rows/order differ')
        if not np.isfinite(values).all() or (values<0).any():raise ValueError('Nonfinite or negative candidate')
        stored=np.asarray(load(ft/(name+'_future.npy')),dtype='float64')
        np.testing.assert_array_equal(stored,values)
        np.testing.assert_array_equal(reconstruct[name],values)
        if name.endswith('AGB_only'):np.testing.assert_array_equal(values[:,0],anchor_values[:,0])
        checks[name]={'file':str(file),'sha256':sha(file),'rows':185130,'sample_order_exact':True,
            'CSV_NPY_exact':True,'independent_frozen_components_reconstruction_exact':True,
            'height_exact_NC1':bool(np.array_equal(values[:,0],anchor_values[:,0])),
            'height_text_exact_NC1':height_text==anchor_text,'finite_nonnegative':True,
            'already_scaled_once':True,'H35_cap_applied':False,'public_score':None}
    for split in ('val','holdout'):
        truth=np.asarray(load(Path(cfg['cache'])/(split+'_target.npy')),dtype='float64')
        for name in (*NAMES,'unmasked_pure','CO2_ignored_pure'):
            stored=result['comparisons'][split][name]
            if name.endswith('_pure'):
                logical=name[:-5];values=np.maximum(np.asarray(load(ft/(logical+'_'+split+'_raw_scaled.npy')),dtype='float64'),0.)
            else:values=np.asarray(load(ft/(name+'_'+split+'.npy')),dtype='float64')
            actual=metric(values,truth);claimed=normalized_metric(stored)
            np.testing.assert_allclose(list(actual.values()),list(claimed.values()),rtol=0,atol=1e-12)
            summary['historical_global'][split]['FT5_'+name]=actual
        base=normalized_metric(result['comparisons'][split]['NC1_public0084'])
        np.testing.assert_allclose(list(base.values()),list(summary['historical_global'][split]['NC1_official0084'].values()),rtol=0,atol=1e-12)
    summary.update(FT_status='complete_verified',FT_completed_epochs=result.get('epochs_run'),
        FT_budget_stopped=result.get('fine_tuning_budget_stopped',False),
        FT_candidate_checks=checks,FT_result_sha256=sha(ft/'results.json'),
        source_policy={'control':'normalize original136 climate channels; real37-value profile',
                       'CO2_ignored':'normalize original climate FIRST; clone; set raw channel positions8:32 to0; real37-value profile',
                       'mask_is_not_saved_in_plain_state_dict':True,'masked_state_dict_requires_policy_loader':True,
                       'mask_applies_only_to_new_seed26_member':True,'old_GRU27_28_unmasked':True,
                       'checkpoint_selection':'AGB endpoint MSE of338 validation sites; no holdout selection',
                       'old_pretrain_selection_differed':'old frozen training selected total H/AGB endpoint MSE',
                       'paired_control_vs_masked_is_the_CO2_policy_comparison':True,
                       'candidate_new_member_contribution':'one sixth of affected final target; tree half unchanged',
                       'initial_R2_officially_confirmed':False})
    summary['FT_fixed_matched_analysis']=fixed_matched_analysis(ft,cfg)
    return result


def report_text(summary):
    anchor=summary['fixed_official_baseline'];best=summary['current_best_pointer_snapshot']
    lines=['# 11月1日阶段结果：树模型对照与GRU全量微调','',
        '记录：'+summary['created_at'],'',
        '本轮固定官方基准为NC1，公开成绩0.084，提交编号57857279。发布时当前最好记录为'+str(best['public_score'])+'；本脚本不更改最好模型或Kaggle最终选择。新增候选的历史误差不能当公开成绩，真实未来效果须由用户手动评分确认。','',
        '## 已完成的树模型对照','',
        'NC3增加去CO2的27、28种子，与26种子求固定均值；NCW5只给静态输入对应K来源的训练站点固定5:1权重，再归一到均值1。每个树模型均包含52,814站点、15林龄、40年终点。其余站点和原始数据保留。','',
        'NCW5相对NC1的全局历史误差降低，但匹配历史检查100站点约恶化4.29%，匹配验证50站点约降低0.89%。保留方向不一致的结果，不根据小组成绩重选权重。','',
        '## 历史总表','',
        '所有值为按竞赛尺度处理后的历史MSE，越小越好。FT5若尚未完成，只显示pending，不填写中途值为最终结果。','',
        '| 集合 | 模型/固定组合 | 树高MSE | AGB MSE | 总MSE |','|---|---|---:|---:|---:|']
    for split,models in summary['historical_global'].items():
        for name,m in models.items():
            lines.append(f"| {split} | {name} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} |")
    lines += ['', '## FT5状态与推理约定','', '状态：'+summary['FT_status']+'。']
    if summary['FT_status']=='complete_verified':
        lines += ['实际完成轮数：'+str(summary['FT_completed_epochs'])+'；原定上限5轮，预算30分钟。两组从同一个已封存种子26的完整40年GRU权重开始，使用全部52,814站点、15林龄和40年轨迹做低学习率续训，不是从头重训。','',
            '两组使用相同原始输入、真实37项初态信息、样本顺序和新AdamW。普通组保留136项归一化环境；遮蔽组在按原统计归一化后，将第8—31列置0。训练、验证、未来推理始终执行同一政策。不能在原始物理值上先置0，也不能只加载遮蔽组state_dict后按普通ProfileGRU推理。','',
            '本发布附带inference_policy.py，加载时必须明确control或CO2_ignored。旧GRU27、28继续原来不遮蔽的推理；仅新种子26采用新政策。两个AGB-only候选树高逐值保持NC1；both候选才同时替换种子26的树高贡献。新成员仅占受影响目标最终预测的六分之一，没有搜索新权重。','',
            '本次按338站点的单成员AGB终点误差选择各组完整轮次中的最好权重；旧预训练按两目标总误差选择。普通微调与遮蔽微调的配对差异可检查CO2政策，不能把相对旧权重的一切差异都归因于CO2。','',
            '纯单成员结果与固定组合结果均保留。各文件已独立重建组合、核对全部185,130行ID/有限非负/CSV与数组逐值相同。未来预测只缩放一次，没有35米上限。','',
            '## 候选文件','']
        for name,check in summary['FT_candidate_checks'].items():lines += ['- '+name+'：'+check.get('published_file',check['file']),'  SHA256：'+check['sha256']]
        lines += ['', '## 沿用原固定空间对应子组','',
            '成员直接读取此前matched_site_historical_validation.json：验证匹配50站点，其余288；历史检查匹配100站点，其余900。每站保留15林龄及40年终点。没有根据FT结果重选分组、权重或轮次。','',
            '这些历史集合和分组已经多次查看，是补充描述而非盲测，也不代表未来真值。总体略退步不能单独证明未来必差；小组改善同样不能称为未来提分。三份固定组合和基准在所有组中完整报告。','',
            '| 集合 | 分组 | 站点数 | 模型/组合 | 树高MSE | AGB MSE | 总MSE | 相对NC1总MSE变化 |',
            '|---|---|---:|---|---:|---:|---:|---:|']
        for split,groups in summary['FT_fixed_matched_analysis']['splits'].items():
            for group,g in groups.items():
                for name,m in g['models'].items():
                    lines.append(f"| {split} | {group} | {g['sites']} | {name} | {m['height_mse']:.8f} | {m['AGB_mse']:.8f} | {m['total_mse']:.8f} | {m['relative_total_MSE_change_vs_NC1']:+.2%} |")
    else:
        lines += ['训练或最终推理尚未完成，发布动作将被拒绝。当前进度仅用于说明运行状态：'+json.dumps(summary['FT_progress'],ensure_ascii=False),'']
    lines += ['', '## 保留的局限','',
        '经验R2初态还原尚无官方精确公式确认。历史验证和此前已查看的空间匹配小组不能替代真正未来40年评分。没有新公开分数时，NC3、NCW5与FT5均不能登记为优于0.084；本脚本不选择最终提交、不上传数据、不执行训练。','',
        '原NC1及其他已封存权重通过不可变路径与哈希引用保留。新发布只复制微调新权重、断点、推理政策、必要源代码/统计与预测，不复制原始数据或大型训练缓存。','']
    return '\n'.join(lines)


def publish(ft,summary):
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    stage=WORK/('FT5_publish_bundle_'+stamp);stage.mkdir(exist_ok=False)
    release=PROJECT/'artifacts/releases'/('FT5_finetune_pair_'+stamp)
    delivery=PROJECT/'artifacts/submissions/20261101_FT5'
    doc=PROJECT/'docs'/('Nov1_stage_summary_'+stamp+'.md')
    best_before=BEST_POINTER.read_bytes();anchor_index=read(NC1/'manifest.json')['files']
    def copy_checked(source,relative):
        source=Path(source);dest=stage/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
        if sha(source)!=sha(dest):raise ValueError('Copy differs: '+str(source))
    for source in (ft/'source').rglob('*'):
        if source.is_file() and source.suffix=='.py':copy_checked(source,source.relative_to(ft))
    for name in ('protocol.json','config.json','source_sha256.json','results.json','normalization.npz',
                 'readonly_preflight.json','GPU_engineering_checks.json','GPU_resource_check.json','steady_pair_benchmark.json','source_metadata_before.json'):
        if (ft/name).exists():copy_checked(ft/name,name)
    for name in ('best_control.pt','best_profile.pt','last.pt','history.json','metrics.json','protocol.json'):
        p=ft/'gru_history40_seed20261026'/name
        if not p.exists() and name in ('best_control.pt','best_profile.pt','last.pt'):raise ValueError('Missing final selected weights/checkpoint')
        if p.exists():copy_checked(p,Path('gru_history40_seed20261026')/name)
    for logical in ('unmasked','CO2_ignored'):
        for split in COUNTS:copy_checked(ft/(logical+'_'+split+'_raw_scaled.npy'),logical+'_'+split+'_raw_scaled.npy')
    for name in NAMES:
        for split in COUNTS:copy_checked(ft/(name+'_'+split+'.npy'),name+'_'+split+'.npy')
        check=summary['FT_candidate_checks'][name];copy_checked(check['file'],Path('candidates')/Path(check['file']).name)
    copy_checked(WORK/'ft5_inference_policy.py','inference_policy.py')
    copy_checked(__file__,'publication_source.py')
    for p,rel in ((NC1/'benchmark.json','references/NC1_benchmark.json'),(NC1/'official_receipt.json','references/NC1_official_receipt.json'),
                  (NC3_ASSEMBLY/'results.json','references/NC3_results.json'),(NC3_ASSEMBLY/'publication.json','references/NC3_publication.json'),
                  (NCW5/'results.json','references/NCW5_results.json'),(NCW5/'protocol.json','references/NCW5_protocol.json')):copy_checked(p,rel)
    write(stage/'inference_policies.json',summary['source_policy'])
    write(stage/'fixed_matched_analysis.json',summary['FT_fixed_matched_analysis'])
    write(stage/'candidate_checks.json',summary['FT_candidate_checks'])
    write(stage/'immutable_NC1_references.json',{'archive':str(NC1),'files':{r:h for r,h in anchor_index.items()
        if r.endswith(('best_profile.pt','profile_height.txt','model.txt','normalization.npz','benchmark.json'))},'unchanged':True})
    # CPU-only metadata/policy check: never invokes CUDA or full prediction.
    import torch
    for arm in ('control','profile'):
        blob=torch.load(stage/'gru_history40_seed20261026'/('best_'+arm+'.pt'),map_location='cpu',weights_only=True)
        if blob.get('arm')!=arm or blob.get('years')!=40 or blob.get('seed')!=20261026:raise ValueError('Checkpoint role/scope differs')
    spec=importlib.util.spec_from_file_location('ft5_release_policy',stage/'inference_policy.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    mock_stats={'x_mean':np.arange(136,dtype='float32'),'x_std':np.full(136,2.,dtype='float32')}
    raw=np.broadcast_to(mock_stats['x_mean']+6.,(2,1,12,136)).copy()
    raw_before=raw.copy()
    normalized=module.normalize_monthly(raw,mock_stats)
    np.testing.assert_array_equal(normalized,np.full_like(normalized,3.))
    np.testing.assert_array_equal(raw,raw_before)
    normalized_masked=module.apply_normalized_policy(torch.from_numpy(normalized),'CO2_ignored')
    assert torch.count_nonzero(normalized_masked[...,8:32])==0
    x=torch.arange(2*1*12*136,dtype=torch.float32).reshape(2,1,12,136);before=x.clone()
    changed=module.apply_normalized_policy(x,'CO2_ignored')
    assert torch.count_nonzero(changed[...,8:32])==0
    torch.testing.assert_close(x,before,rtol=0,atol=0)
    torch.testing.assert_close(changed[...,:8],x[...,:8],rtol=0,atol=0)
    torch.testing.assert_close(changed[...,32:],x[...,32:],rtol=0,atol=0)
    for policy,arm in (('control','control'),('CO2_ignored','profile')):
        model=module.load_ft5_model(stage/'gru_history40_seed20261026'/('best_'+arm+'.pt'),policy=policy,device='cpu')
        assert model.ft5_policy==policy;del model
    write(stage/'inference_policy_CPU_checks.json',{'metadata_and_state_dict_loaded_on_CPU':True,'mask_exactly24normalized_columns':True,
        'normalization_before_mask_checked':True,'physical_input_array_unchanged':True,
        'input_tensor_unchanged':True,'other_columns_unchanged':True,'GPU_used':False,'full_inference_repeated':False})
    summary.update(published_at=now(),archive=str(release),report=str(doc),submission_directory=str(delivery))
    for check in summary['FT_candidate_checks'].values():check['published_file']=str(delivery/Path(check['file']).name)
    write(stage/'stage_summary.json',summary)
    (stage/'Nov1阶段报告.md').write_text(report_text(summary),encoding='utf-8')
    write(stage/'manifest.json',{'created_at':now(),'files':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='manifest.json'},
        'contains_raw_data_or_training_caches':False,'automatic_submission':False,'best_pointer_updated':False})
    # Every verification above finishes before any write to the project.
    for check in summary['FT_candidate_checks'].values():
        p=Path(check['published_file'])
        if p.exists() and sha(p)!=check['sha256']:raise ValueError('Preserve differing existing submission: '+str(p))
    shutil.copytree(stage,release)
    for rel,expected in read(stage/'manifest.json')['files'].items():
        if sha(release/rel)!=expected:raise ValueError('Release copy differs')
    delivery.mkdir(parents=True,exist_ok=True)
    for check in summary['FT_candidate_checks'].values():
        dest=Path(check['published_file'])
        if not dest.exists():shutil.copy2(check['file'],dest)
        if sha(dest)!=check['sha256']:raise ValueError('Submission copy differs')
    shutil.copy2(stage/'Nov1阶段报告.md',doc)
    if BEST_POINTER.read_bytes()!=best_before:raise ValueError('Best pointer changed during publication')
    # Read-only recheck of original references, never overwrite them.
    for rel,expected in read(stage/'immutable_NC1_references.json')['files'].items():
        if sha(NC1/rel)!=expected:raise ValueError('Immutable NC1 reference differs')
    write(WORK/'FT5_publication.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ft-output',default=str(DEFAULT_FT));parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();ft=Path(args.ft_output).resolve()
    if not ft.is_relative_to(CHAT/'outputs'):raise ValueError('FT source must stay in workspace outputs')
    before=BEST_POINTER.read_bytes();summary=static_phase(ft)
    if summary['FT_status']=='complete':check_complete_ft(ft,summary)
    write(WORK/'Nov1_stage_preview.json',summary)
    (WORK/'Nov1_stage_preview.md').write_text(report_text(summary),encoding='utf-8')
    if args.publish:
        if summary['FT_status']!='complete_verified':raise SystemExit('FT5 pending：拒绝发布。项目目录未写入。')
        summary=publish(ft,summary)
    if BEST_POINTER.read_bytes()!=before:raise ValueError('Best pointer changed during read/publication')
    print(json.dumps({'FT_status':summary['FT_status'],'published':bool(args.publish),
        'fixed_official_baseline':.084,'training_or_submission_performed':False,'best_pointer_updated':False,
        'report':summary.get('report',str(WORK/'Nov1_stage_preview.md'))},ensure_ascii=True))


if __name__=='__main__':main()
