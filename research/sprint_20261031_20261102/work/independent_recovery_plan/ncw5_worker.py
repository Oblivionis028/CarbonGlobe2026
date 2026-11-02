"""NCW5: fixed5:1 site weighting, normalized to mean1; default preflight only.

Read-only helpers and strict control are the sealed public0.084 NC1 model.
No original files, old models or source modules are changed. Explicit --train
is required. This script contains no Kaggle submission or GPU operations.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import lightgbm as lgb

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
NC_ARCHIVE=PROJECT/'artifacts/releases/NC1_noCO2_AGB_public0084_20261101_100749'
NC_SOURCE=NC_ARCHIVE/'source/no_co2_agb.py'
NC_MODEL=NC_ARCHIVE/'noCO2_AGB_seed20261026/model.txt'
NC_ORIGIN=CHAT/'outputs/NCO2_AGB_full_20261031_173343'
MAP=CHAT/'work/cg_k_investigation'
POINTER=CHAT/'outputs/NCW5_当前任务.json'
COUNTS={'train':52814,'val':338,'holdout':1000}
EXPECTED_MATCHED={'train':5844,'val':50,'holdout':100}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for retry in range(10):
        try:os.replace(tmp,path);return
        except PermissionError:
            if retry==9:raise
            time.sleep(.2)


def load_reference():
    index=read(NC_ARCHIVE/'manifest.json')['files']
    for p in (NC_SOURCE,NC_MODEL,NC_ARCHIVE/'noCO2_AGB_seed20261026/protocol.json'):
        if sha(p)!=index[p.relative_to(NC_ARCHIVE).as_posix()]:raise ValueError('Sealed NC1 reference changed')
    spec=importlib.util.spec_from_file_location('ncw5_frozen_nc1_helpers',NC_SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if len(module.KEEP)!=374:raise ValueError('NC feature count differs')
    protocol=read(NC_ARCHIVE/'noCO2_AGB_seed20261026/protocol.json')
    params=dict(protocol['parameters'])
    if params['seed']!=20261026 or params['num_threads']!=4:raise ValueError('NC1 seed/thread setting differs')
    if protocol['round_cap']!=1500 or protocol['validation_early_stop']!=100:raise ValueError('NC1 budget differs')
    return module,params


def site_membership(nc):
    mapping=np.load(MAP/'tentative_site_mapping.npy',mmap_mode='r',allow_pickle=False)
    a=np.load(MAP/'ssp126_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
    b=np.load(MAP/'ssp585_static_confident.npy',mmap_mode='r',allow_pickle=False).astype(bool)
    if not np.array_equal(a,b):raise ValueError('Scenario confidence masks differ; do not silently change grouping')
    mapped=np.asarray(mapping[a],dtype='int64')
    if len(mapped)!=5994 or len(np.unique(mapped))!=5994:raise ValueError('Input-only mapping membership changed')
    masks={};ids_all=[]
    for split,n in COUNTS.items():
        ids=np.load(nc.CACHE/(split+'_ids.npy'),mmap_mode='r',allow_pickle=False)
        if len(ids)!=n or len(np.unique(ids))!=n:raise ValueError('Site ids changed')
        masks[split]=np.isin(ids,mapped)
        if int(masks[split].sum())!=EXPECTED_MATCHED[split]:raise ValueError('Predefined matched group count differs')
        ids_all.append(np.asarray(ids))
    if len(np.unique(np.concatenate(ids_all)))!=54152:raise ValueError('Site split overlap')
    raw=np.where(masks['train'],5.,1.).astype('float64')
    site=raw*(52814./raw.sum())
    rows=np.repeat(site,15)
    if rows.shape!=(792210,) or np.any(rows<=0):raise ValueError('Invalid training weights')
    if not np.isclose(rows.sum(dtype='float64'),792210.,rtol=0,atol=2e-8):raise ValueError('Weights not normalized to original total')
    np.testing.assert_array_equal(rows.reshape(52814,15),np.broadcast_to(site[:,None],(52814,15)))
    summary={'fixed_raw_ratio':5.,'normalization':'divide all5/1 weights by their training-site mean',
        'matched_training_sites':5844,'other_training_sites':46970,'matched_row_count':5844*15,
        'other_row_count':46970*15,'positive_weight_rows':int(np.sum(rows>0)),
        'mapped_site_weight':float(site[masks['train']][0]),'other_site_weight':float(site[~masks['train']][0]),
        'weight_mean':float(rows.mean()),'weight_sum':float(rows.sum(dtype='float64')),
        'raw_weight_sum':float(raw.sum()),'raw_weight_mean':float(raw.mean()),
        'mapped_weighted_mass':float(site[masks['train']].sum()/site.sum()),
        'site_weight_effective_sample_size':float(site.sum()**2/np.square(site).sum()),
        'row_weight_effective_sample_size_arithmetic_only':float(rows.sum()**2/np.square(rows).sum()),
        'ESS_does_not_mean_training_rows_were_removed':True,
        'group_sites':{s:{'matched':int(m.sum()),'remaining':int(len(m)-m.sum())} for s,m in masks.items()},
        'all15ages_same_site_weight':True,'no_future_labels_used':True}
    return masks,site,rows,summary


def check_control(nc,out,params,rows):
    origin_index=read(NC_ORIGIN/'manifest.json')['files'];result={}
    model=nc.read_model(NC_MODEL)
    folder=out/'中文读写核查';folder.mkdir(exist_ok=True)
    nc.write_model(model,folder/'NC1只读重载副本.txt')
    reloaded=nc.read_model(folder/'NC1只读重载副本.txt')
    for split,n in (('val',338),('holdout',1000)):
        d=nc.data(split);path=NC_ORIGIN/(split+'_tree_raw_scaled.npy')
        if sha(path)!=origin_index[path.name]:raise ValueError('NC1 prediction reference changed')
        stored=np.load(path,mmap_mode='r',allow_pickle=False)
        replay=nc.predict(model,d,True,1)
        np.testing.assert_array_equal(replay,stored)
        probe=nc.features(d,np.arange(256))
        if probe.shape!=(256,374):raise ValueError('Feature width differs')
        np.testing.assert_array_equal(model.predict(probe,num_threads=1),reloaded.predict(probe,num_threads=1))
        probe_rows=np.array([0,1,14,15,16,n*15-1])
        np.testing.assert_array_equal(d['x'][probe_rows,409],d['x'].reshape(n,15,416)[probe_rows//15,probe_rows%15,409])
        result[split]={'NC1_model_raw_predictions_exact':True,'rows':n*15,'max_abs_difference':0.,
                       '374_feature_width':True,'site_age_row_order_checked':True}
    # Dataset-only API check: construction on64 synthetic rows, no model training.
    toy=lgb.Dataset(np.arange(64*3,dtype='float64').reshape(64,3),label=np.arange(64,dtype='float64'),
        weight=rows[:64],params={'verbosity':-1,'min_data_in_leaf':1,'num_threads':1})
    toy.construct()
    np.testing.assert_array_equal(toy.get_weight(),rows[:64].astype('float32'))
    return {'checked_at':now(),'production_training_started':False,'strict_control':'sealed public0.084 NC1 seed26',
        'replay':result,'unicode_save_reload_exact':True,'LightGBM_weight_API_float32_cast_checked':True,
        'sample_weight_only_difference':True,'validation_unweighted':True,
        'source_sha256':sha(NC_SOURCE),'model_sha256':sha(NC_MODEL),'parameters':params}


def grouped_metrics(prediction,control,oldbase,truth,masks):
    n=len(masks);result={}
    groups={'all':np.ones(n,dtype=bool),'static_matched_to_K':masks,'remaining_historical_sites':~masks}
    for name,mask in groups.items():
        sq=(prediction-truth).reshape(n,15,2)[mask]**2
        ce=(control-truth).reshape(n,15,2)[mask]**2
        oe=(oldbase-truth).reshape(n,15,2)[mask]**2
        result[name]={'sites':int(mask.sum()),'rows':int(mask.sum()*15),
            'weighted_model':{'total_mse':float(sq.mean()),'target_mse':sq.mean((0,1)).tolist()},
            'strict_NC1_public0084':{'total_mse':float(ce.mean()),'target_mse':ce.mean((0,1)).tolist()},
            'old_public0085':{'total_mse':float(oe.mean()),'target_mse':oe.mean((0,1)).tolist()},
            'paired_total_MSE_difference_vs_NC1':float((sq-ce).mean()),
            'paired_target_MSE_difference_vs_NC1':(sq-ce).mean((0,1)).tolist(),
            'relative_total_change_vs_NC1':float(sq.mean()/ce.mean()-1),
            'groups_auxiliary_not_used_to_choose_weights_or_rounds':True}
    return result


def main(args):
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    default=CHAT/('outputs/NCW5_全量地理权重_'+stamp) if args.train else Path(__file__).parent/'NCW5_preflight'
    out=Path(args.output).resolve() if args.output else default.resolve()
    if not out.is_relative_to(CHAT):raise ValueError('Output must stay in chat workspace')
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def progress(stage,**details):
        value={'updated_at':now(),'output':str(out),'stage':stage,'pid':os.getpid(),
               'elapsed_seconds':time.monotonic()-started,**details}
        write(out/'progress.json',value)
        if args.train:write(POINTER,value)
        print(json.dumps(value,ensure_ascii=True),flush=True)
    if args.train and any((out/n).exists() for n in ('model.txt','last_model.txt','history.json')):
        raise RuntimeError('Preserve previous training; register a new output for an explicit restart')
    source=out/'source/ncw5_worker.py';source.parent.mkdir(exist_ok=True)
    if source.exists() and sha(source)!=sha(__file__):raise ValueError('Worker source differs from prior registration')
    if source.resolve()!=Path(__file__).resolve():shutil.copy2(__file__,source)
    nc,params=load_reference();masks,site_weights,row_weights,summary=site_membership(nc)
    protocol={'registered_at':now(),'name':'NCW5_mean_one_5to1_geographic_weighting','train_sites':52814,
        'ages':nc.AGES.tolist(),'train_rows':792210,'horizon_years':40,'feature_width':374,
        'unique_change':'training sample_weight; fixed5:1 ratio normalized mean1',
        'label':'same NC1: year40_AGB/3.39567 minus initial_AGB/3.39567',
        'parameters':params,'round_cap':1500,'early_stop':100,
        'validation':'same338 sites unweighted raw residual l2, only round-selection criterion',
        'strict_comparator':'sealed public0.084 NC1 same seed26 one tree, not old446 tree or3-tree ensemble',
        'NC1_archive':str(NC_ARCHIVE),'NC1_source':str(NC_SOURCE),'NC1_source_sha256':sha(NC_SOURCE),
        'NC1_model_sha256':sha(NC_MODEL),'worker_source_sha256':sha(source),
        'mapping_source':'existing5994 static-input correspondences only, no ecological labels',
        'mapping_hashes':{p.name:sha(p) for p in (MAP/'tentative_site_mapping.npy',MAP/'ssp126_static_confident.npy',MAP/'ssp585_static_confident.npy')},
        'weights':summary,'all792210_rows_eligible':True,
        'bagging_unchanged_note':'original0.9 stochastic per-round bagging retained; all rows remain in training dataset',
        'no_weight_or_subgroup_parameter_search':True,'subgroups_fixed_matched_val50_hold100':True,
        'historical_sets_previously_inspected':True,'no_future_accuracy_guarantee':True,
        'future_input_R2_same_as_NC1_not_officially_confirmed':True,
        'candidate':'height exactly old0.085; AGB=.5 clipped_new_tree+.5 frozen_oldGRU3_mean',
        'candidate_limit':1,'target_scaling':'already scaled exactly once; no second division','H35_upper_cap':False,
        'no_automatic_upload_or_submission':True,'preflight_only':not args.train}
    registered=out/'protocol.json'
    if registered.exists():
        prior=read(registered)
        for key in ('worker_source_sha256','NC1_source_sha256','NC1_model_sha256','mapping_hashes','parameters','weights'):
            if prior[key]!=protocol[key]:raise ValueError('Registered protocol changed: '+key)
    else:write(registered,protocol)
    np.save(out/'training_site_weights.npy',site_weights,allow_pickle=False)
    np.save(out/'training_row_weights.npy',row_weights,allow_pickle=False)
    write(out/'weights_summary.json',summary)
    before={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in (NC_SOURCE,NC_MODEL,*[nc.CACHE/(s+'_'+n+'.npy') for s in COUNTS for n in ('ids','features','target')])}
    preflight=check_control(nc,out,params,row_weights);write(out/'preflight.json',preflight)
    progress('preflight_passed',matched_train=5844,weight_sum=summary['weight_sum'],NC1_replay_exact=True)
    if not args.train:
        write(out/'state.json',{'status':'preflight_complete_no_training','updated_at':now()});return
    try:
        tr,va=nc.data('train'),nc.data('val')
        label=np.asarray(tr['y'][:,1],dtype='float64')-np.asarray(tr['x'][:,409],dtype='float64')/nc.SCALE[1]
        vlabel=np.asarray(va['y'][:,1],dtype='float64')-np.asarray(va['x'][:,409],dtype='float64')/nc.SCALE[1]
        sequence=nc.FullSequence(tr)
        training=lgb.Dataset(sequence,label=label,weight=row_weights,params=params)
        validation=lgb.Dataset(nc.features(va,np.arange(5070)),label=vlabel,weight=None,reference=training,params=params)
        history=[];last_save=[time.monotonic()];last_report=[0.]
        def callback(env):
            iteration=env.iteration+1
            item={'iteration':iteration,'validation_unweighted_residual_mse':float(env.evaluation_result_list[0][2]),
                  'elapsed_seconds':time.monotonic()-started}
            history.append(item)
            if iteration==1 or time.monotonic()-last_report[0]>=25:
                write(out/'history.json',history);progress('training',**item);last_report[0]=time.monotonic()
            if time.monotonic()-last_save[0]>=120:
                nc.write_model(env.model,out/'last_model.txt',iteration);last_save[0]=time.monotonic()
        callback.order=20
        progress('constructing_weighted_dataset',rows=792210,features=374,threads=4)
        model=lgb.train(params,training,num_boost_round=1500,valid_sets=[validation],
                        callbacks=[lgb.early_stopping(100,verbose=False),callback])
        if training.num_data()!=792210 or validation.get_weight() is not None:raise ValueError('Data scope or validation weighting changed')
        attached=training.get_weight()
        np.testing.assert_array_equal(attached,row_weights.astype('float32'))
        write(out/'attached_weights.json',{'storage_dtype':str(attached.dtype),'sum':float(np.sum(attached,dtype='float64')),
             'mean':float(np.mean(attached,dtype='float64')),'all_rows_positive':bool(np.all(attached>0)),
             'float32_cast_only_difference_from_registered_float64_weights':True})
        nc.write_model(model,out/'model.txt',model.best_iteration)
        probe=nc.features(va,np.arange(256))
        reload=nc.read_model(out/'model.txt')
        np.testing.assert_array_equal(model.predict(probe,num_threads=1),reload.predict(probe,num_threads=1))
        best_iteration=reload.current_iteration();max_read=sequence.max_read
        del training,validation,label,vlabel,sequence,tr,va,model;gc.collect()
        write(out/'history.json',history);comparisons={};verified={}
        origin_index=read(NC_ORIGIN/'manifest.json')['files']
        for split in ('val','holdout','future'):
            d=nc.data(split);p=nc.predict(reload,d,True,4)
            np.save(out/(split+'_tree_raw_scaled.npy'),p,allow_pickle=False)
            oldbase,_,grus=nc.frozen_inputs(split,verified)
            candidate=oldbase.copy();candidate[:,1]=.5*np.maximum(np.asarray(p,dtype='float64'),0.)+.5*grus
            np.testing.assert_array_equal(candidate[:,0],oldbase[:,0])
            baseline_file=NC_ORIGIN/(('future_candidate.npy') if split=='future' else (split+'_candidate.npy'))
            if sha(baseline_file)!=origin_index[baseline_file.name]:raise ValueError('Strict NC1 candidate array changed')
            control=np.asarray(np.load(baseline_file,mmap_mode='r'),dtype='float64')
            np.testing.assert_array_equal(candidate[:,0],control[:,0])
            np.save(out/(split+'_candidate.npy'),candidate,allow_pickle=False)
            if split=='future':
                checks=nc.checked_csv(out/'candidates/CarbonGlobe_NCW5_AGB_noCO2_seed26_CG52814_R2initial_nonnegative.csv',candidate)
                checks.update(site_weight_ratio=5.,weights_normalized_mean1=True,strict_control_public_score=.084)
                write(out/'candidate_checks.json',checks)
            else:
                truth=np.asarray(d['y'],dtype='float64')
                comparisons[split]=grouped_metrics(candidate,control,oldbase,truth,masks[split])
            progress('evaluation_complete',split=split)
        if before!={p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in before}:raise ValueError('Original inputs changed')
        if sha(NC_SOURCE)!=protocol['NC1_source_sha256'] or sha(NC_MODEL)!=protocol['NC1_model_sha256']:raise ValueError('Frozen NC1 changed')
        result={'status':'complete','finished_at':now(),'seconds':time.monotonic()-started,
            'best_iteration':best_iteration,'model_sha256':sha(out/'model.txt'),'model_reload_exact':True,
            'training_rows':792210,'largest_sequence_read':max_read,'weights':summary,
            'comparisons':comparisons,'candidate':checks,'public_score':None,
            'officially_scored_baseline':.084,'weights_or_rounds_not_selected_by_subgroups':True,
            'source_metadata_unchanged':True,'uploaded':False}
        write(out/'results.json',result)
        report=['# NCW5固定地理权重全量对照','',
            '训练包含全部52,814站点、15林龄及完整40年。唯一改变是训练损失中的站点权重，匹配与其他站点为5:1，再归一到均值1。验证仍为原338站点、未加权，最多1500轮及早停100轮。', '',
            '严格对照是已评分0.084的同种子NC1单树；原0.085只作辅助。分组仅用于事后报告，不用于选权重或轮次，不能当未来真值。', '',
            '| 集合 | 分组 | 新总MSE | NC1总MSE | 配对差 | 树高MSE差 | AGB MSE差 |',
            '|---|---|---:|---:|---:|---:|---:|']
        for split,groups in comparisons.items():
            for group,m in groups.items():
                ds=m['paired_target_MSE_difference_vs_NC1']
                report.append(f"| {split} | {group} | {m['weighted_model']['total_mse']:.8f} | {m['strict_NC1_public0084']['total_mse']:.8f} | {m['paired_total_MSE_difference_vs_NC1']:+.8f} | {ds[0]:+.8f} | {ds[1]:+.8f} |")
        report += ['', '候选仅一个：保持原0.085树高逐值不变，AGB为新树与封存三个GRU均值各50%。最终非负、只缩放一次，没有35米上限或自动提交。', '',
                   '所有站点保留，但权重改变了有效损失组成；站点权重ESS约30,066，不等于独立有效样本数或删除站点。输入对应来自静态指纹推断，不是官方地理表。','']
        (out/'实验报告.md').write_text('\n'.join(report),encoding='utf-8')
        write(out/'state.json',{'status':'complete','updated_at':now()})
        progress('complete',best_iteration=best_iteration,candidate=checks['file'],public_score=None)
        write(out/'manifest.json',{'files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','progress.json')},
            'mutable_files_excluded':['progress.json'],'uploaded':False})
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        progress('failed',error=traceback.format_exc()[-1800:]);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true',help='Explicitly start the registered full weighted training')
    parser.add_argument('--output',help='Fresh output directory within chat workspace')
    main(parser.parse_args())
