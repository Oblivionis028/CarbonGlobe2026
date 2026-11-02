"""Full-site, 30-output ExtraTrees benchmark. Default: engineering checks only.

Run with the dedicated work/et_env interpreter. Explicit --train is required.
All source arrays are read-only. No Kaggle client, CUDA or automatic submission.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import traceback
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CONFIG = CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json'
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
SCALE = np.array([10.90645, 3.39567], dtype='float64')
COUNTS = {'train':52814,'val':338,'holdout':1000,'future':12342}
SEEDS = [20261026,20261027,20261028]
PARAMS = dict(n_estimators=32, criterion='squared_error', min_samples_leaf=16,
              max_depth=18, max_features=1.0, bootstrap=False, warm_start=True,
              n_jobs=4, random_state=20261026)
TREE_LIMIT, STEP, BUDGET_SECONDS = 256, 32, 900.
POINTER = CHAT / 'outputs/ET43_当前任务.json'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def mmap(path):
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    if a.flags.writeable:raise ValueError('Writable source mapping')
    return a


def dependencies():
    return {name:version(name) for name in ('scikit-learn','numpy','scipy','joblib','threadpoolctl')}


def context():
    cfg=read(CONFIG)
    l46=Path(read(CHAT/'outputs/L46_当前任务.json')['output'])
    if read(l46/'results.json')['status']!='complete':raise ValueError('L46 cache is not complete')
    if read(l46/'protocol.json')['training_sites']!=52814:raise ValueError('Different L46 training scope')
    return cfg,l46


def open_split(cfg,l46,split):
    n=COUNTS[split]
    initial=mmap(Path(cfg['derived'])/(split+'_initial.npy'))
    climate=mmap(l46/(split+'_climate12.npy'))
    if initial.shape!=(n,15,7) or climate.shape!=(n,12):raise ValueError('Input dimensions differ')
    data={'initial':initial,'climate':climate,'count':n}
    if split!='future':
        data.update(ids=mmap(Path(cfg['cache'])/(split+'_ids.npy')),
                    y=mmap(Path(cfg['cache'])/(split+'_y.npy')),
                    target=mmap(Path(cfg['cache'])/(split+'_target.npy')))
        if data['y'].shape!=(n,15,41,7) or data['target'].shape!=(n*15,2):raise ValueError('Target dimensions differ')
    return data


def wide_features(data,sites):
    raw=np.asarray(data['initial'][sites,:,:2],dtype='float32')
    climate=np.asarray(data['climate'][sites],dtype='float32')
    h,a=raw[:,:,0],raw[:,:,1]
    result=np.concatenate([h,a,h.max(1,keepdims=True),climate],axis=1).astype('float32')
    if result.shape!=(len(raw),43) or not np.isfinite(result).all():raise ValueError('Invalid 43-feature rows')
    return result


def target_deltas(data,sites):
    initial=np.asarray(data['initial'][sites,:,:2],dtype='float64')
    endpoint=np.asarray(data['y'][sites,:,40,:2],dtype='float64')
    # Output order is age1 H,age1 AGB,age10 H,age10 AGB,...age500 H,age500 AGB.
    result=((endpoint-initial)/SCALE).reshape(len(initial),30)
    if not np.isfinite(result).all():raise ValueError('Nonfinite normalized targets')
    return result


def training_arrays(cfg,l46):
    data=open_split(cfg,l46,'train')
    x=np.empty((52814,43),dtype='float32');y=np.empty((52814,30),dtype='float64')
    for first in range(0,52814,256):
        sites=np.arange(first,min(first+256,52814))
        x[sites]=wide_features(data,sites);y[sites]=target_deltas(data,sites)
    return x,y


def status(output,stage,**details):
    item={'updated_at':now(),'output':str(output),'stage':stage,**details}
    write(Path(output)/'progress.json',item);write(POINTER,item)
    print(json.dumps(item,ensure_ascii=True),flush=True)


def metadata(paths):
    return {str(p):{'size':Path(p).stat().st_size,'mtime_ns':Path(p).stat().st_mtime_ns} for p in paths}


def source_paths(cfg,l46):
    files=[CONFIG,l46/'protocol.json',l46/'results.json']
    for split in COUNTS:
        files += [l46/(split+'_climate12.npy'),Path(cfg['derived'])/(split+'_initial.npy')]
        if split!='future':
            files += [Path(cfg['cache'])/(split+'_'+name+'.npy') for name in ('ids','y','target')]
    files += [Path(cfg['test_dir'])/'sample_submission.csv',Path(cfg['best_csv'])]
    return files


def engineering_check(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cfg,l46=context();checks={}
    ids=[]
    for split in ('train','val','holdout'):
        data=open_split(cfg,l46,split);n=data['count']
        if len(np.unique(data['ids']))!=n:raise ValueError('Repeated site ids')
        ids.append(np.asarray(data['ids']))
        sites=np.unique(np.array([0,1,3,n//2,n-1]))
        x=wide_features(data,sites);d=target_deltas(data,sites).reshape(-1,15,2)
        initial=np.asarray(data['initial'][sites,:,:2],dtype='float64')
        endpoint=np.asarray(data['y'][sites,:,40,:2],dtype='float64')/SCALE
        np.testing.assert_allclose(d+initial/SCALE,endpoint,rtol=0,atol=2e-15)
        np.testing.assert_array_equal(x[:,:15],initial[:,:,0].astype('float32'))
        np.testing.assert_array_equal(x[:,15:30],initial[:,:,1].astype('float32'))
        np.testing.assert_array_equal(x[:,30],initial[:,:,0].max(1).astype('float32'))
        np.testing.assert_array_equal(endpoint.astype('float32').reshape(-1,2),data['target'][(sites[:,None]*15+np.arange(15)).ravel()])
        rows=(sites[:,None]*15+np.arange(15)).ravel()
        np.testing.assert_array_equal(rows//15,np.repeat(sites,15))
        np.testing.assert_array_equal(rows%15,np.tile(np.arange(15),len(sites)))
        checks[split]={'checked_site_positions':sites.tolist(),'reshape_and_source_row_alignment':True}
    if len(np.unique(np.concatenate(ids)))!=54152:raise ValueError('Split overlap or incomplete partition')
    future=open_split(cfg,l46,'future')
    fsites=np.array([0,6170,6171,12341])
    if wide_features(future,fsites).shape!=(4,43):raise ValueError('Future scenario boundary indexing')
    # Synthetic engineering check only; never used for model/parameter selection.
    rng=np.random.default_rng(20261026)
    x=rng.normal(size=(64,43)).astype('float32');y=rng.normal(size=(64,30))
    model=ExtraTreesRegressor(**{**PARAMS,'n_estimators':2}).fit(x,y)
    model.set_params(n_estimators=4).fit(x,y)
    assert len(model.estimators_)==4 and model.n_outputs_==30
    assert all(tree.tree_.n_node_samples[0]==64 for tree in model.estimators_)
    model.set_params(n_jobs=1);before=model.predict(x[:9])
    file=output/'工程检查模型.joblib';tmp=file.with_suffix('.joblib.tmp')
    joblib.dump(model,tmp,compress=0,protocol=5);os.replace(tmp,file)
    restored=joblib.load(file);after=restored.predict(x[:9]);np.testing.assert_array_equal(before,after)
    result={'checked_at':now(),'status':'engineering_checks_passed','dependencies':dependencies(),
            'production_training_started':False,'synthetic_samples':64,'synthetic_outputs':30,
            'synthetic_trees_only':4,'warm_start_checked':True,'all_synthetic_rows_per_tree':True,
            'unicode_save_load_predict_exact':True,'multioutput_supported_by_installed_version':True,
            'historical_index_checks':checks,'future_boundary_positions':fsites.tolist(),
            'gpu_used':False,'no_hyperparameter_selection':True,
            'official_api':'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html'}
    write(output/'engineering_checks.json',result)
    write(output/'requirements_et43.txt.json',dependencies())
    return result


def fit_child(output,train_x,train_y):
    """Runs in a disposable process so the parent can enforce the wall budget."""
    output=Path(output)
    try:
        x=mmap(train_x);y=mmap(train_y)
        model=ExtraTreesRegressor(**PARAMS)
        started=time.time()
        write(output/'training_started.json',{'started_at':now(),'unix_seconds':started,'budget_seconds':BUDGET_SECONDS})
        for count in range(STEP,TREE_LIMIT+1,STEP):
            if time.time()-started>=BUDGET_SECONDS:break
            model.set_params(n_estimators=count).fit(x,y)
            assert len(model.estimators_)==count and model.n_outputs_==30
            assert all(tree.tree_.n_node_samples[0]==52814 for tree in model.estimators_)
            model.set_params(n_jobs=1);probe=model.predict(x[:8]);model.set_params(n_jobs=4)
            path=output/f'checkpoint_{count:04d}.joblib';tmp=path.with_suffix('.joblib.tmp')
            joblib.dump(model,tmp,compress=0,protocol=5);os.replace(tmp,path)
            np.save(output/f'checkpoint_{count:04d}_probe.npy',probe,allow_pickle=False)
            receipt={'tree_count':count,'model':str(path),'sha256':sha(path),
                     'probe':str(output/f'checkpoint_{count:04d}_probe.npy'),
                     'all52814_sites_per_tree':True,'finished_at':now(),
                     'training_and_checkpoint_seconds':time.time()-started}
            write(output/'checkpoint_receipt.json',receipt)
            status(output,'training',**receipt)
        write(output/'fit_child_complete.json',{'finished_at':now(),'training_seconds':time.time()-started})
    except Exception:
        write(output/'fit_child_failure.json',{'stopped_at':now(),'traceback':traceback.format_exc()})
        raise


def fit_with_deadline(output,x,y):
    xp,yp=output/'training_features43.npy',output/'training_delta30.npy'
    np.save(xp,x,allow_pickle=False);np.save(yp,y,allow_pickle=False)
    child=mp.get_context('spawn').Process(target=fit_child,args=(str(output),str(xp),str(yp)))
    child.start();timed_out=False
    setup_deadline=time.monotonic()+120.
    while child.is_alive():
        marker=output/'training_started.json'
        if marker.exists():
            begun=read(marker)['unix_seconds']
            if time.time()-begun>=BUDGET_SECONDS:
                timed_out=True;child.terminate();child.join(timeout=10)
                if child.is_alive():child.kill();child.join(timeout=10)
                break
        elif time.monotonic()>setup_deadline:
            child.terminate();child.join(timeout=10)
            raise RuntimeError('Child setup exceeded120 seconds before training')
        child.join(timeout=.25)
    child.join()
    if not timed_out and child.exitcode!=0:raise RuntimeError('ExtraTrees child failed; see fit_child_failure.json')
    marker=output/'checkpoint_receipt.json'
    if not marker.exists():raise RuntimeError('No32-tree checkpoint completed within the fixed15-minute budget')
    receipt=read(marker)
    if sha(receipt['model'])!=receipt['sha256']:raise ValueError('Checkpoint hash differs')
    model=joblib.load(receipt['model'])
    assert len(model.estimators_)==receipt['tree_count']
    model.set_params(n_jobs=1);actual=model.predict(x[:8]);model.set_params(n_jobs=4)
    np.testing.assert_array_equal(actual,np.load(receipt['probe'],allow_pickle=False))
    receipt.update(budget_timeout=timed_out,child_exitcode=child.exitcode,
                   used_trees=receipt['tree_count'],incomplete_or_unpublished_chunk_discarded=timed_out,
                   final_model_reload_exact=True)
    write(output/'fit_result.json',receipt)
    return model,receipt


def frozen_grus(cfg,split):
    root=Path(cfg['old_full_archive']);manifest=read(root/'manifest.json')['files'];values=[]
    for seed in SEEDS:
        if split=='future':rel=f'gru_history40_seed{seed}/profile_future_raw_scaled.npy'
        else:
            window='validation' if split=='val' else 'historical_check'
            rel=f'gru_history40_seed{seed}/profile_{window}_trajectory.npy'
        path=root/rel
        if sha(path)!=manifest[rel]:raise ValueError('Frozen GRU prediction hash differs')
        p=mmap(path);p=p if split=='future' else p[:,-1]
        values.append(np.maximum(np.asarray(p,dtype='float64'),0.))
    return np.mean(values,axis=0)


def model_scaled_predictions(model,data):
    p=np.empty((data['count'],15,2),dtype='float64')
    for first in range(0,data['count'],256):
        sites=np.arange(first,min(first+256,data['count']))
        delta=model.predict(wide_features(data,sites)).reshape(-1,15,2)
        p[sites]=delta+np.asarray(data['initial'][sites,:,:2],dtype='float64')/SCALE
    if not np.isfinite(p).all():raise ValueError('Nonfinite prediction')
    return p.reshape(-1,2)


def historical_comparisons(cfg,l46,split,pure,combined):
    n=COUNTS[split];data=open_split(cfg,l46,split)
    truth=np.asarray(data['target'],dtype='float64')
    baseline=np.asarray(mmap(CHAT/'outputs/V34_完整双路线_20261031_024755/combined'/(split+'_benchmark0085.npy')),dtype='float64')
    mpdir=CHAT/'work/cg_k_investigation'
    mapped=mmap(mpdir/'tentative_site_mapping.npy')[mmap(mpdir/'ssp126_static_confident.npy').astype(bool)]
    matched=np.isin(data['ids'],mapped)
    masks={'all':np.ones(n,dtype=bool),'static_matched_to_K':matched,'other_historical_sites':~matched}
    models={'baseline0085':baseline,'ET43_pure':pure,'ET43_half_oldGRU3':combined,
            'L46_A_both':np.asarray(mmap(l46/('A_both_'+split+'.npy')),dtype='float64'),
            'L46_B_agb_only':np.asarray(mmap(l46/('B_agb_only_'+split+'.npy')),dtype='float64'),
            'L46_pure':np.maximum(np.asarray(mmap(l46/(split+'_raw_scaled.npy')),dtype='float64'),0.)}
    result={}
    for group,mask in masks.items():
        result[group]={};be=(baseline-truth).reshape(n,15,2)[mask]**2
        for name,p in models.items():
            error=(p-truth).reshape(n,15,2)[mask]**2
            result[group][name]={'sites':int(mask.sum()),'rows':int(mask.sum()*15),
                'total_mse':float(error.mean()),'target_mse':error.mean((0,1)).tolist(),
                'paired_total_MSE_difference_vs0085':float((error-be).mean()),
                'paired_target_MSE_difference_vs0085':(error-be).mean((0,1)).tolist()}
    return result


def checked_candidate(output,prediction,cfg):
    if prediction.shape!=(185130,2) or not np.isfinite(prediction).all() or (prediction<0).any():
        raise ValueError('Invalid candidate array')
    with (Path(cfg['test_dir'])/'sample_submission.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=['id','height','agb']:raise ValueError('Sample columns differ')
        ids=[row['id'] for row in reader]
    expected=[f'{scene}_{site}_{age}' for scene in ('ssp126','ssp585') for site in range(6171) for age in AGES]
    if ids!=expected or len(set(ids))!=185130:raise ValueError('Sample site/age ordering differs')
    path=output/'CarbonGlobe_ET43_half_oldGRU3_CG52814_R2initial_nonnegative.csv'
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['id','height','agb'])
        writer.writerows((name,float(p[0]),float(p[1])) for name,p in zip(ids,prediction))
    os.replace(tmp,path)
    with path.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream);rows=list(reader)
    assert [r['id'] for r in rows]==ids
    restored=np.array([[float(r['height']),float(r['agb'])] for r in rows])
    np.testing.assert_array_equal(restored,prediction)
    return {'file':str(path),'rows':185130,'sha256':sha(path),'sample_ids_exact':True,
            'roundtrip_exact':True,'already_scaled_no_second_division':True,'nonnegative_finite':True,
            'height_upper_cap_applied':False,'uploaded':False,'public_score':None}


def train():
    cfg,l46=context()
    out=CHAT/'outputs'/('ET43_全站点联合林龄_'+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'source.py')
    protocol={'created_at':now(),'train_sites':52814,'validation_sites':338,'historical_check_sites':1000,
        'ages':AGES.tolist(),'horizon_years':40,'site_inputs':43,'outputs':30,
        'features':'H15,AGB15,max(initialH)1,L46climate12',
        'supervision_trajectories':792210,'scalar_endpoint_labels':1584420,
        'wide_table_retains_all_sites_and_all15ages':True,
        'target':'(physical_year40_minus_physical_initial)/SCALE; site,age,H/AGB interleaved',
        'SCALE':SCALE.tolist(),'parameters':PARAMS,'tree_limit':TREE_LIMIT,'checkpoint_every_trees':STEP,
        'training_wall_budget_seconds':BUDGET_SECONDS,'budget_includes_checkpoint_io':True,
        'hard_deadline':'parent checks every0.25s; terminate child at deadline; use last fully published32-tree checkpoint',
        'all_sites_per_tree':True,'bootstrap':False,'training_subset_used':False,
        'candidate_count_limit':1,'candidate_formula':'.5 max(ET scaled endpoint,0)+.5 mean3(max(old GRU scaled endpoint,0))',
        'pure_model_saved_as_arrays_only':True,'no_weight_selection':True,'no_parameter_search':True,
        'historical_matched_groups_auxiliary_only':True,'historical_sets_previously_inspected':True,
        'initial_R2_officially_confirmed':False,'raw_data_access':'read-only mappings',
        'CUDA_imported':False,'automatic_submission':False,'l46_source':str(l46),
        'dependencies':dependencies(),'official_api':'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html'}
    write(out/'protocol.json',protocol)
    paths=source_paths(cfg,l46);before=metadata(paths)
    write(out/'source_metadata_before.json',before)
    write(out/'compact_source_sha256.json',{str(p):sha(p) for p in paths if Path(p).stat().st_size<40*1024*1024})
    status(out,'engineering_check')
    engineering_check(out/'engineering_check')
    status(out,'building_full_training_arrays')
    x,y=training_arrays(cfg,l46)
    assert x.shape==(52814,43) and y.shape==(52814,30)
    status(out,'training_start',train_sites=52814,trajectories=792210)
    model,fit=fit_with_deadline(out,x,y)
    comparison={};candidate=None
    for split in ('val','holdout','future'):
        data=open_split(cfg,l46,split)
        raw=model_scaled_predictions(model,data);pure=np.maximum(raw,0.)
        combined=.5*pure+.5*frozen_grus(cfg,split)
        np.save(out/(split+'_raw_scaled.npy'),raw,allow_pickle=False)
        np.save(out/(split+'_pure_nonnegative_scaled.npy'),pure,allow_pickle=False)
        np.save(out/(split+'_half_oldGRU3.npy'),combined,allow_pickle=False)
        if split=='future':candidate=checked_candidate(out,combined,cfg)
        else:comparison[split]=historical_comparisons(cfg,l46,split,pure,combined)
        status(out,'evaluation_complete',split=split,used_trees=fit['used_trees'])
    if before!=metadata(paths):raise ValueError('Source metadata changed during run')
    result={'finished_at':now(),'status':'complete','fit':fit,'comparisons':comparison,'candidate':candidate,
            'source_metadata_unchanged':True,'used_all52814_sites_and_all15ages':True,
            'official_public_score':None,'automatic_submission':False,'parameters_searched':False}
    write(out/'results.json',result)
    report=['# 多林龄联合ExtraTrees结果','',f"实际使用{fit['used_trees']}棵完整树，每棵均使用52,814站点和15林龄的全部标签。",'',
        '训练宽表每站点一行、输出30维，保留792,210条林龄轨迹及1,584,420个终点标签。没有使用GPU或未来标签。','',
        '唯一候选为新模型与封存三个GRU均值各50%，纯模型仅保存数组。两个完整历史集合与固定静态匹配分组均保留；没有用子组选择权重。', '',
        '表中为历史归一化MSE，不能换算为未来公开分数。经验R2尚未获官方确认；未加35米上限。','',
        '| 集合 | 分组 | 模型 | 总MSE | 树高MSE | AGB MSE |','|---|---|---|---:|---:|---:|']
    for split,groups in comparison.items():
        for group,models in groups.items():
            for name,m in models.items():
                report.append(f"| {split} | {group} | {name} | {m['total_mse']:.8f} | {m['target_mse'][0]:.8f} | {m['target_mse'][1]:.8f} |")
    (out/'训练结果.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    write(out/'manifest.json',{'files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','progress.json')},
                              'mutable_files_excluded':['progress.json'],'uploaded':False})
    status(out,'complete',used_trees=fit['used_trees'],candidate=candidate['file'],public_score=None)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true',help='Explicitly authorize the full-site fixed experiment')
    args=parser.parse_args()
    if args.train:train()
    else:
        check=engineering_check(CHAT/'work/independent_recovery_plan/et43_engineering_check')
        print(json.dumps(check,ensure_ascii=True,indent=2))


if __name__=='__main__':
    mp.freeze_support()
    main()
