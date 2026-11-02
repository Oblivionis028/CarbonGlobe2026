"""Four preregistered full-site forty-year AGB tree comparisons."""
from __future__ import annotations
import csv
import ctypes
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import lightgbm as lgb

SUITE=Path(sys.argv[1]).resolve();CFG=json.loads((SUITE/'config.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(SUITE/'source/base'))
from v34_common import (AGES,SCALE,now,sha256,read_json,write_json,source_fingerprint,
    resources,checked_csv,replace_retry)
from v34_finalize import frozen
from carbonglobe.profile_data import tree_features,age_profile

JOBS=[('T1_absolute_full','full','absolute'),('T2_delta_compact','compact','delta'),
      ('T3_absolute_compact','compact','absolute'),('T4_absolute_state','state','absolute')]
POINTER=Path(CFG['task_pointer'])


def write_model(model,path,iteration=None):
    path=Path(path);temporary=path.with_suffix('.txt.tmp')
    temporary.write_text(model.model_to_string(num_iteration=iteration),encoding='utf-8')
    replace_retry(temporary,path)


def read_model(path):
    return lgb.Booster(model_str=Path(path).read_text(encoding='utf-8'))


def unicode_io_check():
    folder=SUITE/'工程读写检查';folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(7821);features=rng.normal(size=(64,3));target=features[:,0]-features[:,1]
    def checkpoint_callback(env):write_model(env.model,folder/'中文断点.txt',env.iteration+1)
    checkpoint_callback.order=20
    model=lgb.train({'objective':'regression','verbosity':-1,'num_threads':1,'min_data_in_leaf':2,
                     'num_leaves':7,'seed':7821},lgb.Dataset(features,label=target),num_boost_round=3,callbacks=[checkpoint_callback])
    write_model(model,folder/'中文最终模型.txt',3)
    np.testing.assert_array_equal(model.predict(features,num_threads=1),read_model(folder/'中文最终模型.txt').predict(features,num_threads=1))
    np.testing.assert_array_equal(model.predict(features,num_threads=1),read_model(folder/'中文断点.txt').predict(features,num_threads=1))
    report={'checked_at':now(),'unicode_checkpoint_and_final_write':True,'unicode_reload_predictions_exact':True,
            'serialization':'LightGBM model_to_string -> Python UTF8 atomic write; model_str reload'}
    write_json(SUITE/'model_io_check.json',report)
    progress('model_io_checked',**report)


def progress(stage,**details):
    item={'updated_at':now(),'pid':os.getpid(),'stage':stage,**details,'resources':resources()}
    write_json(SUITE/'worker_progress.json',item)
    pointer=read_json(POINTER);pointer.update(status='running',native_pid=os.getpid(),last_update=item['updated_at'],phase=stage,**details)
    write_json(POINTER,pointer)
    lines=['# 0.085瓶颈：全站点AGB对照进度','','更新：'+item['updated_at'],'','阶段：'+stage,'',
           '52,814训练站点、15林龄、792,210行完整40年任务；没有抽掉样本。',
           '四个对照只更新AGB树分支，保留0.085树高和原三个GRU。','不自动上传或提交。','']
    lines += ['- '+key+'：'+str(value) for key,value in details.items()]
    (SUITE/'训练进度.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(item,ensure_ascii=True),flush=True)


def data(split):
    cache=Path(CFG['cache']);old=Path(CFG['old_full_archive'])
    d={'x':np.load(cache/(split+'_features.npy'),mmap_mode='r'),
       'y':np.load(cache/(split+'_target.npy'),mmap_mode='r'),
       'profile':np.load(old/(split+'_profile.npy'),mmap_mode='r')}
    return d


def make_features(d,rows,kind):
    rows=np.asarray(rows,dtype='int64');scalar=rows.ndim==0;rows=rows.reshape(-1)
    if kind=='full':return tree_features(d['x'],d['profile'],rows,'profile')[0] if scalar else tree_features(d['x'],d['profile'],rows,'profile')
    values=np.asarray(d['x'][rows],dtype='float64')
    profile=np.asarray(d['profile'][rows//15],dtype='float64')
    state=np.concatenate([values[:,408:416],profile],1)
    if kind=='state':result=state
    else:
        groups=[[0],[1],list(range(33,129,4)),list(range(35,129,4)),list(range(36,129,4)),list(range(8,32))]
        climate=np.stack([values[:,block*136+np.asarray(group)].mean(1) for block in range(3) for group in groups],1)
        result=np.concatenate([state,climate],1)
    if not np.isfinite(result).all():raise ValueError('Nonfinite tree features')
    return result[0] if scalar else result


class Sequence(lgb.Sequence):
    batch_size=4096
    def __init__(self,d,kind):self.d=d;self.kind=kind;self.largest_read=0
    def __len__(self):return len(self.d['x'])
    def __getitem__(self,index):
        if isinstance(index,slice):index=np.arange(*index.indices(len(self)))
        result=make_features(self.d,index,self.kind)
        if result.ndim==2:self.largest_read=max(self.largest_read,len(result))
        return result


def verify():
    meta=read_json(Path(CFG['cache'])/'metadata.json');fingerprint,_=source_fingerprint(CFG)
    if fingerprint!=meta['identity']['original_source_fingerprint']:raise ValueError('Original source changed')
    old_manifest=read_json(Path(CFG['old_full_archive'])/'manifest.json')['files']
    checked={};allids=[]
    for split,count in [('train',52814),('val',338),('holdout',1000)]:
        d=data(split)
        if d['x'].shape!=(count*15,416) or d['y'].shape!=(count*15,2) or d['profile'].shape!=(count,30):
            raise ValueError('Training/label dimensions differ')
        if any(value.flags.writeable for value in d.values()):raise ValueError('Writable source')
        for suffix in ('ids.npy','features.npy','target.npy'):
            path=Path(CFG['cache'])/(split+'_'+suffix);digest=sha256(path)
            if digest!=meta['sha256'][path.name]:raise ValueError('Cache hash changed')
            checked[str(path)]=digest
        path=Path(CFG['old_full_archive'])/(split+'_profile.npy')
        if sha256(path)!=old_manifest[path.name]:raise ValueError('Profile changed')
        checked[str(path)]=sha256(path)
        ids=np.load(Path(CFG['cache'])/(split+'_ids.npy'),mmap_mode='r');allids.append(np.array(ids))
    if len(np.unique(np.concatenate(allids)))!=54152:raise ValueError('Site overlap')
    # The old single-seed model must reproduce from the exact feature builder.
    val=data('val');model=read_model(Path(CFG['old_full_archive'])/'lgb_seed20261026/profile_agb.txt')
    indices=np.arange(len(val['x']))
    old=model.predict(make_features(val,indices,'full'),num_threads=CFG['threads'])+np.asarray(val['x'][:,409],dtype='float64')/SCALE[1]
    saved=np.load(Path(CFG['old_full_archive'])/'lgb_seed20261026/profile_val_endpoint.npy',mmap_mode='r')[:,1]
    np.testing.assert_allclose(old,saved,rtol=2e-6,atol=1e-6)
    for split,expected in [('val',.005042194592),('holdout',.009685129703)]:
        d=data(split);score=float(np.mean((frozen(CFG,split)-np.asarray(d['y'],dtype='float64'))**2))
        if abs(score-expected)>1e-7:raise ValueError('Best baseline reconstruction differs')
    record={'checked_at':now(),'original_fingerprint':fingerprint,'checked_files':checked,
            'same_site_splits':True,'all792210_training_rows':True,'old_tree_reproduced':True,
            'source_hashes':read_json(SUITE/'source_sha256.json')}
    write_json(SUITE/'input_checks.json',record)
    progress('checks_passed',training_rows=792210,features={'full':446,'compact':56,'state':38})
    return record


def train_one(job,kind,target):
    root=SUITE/'models'/job;root.mkdir(parents=True,exist_ok=True)
    if (root/'metrics.json').exists():return read_json(root/'metrics.json')
    d={split:data(split) for split in ('train','val','holdout')}
    parameters={**CFG['tree_params'],'num_threads':CFG['threads'],'seed':CFG['seed']}
    source=Sequence(d['train'],kind)
    train_base=np.asarray(d['train']['x'][:,409],dtype='float64')/SCALE[1]
    val_base=np.asarray(d['val']['x'][:,409],dtype='float64')/SCALE[1]
    label=np.asarray(d['train']['y'][:,1],dtype='float64')-(train_base if target=='delta' else 0.)
    vy=np.asarray(d['val']['y'][:,1],dtype='float64')-(val_base if target=='delta' else 0.)
    training=lgb.Dataset(source,label=label,params=parameters)
    validation=lgb.Dataset(make_features(d['val'],np.arange(5070),kind),label=vy,reference=training,params=parameters)
    start=time.monotonic();last=[start];history=[];saved=[start]
    checkpoint=root/'last_model.txt'
    # Continuing a LightGBM model after process failure does not guarantee the same stochastic run.
    # These checkpoints preserve recoverable weights; exact-run claims require a fresh registered run.
    if checkpoint.exists() and not (root/'model.txt').exists():
        raise RuntimeError('Partial LightGBM checkpoint exists; preserve it and register an explicit recovery run')
    def callback(env):
        iteration=env.iteration+1;score=float(env.evaluation_result_list[0][2])
        history.append({'iteration':iteration,'validation_objective_mse':score,'seconds':time.monotonic()-start})
        if iteration==1 or time.monotonic()-last[0]>25:
            progress('training',job=job,completed_jobs=len(list((SUITE/'models').glob('*/metrics.json'))),
                     total_jobs=4,iteration=iteration,max_rounds=CFG['rounds'],validation_AGB_objective_mse=score,
                     elapsed_seconds=time.monotonic()-start,training_rows=792210,feature_kind=kind,target=target)
            write_json(root/'history.json',history);last[0]=time.monotonic()
        if time.monotonic()-saved[0]>120:
            write_model(env.model,checkpoint,iteration)
            saved[0]=time.monotonic()
    callback.order=20
    model=lgb.train(parameters,training,num_boost_round=CFG['rounds'],valid_sets=[validation],
                    callbacks=[lgb.early_stopping(CFG['patience'],verbose=False),callback])
    write_model(model,root/'model.txt',model.best_iteration)
    write_json(root/'history.json',history)
    del training,validation,label,vy,source;gc.collect()
    metrics={}
    for split in ('val','holdout'):
        prediction=np.empty(len(d[split]['x']),dtype='float64')
        for first in range(0,len(prediction),4096):
            rows=np.arange(first,min(first+4096,len(prediction)))
            prediction[rows]=model.predict(make_features(d[split],rows,kind),num_threads=CFG['threads'])
            if target=='delta':prediction[rows]+=np.asarray(d[split]['x'][rows,409],dtype='float64')/SCALE[1]
        if not np.isfinite(prediction).all():raise ValueError('Nonfinite AGB prediction')
        np.save(root/(split+'_raw_scaled.npy'),prediction,allow_pickle=False)
        truth=np.asarray(d[split]['y'][:,1],dtype='float64');p=np.maximum(prediction,0.)
        metrics[split]={'AGB_mse':float(np.mean((p-truth)**2)),'bias':float((p-truth).mean()),
                        'raw_negative_fraction':float((prediction<0).mean())}
        check=read_model(root/'model.txt').predict(make_features(d[split],np.arange(180),kind),num_threads=CFG['threads'])
        if target=='delta':check+=np.asarray(d[split]['x'][:180,409],dtype='float64')/SCALE[1]
        np.testing.assert_array_equal(check,prediction[:180])
    result={'finished_at':now(),'job':job,'feature_kind':kind,'target':target,'seed':CFG['seed'],
            'train_sites':52814,'train_ages':15,'train_rows':792210,'years':40,
            'best_iteration':model.best_iteration,'seconds':time.monotonic()-start,'model_sha256':sha256(root/'model.txt'),
            'metrics':metrics,'parameters':parameters,'reloaded_predictions_exact':True}
    write_json(root/'metrics.json',result)
    progress('model_complete',job=job,metrics=metrics,best_iteration=model.best_iteration,seconds=result['seconds'])
    return result


def combine():
    results={}
    for job,kind,target in JOBS:
        root=SUITE/'models'/job;metrics=read_json(root/'metrics.json');summary={'validation':None,'holdout':None,'candidate_gate':True}
        for split,label,window in [('val','validation','validation'),('holdout','holdout','historical_check')]:
            d=data(split);baseline=frozen(CFG,split);candidate=baseline.copy()
            new_tree=np.maximum(np.asarray(np.load(root/(split+'_raw_scaled.npy'),mmap_mode='r'),dtype='float64'),0.)
            grus=[]
            for seed in CFG['seeds']:
                p=np.load(Path(CFG['old_full_archive'])/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy'),mmap_mode='r')
                grus.append(np.maximum(np.asarray(p[:,-1,1],dtype='float64'),0.))
            candidate[:,1]=.5*new_tree+.5*np.mean(grus,0)
            np.testing.assert_array_equal(candidate[:,0],baseline[:,0])
            truth=np.asarray(d['y'],dtype='float64')
            mse=((candidate-truth)**2).mean(0);base_mse=((baseline-truth)**2).mean(0)
            summary[label]={'total_mse':float(mse.mean()),'height_mse':float(mse[0]),'AGB_mse':float(mse[1]),
                            'baseline_total_mse':float(base_mse.mean()),'relative_total_change':float(mse.mean()/base_mse.mean()-1),
                            'AGB_relative_change':float(mse[1]/base_mse[1]-1)}
            summary['candidate_gate'] &= bool(mse.mean()<=base_mse.mean()*.95 and np.all(mse<=base_mse*1.02))
            np.save(root/(split+'_candidate.npy'),candidate,allow_pickle=False)
        results[job]=summary
    selected=min(results,key=lambda job:results[job]['validation']['total_mse'])
    result={'comparisons':results,'ranked_on':'338-site validation only','selected_by_validation':selected,
            'selected_passed_two_set_gate':results[selected]['candidate_gate'],
            'selection_uses_public_scores':False,'historical_check_is_previously_inspected':True}
    write_json(SUITE/'候选比较.json',result)
    return result


def future_candidate(summary):
    if not summary['selected_passed_two_set_gate']:return None
    job=summary['selected_by_validation'];kind,target=next((k,t) for j,k,t in JOBS if j==job)
    root=SUITE/'models'/job
    if sha256(root/'model.txt')!=read_json(root/'metrics.json')['model_sha256']:raise ValueError('Selected model changed')
    model=read_model(root/'model.txt')
    # Reuse validated forty-year summaries and empirically restored initial states.
    expected=read_json(Path(CFG['derived_suite'])/'derived_sha256.json')
    for name in ('future_features.npy','future_initial.npy'):
        if sha256(Path(CFG['derived'])/name)!=expected[name]:raise ValueError('Future cache changed')
    features=np.load(Path(CFG['derived'])/'future_features.npy',mmap_mode='r')
    initial=np.load(Path(CFG['derived'])/'future_initial.npy',mmap_mode='r')
    source={'x':features,'profile':age_profile(np.asarray(initial))}
    if features.shape!=(185130,416) or initial.shape!=(12342,15,7):raise ValueError('Future input dimensions')
    prediction=np.empty(185130,dtype='float64')
    for first in range(0,185130,4096):
        rows=np.arange(first,min(first+4096,185130))
        prediction[rows]=model.predict(make_features(source,rows,kind),num_threads=CFG['threads'])
        if target=='delta':prediction[rows]+=np.asarray(features[rows,409],dtype='float64')/SCALE[1]
    base=frozen(CFG,'future');candidate=base.copy();grus=[]
    for seed in CFG['seeds']:
        relative=f'gru_history40_seed{seed}/profile_future_raw_scaled.npy'
        path=Path(CFG['old_full_archive'])/relative
        if sha256(path)!=read_json(Path(CFG['old_full_archive'])/'manifest.json')['files'][relative]:raise ValueError('Frozen future GRU prediction changed')
        p=np.load(path,mmap_mode='r')
        grus.append(np.maximum(np.asarray(p[:,1],dtype='float64'),0.))
    candidate[:,1]=.5*np.maximum(prediction,0.)+.5*np.mean(grus,0)
    np.testing.assert_array_equal(candidate[:,0],base[:,0])
    file=SUITE/'提交候选'/('CarbonGlobe_B085_'+job+'_AGB_keep0085height_CG52814.csv')
    check=checked_csv(file,candidate,Path(CFG['test_dir'])/'sample_submission.csv')
    check.update(tree_height_kept_exact=True,public_score=None,initial_inverse_officially_confirmed=False,
                 distribution={scenario:{'AGB_mean':float(candidate[i*92565:(i+1)*92565,1].mean()),
                    'AGB_zero_fraction':float((candidate[i*92565:(i+1)*92565,1]==0).mean()),
                    'AGB_quantiles':np.quantile(candidate[i*92565:(i+1)*92565,1],[0,.01,.5,.99,1]).tolist()}
                    for i,scenario in enumerate(('ssp126','ssp585'))})
    np.save(root/'future_tree_raw_scaled.npy',prediction,allow_pickle=False)
    write_json(SUITE/'候选文件检查.json',check)
    return check


def finish(before,summary,candidate):
    if source_fingerprint(CFG)[0]!=before['original_fingerprint']:raise ValueError('Original data changed')
    for rel,digest in before['source_hashes'].items():
        if sha256(SUITE/'source'/rel)!=digest:raise ValueError('Running source changed')
    result={'finished_at':now(),'comparison':summary,'candidate':candidate,'public_score':None,'uploaded':False,
            'models':{job:read_json(SUITE/'models'/job/'metrics.json') for job,_,_ in JOBS}}
    write_json(SUITE/'全量对照结果.json',result)
    lines=['# 0.085瓶颈：四个全站点AGB树对照','','完成：'+result['finished_at'],'',
        '每个新模型均覆盖52,814训练站点、15林龄和完整40年任务。只改变AGB树分支；树高与原三个GRU保持封存。', '',
        '| 对照 | 验证总MSE | 历史检查总MSE | 两集合门槛 |','|---|---:|---:|---|']
    for job,row in summary['comparisons'].items():lines.append(f"| {job} | {row['validation']['total_mse']:.8f} | {row['holdout']['total_mse']:.8f} | {row['candidate_gate']} |")
    lines+=['','按验证选择：'+summary['selected_by_validation'],'是否生成候选：'+str(candidate is not None),
        '本地分数不等于未来公开分数；历史检查集不是新盲测。不按公开榜调整权重，不自动提交。',
        'compact使用真实环境统计，包含CO2；state为无环境参考对照。没有修改测试环境数值或宣称已恢复官方初态公式。','']
    (SUITE/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    release=Path(CFG['release']);release.mkdir(parents=True,exist_ok=True)
    for p in SUITE.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(SUITE)
        if rel.parts[0] in ('logs','runtime_cache') or p.name.endswith('.tmp') or p.name=='last_model.txt':continue
        destination=release/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,destination)
    archived_state=read_json(SUITE/'state.json')
    archived_state.update(status='complete',finished_at=result['finished_at'],candidate_created=candidate is not None)
    write_json(release/'state.json',archived_state)
    manifest={p.relative_to(release).as_posix():sha256(p) for p in release.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write_json(release/'manifest.json',{'created_at':now(),'files':manifest,'uploaded':False})
    for rel,digest in manifest.items():
        if sha256(release/rel)!=digest:raise ValueError('Archive copy differs')
    progress('complete',candidate_created=candidate is not None,archive=str(release))
    return result


def main():
    state={'started_at':now(),'pid':os.getpid(),'status':'running','automatic_submission':False}
    write_json(SUITE/'state.json',state)
    kernel=ctypes.windll.kernel32;kernel.SetThreadExecutionState.argtypes=[ctypes.c_uint]
    kernel.SetThreadExecutionState.restype=ctypes.c_uint;kernel.SetThreadExecutionState(0x80000001)
    try:
        unicode_io_check();before=verify()
        for job,kind,target in JOBS:train_one(job,kind,target)
        summary=combine();candidate=future_candidate(summary);finish(before,summary,candidate)
        state.update(status='complete',finished_at=now(),candidate_created=candidate is not None)
    except BaseException:
        state.update(status='failed',finished_at=now(),error=traceback.format_exc())
        (SUITE/'error.txt').write_text(state['error'],encoding='utf-8');raise
    finally:
        write_json(SUITE/'state.json',state);kernel.SetThreadExecutionState(0x80000000)
        pointer=read_json(POINTER);pointer.update(status=state['status'],finished_at=state['finished_at']);write_json(POINTER,pointer)
        notice='四个全站点AGB对照已完成，请查看报告。' if state['status']=='complete' else 'AGB对照任务异常，日志和可恢复权重已保留。'
        helper=SUITE/'notice.py';helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe AGB",0x40)\n',encoding='utf-8')
        subprocess.Popen([str(Path(CFG['project'])/'.venv/Scripts/pythonw.exe'),'-B',str(helper),notice],creationflags=subprocess.CREATE_NO_WINDOW)


if __name__=='__main__':main()
