from __future__ import annotations
import argparse
import copy
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch

from .core import AGES, SCALE, SCENARIOS, PROJECT, load_config, log, metric, new_run, now, read_json, sha256, source_fingerprint, write_json
from .data import zip_memmap
from .v1_data import prepare_annual, load_stats
from .v2 import TemporalGRU, matched_loss, normalize_initial


def atomic_save(path, value):
    path=Path(path)
    temporary=path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def source_snapshot(run):
    paths=[*sorted((PROJECT/'src/carbonglobe').glob('*.py')),PROJECT/'scripts/run_v2.py',
           PROJECT/'configs/v2.json',PROJECT/'pyproject.toml',PROJECT/'uv.lock']
    hashes={}
    for p in paths:
        rel=p.relative_to(PROJECT)
        dst=run/'source_snapshot'/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dst)
        hashes[rel.as_posix()]=sha256(p)
    write_json(run/'source_sha256.json',hashes)


def gpu_data(config, cache, split, stats):
    ids=np.load(cache/(split+'_ids.npy'),mmap_mode='r')
    raw=np.load(Path(config['data_dir'])/'data_global/glob_X_fea.npy',mmap_mode='r')
    y=np.load(cache/(split+'_y.npy'),mmap_mode='r')
    device=config['device']
    drivers=torch.empty((len(ids),40,12,136),device=device,dtype=torch.float32)
    xm=torch.as_tensor(stats['x_mean'],device=device)
    xs=torch.as_tensor(stats['x_std'],device=device)
    for start in range(0,len(ids),32):
        chunk=torch.as_tensor(np.array(raw[ids[start:start+32]],dtype=np.float32),device=device)
        drivers[start:start+len(chunk)]=(chunk-xm)/(xs+1e-10)
    initial=np.array(y[:,:,0]).reshape(-1,7)
    initial_z, base=normalize_initial(initial,stats)
    truth=(np.array(y[:,:,1:,:2]).reshape(-1,40,2)/SCALE).astype('float32')
    result={'climate':drivers,'initial':torch.as_tensor(initial_z,device=device),
            'base':torch.as_tensor(base,device=device),
            'age':torch.as_tensor(np.tile(AGES,len(ids)).astype('float32'),device=device),
            'truth':torch.as_tensor(truth,device=device),'truth_cpu':truth,'sites':len(ids),'ids':np.array(ids)}
    return result


@torch.inference_mode()
def evaluate(model, mode, data, config):
    model.eval()
    values=[]
    n=len(data['base'])
    for start in range(0,n,config['validation_batch_size']):
        rows=torch.arange(start,min(start+config['validation_batch_size'],n),device=config['device'])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['amp_bfloat16']):
            pred=model(data['climate'][rows//15],data['initial'][rows],data['base'][rows],data['age'][rows],mode)
        if not torch.isfinite(pred).all():
            raise ValueError('Nonfinite prediction during free 40-year evaluation')
        values.append(pred.float().cpu().numpy())
    prediction=np.concatenate(values)
    ages=np.tile(AGES,data['sites'])
    curves={}
    for year in [1,10,20,30,40]:
        curves[str(year)]=metric(np.maximum(prediction[:,year-1],0.),data['truth_cpu'][:,year-1],ages)
    return prediction,{'validation':curves['40'],'year_scores':curves,
                       'raw_negative_fraction_endpoint':(prediction[:,-1]<0).mean(0).tolist()}


def update_status(run, outputs, value):
    value={**value,'updated_at':now(),'run':str(run),'pid':os.getpid()}
    write_json(run/'progress.json',value)
    write_json(outputs/'V2_训练进度.json',value)
    best=value.get('best',{})
    lines=['# V2全量训练进度','',f'更新时间：{value["updated_at"]}。','',
        f'状态：{value["status"]}；当前轮次：{value.get("epoch",0)}；本轮已训练：{value.get("seen",0):,}/45,525条轨迹。','',
        '两组均使用全部3,035个官方训练站点和15个初始林龄，每条轨迹包含40年、每年12个月。338个验证站点不参与训练；另留1,000个历史站点仅作训练后评价。','',
        '两组网络参数相同。直接预测组不把自己的中间预测当作下一年的状态输入；逐年预测组连续更新并反馈预测状态。两组都从初始状态出发，不读取真实的中间生态状态。','',
        '两组采用相同的训练目标：第40年误差与全部40年平均误差各占一半。每组最多60轮；两组都连续8轮未改善时共同停止。所有成绩均为本地评价，不是排行榜成绩。','',
        '| 模型 | 当前最佳轮次 | 第40年验证MSE |','|---|---:|---:|']
    for mode,label in [('direct','直接预测'),('recursive','逐年预测')]:
        item=best.get(mode)
        if item:
            lines.append(f'| {label} | {item["epoch"]} | {item["score"]:.8f} |')
        else:
            lines.append(f'| {label} | — | 尚无完整验证结果 |')
    lines += ['',f'运行目录：`{run}`。','',
        '输入初始状态仍按原值使用。非负处理仅用于已生成预测的评价，不在逐年反馈途中额外裁剪。没有修改原始数据、旧模型或首次提交文件。','']
    if value.get('error'): lines += ['运行异常：'+value['error'],'']
    (outputs/'V2_训练进度.md').write_text('\n'.join(lines),encoding='utf-8')


def last_checkpoint(run, models, optimizers, best, stale, history, epoch, next_batch, sums):
    atomic_save(run/'last.pt',{'models':{k:v.state_dict() for k,v in models.items()},
        'optimizers':{k:v.state_dict() for k,v in optimizers.items()},'best':best,'stale':stale,
        'history':history,'epoch':epoch,'next_batch':next_batch,'partial_sums':sums})


@torch.inference_mode()
def evaluate_external(model, mode, config, stats, ids=None):
    model.eval()
    if ids is not None:
        raw=np.load(Path(config['data_dir'])/'data_global/glob_X_fea.npy',mmap_mode='r')
        y0=np.empty((len(ids),15,7),dtype='float32')
        truth=np.empty((len(ids),15,2),dtype='float32')
        for j,age in enumerate(AGES):
            y=np.load(Path(config['data_dir'])/f'data_global/glob_Y{age:03d}.npy',mmap_mode='r')
            y0[:,j]=y[ids,0,11]
            truth[:,j]=y[ids,40,11,:2]/SCALE
        scenarios=[('historical',raw,y0,np.asarray(ids))]
    else:
        selected=np.unique(np.linspace(0,6170,128,dtype=np.int64))
        scenarios=[]
        for scenario in SCENARIOS:
            archive=Path(config['test_dir'])/('test_'+scenario+'.npz')
            scenarios.append((scenario,zip_memmap(archive,'test_x.npy'),zip_memmap(archive,'test_y0.npy'),selected))
    result={}
    xm=torch.as_tensor(stats['x_mean'],device=config['device'])
    xs=torch.as_tensor(stats['x_std'],device=config['device'])
    for name,climate,initial,selected in scenarios:
        values=[]
        for start in range(0,len(selected),16):
            chosen=selected[start:start+16]
            # Historical y0 was built for the selected ids, future y0 uses global row ids.
            init=np.array(initial[start:start+len(chosen)] if ids is not None else initial[chosen])
            z,base=normalize_initial(init.reshape(-1,7),stats)
            x=torch.as_tensor(np.array(climate[chosen],dtype='float32'),device=config['device'])
            x=(x-xm)/(xs+1e-10)
            az=torch.as_tensor(z,device=config['device']); ab=torch.as_tensor(base,device=config['device'])
            aa=torch.as_tensor(np.tile(AGES,len(chosen)).astype('float32'),device=config['device'])
            for offset in range(0,len(az),config['validation_batch_size']):
                rows=torch.arange(offset,min(offset+config['validation_batch_size'],len(az)),device=config['device'])
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['amp_bfloat16']):
                    p=model(x[rows//15],az[rows],ab[rows],aa[rows],mode)
                if not torch.isfinite(p).all(): raise ValueError('Nonfinite external prediction')
                values.append(p[:,-1].float().cpu().numpy())
        raw_values=np.concatenate(values)
        clipped=np.maximum(raw_values,0.)
        item={'rows':len(clipped),'negative_fraction_before_projection':(raw_values<0).mean(0).tolist(),
              'zero_fraction_after_projection':(clipped==0).mean(0).tolist(),'mean_after_projection':clipped.mean(0).tolist()}
        if ids is not None:
            item['metric']=metric(clipped,truth.reshape(-1,2),np.tile(AGES,len(ids)))
        else:
            item['is_distribution_check_not_future_error']=True
        result[name]=item
    return result


def train(config, outputs, resume=None):
    outputs=Path(outputs).resolve();outputs.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(config['cpu_threads']);torch.manual_seed(config['seed'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.cuda.manual_seed_all(config['seed']);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    run=Path(resume).resolve() if resume else new_run(config,'v2_paired_gru_full')
    if not resume: source_snapshot(run)
    best={};history=[];stale={'direct':0,'recursive':0}
    status={'status':'preparing','epoch':0,'seen':0,'best':best}
    update_status(run,outputs,status)
    awake=False
    try:
        if os.name=='nt' and config.get('keep_system_awake_during_job'):
            awake=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        started=time.perf_counter()
        cache=prepare_annual(config);stats=load_stats(cache)
        shutil.copy2(cache/'stats.npz',run/'normalization.npz')
        data=gpu_data(config,cache,'train',stats);val=gpu_data(config,cache,'val',stats)
        base=TemporalGRU(config['monthly_hidden'],config['annual_hidden']).cuda()
        models={'direct':base,'recursive':copy.deepcopy(base)}
        optimizers={k:torch.optim.AdamW(v.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']) for k,v in models.items()}
        count=len(data['base']);batch=config['batch_size'];epoch_start_at=1;resume_batch=0;sums={'direct':0.,'recursive':0.}
        if resume:
            old=torch.load(run/'last.pt',map_location='cuda',weights_only=True)
            for k in models:
                models[k].load_state_dict(old['models'][k]);optimizers[k].load_state_dict(old['optimizers'][k])
            best,stale,history=old['best'],old['stale'],old['history']
            epoch_start_at,resume_batch,sums=old['epoch'],old['next_batch'],old['partial_sums']
        fp,sources=source_fingerprint(config)
        write_json(run/'protocol.json',{'created_at':now(),'seed':config['seed'],'parameters_each':sum(p.numel() for p in base.parameters()),
            'full_official_training_sites':len(data['ids']),'validation_sites':len(val['ids']),'trajectories':count,
            'annual_transitions':count*40,'monthly_inputs_per_trajectory':480,'source_fingerprint':fp,
            'normalization_fit':'official training sites only','future_states_used_as_inputs':False,
            'same_initial_weights':not bool(resume),'same_minibatch_order':True,
            'same_loss':'0.5*endpoint competition MSE + 0.5*all-year competition MSE',
            'stop_rule':'both arms have no improvement for 8 consecutive epochs or shared maximum 60 epochs',
            'device':torch.cuda.get_device_name(0),'process_only_sleep_prevention':awake,
            'versions':{n:importlib.metadata.version(n) for n in ['torch','numpy']}})
        torch.cuda.reset_peak_memory_stats()
        log(run,f'V2 full training: {count} trajectories, {sum(p.numel() for p in base.parameters()):,} parameters each; two matched arms; run={run}')
        for epoch in range(epoch_start_at,config['epochs']+1):
            beginning=time.perf_counter();last_log=beginning;last_save=beginning
            order=np.random.default_rng(config['seed']+epoch).permutation(count)
            start_at=resume_batch if epoch==epoch_start_at else 0
            if not start_at: sums={'direct':0.,'recursive':0.}
            for model in models.values():model.train()
            for start in range(start_at,count,batch):
                rows=torch.as_tensor(order[start:start+batch],device='cuda')
                x=data['climate'][rows//15]
                for mode,model in models.items():
                    optimizers[mode].zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['amp_bfloat16']):
                        pred=model(x,data['initial'][rows],data['base'][rows],data['age'][rows],mode)
                        loss=matched_loss(pred,data['truth'][rows],config['endpoint_loss_weight'])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
                    optimizers[mode].step();sums[mode]+=float(loss.detach())*len(rows)
                seen=start+len(rows)
                if time.perf_counter()-last_log>=30:
                    log(run,f'Epoch {epoch}: {seen}/{count}; direct loss={sums["direct"]/seen:.6f}; recursive loss={sums["recursive"]/seen:.6f}')
                    update_status(run,outputs,{'status':'training','epoch':epoch,'seen':seen,'best':best})
                    last_log=time.perf_counter()
                if time.perf_counter()-last_save>=config['checkpoint_interval_seconds']:
                    last_checkpoint(run,models,optimizers,best,stale,history,epoch,seen,sums)
                    last_save=time.perf_counter()
            row={'epoch':epoch,'training_loss':{k:v/count for k,v in sums.items()}}
            for mode,model in models.items():
                prediction,metrics=evaluate(model,mode,val,config)
                score=metrics['validation']['score'];row[mode]=metrics
                if mode not in best or score<best[mode]['score']-config['min_delta']:
                    best[mode]={'score':score,'epoch':epoch};stale[mode]=0
                    atomic_save(run/('best_'+mode+'.pt'),{'state_dict':model.state_dict(),'mode':mode,
                        'monthly_hidden':config['monthly_hidden'],'annual_hidden':config['annual_hidden']})
                    np.save(run/(mode+'_validation_trajectory.npy'),prediction,allow_pickle=False)
                else:stale[mode]+=1
                for group in optimizers[mode].param_groups:group['lr']*=config['lr_decay']
            row['seconds']=time.perf_counter()-beginning;history.append(row)
            write_json(run/'history.json',history)
            log(run,f'Epoch {epoch} complete ({row["seconds"]:.1f}s): direct={row["direct"]["validation"]["score"]:.8f}; recursive={row["recursive"]["validation"]["score"]:.8f}')
            last_checkpoint(run,models,optimizers,best,stale,history,epoch+1,0,{'direct':0.,'recursive':0.})
            update_status(run,outputs,{'status':'training','epoch':epoch,'seen':count,'best':best})
            if all(v>=config['patience'] for v in stale.values()):
                log(run,'Both arms reached the predefined stopping rule.');break
        update_status(run,outputs,{'status':'final_evaluation','epoch':history[-1]['epoch'],'seen':count,'best':best})
        held_root=Path(config['artifact_dir'])/'runs'/config['historical_check_run']
        held=np.load(held_root/'holdout_site_ids.npy',mmap_mode='r')
        final={}
        for mode,model in models.items():
            model.load_state_dict(torch.load(run/('best_'+mode+'.pt'),map_location='cuda',weights_only=True)['state_dict'])
            reloaded,metrics=evaluate(model,mode,val,config)
            saved=np.load(run/(mode+'_validation_trajectory.npy'),mmap_mode='r')
            np.testing.assert_allclose(reloaded,saved,rtol=1e-5,atol=1e-6)
            metrics['best_epoch']=best[mode]['epoch'];metrics['reload_verified']=True
            metrics['historical_test_subset']=evaluate_external(model,mode,config,stats,held)
            metrics['future_sample']=evaluate_external(model,mode,config,stats)
            metrics['model_sha256']=sha256(run/('best_'+mode+'.pt'))
            final[mode]=metrics
        after,_=source_fingerprint(config)
        if after!=fp:raise ValueError('Original training source metadata changed')
        result={'finished_at':now(),'run':str(run),'epochs_run':len(history),'results':final,
                'elapsed_seconds_this_process':time.perf_counter()-started,
                'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
                'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
                'source_fingerprint_unchanged':True,'uploaded':False}
        write_json(run/'metrics.json',result);write_json(outputs/'V2_完整训练结果.json',result)
        update_status(run,outputs,{'status':'complete','epoch':history[-1]['epoch'],'seen':count,'best':best})
        log(run,'V2 paired full training and final checks complete.')
    except Exception as e:
        (run/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        update_status(run,outputs,{'status':'failed','best':best,'error':str(e)})
        raise
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(PROJECT/'configs/v2.json'))
    parser.add_argument('--outputs',required=True)
    parser.add_argument('--resume')
    args=parser.parse_args()
    config=load_config(Path(args.resume)/'config.json' if args.resume else args.config)
    train(config,args.outputs,args.resume)
