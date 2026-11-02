"""Full-site early20 experiment. Late periods are evaluated after model selection."""
from __future__ import annotations
import copy
import ctypes
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

SUITE=Path(sys.argv[1]).resolve()
import json
CFG=json.loads((SUITE/'config.json').read_text(encoding='utf-8'))
sys.path.insert(0,CFG['base_source'])
from v34_common import (AGES,SCALE,now,sha256,source_fingerprint,read_json,write_json,
    progress,save_torch,resources,replace_retry)
import torch
from process_model import StateProcess,objective

ARMS=['independent','height_conditioned']


def data(split):
    cache=Path(CFG['cache'])
    return {'ids':np.load(cache/(split+'_ids.npy'),mmap_mode='r'),
        'y':np.load(cache/(split+'_y.npy'),mmap_mode='r'),
        'x':np.load(Path(CFG['data_dir'])/'data_global/glob_X_fea.npy',mmap_mode='r')}


def batch(d,sites,stats,start=0):
    sites=np.asarray(sites,dtype='int64')
    x=np.array(d['x'][d['ids'][sites],start:start+20],dtype='float32')
    active=stats['x_std']>np.float32(1.01e-8)
    x-=stats['x_mean'];x/=np.where(active,stats['x_std'],1.);x[...,~active]=0.
    initial=np.array(d['y'][sites,:,start,:4],dtype='float32')
    initial=(initial-stats['y_mean'][:4])/stats['y_std'][:4]
    profile=np.concatenate([initial[:,:,0],initial[:,:,1]],axis=1)
    inputs={'climate':x,'initial':initial,'profile':profile,
            'age':np.broadcast_to((AGES+start).astype('float32'),(len(sites),15)).copy()}
    truth=(np.array(d['y'][sites,:,start+1:start+21,:4],dtype='float32')-stats['y_mean'][:4])/stats['y_std'][:4]
    if not all(np.isfinite(v).all() for v in [*inputs.values(),truth]):raise ValueError('Nonfinite experiment batch')
    return inputs,truth


def to_cuda(host):
    inputs,truth=host
    return {k:torch.from_numpy(np.ascontiguousarray(v)).cuda() for k,v in inputs.items()},torch.from_numpy(np.ascontiguousarray(truth)).cuda()


def step(model,opt,inputs,truth,ratio):
    model.train();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=model(**inputs);loss=objective(p,truth,ratio)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    if not torch.isfinite(loss):raise ValueError('Nonfinite training objective')
    opt.step()
    return float(loss.detach()),float(norm)


@torch.inference_mode()
def evaluate(model,d,stats,label,save=False):
    model.eval();out=np.empty((len(d['ids'])*15,2),dtype='float32')
    # Time convention matches the registered old early20 GRU evaluation.
    start=20 if label.startswith('late_') else 0
    annual=np.zeros((20,2),dtype='float64');neg=np.zeros(4,dtype='int64')
    then=time.monotonic()
    for first in range(0,len(d['ids']),CFG['batch_sites']):
        stop=min(first+CFG['batch_sites'],len(d['ids']))
        inputs,truth=to_cuda(batch(d,np.arange(first,stop),stats,start))
        with torch.autocast('cuda',dtype=torch.bfloat16):pz=model(**inputs)
        physical=pz.float().cpu().numpy()*stats['y_std'][:4]+stats['y_mean'][:4]
        if not np.isfinite(physical).all():raise ValueError('Nonfinite free rollout')
        neg+=(physical<0).sum((0,1,2))
        p=np.maximum(physical[...,:2]/SCALE,0.)
        y=np.array(d['y'][first:stop,:,start+1:start+21,:2],dtype='float64')/SCALE
        annual+=((p-y)**2).sum((0,1))
        out[first*15:stop*15]=p[:,:,-1].reshape(-1,2)
        if time.monotonic()-then>25:
            progress(SUITE,'P1','evaluation',split=label,sites=stop);then=time.monotonic()
    from carbonglobe.core import metric
    truth=(np.array(d['y'][:,:,start+20,:2],dtype='float64')/SCALE).reshape(-1,2)
    scores=metric(out,truth,np.tile(AGES+start,len(d['ids'])))
    scores.update(start=start,years=20,raw_negative_fraction_by_state=(neg/(len(d['ids'])*15*20)).tolist(),
                  annual_target_mse=(annual/(len(d['ids'])*15)).tolist())
    if save:np.save(SUITE/(label+'_endpoint.npy'),out,allow_pickle=False)
    return out,scores


def prepare():
    original=read_json(Path(CFG['cache'])/'metadata.json')
    fingerprint,_=source_fingerprint(CFG)
    if fingerprint!=original['identity']['original_source_fingerprint']:raise ValueError('Original data changed')
    all_ids=[]
    for split,count in [('train',52814),('val',338),('holdout',1000)]:
        for suffix in ['ids.npy','y.npy']:
            p=Path(CFG['cache'])/(split+'_'+suffix)
            if sha256(p)!=original['sha256'][p.name]:raise ValueError('Cache hash changed')
        d=data(split)
        if len(d['ids'])!=count or d['y'].shape!=(count,15,41,7):raise ValueError('Bad data dimensions')
        if any(d[k].flags.writeable for k in d):raise ValueError('Writable source array')
        all_ids.append(np.array(d['ids']))
    if len(np.unique(np.concatenate(all_ids)))!=54152:raise ValueError('Overlapping sites')
    protocol=read_json(Path(CFG['stats_protocol']))
    if protocol['early_sha256']!=sha256(Path(CFG['stats_path'])):raise ValueError('Early statistics differ')
    if protocol['early_forcing_values_per_channel']!=52814*20*12 or protocol['early_state_values_per_target']!=52814*15*21:
        raise ValueError('Statistics period not isolated')
    stats=dict(np.load(CFG['stats_path'],allow_pickle=False))
    shutil.copy2(CFG['stats_path'],SUITE/'normalization.npz')
    record={'prepared_at':now(),'original_fingerprint':fingerprint,'stats_protocol':protocol,
        'source_sha256':{p.name:sha256(p) for p in (SUITE/'source').glob('*.py')},
        'best0085_manifest_sha256':sha256(Path(CFG['best_archive'])/'manifest.json')}
    write_json(SUITE/'input_checks.json',record)
    return stats,record


def preflight(stats,ratio):
    torch.manual_seed(7801);torch.cuda.manual_seed_all(7801)
    d=data('train');model=StateProcess(True).cuda()
    torch.nn.init.normal_(model.height_delta.weight,std=.002)
    torch.nn.init.normal_(model.remaining_delta[-1].weight,std=.002)
    inputs,truth=to_cuda(batch(d,np.arange(2),stats))
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        p=model(**inputs);changed={k:v.clone() for k,v in inputs.items()};changed['climate'][:,10:]+=3.
        torch.testing.assert_close(p[:,:,:10],model(**changed)[:,:,:10],rtol=0.,atol=0.)
    mock=dict(d);mock['ids']=d['ids'][:2];mock['y']=np.array(d['y'][:2])
    before,_=batch(mock,np.arange(2),stats);mock['y'][:,:,1:]+=50.
    after,_=batch(mock,np.arange(2),stats)
    for k in before:np.testing.assert_array_equal(before[k],after[k])
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['learning_rate'],weight_decay=.0001,fused=True)
    step(model,opt,inputs,truth,ratio)
    save_torch(SUITE/'工程检查断点.pt',{'model':model.state_dict(),'optimizer':opt.state_dict()})
    loss,_=step(model,opt,inputs,truth,ratio)
    expected={k:v.clone() for k,v in model.state_dict().items()}
    restored=StateProcess(True).cuda();other=torch.optim.AdamW(restored.parameters(),lr=CFG['learning_rate'],weight_decay=.0001,fused=True)
    checkpoint=torch.load(SUITE/'工程检查断点.pt',map_location='cuda',weights_only=True)
    restored.load_state_dict(checkpoint['model']);other.load_state_dict(checkpoint['optimizer'])
    restored_loss,_=step(restored,other,inputs,truth,ratio)
    if loss!=restored_loss or not all(torch.equal(expected[k],v) for k,v in restored.state_dict().items()):
        raise ValueError('Checkpoint next update changed')
    large,large_truth=to_cuda(batch(d,np.arange(CFG['batch_sites']),stats))
    step(model,opt,large,large_truth,ratio)
    check={'finished_at':now(),'causal_prefix_exact':True,'no_future_state_in_forward':True,
           'checkpoint_next_update_exact':True,'actual_batch_sites':CFG['batch_sites'],
           'parameters_per_arm':sum(p.numel() for p in model.parameters()),'attention_layers':0,
           'cuda_peak_GiB':torch.cuda.max_memory_allocated()/2**30}
    write_json(SUITE/'preflight_checks.json',check)
    del model,opt,inputs,truth,p,changed,checkpoint,restored,other,expected,large,large_truth
    gc.collect();torch.cuda.empty_cache()


def preserve(before):
    if source_fingerprint(CFG)[0]!=before['original_fingerprint']:raise ValueError('Original data changed')
    if sha256(Path(CFG['best_archive'])/'manifest.json')!=before['best0085_manifest_sha256']:raise ValueError('0.085 release changed')
    for name,digest in before['source_sha256'].items():
        if sha256(SUITE/'source'/name)!=digest:raise ValueError('Running source changed')


def run():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    stats,before=prepare()
    ratio=torch.as_tensor(stats['y_std'][:2]/SCALE,dtype=torch.float32,device='cuda')
    preflight(stats,ratio)
    torch.manual_seed(CFG['seed']);torch.cuda.manual_seed_all(CFG['seed'])
    base=StateProcess(False).cuda();coupled=copy.deepcopy(base);coupled.coupled=True
    models=dict(zip(ARMS,[base,coupled]))
    opts={a:torch.optim.AdamW(m.parameters(),lr=CFG['learning_rate'],weight_decay=.0001,fused=True) for a,m in models.items()}
    identity={'config':sha256(SUITE/'config.json'),'source':sha256(SUITE/'source_sha256.json'),'stats':sha256(SUITE/'normalization.npz')}
    history=[];best={a:float('inf') for a in ARMS};stale={a:0 for a in ARMS}
    epoch=1;offset=0;sums={a:0. for a in ARMS};checkpoint_epoch=1;training_finished=False
    if (SUITE/'last.pt').exists():
        old=torch.load(SUITE/'last.pt',map_location='cuda',weights_only=True)
        if old['identity']!=identity:raise ValueError('Resume experiment identity differs')
        for a in ARMS:models[a].load_state_dict(old['models'][a]);opts[a].load_state_dict(old['optimizers'][a])
        epoch,offset,history,best,stale,sums=[old[k] for k in ['epoch','offset','history','best','stale','sums']]
        torch.set_rng_state(old['rng'].cpu());torch.cuda.set_rng_state(old['cuda_rng'].cpu())
        checkpoint_epoch=epoch
    train,val,held=data('train'),data('val'),data('holdout')
    def save(e,o):
        save_torch(SUITE/'last.pt',{'identity':identity,'models':{a:m.state_dict() for a,m in models.items()},
            'optimizers':{a:x.state_dict() for a,x in opts.items()},'epoch':e,'offset':o,
            'history':history,'best':best,'stale':stale,'sums':sums,
            'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()})
    try:
        if not all(stale[a]>=CFG['patience'] for a in ARMS):
            for epoch in range(epoch,CFG['epochs']+1):
                checkpoint_epoch=epoch;started=time.monotonic();last=started;saved_at=started;start_offset=offset
                order=np.random.default_rng(CFG['seed']+epoch).permutation(52814)
                for first in range(offset,52814,CFG['batch_sites']):
                    stop=min(first+CFG['batch_sites'],52814);inputs,truth=to_cuda(batch(train,order[first:stop],stats))
                    for a,m in models.items():
                        loss,_=step(m,opts[a],inputs,truth,ratio);sums[a]+=loss*(stop-first)
                    offset=stop
                    if time.monotonic()-saved_at>120:save(epoch,offset);saved_at=time.monotonic()
                    if time.monotonic()-last>25 or first==start_offset:
                        progress(SUITE,'P1','training',epoch=epoch,sites_seen=offset,trajectories_seen=offset*15,
                            expected_trajectories=792210,arms=ARMS,elapsed_seconds=time.monotonic()-started,
                            estimated_training_epoch_seconds=(time.monotonic()-started)*52814/max(1,offset-start_offset))
                        last=time.monotonic()
                if offset!=52814:raise ValueError('Incomplete full-site epoch')
                save(epoch,offset);scores={}
                for a,m in models.items():
                    _,score=evaluate(m,val,stats,'early_validation');scores[a]=score
                    value=score['score']
                    if value<best[a]-1e-6:
                        best[a],stale[a]=value,0
                        save_torch(SUITE/('best_'+a+'.pt'),{'model':m.state_dict(),'identity':identity,'epoch':epoch,'validation':score})
                    else:stale[a]+=1
                item={'epoch':epoch,'train_sites':52814,'train_trajectories':792210,'years':20,
                    'train_losses':{a:sums[a]/52814 for a in ARMS},'validation':scores,'best':best.copy(),
                    'stale':stale.copy(),'seconds':time.monotonic()-started}
                history.append(item);write_json(SUITE/'history.json',history)
                for opt in opts.values():
                    for g in opt.param_groups:g['lr']*=.97
                offset=0;sums={a:0. for a in ARMS};checkpoint_epoch=epoch+1;save(epoch+1,0)
                progress(SUITE,'P1','epoch_complete',epoch=epoch,validation={a:scores[a]['score'] for a in ARMS},
                    best=best,stale=stale,train_sites=52814,train_trajectories=792210,epoch_seconds=item['seconds'])
                if all(stale[a]>=CFG['patience'] for a in ARMS):break
        training_finished=True
        results={}
        for a,m in models.items():
            state=torch.load(SUITE/('best_'+a+'.pt'),map_location='cuda',weights_only=True);m.load_state_dict(state['model'])
            result={'best_epoch':state['epoch'],'evaluations':{}}
            for label,d in [('early_validation',val),('early_holdout',held),('late_validation',val),('late_holdout',held)]:
                _,score=evaluate(m,d,stats,label)
                result['evaluations'][label]=score
            result['model_sha256']=sha256(SUITE/('best_'+a+'.pt'));results[a]=result
        old=read_json(Path(CFG['reference_gru'])/'metrics.json')['results']['profile']
        baseline=old['late_historical_check']['endpoint']['nonnegative']
        result={'finished_at':now(),'all_epochs_full_52814sites_15ages':True,'epochs':len(history),
            'train_period':[0,20],'late_evaluation_period':[20,40],
            'late_used_for_checkpoint_or_hyperparameter_selection_in_this_fit':False,
            'late_used_for_future_resource_decision':True,
            'results':results,'old_GRU_profile_late_reference':baseline,
            'reference_architecture_and_budget_differ':True,'paired_new_arms_differ_only_in_predicted_height_condition':True,
            'no_actions_or_future_states_supplied':True,'future_competition_score':None,'new_submission_files':False}
        control=results['independent']['evaluations']['late_holdout'];new=results['height_conditioned']['evaluations']['late_holdout']
        result['coupled_relative_change_vs_control']=new['score']/control['score']-1
        result['coupled_relative_change_vs_old_GRU']=new['score']/baseline['score']-1
        result['followup_full40_resource_gate']=bool(new['score']<=baseline['score']*.9 and new['score']<=control['score']*.95
            and new['height_mse']<=baseline['height_mse']*1.02 and new['agb_mse']<=baseline['agb_mse']*1.02)
        preserve(before);write_json(SUITE/'results.json',result)
        lines=['# P1生态状态反馈跨时期实验','', '完成时间：'+result['finished_at'], '',
          '每轮52,814站点×15林龄，共792,210条20年轨迹；没有抽掉训练站点或林龄。后20年仅在训练结束后评价。', '',
          '| 方案 | 前期验证 | 后期验证 | 后期历史检查 |','|---|---:|---:|---:|']
        for a,v in results.items():
            e=v['evaluations'];lines.append(f"| {a} | {e['early_validation']['score']:.8f} | {e['late_validation']['score']:.8f} | {e['late_holdout']['score']:.8f} |")
        lines+=['',f"旧GRU后期历史检查参考：{baseline['score']:.8f}。旧模型预算与结构不同；两组新模型的配对差异才用于判断显式树高关联。",'',
          '该结果不是比赛公开分数，也不是新的完全未接触盲测。没有自动运行40年正式训练或生成提交文件。', '',
          '40年后续资源门槛：新关联模型后期误差相对旧GRU至少降低10%，相对同结构独立输出对照至少降低5%，两个目标各自相对旧GRU不恶化超过2%。达不到时停止该路线，不追加轮次等待所谓涌现。']
        (SUITE/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        progress(SUITE,'P1','complete',resource_gate_passed=result['followup_full40_resource_gate'],results={a:v['evaluations']['late_holdout']['score'] for a,v in results.items()})
        return result
    except BaseException:
        if not training_finished:save(checkpoint_epoch,offset)
        raise


def main():
    state={'started_at':now(),'pid':os.getpid(),'status':'running','suite':str(SUITE),
           'training_scope':'all52814sites x15ages, early20 only','automatic_submission':False}
    write_json(SUITE/'state.json',state)
    k=ctypes.windll.kernel32
    k.SetThreadExecutionState.argtypes=[ctypes.c_uint]
    k.SetThreadExecutionState.restype=ctypes.c_uint
    state['sleep_inhibition_accepted']=bool(k.SetThreadExecutionState(0x80000001))
    try:
        result=run();state.update(status='complete',finished_at=now(),resource_gate_passed=result['followup_full40_resource_gate'])
    except BaseException:
        state.update(status='failed',finished_at=now(),error=traceback.format_exc())
        (SUITE/'error.txt').write_text(state['error'],encoding='utf-8');raise
    finally:
        write_json(SUITE/'state.json',state);k.SetThreadExecutionState(0x80000000)
        notice='P1全站点跨时期实验完成，请查看实验报告。' if state['status']=='complete' else 'P1实验异常，已保存日志和断点。'
        (SUITE/'完成通知.txt').write_text(now()+'\n'+notice,encoding='utf-8')
        helper=SUITE/'notice.py';helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe P1",0x40)\n',encoding='utf-8')
        subprocess.Popen([str(Path(CFG['project'])/'.venv/Scripts/pythonw.exe'),'-B',str(helper),notice],creationflags=subprocess.CREATE_NO_WINDOW)

if __name__=='__main__':main()
