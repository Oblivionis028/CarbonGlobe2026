"""Matched full-site GRUs: zero context versus known 15-age initial profile."""
from __future__ import annotations
import copy
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from torch import nn
from .core import AGES, SCALE, SCENARIOS, now, sha256
from .fullcg_data import open_stream, site_blocks
from .v2 import matched_loss
from .v2_closeout import AnchorGRU
from .data import zip_memmap
from .profile_data import (ARMS, initial_features, restore_future, endpoint, distribution,
    source_preserved, status, read_json, write_json, replace_retry)


class ProfileGRU(AnchorGRU):
    def __init__(self, monthly_hidden=128, annual_hidden=256):
        super().__init__(monthly_hidden,annual_hidden)
        self.initial = nn.Linear(38,annual_hidden)
        self.annual = nn.GRUCell(monthly_hidden+41,annual_hidden)


def make_block(data,positions,stats,start=0,years=40,device='cuda'):
    positions=np.asarray(positions,dtype='int64')
    raw=np.array(data['x'][data['ids'][positions],start:start+years],dtype='float32')
    raw-=stats['x_mean']; raw/=stats['x_std']+1e-10
    annual=np.array(data['y'][positions,:,start:start+years+1],dtype='float32')
    initial=annual[:,:,0]
    own,base=initial_features(initial,stats,'control')
    context,_=initial_features(initial,stats,'profile')
    values={'climate':raw,'control':own,'profile':context,'base':base,
        'age':np.tile(AGES+start,len(positions)).astype('float32'),
        'truth':(annual[:,:,1:,:2].reshape(-1,years,2)/SCALE).astype('float32')}
    return {k:torch.as_tensor(v,device=device) for k,v in values.items()}


def eager_step(model,optimizer,inputs,truth):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=model(*inputs,'anchored')
        loss=matched_loss(p,truth,.5)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
        raise ValueError('Nonfinite GRU loss/gradient')
    optimizer.step()
    return p.detach(),loss.detach(),norm.detach()


class PairedSteps:
    """Reuse the already validated annual CUDA graph; both arms remain anchored."""
    def __init__(self,models,optimizers,batch_size,use_graph=True):
        self.models,self.optimizers,self.batch_size=models,optimizers,batch_size
        self.captures={}
        self.use_graph=use_graph
    def run(self,arm,inputs,truth):
        if not self.use_graph:
            return eager_step(self.models[arm],self.optimizers[arm],inputs,truth)
        from annual_graph_optimization import CapturedAnnualStep
        if arm not in self.captures:
            if len(truth)!=self.batch_size:
                return eager_step(self.models[arm],self.optimizers[arm],inputs,truth)
            pool=next(iter(self.captures.values())).graph.pool() if self.captures else None
            self.captures[arm]=CapturedAnnualStep(self.models[arm],self.optimizers[arm],inputs,truth,'anchored',pool)
        return self.captures[arm].run(inputs,truth)


def save_pt(path,value):
    path=Path(path)
    temp=path.with_suffix('.pt.tmp')
    torch.save(value,temp)
    replace_retry(temp,path)


@torch.inference_mode()
def evaluate(model,arm,data,stats,cfg,start=0,years=40):
    model.eval()
    prediction=np.empty((len(data['ids'])*15,years,2),dtype='float32')
    truth=np.empty_like(prediction)
    for first in range(0,len(data['ids']),cfg['evaluation_site_block']):
        stop=min(first+cfg['evaluation_site_block'],len(data['ids']))
        block=make_block(data,np.arange(first,stop),stats,start,years)
        for row in range(0,len(block['base']),cfg['validation_batch_size']):
            rows=torch.arange(row,min(len(block['base']),row+cfg['validation_batch_size']),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(block['climate'][rows//15],block[arm][rows],block['base'][rows],block['age'][rows],'anchored')
            if not torch.isfinite(p).all():
                raise ValueError('Nonfinite held GRU output')
            prediction[first*15+row:first*15+row+len(rows)]=p.float().cpu().numpy()
        truth[first*15:stop*15]=block['truth'].cpu().numpy()
    ages=np.tile(AGES+start,len(data['ids']))
    scores={str(t):endpoint(prediction[:,t-1],truth[:,t-1],ages) for t in sorted({1,10,years,*([20,30] if years==40 else [])}) if t<=years}
    return prediction,{'endpoint':scores[str(years)],'year_scores':scores,'start':start,'years':years}


@torch.inference_mode()
def future_predict(models,stats,cfg,root,suite,name):
    arrays={a:np.lib.format.open_memmap(root/(a+'_future_raw_scaled.npy'),mode='w+',dtype='float32',shape=(185130,2)) for a in ARMS}
    for m in models.values():m.eval()
    last=time.perf_counter()
    for si,scenario in enumerate(SCENARIOS):
        path=Path(cfg['test_dir'])/('test_'+scenario+'.npz')
        x,y=zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
        for first in range(0,6171,cfg['evaluation_site_block']):
            stop=min(first+cfg['evaluation_site_block'],6171)
            climate=np.array(x[first:stop],dtype='float32')
            climate-=stats['x_mean'];climate/=stats['x_std']+1e-10
            initial=restore_future(y[first:stop])
            own,base=initial_features(initial,stats,'control')
            context,_=initial_features(initial,stats,'profile')
            block={k:torch.as_tensor(v,device='cuda') for k,v in {'climate':climate,'control':own,'profile':context,
                'base':base,'age':np.tile(AGES,stop-first).astype('float32')}.items()}
            for offset in range(0,len(base),cfg['validation_batch_size']):
                rows=torch.arange(offset,min(offset+cfg['validation_batch_size'],len(base)),device='cuda')
                for arm,m in models.items():
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        p=m(block['climate'][rows//15],block[arm][rows],block['base'][rows],block['age'][rows],'anchored')[:,-1]
                    if not torch.isfinite(p).all():raise ValueError('Nonfinite future GRU output')
                    begin=si*92565+first*15+offset
                    arrays[arm][begin:begin+len(rows)]=p.float().cpu().numpy()
            if time.perf_counter()-last>=25:
                status(suite,name,'future_prediction',scenario=scenario,sites=stop)
                last=time.perf_counter()
        for p in arrays.values():p.flush()
    return {a:{s:distribution(p[i*92565:(i+1)*92565]) for i,s in enumerate(SCENARIOS)} for a,p in arrays.items()}


def run(cfg,suite,seed=None,window='history40'):
    suite=Path(suite);seed=cfg['seed'] if seed is None else seed
    name='gru_'+window+'_seed'+str(seed)
    root=suite/name;root.mkdir(exist_ok=True)
    if (root/'metrics.json').exists():return read_json(root/'metrics.json')
    started=time.perf_counter()
    torch.set_num_threads(cfg['gru_threads']);torch.manual_seed(seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable, no silent CPU training')
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    stats_path=suite/('early20_normalization.npz' if window=='early20' else 'normalization.npz')
    stats=dict(np.load(stats_path,allow_pickle=False))
    years=20 if window=='early20' else 40
    base=ProfileGRU(cfg['monthly_hidden'],cfg['annual_hidden']).cuda()
    models={'control':base,'profile':copy.deepcopy(base)}
    optimizers={a:torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']) for a,m in models.items()}
    history=[];best={};stale={a:0 for a in ARMS}
    epoch_start_index,first_block,first_offset,seen=1,0,0,0
    sums={a:0. for a in ARMS}
    identity={'config_sha256':sha256(suite/'config.json'),'seed':seed,'window':window,'normalization_sha256':sha256(stats_path)}
    if (root/'last.pt').exists():
        old=torch.load(root/'last.pt',map_location='cuda',weights_only=True)
        if old['identity']!=identity:raise ValueError('Checkpoint identity changed')
        for a in ARMS:
            models[a].load_state_dict(old['models'][a]);optimizers[a].load_state_dict(old['optimizers'][a])
        history,best,stale=old['history'],old['best'],old['stale']
        epoch_start_index,first_block,first_offset,seen=(old[k] for k in ['epoch','block','offset','seen'])
        sums=old['sums']
        torch.set_rng_state(old['torch_rng'].cpu());torch.cuda.set_rng_state(old['cuda_rng'].cpu())
    train=open_stream(cfg,cfg['cache'],'train');val=open_stream(cfg,cfg['cache'],'val')
    if len(train['ids'])!=52814:raise ValueError('Full training site count changed')
    write_json(root/'protocol.json',{'created_at':now(),'name':name,'train_sites':52814,'trajectories_per_epoch':792210,
        'horizon_years':years,'paired_initial_weights_equal':True,'same_parameter_count':True,
        'parameters_per_arm':sum(p.numel() for p in base.parameters()),'same_minibatch_order':True,
        'stop':'both arms stale 8 full epochs, maximum 60','selection':'338-site training-window endpoint MSE after final zero floor',
        'profile':'30 known initial values, no future state inputs','normalization_sha256':sha256(stats_path)})
    steps=PairedSteps(models,optimizers,cfg['batch_size'],cfg['annual_cuda_graph'])
    torch.cuda.reset_peak_memory_stats()
    def checkpoint(epoch,block,offset,seen,sums):
        save_pt(root/'last.pt',{'identity':identity,'models':{a:m.state_dict() for a,m in models.items()},
            'optimizers':{a:o.state_dict() for a,o in optimizers.items()},'history':history,'best':best,'stale':stale,
            'epoch':epoch,'block':block,'offset':offset,'seen':seen,'sums':sums,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()})
    try:
        if not all(stale[a]>=cfg['patience'] for a in ARMS):
            for epoch in range(epoch_start_index,cfg['epochs']+1):
                tick=time.perf_counter();save_at=tick;report_at=tick
                resume=epoch==epoch_start_index and (first_block>0 or first_offset>0)
                if not resume:seen=0;sums={a:0. for a in ARMS}
                initial_seen=seen
                accum={a:torch.tensor(sums[a],dtype=torch.float64,device='cuda') for a in ARMS}
                for m in models.values():m.train()
                for bi,positions in enumerate(site_blocks(52814,cfg['training_site_block'],seed,epoch)):
                    if resume and bi<first_block:continue
                    block=make_block(train,positions,stats,0,years)
                    order=np.random.default_rng(np.random.SeedSequence([seed,epoch,bi])).permutation(len(positions)*15)
                    begin=first_offset if resume and bi==first_block else 0
                    for offset in range(begin,len(order),cfg['batch_size']):
                        rows=torch.as_tensor(order[offset:offset+cfg['batch_size']],device='cuda')
                        climate=block['climate'][rows//15]
                        for arm in ARMS:
                            p,loss,norm=steps.run(arm,(climate,block[arm][rows],block['base'][rows],block['age'][rows]),block['truth'][rows])
                            accum[arm].add_(loss.double()*len(rows))
                        seen+=len(rows)
                        if time.perf_counter()-report_at>=25:
                            estimate=(time.perf_counter()-tick)*792210/max(1,seen-initial_seen)
                            status(suite,name,'training',epoch=epoch,seen=seen,total=792210,best=best,
                                   estimated_epoch_seconds=estimate,validation_sites=338)
                            report_at=time.perf_counter()
                        if time.perf_counter()-save_at>=cfg['checkpoint_interval_seconds']:
                            nb,no=bi,offset+len(rows)
                            if no>=len(order):nb,no=bi+1,0
                            checkpoint(epoch,nb,no,seen,{a:float(v.item()) for a,v in accum.items()})
                            save_at=time.perf_counter()
                    del block,rows,climate,p,loss,norm
                if seen!=792210:raise ValueError('Incomplete full-site epoch')
                record={'epoch':epoch,'training_loss':{a:float(v.item())/seen for a,v in accum.items()}}
                for arm,m in models.items():
                    prediction,scores=evaluate(m,arm,val,stats,cfg,0,years)
                    score=scores['endpoint']['nonnegative']['score'];record[arm]=scores
                    if arm not in best or score<best[arm]['score']-cfg['min_delta']:
                        best[arm]={'score':score,'epoch':epoch};stale[arm]=0
                        save_pt(root/('best_'+arm+'.pt'),{'state_dict':m.state_dict(),'arm':arm,'seed':seed,'years':years})
                        np.save(root/(arm+'_validation_trajectory.npy'),prediction,allow_pickle=False)
                    else:stale[arm]+=1
                    for group in optimizers[arm].param_groups:group['lr']*=cfg['lr_decay']
                record['seconds']=time.perf_counter()-tick;history.append(record)
                write_json(root/'history.json',history)
                checkpoint(epoch+1,0,0,0,{a:0. for a in ARMS})
                status(suite,name,'epoch_complete',epoch=epoch,seconds=record['seconds'],best=best,
                       validation={a:record[a]['endpoint']['nonnegative']['score'] for a in ARMS})
                if all(stale[a]>=cfg['patience'] for a in ARMS):break
        status(suite,name,'final_evaluation',best=best)
        results={};held=open_stream(cfg,cfg['cache'],'holdout')
        for arm,m in models.items():
            m.load_state_dict(torch.load(root/('best_'+arm+'.pt'),map_location='cuda',weights_only=True)['state_dict'])
            vp,vs=evaluate(m,arm,val,stats,cfg,0,years)
            np.testing.assert_allclose(vp,np.load(root/(arm+'_validation_trajectory.npy'),mmap_mode='r'),rtol=1e-5,atol=1e-6)
            hp,hs=evaluate(m,arm,held,stats,cfg,0,years)
            np.save(root/(arm+'_historical_check_trajectory.npy'),hp,allow_pickle=False)
            item={'validation':vs,'historical_check':hs,'best_epoch':best[arm]['epoch'],
                'model_sha256':sha256(root/('best_'+arm+'.pt')),'reload_verified':True}
            if years==20:
                for split,data in [('validation',val),('historical_check',held)]:
                    p,s=evaluate(m,arm,data,stats,cfg,20,20)
                    np.save(root/(arm+'_late_'+split+'_trajectory.npy'),p,allow_pickle=False)
                    item['late_'+split]=s
            results[arm]=item
        if years==40:
            future=future_predict(models,stats,cfg,root,suite,name)
            for a in ARMS:results[a]['future']=future[a]
        result={'finished_at':now(),'window':window,'seed':seed,'epochs_run':len(history),'results':results,
            'seconds_this_attempt':time.perf_counter()-started,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
            'source_preservation':source_preserved(cfg,suite),'uploaded':False}
        write_json(root/'metrics.json',result)
        status(suite,name,'complete',best=best,epochs_run=len(history))
        return result
    except Exception:
        (root/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        status(suite,name,'failed',error=traceback.format_exc()[-1500:])
        raise


def smoke(cfg,suite):
    """Test real batch shapes, both context modes and tail handling before full training."""
    torch.set_num_threads(2);torch.manual_seed(710)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    stats=dict(np.load(Path(suite)/'normalization.npz',allow_pickle=False))
    data=open_stream(cfg,cfg['cache'],'train')
    block=make_block(data,np.arange(18),stats,0,40)
    base=ProfileGRU().cuda();torch.nn.init.normal_(base.head[-1].weight,std=.01)
    original=copy.deepcopy(base)
    models={'control':base,'profile':copy.deepcopy(base)}
    opts={a:torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001) for a,m in models.items()}
    eager={a:copy.deepcopy(m) for a,m in models.items()}
    eopts={a:torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001) for a,m in eager.items()}
    steps=PairedSteps(models,opts,256,True)
    largest=0.
    for iteration,n in enumerate([256,256,146,256]):
        rows=torch.arange(n,device='cuda')
        if iteration==3:
            for m in models.values():m.eval();m.train()
        for arm in ARMS:
            inp=(block['climate'][rows//15],block[arm][rows],block['base'][rows],block['age'][rows])
            ref,loss,_=eager_step(eager[arm],eopts[arm],inp,block['truth'][rows])
            got,gloss,_=steps.run(arm,inp,block['truth'][rows])
            torch.testing.assert_close(ref,got,rtol=0,atol=0)
            torch.testing.assert_close(loss,gloss,rtol=0,atol=0)
            for p,q in zip(eager[arm].parameters(),models[arm].parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
                largest=max(largest,float((p-q).abs().max()))
                for key,v in eopts[arm].state[p].items():
                    torch.testing.assert_close(v,opts[arm].state[q][key],rtol=0,atol=0)
    # Future labels may change supervision, never the supplied known initial profile.
    changed=dict(data);changed['y']=np.array(data['y'][:18],copy=True)
    changed['ids']=np.array(data['ids'][:18]);changed['y'][:,:,1:]+=123.
    old=make_block(data,np.arange(2),stats,0,40,device='cpu')
    new=make_block(changed,np.arange(2),stats,0,40,device='cpu')
    for k in ['climate','control','profile','base','age']:
        torch.testing.assert_close(old[k],new[k],rtol=0,atol=0)
    if torch.equal(old['truth'],new['truth']):raise AssertionError('Supervision did not change')
    record={'checked_at':now(),'batch_sizes':[256,256,146,256],'years':40,'arms':list(ARMS),
        'graph_matches_eager_updates_exactly':True,'max_parameter_delta':largest,
        'future_label_changes_do_not_change_initial_inputs':True,'scientific_training':False}
    write_json(Path(suite)/'gpu_runtime_check.json',record)
    return record
