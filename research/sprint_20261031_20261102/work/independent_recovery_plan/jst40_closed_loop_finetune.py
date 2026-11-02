"""JST40: fixed five-epoch, full40-step closed-loop finetuning from completed JST1.

Default performs CPU engineering checks only, with no optimizer updates or CUDA
calls. --train is required for scientific training. Snapshots contain optimizer,
RNG and progress state, but there is no automatic resume interface. No future
prediction, CSV, submission, or best-public-model pointer update is provided.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PARENT=CHAT/'outputs/JST1_reviewed_full_20261101_115141'
EXPECTED_PARENT_SOURCE='9e17b935a9a6839004df364fd1367c9d9311cbebd4444ec47e85ccd3c1e0d7d7'
POINTER=CHAT/'outputs/JST40_当前任务.json'
SEED=20261026
EPOCHS=5
BATCH_SITES=512  # Freeze a separately identified version before training if a real 512-site GPU check OOMs.
LEARNING_RATE=1e-4
WEIGHT_DECAY=1e-4
BUDGET_SECONDS=900.


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def status(out,stage,**extra):
    value={'updated_at':now(),'output':str(out),'stage':stage,'training_active':stage=='training',**extra}
    write(out/'progress.json',value);write(POINTER,value)
    print(json.dumps(value,ensure_ascii=True),flush=True)


def parent_module():
    if not (PARENT/'results.json').exists() or not (PARENT/'manifest.json').exists():
        raise RuntimeError('JST1 is pending; completed nine-epoch warmstart required')
    manifest=read(PARENT/'manifest.json')['files'];result=read(PARENT/'results.json')
    if result['status']!='complete' or result['epochs_completed']!=9:
        raise RuntimeError('JST1 did not complete all nine fixed epochs')
    for rel in ('source.py','best.pt','results.json','history.json','normalization.npz','protocol.json','preservation_after.json'):
        if sha(PARENT/rel)!=manifest[rel]:raise ValueError('Changed parent artifact: '+rel)
    if manifest['source.py']!=EXPECTED_PARENT_SOURCE:raise ValueError('Parent Transition implementation differs')
    history=read(PARENT/'history.json')
    selected=min(history,key=lambda r:r['validation_0_to_40']['total_mse'])['epoch']
    checkpoint=torch.load(PARENT/'best.pt',map_location='cpu',weights_only=True)
    if selected!=result['selected_epoch'] or checkpoint['epoch']!=selected:
        raise ValueError('Parent common total-validation epoch mismatch')
    if checkpoint['source_sha256']!=EXPECTED_PARENT_SOURCE:raise ValueError('Warmstart source identity differs')
    spec=importlib.util.spec_from_file_location('jst40_frozen_parent',PARENT/'source.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,checkpoint,result,manifest['best.pt']


def closed_loop_loss(model,target_z,climate_z,amp=False,diagnostics=False):
    """The initial state alone is observed; all later seven-state inputs are predicted."""
    if target_z.shape[1:]!=(41,15,7) or climate_z.shape[1:]!=(40,12,136):
        raise ValueError('Full41-state/40-environment site-major layout required')
    size=target_z.shape[0];state=target_z[:,0]
    initial=state;annual_ha=state.new_zeros(());annual_z=state.new_zeros(())
    drift=None
    for t in range(40):
        previous=state
        with (torch.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext()):
            state=model(state,climate_z[:,t],torch.full((size,),float(t),device=state.device))
        if not torch.isfinite(state).all():raise FloatingPointError('Nonfinite predicted state in full40 rollout')
        error=state-target_z[:,t+1]
        ha=(error[...,:2]*model.y_std[:2]/model.scale).square().mean()
        annual_ha=annual_ha+ha/40.
        annual_z=annual_z+error.square().mean()/40.
        if diagnostics:drift=model._jst40_diagnostics(state,previous,initial,model,drift)
    loss=.45*ha+.45*annual_ha+.10*annual_z
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite full40 objective')
    return loss,{'endpoint_HAGB':ha.detach(),'annual_mean_HAGB':annual_ha.detach(),
                 'annual_mean_all7z':annual_z.detach()},drift


def cpu_checks(parent,checkpoint,stats,ids,ys,raw,out):
    parent.engineering(stats,ids,ys,raw,out)
    model=parent.Transition(stats).cpu();model.load_state_dict(checkpoint['state_dict'],strict=True)
    model._jst40_diagnostics=parent.rollout_diagnostics
    physical=torch.tensor(np.array(ys['train'][:2],dtype='float32').transpose(0,2,1,3))
    forcing=torch.tensor(np.array(raw[ids['train'][:2]],dtype='float32'))
    target=model.encode_y(physical);climate=(forcing-model.x_mean)/(model.x_std+1e-10)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    loss,terms,drift=closed_loop_loss(model,target,climate,diagnostics=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    model.zero_grad(set_to_none=True)
    # Synthetic known increments identify the temporal mean and endpoint, without fitting a model.
    class AddOne(torch.nn.Module):
        def __init__(self):
            super().__init__();self.y_std=torch.ones(7);self.scale=torch.ones(2);self.calls=[]
        def forward(self,state,environment,origin):
            self.calls.append((int(origin[0]),float(state[0,0,0])))
            return state+1.
    fake=AddOne();zeros=torch.zeros((2,41,15,7));cl=torch.zeros((2,40,12,136))
    synthetic,st,_=closed_loop_loss(fake,zeros,cl)
    annual=sum(t*t for t in range(1,41))/40.
    expected=.45*40**2+.45*annual+.1*annual
    np.testing.assert_allclose(float(synthetic),expected,rtol=1e-6,atol=1e-5)
    assert fake.calls==[(t,float(t)) for t in range(40)],'Teacher forcing or time origin error'
    receipt={'checked_at':now(),'CPU_only':True,'optimizer_updates':0,'formal_training_started':False,
        'parent_weight_load_strict':True,'full40_real_data_backward_finite':True,'weights_unchanged':True,
        'synthetic_full40_no_teacher_forcing_and_loss_weights':True,
        'batch_site_indices_real_global_environment_alignment':True,
        'real_CPU_loss':float(loss.detach()),'loss_terms':{k:float(v) for k,v in terms.items()},
        'all7_real_CPU_rollout_finite':True,'no_automatic_resume_interface':True,
        'GPU_and_full512_memory_not_checked':True,'source_sha256':sha(__file__)}
    write(out/'CPU_full40_checks.json',receipt)


def train(parent,checkpoint,stats,ids,ys,raw,out,provenance):
    write(out/'resource_start.json',parent.resources())
    torch.set_num_threads(2);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    model=parent.Transition(stats).cuda();model.load_state_dict(checkpoint['state_dict'],strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    generator=np.random.default_rng(SEED);history=[];best=float('inf');completed=0
    started=time.monotonic();last_saved=started
    for epoch in range(1,EPOCHS+1):
        model.train();order=generator.permutation(parent.COUNTS['train'])
        consumed=0;total=0.;term_sums={k:0. for k in ('endpoint_HAGB','annual_mean_HAGB','annual_mean_all7z')}
        epoch_start=time.monotonic()
        def snapshot(cursor):
            parent.save(out/'last.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'epoch':epoch,'completed_epochs':completed,'next_site_cursor':cursor,
                'epoch_order':torch.tensor(order,dtype=torch.int64),'sites_seen_this_epoch':consumed,
                'joint_transitions_this_epoch':consumed*40,'age_transitions_this_epoch':consumed*15*40,
                'weighted_loss_sum':total,'term_sums':term_sums,'history':history,'best_validation_mse':best,
                'numpy_rng_state':generator.bit_generator.state,'torch_rng_state':torch.get_rng_state(),
                'cuda_rng_state':torch.cuda.get_rng_state_all(),'elapsed_seconds':time.monotonic()-started,
                'source_sha256':sha(out/'source.py'),'parent':provenance,'resume_implemented':False,
                'checkpoint_capability':'weights_optimizer_RNG_progress_snapshot_only'})
        for a in range(0,len(order),BATCH_SITES):
            local=order[a:a+BATCH_SITES];global_ids=ids['train'][local];size=len(local)
            physical=np.array(ys['train'][local],dtype='float32').transpose(0,2,1,3)
            if not np.isfinite(physical).all():raise FloatingPointError('Nonfinite original target state')
            target=model.encode_y(torch.tensor(physical,device='cuda'))
            climate=torch.tensor(np.array(raw[global_ids],dtype='float32'),device='cuda')
            climate=(climate-model.x_mean)/(model.x_std+1e-10)
            optimizer.zero_grad(set_to_none=True)
            loss,terms,_=closed_loop_loss(model,target,climate,amp=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();consumed+=size;total+=float(loss.detach().cpu())*size
            for k,v in terms.items():term_sums[k]+=float(v.cpu())*size
            elapsed=time.monotonic()-started
            if time.monotonic()-last_saved>=120 or elapsed>=BUDGET_SECONDS:
                snapshot(a+size);last_saved=time.monotonic()
            if a%(BATCH_SITES*5)==0:
                status(out,'training',epoch=epoch,completed_epochs=completed,sites_this_epoch=consumed,
                    train_sites=parent.COUNTS['train'],elapsed_seconds=round(elapsed,2),rollout_steps=40)
            if elapsed>=BUDGET_SECONDS:
                result={'status':'budget_stopped','training_complete':False,'completed_epochs':completed,
                    'partial_epoch':epoch,'partial_epoch_sites':consumed,'elapsed_seconds':elapsed,
                    'resume_implemented':False,'checkpoint':str(out/'last.pt')}
                write(out/'results.json',result);status(out,'budget_stopped',**{k:v for k,v in result.items() if k!='status'})
                return
        assert consumed==52814 and consumed*15==792210 and consumed*40==2112560
        pred,validation=parent.evaluate(model,ys,ids,raw,'val',0)
        row={'epoch':epoch,'sites':consumed,'age_trajectories':consumed*15,
             'joint_transitions':consumed*40,'age_transitions':consumed*15*40,
             'loss':total/consumed,'loss_terms':{k:v/consumed for k,v in term_sums.items()},
             'validation_0_to_40':validation,'epoch_seconds':time.monotonic()-epoch_start}
        history.append(row);completed=epoch
        if validation['total_mse']<best:
            best=validation['total_mse']
            parent.save(out/'best.pt',{'state_dict':model.state_dict(),'epoch':epoch,'validation':validation,
                'selection':'one shared epoch by pure 338-site endpoint total HAGB MSE',
                'source_sha256':sha(out/'source.py'),'parent':provenance})
            np.save(out/'best_val_scaled.npy',pred,allow_pickle=False)
        write(out/'history.json',history)
        for group in optimizer.param_groups:group['lr']*=.9
        snapshot(len(order));shutil.copy2(out/'last.pt',out/'last_epoch.pt')
        print(json.dumps({'epoch_complete':row,'best_validation_MSE':best},ensure_ascii=True),flush=True)
    best_checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(best_checkpoint['state_dict'],strict=True)
    comparisons={}
    for split in ('val','holdout'):
        pred,metrics=parent.evaluate(model,ys,ids,raw,split,0)
        np.save(out/(split+'_0to40_scaled.npy'),pred,allow_pickle=False)
        truth=np.asarray(ys[split][:,:,-1,:2],dtype='float64')/parent.SCALE
        old=np.load(PARENT/(split+'_0to40_scaled.npy'),mmap_mode='r',allow_pickle=False)
        nc=np.load(parent.NC1/(split+'_candidate.npy'),mmap_mode='r',allow_pickle=False).reshape(-1,15,2)
        comparisons[split]={'JST40_0to40':metrics,'JST1_0to40':parent.metric(old,truth),
            'NC1_0to40':parent.metric(nc,truth)}
    result={'status':'complete','finished_at':now(),'training_complete':True,'epochs_completed':completed,
        'selected_epoch':best_checkpoint['epoch'],'train_sites_each_epoch':52814,'ages':15,'rollout_years':40,
        'all_state_inputs_predicted_after_observed_initial':True,'elapsed_seconds':time.monotonic()-started,
        'comparisons':comparisons,'parent':provenance,'holdout_evaluated_after_selection_only':True,
        'not_a_blind_temporal_future_test':True,'future_inference_or_CSV_generated':False,'resume_implemented':False}
    write(out/'results.json',result);status(out,'complete',training_complete=True,
        completed_epochs=completed,selected_epoch=best_checkpoint['epoch'],elapsed_seconds=result['elapsed_seconds'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true')
    args=parser.parse_args();parent,checkpoint,old_result,weight_sha=parent_module()
    prefix='JST40_full_' if args.train else 'JST40_CPU_'
    out=CHAT/'outputs'/(prefix+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False);shutil.copy2(__file__,out/'source.py');shutil.copy2(PARENT/'source.py',out/'parent_source.py')
    provenance={'suite':str(PARENT),'source_sha256':EXPECTED_PARENT_SOURCE,
        'warmstart_best_pt_sha256':weight_sha,'warmstart_selected_epoch':old_result['selected_epoch']}
    try:
        stats,ids,ys,raw=parent.sources();np.savez(out/'normalization.npz',**stats)
        original_paths=[parent.RAW,parent.CACHE/'stats.npz',*[parent.CACHE/(s+'_y.npy') for s in parent.COUNTS]]
        before={str(p):{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in original_paths}
        write(out/'original_metadata_before.json',before)
        protocol={'registered_at':now(),'parent':provenance,'source_sha256':sha(out/'source.py'),
            'mode':'training' if args.train else 'CPU_engineering_only','epochs':EPOCHS,
            'train_sites_each_epoch':52814,'ages_each_site':15,'closed_loop_years':40,
            'age_trajectories_each_epoch':792210,'joint_transitions_each_epoch':2112560,
            'age_transitions_each_epoch':31688400,'all_original_training_sites_retained':True,
            'teacher_forcing':'only initial7-state truth; all later7-state inputs predicted',
            'loss':'.45 endpoint scaled HAGB MSE+.45 mean40annual scaled HAGB MSE+.10 mean40annual all7z MSE',
            'batch_sites':BATCH_SITES,'batch_fallback':'no automatic fallback; real512 CUDA OOM requires new frozen256 version before training',
            'optimizer':'AdamW','learning_rate':LEARNING_RATE,'weight_decay':WEIGHT_DECAY,'lr_decay':.9,
            'seed':SEED,'gradient_clip':1.,'nonfinite_gradient':'raise before optimizer update',
            'validation':'338-site full40 endpoint total HAGB MSE; one shared epoch among5 fine-tuned epochs',
            'holdout':'1000 sites final selected checkpoint only; earlier experiments already inspected these sites',
            'budget_seconds':BUDGET_SECONDS,'budget_stop':'complete batch snapshot, partial remains incomplete',
            'resume_implemented':False,'state_drift_evaluation':'frozen parent checks every step all7 finite and records drift',
            'arrays_readonly':True,'future_prediction_CSV_upload_submission':False}
        write(out/'protocol.json',protocol)
        cpu_checks(parent,checkpoint,stats,ids,ys,raw,out)
        if args.train:train(parent,checkpoint,stats,ids,ys,raw,out,provenance)
        else:status(out,'CPU_preflight_passed',GPU_used=False,training_complete=False)
        for p,v in before.items():
            st=Path(p).stat()
            if v!={'size':st.st_size,'mtime_ns':st.st_mtime_ns}:raise ValueError('Original array changed: '+p)
        if sha(PARENT/'best.pt')!=weight_sha or sha(PARENT/'source.py')!=EXPECTED_PARENT_SOURCE:
            raise ValueError('Warmstart source/weights changed during execution')
        write(out/'preservation_after.json',{'checked_at':now(),'original_metadata_unchanged':True,
            'parent_source_and_selected_weights_unchanged':True})
        write(out/'manifest.json',{'files':{p.relative_to(out).as_posix():sha(p)
            for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','progress.json')}})
    except Exception as e:
        write(out/'failure.json',{'failed_at':now(),'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()})
        status(out,'failed',error_type=type(e).__name__,training_complete=False)
        raise


if __name__=='__main__':main()
