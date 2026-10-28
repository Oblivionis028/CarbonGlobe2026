"""Full frozen S2/C3 inference: reproduce old values, then change y0 policy only."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
import numpy as np

P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.dont_write_bytecode=True
sys.path.insert(0,str(P/'src'));sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json
from carbonglobe.core import AGES,SCALE,SCENARIOS,now
from carbonglobe.data import zip_memmap
from carbonglobe.profile_data import restore_future
from carbonglobe.submission_batch import write_candidate
from carbonglobe.v2 import TemporalGRU,normalize_initial
from carbonglobe.v2_closeout import AnchorGRU
import torch


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def distribution(p):
    x=np.asarray(p,dtype='float64');v=x*SCALE
    return {'mean_physical':v.mean(0).tolist(),'zero_fraction':(x==0).mean(0).tolist(),
            'max_physical':v.max(0).tolist(),'accuracy_estimate':False}


@torch.inference_mode()
def forward(models,x,initial,stats,mode,gpu_normalization=False):
    z,base=normalize_initial(initial.reshape(-1,7),stats)
    climate=torch.as_tensor(x,device='cuda');z=torch.as_tensor(z,device='cuda')
    if gpu_normalization:
        xm,xs=[torch.as_tensor(stats[k],device='cuda') for k in ['x_mean','x_std']]
        climate=(climate-xm)/(xs+1e-10)
    base=torch.as_tensor(base,device='cuda');age=torch.as_tensor(np.tile(AGES,len(initial)).astype('float32'),device='cuda')
    output=np.empty((len(models),len(initial)*15,2),dtype='float32')
    for start in range(0,len(base),256):
        rows=torch.arange(start,min(start+256,len(base)),device='cuda')
        for j,model in enumerate(models):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(climate[rows//15],z[rows],base[rows],age[rows],mode)[:,-1]
            if not torch.isfinite(pred).all():raise ValueError('Nonfinite frozen prediction')
            output[j,start:start+len(rows)]=pred.float().cpu().numpy()
    return output


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args();suite=args.suite;root=suite/'legacy_corrected';root.mkdir(exist_ok=True)
    cfg=read_json(suite/'followup_config.json');out=Path(cfg['output']);delivery=out/'明日候选';delivery.mkdir(exist_ok=True)
    if (root/'complete.json').exists():print('LEGACY_ALREADY_COMPLETE',flush=True);return
    started=time.perf_counter()
    def status(stage,**kw):
        value={'updated_at':now(),'stage':stage,'training':False,**kw};write_json(root/'progress.json',value);print(json.dumps(value,ensure_ascii=True),flush=True)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        expanded=P/'artifacts/releases/CG52814_five_candidates_20261026_142645'
        closeout=P/'artifacts/releases/20261027_005556_v2_closeout_full_archive'
        oldruns=P/'artifacts/runs/20261027_005556_v2_closeout_full/runs'
        manifest_a=read_json(expanded/'manifest.json')['files'];manifest_b=read_json(closeout/'manifest.json')['files']
        model_paths=[expanded/'frozen_models/V2/best_recursive.pt']+[closeout/f'models/history40_seed{s}/best_unanchored.pt' for s in [20261026,20261027,20261028]]
        norm_paths=[expanded/'frozen_models/V2/normalization.npz']+[f.parent/'normalization.npz' for f in model_paths[1:]]
        models=[];provenance=[];stats=None
        for j,(path,norm) in enumerate(zip(model_paths,norm_paths)):
            base,manifest=(expanded,manifest_a) if j==0 else (closeout,manifest_b)
            for f in [path,norm]:assert sha(f)==manifest[f.relative_to(base).as_posix()],str(f)
            with np.load(norm,allow_pickle=False) as f:current=dict(f)
            if stats is None:stats=current
            else:
                for key in ['x_mean','x_std','y_mean','y_std']:np.testing.assert_array_equal(stats[key],current[key])
            saved=torch.load(path,map_location='cpu',weights_only=True)
            model=(TemporalGRU() if j==0 else AnchorGRU()).cuda().eval();model.load_state_dict(saved['state_dict'],strict=True);model.requires_grad_(False)
            models.append(model);provenance.append({'model':str(path),'sha256':sha(path),'normalization':str(norm),'normalization_sha256':sha(norm)})
        references=[np.load(expanded/'recursive_raw_scaled.npy',mmap_mode='r',allow_pickle=False)]+[
            np.load(oldruns/f'history40_seed{s}/unanchored_future_raw_scaled.npy',mmap_mode='r',allow_pickle=False) for s in [20261026,20261027,20261028]]
        for a in references:assert a.shape==(185130,2) and not a.flags.writeable
        raw={policy:np.lib.format.open_memmap(root/(policy+'_4models.npy'),mode='w+',dtype='float32',shape=(4,185130,2)) for policy in ['as_provided','inverse7']}
        status('inference_started',models=4,rows_each=185130)
        source_metadata={};last=time.perf_counter()
        for group,indices,block_sites,gpu_norm,mode in [('S2',[0],16,True,'recursive'),('C3',[1,2,3],32,False,'unanchored')]:
            selected=[models[j] for j in indices]
            for si,scenario in enumerate(SCENARIOS):
                path=Path(cfg['test_dir'])/('test_'+scenario+'.npz');st=path.stat();source_metadata[str(path)]={'size':st.st_size,'mtime_ns':st.st_mtime_ns}
                x,y=zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
                assert not x.flags.writeable and not y.flags.writeable
                for start in range(0,6171,block_sites):
                    stop=min(start+block_sites,6171);offset=si*92565+start*15
                    climate=np.array(x[start:stop],dtype='float32')
                    if not gpu_norm:
                        climate-=stats['x_mean'];climate/=stats['x_std']+1e-10
                    initial=np.array(y[start:stop],dtype='float32')
                    original=forward(selected,climate,initial,stats,mode,gpu_norm)
                    for local,j in enumerate(indices):np.testing.assert_array_equal(original[local],references[j][offset:offset+(stop-start)*15])
                    raw['as_provided'][indices,offset:offset+(stop-start)*15]=original
                    raw['inverse7'][indices,offset:offset+(stop-start)*15]=forward(selected,climate,restore_future(initial),stats,mode,gpu_norm)
                    if time.perf_counter()-last>=20:
                        status('future_inference',group=group,scenario=scenario,sites=stop,total_sites=6171,original_rows_reproduced=offset+(stop-start)*15);last=time.perf_counter()
                for a in raw.values():a.flush()
        result=[]
        specifications=[('U1_S2_inverse7',[0]),('U2_C3_inverse7_n3',[1,2,3])]
        for key,indices in specifications:
            value=np.mean(np.maximum(np.asarray(raw['inverse7'][indices],dtype='float64'),0.),0)
            filename=f'CarbonGlobe_{key}_CG52814_nonnegative.csv'
            path=delivery/filename;checks=write_candidate(path,value,Path(cfg['test_dir'])/'sample_submission.csv')
            with path.open(encoding='utf-8-sig',newline='') as f:parsed=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
            np.testing.assert_array_equal(value,parsed)
            original=np.mean(np.maximum(np.asarray(raw['as_provided'][indices],dtype='float64'),0.),0)
            record={'key':key,'filename':filename,'technical_checks':checks,'csv_roundtrip_exact':True,'old_raw_predictions_reproduced_exactly':True,
                'training_performed':False,'weights_changed':False,'normalization_refitted':False,'initial_policy':'R2 seven-variable inverse only',
                'future_distribution':{s:distribution(value[i*92565:(i+1)*92565]) for i,s in enumerate(SCENARIOS)},
                'change_from_original_rms_physical':np.sqrt(np.mean(((value-original)*SCALE)**2,0)).tolist(),
                'validation_scores_unchanged':True,'future_accuracy_unknown':True,'uploaded':False}
            write_json(delivery/(key+'_checks.json'),record);result.append(record)
        for path,expected in source_metadata.items():
            st=Path(path).stat();assert {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==expected
        for item in provenance:assert sha(item['model'])==item['sha256']
        # The affine implementation is conditional on the empirical R2 formula.
        from carbonglobe.profile_data import OFFSET,FACTOR
        synthetic=np.array([[[0.,0.,1.,2.,-1.,-.5,.2]]*15],dtype='float32')
        np.testing.assert_array_equal(restore_future(synthetic.astype('float64')*FACTOR+OFFSET),synthetic)
        complete={'finished_at':now(),'seconds':time.perf_counter()-started,'candidates':result,'provenance':provenance,
            'original_predictions_reproduced_rows_each':185130,'future_labels_used':False,'initial_transform_officially_confirmed':False,'new_training':False,'uploaded':False}
        write_json(root/'complete.json',complete);write_json(out/'旧模型还原对照.json',complete)
        lines=['# 旧全量GRU：统一初态后的完整预测','',f"完成时间：{complete['finished_at']}。四个封存模型的原样输入预测均与原始预测逐元素一致，再只改变七项初态还原。",'',
            '| 候选 | 模型 | 行数 | 公开成绩 |','|---|---|---:|---|',
            '| U1 | 原S2逐年反馈GRU | 185,130 | 未提交 |','| U2 | 原C3取消初态相加GRU，三个起点平均 | 185,130 | 未提交 |','',
            '权重与统计未重训，历史分数不因测试输入改变而更新。最终逐模型截负再平均，输出已经缩放。R2公式仍为经验处理，预测分布变化不是未来误差改善。代理未上传或正式提交。','']
        (out/'旧模型还原对照.md').write_text('\n'.join(lines),encoding='utf-8');status('complete',candidates=2,seconds=complete['seconds'])
    except Exception:
        error=traceback.format_exc();(root/'error.txt').write_text(error,encoding='utf-8');status('failed',error=error[-2500:]);raise


if __name__=='__main__':main()
