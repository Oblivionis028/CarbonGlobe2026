"""Frozen JST40 inference direction. Default CPU preflight; explicit --infer for CUDA.
No training, CSV, upload, score fitting, or project/worker/pointer modification.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import shutil
import struct
import sys
import time
import zipfile
import numpy as np
import torch

sys.dont_write_bytecode = True
CHAT = Path(__file__).resolve().parents[1]
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
RELEASE = PROJECT/'artifacts/releases/JST40_closed_loop_full_20261101_121046'
TRAINING = RELEASE/'training'
TEST = PROJECT/'data/competition/public'
MANIFEST_SHA = 'caebea0f352305d182c5525bffefeb6a3ebc54a1551a758fd4d00c0143dcf861'
PARENT_SHA = '9e17b935a9a6839004df364fd1367c9d9311cbebd4444ec47e85ccd3c1e0d7d7'
WORKER_SHA = 'addf5fdc2bd80b2aa8eb8fea4a2c46ddff1e83ab159176dd42ae6adeca0d181c'
WEIGHT_SHA = '7f2727f374af4e96c11cc2d0ff8cc47242e41bb7c1735f4f6f1e6b72f748e45d'
OFFSET = np.array([-.900947,-.401412,-.532395,.117938,.259026,.127815,.084656],dtype='float64')
FACTOR = np.array([.876341,.876,.8413,.954,.844,.8438,.8588],dtype='float64')
AGES = [1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]
SCENARIOS = ['ssp126','ssp585']


def sha(p):
    with Path(p).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def write(p,value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def metadata():
    paths = [p for root in (PROJECT/'data/carbonglobe',TEST) for p in root.rglob('*') if p.is_file()]
    return {str(p):{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths}


def zip_memmap(path,name):
    """Same read-only ZIP_STORED mapping convention as carbonglobe.data."""
    with zipfile.ZipFile(path) as archive:
        info=archive.getinfo(name)
        if info.compress_type!=zipfile.ZIP_STORED:raise ValueError('Compressed ZIP member refused')
        with archive.open(info) as member:
            version=np.lib.format.read_magic(member)
            if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(member)
            elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(member)
            else:raise ValueError('Unsupported NPY version')
            header_bytes=member.tell()
        if dtype.hasobject or not np.issubdtype(dtype,np.number):raise ValueError('Non-numeric member')
        count=math.prod(shape)*dtype.itemsize
        if info.file_size!=header_bytes+count:raise ValueError('NPY size mismatch')
        with path.open('rb') as stream:
            stream.seek(info.header_offset);header=struct.unpack('<4s5H3I2H',stream.read(30))
        if header[0]!=b'PK\x03\x04':raise ValueError('ZIP local header mismatch')
        offset=info.header_offset+30+header[-2]+header[-1]+header_bytes
        if offset+count>path.stat().st_size:raise ValueError('Mapping outside archive')
    return np.memmap(path,dtype=dtype,mode='r',offset=offset,shape=shape,order='F' if fortran else 'C')


def restored(y):
    return ((np.asarray(y,dtype='float64')-OFFSET)/FACTOR).astype('float32')


def load_frozen():
    if sha(RELEASE/'manifest.json')!=MANIFEST_SHA:raise ValueError('Outer manifest differs')
    manifest=json.loads((RELEASE/'manifest.json').read_text(encoding='utf-8'))['files']
    for rel,expected in manifest.items():
        if sha(RELEASE/rel)!=expected:raise ValueError('Changed release artifact: '+rel)
    assert manifest['training/parent_source.py']==PARENT_SHA
    assert manifest['training/source.py']==WORKER_SHA
    assert manifest['training/best.pt']==WEIGHT_SHA
    result=json.loads((TRAINING/'results.json').read_text(encoding='utf-8'))
    assert result['status']=='complete' and result['epochs_completed']==5 and result['selected_epoch']==5
    checkpoint=torch.load(TRAINING/'best.pt',map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==5 and checkpoint['source_sha256']==WORKER_SHA
    with np.load(TRAINING/'normalization.npz',allow_pickle=False) as archive:
        stats={k:np.array(archive[k]) for k in archive.files}
    spec=importlib.util.spec_from_file_location('immutable_jst40_parent',TRAINING/'parent_source.py')
    parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
    model=parent.Transition(stats).eval()
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    for key in ('x_mean','x_std','y_mean','y_std'):
        np.testing.assert_array_equal(getattr(model,key).numpy(),stats[key])
    np.testing.assert_array_equal(model.ages.numpy(),np.array(AGES,dtype='float32'))
    np.testing.assert_array_equal(model.scale.numpy(),np.array([10.90645,3.39567],dtype='float32'))
    return parent,model,manifest


def inputs():
    import csv
    with (TEST/'sample_submission.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);assert reader.fieldnames==['id','height','agb']
        ids=[row['id'] for row in reader]
    expected=[f'{s}_{i}_{a}' for s in SCENARIOS for i in range(6171) for a in AGES]
    assert ids==expected and len(ids)==185130
    arrays={}
    for scenario in SCENARIOS:
        path=TEST/f'test_{scenario}.npz'
        x,y=zip_memmap(path,'test_x.npy'),zip_memmap(path,'test_y0.npy')
        assert x.shape==(6171,40,12,136) and y.shape==(6171,15,7)
        assert x.dtype==y.dtype==np.float32 and not x.flags.writeable and not y.flags.writeable
        arrays[scenario]=(x,y)
    return arrays,hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


@torch.inference_mode()
def cpu_check(model,arrays):
    x,y=arrays['ssp126'];before=np.array(y[:2]);physical=restored(before)
    z=model.encode_y(torch.from_numpy(physical));assert z.dtype==torch.float32
    climate=torch.from_numpy(np.array(x[:2],dtype='float32'))
    climate=(climate-model.x_mean)/(model.x_std+1e-10)
    for t in range(40):
        z=model(z,climate[:,t],torch.full((2,),float(t)))
        assert z.shape==(2,15,7) and z.dtype==torch.float32 and torch.isfinite(z).all()
    end=(model.decode_y(z)[...,:2]/model.scale).numpy()
    assert end.shape==(2,15,2) and np.isfinite(end).all()
    np.testing.assert_array_equal(y[:2],before)
    # Verify restoration order and no blanket auxiliary clipping.
    probe=np.array([[OFFSET[0]-.01,OFFSET[1]-.01,-1.,0.,-.5,-.7,-.1]],dtype='float32')
    np.testing.assert_array_equal(restored(probe),((probe.astype('float64')-OFFSET)/FACTOR).astype('float32'))
    return {'CPU_only':True,'CPU_probe_sites':2,'CPU_probe_years':40,'state_float32_all40steps':True,
            'all7_finite':True,'source_y0_unchanged':True,'R2_float64_then_float32':True,
            'no_CUDA_function_or_context_called':True,'not_a_CUDA_numerical_equivalence_claim':True}


@torch.inference_mode()
def infer(parent,model,arrays,out):
    # Explicit --infer only; no CPU fallback and no optimizer exists.
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing CPU full inference')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA bf16 unsupported')
    torch.backends.cuda.matmul.allow_tf32=True
    model=model.cuda().eval()
    result=np.empty((185130,2),dtype='float32');drift=None;neg_before=np.zeros(2,dtype='int64')
    for scenario_index,scenario in enumerate(SCENARIOS):
        x,y=arrays[scenario]
        for a in range(0,6171,64):
            b=min(6171,a+64);nt=b-a
            state=model.encode_y(torch.tensor(restored(y[a:b]),device='cuda'))
            initial=state.clone()
            climate=torch.tensor(np.array(x[a:b],dtype='float32'),device='cuda')
            climate=(climate-model.x_mean)/(model.x_std+1e-10)
            for t in range(40):
                previous=state
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    state=model(state,climate[:,t],torch.full((nt,),float(t),device='cuda'))
                if state.dtype!=torch.float32:raise ValueError('State precision drift')
                drift=parent.rollout_diagnostics(state,previous,initial,model,drift)
            raw=(model.decode_y(state)[...,:2]/model.scale).cpu().numpy().reshape(-1,2)
            if not np.isfinite(raw).all():raise FloatingPointError('Nonfinite endpoint')
            neg_before+=(raw<0).sum(axis=0)
            first=scenario_index*92565+a*15;last=scenario_index*92565+b*15
            result[first:last]=np.maximum(raw,0.)
            write(out/'progress.json',{'stage':'future_inference','scenario':scenario,'completed_sites':b,
                                      'total_sites_per_scenario':6171,'training':False})
    np.save(out/'future_scaled.npy',result,allow_pickle=False)
    np.testing.assert_array_equal(np.load(out/'future_scaled.npy',mmap_mode='r',allow_pickle=False),result)
    return {'shape':list(result.shape),'dtype':str(result.dtype),'sha256':sha(out/'future_scaled.npy'),
            'prediction_min':result.min(0).tolist(),'prediction_max':result.max(0).tolist(),
            'prediction_mean':result.astype('float64').mean(0).tolist(),
            'prediction_quantiles':np.quantile(result,[0,.01,.5,.99,1],axis=0).tolist(),
            'zero_fraction':(result==0).mean(0).tolist(),'negative_before_final_floor':neg_before.tolist(),
            'all7_drift':{k:(v.cpu().tolist() if isinstance(v,torch.Tensor) else v) for k,v in drift.items()},
            'distribution_is_not_accuracy':True,'public_score':None,'eligible_for_scored_fit':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--infer',action='store_true')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    out=args.out.resolve();assert out.is_relative_to(CHAT/'outputs')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    before=metadata();write(out/'original_metadata_before.json',before)
    shutil.copy2(__file__,out/'source.py')
    started=time.monotonic();mode='CUDA_future_inference' if args.infer else 'CPU_preflight'
    try:
        parent,model,manifest=load_frozen();arrays,id_hash=inputs()
        policy={'created_UTC':datetime.now(timezone.utc).isoformat(),'mode':mode,'release':str(RELEASE),
                'release_manifest_sha256':MANIFEST_SHA,'all_release_files_verified':len(manifest),
                'checkpoint_epoch':5,'checkpoint_sha256':WEIGHT_SHA,'parent_source_sha256':PARENT_SHA,
                'normalization_sha256':manifest['training/normalization.npz'],'batch_sites':64,'years':40,
                'R2_offset':OFFSET.tolist(),'R2_factor':FACTOR.tolist(),'R2_officially_confirmed':False,
                'R2_precision':'float64 arithmetic then float32; no auxiliary initial clipping',
                'environment':'as-provided, then frozen model x_mean/x_std; no extra repair',
                'precision':'CUDA autocast bf16 network, float32 recurrent seven-state and frozen FP32 scale; matches parent.evaluate',
                'endpoint':'decode first2, divide model.scale once, final floor0; no35m cap',
                'internal_projection':'frozen Transition projects predicted H/AGB only; no new constraint',
                'output_order':'scenario SSP126,SSP585; site0..6170;15AGES; H,AGB',
                'sample_submission_order_exact':True,'ID_order_sha256':id_hash,
                'training':False,'CSV':False,'upload':False,'unscored_not_used_in_30score_fit':True}
        write(out/'inference_policy.json',policy)
        checks=cpu_check(model,arrays);write(out/'CPU_engineering_checks.json',checks)
        if args.infer:write(out/'prediction_report.json',infer(parent,model,arrays,out))
        if metadata()!=before:raise ValueError('Original source metadata changed')
        write(out/'preservation_after.json',{'original_metadata_unchanged':True,'files_checked':len(before)})
        write(out/'completion.json',{'stage':'complete' if args.infer else 'CPU_preflight_passed',
              'mode':mode,'elapsed_seconds':time.monotonic()-started,'training':False,'CSV':False,'upload':False,
              'source_sha256':sha(__file__),'GPU_used':args.infer})
        print(json.dumps({'out':str(out),'source_sha256':sha(__file__),'stage':'complete' if args.infer else 'CPU_preflight_passed'},ensure_ascii=False))
    except Exception as error:
        write(out/'failure.json',{'type':type(error).__name__,'error':str(error),'mode':mode,
                                 'original_metadata_unchanged':metadata()==before})
        raise


if __name__=='__main__':main()
