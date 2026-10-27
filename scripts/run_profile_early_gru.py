"""Check 20-year graph semantics, then run the full-site chronological pair."""
from pathlib import Path
import argparse
import copy
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts/resilient_v2'))
from io_support import read_json,write_json
parser=argparse.ArgumentParser()
parser.add_argument('step',choices=['gru'])
parser.add_argument('--suite',type=Path,required=True)
parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--window',choices=['early20'],required=True)
args=parser.parse_args()
cfg=read_json(args.suite/'config.json')
import numpy as np
import torch
from carbonglobe.core import now
from carbonglobe.fullcg_data import open_stream
from carbonglobe.profile_data import ARMS
from carbonglobe.profile_gru import ProfileGRU,PairedSteps,eager_step,make_block,run

check=args.suite/'gpu_runtime_check_early20.json'
if not check.exists():
    torch.set_num_threads(cfg['gru_threads']);torch.manual_seed(711)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    stats=dict(np.load(args.suite/'early20_normalization.npz',allow_pickle=False))
    block=make_block(open_stream(cfg,cfg['cache'],'train'),np.arange(18),stats,0,20)
    m=ProfileGRU().cuda();torch.nn.init.normal_(m.head[-1].weight,std=.01)
    models={'control':m,'profile':copy.deepcopy(m)}
    references={a:copy.deepcopy(v) for a,v in models.items()}
    opt={a:torch.optim.AdamW(v.parameters(),lr=.0003,weight_decay=.0001) for a,v in models.items()}
    ropt={a:torch.optim.AdamW(v.parameters(),lr=.0003,weight_decay=.0001) for a,v in references.items()}
    steps=PairedSteps(models,opt,256,True)
    for n in [256,146,256]:
        rows=torch.arange(n,device='cuda')
        for arm in ARMS:
            inp=(block['climate'][rows//15],block[arm][rows],block['base'][rows],block['age'][rows])
            target=block['truth'][rows]
            a,loss,_=eager_step(references[arm],ropt[arm],inp,target)
            b,gloss,_=steps.run(arm,inp,target)
            torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(loss,gloss,rtol=0,atol=0)
            for p,q in zip(references[arm].parameters(),models[arm].parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
                for key,value in ropt[arm].state[p].items():
                    torch.testing.assert_close(value,opt[arm].state[q][key],rtol=0,atol=0)
    write_json(check,{'checked_at':now(),'years':20,'batch_sizes':[256,146,256],
        'arms':list(ARMS),'predictions_gradients_parameters_optimizer_match_exactly':True,
        'scientific_training':False})
    del steps,models,references,opt,ropt,block,m,inp,target,a,b,loss,gloss,p,q
    import gc
    gc.collect();torch.cuda.empty_cache()
run(cfg,args.suite,args.seed,args.window)
