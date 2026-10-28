"""Changing late forcing/labels must leave every early training input unchanged."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
P=Path(r'D:\KAGGLE\CarbonGlobe2026');sys.path.insert(0,str(P/'src'));sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json
from carbonglobe.fullcg_data import open_stream
from carbonglobe.profile_gru import make_block


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args();suite=args.suite
    cfg=read_json(suite/'chronological/config.json');data=open_stream(cfg,cfg['cache'],'train')
    with np.load(suite/'chronological/early20_normalization.npz',allow_pickle=False) as f:stats=dict(f)
    original={'x':np.array(data['x'][data['ids'][:3]]),'y':np.array(data['y'][:3]),'ids':np.arange(3)}
    changed={k:np.array(v,copy=True) for k,v in original.items()};changed['x'][:,20:]+=1000;changed['y'][:,:,21:]+=1000
    a=make_block(original,np.arange(3),stats,0,20,device='cpu');b=make_block(changed,np.arange(3),stats,0,20,device='cpu')
    for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    write_json(suite/'chronological/late_window_isolation_check.json',{'passed':True,'late_forcing_indices':[20,40],
        'late_label_state_indices':[21,41],'all_early_inputs_and_supervision_unchanged':True,'initialization':'fresh models, no reused40year weights','training':False})
    print('LATE_FORCING_AND_LABEL_ISOLATION_PASSED=True')


if __name__=='__main__':main()
