"""Check input coverage and the proposed empty-initial-state rule, without fitting."""
from pathlib import Path
import json
import sys
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT=CHAT/'outputs/突破0085_20261031'
CFG=json.loads((CHAT/'outputs/P2_年度条件生成_20261031_114535/config.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(CHAT/'outputs/P2_年度条件生成_20261031_114535/source/base'))
from v34_common import AGES,SCALE,write_json,now
from v34_finalize import frozen


def empty_initial():
    record={}
    for split,count in [('train',52814),('val',338),('holdout',1000)]:
        y=np.load(Path(CFG['cache'])/(split+'_y.npy'),mmap_mode='r')
        sites=[];ever_notzero=[];final_notzero=[]
        for first in range(0,count,256):
            initial=np.array(y[first:first+256,:,0,:2],dtype='float64')
            empty=np.all(initial==0,axis=(1,2))
            selected=np.flatnonzero(empty)
            if not len(selected):continue
            values=np.array(y[first+selected,:,:,:2],dtype='float64')
            sites.extend((first+selected).tolist())
            ever_notzero.extend(np.any(values[:,:,1:]!=0,axis=(1,2,3)).tolist())
            final_notzero.extend(np.any(values[:,:,-1]!=0,axis=(1,2)).tolist())
        r={'zero_initial_sites':len(sites),'nonzero_later_sites':int(np.sum(ever_notzero)),
           'nonzero_year40_sites':int(np.sum(final_notzero))}
        if split!='train':
            base=frozen(CFG,split);truth=np.array(y[:,:,-1,:2],dtype='float64').reshape(-1,2)/SCALE
            changed=base.copy();rows=(np.asarray(sites)[:,None]*15+np.arange(15)[None]).ravel().astype('int64')
            changed[rows]=0.
            r.update(original_total_mse=float(((base-truth)**2).mean()),
                     zero_rule_total_mse=float(((changed-truth)**2).mean()))
        record[split]=r
    initial=np.load(Path(CFG['derived'])/'future_initial.npy',mmap_mode='r')
    empty=np.all(np.abs(initial[:,:,:2])<1e-5,axis=(1,2))
    prediction=frozen(CFG,'future').reshape(12342,15,2)
    record['future']={'zero_initial_sites':int(empty.sum()),'fraction_sites':float(empty.mean()),
        'maximum_score_reduction_if_all_these_true_targets_zero':float((prediction[empty]**2).sum()/prediction.size),
        'future_targets_unknown':True,'rule_not_applied':True}
    write_json(OUT/'全零初态规则核查.json',record)
    return record


def coverage():
    train=np.load(Path(CFG['cache'])/'train_features.npy',mmap_mode='r')
    x=np.asarray(train[::15,:408],dtype='float64')
    mean=x.mean(0);std=x.std(0);low=x.min(0);high=x.max(0)
    del x
    future=np.load(Path(CFG['derived'])/'future_features.npy',mmap_mode='r')
    result={}
    groups={'CO2':list(range(8,32)),'soil':list(range(129,136)),
            'temperature':[0],'precipitation':[1],'humidity':list(range(33,129,4)),
            'radiation':list(range(35,129,4)),'wind':list(range(36,129,4)),'deep_soil_temperature':[7]}
    for index,scenario in enumerate(('ssp126','ssp585')):
        f=np.asarray(future[index*92565:(index+1)*92565:15,:408],dtype='float64')
        outside=(f<low)|(f>high);valid=std>1e-8
        z=np.zeros_like(f);z[:,valid]=(f[:,valid]-mean[valid])/std[valid]
        rows=[]
        for block,blockname in enumerate(('mean','trend','seasonality')):
            for group,indices in groups.items():
                columns=block*136+np.asarray(indices)
                rows.append({'group':group,'summary':blockname,
                    'fraction_values_outside_training_range':float(outside[:,columns].mean()),
                    'mean_abs_standardized_difference':float(np.abs(z[:,columns]).mean()),
                    'future_mean':float(f[:,columns].mean()),'training_mean':float(mean[columns].mean())})
        result[scenario]=rows
    write_json(OUT/'0085输入_历史覆盖范围.json',result)
    return result


if __name__=='__main__':
    a=empty_initial();b=coverage()
    print(json.dumps({'checked_at':now(),'zero_rule':a,
        'largest_coverage_gaps':{scenario:sorted(rows,key=lambda row:row['fraction_values_outside_training_range'],reverse=True)[:10] for scenario,rows in b.items()}},ensure_ascii=True,indent=2))
