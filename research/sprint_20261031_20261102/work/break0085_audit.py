"""Input-only matching and decomposition of the actual frozen 0.085 ensemble."""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import time
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUTPUT=CHAT/'outputs/突破0085_20261031';OUTPUT.mkdir(exist_ok=True)
P2=CHAT/'outputs/P2_年度条件生成_20261031_114535'
CFG=json.loads((P2/'config.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(P2/'source/base'))
from v34_common import AGES,SCALE,zip_memmap,write_json,read_json,now,sha256
from v34_finalize import frozen


def progress(stage,**details):
    value={'updated_at':now(),'stage':stage,**details}
    write_json(OUTPUT/'audit_progress.json',value)
    print(json.dumps(value,ensure_ascii=True),flush=True)


def fits(x,y,fit,check):
    """All cross-variable positive affine fits; split by site, not by age row."""
    a=np.asarray(x[fit],dtype='float64').reshape(-1,7)
    b=np.asarray(y[fit],dtype='float64').reshape(-1,7)
    am,bm=a.mean(0),b.mean(0)
    cross=(a-am).T@(b-bm)/len(a)
    variance=((a-am)**2).mean(0)
    slope=cross/np.maximum(variance[:,None],1e-20)
    offset=bm[None]-slope*am[:,None]
    ax=np.asarray(x[check],dtype='float64').reshape(-1,7)
    by=np.asarray(y[check],dtype='float64').reshape(-1,7)
    residual=(ax[:,:,None]*slope[None]+offset[None]-by[:,None,:])
    mse=(residual**2).mean(0)
    by_var=by.var(0)
    r2=1-mse/np.maximum(by_var[None],1e-20)
    return {'slope':slope.tolist(),'offset':offset.tolist(),'heldout_r2':r2.tolist(),
            'diagonal_r2':np.diag(r2).tolist(),'diagonal_normalized_RMSE':np.sqrt(np.diag(mse)/np.maximum(by_var,1e-20)).tolist()}


def initial_matching():
    mapdir=CHAT/'work/cg_k_investigation'
    mapping=np.load(mapdir/'tentative_site_mapping.npy',mmap_mode='r')
    confident=np.load(mapdir/'ssp126_static_confident.npy',mmap_mode='r').astype(bool)
    chosen=np.flatnonzero(confident)
    cgids=np.asarray(mapping[chosen],dtype='int64')
    if len(chosen)!=5994 or len(np.unique(cgids))!=5994:raise ValueError('Mapping differs from original audit')
    a=np.asarray(zip_memmap(Path(CFG['test_dir'])/'test_ssp126.npz','test_y0.npy'))
    b=np.asarray(zip_memmap(Path(CFG['test_dir'])/'test_ssp585.npz','test_y0.npy'))
    result={'matched_sites':5994,'source':'public provided test_y0 only; never future labels',
            'scenario_initial_max_abs_difference':float(np.max(np.abs(a-b))),
            'scenarios_same_initial_exact':bool(np.array_equal(a,b)),
            'matched_global_site_ids':cgids.tolist()}
    # Assemble only the historical states for the matched sites, using read-only caches.
    states=np.empty((5994,15,41,7),dtype='float32')
    for split in ('train','val','holdout'):
        ids=np.load(Path(CFG['cache'])/(split+'_ids.npy'),mmap_mode='r')
        y=np.load(Path(CFG['cache'])/(split+'_y.npy'),mmap_mode='r')
        inverse=np.full(54152,-1,dtype='int64');inverse[ids]=np.arange(len(ids))
        keep=inverse[cgids]>=0
        states[keep]=y[inverse[cgids[keep]]]
    order=np.random.default_rng(20261031).permutation(5994)
    fit,check=order[:2000],order[2000:]
    target=np.asarray(a[chosen],dtype='float64')
    years=[]
    for year in range(41):
        fitted=fits(states[:,:,year],target,fit,check)
        years.append({'year_index':year,**fitted})
    result['annual_candidates']=years
    result['best_year_by_H_AGB_same_order']=int(max(years,key=lambda r:np.mean(r['diagonal_r2'][:2]))['year_index'])
    result['best_year_by_all7_same_order']=int(max(years,key=lambda r:np.mean(r['diagonal_r2']))['year_index'])
    # A monthly check at age100 avoids assuming the cache's annual month is the provided initial month.
    raw=np.load(Path(CFG['data_dir'])/'data_global/glob_Y100.npy',mmap_mode='r')
    result['original_age100_shape']=list(raw.shape)
    target100=target[:,6:7]
    candidates=[]
    for year in range(raw.shape[1]):
        for month in range(raw.shape[2]):
            actual=np.array(raw[cgids,year,month],dtype='float32')[:,None,:]
            fitted=fits(actual,target100,fit,check)
            candidates.append({'year_index':year,'month_index':month,'H_AGB_mean_r2':float(np.mean(fitted['diagonal_r2'][:2])),
                               'all7_mean_r2':float(np.mean(fitted['diagonal_r2']))})
    result['age100_best_month_candidates']=sorted(candidates,key=lambda r:r['H_AGB_mean_r2'],reverse=True)[:8]
    best=result['age100_best_month_candidates'][0]
    matched=np.empty((5994,15,7),dtype='float32')
    for index,age in enumerate(AGES):
        raw=np.load(Path(CFG['data_dir'])/f'data_global/glob_Y{int(age):03d}.npy',mmap_mode='r')
        matched[:,index]=raw[cgids,best['year_index'],best['month_index']]
    result['best_month_all_ages']=fits(matched,target,fit,check)
    result['best_month_all_ages'].update(year_index=best['year_index'],month_index=best['month_index'])
    write_json(OUTPUT/'测试初态_历史对齐核查.json',result)
    progress('initial_matching_complete',scenario_initials_identical=result['scenarios_same_initial_exact'],
             best_year=result['best_year_by_H_AGB_same_order'],
             best_month=best,best_month_r2=result['best_month_all_ages']['diagonal_r2'])


def baseline_diagnosis():
    output={}
    for split,count,window in [('val',338,'validation'),('holdout',1000,'historical_check')]:
        y=np.load(Path(CFG['cache'])/(split+'_y.npy'),mmap_mode='r')
        raw0=np.array(y[:,:,0,:2],dtype='float64').reshape(-1,2)/SCALE
        target=np.array(y[:,:,40,:2],dtype='float64').reshape(-1,2)/SCALE
        base=frozen(CFG,split)
        old=Path(CFG['old_full_archive'])
        trees=[];grus=[]
        for seed in CFG['seeds']:
            trees.append(np.maximum(np.asarray(np.load(old/f'lgb_seed{seed}'/('profile_'+split+'_endpoint.npy'),mmap_mode='r'),dtype='float64'),0.))
            grus.append(np.maximum(np.asarray(np.load(old/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy'),mmap_mode='r')[:,-1],dtype='float64'),0.))
        tree=np.mean(trees,0);gru=np.mean(grus,0)
        np.testing.assert_array_equal(.5*tree[:,1]+.5*gru[:,1],base[:,1])
        model={'best0085':base,'tree_original':tree,'GRU_original':gru}
        positive=target[:,1]>0
        q=np.quantile(target[positive,1],[.5,.9])
        initialheavy=raw0[:,1]>3
        masks={'all':np.ones(len(target),dtype=bool),'AGB_zero':~positive,
               'AGB_positive_lowhalf':positive&(target[:,1]<=q[0]),
               'AGB_positive_mid40':(target[:,1]>q[0])&(target[:,1]<=q[1]),
               'AGB_positive_top10':target[:,1]>q[1],
               'initial_AGB_gt3means':initialheavy,
               'initial_AGB_gt3means_end_lt_half':initialheavy&(target[:,1]<.5*raw0[:,1]),
               'initial_AGB_gt3means_no_collapse':initialheavy&(target[:,1]>=.5*raw0[:,1])}
        result={}
        for group,mask in masks.items():
            r={'rows':int(mask.sum()),'row_fraction':float(mask.mean())}
            for name,prediction in model.items():
                error=prediction-target
                r[name]={'target_mse':(error[mask]**2).mean(0).tolist(),
                    'bias':error[mask].mean(0).tolist(),
                    'AGB_fraction_of_total_error':float((error[mask,1]**2).sum()/(error[:,1]**2).sum())}
            result[group]=r
        result['AGB_tree_GRU_error_correlation']=float(np.corrcoef(tree[:,1]-target[:,1],gru[:,1]-target[:,1])[0,1])
        result['initial_heavy_collapse_fraction']=float(np.mean(target[initialheavy,1]<.5*raw0[initialheavy,1]))
        # Climate-selected warmer historical sites, defined without their ecological targets.
        features=np.load(Path(CFG['cache'])/(split+'_features.npy'),mmap_mode='r')
        warming=np.asarray(features[::15,136],dtype='float64')
        warm=warming>=np.quantile(warming,.9)
        result['warmest_trend10pct']={'sites':int(warm.sum()),'threshold':float(np.quantile(warming,.9)),
            **{name: {'height_mse':float(((p.reshape(count,15,2)[warm,:,0]-target.reshape(count,15,2)[warm,:,0])**2).mean()),
                      'AGB_mse':float(((p.reshape(count,15,2)[warm,:,1]-target.reshape(count,15,2)[warm,:,1])**2).mean())} for name,p in model.items()}}
        output[split]=result
    write_json(OUTPUT/'0085自身_分支与高生物量误差.json',output)
    progress('baseline_error_complete',summary={split:{'all':value['all'],'highAGB':value['AGB_positive_top10'],
        'heavy_collapse_fraction':value['initial_heavy_collapse_fraction'],'error_correlation':value['AGB_tree_GRU_error_correlation']} for split,value in output.items()})


if __name__=='__main__':
    (OUTPUT/'本轮范围.md').write_text('''# 0.085瓶颈追查

目标是寻找可验证的处理或建模问题，并准备有依据的改进。不能保证今天低于0.085，不把本地MSE当公开分数。

先做输入初态的变量顺序、历史年份/月度和数值映射核查；只使用公开提供的test_y0、无标签的土壤匹配，以及CG公开历史数据。不读取未来隐藏标签。映射使用2,000站点拟合、3,994站点检查，探索年份与月份本身属于事后诊断。

同时分析0.085本身的树/GRU分支、高生物量与初始重生物量衰减样本。此前P2失败不能直接等同于0.085瓶颈。

新训练若需要，另先固定具体变动和预算，保留全部52,814训练站点、15林龄和相应完整时期；不移动或改写原数据、旧权重，不自动上传或提交。
''',encoding='utf-8')
    baseline_diagnosis(); initial_matching(); progress('audit_complete')
