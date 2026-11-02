"""Read-only spatial-composition check using existing input-only correspondences.

This is historical validation at sites with a static fingerprint in K, not a
future-climate accuracy estimate and not an independent blind validation set.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT = CHAT / 'work/independent_recovery_plan'
CACHE = PROJECT / 'artifacts/cache/cg_expanded_31ca48c962b56939'
OLD = PROJECT / 'artifacts/releases/20261028_011929_15age_profile_full_archive'
V34 = CHAT / 'outputs/V34_完整双路线_20261031_024755/combined'
T1 = CHAT / 'outputs/V34_瓶颈复盘_20261031/reconstruction'
G1 = CHAT / 'outputs/突破0085_20261031'
SOURCE = CHAT / 'work/cg_k_investigation'
AGES = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
SCALE = np.array([10.90645, 3.39567])


def load(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


def score(p, y, mask):
    error = (p-y).reshape(-1,15,2)[mask]
    return {'sites':int(mask.sum()), 'rows':int(mask.sum()*15),
            'total_mse':float(np.mean(error**2)),
            'height_mse':float(np.mean(error[:,:,0]**2)),
            'agb_mse':float(np.mean(error[:,:,1]**2))}


def paired(p, baseline, y, mask, seed):
    pe = (np.asarray(p-y).reshape(-1,15,2)[mask]**2).mean(1)
    be = (np.asarray(baseline-y).reshape(-1,15,2)[mask]**2).mean(1)
    delta = pe-be
    total = delta.mean(1)
    rng=np.random.default_rng(seed)
    samples=[]
    for first in range(0,2000,100):
        selected=rng.integers(0,len(total),size=(100,len(total)))
        samples.extend(total[selected].mean(1).tolist())
    return {'paired_total_MSE_difference':float(total.mean()),
            'relative_total_MSE_change':float(pe.mean()/be.mean()-1),
            'paired_height_MSE_difference':float(delta[:,0].mean()),
            'paired_agb_MSE_difference':float(delta[:,1].mean()),
            'fraction_sites_with_lower_total_error':float(np.mean(total<0)),
            'conditional_site_bootstrap_95pct_MSE_difference':np.quantile(samples,[.025,.975]).tolist(),
            'bootstrap_draws':2000,'resampling_unit':'site with all15ages paired',
            'previously_inspected_set':True,'spatial_dependence_not_corrected':True,
            'multiple_comparison_not_adjusted':True,'not_future_accuracy_interval':True}


def main():
    mapping = load(SOURCE/'tentative_site_mapping.npy')
    confident = load(SOURCE/'ssp126_static_confident.npy').astype(bool)
    mapped_ids = np.asarray(mapping[confident],dtype='int64')
    assert len(mapped_ids) == len(np.unique(mapped_ids)) == 5994
    protocol = {'recorded_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'question':'Do historical model rankings differ for heldout sites whose static inputs match K?',
        'selection':'membership in fixed 5994-site input-only static-fingerprint mapping; no ecological labels',
        'future_labels_accessed':False, 'models_retrained':False,
        'historical_sets_previously_inspected':True,
        'cannot_validate_future_climate_or_y0_inverse':True,
        'all15ages_and_full40year_horizon':True}
    results = {'protocol':protocol, 'splits':{}}
    for split,count in [('val',338),('holdout',1000)]:
        ids = load(CACHE/(split+'_ids.npy'))
        target = np.asarray(load(CACHE/(split+'_target.npy')),dtype='float64')
        selected = np.isin(ids,mapped_ids)
        baseline = np.asarray(load(V34/(split+'_benchmark0085.npy')),dtype='float64')
        old_tree=[]; old_gru=[]
        for seed in [20261026,20261027,20261028]:
            old_tree.append(np.maximum(np.asarray(load(OLD/f'lgb_seed{seed}'/('profile_'+split+'_endpoint.npy')),dtype='float64'),0))
            window='validation' if split=='val' else 'historical_check'
            old_gru.append(np.maximum(np.asarray(load(OLD/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy'))[:,-1],dtype='float64'),0))
        predictions={'best0085':baseline,
                     'old_family0088':.5*np.mean(old_tree,0)+.5*np.mean(old_gru,0),
                     'V34_B_public0086':np.asarray(load(V34/('B_full_'+split+'.npy')),dtype='float64'),
                     'V34_A_public0119':np.asarray(load(V34/('A_single_'+split+'.npy')),dtype='float64'),
                     'V34_AB_public0094':np.asarray(load(V34/('AB_fixed_'+split+'.npy')),dtype='float64'),
                     'T1_public0087':np.asarray(load(T1/('T1_new_AGBtree_keep_old_GRU_'+split+'.npy')),dtype='float64'),
                     'G1_public0085':np.asarray(load(G1/('G1_'+split+'_prediction.npy')),dtype='float64')}
        l46_pointer=CHAT/'outputs/L46_当前任务.json'
        if l46_pointer.exists():
            l46=Path(json.loads(l46_pointer.read_text(encoding='utf-8'))['output'])
            if (l46/'results.json').exists():
                for name in ('A_both','B_agb_only'):
                    predictions['L46_'+name]=np.asarray(load(l46/(name+'_'+split+'.npy')),dtype='float64')
                predictions['L46_tree_standalone']=np.maximum(np.asarray(load(l46/(split+'_raw_scaled.npy')),dtype='float64'),0.)
                protocol['L46_completed_output']=str(l46)
        groups={'all':np.ones(count,dtype=bool),'static_matched_to_K':selected,'other_historical_sites':~selected}
        split_result={'sites':count,'matched_sites':int(selected.sum()),
                      'matched_global_site_ids':np.asarray(ids[selected]).tolist(),
                      'groups':{g:{name:{**score(p,target,mask),
                            'paired_vs_best0085':paired(p,baseline,target,mask,20261031+group_index)}
                            for name,p in predictions.items()} for group_index,(g,mask) in enumerate(groups.items())}}
        for name in predictions:
            g=split_result['groups']
            reconstructed=(g['static_matched_to_K'][name]['total_mse']*selected.sum()+
                           g['other_historical_sites'][name]['total_mse']*(~selected).sum())/count
            assert abs(reconstructed-g['all'][name]['total_mse'])<1e-12
            for group in groups:
                m=g[group][name];d=m['paired_vs_best0085']
                assert abs(.5*(d['paired_height_MSE_difference']+d['paired_agb_MSE_difference'])-
                           d['paired_total_MSE_difference'])<1e-12
        results['splits'][split]=split_result
    path=OUT/'matched_site_historical_validation.json'
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 既有站点对应下的历史分组评估','',
           '问题：总体历史MSE是否掩盖了与K空间来源有关的样本组成差异？本分析只使用既有静态输入对应进行分组，没有训练模型或使用未来标签。','',
           '原验证338站点中匹配50个，其余288个；历史检查1,000站点中匹配100个，其余900个。每组保留全部15林龄及完整40年终点。对应并非官方地理表，两个历史集合此前均已查看。','',
           '## 原0.085模型的分组误差','',
           '| 集合 | 分组 | 站点数 | 树高MSE | AGB MSE | 总MSE |',
           '|---|---|---:|---:|---:|---:|']
    labels={'all':'全部','static_matched_to_K':'静态输入对应K','other_historical_sites':'其余历史站点'}
    for split,record in results['splits'].items():
        for group,models in record['groups'].items():
            m=models['best0085']
            lines.append(f"| {split} | {labels[group]} | {m['sites']} | {m['height_mse']:.8f} | {m['agb_mse']:.8f} | {m['total_mse']:.8f} |")
    lines += ['', '## 与原0.085配对比较','',
              '每一差值由相同站点、林龄及真值计算。负值表示该模型历史误差更低。区间以站点为单位保留15林龄整体重抽样；仅作当前已查看集合的条件描述，未校正空间相关和多重比较，不能当未来误差区间。','',
              '| 集合 | 分组 | 模型 | 总MSE差 | 相对变化 | 树高MSE差 | AGB MSE差 | 总差条件95%区间 |',
              '|---|---|---|---:|---:|---:|---:|---|']
    for split,record in results['splits'].items():
        for group,models in record['groups'].items():
            for name,m in models.items():
                if name not in ('V34_B_public0086','G1_public0085','L46_A_both','L46_B_agb_only','L46_tree_standalone'):continue
                d=m['paired_vs_best0085'];ci=d['conditional_site_bootstrap_95pct_MSE_difference']
                lines.append(f"| {split} | {labels[group]} | {name} | {d['paired_total_MSE_difference']:+.8f} | {d['relative_total_MSE_change']:+.2%} | {d['paired_height_MSE_difference']:+.8f} | {d['paired_agb_MSE_difference']:+.8f} | [{ci[0]:+.8f}, {ci[1]:+.8f}] |")
    lines += ['', '## 判断及使用边界','',
              '历史检查的100个匹配站点里，V34B和G1的排名高于原0.085；其余900个站点方向相反。验证集的50个匹配站点没有给出同样的稳定支持。因此，总体平均确实会掩盖分组差异，但这一发现没有确定哪个模型在真正未来更准。','',
              '这张表只补充空间组成诊断，不替代两个完整历史集合，不按它选择新融合比例，也不把100个匹配站点称为新盲测。它不能检验未来气候、经验初态还原是否正确。完整JSON还保留原0.088、T1、注意力及固定融合对照，避免只展示有利结果。','',
              ('本次已将完成的L46单树及两个预登记固定融合一起加入同一分组，没有改变站点选择或基准。' if 'L46_completed_output' in protocol else
               '若L46完成，原脚本会将其单树及两个预登记固定融合一起加入同一分组；不会改变站点选择或基准。'),'']
    (OUT/'matched_site_historical_validation.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'file':str(path),'matched_sites':{s:r['matched_sites'] for s,r in results['splits'].items()},
        'rankings':{s:{g:sorted([(name,m['total_mse']) for name,m in records.items()],key=lambda x:x[1]) for g,records in r['groups'].items()} for s,r in results['splits'].items()}},ensure_ascii=True))


if __name__=='__main__':main()
