"""Check joint zero states and decline magnitudes without changing any model."""
from pathlib import Path
import argparse
import sys
import numpy as np
P=Path(r'D:\KAGGLE\CarbonGlobe2026');sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args();suite=args.suite
    cfg=read_json(suite/'followup_config.json');out=Path(cfg['output']);root=suite/'analysis'
    y=np.load(Path(cfg['cache'])/'train_y.npy',mmap_mode='r',allow_pickle=False)
    thresholds=np.array([0.,.001,.01,.1]);counts=np.zeros((2,4),dtype='int64');joint=np.zeros(4,dtype='int64');total=0
    for start in range(0,len(y),64):
        x=np.array(y[start:start+64,:,:,:2],dtype='float32');h=x[...,0];a=x[...,1]
        total+=h.size;joint+=np.array([np.sum((h==0)&(a==0)),np.sum((h==0)&(a>0)),np.sum((h>0)&(a==0)),np.sum((h>0)&(a>0))])
        delta=np.diff(x,axis=2)
        for j in range(2):
            for k,t in enumerate(thresholds):counts[j,k]+=int((delta[...,j]<-t).sum())
    n=52814*15*40
    data={'all_annual_states':total,'joint_zero':dict(zip(['both_zero','height_zero_agb_positive','height_positive_agb_zero','both_positive'],map(int,joint))),
          'decline_magnitude_thresholds':thresholds.tolist(),'decline_counts':counts.tolist(),
          'decline_fractions':(counts/n).tolist(),'threshold_units':['m','kgC m^-2'],
          'thresholds_are_descriptive_not_imposed_constraints':True,'full40year_audit_not_used_in_early20_training':True}
    bio=read_json(root/'biology.json');bio['joint_zero_and_decline_magnitudes']=data
    write_json(root/'biology.json',bio);write_json(out/'生物学规则核查.json',bio)
    complete=read_json(root/'complete.json');complete['report_findings']+=['- 全部训练年状态的树高／AGB联合零状态检查已完成；只将其作为联合建模候选，不依据某一个预测头的零值直接裁掉另一个预测。',
        '- 规则审查使用完整历史标签；若将阈值用于新的前20年训练，必须只以前20年重定阈值。它们未输入本轮跨时期模型。']
    write_json(root/'complete.json',complete)
    lines=['','## 联合零状态及下降量级补充','',
        '| 真值组合 | 全部年度状态中的数量 |','|---|---:|']
    for key,value in data['joint_zero'].items():lines.append(f'| {key} | {value:,} |')
    lines+=['','| 目标 | 变化<0 | 变化<−0.001 | 变化<−0.01 | 变化<−0.1 |','|---|---:|---:|---:|---:|']
    for j,name in enumerate(['height（米）','AGB（kgC/m²）']):lines.append('| '+name+' | '+' | '.join(f'{v:.2%}' for v in data['decline_fractions'][j])+' |')
    lines+=['','这些阈值仅用于区分数值变化量级，并不是允许的生物学增长上限。若联合零状态在训练真值中成立，可研究联合零状态概率与正值预测，但不能因为一个预测头为零，就把另一个预测强行归零。',
        '全40年规则审查没有向本轮20年模型提供阈值、统计或权重。若未来把规则加入跨时期模型，需要仅用前20年重新确定阈值，不能引用后20年的分布。','']
    with (out/'生物学规则核查.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(data)


if __name__=='__main__':main()
