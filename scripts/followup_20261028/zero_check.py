"""Describe zero-state consistency; never enforce it on existing predictions."""
from pathlib import Path
import argparse
import sys
import numpy as np
P=Path(r'D:\KAGGLE\CarbonGlobe2026');sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args();suite=args.suite
    sys.path.insert(0,str(suite/'followup_source'));from analysis import grouped_models
    cfg=read_json(suite/'followup_config.json');out=Path(cfg['output']);root=suite/'analysis'
    values=grouped_models(cfg,'future');rows=[]
    for key,p in values.items():
        for si,scenario in enumerate(['ssp126','ssp585']):
            x=p[si*92565:(si+1)*92565];h=x[:,0]==0;a=x[:,1]==0
            rows.append({'model':key,'scenario':scenario,'both_zero_fraction':float((h&a).mean()),
                'height_zero_agb_positive_fraction':float((h&~a).mean()),
                'height_positive_agb_zero_fraction':float((~h&a).mean()),
                'either_mismatch_fraction':float((h!=a).mean()),'future_accuracy_known':False})
    bio=read_json(root/'biology.json');bio['future_prediction_zero_consistency']=rows
    write_json(root/'biology.json',bio);write_json(out/'生物学规则核查.json',bio)
    lines=['','## 预测的零状态一致性','',
        '| 情景 | 模型 | 树高0且AGB正值 | 树高正值且AGB0 | 不一致合计 |','|---|---|---:|---:|---:|']
    for r in rows:
        if r['model'] in ['best0088','TF_profile','TF50_best0088']:
            lines.append(f"| {r['scenario']} | {r['model']} | {r['height_zero_agb_positive_fraction']:.2%} | {r['height_positive_agb_zero_fraction']:.2%} | {r['either_mismatch_fraction']:.2%} |")
    lines+=['','训练真值中的树高和AGB零状态严格对应，是可以研究的联合状态建模依据。但预测的零状态一致性本身不等于准确率；新融合即使在这项诊断上更一致，也不能据此解释或否认公开榜0.096的退步。不得依据这些比例直接修改现有候选。','']
    with (out/'生物学规则核查.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print([r for r in rows if r['model'] in ['best0088','TF_profile','TF50_best0088']])


if __name__=='__main__':main()
