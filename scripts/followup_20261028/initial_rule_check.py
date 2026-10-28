"""Test proposed input semantics against observed training relations, no correction fitting."""
from pathlib import Path
import argparse
import sys
import numpy as np
P=Path(r'D:\KAGGLE\CarbonGlobe2026');sys.path.insert(0,str(P/'src'));sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json
from carbonglobe.data import zip_memmap
OFFSET=np.array([-.900947,-.401412,-.532395,.117938,.259026,.127815,.084656])
FACTOR=np.array([.876341,.876,.8413,.954,.844,.8438,.8588])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args();suite=args.suite
    cfg=read_json(suite/'followup_config.json');out=Path(cfg['output']);root=suite/'analysis';rows=[]
    for scenario in ['ssp126','ssp585']:
        y=zip_memmap(Path(cfg['test_dir'])/('test_'+scenario+'.npz'),'test_y0.npy')
        for name,x in [('as_provided',np.asarray(y,dtype='float64')),('R2_inverse7',(np.asarray(y,dtype='float64')-OFFSET)/FACTOR)]:
            x=x.reshape(-1,7);eps=1e-5;h=np.abs(x[:,0])<=eps;a=np.abs(x[:,1])<=eps
            rows.append({'scenario':scenario,'policy':name,'rows':len(x),
                'NPP_exceeds_GPP_by_over_1e_6':int((x[:,5]>x[:,4]+1e-6).sum()),
                'height_agb_near_zero_disagreement':int((h!=a).sum()),
                'height_below_minus_1e_5':int((x[:,0]<-eps).sum()),'agb_below_minus_1e_5':int((x[:,1]<-eps).sum()),
                'min_GPP':float(x[:,4].min()),'min_NPP':float(x[:,5].min()),'hidden_accuracy_inferred':False})
    b=read_json(root/'biology.json');b['known_future_initial_relation_checks']=rows
    b['GPP_negative_semantics']='Negative GPP is observed in historical labels; its simulator/sign/processing convention is not resolved by this audit. Do not relabel or clamp it without evidence.'
    write_json(root/'biology.json',b);write_json(out/'生物学规则核查.json',b)
    lines=['','## 已知测试初态与定义不确定性','',
        '历史GPP出现负值，其模拟器符号或预处理约定尚未由本次核查解释。这里只确认数据现象，不能擅自改名、取绝对值或裁零。', '',
        '| 情景 | 初态读取 | NPP数值高于GPP数量（差>1e−6） | 树高／AGB近零状态不一致数量 |',
        '|---|---|---:|---:|']
    for r in rows:lines.append(f"| {r['scenario']} | {r['policy']} | {r['NPP_exceeds_GPP_by_over_1e_6']:,} | {r['height_agb_near_zero_disagreement']:,} |")
    lines+=['','原样值尚非确认的物理量；R2检查也以经验还原成立为前提。这些计数只能检验已知输入的关系，不能证明测试生成公式正确，更不是未来准确率。未按结果重新拟合系数或修改模型输入。','']
    with (out/'生物学规则核查.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(rows)


if __name__=='__main__':main()
