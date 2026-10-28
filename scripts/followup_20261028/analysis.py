"""Bounded-memory diagnosis and biological-rule audit. Original arrays stay read-only."""
from pathlib import Path
import argparse
import csv
import json
import sys
import time
import traceback
import numpy as np

P=Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.dont_write_bytecode=True
sys.path.insert(0,str(P/'scripts/resilient_v2'))
from io_support import read_json,write_json
AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
SCALE=np.array([10.90645,3.39567],dtype='float64')
NAMES=['height','agb','soil','lai','gpp','npp','rh']
PAPER='https://proceedings.neurips.cc/paper_files/paper/2025/file/0b82662b6c32e887bb252a74d8cb2d5e-Paper-Datasets_and_Benchmarks_Track.pdf'


def load_array(f,endpoint=False):
    x=np.load(f,mmap_mode='r',allow_pickle=False)
    assert not x.flags.writeable
    if endpoint and x.ndim==3:x=x[:,-1]
    return np.asarray(x,dtype='float64')


def projected(f,endpoint=False):return np.maximum(load_array(f,endpoint),0.)


def metric(pred,true):
    d=pred-np.asarray(true,dtype='float64');mse=np.mean(d*d,0)
    return {'score':float(np.mean(mse)),'height_mse':float(mse[0]),'agb_mse':float(mse[1]),
            'mean_signed_error_physical':(d.mean(0)*SCALE).tolist(),
            'rmse_physical':(np.sqrt(mse)*SCALE).tolist()}


def grouped_models(cfg,split):
    old=Path(cfg['profile_source_archive']);outputs={}
    for family in ['LGB','GRU']:
        predictions=[]
        for seed in [20261026,20261027,20261028]:
            folder=old/(f'lgb_seed{seed}' if family=='LGB' else f'gru_history40_seed{seed}')
            suffix={'future':'future_raw_scaled.npy','val':'val_endpoint.npy' if family=='LGB' else 'validation_trajectory.npy','holdout':'holdout_endpoint.npy' if family=='LGB' else 'historical_check_trajectory.npy'}[split]
            predictions.append(projected(folder/('profile_'+suffix),True))
        outputs[family+'_profile_n3']=np.mean(predictions,0)
    outputs['best0088']=.5*outputs['LGB_profile_n3']+.5*outputs['GRU_profile_n3']
    tf=P/'artifacts/releases/20261028_132647_v3_first_full_pair_archive/transformer_history40_seed20261026'
    suffix={'future':'future_raw_scaled.npy','val':'validation_trajectory.npy','holdout':'historical_check_trajectory.npy'}[split]
    for arm in ['control','profile']:outputs['TF_'+arm]=projected(tf/(arm+'_'+suffix),True)
    outputs['TF50_best0088']=.5*outputs['TF_profile']+.5*outputs['best0088']
    return outputs


def diagnose(cfg,root,out):
    rows=[];by_age=[];correlations={}
    for split in ['val','holdout']:
        truth=load_array(Path(cfg['cache'])/(split+'_target.npy'))
        predictions=grouped_models(cfg,split)
        for key,pred in predictions.items():
            rows.append({'split':split,'model':key,**metric(pred,truth)})
            for ai,age in enumerate(AGES):by_age.append({'split':split,'model':key,'initial_age':int(age),**metric(pred[ai::15],truth[ai::15])})
        correlations[split]={}
        for key in ['GRU_profile_n3','LGB_profile_n3','best0088']:
            a=predictions[key]-truth;b=predictions['TF_profile']-truth
            correlations[split][key+'_vs_TF_profile']=[float(np.corrcoef(a[:,j],b[:,j])[0,1]) for j in range(2)]
    future=grouped_models(cfg,'future');distribution=[];future_age=[]
    for si,scenario in enumerate(['ssp126','ssp585']):
        part=slice(si*92565,(si+1)*92565);base=future['best0088'][part]
        for key,pred in future.items():
            pred=pred[part];physical=pred*SCALE
            distribution.append({'scenario':scenario,'model':key,'mean_physical':physical.mean(0).tolist(),
                'zero_fraction':(pred==0).mean(0).tolist(),'mean_change_from_best_physical':((pred-base)*SCALE).mean(0).tolist(),
                'rms_change_from_best_physical':np.sqrt(np.mean(((pred-base)*SCALE)**2,0)).tolist(),
                'prediction_correlation_to_best':[float(np.corrcoef(pred[:,j],base[:,j])[0,1]) for j in range(2)],'future_error_measured':False})
            for ai,age in enumerate(AGES):
                x=pred[ai::15];reference=base[ai::15]
                future_age.append({'scenario':scenario,'model':key,'initial_age':int(age),'mean_physical':(x*SCALE).mean(0).tolist(),
                    'zero_fraction':(x==0).mean(0).tolist(),'mean_change_from_best_physical':((x-reference)*SCALE).mean(0).tolist()})
    # The candidate is checked against its real CSV, not just a formula in a report.
    path=Path(cfg['output']).parents[0] if False else P/'artifacts/releases/TF50_best0088_public0096_20261028'
    name='CarbonGlobe_TF_profile_n1_best0088_equal_CG52814_R2initial_nonnegative.csv'
    with (path/name).open(encoding='utf-8-sig',newline='') as f:
        parsed=np.array([[float(x['height']),float(x['agb'])] for x in csv.DictReader(f)])
    np.testing.assert_array_equal(parsed,future['TF50_best0088'])
    record={'historical_metrics':rows,'historical_by_age':by_age,'historical_error_correlations':correlations,
            'future_distribution_only':distribution,'future_by_age':future_age,
            'submitted0096_prediction_reconstructed_exactly':True,'hidden_target_errors_available':False}
    write_json(root/'diagnosis.json',record);write_json(out/'分项诊断.json',record)
    lines=['# 0.096融合：分项误差与预测分布','',
        '表中MSE只能在有答案的历史数据上计算。未来两情景只有预测分布，不能把零值或模型差异当作已知未来误差。', '',
        '| 数据 | 方案 | 总MSE | 树高MSE | 生物量MSE |','|---|---|---:|---:|---:|']
    labels={'best0088':'原0.088融合','TF_profile':'Transformer有林龄信息','TF50_best0088':'新50/50融合','GRU_profile_n3':'GRU三次平均','LGB_profile_n3':'LightGBM三次平均','TF_control':'Transformer无新增信息'}
    for r in rows:lines.append(f"| {'验证' if r['split']=='val' else '历史检查'} | {labels[r['model']]} | {r['score']:.8f} | {r['height_mse']:.8f} | {r['agb_mse']:.8f} |")
    lines+=['','| 情景 | 方案 | 树高均值m | 生物量均值kgC/m² | 树高零值率 | 生物量零值率 |','|---|---|---:|---:|---:|---:|']
    for r in distribution:
        if r['model'] in ['best0088','TF_profile','TF50_best0088']:
            lines.append(f"| {r['scenario']} | {labels[r['model']]} | {r['mean_physical'][0]:.4f} | {r['mean_physical'][1]:.4f} | {r['zero_fraction'][0]:.2%} | {r['zero_fraction'][1]:.2%} |")
    lines+=['','新融合是25%树模型、25%GRU、50%单个Transformer。它同时改变模型成员与家族权重，不能把公开榜退步归因于架构或生物学约束的单一因素。',
        '历史残差相关性与按林龄分项保存在JSON。未来预测相关性不等于未来误差相关性；本地互补也不保证未来互补。',
        'Transformer未来生物量置零后，部分位置使融合中的原预测减半，这是需要核查的行为，不是已经证实的失败原因。','']
    (out/'分项诊断.md').write_text('\n'.join(lines),encoding='utf-8')
    old=next(r for r in rows if r['split']=='holdout' and r['model']=='best0088')
    new=next(r for r in rows if r['split']=='holdout' and r['model']=='TF50_best0088')
    return [f"- 新融合历史检查：树高MSE由{old['height_mse']:.6f}变为{new['height_mse']:.6f}，生物量由{old['agb_mse']:.6f}变为{new['agb_mse']:.6f}；不能将这些本地差值换算成隐藏测试分目标误差。"]


def biology(cfg,root,out,status):
    cache=Path(cfg['cache']);y=np.load(cache/'train_y.npy',mmap_mode='r',allow_pickle=False)
    ids=np.load(cache/'train_ids.npy',mmap_mode='r',allow_pickle=False)
    assert y.shape==(52814,15,41,7) and not y.flags.writeable and len(ids)==52814
    total=0;minimum=np.full(7,np.inf);maximum=np.full(7,-np.inf);neg=np.zeros(7,dtype='int64');zero=neg.copy()
    npp_above_gpp=0;bins=np.array([0,1.5,2,3,5,10,15,20,25,30,35,100.])
    relations={i:{'count':0,'sum':0.,'sum2':0.,'min':np.inf,'max':-np.inf} for i in range(len(bins)-1)}
    for start in range(0,52814,64):
        block=np.array(y[start:start+64],dtype='float32')
        if not np.isfinite(block).all():raise ValueError('Nonfinite original training labels')
        flat=block.reshape(-1,7);total+=len(flat)
        minimum=np.minimum(minimum,flat.min(0));maximum=np.maximum(maximum,flat.max(0))
        neg+=(flat<0).sum(0);zero+=(flat==0).sum(0);npp_above_gpp+=int((flat[:,5]>flat[:,4]).sum())
        h=flat[:,0];agb=flat[:,1]
        for i in relations:
            values=agb[(h>=bins[i])&(h<bins[i+1])].astype('float64')
            if not len(values):continue
            r=relations[i];r['count']+=len(values);r['sum']+=float(values.sum());r['sum2']+=float((values*values).sum())
            r['min']=min(r['min'],float(values.min()));r['max']=max(r['max'],float(values.max()))
        if start%4096==0:status('biology_full_training_scan',sites=min(52814,start+64),total=52814)
    delta=[]
    for ai,age in enumerate(AGES):
        for j,name in enumerate(NAMES[:2]):
            values=np.array(y[:,ai,:,j],dtype='float32');change=np.diff(values,axis=1)
            q=np.quantile(change,[0,.001,.01,.5,.99,.999,1])
            delta.append({'initial_age':int(age),'target':name,'transitions':int(change.size),
                'declines':int((change<0).sum()),'decline_fraction':float((change<0).mean()),
                'unchanged_fraction':float((change==0).mean()),'quantile_probs':[0,.001,.01,.5,.99,.999,1],
                'increment_quantiles':q.tolist(),'state_min':float(values.min()),'state_max':float(values.max())})
        status('biology_exact_increment_quantiles',initial_age=int(age),completed_ages=ai+1,total_ages=15)
    growth={}
    for name in NAMES[:2]:
        selected=[x for x in delta if x['target']==name];n=sum(x['transitions'] for x in selected);d=sum(x['declines'] for x in selected)
        growth[name]={'all_transitions':n,'declines':d,'decline_fraction':d/n,
            'minimum_increment':min(x['increment_quantiles'][0] for x in selected),
            'maximum_increment':max(x['increment_quantiles'][-1] for x in selected)}
    monthly=[]
    for age in [1,70,500]:
        raw=np.load(Path(cfg['data_dir'])/f'data_global/glob_Y{age:03d}.npy',mmap_mode='r',allow_pickle=False)
        sample=np.array(raw[ids[:64]],dtype='float32')
        monthly.append({'age':age,'sample_sites':64,'years_each':41,'max_month_dimension_difference_per_target':np.max(np.abs(sample-sample[:,:,-1:,:]),axis=(0,1,2)).tolist()})
    by_height=[]
    for i,r in relations.items():
        if not r['count']:continue
        mean=r['sum']/r['count'];std=np.sqrt(max(0.,r['sum2']/r['count']-mean*mean))
        by_height.append({'height_bin_m':[float(bins[i]),float(bins[i+1])],'count':r['count'],'agb_mean':mean,'agb_std':float(std),'agb_min':r['min'],'agb_max':r['max']})
    stats={name:{'count':total,'min':float(minimum[j]),'max':float(maximum[j]),'negative_count':int(neg[j]),'zero_count':int(zero[j])} for j,name in enumerate(NAMES)}
    record={'scope':'all 52814 training sites, all15 ages, all41 annual states; no validation/test used for thresholds',
        'state_values_per_target':total,'variable_stats':stats,'annual_increment_by_initial_age':delta,'annual_increment_summary':growth,
        'height_bin_agb_distribution':by_height,'NPP_above_GPP_count':npp_above_gpp,
        'raw_month_axis_sample_check':monthly,'sample_check_is_not_global_proof':True,
        'paper_source':PAPER,'paper_units_table_page_1based':24,
        'paper_target_units':{'height':'m','agb':'kgC m^-2','soil':'kgC m^-2','lai':'dimensionless','gpp':'kgC m^-2, annual report','npp':'kgC m^-2, annual report','rh':'kgC m^-2, annual report'},
        'rules':{'nonnegative_height_agb':'output-only candidate supported by definitions; actual negative label counts reported',
            'always_increasing_height_agb':'not adopted; check observed negative annual changes',
            'height_upper_35m':'historical reference only, not an established future hard limit',
            'fixed_height_agb_ratio':'not adopted; a deterministic relation is not established',
            'delta_AGB_equals_NPP_minus_Rh':'not adopted; aboveground biomass is not the complete ecosystem carbon stock',
            'NPP_le_GPP':'report empirical violations first; would require definition checks and multi-output design',
            'clamp_all_initial_inputs_nonnegative':'not adopted; competition initials may be transformed; R2 not officially confirmed'}}
    write_json(root/'biology.json',record);write_json(out/'生物学规则核查.json',record)
    lines=['# 生物学限制：训练数据与定义核查','',
        '本次遍历全部52,814训练站点、15林龄、41个年状态。只读映射并分块计算，分位数也使用全部对应年际变化，没有减少任何训练模型的数据量。以下是数据证据，不是已经实施的新约束。','',
        '| 变量 | 状态数 | 最小值 | 最大值 | 负值数 | 零值数 |','|---|---:|---:|---:|---:|---:|']
    for name,s in stats.items():lines.append(f"| {name} | {s['count']:,} | {s['min']:.6g} | {s['max']:.6g} | {s['negative_count']:,} | {s['zero_count']:,} |")
    lines+=['','| 目标 | 年际变化数 | 下降比例（变化<0） | 最小年变化 | 最大年变化 |','|---|---:|---:|---:|---:|']
    for name,g in growth.items():lines.append(f"| {name} | {g['all_transitions']:,} | {g['decline_fraction']:.2%} | {g['minimum_increment']:.6g} | {g['maximum_increment']:.6g} |")
    lines+=['','## 可采用与不宜直接采用的规则','',
        '- 树高和地上生物量的非负输出有物理意义。现有候选已做最终截负；训练中的非负输出设计仍需独立对照，不能保证降低未来误差。',
        '- 真值中存在下降时，不应强制所有年份、所有林龄都只增长。下降计数也不是死亡率；极小下降可能含数值变化。',
        '- 历史最大树高可以作为诊断参照，尚无依据将35米直接规定为未来所有地点的硬上限。',
        '- 同一树高区间内的AGB统计只说明观测分布，不能在未核对林型、密度与定义时强制单一比例。','',
        '## 年尺度与碳收支定义','',
        f'[CarbonGlobe原论文]({PAPER})第24页变量表将GPP、NPP、Rh列为年尺度指标；AGB、土壤碳单位为kgC/m²，树高为米。',
        '抽查三个林龄各64个训练站点，原始Y的12个月位置在各年重复同一组目标值。该样本检查不能替代全局生成代码审查，但不能把这12份重复值相加当成年通量。当前流程读取每年最后一个位置，遵循已有年度协议。',
        '不能强行令ΔAGB=NPP−Rh：AGB仅为地上生物量，完整碳收支还涉及其他碳库、分配和转移项。当前网络只输出树高与AGB，尚不足以实施完整碳守恒方程。',
        f'训练年度状态中NPP大于GPP的计数为{npp_above_gpp:,}；这是经验核查，不单独构成可对所有未来输入实施的硬规则。',
        '测试初态的经验还原仍未获得官方公式确认，不能把其提供值中的负数直接当作负的物理存量，也不能统一裁掉七项输入的负值。','',
        '下一轮可检验非负输出参数化和有条件的异常年变化惩罚。阈值应由训练数据与模拟器定义确定，并保留无约束模型；本次没有启动生物学约束模型训练。','']
    (out/'生物学规则核查.md').write_text('\n'.join(lines),encoding='utf-8')
    return [f"- 全部训练数据中，树高/AGB的负值数为{int(neg[0])}/{int(neg[1])}；真值年际下降比例分别为{growth['height']['decline_fraction']:.2%}/{growth['agb']['decline_fraction']:.2%}，不能直接强制逐年增长。",
            '- 35米仅作历史参照，不作为已确认未来硬上限；ΔAGB=NPP−Rh及固定树高—生物量比例均不直接采用。',
            '- 初态提供值与物理量需要区分；未训练新的生物学约束模型，也未改变封存模型输出。']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',type=Path,required=True);args=parser.parse_args()
    suite=args.suite;cfg=read_json(suite/'followup_config.json');out=Path(cfg['output']);root=suite/'analysis';root.mkdir(exist_ok=True)
    if (root/'complete.json').exists():return
    started=time.perf_counter()
    def status(stage,**kw):
        value={'stage':stage,'seconds':time.perf_counter()-started,**kw};write_json(root/'progress.json',value);print(json.dumps(value,ensure_ascii=True),flush=True)
    try:
        status('historical_target_and_age_diagnosis');findings=diagnose(cfg,root,out)
        status('biological_rule_audit');findings+=biology(cfg,root,out,status)
        complete={'diagnosis_complete':True,'biology_complete':True,'training':False,'seconds':time.perf_counter()-started,
                  'report_findings':findings,'original_data_modified':False,'hidden_targets_used':False,'uploaded':False}
        write_json(root/'complete.json',complete);status('complete')
    except Exception:
        error=traceback.format_exc();(root/'error.txt').write_text(error,encoding='utf-8');status('failed',error=error[-2500:]);raise


if __name__=='__main__':main()
