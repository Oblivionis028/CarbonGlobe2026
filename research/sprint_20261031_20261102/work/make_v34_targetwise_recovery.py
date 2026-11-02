"""Prepare two post-hoc, single-target controls from immutable model predictions."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
import json
pointer=json.loads((CHAT/'outputs/V34_当前任务.json').read_text(encoding='utf-8'))
archive=Path(pointer['archive']);OUT=CHAT/'outputs/V34_瓶颈复盘_20261031'
sys.path.insert(0,str(archive/'source'))
from v34_common import read_json,write_json,checked_csv,metric,AGES,now,sha256
cfg=read_json(archive/'config.json');analysis=read_json(OUT/'新旧分支逐项诊断.json')

def load(p):return np.asarray(np.load(p,mmap_mode='r',allow_pickle=False),dtype='float64')
def mean(paths):return np.mean([np.maximum(load(p),0.) for p in paths],axis=0)
def old_gru(split):
 if split=='future':return mean([Path(cfg['best_archive'])/f'gru_history40_seed{s}'/'profile_future_raw_scaled.npy' for s in cfg['seeds']])
 window='validation' if split=='val' else 'historical_check'
 return np.mean([np.maximum(load(Path(cfg['old_full_archive'])/f'gru_history40_seed{s}'/f'profile_{window}_trajectory.npy')[:,-1],0.) for s in cfg['seeds']],axis=0)

def paired_interval(p,base,truth,seed):
 n=len(p)//15
 delta=(((p-truth)**2-(base-truth)**2).reshape(n,15,2)).mean((1,2))
 rng=np.random.default_rng(seed);resampled=[]
 for first in range(0,2000,100):
  idx=rng.integers(0,n,size=(min(100,2000-first),n))
  resampled.extend(delta[idx].mean(1).tolist())
 return {'unit':'site, with all15 ages kept together', 'bootstrap_draws':2000,
  'mean_MSE_difference':float(delta.mean()),'conditional_95pct_interval_MSE_difference':np.quantile(resampled,[.025,.975]).tolist(),
  'fraction_sites_lower_error':float(np.mean(delta<0)),
  'previously_inspected_set':True,'posthoc_selection_not_adjusted':True,
  'spatial_dependence_not_corrected':True,'public_accuracy_inference':None}

combined=OUT/'reconstruction';combined.mkdir(exist_ok=True)
candidates={};intervals={};pairs={}
for split in ['val','holdout','future']:
 base=load(archive/'combined'/f'{split}_benchmark0085.npy')
 tree=mean([archive/'models'/f'tree_{s}'/f'{split}_endpoint.npy' for s in cfg['seeds']])[:,0]
 gru=old_gru(split)[:,1]
 att=load(archive/'combined'/f'A_single_{split}.npy')[:,1]
 t1=base.copy();t1[:,1]=.5*tree+.5*gru
 t2=base.copy();t2[:,1]=.5*base[:,1]+.5*att
 values={'T1_new_AGBtree_keep_old_GRU':t1,'T2_attention_AGB_half_keep_old_height':t2}
 for key,p in values.items():
  np.testing.assert_array_equal(p[:,0],base[:,0])
  if not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid reconstructed prediction')
  np.save(combined/(key+'_'+split+'.npy'),p,allow_pickle=False)
 if split=='future':
  for key,p in values.items():
   path=OUT/'提交候选'/('CarbonGlobe_V34_'+key+'_CG52814_R2initial_nonnegative.csv')
   checked=checked_csv(path,p,Path(cfg['test_dir'])/'sample_submission.csv')
   checked.update(public_score=None,height_185130_rows_identical_0085=True,posthoc_control=True,
      weights_chosen_from_public_score_search=False,weights_fixed_half=True)
   candidates[key]=checked
 else:
  truth=load(Path(cfg['cache'])/f'{split}_target.npy')
  intervals[split]={key:paired_interval(p,base,truth,20261031) for key,p in values.items()}
  pairs[split]={}
  window='validation' if split=='val' else 'historical_check'
  for s in cfg['seeds']:
   old=Path(cfg['old_full_archive'])
   tree_old=np.maximum(load(old/f'lgb_seed{s}'/f'profile_{split}_endpoint.npy')[:,1],0.)
   gru_one=np.maximum(load(old/f'gru_history40_seed{s}'/f'profile_{window}_trajectory.npy')[:,-1,1],0.)
   tree_new=np.maximum(load(archive/'models'/f'tree_{s}'/f'{split}_endpoint.npy')[:,0],0.)
   b=.5*tree_old+.5*gru_one;n=.5*tree_new+.5*gru_one
   bm=float(np.mean((b-truth[:,1])**2));nm=float(np.mean((n-truth[:,1])**2))
   pairs[split][str(s)]={'old_AGB_mse':bm,'new_tree_old_GRU_AGB_mse':nm,'relative_change':nm/bm-1}

references={}
for parent in [Path(cfg['best_archive']),archive]:
 manifest=parent/'manifest.json';references[str(manifest)]=sha256(manifest)
provenance={'created_at':now(),'current_best_public_score':.085,
 'T1_formula':'height=frozen0085; AGB=0.5mean3(floor(newAGBtree))+0.5mean3(floor(originalGRU_AGB))',
 'T2_formula':'height=frozen0085; AGB=0.5frozen0085_AGB+0.5floor(V34_attention_AGB)',
 'weight_archives_reused':references,'weights_not_retrained_or_modified':True,
 'posthoc_after_V34_public_results':True,'same_historical_sets_previously_inspected':True,
 'no_new_blind_test':True,'candidate_files':candidates,'paired_seed_comparisons':pairs,
 'conditional_bootstrap':intervals,'new_training':False,'uploaded':False,
 'does_not_relabel_original_V34_full_results_as_success':True}
write_json(OUT/'单目标恢复候选与来源.json',provenance)

report=['# V3.4公开结果复盘与下一步', '', '核查时间：'+now(), '',
 '官方确认：B_full=0.086，A_single=0.119，AB_fixed=0.094；原0.085仍为最好已确认成绩。今日已用3次、查询时还可提交2次。', '',
 '## 已定位到的现象', '',
 '新树和新GRU一起替换，掩盖了各自作用。复用封存预测逐项检查后发现：只替换新AGB树模型、保留旧GRU，两个历史评价集合均改善；只替换新GRU则两个集合均退步。后者是本地归因，不能换算它对公开榜造成多少误差。', '',
 '| 方案，树高均保持0.085 | 验证MSE | 历史检查MSE |', '|---|---:|---:|']
for key,label in [('benchmark0085','原0.085'),('only_replace_tree','T1：新AGB树＋旧GRU'),('only_replace_GRU3','只换新GRU'),('B_full','已提交B_full'),('half_old_AGB_half_attention_AGB','T2：只在AGB中加入一半注意力预测')]:
 v=analysis['component_comparisons']['val'][key]['score'];h=analysis['component_comparisons']['holdout'][key]['score']
 report.append(f'| {label} | {v:.8f} | {h:.8f} |')
report+=['', 'T1验证总误差降低2.96%、历史检查降低1.91%；T2分别降低6.74%、0.39%。均为旧数据上的后验组合分析，不是新的独立验证，也不保证公开榜改善。', '',
 'T1优先于T2：T1只替换树分支，改动更集中，历史检查改善也更大。三种子的配对与按站点成组的描述性重抽样已记录；没有据此宣称因果效应或未来统计显著性。', '',
 'A单模型和B固定等权混合的三次公开MSE显示，50%的A权重过高。按显示值计算的二次误差关系仅作诊断；分数有舍入、公开子集不可见，不据此再搜索排行榜权重或推断私有榜。', '',
 '注意力单模型未来AGB约15.24%为零，原0.085为0%；高初始AGB样本中，注意力预测低于初态一半约14.49%，原0.085约5.73%。这说明响应不同，不能直接说这些未来预测都错了，也不据此强制增长或设置生物量下限。', '',
 '## 已准备的两个单目标对照', '']
for key,record in candidates.items():
 report+=['- ['+key+'](<'+record['file'].replace('\\','/')+'>)：185,130行，编号、有限非负值、保存重读、缩放和树高不变检查通过。公开成绩未知。']
report+=['', '未上传、未自动提交。原0.085和V3.4完整模型都保留，新权重未训练；这两个后验对照不能改写原V3.4主方案未提分的结论。', '',
 '## 下一轮的优先顺序', '',
 '1. 先用T1做一次只改AGB树分支的外部对照。T2放在第二顺位，历史检查收益很小。保留0.085，不承诺新分数。',
 '2. 先检查已知的输入约定风险：初态经验还原的来源，以及7项静态土壤参数的线性差异。后者能支持站点来源关联，却不能证明参数一定被错误编码。只检验有独立依据的转换，不把未来气候强行拉回历史均值，不把同站点历史标签当成未来答案。',
 '3. 把跨时期检验作为下一次大训练的前置证据。仅用前20年拟合参数、统计和早停，再预测后20年；区分已知站点的跨时期预测与新站点加跨时期预测。既有40年模型不能充当这项独立检验。V3.1已有滑动起点实验，不把原样重复当作新方案。',
 '4. 若仍有稳定互补，再做按目标、林龄和环境的轻量纠偏。纠偏训练用训练站点内部的留出预测，338验证站点从所有训练层级排除。最终基模型仍按完整训练划分拟合；不根据公开榜反复挑系数。',
 '5. 暂缓加深注意力或追加同架构种子。若研究生物学过程，先设计状态反馈与辅助状态监督的明确对照，保留原符号与单位；它们不是已经有效的碳守恒约束，不在本次自动训练。', '',
 '## 证据边界', '',
 '本轮只读已有数据和模型预测，新生成两个提交对照及诊断记录，没有新训练或数据上传。1,000历史检查站点已反复查看，不称为盲测。额外对照具有后验选择偏差；重抽样不修复该偏差，也不验证未来气候泛化。', '',
 'Lucas公开Notebook曾有0.060公开榜对应记录，但其最终模型、31次预测与权重没有完整公开，不能承诺直接复现该成绩。其经验初态还原与公开榜校准部分要如实注明来源。', '']
(OUT/'瓶颈复盘与可执行下一步.md').write_text('\n'.join(report),encoding='utf-8')
print(json.dumps({'candidates':candidates,'paired_seed_comparisons':pairs,'conditional_bootstrap':intervals,
 'report':str(OUT/'瓶颈复盘与可执行下一步.md'),'new_training':False,'uploaded':False},ensure_ascii=True,indent=2))
