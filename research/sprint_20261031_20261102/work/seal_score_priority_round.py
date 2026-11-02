"""Prepare a reviewable score-first round, or copy its verified local bundle.

Default: workspace preparation only. --publish: append-only project outputs.
Never calls Kaggle, starts training, overwrites the public best, or uploads.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse
import csv
import hashlib
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
BASE=ROOT/'outputs/score_priority_0051_20261101'
BUNDLE=BASE/'reviewed_bundle'
RELEASE=PROJECT/'artifacts/releases/ScorePriority_0051_attempt_20261101'
DEST=PROJECT/'artifacts/submissions/20261101_LB3'
REPORT=PROJECT/'docs/ScorePriority_0051_2026-11-01.md'
BEST=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'
REGISTRY=ROOT/'outputs/LB_feedback32_20261101/submission_registry.json'
MATRIX=ROOT/'outputs/LB_feedback32_20261101/scaled_predictions.npy'
MODEL_RUNS=['DHT1_full_20261101_192100','DHT1_extended_full_20261101','DHT1_endpoint_full_20261101',
            'XGB50_full_20261101','XGB174_full_20261101']
MAIN='CarbonGlobe_LB3_RoundingAware32_nonnegative.csv'
PROBE='CarbonGlobe_LB3_XGB174_probe15_nonnegative.csv'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def metric(p,y):
    e=(np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64'))**2
    return {'total_mse':float(e.mean()),'target_mse':e.mean(0).tolist()}
def copy(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)

def prepare():
    BUNDLE.mkdir(exist_ok=False)
    for name in ('analysis','candidates','models','source'): (BUNDLE/name).mkdir()
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    best_before=BEST.read_bytes();best=read(BEST);assert best['public_score']==.068
    registry=read(REGISTRY);assert sha(MATRIX)==registry['prediction_matrix_sha256']
    P=np.load(MATRIX,mmap_mode='r',allow_pickle=False);assert P.shape==(32,370260)
    s=np.array([x['public_score'] for x in registry['entries']]);b=31
    assert s[b]==.068 and registry['entries'][31]['reference']==57861343
    audit=read(BASE/'full_rank_quantization_audit.json')
    fit=next(item for item in audit['solutions'] if item.get('score_rounding_penalty')==.0005)
    assert fit['success']
    w=np.array(fit['weights'],dtype='float64');assert abs(w.sum()-1)<1e-10 and abs(w).sum()<4.
    D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2;q=s-s[b]-np.diag(G)
    raw=w@P;final=np.maximum(raw,0.).reshape(-1,2)
    proxy=float(s[b]+q@w+w@G@w)
    pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
    np.testing.assert_allclose(proxy,w@s-.5*(w@pair@w),atol=2e-14,rtol=0)
    gradient=q+2*G@w;active=np.abs(w)>1e-6;penalty=.0005
    multiplier=float(np.median(-gradient[active]-penalty*np.sign(w[active])))
    residual=max(float(np.max(np.abs(gradient[active]+multiplier+penalty*np.sign(w[active])))),
                 float(np.maximum(np.abs(gradient[~active]+multiplier)-penalty,0).max(initial=0)))
    assert residual<2e-6, residual
    assert np.isfinite(final).all() and not (final<0).any()
    np.save(BUNDLE/'analysis/LB3_unclipped.npy',raw.reshape(-1,2),allow_pickle=False)
    np.save(BUNDLE/'analysis/LB3_nonnegative.npy',final,allow_pickle=False)
    with Path(registry['entries'][31]['local_file']).open(encoding='utf-8-sig',newline='') as f:
        ids=[row['id'] for row in csv.DictReader(f)]
    assert len(ids)==185130 and len(set(ids))==len(ids)
    assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==registry['id_order_sha256']
    (BUNDLE/'analysis/ordered_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
    copy(MATRIX,BUNDLE/'analysis/scored_predictions.npy');copy(REGISTRY,BUNDLE/'analysis/submission_registry.json')
    copy(BASE/'full_rank_quantization_audit.json',BUNDLE/'analysis/full_rank_quantization_audit.json')
    copy(BASE/'existing_basis_audit.json',BUNDLE/'analysis/existing_basis_audit.json')
    copy(BASE/'official_current_receipt.json',BUNDLE/'analysis/official_current_receipt.json')
    review={'created_at':now,'public_best':.068,'target':.051,'target_reached':False,
            'weights32':w.tolist(),'L1':float(abs(w).sum()),'raw_proxy_MSE':proxy,
            'raw_proxy_gain_vs_LB2':float(.068-proxy),'KKT_residual':residual,
            'raw_negative_fraction':float((raw<0).mean()),'final_zero_fraction_H_AGB':(final==0).mean(0).tolist(),
            'rounding_conditional_halfwidth':float(.0005*abs(w).sum()),
            'beta_sensitivity_raw':{str(beta):float(s[b]+(s-s[b]-beta*np.diag(G))@w+beta*w@G@w) for beta in (.9,1.,1.1)},
            'actual_public_score':None,'private_score':None,'final_clipped_score_estimate':None,
            'uses_public_feedback_not_independent_test':True,'new_model_information':{}}
    cache=PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'
    for run in MODEL_RUNS:
        source=ROOT/'outputs'/run;result=read(source/'results.json');assert result['status']=='complete'
        model_dir=BUNDLE/'models'/run;model_dir.mkdir()
        for path in source.iterdir():
            if not path.is_file():continue
            if path.suffix in ('.json','.py','.pt','.npz','.ubj') and not path.name.endswith('_partial.ubj'):
                copy(path,model_dir/path.name)
            elif path.name in ('val_scaled.npy','holdout_scaled.npy','future_scaled.npy'):
                copy(path,model_dir/path.name)
        if run.startswith('DHT1_full_') or run.startswith('DHT1_extended_'):continue
        info={'actual_public_score':None,'selected_by':'338-site historical validation, no test labels',
              'training_sites':result['training_sites'],'historical':{}}
        N=np.load(source/'future_scaled.npy',mmap_mode='r',allow_pickle=False).astype('float64').reshape(-1)
        delta=N-P[b];ev,V=np.linalg.eigh(G);valid=ev>ev[-1]*.001
        coefficients=V[:,valid]@((V[:,valid].T@(D@delta/P.shape[1]))/ev[valid])
        novel=delta-coefficients@D
        info['squared_departure_vs_LB2']=float(np.mean(delta*delta))
        info['novel_direction_energy_fraction']=float(np.mean(novel*novel)/np.mean(delta*delta))
        info['novelty_does_not_measure_accuracy']=True
        for split in ('val','holdout'):
            y=np.load(cache/(split+'_y.npy'),mmap_mode='r',allow_pickle=False)
            true=np.asarray(y[:,:,40,:2],dtype='float64').reshape(-1,2)/np.array([10.90645,3.39567])
            baseline=np.maximum(np.load(ROOT/('outputs/NCO2_AGB_full_20261031_173343/'+split+'_candidate.npy'),mmap_mode='r',allow_pickle=False),0)
            pred=np.load(source/(split+'_scaled.npy'),mmap_mode='r',allow_pickle=False)
            info['historical'][split]={'NC1':metric(baseline,true),'pure':metric(pred,true),
                                      'fixed15pct_NC1_blend':metric(.85*baseline+.15*pred,true)}
        review['new_model_information'][run]=info
    xgb=np.load(ROOT/'outputs/XGB174_full_20261101/future_scaled.npy',mmap_mode='r',allow_pickle=False)
    outputs={}
    for name,pred in ((MAIN,final),(PROBE,.85*final+.15*xgb)):
        file=BUNDLE/'candidates'/name
        with file.open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
            for identifier,values in zip(ids,pred,strict=True):writer.writerow([identifier,float(values[0]),float(values[1])])
        with file.open(encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb'];back=np.empty_like(pred)
            for i,row in enumerate(reader):assert row['id']==ids[i];back[i]=float(row['height']),float(row['agb'])
            assert i+1==185130
        np.testing.assert_array_equal(back,pred);assert np.isfinite(back).all() and not (back<0).any()
        outputs[name]={'candidate':str(DEST/name),'CSV_sha256':sha(file),'rows':185130,
                       'sample_ID_order_exact':True,'finite_nonnegative':True,'CSV_roundtrip_exact':True,
                       'scaled_once_no_new_division':True,'actual_score':None}
    review['outputs']=outputs;review['recommended']=MAIN
    write(BUNDLE/'analysis/review.json',review)
    write(BUNDLE/'analysis/blend_specification.json',{'matrix':'scored_predictions.npy','weights':w.tolist(),
          'ordered_ids':'ordered_ids.txt','projection':'max(value,0)','score_rounding_penalty':.0005,
          'source_matrix_sha256':sha(MATRIX),'CSV_values_already_scaled_once':True})
    for name in ('direct_horizon_profile.py','xgb50_full.py','prepare_score_priority_candidates.py',
                 'refresh_score_priority_sources.py','seal_score_priority_round.py','jst40_future_inference.py'):
        copy(ROOT/'work'/name,BUNDLE/'source'/name)
    copy(BASE/'public_source_receipts.json',BUNDLE/'analysis/public_source_receipts.json')
    copy(BASE/'public_notebooks.json',BUNDLE/'analysis/public_notebooks.json')
    lines=['# 成绩优先：冲击0.051的本轮记录','',f'记录时间：{now}','',
           '**目前官方最好成绩仍为0.068。本轮尚未取得低于0.051的成绩。**','',
           '目标是继续降低排行榜误差。0.068到0.051还需要减少25%的MSE；没有把模型计算出的估值登记为正式成绩。', '',
           '本轮完成了已有32份已评分预测的重新分析，以及两类新的全量模型。原始数据只读，没有上传、自动提交或改变Kaggle最终选择。', '',
           '**已经完成的训练**','',
           '| 模型 | 训练覆盖 | 历史验证MSE | 历史检查MSE |','|---|---|---:|---:|']
    for run,info in review['new_model_information'].items():
        lines.append(f"| {run} | 52,814地点、15林龄、40年环境 | {info['historical']['val']['pure']['total_mse']:.6f} | {info['historical']['holdout']['pure']['total_mse']:.6f} |")
    lines+=['','DHT1先进行了24轮全年度训练，再从第22轮权重继续120轮；第二阶段选中第115轮。随后做了46轮最终年份专项训练，选中第28轮。前两阶段每轮都学习第1至40年、全部15种林龄的状态；最后阶段保留40年环境输入，只针对第40年目标。训练轮数不能简单相加，最终权重来自各阶段保存的最佳检查点。','',
            'GPU树模型分别训练树高和AGB。第一组使用50项特征；第二组给树高174项、给AGB89项。所有训练地点和林龄均保留；使用40年环境的摘要，不宣称树模型逐年递推。没有根据公榜选择新模型的训练轮数。','',
            '这些新单模型的历史误差仍高于NC1对照的0.005382/0.009895。新模型与对照的固定15%融合结果保存在review.json；局部改善不能当作未来测试成绩。它们已封存为后续可验证的互补方向，没有用历史表现直接编造公榜分数。','',
            '**下一次建议提交**','',
            f'主文件：{DEST/MAIN}','',
            '本次融合使用32份已经正式评分的预测，并把三位小数的舍入误差纳入权重限制。相比原来的统一筛选阈值，允许较小但可能有价值的差异进入计算。只使用真实提交CSV中的数值；尚未评分的新模型不混入主文件。','',
            f'裁去负值前，全测试矩阵的代理MSE为{proxy:.6f}，权重绝对值之和为{abs(w).sum():.6f}。它比0.068低约{.068-proxy:.6f}，**但还没有支持低于0.051的依据**。这不是精确公榜预测；公榜地点子集未知，最终裁负也改变了用于计算估值的向量。','',
            '舍入误差在固定矩阵假设下的影响约为±'+f'{review["rounding_conditional_halfwidth"]:.6f}'+'，这不是公榜或私榜置信区间。更弱限制出现了不合理的数值解，已剔除，没有把负的代理MSE解释成模型进步。','',
            f'备用探测文件：{DEST/PROBE}','',
            '备用文件为85%主文件加15%新增GPU树模型。它用于取得新方向的真实反馈，没有给它填写预测排行榜成绩。今天核实时只剩1次额度，因此建议先交主文件；备用文件保留，等新反馈及下一批额度后再决定。','',
            '**文件检查与版本**','',
            '两份文件均为185,130行，id,height,agb三列；ID和样例顺序完全一致；数值有限且非负；输出已按全球均值缩放一次；CSV重读逐值一致。没有增加35米上限。模型重新加载检查通过，完整权重、训练记录、预测、来源和校验值已保存。','',
            f'主文件SHA256：{outputs[MAIN]["CSV_sha256"]}',f'备用文件SHA256：{outputs[PROBE]["CSV_sha256"]}',
            f'封存位置：{RELEASE}','',
            '收到主文件的真实成绩后：若改善，更新最佳记录并重新计算下一步；若持平或变差，继续保留0.068，把后续名额用于验证新预测方向。不能因为目标设为0.051，就用不可靠的巨大正负权重强行算出这个数字。','',
            '方法来源：[Lucas公开分析](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060)、[公开跨林龄基线](https://www.kaggle.com/code/kalidenaiarys/carbonglobe-cross-age-lightgbm-baseline)、[XGBoost GPU文档](https://xgboost.readthedocs.io/en/stable/gpu/index.html)。本轮不是对这些作者未公开高分融合的复现。','']
    (BUNDLE/'本轮记录.md').write_text('\n'.join(lines),encoding='utf-8')
    write(BUNDLE/'delivery.json',{**outputs[MAIN],'archive':str(RELEASE),'report':str(REPORT),
           'raw_proxy_estimate':proxy,'clipped_score_estimate':None,'public_best':.068,'target0051_reached':False,
           'backup_candidate':str(DEST/PROBE),'automatic_submission':False,'best_pointer_unchanged':True,
           'best_pointer_sha256':hashlib.sha256(best_before).hexdigest(),'prepared_bundle':str(BUNDLE)})
    write(BUNDLE/'manifest.json',{'contains_original_datasets':False,'files':{p.relative_to(BUNDLE).as_posix():sha(p)
          for p in BUNDLE.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    assert BEST.read_bytes()==best_before
    print(json.dumps({'prepared':True,'bundle':str(BUNDLE),'main_candidate':outputs[MAIN],
          'raw_proxy_MSE':proxy,'KKT_residual':residual,'new_models':review['new_model_information']},ensure_ascii=True,indent=2))

def publish():
    for rel,digest in read(BUNDLE/'manifest.json')['files'].items():assert sha(BUNDLE/rel)==digest,rel
    delivery=read(BUNDLE/'delivery.json');assert sha(BEST)==delivery['best_pointer_sha256']
    assert not RELEASE.exists();shutil.copytree(BUNDLE,RELEASE)
    DEST.mkdir(parents=True,exist_ok=True)
    for file in (BUNDLE/'candidates').glob('*.csv'):
        target=DEST/file.name
        if target.exists():assert sha(target)==sha(file)
        else:shutil.copy2(file,target)
    REPORT.parent.mkdir(exist_ok=True);copy(BUNDLE/'本轮记录.md',REPORT)
    for rel,digest in read(RELEASE/'manifest.json')['files'].items():assert sha(RELEASE/rel)==digest
    assert sha(BEST)==delivery['best_pointer_sha256']
    delivery['published_at']=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    write(ROOT/'outputs/LB3_delivery.json',delivery)
    pointer=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(pointer)
    state.update(updated_at=delivery['published_at'],training_active=False,active_training=None,
                 next_manual_submission=delivery['candidate'],next_submission_unscored=True,
                 score_priority_target=.051,score_priority_target_reached=False,
                 LB3_archive=str(RELEASE),LB3_report=str(REPORT),LB3_raw_proxy_MSE=delivery['raw_proxy_estimate'],
                 DHT1_complete=True,XGB50_complete=True,XGB174_complete=True)
    write(pointer,state)
    print(json.dumps({'published':True,**delivery},ensure_ascii=True,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    publish() if args.publish else prepare()
