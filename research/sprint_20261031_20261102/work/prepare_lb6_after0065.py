"""Prepare the next scored experiment after LB5=0.065.

All model inputs are frozen predictions. No training, network or submissions.
Default prepares in this workspace; --publish appends reviewed project files.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,csv,hashlib,json,shutil
import numpy as np
from scipy.optimize import minimize
from prepare_lb5_column_control import read_csv,sha,numeric_sha,read,write,now

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=ROOT/'outputs/LB6_after0065_20261102'
BUNDLE=OUT/'publication'
BEST=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'
OLD=ROOT/'outputs/LB5_column_control_20261102'
RELEASE=PROJECT/'artifacts/releases/LB6_after0065_prepared_20261102'
DEST_DIR=PROJECT/'artifacts/submissions/20261102_LB6'
REPORT=PROJECT/'docs/LB5_0065_diagnosis_LB6_2026-11-02.md'

def prepare():
    OUT.mkdir(exist_ok=False)
    protocol={'registered_at':now(),'current_best':.064,'known_AB_only':.065,'known_both_targets':.066,
      'tree_branch_decision':'no more nearby positive-weight variants of this specific XGB whole-model probe this round',
      'neural_direction':'already full-trained DHT1 direct-horizon joint-age model, not XGB',
      'neural_step_rule':'alpha=.15 if alpha^2*allrow_distance<=.002, otherwise .125',
      'curvature_guard_is_not_a_loss_guarantee':True,
      'feedback_fit':'35 actual scored vectors, .0005 L1 score-rounding penalty, sum1 and L1<=5',
      'selection_rule':'feedback-only only if unprojected proxy gain>=.002 and fitted L1<=2.5; otherwise DHT1 probe',
      'no_official_score_for_new_neural_direction':True,'no_private_score_or0051_guarantee':True,
      'no_training':True,'automatic_submission':False}
    write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
    before=BEST.read_bytes();best=read(BEST)
    publication=read(ROOT/'outputs/LB5_公开成绩_20261102/confirmed_publication.json')
    receipt=read(publication['receipt']);scores={x['reference']:x for x in receipt['submissions']}
    sb=float(scores[57871428]['public_score']);sm=float(scores[57893976]['public_score'])
    sc=float(scores[publication['reference']]['public_score'])
    assert best['public_score']==sb==.064 and sm==.066 and sc==.065
    assert publication['confirmed'] and not publication['new_best'] and receipt['allowance']['num_allowed_now']==3
    ids,B=read_csv(best['CSV_path']);assert sha(best['CSV_path'])==best['CSV_sha256']
    p4=read(ROOT/'outputs/LB4_公开成绩_20261102/confirmed_publication.json')
    mfile=Path(p4['archive'])/'candidates'/scores[57893976]['filename']
    cfile=Path(publication['archive'])/'candidates'/scores[publication['reference']]['filename']
    mids,M=read_csv(mfile);cids,C=read_csv(cfile);assert ids==mids==cids
    np.testing.assert_array_equal(C[:,0],B[:,0]);np.testing.assert_array_equal(C[:,1],M[:,1])
    attribution={'baseline_actual_score':sb,'both_changed_actual_score':sm,'AGB_only_actual_score':sc,
      'nominal_total_score_change_from_AGB':sc-sb,'nominal_total_score_change_from_height':sm-sc,
      'inferred_height_only_score_central_value':sb+sm-sc,'height_only_value_is_not_official':True,
      'conditional_three_score_rounding_interval':[sb+sm-sc-.0015,sb+sm-sc+.0015],
      'exact_identity_uses_actual_unrounded_scores':True,'no_Gram_assumption_for_attribution':True,
      'conclusion':'both measured positive25pct branches failed to improve the public metric; magnitudes are quantized'}
    old=read(OLD/'submission_registry.json');assert sha(old['prediction_matrix'])==old['prediction_matrix_sha256']
    P0=np.load(old['prediction_matrix'],mmap_mode='r',allow_pickle=False);assert P0.shape==(34,370260)
    P=np.vstack([P0,C.reshape(1,-1)]);np.save(OUT/'scaled_predictions.npy',P,allow_pickle=False)
    entry={'matrix_index':34,'reference':publication['reference'],'filename':cfile.name,
      'public_score':sc,'public_score_string':scores[publication['reference']]['public_score'],
      'status':scores[publication['reference']]['status'],'local_file':str(cfile),'CSV_sha256':sha(cfile),
      'prediction_values_sha256':numeric_sha(C.reshape(-1)),'rows':185130,'columns':2,
      'CSV_values_used_directly_no_second_normalization':True}
    registry={**old,'created_at':now(),'entries':old['entries']+[entry],'matrix_shape':list(P.shape),
      'prediction_matrix':str(OUT/'scaled_predictions.npy'),'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),
      'parent_registry_sha256':sha(OLD/'submission_registry.json'),'num_allowed_now':3}
    write(OUT/'submission_registry.json',registry)
    # Refit the fixed feedback objective, without inventing scores for either
    # the inferred height-only vector or the standalone neural predictor.
    n=35;b=32;s=np.array([e['public_score'] for e in registry['entries']])
    assert s[b]==sb and registry['entries'][b]['reference']==57871428
    D=P-P[b];G=D@D.T/P.shape[1];G=(G+G.T)/2;q=s-s[b]-np.diag(G)
    anchor=np.zeros(n);anchor[b]=1;start=np.r_[anchor,anchor]
    A=np.block([[-np.eye(n),np.eye(n)],[np.eye(n),np.eye(n)]])
    eq=np.r_[np.ones(n),np.zeros(n)];limit=np.r_[np.zeros(n),np.ones(n)]
    fun=lambda x:float(sb+q@x[:n]+x[:n]@G@x[:n]+.0005*x[n:].sum())
    jac=lambda x:np.r_[q+2*G@x[:n],np.full(n,.0005)]
    fit=minimize(fun,start,jac=jac,method='SLSQP',bounds=[(None,None)]*n+[(0,None)]*n,
      constraints=[{'type':'eq','fun':lambda x:eq@x-1,'jac':lambda x:eq},
                   {'type':'ineq','fun':lambda x:A@x,'jac':lambda x:A},
                   {'type':'ineq','fun':lambda x:5-limit@x,'jac':lambda x:-limit}],
      options={'ftol':1e-12,'maxiter':3000})
    assert fit.success,fit.message
    w=fit.x[:n];assert abs(w.sum()-1)<1e-9 and abs(w).sum()<5.0000001
    raw=w@P;feedback=np.maximum(raw,0).reshape(-1,2)
    estimate=float(sb+q@w+w@G@w)
    pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
    np.testing.assert_allclose(estimate,w@s-.5*w@pair@w,atol=3e-14,rtol=0)
    fitted={'weights35':w.tolist(),'raw_proxy_MSE':estimate,'raw_proxy_gain':float(sb-estimate),
      'L1':float(abs(w).sum()),'new_actual_score':None,'clipped_score_estimate':None,
      'conditional_rounding_halfwidth':float(.0005*abs(w).sum())}
    model=Path(best['archive'])/'model/models/DHT1_endpoint_full_20261101'
    result=read(model/'results.json');assert result['status']=='complete' and result['training_sites']==52814
    assert result['climate_input_years']==40 and result['annual_horizons_per_site']==1
    N0=np.load(model/'future_scaled.npy',mmap_mode='r',allow_pickle=False)
    assert not N0.flags.writeable and N0.shape==B.shape
    assert sha(model/'future_scaled.npy')==result['evaluations']['future']['prediction_sha256']
    N=np.asarray(N0,dtype='float64');assert np.isfinite(N).all() and not (N<0).any()
    distance=float(np.mean((N-B)**2));alpha=.15 if .15**2*distance<=.002 else .125
    probe=(1-alpha)*B+alpha*N
    assert np.isfinite(probe).all() and not (probe<0).any()
    neural={'frozen_model':str(model),'future_prediction_sha256':sha(model/'future_scaled.npy'),
      'actual_neural_score':None,'alpha':alpha,'allrow_squared_distance':distance,
      'curvature_cost_if_error_dot_zero':alpha**2*distance,'not_a_loss_bound_or_actual_score':True,
      'model_training_sites':52814,'ages':15,'climate_input_years':40,
      'training':'full annual pretraining followed by year40 endpoint fine-tuning; no new training this turn'}
    chosen='feedback35' if fitted['raw_proxy_gain']>=.002 and fitted['L1']<=2.5 else 'DHT1'
    tag='15' if alpha==.15 else '125'
    names={'feedback35':'CarbonGlobe_LB6_feedback35_nonnegative.csv',
           'DHT1':f'CarbonGlobe_LB6_DHT1_probe{tag}_with_LB3_nonnegative.csv'}
    checks={}
    for name,pred in (('feedback35',feedback),('DHT1',probe)):
        file=OUT/names[name]
        with file.open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
            for rid,values in zip(ids,pred,strict=True):writer.writerow([rid,float(values[0]),float(values[1])])
        rids,back=read_csv(file);assert rids==ids;np.testing.assert_array_equal(back,pred)
        checks[name]={'file':str(file),'rows':185130,'CSV_sha256':sha(file),'IDs_exact':True,
          'finite_nonnegative':True,'CSV_roundtrip_exact':True,'no_extra_scaling':True,'public_score':None}
    analysis={'created_at':now(),'best_remains':sb,'target0051_reached':False,'attribution':attribution,
      'feedback35':fitted,'neural_probe':neural,'recommended':chosen,'checks':checks,
      'remaining_at_receipt':3,'receipt_checked_at':receipt['checked_at'],'automatic_submission':False}
    write(OUT/'analysis.json',analysis)
    BUNDLE.mkdir()
    for sub in ('analysis','sources','candidates'):(BUNDLE/sub).mkdir()
    for name in ('protocol.json','analysis.json','submission_registry.json','source.py'):
        shutil.copy2(OUT/name,BUNDLE/'analysis'/name)
    shutil.copy2(publication['receipt'],BUNDLE/'analysis/official_receipt.json')
    shutil.copy2(best['CSV_path'],BUNDLE/'sources/LB3_public0064.csv')
    shutil.copy2(mfile,BUNDLE/'sources/LB4_public0066.csv');shutil.copy2(cfile,BUNDLE/'sources/LB5_public0065.csv')
    shutil.copytree(model,BUNDLE/'sources/DHT1_frozen')
    shutil.copy2(ROOT/'work/prepare_lb5_column_control.py',BUNDLE/'analysis/prepare_lb5_column_control.py')
    shutil.copy2(OUT/names[chosen],BUNDLE/'candidates'/names[chosen])
    destination=DEST_DIR/names[chosen]
    lines=['# 0.065对照结果：停止当前树模型比例微调，检验DHT1','',f'记录：{now()}','',
      '**LB5官方成绩0.065，当前最佳仍是LB3的0.064。** 今天核实时还剩3次提交。低于0.051的目标尚未达到。','',
      '| 已提交版本 | 改动 | 公开MSE |','|---|---|---:|',
      '| LB3 | 当前最佳基准 | 0.064 |','| LB5 | 只给AGB加入25%新树模型 | 0.065 |',
      '| LB4 | 树高和AGB都加入25%新树模型 | 0.066 |','',
      '这三份文件的对应列已经逐值核对。AGB单独变化没有改善；在同一AGB结果上再改变树高，也没有改善。因此，这次整体退步没有隐藏某个目标的明显改善。由三次分数反推，只改树高的成绩中心值约0.065，但它不是官方实测成绩，三位小数会影响具体差值。无需再花一次提交复制这个树高对照。','',
      '**本轮停止微调这一套新树模型的相近正权重。** 模型仍保留作对照，不能据此否定所有树模型。','',
      f'纳入第35份真实反馈后，固定约束下的旧预测融合裁负前估值为{estimate:.6f}，比0.064约低{sb-estimate:.6f}。这个数值仍不是新公榜成绩，也没有显示出足以突破到0.051的依据。','',
      '**下一次检验已训练的DHT1。** 它利用全部15个林龄的初态和40年环境信息，直接预测目标年份。此前已完成全量年度训练和第40年微调，覆盖52,814个训练地点；本次没有重训。其未来预测此前未单独获得公榜评分。','',
      f'候选比例：{1-alpha:.1%}当前0.064文件，加{alpha:.1%}DHT1预测。新模型与基准的差异比新树模型更大，因此固定使用较小比例。若假设该方向与当前误差无关，全测试距离对应的纯二次项约为{alpha**2*distance:.6f}；这不是实际损失上限，也不是预报成绩。','',
      '这个候选用于判断另一类预测能否纠正当前模型的误差。它尚未评分，不承诺本次达到0.051。若得到改善，再利用真实反馈决定权重；若没有改善，不把小数点上的估算当作收益。','',
      '**文件检查通过。** 185,130行，ID顺序一致；数值有限且非负；两个来源都已经按比赛尺度处理，没有再次归一化；CSV重读逐值一致。没有额外裁负、上传或正式提交。','',
      f'建议提交文件：{destination}',f'SHA256：{checks[chosen]["CSV_sha256"]}',f'封存：{RELEASE}','',
      f'官方额度查询时间：{receipt["checked_at"]}。0.064最佳版本保留，提交仍由用户手动完成。','']
    (BUNDLE/'诊断与下一次检验.md').write_text('\n'.join(lines),encoding='utf-8')
    delivery={'candidate':str(destination),'CSV_sha256':checks[chosen]['CSV_sha256'],
      'archive':str(RELEASE),'report':str(REPORT),'experiment_kind':chosen,'rows':185130,
      'IDs_exact':True,'finite_nonnegative':True,'CSV_roundtrip_exact':True,'current_public_best':.064,
      'actual_score':None,'public_score':None,'new_training':False,'automatic_submission':False,
      'not_submitted':True,'parent_best_reference':57871428,'target0051_reached':False,
      'weights':{'LB3':1-alpha,'DHT1':alpha} if chosen=='DHT1' else None,'remaining_at_receipt':3}
    write(BUNDLE/'delivery.json',delivery)
    write(BUNDLE/'lineage.json',{'best_pointer_sha256':sha(BEST),'best':best,'LB5_publication':publication,
      'all35_actual_score_registry':str(OUT/'submission_registry.json'),'unscored_neural_not_added_to_scored_matrix':True})
    shutil.copy2(__file__,BUNDLE/'publication_source.py')
    write(BUNDLE/'manifest.json',{'files':{p.relative_to(BUNDLE).as_posix():sha(p) for p in BUNDLE.rglob('*') if p.is_file()}})
    assert BEST.read_bytes()==before
    print(json.dumps({'prepared':True,**delivery,'attribution':attribution,'feedback35':{k:v for k,v in fitted.items() if k!='weights35'},
                      'neural':neural},ensure_ascii=True,indent=2))

def publish():
    for rel,digest in read(BUNDLE/'manifest.json')['files'].items():assert sha(BUNDLE/rel)==digest
    before=sha(BEST);assert before==read(BUNDLE/'lineage.json')['best_pointer_sha256']
    delivery=read(BUNDLE/'delivery.json');destination=Path(delivery['candidate'])
    assert not RELEASE.exists();shutil.copytree(BUNDLE,RELEASE)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():assert sha(destination)==delivery['CSV_sha256']
    else:shutil.copy2(BUNDLE/'candidates'/destination.name,destination)
    shutil.copy2(BUNDLE/'诊断与下一次检验.md',REPORT)
    for rel,digest in read(RELEASE/'manifest.json')['files'].items():assert sha(RELEASE/rel)==digest
    write(ROOT/'outputs/LB6_delivery.json',delivery)
    p=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(p)
    state.update(updated_at=now(),training_active=False,active_training=None,confirmed_best_public_score=.064,
      next_manual_submission=str(destination),next_submission_unscored=True,next_submission_waits_for_allowance=False,
      LB5_actual_public_score=.065,LB6_archive=str(RELEASE),LB6_report=str(REPORT),LB6_actual_score=None,
      latest_feedback_registry=str(OUT/'submission_registry.json'))
    write(p,state);assert sha(BEST)==before
    print(json.dumps({'published':True,**delivery},ensure_ascii=True,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    publish() if args.publish else prepare()
