"""One-column diagnostic after the officially scored LB4=0.066.

Default prepares and verifies in the workspace. --publish adds project files.
Uses actual scored CSV columns; no training, network, upload, or data repair.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,csv,hashlib,json,shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
OUT=ROOT/'outputs/LB5_column_control_20261102'
BUNDLE=OUT/'publication'
BEST=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'
PUBLICATION=ROOT/'outputs/LB4_公开成绩_20261102/confirmed_publication.json'
OLD=ROOT/'outputs/LB4_after0064_20261101'
NAME='CarbonGlobe_LB5_XGB25_AGBonly_keep0064height_nonnegative.csv'
RELEASE=PROJECT/'artifacts/releases/LB5_AGB_column_control_prepared_20261102'
DEST=PROJECT/'artifacts/submissions/20261102_LB5'/NAME
REPORT=PROJECT/'docs/LB4_0066_diagnosis_LB5_2026-11-02.md'

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def numeric_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read_csv(p):
    identifiers=[];values=np.empty((185130,2),dtype='float64')
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb']
        for i,row in enumerate(reader):
            assert i<185130;identifiers.append(row['id']);values[i]=float(row['height']),float(row['agb'])
        assert i+1==185130
    assert len(set(identifiers))==185130 and np.isfinite(values).all() and not (values<0).any()
    return identifiers,values

def prepare():
    OUT.mkdir(exist_ok=False);before=BEST.read_bytes();best=read(BEST)
    publication=read(PUBLICATION);receipt=read(publication['receipt'])
    assert publication['confirmed'] and publication['reference']==57893976 and publication['score']==.066
    assert best['official_submission_reference']==57871428 and best['public_score']==.064
    observed={x['reference']:x for x in receipt['submissions']}
    sb=float(observed[57871428]['public_score']);sm=float(observed[57893976]['public_score'])
    assert sb==.064 and sm==.066 and receipt['allowance']['num_allowed_now']==4
    archive=Path(publication['archive'])
    B_file=archive/'model/sources/LB3_public0064.csv'
    M_file=archive/'candidates'/observed[57893976]['filename']
    N_file=archive/'model/sources/XGB174_frozen/future_scaled.npy'
    assert sha(B_file)==best['CSV_sha256']
    assert sha(M_file)==read(ROOT/'outputs/LB4_delivery.json')['CSV_sha256']
    ids,B=read_csv(B_file);mids,M=read_csv(M_file);assert ids==mids
    with (PROJECT/'data/competition/public/sample_submission.csv').open(encoding='utf-8-sig',newline='') as f:
        assert ids==[r['id'] for r in csv.DictReader(f)]
    N=np.load(N_file,mmap_mode='r',allow_pickle=False)
    assert N.shape==B.shape and not N.flags.writeable
    np.testing.assert_array_equal(M,.75*B+.25*N)
    protocol={'registered_at':now(),'baseline_official_reference':57871428,'baseline_score':sb,
              'whole_model_probe_official_reference':57893976,'whole_model_probe_score':sm,
              'new_candidate':'height exactly LB3 actual CSV; AGB exactly LB4 actual CSV',
              'purpose':'separate height and AGB effects with one additional scored submission',
              'MSE_additivity':'S(height_only)=S(LB3)+S(LB4)-S(AGB_only), using unrounded scores and same public subset',
              'no_Gram_assumption_needed_for_column_attribution':True,
              'three_decimal_scores_are_rounded_observations':True,
              'no_private_score_or0051_guarantee':True,'new_training':False,'automatic_submission':False}
    write(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'source.py')
    # Conditional scalar-direction diagnostics.  The all-row distance is not
    # the hidden public distance.  These are explicitly not independent scores.
    alpha=.25;q=float(np.mean((N-B)**2));g=(sm-sb-alpha*alpha*q)/(2*alpha)
    eps_b=eps_m=.0005;g_halfwidth=(eps_b+eps_m)/(2*alpha)
    q_per_variable=np.mean((N-B)**2,axis=0)
    diagnostic={'observed_relative_MSE_change':sm/sb-1.,'allrow_squared_distance':q,
        'per_variable_squared_distance':q_per_variable.tolist(),
        'nominal_error_dot_using_allrow_proxy':g,'nominal_alpha_star_using_allrow_proxy':-g/q,
        'conditional_nearest_rounding_error_dot_interval':[g-g_halfwidth,g+g_halfwidth],
        'conditional_nearest_rounding_max_gain_for_positive_alpha':max(0.,-(g-g_halfwidth))**2/q,
        'unscored_pure_XGB_MSE_inferred_under_same_measure_proxy':sb+2*g+q,
        'unscored_pure_XGB_value_is_not_an_official_score':True,
        'unknown_public_subset_adds_uncertainty_beyond_rounding':True,
        'conclusion':'the observed25pct whole-model blend worsened; do not assume either individual variable worsened'}
    # Preserve all34 actual scored vectors, including the actual blended CSV.
    registry=read(OLD/'submission_registry.json')
    assert sha(registry['prediction_matrix'])==registry['prediction_matrix_sha256']
    previous=np.load(registry['prediction_matrix'],mmap_mode='r',allow_pickle=False)
    assert previous.shape==(33,370260)
    matrix=np.vstack([previous,M.reshape(1,-1)])
    np.save(OUT/'scaled_predictions.npy',matrix,allow_pickle=False)
    entry={'matrix_index':33,'filename':M_file.name,'reference':57893976,'public_score':sm,
        'public_score_string':observed[57893976]['public_score'],'status':observed[57893976]['status'],
        'local_file':str(M_file),'CSV_sha256':sha(M_file),'prediction_values_sha256':numeric_sha(M.reshape(-1)),
        'rows':185130,'columns':2,'CSV_values_used_directly_no_second_normalization':True}
    registry={**registry,'created_at':now(),'entries':registry['entries']+[entry],
        'prediction_matrix':str(OUT/'scaled_predictions.npy'),'prediction_matrix_sha256':sha(OUT/'scaled_predictions.npy'),
        'matrix_shape':list(matrix.shape),'num_allowed_now':4,'parent_registry_sha256':sha(OLD/'submission_registry.json')}
    write(OUT/'submission_registry.json',registry)
    # Copy columns, rather than recomputing them from model weights.  This
    # makes the scored-column comparison exactly identifiable.
    C=B.copy();C[:,1]=M[:,1]
    assert numeric_sha(C[:,0])==numeric_sha(B[:,0]) and numeric_sha(C[:,1])==numeric_sha(M[:,1])
    file=OUT/NAME
    with file.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['id','height','agb'])
        for rid,p in zip(ids,C,strict=True):writer.writerow([rid,float(p[0]),float(p[1])])
    rids,back=read_csv(file);assert rids==ids;np.testing.assert_array_equal(back,C)
    analysis={'created_at':now(),'official_best_still':.064,'LB4_actual':.066,'LB4_is_new_best':False,
        'actual_LB4_exact75_25_formula_verified':True,'CSV_ID_format_scaling_policy_checked':True,
        'diagnostic':diagnostic,'remaining_submissions_at_receipt':4,'receipt_checked_at':receipt['checked_at'],
        'candidate':str(DEST),'CSV_sha256':sha(file),'rows':185130,
        'height_numeric_hash_equals_LB3':True,'AGB_numeric_hash_equals_LB4':True,
        'finite_nonnegative':True,'CSV_roundtrip_exact':True,'no_new_scaling_or_clipping':True,
        'new_candidate_score':None,'target0051_reached':False,'automatic_submission':False,
        'exact_column_attribution_formula':'future_H_only_score = .064 + .066 - measured_AGB_only_score',
        'formula_requires_unrounded_scores_for_exact_value':True,
        'conditional_three_score_rounding_halfwidth':.0015}
    write(OUT/'analysis.json',analysis)
    BUNDLE.mkdir()
    for sub in ('sources','candidates','analysis'):(BUNDLE/sub).mkdir()
    for filename in ('protocol.json','analysis.json','submission_registry.json','source.py'):
        shutil.copy2(OUT/filename,BUNDLE/'analysis'/filename)
    shutil.copy2(B_file,BUNDLE/'sources/LB3_public0064.csv')
    shutil.copy2(M_file,BUNDLE/'sources/LB4_public0066.csv')
    shutil.copy2(publication['receipt'],BUNDLE/'analysis/official_receipt.json')
    shutil.copy2(file,BUNDLE/'candidates'/NAME)
    lines=['# LB4为0.066：保留0.064，并检查两个预测目标','',f'记录时间：{now()}','',
      '**官方确认LB4为0.066，编号57893976。当前最佳仍是LB3的0.064。** 相比最佳，本次公开MSE增加约3.13%。这次没有达到低于0.051的目标。','',
      '核对已提交文件，预测数值确实是75%旧最佳加25%新GPU树模型；ID、列顺序与预定缩放一致。没有发现融合文件生成错误。这个核对不等于已经排除了训练数据含义或未来预测方面的问题。','',
      '**现在能得出的结论有限。** 新树模型整体占25%时，没有改善公开成绩。但评分平均了树高和AGB；一部分改善、另一部分恶化，也可能得到0.066。因此不能直接宣称新模型的两个分支都没有价值。','',
      '用全测试预测之间的距离作近似，当前反馈不支持继续增加整个新模型的比例。评分只显示三位小数，下一步也没有充分依据反复尝试几个很接近的整体比例。近似计算和舍入敏感性已保存在analysis.json，没有把反推值登记成新模型的真实成绩。','',
      '**下一次只做一个可以区分原因的对照。** 树高整列直接保留0.064文件的数值；AGB整列直接使用这次0.066文件的数值，也就是只给AGB加入25%新树模型。两列都从实际提交过的CSV复制，不重新缩放，也不额外裁剪。','',
      '这一份的成绩能够区分两个目标的影响：它与0.064的差异来自AGB；它与0.066的差异来自树高。无需再提交一份只改树高的文件。三位小数仍会使很小的差异难以判断。','',
      '若AGB对照明显改善，就保留旧树高，进一步计算AGB适合的权重；若不改善，就减少这条树模型路线的优先级，并用剩余名额检验其他已训练预测。不会把这次整体退步说成成功。','',
      '**文件检查通过。** 共185,130行；ID顺序与样例完全一致；全部数值有限、非负；树高与LB3逐值相同；AGB与LB4逐值相同；CSV重读完全一致。没有重新训练或自动上传、提交。','',
      f'待提交文件：{DEST}',f'SHA256：{sha(file)}',f'封存：{RELEASE}','',
      f'官方查询时间：{receipt["checked_at"]}；当时今天剩余4次提交。当前0.064封存继续保留。','']
    (BUNDLE/'诊断与下一步.md').write_text('\n'.join(lines),encoding='utf-8')
    delivery={'candidate':str(DEST),'CSV_sha256':sha(file),'archive':str(RELEASE),'report':str(REPORT),
        'rows':185130,'IDs_exact':True,'finite_nonnegative':True,'CSV_roundtrip_exact':True,
        'current_public_best':.064,'actual_score':None,'public_score':None,'new_training':False,
        'automatic_submission':False,'not_submitted':True,'parent_best_reference':57871428,
        'parent_whole_probe_reference':57893976,'source_columns':{'height':'actual LB3','AGB':'actual LB4'},
        'remaining_submissions_at_receipt':4,'target0051_reached':False}
    write(BUNDLE/'delivery.json',delivery)
    write(BUNDLE/'lineage.json',{'best_pointer_sha256':sha(BEST),'best':best,'LB4_publication':publication,
        'all34_scored_registry':str(OUT/'submission_registry.json'),'unscored_pure_XGB_not_in_scored_matrix':True})
    shutil.copy2(__file__,BUNDLE/'publication_source.py')
    write(BUNDLE/'manifest.json',{'files':{p.relative_to(BUNDLE).as_posix():sha(p) for p in BUNDLE.rglob('*') if p.is_file()}})
    assert BEST.read_bytes()==before
    print(json.dumps({'prepared':True,**delivery,'diagnostic':diagnostic},ensure_ascii=True,indent=2))

def publish():
    for rel,digest in read(BUNDLE/'manifest.json')['files'].items():assert sha(BUNDLE/rel)==digest
    before=sha(BEST);assert before==read(BUNDLE/'lineage.json')['best_pointer_sha256']
    assert not RELEASE.exists();shutil.copytree(BUNDLE,RELEASE)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if DEST.exists():assert sha(DEST)==sha(BUNDLE/'candidates'/NAME)
    else:shutil.copy2(BUNDLE/'candidates'/NAME,DEST)
    shutil.copy2(BUNDLE/'诊断与下一步.md',REPORT)
    for rel,digest in read(RELEASE/'manifest.json')['files'].items():assert sha(RELEASE/rel)==digest
    delivery=read(BUNDLE/'delivery.json');write(ROOT/'outputs/LB5_delivery.json',delivery)
    p=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(p)
    state.update(updated_at=now(),training_active=False,active_training=None,confirmed_best_public_score=.064,
        next_manual_submission=str(DEST),next_submission_unscored=True,next_submission_waits_for_allowance=False,
        LB4_actual_public_score=.066,LB5_archive=str(RELEASE),LB5_report=str(REPORT),LB5_actual_score=None,
        latest_feedback_registry=str(OUT/'submission_registry.json'))
    write(p,state);assert sha(BEST)==before
    print(json.dumps({'published':True,**delivery},ensure_ascii=True,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    publish() if args.publish else prepare()
