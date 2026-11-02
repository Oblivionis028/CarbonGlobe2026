"""Prepare or append-only publish the post-LB6 evidence and failed offline fits."""
from pathlib import Path
import argparse,hashlib,json,shutil
from prepare_lb5_column_control import read,write,sha,now

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
REVIEW=ROOT/'outputs/LB6_evidence_review_20261102'
SLD=ROOT/'outputs/SLD1_full_20261102'
AGE=ROOT/'outputs/AGEref_full_review_20261102'
EPOCH=ROOT/'outputs/initial_epoch_alignment_20261102'
BUNDLE=REVIEW/'publication'
RELEASE=PROJECT/'artifacts/releases/LB6_evidence_and_SLD1_20261102'
REPORT=PROJECT/'docs/LB6_0068_evidence_review_2026-11-02.md'
BEST=ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'

def prepare():
    before=BEST.read_bytes();best=read(BEST);assert best['public_score']==.064
    for rel,digest in read(REVIEW/'manifest.json')['files'].items():assert sha(REVIEW/rel)==digest
    report=read(REVIEW/'analysis.json');local=read(SLD/'results.json');age=read(AGE/'analysis.json');epoch=read(EPOCH/'analysis.json')
    assert local['status']=='complete' and not local['candidate_gate']['passed'] and not local['CSV_generated']
    assert local['training_sites']==52814 and local['final_fit_years']==40 and local['all15ages']
    BUNDLE.mkdir(exist_ok=False)
    for folder in ('feedback36','SLD1','age_reference','initial_epoch','source'):(BUNDLE/folder).mkdir()
    for file in REVIEW.iterdir():
        if file.is_file():shutil.copy2(file,BUNDLE/'feedback36'/file.name)
    for name in ('source.py','protocol.json','engineering_checks.json','normalization.npz','results.json',
                 'global_coef_20.npy','global_coef_40.npy','local_coef_20.npy','local_coef_40.npy',
                 'train_temporal20_prediction.npy','val_temporal20_prediction.npy','holdout_temporal20_prediction.npy'):
        shutil.copy2(SLD/name,BUNDLE/'SLD1'/name)
    for file in AGE.iterdir():
        if file.is_file():shutil.copy2(file,BUNDLE/'age_reference'/file.name)
    shutil.copy2(EPOCH/'analysis.json',BUNDLE/'initial_epoch/analysis.json')
    for name in ('audit_after_lb6.py','site_local_dynamics.py','assess_age_reference.py',
                 'audit_initial_epoch_alignment.py','seal_lb6_evidence_review.py','prepare_lb5_column_control.py'):
        shutil.copy2(ROOT/'work'/name,BUNDLE/'source'/name)
    lines=['# LB6为0.068后的复核与离线实验','',f'记录：{now()}','',
      '**LB6官方成绩0.068，编号57895191。最佳继续保留LB3的0.064，今天查询时还剩2次提交。低于0.051的目标尚未实现。**','',
      '| 已提交实验 | 公开MSE | 结论 |','|---|---:|---|',
      '| LB3：当前最佳 | 0.064 | 保留 |','| LB4：加入25%新树模型 | 0.066 | 未改善 |',
      '| LB5：只替换AGB | 0.065 | 未改善 |','| LB6：加入15%DHT1 | 0.068 | 未改善 |','',
      '已按实际提交CSV逐值核对LB6等于85%基准加15%DHT1。没有发现本次融合比例、ID顺序或重复归一化错误。这不能证明全部训练假设都正确。新模型的预测与基准不同，但这次差异使误差增加；差异大小不能直接当作融合收益。','',
      '**36次真实反馈重算。** '+f'固定约束下，裁负前代理MSE约{report["feedback36"]["raw_proxy_MSE"]:.6f}，估计改善约{report["feedback36"]["raw_proxy_gain_vs_best"]:.6f}。'+
      f'固定全测试矩阵及评分舍入假设下的影响约±{report["feedback36"]["conditional_rounding_halfwidth"]:.6f}，还未包含公榜子集未知造成的差异。没有将这个估值登记为新成绩，也不将其作为优先提交依据。','',
      '还检查了整体树高缩放、AGB缩放、共同缩放和林龄方向。已有反馈只约束其中一部分误差，未识别部分仍大；不能可靠确定这些校正的正确方向。本轮没有凭此生成新的校准提交文件。','',
      '**新增离线实验：每个地点学习自己的年度变化。** 52,814个训练地点、15种林龄及全部40年均已纳入最终参数拟合；另外独立拟合只用前20年的参数，用第20年真实状态预测第40年。后20年标签没有参与这个时间后移检查的参数或归一化拟合。模型只使用树高和AGB状态及可核对的环境摘要，未使用其余5项初态的推测转换。','',
      '| 时间后移检查 | 逐地点模型 | 共享模型 | 保持当前状态 | 林龄参考 |',
      '|---|---:|---:|---:|---:|',
      f'| 52,814训练地点，前20年拟合、后20年检查 | {local["temporal_results"]["train"]["local_or_global"]["total_mse"]:.6f} | {local["temporal_results"]["train"]["global_only"]["total_mse"]:.6f} | {local["temporal_results"]["train"]["persistence"]["total_mse"]:.6f} | {local["temporal_results"]["train"]["age_reference"]["total_mse"]:.6f} |','',
      '逐地点模型明显未通过预先规定的检查，已停止向测试集推断；未生成这条路线的提交文件。完整40年参数及20年检查参数均保留。该结果只适用于这次正则化线性年度模型，不是对所有地点模型的否定。','',
      '**林龄参考单独核查。** 它把当前不同林龄的初态插值到未来林龄，没有训练，也不使用未来环境。它在第20年再预测后20年时较好，但从第0年预测40年时，历史验证MSE为'+f'{age["val"]["reference40"]["total_mse"]:.6f}，历史检查MSE为{age["holdout"]["reference40"]["total_mse"]:.6f}。'+
      '两个任务不能互相替代。没有把同一时刻的不同林龄森林，当作已经验证的同一森林未来轨迹，也没有建议直接提交这个参考。','',
      '**测试初态对应时刻核查。** 对5844个静态来源对应的训练地点，按地点分成2922个拟合和2922个检查，比较训练的全部41个时刻。没有找到接近精确的仿射对应；树高残差仍约3.67（存储尺度），AGB残差约0.96。不能据此认定测试初态等于某个历史年份，也没有应用新的林龄偏移或替换现有输入转换。','',
      '**当前决定。** 保留0.064最佳和剩余2次额度，本轮不再追加相近的模型融合提交。当前没有证据支持一份能达到0.051的新候选。后续重点应是能区分初态处理与未来响应误差的验证，而不是继续根据模型名称或参数规模推断排行榜表现；时间后移检验本身也不能等同真实未来40年。','',
      '本次已经完成的排查不构成对失败根因的最终确认。不能把当前瓶颈简单归为“注意力无效”“数据损坏”或“训练量不足”。','',
      f'封存：{RELEASE}',f'官方额度查询时间：{report["receipt_checked_at"]}。',
      '原始数据只读；没有上传、自动提交、改变Kaggle最终选择或修改当前最佳版本。','']
    (BUNDLE/'本轮复核.md').write_text('\n'.join(lines),encoding='utf-8')
    write(BUNDLE/'lineage.json',{'created_at':now(),'best':best,'best_pointer_sha256':sha(BEST),
       'tracked_actual_scores':36,'new_submission_file':None,'remaining_at_receipt':2,
       'SLD1_gate_passed':False,'SLD1_forecast_not_run':True,'target0051_reached':False,
       'matrix_in_archive':'feedback36/scaled_predictions.npy','contains_original_datasets':False})
    write(BUNDLE/'manifest.json',{'files':{p.relative_to(BUNDLE).as_posix():sha(p) for p in BUNDLE.rglob('*') if p.is_file() and p!=BUNDLE/'manifest.json'}})
    assert BEST.read_bytes()==before
    print(json.dumps({'prepared':True,'bundle':str(BUNDLE),'report':str(REPORT),'archive':str(RELEASE),
        'official_best':.064,'remaining':2,'new_submission_file':None,'SLD1_gate_passed':False},ensure_ascii=True))

def publish():
    for rel,digest in read(BUNDLE/'manifest.json')['files'].items():assert sha(BUNDLE/rel)==digest
    before=sha(BEST);assert before==read(BUNDLE/'lineage.json')['best_pointer_sha256']
    assert not RELEASE.exists();shutil.copytree(BUNDLE,RELEASE)
    shutil.copy2(BUNDLE/'本轮复核.md',REPORT)
    for rel,digest in read(RELEASE/'manifest.json')['files'].items():assert sha(RELEASE/rel)==digest
    pointer=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(pointer)
    state.update(updated_at=now(),confirmed_best_public_score=.064,training_active=False,active_training=None,
       next_manual_submission=None,next_submission_unscored=False,quota_remaining_at_receipt=2,
       score_priority_target_reached=False,latest_feedback_registry=str(REVIEW/'submission_registry.json'),
       LB6_actual_public_score=.068,LB6_evidence_report=str(REPORT),LB6_evidence_archive=str(RELEASE),
       SLD1_status='complete_failed_temporal_gate_no_futureCSV',reserve_remaining_submissions=True)
    write(pointer,state);assert sha(BEST)==before
    result={'published':True,'report':str(REPORT),'archive':str(RELEASE),'official_best':.064,
            'remaining_at_receipt':2,'new_submission_file':None,'new_training_active':False,'target0051_reached':False}
    write(REVIEW/'published.json',result);print(json.dumps(result,ensure_ascii=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    publish() if args.publish else prepare()
