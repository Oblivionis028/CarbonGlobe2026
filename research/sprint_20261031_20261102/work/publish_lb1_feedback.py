"""Independently verify and freeze the fixed primary public-feedback blend."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
ROOT=CHAT/'outputs/LB_feedback_20261101'
SOLVER=ROOT/'solver_20261101_125048'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
registry=read(ROOT/'submission_registry.json');r=read(SOLVER/'results.json')
assert r['protocol']['predeclared_primary']=='convex_ridge_0.01'
assert sha(ROOT/'submission_registry.json')==r['protocol']['registry_sha256']
assert sha(registry['prediction_matrix'])==registry['prediction_matrix_sha256']
for rel,digest in read(SOLVER/'manifest.json')['files'].items():assert sha(SOLVER/rel)==digest,rel
solution=r['solutions']['convex_ridge_0.01'];w=np.array(solution['weights'],dtype='float64')
assert len(w)==30 and np.min(w)>=0 and abs(w.sum()-1)<1e-12
entries=sorted(registry['entries'],key=lambda e:e['matrix_index'])
P=np.load(registry['prediction_matrix'],mmap_mode='r',allow_pickle=False)
assert P.shape==(30,370260) and not P.flags.writeable
active=np.flatnonzero(w>0);assert len(active)==3
reconstructed=np.zeros(P.shape[1],dtype='float64')
sources=[]
for i in active:
    e=entries[i];assert sha(e['local_file'])==e['CSV_sha256']
    assert hashlib.sha256(np.asarray(P[i]).tobytes()).hexdigest()==e['prediction_values_sha256']
    reconstructed+=w[i]*P[i]
    sources.append({'reference':e['reference'],'filename':e['filename'],'local_file':e['local_file'],
                    'weight':float(w[i]),'CSV_sha256':e['CSV_sha256']})
pred=np.load(solution['workspace_prediction_file'],mmap_mode='r',allow_pickle=False)
assert pred.shape==(185130,2) and np.isfinite(pred).all() and not (pred<0).any()
np.testing.assert_allclose(reconstructed,pred.reshape(-1),rtol=0,atol=2e-15)
# Independent pair-distance expression, rather than reusing the anchor formula.
s=np.array([e['public_score'] for e in entries])
pair_correction=sum(w[i]*w[j]*np.mean((np.asarray(P[i])-P[j])**2) for i in active for j in active)/2
proxy=float(w@s-pair_correction)
assert abs(proxy-solution['proxy_MSE_estimate_beta1'])<1e-12
G=np.load(SOLVER/'anchor_Gram_allrows.npy',allow_pickle=False)
q=s-s[registry['baseline_matrix_index']]-np.diag(G)
eye=np.zeros(30);eye[registry['baseline_matrix_index']]=1
alpha=np.linalg.eigvalsh(G)[-1]*.01
gradient=2*G@w+q+2*alpha*(w-eye)
lagrange=gradient[active].mean()
assert np.max(np.abs(gradient[active]-lagrange))<1e-7
assert np.min(gradient[w==0]-lagrange)>-1e-7
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';best_before=bestpath.read_bytes()
now=datetime.now(timezone(timedelta(hours=8)))
name='CarbonGlobe_LB1_publicFeedback30_convex_nonnegative.csv'
candidate=ROOT/name
sample=PROJECT/'data/competition/public/sample_submission.csv'
with sample.open(encoding='utf-8-sig',newline='') as f:ids=[row['id'] for row in csv.DictReader(f)]
assert len(ids)==185130
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==registry['id_order_sha256']
with candidate.open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f);writer.writerow(['id','height','agb'])
    for identifier,values in zip(ids,pred):writer.writerow([identifier,float(values[0]),float(values[1])])
with candidate.open(encoding='utf-8',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb']
    back=np.empty((185130,2));count=0
    for count,row in enumerate(reader,1):
        assert row['id']==ids[count-1];back[count-1]=float(row['height']),float(row['agb'])
    assert count==185130
np.testing.assert_array_equal(back,pred)
release=PROJECT/'artifacts/releases'/('LB1_public_feedback30_'+now.strftime('%Y%m%d_%H%M%S'))
release.mkdir(parents=True,exist_ok=False);shutil.copytree(SOLVER,release/'solver')
shutil.copytree(ROOT/'notebook_source',release/'notebook_reference')
for name0 in ('submission_registry.json','official_scores_receipt.json','official_mixture_checks.json','official_mixture_checks.md','notebook_receipt.json','scaled_predictions.npy'):
    shutil.copy2(ROOT/name0,release/name0)
shutil.copy2(__file__,release/'publication_source.py')
(release/'input_CSVs').mkdir();(release/'candidates').mkdir()
for e in sources:shutil.copy2(e['local_file'],release/'input_CSVs'/e['filename'])
shutil.copy2(candidate,release/'candidates'/candidate.name)
dest=PROJECT/'artifacts/submissions/20261101_LB1'/candidate.name;dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists():assert sha(dest)==sha(candidate)
else:shutil.copy2(candidate,dest)
report=PROJECT/'docs/LB_feedback_2026-11-01.md'
lines=['# 从训练优先转向公榜反馈融合：LB1探索提交','', '记录：'+now.isoformat(timespec='seconds'),'','## 本次调整','',
    '此前过于依赖历史空间验证筛选未来候选，对已有公榜反馈的利用不足。本轮按Lucas笔记第6节，将30次真实评分与对应预测整理成台账，计算非负融合；没有新增训练。', '',
    '参考：https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060/notebook#6.-Finding-3:-the-leaderboard-is-a-measuring-device','',
    '已重新通过Kaggle API取得当前Notebook，SHA为33cb20c33be655d4b6645668041ed63778859c99f2ac281ee3ac07556d8ae3bd；只阅读，没有执行外部Notebook。', '',
    '## 实际核对','',
    '30份已完成评分全部找到本地同名文件，无缺失或内容冲突。逐份核对185,130行、370,260个提交数值与样例ID顺序；直接使用CSV中的已缩放值，不再次归一化。文件名及本地封存能对应官方记录，没有声称已下载核验服务端原文件字节。', '',
    '6组已评分的50/50融合在全部数值上精确成立。用全测试预测差异推算其融合分数，最大偏差0.0006784，在三份分数分别四舍五入至0.001所合成的±0.001范围内。它支持继续探索，不能证明新组合或私榜结果。', '',
    '## 固定主方案','',
    '使用预先指定的中等正则强度0.01，权重非负、总和为1；没有选择代理估计最激进的版本。','',
    '| 已评分成员 | 权重 | 原公开分数 |','|---|---:|---:|']
for e in sources:
    score=next(x['public_score'] for x in entries if x['reference']==e['reference'])
    lines.append(f"| {e['filename']} | {e['weight']:.8%} | {score:.3f} |")
lines+=['',f'全测试矩阵代理估计约{proxy:.6f}，当前最好公开分数为0.084。**新文件尚未评分，不能登记为0.071或宣称提分。**','',
    '公开评分只针对未知的部分测试行，而计算预测差异用了全部测试行，因此这是近似估计。三位小数舍入、未见的新交叉方向、私榜差异都可能影响结果。优化使用了已有公榜反馈，不是独立验证。', '',
    '独立重算了三成员组合、另一种等价的二次公式、优化约束和CSV重读；全部通过。没有裁负、35米限幅或二次缩放，也没有自动提交。', '',
    '## 剩余三次提交怎样使用','',
    '1. 先手动提交LB1，检验现有公榜反馈能否指导新组合。','2. 根据实际分数更新台账，决定下一次是否测量新年度模型的互补方向或修正融合；不在结果出来前填满全部次数。',
    '3. 留最后一次给更新后的候选。若LB1不符合代理估计，先检查近似和稳定性，不继续按预测分数盲目外推。', '',
    '尚未评分的新模型不能直接参与这30份反馈的拟合。JST40只另行生成推理向量，用于判断是否提供新方向；未训练、不单独提交，也没有将隐藏标签用于计算。', '',
    '提交文件：'+str(dest),'SHA256：'+sha(dest),'封存：'+str(release),'',
    '当前0.084模型与Kaggle最终选择保持原状。原始数据没有修改或上传。','']
report.write_text('\n'.join(lines),encoding='utf-8');shutil.copy2(report,release/'LB1探索说明.md')
receipt={'published_at':now.isoformat(timespec='seconds'),'candidate':str(dest),'CSV_sha256':sha(dest),
    'archive':str(release),'report':str(report),'sources':sources,'proxy_score_estimate':proxy,
    'official_score':None,'allrows_Gram_is_proxy':True,'sample_order_exact':True,'CSV_roundtrip_exact':True,
    'no_new_training':True,'automatic_submission':False,'best_pointer_unchanged':True}
write(release/'publication.json',receipt)
write(release/'manifest.json',{'contains_raw_training_or_test_data':False,
    'files':{p.relative_to(release).as_posix():sha(p) for p in release.rglob('*') if p.is_file()}})
for rel,digest in read(release/'manifest.json')['files'].items():assert sha(release/rel)==digest
assert best_before==bestpath.read_bytes()
write(ROOT/'LB1_delivery.json',receipt)
p=CHAT/'outputs/24小时冲刺_当前任务.json';state=read(p)
state.update(active_training=None,training_active=False,LB1_candidate=str(dest),LB1_archive=str(release),
    LB1_report=str(report),LB1_proxy_estimate=proxy,LB1_actual_public_score=None,
    next_manual_submission=str(dest),next_submission_unscored=True,submission_strategy='public-feedback regularized blending; first one controlled measurement')
write(p,state)
print(json.dumps(receipt,ensure_ascii=True))
