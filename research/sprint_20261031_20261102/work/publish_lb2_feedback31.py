"""Validate and publish one bounded feedback correction. No training/submission."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
ANALYSIS=CHAT/'outputs/LB_feedback31_20261101'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
now=datetime.now(timezone(timedelta(hours=8)))
stage=CHAT/'outputs'/('LB2_publication_'+now.strftime('%Y%m%d_%H%M%S'));stage.mkdir(exist_ok=False)
for rel,digest in read(ANALYSIS/'manifest.json')['files'].items():assert sha(ANALYSIS/rel)==digest,rel
r=read(ANALYSIS/'analysis.json');registry=read(ANALYSIS/'submission_registry.json')
assert sha(ANALYSIS/'submission_registry.json')==r['registry_sha256']
P=np.load(registry['prediction_matrix'],mmap_mode='r',allow_pickle=False)
assert P.shape==(31,370260) and sha(registry['prediction_matrix'])==registry['prediction_matrix_sha256']
w=np.asarray(r['weights31'],dtype='float64')
assert abs(w.sum()-1)<1e-12 and np.abs(w).sum()<=1.500000000001
bestpath=CHAT/'outputs/CarbonGlobe_当前最佳公开模型.json';before=bestpath.read_bytes();best=read(bestpath)
assert best['public_score']==.071 and best['official_submission_reference']==57860811
assert sha(best['CSV_path'])==best['CSV_sha256']
assert registry['entries'][30]['reference']==57860811
raw=w@P;expected=np.maximum(raw,0.).reshape(-1,2)
stored=np.load(ANALYSIS/'LB2_nonnegative_scaled.npy',mmap_mode='r',allow_pickle=False)
np.testing.assert_allclose(expected,stored,rtol=0,atol=2e-15)
assert stored.shape==(185130,2) and np.isfinite(stored).all() and not (stored<0).any()
D=np.asarray(P)-P[30];G=D@D.T/P.shape[1]
s=np.array([e['public_score'] for e in registry['entries']])
pair=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
independent_proxy=float(w@s-.5*(w@pair@w))
assert abs(independent_proxy-r['proxy_MSE_unclipped'])<1e-12
name='CarbonGlobe_LB2_publicFeedback31_bounded_nonnegative.csv'
file=stage/name
sample=PROJECT/'data/competition/public/sample_submission.csv'
with sample.open(encoding='utf-8-sig',newline='') as f:ids=[row['id'] for row in csv.DictReader(f)]
assert len(ids)==185130 and len(set(ids))==len(ids)
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==registry['id_order_sha256']
with file.open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f);writer.writerow(['id','height','agb'])
    for identifier,value in zip(ids,stored):writer.writerow([identifier,float(value[0]),float(value[1])])
with file.open(encoding='utf-8',newline='') as f:
    reader=csv.DictReader(f);assert reader.fieldnames==['id','height','agb']
    back=np.empty_like(stored);count=0
    for count,row in enumerate(reader,1):
        assert row['id']==ids[count-1];back[count-1]=float(row['height']),float(row['agb'])
    assert count==185130
np.testing.assert_array_equal(back,stored)
release=PROJECT/'artifacts/releases'/('LB2_feedback31_'+now.strftime('%Y%m%d_%H%M%S'))
dest=PROJECT/'artifacts/submissions/20261101_LB2'/name
report=PROJECT/'docs/LB2_feedback31_2026-11-01.md'
lines=['# LB2：加入0.071真实反馈后的下一次校正','', '记录：'+now.isoformat(timespec='seconds'),'','## 已有成绩','',
    'LB1官方成绩0.071，提交编号57860811，相对此前0.084下降15.48%。新最佳版本已经保存；本次不会用未评分的LB2替换它。', '',
    '## 本次只检验一个问题','',
    '在已成功的融合基础上，有限制地允许旧预测互相抵消，能否继续减少共同误差？输入是31份已经得到公开评分的预测，没有重新训练，也没有直接使用尚未评分的JST40。', '',
    '矩阵中保留LB1的完整精度数值和实际0.071评分；全部CSV字段已按比赛尺度处理，不再缩放。为避免大正负权重互相抵消，先固定中等正则，再向LB1收缩，限制权重绝对值之和不超过1.5；未按最低代理分数挑选最激进版本。', '',
    '## 代理估计与实际文件','',
    f"裁负前的全测试矩阵代理MSE约{r['proxy_MSE_unclipped']:.6f}，相比0.071约降低{.071-r['proxy_MSE_unclipped']:.6f}。", '',
    '这不是已取得的成绩。真实公开子集未知；评分舍入和新的校正方向可能影响估计。最终对树高、AGB做非负投影，改变了原二次式对应的向量，所以不填写裁负后精确预测分数。', '',
    '树高和AGB真值非负时，裁去负预测不会增加真实平方误差；这一性质不能消除全测试矩阵代理与公开子集不同造成的不确定性。没有设置35米上限，没有裁剪初态或改动环境输入。', '',
    '本次限制后的权重绝对值之和为'+f"{r['weight_L1_31']:.6f}"+'；裁负前约'+f"{r['negative_fraction']:.2%}"+'的值低于零，均已处理。最终185,130行、ID顺序、有限非负、CSV重读与数组逐值一致均通过。', '',
    '## 今天剩余两次如何用','',
    '先手动提交这一份，拿到分数后再决定最后一次。最后一次可结合LB1和LB2真实反馈重算；不会预先把两个名额都填上，也不会为了略动同一比例重复提交。', '',
    '若本次没有改善，当前0.071仍然保留；新的评分仍用于判断这个校正方向是否有价值。相同三位小数不能解释为更细精度完全相同。', '',
    '文件：'+str(dest),'SHA256：'+sha(file),'封存：'+str(release),'',
    '尚未评分。没有自动上传、正式提交、改变Kaggle最终选择或修改原始数据。','']
(stage/'LB2说明.md').write_text('\n'.join(lines),encoding='utf-8')
checks={'checked_at':now.isoformat(timespec='seconds'),'candidate':str(dest),'CSV_sha256':sha(file),
    'rows':185130,'sample_IDs_exact':True,'finite_nonnegative':True,'CSV_NPY_roundtrip_exact':True,
    'scaled_once_no_new_division':True,'independent_pair_distance_formula_checked':True,
    'weight_L1_31':float(abs(w).sum()),'unclipped_proxy_estimate':independent_proxy,'actual_score':None,
    'clipped_score_estimate':None,'new_training':False,'automatic_submission':False,'current_public_best':.071,
    'archive':str(release),'report':str(report),'best_pointer_unchanged':True}
write(stage/'checks.json',checks);shutil.copy2(__file__,stage/'publication_source.py')
# Everything needed for review and all numerical checks above finish before project writes.
release.mkdir(parents=True,exist_ok=False);shutil.copytree(ANALYSIS,release/'analysis')
shutil.copytree(stage,release/'publication')
dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists():assert sha(dest)==sha(file)
else:shutil.copy2(file,dest)
shutil.copy2(stage/'LB2说明.md',report)
write(release/'manifest.json',{'contains_raw_training_or_test_data':False,
    'files':{p.relative_to(release).as_posix():sha(p) for p in release.rglob('*') if p.is_file()}})
for rel,digest in read(release/'manifest.json')['files'].items():assert sha(release/rel)==digest
assert before==bestpath.read_bytes()
write(ANALYSIS.parent/'LB2_delivery.json',checks)
p=CHAT/'outputs/24小时冲刺_当前任务.json';status=read(p)
status.update(LB2_candidate=str(dest),LB2_archive=str(release),LB2_report=str(report),
    LB2_proxy_unclipped=independent_proxy,LB2_actual_score=None,next_manual_submission=str(dest),
    next_submission_unscored=True,training_active=False,active_training=None)
write(p,status)
print(json.dumps(checks,ensure_ascii=True))
