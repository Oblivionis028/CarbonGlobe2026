"""Append-only publication of the reviewed next probe and an MD decision log."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
SOURCE=ROOT/'outputs/LB4_after0064_20261101'
BUNDLE=SOURCE/'publication'
RELEASE=PROJECT/'artifacts/releases/LB4_XGB25_prepared_after0064_20261101'
DEST=PROJECT/'artifacts/submissions/20261101_LB4'
REPORT=PROJECT/'docs/LB3_0064_next_step_2026-11-01.md'
NAME='CarbonGlobe_LB4_XGB174_probe25_with_LB3_nonnegative.csv'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare():
    for rel,digest in read(SOURCE/'manifest.json')['files'].items():assert sha(SOURCE/rel)==digest
    analysis=read(SOURCE/'analysis.json');assert analysis['recommended']=='XGB25'
    best=read(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')
    assert best['public_score']==.064 and best['official_submission_reference']==57871428
    BUNDLE.mkdir(exist_ok=False)
    for sub in ('analysis','sources','candidates'): (BUNDLE/sub).mkdir()
    for file in SOURCE.iterdir():
        if file.is_file() and file.name!='manifest.json':shutil.copy2(file,BUNDLE/'analysis'/file.name)
    shutil.copy2(SOURCE/NAME,BUNDLE/'candidates'/NAME)
    shutil.copy2(best['CSV_path'],BUNDLE/'sources/LB3_public0064.csv')
    model=Path(best['archive'])/'model/models/XGB174_full_20261101'
    assert model.is_dir()
    shutil.copytree(model,BUNDLE/'sources/XGB174_frozen')
    shutil.copy2(__file__,BUNDLE/'publication_source.py')
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    lines=['# 0.064确认后的下一步','',f'记录：{now}','',
      '**官方已确认LB3为0.064，编号57871428。已保存为新最佳，旧模型保留。**','',
      '相对0.068，公开MSE下降5.88%；相对0.084，累计下降23.81%。低于0.051的目标尚未达到，从0.064到0.051还需要减少约20.31%的误差。','',
      '**这次反馈改变了下一步选择。** 加入实际提交的LB3数值和0.064评分后，共有33份已评分预测。按原有的舍入误差约束重新计算，继续修改旧权重的裁负前代理MSE只有0.063838，估算改善约0.000162，比排行榜显示的一格0.001还小。没有把它当作值得优先提交的突破。','',
      '**下一次优先检验新树模型。** 候选固定为75%当前0.064文件，加25%新训练的GPU树模型。树高模型使用174项特征，AGB模型使用89项，均覆盖52,814个训练地点和15种林龄，并使用完整40年的环境摘要。新模型此前没有取得公榜评分。','',
      '新树模型与NC1的固定15%融合，在两组历史检验中分别改善约2.46%和1.39%。这支持保留它作为候选；对照是NC1，并非当前0.064融合，因此不能直接推出它会提高现在的公榜成绩。','',
      '选择25%是为了让新方向的作用足够明显，同时保留当前最佳的大部分预测。若假设新方向与当前误差完全无关，按全测试预测计算的纯二次项约为0.001771；这只是条件计算，不是实际损失上限。真实相关性尚未知，不填写这个候选的预测公榜成绩，也不保证一次达到0.051。','',
      '两个来源本来均非负，因此本次75/25融合不再裁负，也不二次归一化。这样拿到真实分数后，可以更清楚地判断新方向是否有用。','',
      '**文件已检查。** 185,130行，三列id,height,agb；ID与样例顺序一致；数值有限、非负；输出尺度正确；CSV重读逐值一致。','',
      f'待提交文件：{DEST/NAME}',f'SHA256：{analysis["checks"]["XGB25"]["CSV_sha256"]}',
      f'封存：{RELEASE}','',
      '**今天的5次额度已用完。** 当前先完成准备，额度恢复后由用户手动提交。没有自动上传、提交或改变Kaggle最终选择。','',
      '拿到新分数后：若改善，保留新最佳并估计新模型的合适比例；若持平，先判断是否被三位小数舍入掩盖；若明显变差，保留0.064，用反馈确定这个方向应减小还是放弃。所有后续拟合仍受公榜地点未知和评分舍入的限制。','']
    (BUNDLE/'下一步说明.md').write_text('\n'.join(lines),encoding='utf-8')
    delivery={**analysis['checks']['XGB25'],'candidate':str(DEST/NAME),'archive':str(RELEASE),'report':str(REPORT),
              'current_public_best':.064,'actual_score':None,'public_score':None,'quota_remaining_at_receipt':0,
              'target0051_reached':False,'automatic_submission':False,'not_submitted':True,
              'prepared_at':now,'parent_best_reference':57871428,'weights':{'LB3':.75,'XGB174':.25}}
    write(BUNDLE/'delivery.json',delivery)
    write(BUNDLE/'lineage.json',{'parent_best':best,'parent_best_pointer_sha256':sha(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json'),
          'XGB174_source_archive':str(model),'new_training':False,'raw_original_datasets_included':False})
    write(BUNDLE/'manifest.json',{'files':{p.relative_to(BUNDLE).as_posix():sha(p) for p in BUNDLE.rglob('*')
          if p.is_file() and p.name!='manifest.json'}})
    print(json.dumps({'prepared':True,**delivery},ensure_ascii=True,indent=2))

def publish():
    for rel,digest in read(BUNDLE/'manifest.json')['files'].items():assert sha(BUNDLE/rel)==digest
    assert sha(ROOT/'outputs/CarbonGlobe_当前最佳公开模型.json')==read(BUNDLE/'lineage.json')['parent_best_pointer_sha256']
    assert not RELEASE.exists();shutil.copytree(BUNDLE,RELEASE)
    DEST.mkdir(parents=True,exist_ok=True)
    destination=DEST/NAME
    if destination.exists():assert sha(destination)==sha(BUNDLE/'candidates'/NAME)
    else:shutil.copy2(BUNDLE/'candidates'/NAME,destination)
    shutil.copy2(BUNDLE/'下一步说明.md',REPORT)
    for rel,digest in read(RELEASE/'manifest.json')['files'].items():assert sha(RELEASE/rel)==digest
    delivery=read(BUNDLE/'delivery.json');write(ROOT/'outputs/LB4_delivery.json',delivery)
    p=ROOT/'outputs/24小时冲刺_当前任务.json';state=read(p)
    state.update(training_active=False,active_training=None,confirmed_best_public_score=.064,
                 next_manual_submission=str(destination),next_submission_unscored=True,
                 next_submission_waits_for_allowance=True,quota_remaining_at_receipt=0,
                 LB4_archive=str(RELEASE),LB4_report=str(REPORT),LB4_actual_score=None)
    write(p,state);print(json.dumps({'published':True,**delivery},ensure_ascii=True,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    publish() if args.publish else prepare()
