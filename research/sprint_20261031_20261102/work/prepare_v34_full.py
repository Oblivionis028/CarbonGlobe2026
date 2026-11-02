"""Create a new run and copy source/config into the project; never start training."""
from __future__ import annotations
import ast
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
STAGING = CHAT/'work/v34_runtime'


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(1024*1024): h.update(chunk)
    return h.hexdigest()


def write(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    scripts=list(STAGING.glob('*.py'))
    for p in scripts: ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    run_id=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    suite=CHAT/'outputs'/('V34_完整双路线_'+run_id)
    suite.mkdir(parents=True,exist_ok=False)
    cfg=dict(project=str(PROJECT),data_dir=str(PROJECT/'data/carbonglobe'),
        test_dir=str(PROJECT/'data/competition/public'),artifact_dir=str(PROJECT/'artifacts'),
        cache=str(PROJECT/'artifacts/cache/cg_expanded_31ca48c962b56939'),
        derived_suite=str(CHAT/'outputs/V33_全量执行_20261030_104945'),
        derived=str(CHAT/'outputs/V33_全量执行_20261030_104945/derived'),
        best_archive=str(PROJECT/'artifacts/releases/V33_height_only_public0085_20261030_133258'),
        best_csv=str(PROJECT/'artifacts/releases/V33_height_only_public0085_20261030_133258/candidates/CarbonGlobe_V33_F4height_keep0088AGB_CG52814_R2initial_nonnegative.csv'),
        old_full_archive=str(PROJECT/'artifacts/releases/20261028_011929_15age_profile_full_archive'),
        run_id=run_id,output=str(suite),task_pointer=str(CHAT/'outputs/V34_当前任务.json'),
        seeds=[20261026,20261027,20261028],monthly_hidden=128,annual_hidden=256,
        monthly_width=64,annual_width=128,heads=4,
        batch_sites=64,training_site_block=256,evaluation_batch_sites=64,
        epochs=80,patience=10,min_delta=1e-6,learning_rate=.0003,weight_decay=.0001,lr_decay=.97,
        lgb_rounds=1500,lgb_patience=100,lgb_threads=4,torch_threads=2,checkpoint_seconds=120,
        automatic_submission=False,automatic_ablation=False,automatic_training_after_preflight=True,
        initial_inverse_officially_confirmed=False,ensemble_weights_fixed_before_public_scores=True,
        main_training_jobs=7,training_scope='52814sites x15ages x40years, all monthly forcing',
        resource_choice='64site=960trajectory batches; sharing climate encoding, no raw input subsampling',
        model_selection='validation AGB terminal MSE for GRU; validation both targets terminal MSE for attention',
        protocol='B:3reference-residual AGB trees +3AGB GRUs with monthly/annual dynamics. A:monthly/annual/age attention, one seed. Then finalization only.')
    source=suite/'source';source.mkdir()
    for p in scripts: shutil.copy2(p,source/p.name)
    dest_project=source/'project'
    for p in (PROJECT/'src/carbonglobe').glob('*.py'):
        q=dest_project/'src/carbonglobe'/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    io=dest_project/'scripts/resilient_v2/io_support.py';io.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(PROJECT/'scripts/resilient_v2/io_support.py',io)
    legacy=source/'legacy_v33';legacy.mkdir()
    for name in ['v33_features.py','v32_features.py']:shutil.copy2(PROJECT/'scripts/v33'/name,legacy/name)
    # Copy new source to the project without changing old source or releases.
    dest=PROJECT/'scripts/v34';dest.mkdir(parents=True,exist_ok=True)
    for p in scripts:
        target=dest/p.name
        if target.exists() and digest(target)!=digest(p):raise RuntimeError('Existing V34 implementation differs; preserve it before replacing')
        shutil.copy2(p,target)
    write(suite/'config.json',cfg)
    cfgpath=PROJECT/'configs/v34_full_20261031.json'
    if cfgpath.exists(): raise RuntimeError('V34 project config already exists')
    write(cfgpath,cfg)
    index={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}
    write(suite/'source_sha256.json',index)
    protocol={'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'user_request':'开始完整注意力时序模型与完善AGB分支与三个GRU',
        'training_authorized':True,'new_directory':str(suite),'source_files':len(index),
        'source_sha256':digest(suite/'source_sha256.json'),'config_sha256':digest(suite/'config.json'),
        'prior_best_public_score':.085,'hidden_test_truth_accessed':False,
        'old_releases_overwritten':False,'ablation_scheduled':False,'formal_submission_scheduled':False}
    write(suite/'启动协议.json',protocol)
    (suite/'方案说明.md').write_text('''# V3.4完整双路线执行方案

用户已于2026年10月31日授权开始训练。新运行目录独立保存；原始数据和0.085版本保留。

顺序：数据与旧对照核验 → 真实尺寸工程检查 → 3个全量AGB树模型 → 3个全量AGB GRU → 1个完整时序注意力模型 → 评价、候选检查与封存。

所有正式模型使用52,814训练站点、15林龄、完整40年。神经网络每个完整轮次792,210条轨迹，读取全部136通道、每年12个月。338验证站点及1,000历史检查站点不参与拟合。

AGB树模型预测相对已知林龄参考的偏差。GRU月度编码128、年度状态256，增加林龄参考并用AGB专用输出。完整注意力分月内、年度、林龄处理，预测逐年树高和AGB。每个站点气候只编码一次，所有林龄保留。

训练前固定：树模型1500轮、早停100；网络最多80轮、早停10；64站点一批、每批960条轨迹，按块读取；每120秒保存神经网络轮内断点。记录实际覆盖数，尾批保留。

年度均方误差与第40年误差各占一半。树模型和GRU分别作三次平均，再各占一半组成AGB候选；该候选树高与0.085逐行一致。完整注意力独立候选，以及两路线各一半的固定融合另存。

初态参考仅由已知15林龄初态插值得到，不是实际未来标签或真实连续生长曲线。不强制单调增长或碳守恒，不把七项初态全部裁零。经验R2还原尚无官方公式确认。屏蔽的恒定气候通道仅依据冻结的训练统计。

先完成两条完整模型；消融、额外注意力种子及独立跨时期/地区重训不在本队列内。候选由用户手动提交，不自动上传或推送GitHub。排行榜预测不是实测结果，不承诺新分数。
''',encoding='utf-8')
    pointer={'suite':str(suite),'status':'prepared_not_started','entry':str(source/'v34_queue.py'),
             'config':str(cfgpath),'source_files':len(index),'formal_training_started':False}
    write(CHAT/'outputs/V34_当前任务.json',pointer)
    print(json.dumps(pointer,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
