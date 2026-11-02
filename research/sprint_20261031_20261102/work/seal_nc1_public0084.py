"""Seal the manually scored NC1 and its seven actual weights; no remote writes."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import csv
import hashlib
import json
import shutil
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT=Path(r'D:\KAGGLE\CarbonGlobe2026')
O=CHAT/'outputs';OUT=O/'NC1_公开成绩_20261101'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
now=datetime.now(timezone(timedelta(hours=8)));stamp=now.strftime('%Y%m%d_%H%M%S')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


receipt=read(OUT/'official_receipt.json');official=receipt['NC1']
assert receipt['read_success'] and official['status'].endswith('COMPLETE')
assert float(official['public_score'])==.084
pointer=O/'CarbonGlobe_当前最佳公开模型.json';prior=read(pointer)
assert prior['public_score']==.085,'Already updated; inspect before sealing again'
old=Path(prior['archive']);old_index=read(old/'manifest.json')['files']
run=Path(read(O/'NCO2_当前任务.json')['output']);result=read(run/'results.json')
candidate=Path(result['candidate']['file'])
assert sha(candidate)==result['candidate']['sha256']=='5d8345fea89e6d1ff77e2e719d99f68525d1f8ae98d2fc48c700fcebb751a764'
assert official['filename']==candidate.name
release=PROJECT/'artifacts/releases'/('NC1_noCO2_AGB_public0084_'+stamp)
release.mkdir(exist_ok=False);provenance={}


def cp(source,relative,expected=None):
    source=Path(source);digest=sha(source)
    if expected is not None:assert digest==expected,str(source)
    dest=release/relative;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,dest);assert sha(dest)==digest
    provenance[Path(relative).as_posix()]={'source':str(source),'sha256':digest}


cp(candidate,Path('candidates')/candidate.name,result['candidate']['sha256'])
cp(OUT/'official_receipt.json','official_receipt.json')
cp(run/'model.txt','noCO2_AGB_seed20261026/model.txt',result['model_sha256'])
cp(run/'future_tree_raw_scaled.npy','noCO2_AGB_seed20261026/future_tree_raw_scaled.npy')
for name in ('protocol.json','results.json','candidate_checks.json','preflight.json','input_checks.json','execution_config.json'):
    cp(run/name,Path('noCO2_AGB_seed20261026')/name)
cp(run/'source/no_co2_agb.py','source/no_co2_agb.py')
for rel in old_index:
    if rel.startswith(('source_snapshot/','original_GRU_source/')) or rel in ('normalization.npz','original_GRU_config.json','new_height_config.json'):
        cp(old/rel,rel,old_index[rel])
tree_h=[];grus=[]
for seed in (20261026,20261027,20261028):
    rel=f'lgb_seed{seed}/profile_height.txt';cp(old/rel,rel,old_index[rel])
    rel=f'lgb_seed{seed}/profile_future_raw_scaled.npy'
    assert sha(old/rel)==old_index[rel]
    h=np.array(np.load(old/rel,mmap_mode='r')[:,0],dtype='float32')
    dest=release/f'lgb_seed{seed}/height_future_raw_scaled.npy';np.save(dest,h,allow_pickle=False)
    tree_h.append(np.maximum(h.astype('float64'),0.))
    for name in ('best_profile.pt','profile_future_raw_scaled.npy','protocol.json','metrics.json'):
        rel=f'gru_history40_seed{seed}/'+name;cp(old/rel,rel,old_index[rel])
    p=np.load(old/f'gru_history40_seed{seed}/profile_future_raw_scaled.npy',mmap_mode='r')
    grus.append(np.maximum(np.asarray(p,dtype='float64'),0.))
g=np.mean(grus,axis=0)
a=np.maximum(np.asarray(np.load(run/'future_tree_raw_scaled.npy',mmap_mode='r'),dtype='float64'),0.)
reconstructed=np.stack([.5*np.mean(tree_h,axis=0)+.5*g[:,0],.5*a+.5*g[:,1]],axis=-1)
with candidate.open(encoding='utf-8-sig',newline='') as f:
    actual=np.array([[float(r['height']),float(r['agb'])] for r in csv.DictReader(f)])
np.testing.assert_array_equal(reconstructed,actual)
benchmark={'preserved_at':now.isoformat(timespec='seconds'),'filename':candidate.name,
           'public_score':.084,'official_score_string':official['public_score'],
           'official_submission_reference':official['reference'],'official_checked_at':receipt['checked_at'],
           'training_sites':52814,'ages':15,'horizon_years':40,'weight_files':7,
           'height_formula':'.5 mean3(nonnegative F4height) + .5 mean3(nonnegative original GRUheight)',
           'AGB_formula':'.5 nonnegative noCO2seed26tree + .5 mean3(nonnegative originalGRUagb)',
           'CSV_sha256':sha(candidate),'CSV_reconstruction_exact':True,
           'height_exactly_preserves_prior0085':True,'initial_R2_officially_confirmed':False,
           'previous_best':prior,'relative_reduction_of_displayed_scores':(.085-.084)/.085,
           'score_is_rounded_not_performance_significance_test':True,'manually_submitted':True,
           'remote_file_bytes_independently_verified':False,'uploaded_by_agent':False,'final_selection_changed':False}
write(release/'benchmark.json',benchmark)
write(release/'copy_provenance.json',provenance)
write(release/'previous_best_pointer.json',prior)
cp(__file__,'source/seal_nc1_public0084.py')
report=PROJECT/'docs/NC1_public0084_2026-11-01.md'
notes=['# NC1公开0.084：封存与后续比较','',
       '官方于'+receipt['checked_at']+'确认NC1为0.084，提交编号'+str(official['reference'])+'，COMPLETE。当前最好公开版本更新为NC1；原0.085文件与权重保留。', '',
       '按显示值从0.085降至0.084，约降低1.18%。分数只显示三位小数，不能据此估计稳定收益或认定CO2已解释全部差距。', '',
       '树高与0.085逐值相同；AGB为50%无CO2单树seed26加50%旧三个GRU均值。共7个实际权重，全部采用52,814训练站点、15林龄、40年输入训练。', '',
       '已逐值重建185,130行完整提交，模型与来源哈希核对通过。官方API核对的是文件名、记录与分数，不能独立证明远端文件每个字节与本地相同。没有自动上传、改变最终选择或更新GitHub。', '',
       '今天已用'+str(receipt['allowance']['num_today'])+'次，尚余'+str(receipt['allowance']['num_allowed_now'])+'次（以该回执时间为准）。', '',
       '下一步先补seed27、28无CO2树，保持相同输入、目标、参数、预算与三个旧GRU；再与旧三树组合公平比较。它不是继续增加网络复杂度。若补齐组合未证实改善，则停止追加这条路线。', '',
       '并行评估是否应让训练更重视测试来源对应的历史站点。此方向只使用公开输入决定权重，保留全部训练数据；不能将同站点历史终点直接当未来答案。具体试验另在训练前登记。', '',
       '封存目录：'+str(release),'','CSV：'+str(release/'candidates'/candidate.name),'','SHA256：'+sha(candidate),'']
report.write_text('\n'.join(notes),encoding='utf-8')
cp(report,'公开成绩与后续安排.md')
manifest={p.relative_to(release).as_posix():sha(p) for p in release.rglob('*') if p.is_file() and p.name!='manifest.json'}
write(release/'manifest.json',{'files':manifest,'created_at':benchmark['preserved_at'],'uploaded':False})
new={'updated_at':benchmark['preserved_at'],'archive':str(release),'public_score':.084,
     'CSV_path':str(release/'candidates'/candidate.name),'CSV_sha256':sha(candidate),
     'benchmark':str(release/'benchmark.json'),'official_submission_reference':official['reference'],
     'previous_public_score':.085,'previous_archive':str(old),'weight_files':7,
     'source_frozen_reference_configs_not_overwritten':True,'manually_submitted':True}
write(pointer,new);write(OUT/'封存记录.json',{'archive':str(release),'report':str(report),'best_pointer_updated':True})
sprint_path=O/'24小时冲刺_当前任务.json';sprint=read(sprint_path)
sprint.update(confirmed_best_public_score=.084,new_public_improvement_confirmed=True,
              NC1_official_reference=official['reference'],NC1_archive=str(release),
              quota_remaining_at_receipt=receipt['allowance']['num_allowed_now'],quota_checked_at=receipt['checked_at'])
write(sprint_path,sprint)
print(json.dumps({'public_score':.084,'archive':str(release),'report':str(report),'weights':7,
                  'complete_CSV_reconstruction_exact':True,'remaining_submissions':receipt['allowance']['num_allowed_now']},ensure_ascii=True))
