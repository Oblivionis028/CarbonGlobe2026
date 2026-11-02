"""Reconstruct one missing fixed-weight factorial arm from frozen full-data models."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import numpy as np

CHAT=Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT=CHAT/'outputs/突破0085_20261031'
P2=CHAT/'outputs/P2_年度条件生成_20261031_114535'
CFG=json.loads((P2/'config.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(P2/'source/base'))
from v34_common import read_json,write_json,sha256,checked_csv,now
from v34_finalize import frozen

V34=Path(CFG['project'])/'artifacts/releases/V34_complete_routes_20261031_024755'
MANIFEST=read_json(V34/'manifest.json')['files']
OLD=Path(CFG['old_full_archive']);OLD_MANIFEST=read_json(OLD/'manifest.json')['files']


def checked(path,root,manifest):
    if sha256(path)!=manifest[path.relative_to(root).as_posix()]:raise ValueError('Frozen prediction changed: '+str(path))
    return np.load(path,mmap_mode='r')


def new_mean(kind,split):
    for seed in CFG['seeds']:
        model_path=V34/'models'/f'{kind}_{seed}'/('best.pt' if kind=='gru' else 'model.txt')
        if sha256(model_path)!=MANIFEST[model_path.relative_to(V34).as_posix()]:raise ValueError('Frozen V34 model weight changed')
    return np.mean([np.maximum(np.asarray(checked(V34/'models'/f'{kind}_{seed}'/(split+'_endpoint.npy'),V34,MANIFEST),dtype='float64'),0.)[:,0]
                    for seed in CFG['seeds']],0)


def old_tree(split):
    values=[]
    for seed in CFG['seeds']:
        model_path=OLD/f'lgb_seed{seed}'/'profile_agb.txt'
        if sha256(model_path)!=OLD_MANIFEST[model_path.relative_to(OLD).as_posix()]:raise ValueError('Frozen AGB tree changed')
        filename='profile_future_raw_scaled.npy' if split=='future' else 'profile_'+split+'_endpoint.npy'
        values.append(np.maximum(np.asarray(checked(OLD/f'lgb_seed{seed}'/filename,OLD,OLD_MANIFEST),dtype='float64'),0.)[:,1])
    return np.mean(values,0)


def main():
    receipt=read_json(OUT/'四角比较_官方成绩复核.json')
    required={57793908:.085,57823138:.086,57823545:.087}
    if not receipt['read_success']:raise ValueError('Official score refresh failed')
    seen={int(row['reference']):row for row in receipt['submissions']}
    for reference,score in required.items():
        if reference not in seen or 'COMPLETE' not in seen[reference]['status'] or float(seen[reference]['score'])!=score:
            raise ValueError('Official score differs from the diagnostic premise')
    base_csv=Path(CFG['best_csv'])
    best_manifest=read_json(Path(CFG['best_archive'])/'manifest.json')['files']
    if sha256(base_csv)!=best_manifest[base_csv.relative_to(CFG['best_archive']).as_posix()]:raise ValueError('Best CSV changed')
    comparisons={};identity_checks={}
    for split in ('val','holdout'):
        base=frozen(CFG,split);prediction=base.copy()
        prediction[:,1]=.5*old_tree(split)+.5*new_mean('gru',split)
        np.testing.assert_array_equal(base[:,0],prediction[:,0])
        target=np.asarray(np.load(Path(CFG['cache'])/(split+'_target.npy'),mmap_mode='r'),dtype='float64')
        base_mse=((base-target)**2).mean(0);mse=((prediction-target)**2).mean(0)
        comparisons[split]={'baseline_total_mse':float(base_mse.mean()),'candidate_total_mse':float(mse.mean()),
                            'height_mse':float(mse[0]),'AGB_mse':float(mse[1]),
                            'relative_total_change':float(mse.mean()/base_mse.mean()-1)}
        old_grus=[]
        window='validation' if split=='val' else 'historical_check'
        for seed in CFG['seeds']:
            path=OLD/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy')
            old_grus.append(np.maximum(np.asarray(checked(path,OLD,OLD_MANIFEST)[:,-1,1],dtype='float64'),0.))
        tree_only_local=base.copy();tree_only_local[:,1]=.5*new_mean('tree',split)+.5*np.mean(old_grus,0)
        full_local=base.copy();full_local[:,1]=.5*new_mean('tree',split)+.5*new_mean('gru',split)
        cross=np.mean((tree_only_local[:,1]-base[:,1])*(prediction[:,1]-base[:,1]))
        observed=float(np.mean((prediction-target)**2)-np.mean((base-target)**2))
        reconstructed=float(np.mean((full_local-target)**2)-np.mean((tree_only_local-target)**2)-cross)
        if abs(observed-reconstructed)>1e-12:raise ValueError('Four-corner MSE factor or sign error')
        identity_checks[split]={'observed_total_MSE_change':observed,'reconstructed_total_MSE_change':reconstructed,
                                'absolute_difference':abs(observed-reconstructed)}
        np.save(OUT/('G1_'+split+'_prediction.npy'),prediction,allow_pickle=False)
    base=frozen(CFG,'future');candidate=base.copy()
    candidate[:,1]=.5*old_tree('future')+.5*new_mean('gru','future')
    np.testing.assert_array_equal(candidate[:,0],base[:,0])
    # Independent reconstruction from the two previously scored factorial arms.
    tree_only=OUT.parent/'V34_瓶颈复盘_20261031/提交候选/CarbonGlobe_V34_T1_new_AGBtree_keep_old_GRU_CG52814_R2initial_nonnegative.csv'
    full=V34/'提交候选/CarbonGlobe_V34_B_full_CG52814_R2initial_nonnegative.csv'
    if sha256(full)!=MANIFEST[full.relative_to(V34).as_posix()]:raise ValueError('B_full scored-file archive differs')
    if sha256(tree_only)!='a36054464cd92e6f46cccc4e6b75886668d5186a9f79498d4a8c133926ad89fa':raise ValueError('T1 scored candidate changed')
    t=np.loadtxt(tree_only,delimiter=',',skiprows=1,usecols=(1,2))
    f=np.loadtxt(full,delimiter=',',skiprows=1,usecols=(1,2))
    np.testing.assert_array_equal(t[:,0],base[:,0]);np.testing.assert_array_equal(f[:,0],base[:,0])
    rebuilt=base[:,1]+f[:,1]-t[:,1]
    max_difference=float(np.max(np.abs(candidate[:,1]-rebuilt)))
    np.testing.assert_allclose(candidate[:,1],rebuilt,rtol=0.,atol=2e-12)
    dt=t[:,1]-base[:,1];dg=candidate[:,1]-base[:,1];product=dt*dg
    proxy=.086-.087+.085-product.mean()
    formula={'definition':'G1 = 0.5 old AGBtree3 + 0.5 new AGBGRU3; height exactly baseline0085',
             'exact_total_MSE_identity':'S(G1)-S(base) = S(Bfull)-S(T1)-mean_public_AGB(deltaTree*deltaGRU)',
             'public_subset_unknown':True,'all_test_product_proxy':float(product.mean()),
             'score_proxy_assuming_public_cross_term_equals_all_test':float(proxy),
             'relative_change_proxy':float(.086-.087-product.mean()),
             'score_interval_from_3decimal_rounding_conditional_on_cross_term_proxy':[float(proxy-.0015),float(proxy+.0015)],
             'product_by_scenario':[float(values.mean()) for values in np.split(product,2)],
             'product_by_age':product.reshape(-1,15).mean(0).tolist(),
             'not_an_exact_public_score_prediction':True,'no_weight_optimization_performed':True}
    file=OUT/'提交候选/CarbonGlobe_G1_oldAGBtree_newGRU3_keep0085height_CG52814_R2initial_nonnegative.csv'
    check=checked_csv(file,candidate,Path(CFG['test_dir'])/'sample_submission.csv')
    check.update(height_exactly_best0085=True,independent_factorial_reconstruction_max_abs_difference=max_difference,
                 training_scope='all52814sites x15ages x40years for all reused models',
                 existing_full_data_GRU_members=3,new_training=False,public_score=None,
                 passes_previous_local_5pct_gate=False,submission_purpose='exploratory missing-arm comparison using already-observed public feedback',
                 no_automatic_upload=True)
    write_json(OUT/'G1_候选检查与比较.json',{'created_at':now(),'file_checks':check,'historical_comparisons':comparisons,
             'four_corner_identity_verified_with_known_historical_targets':identity_checks,
             'public_feedback_diagnostic':formula,'official_score_receipt':receipt})
    lines=['# 今天剩余一次提交：G1缺失分支对照','','创建：'+now(),'','## 为什么准备G1','',
           '先前提交了新树+新GRU（0.086）、新树+旧GRU（0.087），但尚未单独提交旧树+新GRU。G1补上这个固定等权对照，树高保持0.085逐值不变。不是按公开分数搜索融合比例。', '',
           '本地历史结果更差：验证约增加9.95%，历史检查约增加9.30%，没有通过原先的5%本地改进门槛。它不是“已验证提分模型”。准备它的依据来自已有公开对照，而非放宽新训练的原判据。', '',
           'MSE四角恒等式可将G1分数变化写成已知两次分数之差和一个预测差乘积。公开评分子集未知，只能用全部测试行近似该乘积。在这个假设下，点估计约0.0839；仅三位小数舍入已使绝对范围约0.0824—0.0854，评分子集不一致还会增加不确定性。不能保证低于0.085。', '',
           '结论：G1适合一次补齐分支的探索提交。原0.085保留，只有官方新成绩更低才替换。今天接口确认剩余1次，四个新树对照另按原规则完成。', '',
           '## 文件','',str(file),'','SHA256：'+check['sha256'],'',
           '已检查185,130行、id顺序、有限非负、单次缩放、CSV重读逐值一致，以及两条独立重建路径。H输出逐值等于0.085。AGB使用封存旧树3成员和已完成完整40年训练的新GRU3成员。', '',
           '未读取未来隐藏标签，未自动上传或提交。初态仍使用尚无官方公式确认的R2经验处理。', '']
    (OUT/'G1_提交说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'candidate':check,'historical':comparisons,'score_proxy':formula},ensure_ascii=True,indent=2))


if __name__=='__main__':main()
