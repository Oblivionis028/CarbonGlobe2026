"""Fixed, predeclared candidates, local assessment, and a new immutable release."""
from __future__ import annotations
import csv
from pathlib import Path
import shutil
import numpy as np
from v34_common import (AGES, COUNTS, metric, tree_arrays, checked_csv, progress,
    write_json, read_json, now, sha256, check_preservation)


def mean_new(suite, kind, split, seeds):
    groups = [np.maximum(np.asarray(np.load(Path(suite)/'models'/(kind+'_'+str(seed))/(split+'_endpoint.npy'),
                              mmap_mode='r'), dtype='float64'), 0.) for seed in seeds]
    return np.mean(groups, axis=0, dtype='float64')


def frozen(cfg, split):
    if split == 'future':
        with Path(cfg['best_csv']).open(newline='', encoding='utf-8') as f:
            return np.array([[float(r['height']), float(r['agb'])] for r in csv.DictReader(f)])
    old = Path(cfg['old_full_archive']); trees = Path(cfg['derived_suite'])/'models'
    height = []; agb = []; gru = []
    window = 'validation' if split == 'val' else 'historical_check'
    for seed in cfg['seeds']:
        hp = trees/f'F4_seed{seed}'/('pooled_height_'+split+'.npy')
        h = (np.load(hp, mmap_mode='r') if hp.exists() else
             np.load(hp.with_name(split+'_raw_scaled.npy'), mmap_mode='r')[:, 0])
        height.append(np.maximum(np.asarray(h, dtype='float64').reshape(-1), 0.))
        t = np.load(old/f'lgb_seed{seed}'/('profile_'+split+'_endpoint.npy'), mmap_mode='r')
        agb.append(np.maximum(np.asarray(t[:, 1], dtype='float64'), 0.))
        g = np.load(old/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy'), mmap_mode='r')
        gru.append(np.maximum(np.asarray(g[:, -1], dtype='float64'), 0.))
    tree = np.stack([np.mean(height, axis=0), np.mean(agb, axis=0)], axis=-1)
    return .5*tree+.5*np.mean(gru, axis=0)


def run(cfg, suite):
    suite = Path(suite); records = {}
    for kind, seeds in [('tree', cfg['seeds']), ('gru', cfg['seeds']), ('attention', [cfg['seeds'][0]])]:
        for seed in seeds:
            root = suite/'models'/(kind+'_'+str(seed)); m = read_json(root/'metrics.json')
            if sha256(root/('model.txt' if kind == 'tree' else 'best.pt')) != m['model_sha256']:
                raise ValueError('Completed model hash differs')
            records[root.name] = m
    comparisons = {}; future = {}
    for split in ('val', 'holdout', 'future'):
        base = frozen(cfg, split)
        tree = mean_new(suite, 'tree', split, cfg['seeds'])
        gru = mean_new(suite, 'gru', split, cfg['seeds'])
        full_b = base.copy(); full_b[:, 1] = (.5*tree+.5*gru)[:, 0]
        full_a = mean_new(suite, 'attention', split, [cfg['seeds'][0]])
        fixed = .5*full_b+.5*full_a
        np.testing.assert_array_equal(full_b[:, 0], base[:, 0])
        candidates = {'B_full': full_b, 'A_single': full_a, 'AB_fixed': fixed}
        if split != 'future':
            _, _, truth = tree_arrays(cfg, split)
            ages = np.tile(AGES, COUNTS[split])
            scores = {'benchmark0085': metric(base, truth, ages)}
            scores.update({name: metric(p, truth, ages) for name, p in candidates.items()})
            scores['B_tree_AGB_MSE'] = float(np.mean((tree[:, 0]-truth[:, 1])**2))
            scores['B_GRU3_AGB_MSE'] = float(np.mean((gru[:, 0]-truth[:, 1])**2))
            comparisons[split] = scores
        else: future = candidates
        out = suite/'combined'; out.mkdir(exist_ok=True)
        np.save(out/(split+'_benchmark0085.npy'), base, allow_pickle=False)
        for name, p in candidates.items(): np.save(out/(name+'_'+split+'.npy'), p, allow_pickle=False)
    # These displayed local scores are audit references, not model selection thresholds.
    if abs(comparisons['val']['benchmark0085']['score']-.00504219) > 1e-7:
        raise ValueError('Frozen 0.085 validation reconstruction differs from registered reference')
    if abs(comparisons['holdout']['benchmark0085']['score']-.00968513) > 1e-7:
        raise ValueError('Frozen 0.085 historical-check reconstruction differs')
    candidates = {}
    for name, p in future.items():
        path = suite/'提交候选'/('CarbonGlobe_V34_'+name+'_CG52814_R2initial_nonnegative.csv')
        candidates[name] = checked_csv(path, p, Path(cfg['test_dir'])/'sample_submission.csv')
        candidates[name]['public_score'] = None
        candidates[name]['future_distribution'] = {scenario:{
            'mean_scaled': p[i*92565:(i+1)*92565].mean(0).tolist(),
            'zero_fraction': (p[i*92565:(i+1)*92565] == 0).mean(0).tolist()}
            for i, scenario in enumerate(('ssp126','ssp585'))}
    result = {'finished_at': now(), 'train_sites': 52814, 'train_trajectories': 792210,
        'all_seven_new_models_completed': True, 'models': records, 'comparisons': comparisons,
        'candidates': candidates, 'B_height_equals_frozen0085_exactly': True,
        'future_truth_unavailable': True, 'public_scores_unknown': True, 'uploaded': False,
        'ablation_experiments_not_started': True, 'source_preservation': check_preservation(cfg, suite, full=True)}
    write_json(suite/'完整训练结果.json', result)
    lines = ['# V3.4两条完整路线训练报告', '', '完成时间：'+result['finished_at'], '',
        '七个新模型已完成。每个使用全部52,814训练站点和15林龄；神经网络每轮792,210条完整40年轨迹。', '',
        '| 方案 | 验证MSE | 历史检查MSE |', '|---|---:|---:|']
    for name in ('benchmark0085','B_full','A_single','AB_fixed'):
        lines.append(f"| {name} | {comparisons['val'][name]['score']:.8f} | {comparisons['holdout'][name]['score']:.8f} |")
    lines += ['', '未来公开成绩未知，本地MSE不能换算排行榜分数。三个候选均须用户手动提交。', '',
        'B_full只改变AGB，全部185,130行树高与0.085逐行一致。固定融合未根据公开榜调权。', '',
        '保留所有不利结果；消融、严格跨时期/地区检验和注意力追加种子均未自动运行。', '',
        '初态经验还原尚未获官方公式确认，林龄参考不是真实连续生长曲线，未强制单调增长或碳守恒。', '',
        '## 候选文件', '']
    lines += ['- '+k+'：'+v['file'] for k,v in candidates.items()]
    (suite/'完整训练报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    release = Path(cfg['project'])/'artifacts/releases'/('V34_complete_routes_'+cfg['run_id'])
    release.mkdir(parents=True, exist_ok=True)
    for p in sorted(suite.rglob('*')):
        if not p.is_file(): continue
        rel = p.relative_to(suite)
        if rel.parts[0] in ('logs','runtime_cache') or p.name.endswith(('.tmp','.lock')):
            continue
        if p.name == 'last.pt' or p.name.startswith('预检断点_') or p.name == 'partial.txt': continue
        target = release/rel; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, target)
    files = {p.relative_to(release).as_posix(): sha256(p) for p in sorted(release.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    write_json(release/'manifest.json', {'created_at': now(), 'files': files, 'uploaded': False})
    for rel, expected in files.items():
        if sha256(release/rel) != expected: raise ValueError('Release checksum failed')
    record = {'finished_at': now(), 'archive': str(release), 'files_verified': len(files),
        'all_seven_new_models_completed': True, 'candidates': candidates, 'uploaded': False}
    write_json(suite/'archive_record.json', record)
    progress(suite, 'finalize', 'complete', archive=str(release), comparisons=comparisons)
    return record
