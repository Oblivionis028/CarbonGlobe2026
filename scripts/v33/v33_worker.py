"""V3.3 target-wise full-data experiment operations; no remote mutation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import v32_worker as base
import v33_features as features
from v32_worker import (AGES, SCALE, TARGETS, COUNTS, read_json, write_json, sha256,
    now, endpoint, distribution, metric, checked_csv, old_group, progress)

base.make_features = features.make_features
base.InitialSequence = features.InitialSequence
base.WIDTHS = features.WIDTHS


def source_root(suite, cfg, scheme, seed):
    if scheme == 'F0':
        return Path(cfg['old_full_archive'])/f'lgb_seed{seed}'
    if scheme in ('F1', 'F2') and seed == 20261026:
        return Path(cfg['source_v32_archive'])/'models'/f'{scheme}_seed{seed}'
    return base.model_root(suite, scheme, seed)


def weight(suite, cfg, scheme, seed, j):
    root = source_root(suite, cfg, scheme, seed)
    path = root/(('profile_' if scheme == 'F0' else 'pooled_')+TARGETS[j]+'.txt')
    return {'scheme': scheme, 'seed': seed, 'target': TARGETS[j], 'path': str(path), 'sha256': sha256(path)}


def verify_references(suite, cfg, full=False):
    result = base.preservation(suite, cfg, full=full)
    original = read_json(Path(suite)/'v32_reference_checks.json')
    root = Path(cfg['source_v32_archive'])
    if sha256(root/'manifest.json') != original['manifest_sha256']:
        raise ValueError('V3.2 reference manifest changed')
    if full:
        for rel, expected in original['files'].items():
            if sha256(root/rel) != expected:
                raise ValueError('V3.2 reference changed: '+rel)
    result['v32_frozen_reference_verified'] = True
    return result


def prepare(suite, cfg):
    base.prepare(suite, cfg)
    root = Path(cfg['source_v32_archive'])
    manifest = read_json(root/'manifest.json')
    for rel, expected in manifest['files'].items():
        path = (root/rel).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path) != expected:
            raise ValueError('Invalid or changed frozen V3.2 source: '+rel)
    write_json(Path(suite)/'v32_reference_checks.json', {'verified_at': now(),
        'manifest_sha256': sha256(root/'manifest.json'), 'files': manifest['files']})
    base.baseline(suite, cfg)
    progress(suite, 'prepare', 'complete', train_sites=52814, trajectories=792210)


def part(suite, cfg, scheme, seed, j, split):
    root = source_root(suite, cfg, scheme, seed)
    if scheme == 'F0':
        filename = {'val': 'profile_val_endpoint.npy', 'holdout': 'profile_holdout_endpoint.npy',
                    'future': 'profile_future_raw_scaled.npy'}[split]
        return np.asarray(np.load(root/filename, mmap_mode='r')[:, j])
    full = root/(split+'_raw_scaled.npy')
    if full.exists():
        return np.asarray(np.load(full, mmap_mode='r')[:, j])
    stem = 'pooled_'+TARGETS[j]
    path = root/(stem+'_'+split+'.npy')
    if path.exists():
        return np.asarray(np.load(path, mmap_mode='r'))
    if split != 'holdout':
        raise FileNotFoundError(path)
    x, initial = base.data(suite, cfg, split)
    booster = base.load_tree(root/(stem+'.txt'))
    values = base.predict_one(booster, x, initial, scheme, None, j)
    np.save(path, values, allow_pickle=False)
    return values


def combination(suite, cfg, selected, seed, save_as=None):
    record = {'seed': seed, 'selected': selected, 'metrics': {}, 'prediction_files': {},
              'model_provenance': {TARGETS[j]: weight(suite, cfg, selected[j], seed, j) for j in range(2)}}
    root = Path(suite)/'combinations'/(save_as or f'selected_seed{seed}')
    root.mkdir(parents=True, exist_ok=True)
    for split in ['val', 'holdout', 'future']:
        p = np.stack([part(suite, cfg, selected[j], seed, j, split) for j in range(2)], axis=1).astype('float32')
        if p.shape != (COUNTS[split]*15, 2) or not np.isfinite(p).all():
            raise ValueError('Selected predictions are incomplete or out of order')
        path = root/(split+'_raw_scaled.npy')
        np.save(path, p, allow_pickle=False)
        record['prediction_files'][split] = {'path': str(path), 'sha256': sha256(path)}
        if split == 'future':
            record['metrics'][split] = {name: distribution(p[i*92565:(i+1)*92565]) for i, name in enumerate(['ssp126', 'ssp585'])}
        else:
            y = np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r')
            record['metrics'][split] = endpoint(p, y, np.tile(AGES, COUNTS[split]))
    write_json(root/'metrics.json', record)
    return record


def hybrid(suite, cfg):
    result = combination(suite, cfg, ['F2', 'F0'], 20261026, 'initial_F2height_F0agb')
    old = read_json(Path(cfg['old_full_archive'])/'lgb_seed20261026/metrics.json')['results']['profile']
    f2 = read_json(Path(cfg['source_v32_archive'])/'models/F2_seed20261026/metrics.json')['metrics']
    for split, old_name in [('val', 'validation'), ('holdout', 'historical_check')]:
        calculated = (f2[split]['nonnegative']['height_mse']+old[old_name]['nonnegative']['agb_mse'])/2
        np.testing.assert_allclose(result['metrics'][split]['nonnegative']['score'], calculated, rtol=0, atol=1e-14)
    result['original_gate'] = base.gate_item(result, old)
    result['new_configuration_not_relabelled_as_original_F2'] = True
    write_json(Path(suite)/'initial_hybrid_checks.json', result)
    progress(suite, 'hybrid', 'complete', validation=result['metrics']['val']['nonnegative']['score'],
             historical=result['metrics']['holdout']['nonnegative']['score'])


def subgroup_diagnostics(suite, cfg):
    truth = np.asarray(np.load(Path(cfg['cache'])/'val_target.npy', mmap_mode='r'), dtype='float64')
    site_ids = np.load(Path(cfg['cache'])/'val_ids.npy', mmap_mode='r')
    old = np.maximum(part(suite, cfg, 'F0', 20261026, 1, 'val'), 0.).astype('float64')
    old_sq = ((old-truth[:, 1])**2).reshape(338, 15)
    result = {}
    for scheme in ['F1', 'F2', 'F4']:
        p = np.maximum(part(suite, cfg, scheme, 20261026, 1, 'val'), 0.).astype('float64')
        delta = ((p-truth[:, 1])**2).reshape(338, 15)-old_sq
        site_delta = delta.mean(axis=1)
        positive = np.maximum(site_delta, 0.)
        ranked = np.argsort(site_delta)[::-1][:10]
        result[scheme] = {'validation_sites': 338, 'site_fraction_AGB_improved': float((site_delta < 0).mean()),
            'top10_sites_share_of_positive_increase': float(positive[ranked].sum()/max(positive.sum(), 1e-30)),
            'by_initial_age_AGB_MSE_change': {str(int(age)): float(delta[:, j].mean()) for j, age in enumerate(AGES)},
            'largest_increase_sites': [{'original_CG_site_id': int(site_ids[i]), 'AGB_MSE_increase': float(site_delta[i])} for i in ranked]}
    write_json(Path(suite)/'AGB_error_localization.json', {'updated_at': now(), 'results': result,
        'interpretation': 'Error location, not a causal explanation; validation has been reused for model selection.'})


def select(suite, cfg):
    suite = Path(suite)
    f4 = base.assemble(suite, cfg, 'F4', 20261026)
    truth = np.load(Path(cfg['cache'])/'val_target.npy', mmap_mode='r')
    scores = {}
    for scheme in ['F0', 'F1', 'F2', 'F4']:
        p = np.stack([part(suite, cfg, scheme, 20261026, j, 'val') for j in range(2)], axis=1)
        scores[scheme] = endpoint(p, truth, np.tile(AGES, 338))
    # Predeclared: only validation selects target inputs; historical is a later gate.
    order = ['F0', 'F4', 'F2', 'F1']
    selected = [min(order, key=lambda s: scores[s]['nonnegative'][name]) for name in ['height_mse', 'agb_mse']]
    combo = combination(suite, cfg, selected, 20261026)
    old = read_json(Path(cfg['old_full_archive'])/'lgb_seed20261026/metrics.json')['results']['profile']
    gate = base.gate_item(combo, old)
    neural_modes = selected if gate['passed'] else ['F0', 'F0']
    value = {'selected_at': now(), 'selected': selected, 'selection_rule': 'lowest338site_validation_target_MSE; exact ties prefer F0,F4,F2,F1',
        'validation_schemes': scores, 'selection_uses_historical_to_rank': False,
        'selected_same_seed_metrics': combo, 'original_resource_gate': gate,
        'repeat_seeds': [20261027, 20261028] if gate['passed'] else [],
        'neural_input_modes': neural_modes, 'F4_metrics': f4,
        'training_scope': '52814 sites x15 ages, complete40-year climate summaries',
        'all_configurations_and_criterion_predeclared': True}
    write_json(suite/'tree_selection.json', value)
    subgroup_diagnostics(suite, cfg)
    progress(suite, 'selection', 'complete', height=selected[0], agb=selected[1], gate_passed=gate['passed'])


def tree_final(suite, cfg):
    suite = Path(suite)
    selection = read_json(suite/'tree_selection.json')
    selected = selection['selected']
    seeds = [20261026]+selection['repeat_seeds']
    runs, checks = {}, {}
    for seed in seeds:
        run = combination(suite, cfg, selected, seed)
        old = read_json(Path(cfg['old_full_archive'])/f'lgb_seed{seed}/metrics.json')['results']['profile']
        gate = base.gate_item(run, old)
        gate['direction_support'] = {'total_validation_improves': gate['validation_relative_change'] < 0,
            **{k: v for k, v in gate['checks'].items() if k != 'validation_total_reduction_at_least_2pct'}}
        runs[str(seed)], checks[str(seed)] = run, gate
    supported = len(seeds) == 3 and all(all(item['direction_support'].values()) for item in checks.values())
    means, comparisons, baseline_ensemble = {}, {}, {}
    for split in ['val', 'holdout', 'future']:
        means[split] = np.mean([np.maximum(np.asarray(np.load(runs[str(seed)]['prediction_files'][split]['path']), dtype='float64'), 0.) for seed in seeds], axis=0)
        old_lgb, old_gru = old_group(cfg, 'lgb', split), old_group(cfg, 'gru', split)
        baseline_ensemble[split] = .5*np.mean(old_lgb, axis=0)+.5*np.mean(old_gru, axis=0)
        if split != 'future':
            truth = np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r')
            ages = np.tile(AGES, COUNTS[split])
            comparisons[split] = {'new_LGB': endpoint(means[split], truth, ages),
                'same_count_old_LGB': endpoint(np.mean(old_lgb[:len(seeds)], axis=0), truth, ages),
                'original0088_ensemble': endpoint(baseline_ensemble[split], truth, ages),
                'new_half_LGB_half_old_GRU_diagnostic': endpoint(.5*means[split]+.5*np.mean(old_gru, axis=0), truth, ages)}
    best = Path(cfg['reference_archive'])
    benchmark = read_json(best/'benchmark.json')
    with (best/'candidates'/benchmark['filename']).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream); next(reader)
        original_csv = np.array([[float(row[1]), float(row[2])] for row in reader])
    np.testing.assert_array_equal(baseline_ensemble['future'], original_csv)
    candidate_dir = suite/'提交候选'
    candidate_dir.mkdir(exist_ok=True)
    sample = Path(cfg['test_dir'])/'sample_submission.csv'
    provenance = {str(seed): run['model_provenance'] for seed, run in ((seed, runs[str(seed)]) for seed in seeds)}
    candidates = []
    label = f'targetwise_LGB_n{len(seeds)}'
    candidates.append(checked_csv(candidate_dir/f'CarbonGlobe_V33_{label}_CG52814_R2initial_nonnegative.csv', means['future'], sample,
        {'purpose': '分目标选择输入后的独立LightGBM方案', 'model_provenance': provenance,
         'same_count_old_LGB_comparison_available': True, 'source_test_transform_officially_confirmed': False}))
    agb_unchanged = None
    if supported:
        fused = .5*means['future']+.5*np.mean(old_group(cfg, 'gru', 'future'), axis=0)
        if selected[1] == 'F0':
            np.testing.assert_array_equal(fused[:, 1], original_csv[:, 1])
            agb_unchanged = True
        old_index = read_json(best/'manifest.json')['files']
        gru = {name: h for name, h in old_index.items() if name.startswith('gru_history40_seed') and name.endswith('/best_profile.pt')}
        candidates.append(checked_csv(candidate_dir/'CarbonGlobe_V33_targetwise_LGB3_GRU3_CG52814_R2initial_nonnegative.csv', fused, sample,
            {'purpose': '50%新LightGBM三次平均＋50%原GRU三次平均，固定权重',
             'model_provenance': {'new_LGB': provenance, 'original_GRU': gru},
             'weight_files_count': 9, 'AGB_exactly_unchanged_from0088_if_F0_selected': agb_unchanged,
             'source_test_transform_officially_confirmed': False}))
    else:
        candidates.append(checked_csv(candidate_dir/'CarbonGlobe_V33_F0_old_single_seed26_CG52814_R2initial_nonnegative.csv', old_group(cfg, 'lgb', 'future')[0], sample,
            {'purpose': '重复未获支持时保留的旧同种子独立对照', 'source_archive': cfg['old_full_archive']}))
    result = {'finished_at': now(), 'selection': selection, 'seeds_completed': seeds, 'replication_checks': checks,
        'replication_direction_support_all_seeds': supported, 'runs': runs, 'comparisons': comparisons,
        'candidates': candidates, 'original0088_future_reconstructed_exact': True,
        'AGB_fused_equals_original0088': agb_unchanged, 'uploaded': False,
        'quota_status': 'check_Kaggle_page_before_manual_upload; no automated submission',
        'source_preservation': verify_references(suite, cfg)}
    write_json(suite/'tree_final.json', result)
    lines = ['# V3.3树模型阶段结果', '', f"完成时间：{result['finished_at']}。", '',
        f"树高输入选择：{selected[0]}；AGB输入选择：{selected[1]}。", '',
        'F0=原30项；F1=105项；F2=105项加林龄参考；F4=30项加林龄参考。', '',
        '所有新正式训练覆盖52,814个训练站点、15林龄和792,210条轨迹，使用完整40年气候摘要。验证338站点，历史检查1,000站点均未训练；历史集合已多次查看。', '',
        '| 输入 | 验证树高MSE | 验证AGB MSE |', '|---|---:|---:|']
    for scheme in ['F0', 'F1', 'F2', 'F4']:
        s = selection['validation_schemes'][scheme]['nonnegative']
        lines.append(f"| {scheme} | {s['height_mse']:.8f} | {s['agb_mse']:.8f} |")
    lines += ['', f"初次分目标组合通过原有资源门槛：{selection['original_resource_gate']['passed']}；完成种子{seeds}；重复方向和分目标检查支持：{supported}。", '',
        '该组合为新登记方案。原V3.2的F2/F3未通过门槛的事实保留；不根据公开分数选输入或改权重。', '',
        '| 对照 | 验证MSE | 历史检查MSE |', '|---|---:|---:|']
    for name, key in [('相同重复数的旧LightGBM', 'same_count_old_LGB'), ('新分目标LightGBM', 'new_LGB'), ('原0.088六成员融合', 'original0088_ensemble'), ('新LightGBM＋旧GRU固定融合', 'new_half_LGB_half_old_GRU_diagnostic')]:
        lines.append(f"| {name} | {comparisons['val'][key]['nonnegative']['score']:.8f} | {comparisons['holdout'][key]['nonnegative']['score']:.8f} |")
    lines += ['', '新融合在没有完成三个种子时属于模型数量不同的诊断比较，不能据此声称严格匹配。AGB误差的站点与林龄分布保存在AGB_error_localization.json，不能由分布直接推断因果。', '',
        '所有候选检查列名、185,130行、ID顺序、唯一ID、非负有限值、源权重和数值回读，预测已在提交尺度。未来真实误差未知，请确认当天额度后手动提交。', '']
    (suite/'树模型阶段报告.md').write_text('\n'.join(lines), encoding='utf-8')
    progress(suite, 'tree_final', 'complete', selected=selected, seeds=seeds, repeat_support=supported, candidates=len(candidates))


def archive(suite, cfg):
    suite = Path(suite)
    tree = read_json(suite/'tree_final.json')
    neural = read_json(suite/'neural/metrics.json')
    if not neural['full_training_completed']:
        raise ValueError('Attention model has not completed full-data training')
    preservation = verify_references(suite, cfg, full=True)
    nn_index = read_json(suite/'neural_source_sha256.json')
    for rel, expected in nn_index.items():
        if sha256(suite/'neural_source'/rel) != expected:
            raise ValueError('Neural stage frozen source changed')
    markers = list((suite/'models').glob('*/*_fit.json'))
    count = len(markers)
    resource_gate = selection = tree['selection']
    expected = 2+len(selection['repeat_seeds'])*sum(s != 'F0' for s in selection['selected'])
    if count != expected:
        raise ValueError('Full regressor count differs from authorized queue')
    candidates = tree['candidates']+neural.get('candidates', [])
    result = {'completed_at': now(), 'tree': tree, 'neural': neural, 'new_tree_regressors': count,
        'expected_new_tree_regressors': expected, 'neural_models_trained': 1,
        'candidates': candidates, 'source_preservation': preservation, 'uploaded': False,
        'figures_created': 0, 'stacking_trained': False}
    write_json(suite/'完整实验结果.json', result)
    lines = ['# V3.3完整执行结果', '', f"完成时间：{result['completed_at']}。", '',
        f"本轮完成{count}个新的全量树回归器和1个全量林龄注意力网络。树高/AGB输入选择、重复检查及文件见树模型阶段报告.md；网络结构和逐轮结果见林龄注意力网络报告.md。", '',
        f"网络最佳轮次：{neural['best_epoch']}；验证MSE={neural['validation']['nonnegative']['score']:.8f}，历史检查MSE={neural['historical']['nonnegative']['score']:.8f}。", '',
        f"网络通过预先登记的保留门槛：{neural['retention_gate']['passed']}。这是一个新结构的完整测试，不构成对注意力机制单独作用的严格消融。", '',
        '全量范围始终为52,814个训练站点、15种林龄和完整40年气候信息；验证与历史检查站点不参与训练。原数据、原0.088版本和V3.2封存模型保留。', '',
        f"候选CSV共{len(candidates)}份，均有逐行核验与源权重记录。新模型没有线上分数。请先确认额度，再手动提交。", '',
        '没有上传数据、自动提交、推送GitHub或训练二层融合；按要求没有制作消融图。', '']
    (suite/'完整实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    release = Path(cfg['project'])/'artifacts/releases'/('V33_targetwise_age_attention_'+cfg['run_id'])
    release.mkdir(parents=True, exist_ok=True)
    files = {}
    for source in sorted(suite.rglob('*')):
        if not source.is_file():
            continue
        rel = source.relative_to(suite)
        if rel.parts[0] in ['derived', 'logs'] or source.name.endswith(('.lock', '.tmp', '.lockrecord')):
            continue
        if source.name in ['queue_state.json', 'worker_progress.json', '训练进度.md', 'archive_record.json', 'last.pt']:
            continue
        if source.name.endswith('_progress.json'):
            continue
        dest = release/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(source)
        if dest.exists() and sha256(dest) != digest:
            raise ValueError('Different file already exists in new release: '+str(rel))
        if not dest.exists():
            shutil.copy2(source, dest)
        if sha256(dest) != digest:
            raise ValueError('Release copy checksum mismatch')
        files[rel.as_posix()] = digest
    write_json(release/'manifest.json', {'created_at': now(), 'files': files,
        'original_data_not_copied': True, 'derived_dense_features_not_copied': True,
        'mutable_last_checkpoint_preserved_in_workspace': True})
    for name, source in [('v33_full_training_results_2026-10-30.md', suite/'完整实验报告.md'),
                         ('v33_full_training_results_2026-10-30.json', suite/'完整实验结果.json')]:
        dest = Path(cfg['project'])/'docs'/name
        if dest.exists() and sha256(dest) != sha256(source):
            raise ValueError('Existing project result file differs; preserving it')
        if not dest.exists():
            shutil.copy2(source, dest)
    write_json(suite/'archive_record.json', {'completed_at': now(), 'archive': str(release),
        'files_copied_and_verified': len(files), 'manifest_sha256': sha256(release/'manifest.json'),
        'new_tree_regressors': count, 'neural_models': 1, 'uploaded': False})
    progress(suite, 'archive', 'complete', archive=str(release), files=len(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--operation', choices=['prepare', 'hybrid', 'fit', 'select', 'tree_final', 'archive'], required=True)
    parser.add_argument('--scheme', choices=['F1', 'F2', 'F4'])
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--target-index', type=int, default=0)
    args = parser.parse_args()
    cfg = read_json(args.suite/'config.json')
    if args.operation == 'fit':
        base.fit(args.suite, cfg, args.scheme, args.seed, None, args.target_index)
    else:
        globals()[args.operation](args.suite, cfg)
