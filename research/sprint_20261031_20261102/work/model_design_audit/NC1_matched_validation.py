"""Read-only extension of the existing, fixed static-match historical subgroups.

Do not edit the original independent_recovery_plan files or train any models.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
OUT = CHAT / 'work/model_design_audit'
RUN = CHAT / 'outputs/NCO2_AGB_full_20261031_173343'
BASE = CHAT / 'work/independent_recovery_plan/matched_site_historical_validation.json'
HELPER = CHAT / 'work/independent_recovery_plan/matched_site_validation.py'
CACHE = Path(r'D:\KAGGLE\CarbonGlobe2026\artifacts\cache\cg_expanded_31ca48c962b56939')
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def run():
    originals = {str(p): sha(p) for p in (BASE, HELPER)}
    same_groups = read(BASE)
    helper = module(HELPER, 'fixed_matched_evaluation')
    runner = module(RUN / 'source/no_co2_agb.py', 'frozen_no_co2_experiment')
    source_result = read(RUN / 'results.json')
    manifest = read(RUN / 'manifest.json')['files']
    assert source_result['status'] == 'complete'
    protocol = {'recorded_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                'question': 'Does completed NC1 show a consistent historical benefit within the pre-existing K-static-matched subgroup?',
                'base_partition': str(BASE), 'base_partition_sha256': originals[str(BASE)],
                'source_completed_experiment': str(RUN),
                'groups_unchanged': True, 'future_labels_accessed': False,
                'models_retrained': False, 'model_input_values_changed': False,
                'historical_sets_previously_inspected': True,
                'static_mapping_not_officially_confirmed': True,
                'cannot_validate_future_climate_or_initial_inverse': True,
                'strict_comparison': 'NC1 tree1+GRU3 versus original seed26 tree1+sameGRU3, height fixed',
                'supplementary_comparison': 'NC1 versus scored0085 tree3+GRU3 changes number of tree members',
                'all15ages_and_full40year_horizon': True,
                'bootstrap_method': 'reuse existing score and paired functions; 2000 site-level draws; descriptive only'}
    results = {'protocol': protocol, 'splits': {}}
    verified = {}
    for split, count in (('val', 338), ('holdout', 1000)):
        ids = np.load(CACHE / (split + '_ids.npy'), mmap_mode='r')
        target = np.asarray(np.load(CACHE / (split + '_target.npy'), mmap_mode='r'), dtype='float64')
        matched_ids = np.asarray(same_groups['splits'][split]['matched_global_site_ids'])
        mask = np.isin(ids, matched_ids)
        assert int(mask.sum()) == same_groups['splits'][split]['matched_sites']
        assert mask.sum() == (50 if split == 'val' else 100)
        ref, strict, _ = runner.frozen_inputs(split, verified)
        candidate_path = RUN / (split + '_candidate.npy')
        assert sha(candidate_path) == manifest[candidate_path.name]
        candidate = np.asarray(np.load(candidate_path, mmap_mode='r'), dtype='float64')
        np.testing.assert_array_equal(candidate[:, 0], ref[:, 0])
        predictions = {'best0085': ref, 'strict_old_seed26_tree1_GRU3': strict,
                       'NC1_noCO2_seed26_tree1_GRU3': candidate}
        groups = {'all': np.ones(count, dtype=bool), 'static_matched_to_K': mask,
                  'other_historical_sites': ~mask}
        item = {'sites': count, 'matched_sites': int(mask.sum()),
                'matched_global_site_ids': matched_ids.tolist(), 'groups': {}}
        for group_index, (group_name, selected) in enumerate(groups.items()):
            item['groups'][group_name] = {}
            for name, prediction in predictions.items():
                row = helper.score(prediction, target, selected)
                row['paired_vs_best0085'] = helper.paired(prediction, ref, target, selected, 20261031 + group_index)
                row['paired_vs_strict_seed26'] = helper.paired(prediction, strict, target, selected, 20261031 + group_index)
                row['AGB_relative_change_vs_strict'] = row['agb_mse'] / helper.score(strict, target, selected)['agb_mse'] - 1
                item['groups'][group_name][name] = row
        for name in predictions:
            g = item['groups']
            weighted = (g['static_matched_to_K'][name]['total_mse'] * mask.sum()
                        + g['other_historical_sites'][name]['total_mse'] * (~mask).sum()) / count
            assert abs(weighted - g['all'][name]['total_mse']) < 1e-12
        original = source_result['comparisons'][split]
        assert abs(item['groups']['all']['NC1_noCO2_seed26_tree1_GRU3']['total_mse']
                   - original['new_noCO2_seed26_tree1_GRU3']['total_mse']) < 1e-12
        assert abs(item['groups']['all']['strict_old_seed26_tree1_GRU3']['total_mse']
                   - original['strict_old_seed26_tree1_GRU3']['total_mse']) < 1e-12
        results['splits'][split] = item
    results['existing_partition_and_helper_unchanged'] = all(sha(p) == d for p, d in originals.items())
    assert results['existing_partition_and_helper_unchanged']
    results['source_prediction_hashes_verified'] = True
    path = OUT / 'NC1_matched_validation.json'
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# NC1：沿用既有空间对应分组的历史检查', '',
             '分组完全沿用此前静态输入对应表：验证集50个、历史检查集100个匹配站点。没有重训、没有改原分组文件，没有使用未来标签。每个站点保留15林龄与完整40年终点。', '',
             '主要比较是同seed26的新旧单树，两个组合均保留同样三个GRU和0.085树高。', '',
             '| 集合 | 分组 | 站点数 | 旧同种子AGB MSE | NC1 AGB MSE | AGB相对变化 | 总MSE差 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for split, record in results['splits'].items():
        for group, models in record['groups'].items():
            nc = models['NC1_noCO2_seed26_tree1_GRU3']
            base = models['strict_old_seed26_tree1_GRU3']
            lines.append(f"| {split} | {group} | {nc['sites']} | {base['agb_mse']:.8f} | {nc['agb_mse']:.8f} | {nc['AGB_relative_change_vs_strict']:+.2%} | {nc['paired_vs_strict_seed26']['paired_total_MSE_difference']:+.8f} |")
    lines += ['', '## 与真正0.085组合的区别', '',
              '上述单因素对照的旧树只有一个成员。与实际0.085的三树组合比较时，匹配验证子组并未更好，不能把严格对照的两个改善误写成两组都超过当前最佳。', '',
              '| 对应子组 | 总MSE相对0.085变化 | 总MSE差的描述性站点重抽样95%区间 |',
              '|---|---:|---|']
    for split, record in results['splits'].items():
        nc = record['groups']['static_matched_to_K']['NC1_noCO2_seed26_tree1_GRU3']
        pair = nc['paired_vs_best0085']
        ci = pair['conditional_site_bootstrap_95pct_MSE_difference']
        lines.append(f"| {split} | {pair['relative_total_MSE_change']:+.2%} | [{ci[0]:+.8f}, {ci[1]:+.8f}] |")
    lines += ['',
              '完整JSON保留对原0.085与严格同种子对照的所有配对差值、站点重抽样描述区间及其他历史站点，避免只呈现有利子组。', '',
              '这些是此前已查看的历史集合。静态来源对应不能验证未来气候、初态还原公式或隐藏未来精度；子组结果不能代替全局事前门槛，也不能单凭一组改善宣称未来会提分。', '']
    (OUT / 'NC1_matched_validation.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'output': str(path), 'AGB_changes_vs_strict': {
        split: {group: models['NC1_noCO2_seed26_tree1_GRU3']['AGB_relative_change_vs_strict']
                for group, models in result['groups'].items()}
        for split, result in results['splits'].items()}}, ensure_ascii=True))


if __name__ == '__main__': run()
