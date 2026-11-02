"""Single-factor full-data F0 AGB tree: remove only the 72 CO2 summary columns.

The public 0.085 baseline uses three old AGB trees. This experiment uses one new
tree, so its strict scientific control is the original seed26 tree, not the
three-tree ensemble. All candidate heights and the three old GRUs remain fixed.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import lightgbm as lgb
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
BASE_CONFIG = CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json'
CFG = json.loads(BASE_CONFIG.read_text(encoding='utf-8'))
CACHE, OLD, BEST = (Path(CFG[k]) for k in ('cache', 'old_full_archive', 'best_archive'))
AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], dtype='float64')
SEEDS = [20261026, 20261027, 20261028]
REMOVED = np.concatenate([np.arange(8, 32) + block * 136 for block in range(3)])
KEEP = np.setdiff1d(np.arange(446), REMOVED)
assert len(REMOVED) == 72 and len(KEEP) == 374


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9: raise
            time.sleep(.2)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def write_model(model, path, iteration=None):
    path = Path(path)
    temporary = path.with_suffix('.txt.tmp')
    temporary.write_text(model.model_to_string(num_iteration=iteration), encoding='utf-8')
    temporary.replace(path)


def read_model(path):
    return lgb.Booster(model_str=Path(path).read_text(encoding='utf-8'))


def features(data, index, remove=True):
    index = np.asarray(index, dtype='int64')
    scalar = index.ndim == 0
    rows = index.reshape(-1)
    result = np.empty((len(rows), 446), dtype='float64')
    result[:, :416] = data['x'][rows]
    result[:, 416:] = data['profile'][rows // 15]
    if remove: result = result[:, KEEP]
    if not np.isfinite(result).all(): raise ValueError('Nonfinite tree features')
    return result[0] if scalar else result


class FullSequence(lgb.Sequence):
    batch_size = 4096
    def __init__(self, data):
        self.data, self.max_read = data, 0
    def __len__(self):
        return len(self.data['x'])
    def __getitem__(self, index):
        if isinstance(index, slice): index = np.arange(*index.indices(len(self)))
        value = features(self.data, index)
        self.max_read = max(self.max_read, 1 if value.ndim == 1 else len(value))
        return value


def data(split):
    if split == 'future':
        initial = np.load(Path(CFG['derived']) / 'future_initial.npy', mmap_mode='r', allow_pickle=False)
        profile = np.concatenate([initial[:, :, 0], initial[:, :, 1]], axis=1).astype('float32')
        return {'x': np.load(Path(CFG['derived']) / 'future_features.npy', mmap_mode='r', allow_pickle=False),
                'profile': profile, 'y': None}
    return {'x': np.load(CACHE / (split + '_features.npy'), mmap_mode='r', allow_pickle=False),
            'profile': np.load(OLD / (split + '_profile.npy'), mmap_mode='r', allow_pickle=False),
            'y': np.load(CACHE / (split + '_target.npy'), mmap_mode='r', allow_pickle=False)}


def predict(model, d, remove, threads):
    result = np.empty(len(d['x']), dtype='float32')
    for first in range(0, len(result), 4096):
        rows = np.arange(first, min(first + 4096, len(result)))
        own = np.asarray(d['x'][rows, 409], dtype='float64') / SCALE[1]
        result[rows] = model.predict(features(d, rows, remove), num_threads=threads) + own
    if not np.isfinite(result).all(): raise ValueError('Nonfinite AGB predictions')
    return result


def score(prediction, truth):
    sq = (np.asarray(prediction, dtype='float64') - np.asarray(truth, dtype='float64')) ** 2
    return {'total_mse': float(sq.mean()), 'height_mse': float(sq[:, 0].mean()), 'AGB_mse': float(sq[:, 1].mean())}


def frozen_inputs(split, verified):
    old_manifest = read(OLD / 'manifest.json')['files']
    best_manifest = read(BEST / 'manifest.json')['files']
    benchmark = read(BEST / 'benchmark.json')
    v33 = Path(benchmark['source_primary_archive'])
    v33_manifest = read(v33 / 'manifest.json')['files']
    def load_checked(root, rel, index):
        path = root / rel
        digest = sha(path)
        if digest != index[rel]: raise ValueError('Changed frozen prediction: ' + str(path))
        verified[str(path)] = digest
        return np.load(path, mmap_mode='r', allow_pickle=False)
    trees, grus, heights = [], [], []
    for seed in SEEDS:
        if split == 'future':
            rel = f'lgb_seed{seed}/profile_future_raw_scaled.npy'
            tree = load_checked(OLD, rel, old_manifest)[:, 1]
            rel = f'gru_history40_seed{seed}/profile_future_raw_scaled.npy'
            gru = load_checked(OLD, rel, old_manifest)
            hp = load_checked(BEST, f'lgb_seed{seed}/profile_future_raw_scaled.npy', best_manifest)[:, 0]
        else:
            rel = f'lgb_seed{seed}/profile_{split}_endpoint.npy'
            tree = load_checked(OLD, rel, old_manifest)[:, 1]
            window = 'validation' if split == 'val' else 'historical_check'
            rel = f'gru_history40_seed{seed}/profile_{window}_trajectory.npy'
            gru = load_checked(OLD, rel, old_manifest)[:, -1]
            rel = f'models/F4_seed{seed}/pooled_height_{split}.npy'
            if rel in v33_manifest:
                hp = load_checked(v33, rel, v33_manifest)
            else:
                hp = load_checked(v33, f'models/F4_seed{seed}/{split}_raw_scaled.npy', v33_manifest)[:, 0]
        trees.append(np.maximum(np.asarray(tree, dtype='float64'), 0.))
        grus.append(np.maximum(np.asarray(gru, dtype='float64'), 0.))
        heights.append(np.maximum(np.asarray(hp, dtype='float64').reshape(-1), 0.))
    gru_mean = np.mean(grus, axis=0)
    height = .5 * np.mean(heights, axis=0) + .5 * gru_mean[:, 0]
    reference = np.stack([height, .5 * np.mean(trees, axis=0) + .5 * gru_mean[:, 1]], axis=1)
    strict = reference.copy()
    strict[:, 1] = .5 * trees[0] + .5 * gru_mean[:, 1]
    return reference, strict, gru_mean[:, 1]


def checked_csv(path, candidate):
    if candidate.shape != (185130, 2) or not np.isfinite(candidate).all() or (candidate < 0).any():
        raise ValueError('Invalid candidate values')
    best_file = Path(CFG['best_csv'])
    sample = Path(CFG['test_dir']) / 'sample_submission.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with best_file.open(encoding='utf-8-sig', newline='') as bf, sample.open(encoding='utf-8-sig', newline='') as sf, path.open('w', encoding='utf-8', newline='') as dest:
        best, samples, writer = csv.DictReader(bf), csv.DictReader(sf), csv.writer(dest)
        if best.fieldnames != samples.fieldnames or best.fieldnames != ['id', 'height', 'agb']: raise ValueError('CSV columns differ')
        writer.writerow(['id', 'height', 'agb'])
        for i in range(185130):
            b, s = next(best), next(samples)
            if b['id'] != s['id'] or float(b['height']) != candidate[i, 0]: raise ValueError('Height or ID differs')
            writer.writerow([s['id'], b['height'], float(candidate[i, 1])])
        if next(best, None) is not None or next(samples, None) is not None: raise ValueError('Extra CSV rows')
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        for i, row in enumerate(reader):
            if float(row['height']) != candidate[i, 0] or float(row['agb']) != candidate[i, 1]: raise ValueError('CSV roundtrip differs')
        if i + 1 != 185130: raise ValueError('CSV row count differs')
    return {'file': str(path), 'sha256': sha(path), 'rows': 185130, 'sample_order_exact': True,
            'height_exactly_best0085': True, 'finite_nonnegative': True, 'CSV_roundtrip_exact': True,
            'scaled_once_no_second_division': True, 'new_tree_members': 1, 'old_GRU_members': 3,
            'tree_weight': .5, 'GRU_weight': .5, 'public_score': None, 'uploaded': False}


def main(args):
    out = Path(args.output).resolve()
    if not out.is_relative_to(CHAT): raise ValueError('Output must remain within the chat workspace')
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    def progress(stage, **details):
        value = {'updated_at': now(), 'stage': stage, 'pid': os.getpid(), 'seconds': time.monotonic() - started, **details}
        write(out / 'progress.json', value)
        print(json.dumps(value, ensure_ascii=True), flush=True)
    if (out / 'results.json').exists():
        old = read(out / 'results.json')
        if old.get('status') == 'complete':
            if sha(out / 'model.txt') != old['model_sha256']: raise ValueError('Completed model hash changed')
            progress('already_complete_verified')
            return
    if not args.preflight_only and any((out / name).exists() for name in ('model.txt', 'last_model.txt', 'history.json')):
        raise RuntimeError('Preserve prior incomplete training artifacts; register a fresh output directory')
    source = out / 'source/no_co2_agb.py'
    source.parent.mkdir(exist_ok=True)
    if source.exists() and sha(source) != sha(__file__): raise ValueError('Preserve the prior frozen source; create a new output')
    if Path(__file__).resolve() != source.resolve(): shutil.copy2(__file__, source)
    source_hash = sha(source)
    old_metrics = read(OLD / 'lgb_seed20261026/metrics.json')
    params = dict(old_metrics['params'])
    if params['num_threads'] != args.threads: raise ValueError('Keep the original 4-thread training setting')
    expected = {'objective': 'regression_l2', 'metric': 'l2', 'learning_rate': .05, 'num_leaves': 63,
                'min_data_in_leaf': 50, 'max_bin': 127, 'feature_fraction': 1., 'bagging_fraction': .9,
                'bagging_freq': 1, 'lambda_l2': 1., 'num_threads': 4, 'verbosity': -1,
                'deterministic': True, 'force_col_wise': True, 'seed': 20261026}
    if params != expected: raise ValueError('Original parameters differ from registered exact control')
    protocol = {'registered_at': now(), 'name': 'F0_AGB_CO2_only_removal', 'train_sites': 52814,
                'ages': AGES.tolist(), 'train_rows': 792210, 'climate_years': 40,
                'input': 'F0 416 base +30 H/AGB profile, remove only 72 CO2 summary positions',
                'old_width': 446, 'new_width': 374, 'removed_zero_based_columns': REMOVED.tolist(),
                'kept_columns': KEEP.tolist(), 'label': 'year40 AGB /3.39567 minus initial AGB /3.39567',
                'prediction': 'tree residual plus known initial AGB /3.39567',
                'prediction_storage': 'float32, identical to original F0 predictions before clipping',
                'parameters': params, 'round_cap': 1500, 'validation_early_stop': 100,
                'strict_control': 'same seed26 old F0 AGB tree, same oldGRU3 and height in both combinations',
                'scored0085_comparison_limitation': 'new single tree versus old three trees; cannot attribute that difference solely to CO2 removal',
                'history_advisory_gate': 'new versus strict same-seed control AGB MSE no more2pct worse on both retained sets; not a future-accuracy guarantee',
                'candidate_created_even_if_advisory_gate_fails': True,
                'previously_inspected_validation_and_historical_check': True,
                'selection': '338-site raw residual MSE only; no holdout or public scores select rounds',
                'no_new_data_or_initial_inverse_changes': True, 'initial_R2_officially_confirmed': False,
                'no_automatic_upload_or_submission': True, 'source_sha256': source_hash}
    protocol_file = out / 'protocol.json'
    if not protocol_file.exists(): write(protocol_file, protocol)
    elif read(protocol_file)['source_sha256'] != source_hash: raise ValueError('Protocol source differs')
    write(out / 'execution_config.json', {'paths': CFG, 'protocol': str(protocol_file), 'threads': args.threads})
    try:
        verified = {}
        old_path = OLD / 'lgb_seed20261026/profile_agb.txt'
        old_manifest = read(OLD / 'manifest.json')['files']
        if sha(old_path) != old_manifest['lgb_seed20261026/profile_agb.txt']: raise ValueError('Old model hash differs')
        verified[str(old_path)] = sha(old_path)
        old_model = read_model(old_path)
        io_dir = out / '中文读写核查'
        io_dir.mkdir(exist_ok=True)
        write_model(old_model, io_dir / '原模型只读重载副本.txt')
        control_replay = {}
        for split in ('val', 'holdout'):
            d = data(split)
            reproduced = predict(old_model, d, False, 1)
            stored_path = OLD / f'lgb_seed20261026/profile_{split}_endpoint.npy'
            if sha(stored_path) != old_manifest[f'lgb_seed20261026/profile_{split}_endpoint.npy']: raise ValueError('Old prediction hash differs')
            saved = np.load(stored_path, mmap_mode='r')[:, 1]
            np.testing.assert_array_equal(reproduced, saved)
            probe = np.arange(256)
            np.testing.assert_array_equal(old_model.predict(features(d, probe, False), num_threads=1),
                                          read_model(io_dir / '原模型只读重载副本.txt').predict(features(d, probe, False), num_threads=1))
            control_replay[split] = {'rows': len(reproduced), 'old_seed26_AGB_raw_float32_exact': True,
                                     'max_abs_difference': float(np.max(np.abs(reproduced - saved)))}
            if features(d, probe).shape != (256, 374): raise ValueError('Removed feature width differs')
        write(out / 'preflight.json', {'checked_at': now(), 'control_replay': control_replay,
                                      'unicode_model_write_read_exact': True, 'new_training': False})
        progress('old_control_reproduced_exactly', control_replay=control_replay)
        if args.preflight_only:
            write(out / 'state.json', {'status': 'preflight_complete_no_training', 'updated_at': now()})
            return
        metadata = read(CACHE / 'metadata.json')
        all_ids = []
        for split, count in (('train', 52814), ('val', 338), ('holdout', 1000)):
            for suffix in ('ids.npy', 'features.npy', 'target.npy'):
                path = CACHE / (split + '_' + suffix)
                digest = sha(path)
                if digest != metadata['sha256'][path.name]: raise ValueError('Cache hash changed: ' + path.name)
                verified[str(path)] = digest
            profile = OLD / (split + '_profile.npy')
            if sha(profile) != old_manifest[profile.name]: raise ValueError('Initial profile hash changed')
            verified[str(profile)] = sha(profile)
            ids = np.load(CACHE / (split + '_ids.npy'), mmap_mode='r')
            assert len(ids) == count
            all_ids.append(np.array(ids))
            d = data(split)
            assert d['x'].shape == (count * 15, 416) and d['profile'].shape == (count, 30)
            assert all(not a.flags.writeable for a in d.values())
        if len(np.unique(np.concatenate(all_ids))) != 54152: raise ValueError('Site overlap')
        write(out / 'input_checks.json', {'checked_at': now(), 'verified_files': verified, 'all_data_readonly': True,
                                          'splits_disjoint': True, 'all792210_rows': True})
        train, val = data('train'), data('val')
        labels = np.asarray(train['y'][:, 1], dtype='float64') - np.asarray(train['x'][:, 409], dtype='float64') / SCALE[1]
        vy = np.asarray(val['y'][:, 1], dtype='float64') - np.asarray(val['x'][:, 409], dtype='float64') / SCALE[1]
        sequence = FullSequence(train)
        training = lgb.Dataset(sequence, label=labels, params=params)
        validation = lgb.Dataset(features(val, np.arange(5070)), label=vy, reference=training, params=params)
        if (out / 'last_model.txt').exists() and not (out / 'model.txt').exists():
            raise RuntimeError('Partial checkpoint preserved; register a new output for explicit restart')
        history, checkpoint_at, reported_at = [], [time.monotonic()], [0.]
        def callback(env):
            iteration = env.iteration + 1
            row = {'iteration': iteration, 'validation_residual_mse': float(env.evaluation_result_list[0][2]),
                   'seconds': time.monotonic() - started}
            history.append(row)
            if iteration == 1 or time.monotonic() - reported_at[0] > 25:
                write(out / 'history.json', history)
                progress('training', **row, round_cap=1500, training_rows=792210, input_features=374)
                reported_at[0] = time.monotonic()
            if time.monotonic() - checkpoint_at[0] > 120:
                write_model(env.model, out / 'last_model.txt', iteration)
                checkpoint_at[0] = time.monotonic()
        callback.order = 20
        progress('constructing_full_dataset', rows=len(sequence), features=374)
        model = lgb.train(params, training, num_boost_round=1500, valid_sets=[validation],
                          callbacks=[lgb.early_stopping(100, verbose=False), callback])
        assert training.num_data() == 792210
        max_read = sequence.max_read
        write_model(model, out / 'model.txt', model.best_iteration)
        write(out / 'history.json', history)
        original_probe = model.predict(features(val, np.arange(256)), num_threads=4)
        loaded = read_model(out / 'model.txt')
        np.testing.assert_array_equal(original_probe, loaded.predict(features(val, np.arange(256)), num_threads=4))
        del training, validation, labels, vy, sequence, train, val, model
        gc.collect()
        comparisons = {}
        for split in ('val', 'holdout'):
            d = data(split)
            p = predict(loaded, d, True, 4)
            np.save(out / (split + '_tree_raw_scaled.npy'), p, allow_pickle=False)
            reference, strict, grus = frozen_inputs(split, verified)
            candidate = reference.copy()
            candidate[:, 1] = .5 * np.maximum(np.asarray(p, dtype='float64'), 0.) + .5 * grus
            np.testing.assert_array_equal(candidate[:, 0], reference[:, 0])
            old_single = np.load(OLD / f'lgb_seed20261026/profile_{split}_endpoint.npy', mmap_mode='r')[:, 1]
            truth = np.asarray(d['y'], dtype='float64')
            row = {'baseline0085_tree3_GRU3': score(reference, truth),
                   'strict_old_seed26_tree1_GRU3': score(strict, truth),
                   'new_noCO2_seed26_tree1_GRU3': score(candidate, truth),
                   'strict_tree_AGB_MSE': float(np.mean((np.maximum(np.asarray(old_single, dtype='float64'), 0.) - truth[:, 1]) ** 2)),
                   'new_tree_AGB_MSE': float(np.mean((np.maximum(np.asarray(p, dtype='float64'), 0.) - truth[:, 1]) ** 2)),
                   'height_exact': True, 'raw_negative_fraction': float(np.mean(p < 0))}
            row['AGB_relative_change_vs_strict'] = row['new_noCO2_seed26_tree1_GRU3']['AGB_mse'] / row['strict_old_seed26_tree1_GRU3']['AGB_mse'] - 1
            comparisons[split] = row
            np.save(out / (split + '_candidate.npy'), candidate, allow_pickle=False)
        gate = all(r['AGB_relative_change_vs_strict'] <= .02 for r in comparisons.values())
        progress('historical_evaluation_complete', historical_advisory_gate=gate, comparisons=comparisons)
        future_hashes = read(Path(CFG['derived_suite']) / 'derived_sha256.json')
        for name in ('future_features.npy', 'future_initial.npy'):
            path = Path(CFG['derived']) / name
            if sha(path) != future_hashes[name]: raise ValueError('Future cache changed')
            verified[str(path)] = future_hashes[name]
        d = data('future')
        p = predict(loaded, d, True, 4)
        np.save(out / 'future_tree_raw_scaled.npy', p, allow_pickle=False)
        reference, strict, grus = frozen_inputs('future', verified)
        candidate = reference.copy()
        candidate[:, 1] = .5 * np.maximum(np.asarray(p, dtype='float64'), 0.) + .5 * grus
        np.save(out / 'future_strict_old_seed26_control.npy', strict, allow_pickle=False)
        np.save(out / 'future_candidate.npy', candidate, allow_pickle=False)
        csv_path = out / 'candidates/CarbonGlobe_NC1_AGB_noCO2_seed26_keep0085height_CG52814_R2initial_nonnegative.csv'
        check = checked_csv(csv_path, candidate)
        check['historical_advisory_gate'] = gate
        write(out / 'candidate_checks.json', check)
        if sha(source) != source_hash or sha(__file__) != source_hash: raise ValueError('Running source changed')
        result = {'status': 'complete', 'finished_at': now(), 'seconds': time.monotonic() - started,
                  'protocol': protocol, 'comparisons': comparisons, 'historical_advisory_gate': gate,
                  'candidate': check, 'train_rows': 792210, 'train_sites': 52814, 'train_ages': 15, 'years': 40,
                  'best_iteration': loaded.current_iteration(), 'largest_sequence_read': max_read,
                  'model_sha256': sha(out / 'model.txt'), 'reload_exact': True,
                  'verified_files': verified, 'public_score': None, 'uploaded': False,
                  'single_tree_vs_old_three_tree_is_not_a_strict_feature_ablation': True}
        write(out / 'results.json', result)
        report = ['# 全量AGB树：仅移除CO2摘要', '', '完成时间：' + result['finished_at'], '',
                  '保留52,814训练站点、15林龄、完整40年输入和792,210行终点任务。只从F0的446项中删除72项CO2统计，保留374项。目标、超参数、种子20261026与原树相同。', '',
                  '严格对照为旧seed26单树，新旧两组都与同样三个旧GRU各占50%，树高逐值保留0.085。当前0.085的AGB树分支原本平均了三棵树，不能把单树对三树差异全部归因于删除CO2。', '',
                  '| 集合 | 旧同种子单树组合MSE | 新无CO2单树组合MSE | AGB相对变化 |', '|---|---:|---:|---:|']
        for split, row in comparisons.items():
            report.append(f"| {split} | {row['strict_old_seed26_tree1_GRU3']['total_mse']:.8f} | {row['new_noCO2_seed26_tree1_GRU3']['total_mse']:.8f} | {row['AGB_relative_change_vs_strict']:.2%} |")
        report += ['', '历史不劣于2%的参考条件：' + str(gate), '', '该条件不证明未来准确率。历史检查集合此前已多次使用，不是新盲测。模型没有修改未来环境数值，也没有确认R2公式的官方含义。', '',
                   '候选已完整检查，公开成绩未知，没有自动上传或提交：', '', str(csv_path), '',
                   'LightGBM若在断点后中断，应保留目录并登记新运行重新开始，不声称可以精确接续随机训练。', '']
        (out / '实验报告.md').write_text('\n'.join(report), encoding='utf-8')
        manifest = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json', 'progress.json', 'state.json')}
        write(out / 'manifest.json', {'created_at': now(), 'files': manifest, 'uploaded': False})
        write(out / 'state.json', {'status': 'complete', 'finished_at': now()})
        progress('complete', historical_advisory_gate=gate, candidate=str(csv_path))
    except Exception as error:
        write(out / 'failure.json', {'failed_at': now(), 'status': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
        write(out / 'state.json', {'status': 'failed', 'stopped_at': now()})
        progress('failed', error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--preflight-only', action='store_true')
    main(parser.parse_args())
