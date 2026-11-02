"""Checked predictions and predeclared equal blending, without public-score fitting."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .core import AGES, metric, now, sha256
from .profile_data import ARMS, read_json, write_json
from .submission_batch import write_candidate


def reference_predictions(cfg):
    root = Path(cfg['profile_source_archive'])
    expected = read_json(Path(cfg['best_archive']) / 'benchmark.json')['source_manifest_sha256']
    if sha256(root / 'manifest.json') != expected:
        raise ValueError('Reference archive manifest changed')
    manifest = read_json(root / 'manifest.json')['files']
    result = []
    for split in ['future', 'validation', 'historical_check']:
        families = []
        for family in ['lgb_seed', 'gru_history40_seed']:
            parts = []
            for seed in [20261026, 20261027, 20261028]:
                if split == 'future':
                    suffix = 'future_raw_scaled.npy'
                elif family == 'lgb_seed':
                    suffix = 'val_endpoint.npy' if split == 'validation' else 'holdout_endpoint.npy'
                else:
                    suffix = split + '_trajectory.npy'
                rel = f'{family}{seed}/profile_{suffix}'
                if sha256(root / rel) != manifest[rel]:
                    raise ValueError('Reference prediction changed: ' + rel)
                data = np.load(root / rel, mmap_mode='r', allow_pickle=False)
                if data.ndim == 3:
                    data = data[:, -1]
                parts.append(np.maximum(np.asarray(data, dtype='float64'), 0.))
            families.append(np.mean(parts, 0))
        result.append(.5 * families[0] + .5 * families[1])
    return tuple(result)


def report(cfg, suite):
    from .transformer_train import assert_sources
    assert_sources(cfg, suite)
    suite = Path(suite)
    runs = [p for p in sorted(suite.glob('transformer_history40_seed*')) if (p / 'metrics.json').exists()]
    if not runs:
        raise ValueError('No completed Transformer run; no candidate may be produced')
    output = Path(cfg['output']) / 'V3提交候选'
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg['cache'])
    truth = np.load(cache / 'val_target.npy', mmap_mode='r')
    held = np.load(cache / 'holdout_target.npy', mmap_mode='r')
    groups = {}
    for count in [1, 3]:
        if len(runs) < count:
            continue
        for arm in ARMS:
            arrays = []
            for suffix in ['future_raw_scaled.npy', 'validation_trajectory.npy', 'historical_check_trajectory.npy']:
                parts = []
                for root in runs[:count]:
                    p = np.load(root / (arm + '_' + suffix), mmap_mode='r', allow_pickle=False)
                    if p.ndim == 3:
                        p = p[:, -1]
                    parts.append(np.maximum(np.asarray(p, dtype='float64'), 0.))
                arrays.append(np.mean(parts, 0))
            groups[f'TF_{arm}_n{count}'] = arrays
    baseline = reference_predictions(cfg)
    for key, arrays in list(groups.items()):
        if key.startswith('TF_profile_'):
            weight = cfg['new_candidate_blend_weight']
            groups[key + '_best0088_equal'] = [weight * a + (1 - weight) * b for a, b in zip(arrays, baseline)]
    candidates = []
    for key, (future, val, hp) in groups.items():
        filename = f'CarbonGlobe_{key}_CG52814_R2initial_nonnegative.csv'
        path = output / filename
        record_path = output / (key + '_checks.json')
        if path.exists():
            existing = read_json(record_path)
            if sha256(path) != existing['technical_checks']['sha256']:
                raise ValueError('Candidate changed after creation')
        else:
            checks = write_candidate(path, future, Path(cfg['test_dir']) / 'sample_submission.csv')
            if checks['negative_count'] != [0, 0]:
                raise ValueError('Negative final candidate')
            with path.open(encoding='utf-8-sig', newline='') as f:
                parsed = np.array([[float(r['height']), float(r['agb'])] for r in csv.DictReader(f)])
            np.testing.assert_array_equal(parsed, future)
            write_json(record_path, {'key': key, 'filename': filename, 'technical_checks': checks,
                'csv_roundtrip_exact': True, 'validation': metric(val, truth, np.tile(AGES, 338)),
                'historical_check': metric(hp, held, np.tile(AGES, 1000)),
                'blend_weight_fixed_before_scores': True, 'public_score': None, 'uploaded': False})
        candidates.append(read_json(record_path))
    result = {'updated_at': now(), 'suite': str(suite), 'completed_runs': len(runs),
              'candidates': candidates, 'reference_public_mse': .088,
              'candidate_public_scores_unknown': True, 'uploaded': False}
    write_json(Path(cfg['output']) / 'V3完整结果.json', result)
    lines = ['# V3训练结果与候选', '', '单模型与同条件单模型比较；三次平均与三次平均比较。另行评价对当前0.088融合的贡献，不能把本地MSE当作未来公开榜成绩。', '',
             '| 候选 | 验证MSE | 历史检查MSE | 公开榜 |', '|---|---:|---:|---|']
    for c in candidates:
        lines.append(f"| {c['key']} | {c['validation']['score']:.8f} | {c['historical_check']['score']:.8f} | 待手动提交 |")
    lines += ['', '输出已缩放；先逐模型将最终负预测置零，再平均。初态处理沿用R2经验公式；历史检查已被查看，不是新的盲测。固定融合权重为新Transformer与当前最佳各占一半，未按公开榜搜索。', '']
    (Path(cfg['output']) / 'V3训练结果.md').write_text('\n'.join(lines), encoding='utf-8')
    return result
