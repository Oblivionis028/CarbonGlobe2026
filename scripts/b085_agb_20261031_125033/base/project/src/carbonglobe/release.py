"""Freeze a manually submitted, nonnegative LightGBM candidate locally."""
from __future__ import annotations
import csv
from itertools import zip_longest
from pathlib import Path
import shutil
import numpy as np

from .core import AGES, SCALE, SCENARIOS, PROJECT, metric, now, read_json, sha256, source_fingerprint, write_json
from .data import load_split, climate_summary, combine_features, zip_memmap
from .submission import validate_file, review_forecast_distribution

RELEASE_ID = 'V1.0.1_LightGBM_nonnegative_20261025'
SUBMISSION_NAME = 'CarbonGlobe_V1.0.1_LightGBM_nonnegative.csv'
SOURCE_RUN = '20261025_185113_677145_v1_lightgbm'
TARGET_NAMES = ['height', 'agb', 'soil', 'lai', 'gpp', 'npp', 'rh']


def nonnegative_copy(source, destination):
    """Preserve IDs and all nonnegative number strings exactly; no extra scaling."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError('Original and existing candidates must be preserved')
    count, changed = 0, np.zeros(2, dtype=np.int64)
    with source.open(newline='', encoding='utf-8-sig') as src, destination.open('x', newline='', encoding='utf-8') as dst:
        reader, writer = csv.DictReader(src), csv.writer(dst)
        if reader.fieldnames != ['id', 'height', 'agb']:
            raise ValueError('Unexpected source schema')
        writer.writerow(reader.fieldnames)
        for row in reader:
            values = [row['height'], row['agb']]
            for j, value in enumerate(values):
                number = float(value)
                if not np.isfinite(number):
                    raise ValueError('Nonfinite original prediction')
                if number < 0:
                    values[j] = '0'
                    changed[j] += 1
            writer.writerow([row['id'], *values])
            count += 1
    return {'rows': count, 'changed_count': changed.tolist()}


def verify_projection(source, destination):
    changed, total = np.zeros(2, dtype=np.int64), 0
    with Path(source).open(newline='', encoding='utf-8-sig') as a, Path(destination).open(newline='', encoding='utf-8-sig') as b:
        ra, rb = csv.DictReader(a), csv.DictReader(b)
        for old, new in zip_longest(ra, rb):
            if old is None or new is None or old['id'] != new['id']:
                raise ValueError('Projection changed row alignment')
            for j, name in enumerate(['height', 'agb']):
                x, y = float(old[name]), float(new[name])
                if not np.isfinite([x, y]).all() or y != max(x, 0.):
                    raise ValueError('Prediction changed beyond the zero lower bound')
                if x >= 0 and old[name] != new[name]:
                    raise ValueError('Nonnegative value was reformatted or changed')
                changed[j] += x < 0
            total += 1
    return {'rows': total, 'changed_count': changed.tolist(), 'only_negative_values_changed': True,
            'nonnegative_number_strings_preserved': True}


def frozen_models(config, release=None):
    import lightgbm as lgb
    folder = Path(release) / 'model' if release else Path(config['artifact_dir']) / 'runs' / SOURCE_RUN
    return [lgb.Booster(model_file=str(folder / (name + '.txt'))) for name in ['height', 'agb']]


def read_prediction_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    return np.asarray([[float(r['height']), float(r['agb'])] for r in rows], dtype=np.float64)


def distribution_by_scenario_age(values):
    values = np.asarray(values).reshape(2, 6171, 15, 2)
    report = {}
    for s, scenario in enumerate(SCENARIOS):
        report[scenario] = {}
        for a, age in enumerate(AGES):
            x = values[s, :, a]
            report[scenario][str(int(age))] = {'rows': len(x), 'mean': x.mean(0).tolist(),
                'negative_fraction': (x < 0).mean(0).tolist(), 'zero_fraction': (x == 0).mean(0).tolist(),
                'near_zero_nonnegative_fraction': ((x >= 0) & (x < .01)).mean(0).tolist(),
                'quantiles_05_50_95': np.quantile(x, [.05, .5, .95], axis=0).tolist()}
    return report


def freeze(config, deliverables):
    deliverables = Path(deliverables).resolve()
    run = Path(config['artifact_dir']) / 'runs' / SOURCE_RUN
    source = Path(config['artifact_dir']) / 'submissions' / ('DRAFT_' + SOURCE_RUN + '.csv')
    original_meta = read_json(source.with_suffix('.json'))
    if sha256(source) != original_meta['sha256']:
        raise ValueError('Original draft was changed')
    model_meta = read_json(run / 'model.json')
    for name, digest in model_meta['model_hashes'].items():
        if sha256(run / name) != digest:
            raise ValueError('Original model was changed')
    cache = Path(model_meta['cache'])
    fp, _ = source_fingerprint(config)
    if read_json(cache / 'metadata.json')['fingerprint'] != fp:
        raise ValueError('Training-source fingerprint mismatch')
    root = Path(config['artifact_dir']) / 'releases' / RELEASE_ID
    if root.exists():
        raise FileExistsError('Frozen release already exists; verify instead of overwriting')
    root.mkdir(parents=True)
    model_dir = root / 'model'
    model_dir.mkdir()
    for name in ['height.txt', 'agb.txt', 'model.json', 'config.json', 'metrics.json', 'provenance.json']:
        shutil.copy2(run / name, model_dir / name)
    shutil.copytree(run / 'source_snapshot', root / 'training_source')
    processing = root / 'postprocessing_source'
    processing.mkdir()
    for path in [Path(__file__), PROJECT / 'src/carbonglobe/submission.py', PROJECT / 'src/carbonglobe/core.py',
                 PROJECT / 'src/carbonglobe/data.py', PROJECT / 'src/carbonglobe/models.py']:
        shutil.copy2(path, processing / path.name)
    write_json(root / 'processing_config.json', {'release_id': RELEASE_ID, 'created_at': now(),
        'operation': 'max(prediction, 0) for height and agb only',
        'source_draft_sha256': original_meta['sha256'], 'scale_already_applied': SCALE.tolist(),
        'initial_test_state': 'as provided; no inverse normalization and no input clipping',
        'first_submission_seed_is_fixed': 20261025})
    target = root / SUBMISSION_NAME
    nonnegative_copy(source, target)
    projection = verify_projection(source, target)
    test_root = Path(config['test_dir'])
    report = validate_file(target, test_root / 'sample_submission.csv', 185130)
    if report['negative_count'] != [0, 0]:
        raise AssertionError('Negative final output')
    models = frozen_models(config, root)
    val = load_split(cache, 'val')
    reloaded = np.column_stack([m.predict(val['features'], num_threads=config['cpu_threads']) for m in models])
    stored = np.load(run / 'validation_pred.npy', mmap_mode='r')
    np.testing.assert_allclose(reloaded, stored, rtol=2e-7, atol=1e-7)
    if (val['target'] < 0).any():
        raise ValueError('Cannot justify nonnegative projection with negative reference targets')
    raw_score = metric(reloaded, val['target'], val['age'])
    clipped = np.maximum(reloaded, 0.)
    final_score = metric(clipped, val['target'], val['age'])
    if final_score['score'] > raw_score['score'] + 1e-12:
        raise AssertionError('Nonnegative projection unexpectedly worsened reference MSE')
    values = read_prediction_csv(target)
    # Independent re-inference of real competition rows verifies both scaling
    # and the scenario/site/age mapping, beyond a syntactic CSV validator.
    sampled_sites = np.array([0, 123, 2048, 6170])
    sample_errors = {}
    input_records = []
    for si, scenario in enumerate(SCENARIOS):
        archive = test_root / f'test_{scenario}.npz'
        stat = archive.stat()
        x = zip_memmap(archive, 'test_x.npy')
        initial = zip_memmap(archive, 'test_y0.npy')
        if x.flags.writeable or initial.flags.writeable:
            raise AssertionError('Original arrays must be read-only')
        feat = combine_features(climate_summary(x[sampled_sites]), np.array(initial[sampled_sites]))
        prediction = np.maximum(np.column_stack([m.predict(feat, num_threads=config['cpu_threads']) for m in models]), 0.)
        flat = si * 6171 * 15 + (sampled_sites[:, None] * 15 + np.arange(15)).reshape(-1)
        np.testing.assert_allclose(values[flat], prediction, rtol=2e-7, atol=1e-7)
        sample_errors[scenario] = {'sites': sampled_sites.tolist(), 'rows_checked': len(flat),
                                  'max_absolute_scaled_error': float(np.max(np.abs(values[flat] - prediction)))}
        input_records.append({'path': str(archive), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
    review, flags = review_forecast_distribution(values, val['target'])
    train = load_split(cache, 'train')
    low, high = train['target'].min(0), train['target'].max(0)
    outside = ((values < low) | (values > high)).mean(0)
    report.update({'release_id': RELEASE_ID, 'checked_at': now(), 'file': str(target),
        'projection_check': projection, 'validation_raw': raw_score, 'validation_nonnegative': final_score,
        'original_draft_sha256_unchanged': sha256(source) == original_meta['sha256'],
        'model_hashes': model_meta['model_hashes'], 'independent_reinference': sample_errors,
        'normalization_already_applied': SCALE.tolist(), 'no_second_scaling': True,
        'original_data_check': 'read-only mappings; training-source fingerprint unchanged',
        'test_archives_metadata': input_records, 'output_distribution_review': review,
        'heuristic_distribution_flags': flags, 'fraction_outside_historical_training_range': outside.tolist(),
        'technical_checks_passed': True, 'manual_exploratory_candidate': True,
        'future_accuracy_verified': False, 'initial_state_semantics_confirmed': False,
        'input_policy': 'as provided; only final height and agb output negatives replaced with zero',
        'uploaded': False, 'frozen_before_followup_experiments': True})
    write_json(root / 'checks.json', report)
    write_json(root / 'future_distribution.json', distribution_by_scenario_age(values))
    readme = f'''# 首次探索性提交版本

版本：{RELEASE_ID}。保存时间：{now()}。

上传文件：**{SUBMISSION_NAME}**。其他文件用于留档，不必上传。

模型为原有 LightGBM（随机起点 20261025），只把树高和生物量的负预测改为 0。输入未做额外转换；输出已经使用比赛要求的尺度，不能再次归一化。

检查结果：185,130 行，编号与样例逐行一致，无重复编号、空值、无穷值或负输出。冻结模型重新读取验证通过；另抽查两种情景共 120 行，重新推理核对了单位和编号对应。

本地验证 MSE：{raw_score['score']:.9f} → **{final_score['score']:.9f}**，越低越好；不是排行榜分数。共替换 {projection['changed_count'][0]:,} 个树高负预测、{projection['changed_count'][1]:,} 个生物量负预测。

这只是探索性候选。测试初始状态负值的处理公式仍未得到官方确认，本版本按原值使用；负输出归零并不能证明输入解释正确。没有未来真实答案，不能保证排行榜表现。

模型、配置、训练代码、处理代码和文件校验值已保存在本目录。后续实验不会覆盖这个版本。原始草稿保留，未上传 Kaggle。

手动提交：打开比赛页面，选择本 CSV，确认提交。提交说明可填：`V1.0.1 LightGBM seed20261025, nonnegative outputs`。网页如提示先接受规则，按页面要求核对后操作。

提交后把分数、排名和时间记到 `manual_submission_result.md`；不要修改 CSV 中的数值。
'''
    (root / 'README.md').write_text(readme, encoding='utf-8')
    (root / 'manual_submission_result.md').write_text('# 手动提交结果\n\n状态：待用户提交。\n\n提交时间：\n\nKaggle 分数：\n\n当时排名：\n\n备注：\n', encoding='utf-8')
    manifest = {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*'))
                if p.is_file() and p.name != 'manual_submission_result.md'}
    write_json(root / 'manifest.json', {'release_id': RELEASE_ID, 'created_at': now(), 'files': manifest,
        'mutable_files_excluded': ['manual_submission_result.md'],
        'note': 'The submission result record can be updated; model and candidate bytes are frozen'})
    deliverables.mkdir(parents=True, exist_ok=True)
    for src, name in [(target, SUBMISSION_NAME), (root / 'README.md', '首次探索性提交_检查与版本说明.md'),
                      (root / 'checks.json', '首次探索性提交_检查证据.json')]:
        dst = deliverables / name
        if dst.exists() and sha256(dst) != sha256(src):
            raise FileExistsError('An existing deliverable would change')
        shutil.copy2(src, dst)
    print(f'FROZEN_RELEASE={root}', flush=True)
    print(f'MANUAL_SUBMISSION_FILE={deliverables / SUBMISSION_NAME}', flush=True)
    print(f'VALIDATION_NONNEGATIVE={final_score["score"]:.9f}', flush=True)
    return root
