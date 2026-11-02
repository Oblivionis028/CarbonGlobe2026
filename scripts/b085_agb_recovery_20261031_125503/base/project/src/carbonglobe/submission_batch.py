"""Five fixed candidates from already trained CG models; no upload operations."""
from __future__ import annotations
import csv
import gc
import hashlib
import itertools
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
import torch
from .core import AGES, PROJECT, SCALE, SCENARIOS, load_config, metric, now, read_json, sha256, source_fingerprint, write_json
from .data import climate_summary, combine_features, zip_memmap
from .submission import validate_file, review_forecast_distribution
from .v2 import TemporalGRU, normalize_initial

SPECS = [
    ('S1', 'V1_LightGBM', '扩大数据后的V1 LightGBM', '验证扩大历史训练数据的效果'),
    ('S2', 'V2_recursive', 'V2逐年预测', '检查逐年预测在未来情景中的表现'),
    ('S3', 'V2_direct', 'V2直接预测', '与逐年预测比较'),
    ('S4', 'V2_mean', 'V2两组各占一半', '检查两种V2预测取平均是否更稳'),
    ('S5', 'family_mean', 'V1与V2综合各占一半', '检查树模型与神经网络能否互相补充'),
]


def candidate_values(raw):
    if set(raw) != {'v1', 'direct', 'recursive'}:
        raise ValueError('Expected the three named base models')
    values = {k: np.asarray(v, dtype='float64') for k, v in raw.items()}
    shape = values['v1'].shape
    if len(shape) != 2 or shape[1] != 2 or not shape[0]:
        raise ValueError('Expected nonempty (rows, two targets) predictions')
    if any(v.shape != shape or not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Unaligned or nonfinite base predictions')
    clipped = {k: np.maximum(v, 0.) for k, v in values.items()}
    v2_mean = .5 * clipped['direct'] + .5 * clipped['recursive']
    return {'S1': clipped['v1'], 'S2': clipped['recursive'], 'S3': clipped['direct'],
            'S4': v2_mean, 'S5': .5 * clipped['v1'] + .5 * v2_mean}


def sample_ids(n_sites):
    for scenario in SCENARIOS:
        for site in range(n_sites):
            for age in AGES:
                yield f'{scenario}_{site}_{int(age)}'


def write_candidate(path, values, sample_path):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Existing candidate preserved: ' + str(path))
    temporary = path.with_suffix('.csv.tmp')
    with Path(sample_path).open(newline='', encoding='utf-8-sig') as reference, temporary.open('w', newline='', encoding='utf-8') as stream:
        reader, writer = csv.DictReader(reference), csv.writer(stream)
        if reader.fieldnames != ['id', 'height', 'agb']:
            raise ValueError('Unexpected reference columns')
        writer.writerow(['id', 'height', 'agb'])
        for index, (identifier, row) in enumerate(itertools.zip_longest(sample_ids(6171), reader)):
            if row is None or identifier is None or row['id'] != identifier or index >= len(values):
                raise ValueError('Reference id alignment differs from scenario/site/age order')
            writer.writerow([identifier, repr(float(values[index, 0])), repr(float(values[index, 1]))])
        if index + 1 != len(values):
            raise ValueError('Prediction row count differs from reference')
    temporary.replace(path)
    return validate_file(path, sample_path, expected_rows=185130)


def load_models(v1_run, v2_run, stats_path, device):
    import lightgbm as lgb
    v1_metrics, v2_metrics = read_json(v1_run / 'metrics.json'), read_json(v2_run / 'metrics.json')
    models = {'v1': [lgb.Booster(model_file=str(v1_run / (name + '.txt'))) for name in ['height', 'agb']]}
    hashes = {}
    for name in ['height', 'agb']:
        path = v1_run / (name + '.txt')
        if sha256(path) != v1_metrics['model_sha256'][path.name]:
            raise ValueError('V1 model differs from completed training record')
        hashes['v1/' + path.name] = sha256(path)
    for mode in ['direct', 'recursive']:
        path = v2_run / ('best_' + mode + '.pt')
        if sha256(path) != v2_metrics['results'][mode]['model_sha256']:
            raise ValueError('V2 model differs from completed training record')
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = TemporalGRU(checkpoint['monthly_hidden'], checkpoint['annual_hidden']).to(device)
        model.load_state_dict(checkpoint['state_dict']); model.eval()
        models[mode] = model
        hashes['v2/' + path.name] = sha256(path)
    hashes['v2/normalization.npz'] = sha256(stats_path)
    return models, hashes


@torch.inference_mode()
def forecast_block(models, climate_raw, initial_raw, stats, device):
    features = combine_features(climate_summary(climate_raw), initial_raw)
    v1 = np.stack([model.predict(features, num_threads=4) for model in models['v1']], 1)
    z, base = normalize_initial(initial_raw.reshape(-1, 7), stats)
    climate = torch.as_tensor(np.array(climate_raw, dtype='float32'), device=device)
    xm, xs = [torch.as_tensor(stats[key], device=device) for key in ['x_mean', 'x_std']]
    climate = (climate - xm) / (xs + 1e-10)
    initial = torch.as_tensor(z, device=device)
    initial_scaled = torch.as_tensor(base, device=device)
    ages = torch.as_tensor(np.tile(AGES, len(initial_raw)).astype('float32'), device=device)
    values = {'v1': v1}
    for mode in ['direct', 'recursive']:
        pieces = []
        for start in range(0, len(initial), 256):
            rows = torch.arange(start, min(start + 256, len(initial)), device=device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = models[mode](climate[rows // 15], initial[rows], initial_scaled[rows], ages[rows], mode)
            pieces.append(pred[:, -1].float().cpu().numpy())
        values[mode] = np.concatenate(pieces)
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite complete future prediction')
    return values


def distribution(values):
    values = np.asarray(values, dtype='float64')
    return {'rows': len(values), 'mean': values.mean(0).tolist(), 'min': values.min(0).tolist(),
            'max': values.max(0).tolist(), 'zero_fraction': (values == 0).mean(0).tolist(),
            'negative_fraction': (values < 0).mean(0).tolist(),
            'quantiles_01_50_99': np.quantile(values, [.01, .5, .99], axis=0).tolist()}


def progress(output, package, stage, **details):
    record = {'updated_at': now(), 'package': str(package), 'stage': stage, **details}
    write_json(output / '五份提交_准备进度.json', record)
    print(f'{stage}: {details}', flush=True)


def prepare(output):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    stamp = now().replace('-', '').replace(':', '').split('+')[0].replace('T', '_')
    package = PROJECT / 'artifacts/releases' / ('CG52814_five_candidates_' + stamp)
    package.mkdir(parents=True, exist_ok=False)
    v1_run = PROJECT / 'artifacts/runs/20261026_101258_559556_v1_cg_52814'
    v2_run = PROJECT / 'artifacts/runs/20261026_101258_559556_v2_cg_52814'
    config = load_config(v2_run / 'config.json')
    cache = Path(read_json(v2_run / 'protocol.json')['cache'])
    stats_path = v2_run / 'normalization.npz'
    if sha256(stats_path) != sha256(cache / 'stats.npz'):
        raise ValueError('V2 copied normalization differs from its training cache')
    source_before, source_records = source_fingerprint(config)
    if source_before != read_json(v2_run / 'source_unchanged.json')['after']:
        raise ValueError('Historical source metadata changed since training')
    for run in [v1_run, v2_run]:
        source_hashes = read_json(run / 'source_sha256.json')
        for relative in ['src/carbonglobe/core.py', 'src/carbonglobe/data.py', 'src/carbonglobe/v2.py']:
            if sha256(PROJECT / relative) != source_hashes[relative]:
                raise ValueError('Inference implementation differs from saved training source: ' + relative)
    original_first = PROJECT / 'artifacts/releases/V1.0.1_LightGBM_nonnegative_20261025'
    first_manifest = read_json(original_first / 'manifest.json')
    for relative, digest in first_manifest['files'].items():
        if sha256(original_first / relative) != digest:
            raise ValueError('Original first-submission archive changed')
    torch.set_num_threads(2); torch.manual_seed(config['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable for saved V2 models')
    device = 'cuda'
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    return prepare_with_stats(output, package, v1_run, v2_run, config, cache, stats_path,
                              source_before, source_records, original_first, first_manifest, device)


def prepare_with_stats(output, package, v1_run, v2_run, config, cache, stats_path,
                       source_before, source_records, original_first, first_manifest, device):
    with np.load(stats_path, allow_pickle=False) as archive:
        stats = {name: archive[name] for name in archive.files}
    models, model_hashes = load_models(v1_run, v2_run, stats_path, device)
    started = time.perf_counter()
    row_count = 2 * 6171 * 15
    raw = {mode: np.lib.format.open_memmap(package / (mode + '_raw_scaled.npy'), mode='w+',
                                         dtype='float64', shape=(row_count, 2)) for mode in ['v1', 'direct', 'recursive']}
    inputs = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        path = Path(config['test_dir']) / ('test_' + scenario + '.npz')
        climate, initial = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        if climate.shape != (6171, 40, 12, 136) or initial.shape != (6171, 15, 7) or climate.flags.writeable or initial.flags.writeable:
            raise ValueError('Unexpected or writable future arrays')
        inputs[scenario] = {'archive': str(path), 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns,
                            'initial_sha256': hashlib.sha256(initial.tobytes()).hexdigest(),
                            'input_policy': 'unchanged provided arrays; scenario-specific initial state'}
        last_log = time.perf_counter()
        for start in range(0, 6171, 16):
            end = min(start + 16, 6171)
            values = forecast_block(models, np.array(climate[start:end]), np.array(initial[start:end]), stats, device)
            rows = slice(scenario_index * 6171 * 15 + start * 15, scenario_index * 6171 * 15 + end * 15)
            for mode in raw:
                raw[mode][rows] = values[mode]
            if time.perf_counter() - last_log >= 20:
                progress(output, package, '完整未来预测', scenario=scenario, sites=end, total_sites=6171)
                last_log = time.perf_counter()
        for array in raw.values():
            array.flush()
        progress(output, package, '情景预测完成', scenario=scenario, rows=6171 * 15)
    # Fresh reload and rerun complete small blocks at the beginning, middle and end.
    del models
    gc.collect(); torch.cuda.empty_cache()
    fresh, reloaded_hashes = load_models(v1_run, v2_run, stats_path, device)
    if reloaded_hashes != model_hashes:
        raise ValueError('Model changed during prediction')
    verification = {}
    for scenario_index, scenario in enumerate(SCENARIOS):
        path = Path(config['test_dir']) / ('test_' + scenario + '.npz')
        climate, initial = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        deltas = {mode: 0. for mode in raw}
        for start in [0, 3072, 6160]:
            end = min(start + 16, 6171)
            rerun = forecast_block(fresh, np.array(climate[start:end]), np.array(initial[start:end]), stats, device)
            rows = slice(scenario_index * 6171 * 15 + start * 15, scenario_index * 6171 * 15 + end * 15)
            for mode in raw:
                np.testing.assert_allclose(rerun[mode], raw[mode][rows], rtol=1e-5, atol=1e-6)
                deltas[mode] = max(deltas[mode], float(np.max(np.abs(rerun[mode] - raw[mode][rows]))))
        verification[scenario] = {'sites_checked': 43, 'rows_checked': 645, 'max_scaled_absolute_delta': deltas,
                                  'fresh_model_reload_verified': True}
    del fresh
    gc.collect(); torch.cuda.empty_cache()
    # Apply the very same fixed formulas to held validation predictions and future values.
    historical = {}
    for split, v1_file, v2_file in [('val', 'validation_pred.npy', 'validation_trajectory.npy'),
                                  ('holdout', 'historical_check_pred.npy', 'historical_check_endpoint.npy')]:
        parts = {'v1': np.load(v1_run / v1_file, mmap_mode='r')}
        for mode in ['direct', 'recursive']:
            values = np.load(v2_run / (mode + '_' + v2_file), mmap_mode='r')
            parts[mode] = values[:, -1] if split == 'val' else values
        truth = np.load(cache / (split + '_target.npy'), mmap_mode='r')
        ages = np.tile(AGES, len(truth) // 15)
        historical[split] = {key: metric(values, truth, ages) for key, values in candidate_values(parts).items()}
    future = candidate_values(raw)
    review_reference = np.load(cache / 'val_target.npy', mmap_mode='r')
    candidates = []
    sample = Path(config['test_dir']) / 'sample_submission.csv'
    for key, short, label, purpose in SPECS:
        filename = f'CarbonGlobe_{key}_{short}_CG52814_nonnegative.csv'
        path = package / filename
        checks = write_candidate(path, future[key], sample)
        if checks['negative_count'] != [0, 0]:
            raise ValueError('Candidate still has negative final values')
        # CSV parse back against the actual frozen numeric prediction array.
        with path.open(newline='', encoding='utf-8') as stream:
            parsed = np.array([[float(row['height']), float(row['agb'])] for row in csv.DictReader(stream)])
        np.testing.assert_array_equal(parsed, future[key])
        scenarios = {}
        for scenario_index, scenario in enumerate(SCENARIOS):
            values = future[key][scenario_index * 6171 * 15:(scenario_index + 1) * 6171 * 15]
            review, flags = review_forecast_distribution(values, review_reference)
            scenarios[scenario] = {**distribution(values), 'distribution_review': review,
                                   'review_flags_not_accuracy_estimates': flags}
        item = {'key': key, 'filename': filename, 'label': label, 'purpose': purpose, 'sha256': sha256(path),
                'validation': historical['val'][key], 'historical_check': historical['holdout'][key],
                'technical_checks': checks, 'csv_numeric_roundtrip_exact': True, 'future': scenarios}
        write_json(package / (key + '_checks.json'), item)
        candidates.append(item)
        progress(output, package, '候选文件核验通过', candidate=key, filename=filename)
    pairwise = {}
    for (ka, va), (kb, vb) in itertools.combinations(future.items(), 2):
        pairwise[ka + '_' + kb] = {'scaled_rms_difference': np.sqrt(np.mean((va - vb) ** 2, 0)).tolist(),
                                  'prediction_correlation': [float(np.corrcoef(va[:, j], vb[:, j])[0, 1]) for j in range(2)]}
    if len({item['sha256'] for item in candidates}) != 5:
        raise ValueError('Duplicate candidate CSV contents')
    for relative, digest in first_manifest['files'].items():
        if sha256(original_first / relative) != digest:
            raise ValueError('Old first-submission archive changed')
    source_after, _ = source_fingerprint(config)
    if source_after != source_before:
        raise ValueError('Historical source metadata changed during preparation')
    for scenario, record in inputs.items():
        path = Path(record['archive'])
        if path.stat().st_size != record['size'] or path.stat().st_mtime_ns != record['mtime_ns']:
            raise ValueError('Future input archive metadata changed')
    # Preserve exact saved models, normalization, training metadata and source snapshots.
    for name, run in [('V1', v1_run), ('V2', v2_run)]:
        folder = package / 'frozen_models' / name
        folder.mkdir(parents=True)
        names = ['config.json', 'protocol.json', 'metrics.json', 'source_sha256.json', 'source_unchanged.json']
        names += ['height.txt', 'agb.txt'] if name == 'V1' else ['best_direct.pt', 'best_recursive.pt', 'normalization.npz']
        for filename in names:
            shutil.copy2(run / filename, folder / filename)
        shutil.copytree(run / 'source_snapshot', folder / 'source_snapshot')
    source_dir = package / 'preparation_source'
    source_dir.mkdir()
    for source in [Path(__file__), PROJECT / 'scripts/prepare_submission_batch.py']:
        shutil.copy2(source, source_dir / source.name)
    metadata = {'prepared_at': now(), 'package': str(package), 'rows_per_candidate': row_count,
                'candidates': candidates, 'pairwise_future_prediction_comparison': pairwise,
                'source_runs': {'v1': str(v1_run), 'v2': str(v2_run)}, 'model_sha256': model_hashes,
                'input_sources': inputs, 'historical_source_fingerprint': source_before,
                'original_sources_and_first_archive_unchanged': True, 'fresh_inference_verification': verification,
                'scale': 'all base models already predict height/10.90645 and agb/3.39567; no second division',
                'mixing': 'floor each base model final prediction at zero, then fixed arithmetic means',
                'S4_weights': {'direct': .5, 'recursive': .5},
                'S5_weights': {'v1': .5, 'direct': .25, 'recursive': .25},
                'weights_chosen_before_any_new_public_score': True, 'test_initial_state_policy': 'as_provided',
                'test_initial_state_semantics_confirmed': False, 'historical_check_previously_inspected': True,
                'seconds': time.perf_counter() - started, 'uploaded': False}
    write_json(package / 'preparation.json', metadata)
    guide = make_guide(metadata)
    (package / '五次探索性提交计划.md').write_text(guide, encoding='utf-8')
    manifest = {p.relative_to(package).as_posix(): sha256(p) for p in sorted(package.rglob('*')) if p.is_file()}
    write_json(package / 'manifest.json', {'created_at': now(), 'files': manifest})
    for relative, digest in manifest.items():
        if sha256(package / relative) != digest:
            raise ValueError('New package seal verification failed')
    delivery = output / ('五份提交文件_' + stamp_from_package(package))
    delivery.mkdir(exist_ok=False)
    for candidate in candidates:
        shutil.copy2(package / candidate['filename'], delivery / candidate['filename'])
        if sha256(delivery / candidate['filename']) != candidate['sha256']:
            raise ValueError('Delivery copy differs from frozen candidate')
    shutil.copy2(package / '五次探索性提交计划.md', delivery / '五次探索性提交计划.md')
    write_json(delivery / '五份文件检查结果.json', metadata)
    (delivery / '提交成绩记录.md').write_text(make_score_sheet(candidates), encoding='utf-8')
    zip_path = output / (delivery.name + '.zip')
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(delivery.iterdir()):
            archive.write(path, path.name)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Submission delivery ZIP integrity check failed')
    receipt = {'finished_at': now(), 'delivery': str(delivery), 'package': str(package), 'zip': str(zip_path),
               'zip_sha256': sha256(zip_path), 'candidates': [{k: item[k] for k in ['key', 'filename', 'label', 'sha256', 'validation', 'historical_check']} for item in candidates],
               'all_five_technical_checks_passed': True, 'uploaded': False}
    write_json(output / '五份提交_完成记录.json', receipt)
    (output / '五次探索性提交计划.md').write_text(guide, encoding='utf-8')
    progress(output, package, '全部完成', delivery=str(delivery), zip=str(zip_path))
    return receipt


def stamp_from_package(package):
    return package.name.removeprefix('CG52814_five_candidates_')


def make_guide(metadata):
    lines = ['# 五次探索性提交计划', '', f'准备时间：{metadata["prepared_at"]}。', '',
             '五份CSV已经生成并逐一检查。由用户在Kaggle网页手动上传；这次准备过程没有正式提交或上传数据。先核对网页显示的剩余次数；如果不足五次，将剩余候选留到下一次额度恢复。', '',
             '## 文件与建议顺序', '', '| 顺序 | 模型 | 验证MSE | 历史检查MSE | 要回答的问题 |', '|---|---|---:|---:|---|']
    for item in metadata['candidates']:
        lines.append(f'| {item["key"]} | {item["label"]} | {item["validation"]["score"]:.6f} | {item["historical_check"]["score"]:.6f} | {item["purpose"]} |')
    lines += ['', 'S1与昨天公开榜0.275的LightGBM属于相同建模方案，主要变化是扩大历史训练数据；它最适合先检查扩大覆盖面是否有帮助。S2、S3比较两种神经网络预测方式；S4检查V2两组平均；S5检查不同模型之间的平均。', '',
              'S4为直接组与逐年组各占50%。S5为V1占50%、直接组占25%、逐年组占25%，也就是V1与S4各占一半。所有混合权重在取得本次公开榜成绩前固定，没有依据公开榜反复调整。先将每个基础模型的最终负预测置零，再取平均。', '',
              '## 上传步骤', '',
              '1. 打开本竞赛的提交页面，确认还有可用次数。',
              '2. 按S1至S5顺序逐个上传相应CSV，每次等到状态为Complete后再记录成绩。上传CSV文件本身，ZIP仅供打包保存。',
              '3. 提交说明填写文件编号、CG52814和模型名；在随附的提交成绩记录中保存公开榜分数、名次、时间与文件名。',
              '4. 五次结束后比较公开榜结果与历史检查结果，再决定后续方向。公开榜只有部分未来站点，不能把很小的分差当成可靠结论，也不应根据这五次反复调混合权重。', '',
              '## 已完成的技术检查', '',
              '每份185,130行；列名严格为id、height、agb；编号逐行与官方样例一致，无重复、缺行或多行；数值有限且非负。模型已保存为比赛输出尺度，没有重复除以均值。CSV重新读取后与生成时的数值完全一致。', '',
              '另外重新加载模型，对两个情景的开头、中间和末尾共1,290行做独立推理核对；五份文件校验值互不相同。原始数据只读，首次封存版本的校验未改变。本次模型、代码、配置和文件校验清单独立封存。', '',
              '## 未来预测仍需解释', '', '| 文件 | ssp126树高零值 | ssp126生物量零值 | ssp585树高零值 | ssp585生物量零值 |', '|---|---:|---:|---:|---:|']
    for item in metadata['candidates']:
        low, high = item['future']['ssp126']['zero_fraction'], item['future']['ssp585']['zero_fraction']
        lines.append(f'| {item["key"]} | {low[0]:.2%} | {low[1]:.2%} | {high[0]:.2%} | {high[1]:.2%} |')
    lines += ['', '上表来自全部未来站点，零值包括原始负预测置零后的结果。零值比例不是预测错误率。测试初始状态负值的转换含义尚未确认，仍按原值输入；技术检查通过不能证明未来预测准确。混合能改变预测分布，也不能自动解决输入含义问题。', '',
              '## 怎样看五次成绩', '',
              'S1优于0.275：说明扩大数据后的这套LightGBM在公开未来站点上有改善，但不能确定它解释了原先全部差距。S1改善很小或变差：需要继续检查未来输入差异，不应只增加训练数据或模型大小。', '',
              'S2、S3优于S1：神经网络的历史优势在公开未来站点上也有体现；如果相反，应优先检查其未来初始状态依赖与负预测。S4或S5更好：说明这次固定平均在公开站点上有收益，后续仍需保留独立验证。', '',
              '本地验证与历史检查成绩不能预测公开榜分数。本次只做五份预先确定的候选，不给出未经验证的排行榜成绩承诺。', '',
              '## 对应文件', '']
    for item in metadata['candidates']:
        lines += [f'- {item["key"]}：`{item["filename"]}`；SHA-256：`{item["sha256"]}`。']
    return '\n'.join(lines) + '\n'


def make_score_sheet(candidates):
    lines = ['# 手动提交成绩记录', '', '原首次提交公开榜显示0.275。以下填写本次五份文件的实际结果，未提交的保留空白。', '',
             '| 文件 | 提交时间 | 状态 | 公开榜分数 | 名次 | 备注 |', '|---|---|---|---|---|---|']
    for item in candidates:
        lines.append(f'| {item["key"]} {item["label"]} | | | | | |')
    return '\n'.join(lines) + '\n'
