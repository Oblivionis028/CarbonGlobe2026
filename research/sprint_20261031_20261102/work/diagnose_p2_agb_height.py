"""Read-only diagnosis of frozen P2 models, references, and height reuse."""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
SUITE = CHAT/'outputs/P2_年度条件生成_20261031_114535'
ROOT = SUITE/'models/early20_seed20261031'
OUTPUT = Path(sys.argv[1]).resolve()
OUTPUT.mkdir(parents=True, exist_ok=True)
read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
CFG = read(SUITE/'config.json')
sys.path[:0] = [str(SUITE/'source'), str(SUITE/'source/base')]
from v34_common import AGES, SCALE, now, sha256, write_json, source_fingerprint, resources
from carbonglobe.core import metric
from annual_model import AnnualModel

# Import the frozen data functions without entering its training main().
original_arguments = sys.argv
sys.argv = [str(SUITE/'source/annual_run.py'), str(SUITE)]
import annual_run as frozen
sys.argv = original_arguments

import torch


def progress(stage, **details):
    record = {'updated_at': now(), 'stage': stage, **details, 'resources': resources()}
    write_json(OUTPUT/'progress.json', record)
    print(json.dumps(record, ensure_ascii=True), flush=True)


def statistics(values):
    values = np.asarray(values, dtype='float64')
    return {'mean': values.mean(0).tolist(), 'std': values.std(0).tolist(),
            'quantile_01_50_99': np.quantile(values, [.01, .5, .99], axis=0).tolist()}


def endpoint_summary(prediction, truth):
    prediction = np.asarray(prediction, dtype='float64'); truth = np.asarray(truth, dtype='float64')
    error = prediction-truth
    result = metric(prediction, truth)
    result.update(signed_bias=error.mean(0).tolist(), mae=np.abs(error).mean(0).tolist(),
        rmse=np.sqrt((error**2).mean(0)).tolist(), bias_squared_fraction=(error.mean(0)**2/np.maximum((error**2).mean(0), 1e-30)).tolist(),
        zero_fraction=(prediction == 0).mean(0).tolist(), prediction=statistics(prediction), truth=statistics(truth))
    return result


def bootstrap(values):
    # Resample sites with all 15 ages together, rather than treating ages as independent.
    values = np.asarray(values, dtype='float64')
    rng = np.random.default_rng(20261031)
    means = []
    for _ in range(8):
        indices = rng.integers(len(values), size=(250, len(values)))
        means.extend(values[indices].mean(1))
    return {'mean': float(values.mean()), 'site_bootstrap_95pct': np.quantile(means, [.025, .975]).tolist(),
            'site_replicates': 2000, 'spatial_dependence_not_corrected': True,
            'posthoc_diagnostic_not_new_blind_test': True}


def audit_identity():
    p2_manifest = read(Path(CFG['release'])/'manifest.json')['files']
    checked = {}
    for relative in ('config.json', 'source_sha256.json', 'models/early20_seed20261031/best_direct.pt',
                     'models/early20_seed20261031/best_diffusion.pt', 'models/early20_seed20261031/normalization.npz'):
        digest = sha256(SUITE/relative)
        if digest != p2_manifest[relative]: raise ValueError('P2 release/hash mismatch: '+relative)
        checked[str(SUITE/relative)] = digest
    for relative, expected in read(SUITE/'source_sha256.json').items():
        if sha256(SUITE/'source'/relative) != expected: raise ValueError('P2 frozen source changed')
    metadata = read(Path(CFG['cache'])/'metadata.json')
    original, _ = source_fingerprint(CFG)
    if original != metadata['identity']['original_source_fingerprint']: raise ValueError('Original source changed')
    identifiers = []
    for split in ('train', 'val', 'holdout'):
        for suffix in ('ids.npy', 'y.npy', 'target.npy'):
            path = Path(CFG['cache'])/(split+'_'+suffix)
            digest = sha256(path)
            if digest != metadata['sha256'][path.name]: raise ValueError('Cache changed: '+path.name)
            checked[str(path)] = digest
        ids = np.load(Path(CFG['cache'])/(split+'_ids.npy'), mmap_mode='r')
        identifiers.append(np.array(ids))
    if len(np.unique(np.concatenate(identifiers))) != 54152: raise ValueError('Split overlap')
    old_manifest = read(Path(CFG['old_full_archive'])/'manifest.json')['files']
    old = Path(CFG['reference_gru'])
    for file in old.glob('profile*trajectory.npy'):
        relative = file.relative_to(CFG['old_full_archive']).as_posix()
        if sha256(file) != old_manifest[relative]: raise ValueError('Old prediction changed')
        checked[str(file)] = sha256(file)
    history = read(ROOT/'history.json')
    if any(row['train_sites'] != 52814 or row['train_trajectories'] != 792210 or row['years'] != 20 for row in history):
        raise ValueError('Incomplete full-site epoch')
    stats = dict(np.load(ROOT/'normalization.npz', allow_pickle=False))
    np.testing.assert_array_equal(stats['y_std'], np.load(CFG['early_stats'])['y_std'])
    # Interpolator identity on a constant field and independently computed log-age interpolation.
    for start in (0, 20):
        grid = AGES.astype('float64')+start
        constant = np.ones((2, 15, 7), dtype='float32')*3.25
        np.testing.assert_array_equal(frozen.age_reference(constant, start, 20), np.full((2, 15, 20, 7), 3.25, dtype='float32'))
        values = np.broadcast_to(np.log(grid)[None, :, None], (1, 15, 7)).astype('float32')
        actual = frozen.age_reference(values, start, 20)[0, :, :, 0]
        expected = np.log(np.clip(grid[:, None]+np.arange(1, 21)[None], grid[0], grid[-1]))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    # The cache target and the last physical state must agree in their documented scale.
    alignment = {}
    for split in ('val', 'holdout'):
        data = frozen.historical(split)
        target = np.load(Path(CFG['cache'])/(split+'_target.npy'), mmap_mode='r')
        expected = (np.asarray(data['y'][:, :, 40, :2], dtype='float64')/SCALE).reshape(-1, 2)
        np.testing.assert_allclose(target, expected, rtol=1e-6, atol=1e-7)
        alignment[split] = {'max_absolute_target_scale_difference': float(np.max(np.abs(target-expected))),
                            'read_only_maps': all(not value.flags.writeable for value in data.values())}
    record = {'checked_at': now(), 'source_fingerprint': original, 'checked_files': checked,
              'completed_epochs': len(history), 'each_epoch_all_52814sites_15ages': True,
              'age_reference_start0_and20_passed': True, 'label_alignment': alignment,
              'scale': SCALE.tolist(), 'no_original_data_or_frozen_model_mutation': True}
    write_json(OUTPUT/'数据与尺度检查.json', record)
    return record, stats


def algebraic_diagnosis(stats):
    report = {}
    old_dir = Path(CFG['reference_gru'])
    for split, count, window in [('val', 338, 'validation'), ('holdout', 1000, 'historical_check')]:
        data = frozen.historical(split)
        periods = {}
        for prefix, start in [('', 0), ('late_', 20)]:
            label = prefix+window
            initial = np.array(data['y'][:, :, start], dtype='float32')
            reference = frozen.age_reference(initial, start, 20)[:, :, -1, :2].reshape(-1, 2)/SCALE
            truth = np.array(data['y'][:, :, start+20, :2], dtype='float64').reshape(-1, 2)/SCALE
            initial_scaled = initial[:, :, :2].reshape(-1, 2)/SCALE
            old_raw = np.asarray(np.load(old_dir/('profile_'+label+'_trajectory.npy'), mmap_mode='r')[:, -1], dtype='float64')
            old_prediction = np.maximum(old_raw, 0.)
            models = {'reference_only': reference, 'keep_initial': initial_scaled, 'old_GRU': old_prediction}
            for kind in ('direct', 'diffusion'):
                file = ROOT/(kind+'_'+label+'_endpoint.npy')
                relative = file.relative_to(SUITE).as_posix()
                if sha256(file) != read(Path(CFG['release'])/'manifest.json')['files'][relative]:
                    raise ValueError('P2 saved prediction changed')
                models[kind] = np.asarray(np.load(file, mmap_mode='r'), dtype='float64')
            scores = {name: endpoint_summary(prediction, truth) for name, prediction in models.items()}
            decomposition = {}; height_reuse = {}; by_age = []
            for kind in ('direct', 'diffusion'):
                correction = models[kind]-reference
                required = truth-reference
                reference_error = reference-truth
                terms = {'reference_MSE': (reference_error**2).mean(0),
                         'correction_square': (correction**2).mean(0),
                         'cross_term': (2*reference_error*correction).mean(0)}
                np.testing.assert_allclose(terms['reference_MSE']+terms['correction_square']+terms['cross_term'],
                                           ((models[kind]-truth)**2).mean(0), rtol=1e-10, atol=1e-10)
                decomposition[kind] = {key: value.tolist() for key, value in terms.items()}
                decomposition[kind].update(correction=statistics(correction), required_correction=statistics(required),
                    correction_required_correlation=[float(np.corrcoef(correction[:, column], required[:, column])[0, 1]) for column in range(2)],
                    sign_agreement=[float(np.mean(np.sign(correction[:, column]) == np.sign(required[:, column]))) for column in range(2)],
                    effective_after_floor=True)
                hybrid = old_prediction.copy(); hybrid[:, 0] = models[kind][:, 0]
                per_site = (((models[kind][:, 0]-truth[:, 0])**2-(old_prediction[:, 0]-truth[:, 0])**2).reshape(count, 15)).mean(1)
                height_reuse[kind] = {'old_AGB_new_height_score': metric(hybrid, truth),
                                     'height_error_difference_vs_old': bootstrap(per_site)}
            for age_index, age in enumerate(AGES+start):
                indices = np.arange(age_index, count*15, 15)
                row = {'age_at_forecast_start': int(age), 'sites': count}
                row.update({name: endpoint_summary(prediction[indices], truth[indices]) for name, prediction in models.items()})
                by_age.append(row)
            periods[label] = {'scores': scores, 'reference_correction_decomposition': decomposition,
                'height_reuse_same_20year_task': height_reuse, 'by_age': by_age,
                'required_change_from_initial': statistics(truth-initial_scaled),
                'reference_change_from_initial': statistics(reference-initial_scaled)}
        report[split] = periods
    write_json(OUTPUT/'误差分解与树高替换.json', report)
    return report


def input_shift(stats):
    training = frozen.historical('train')
    # Full training population of initial states; do not read all forcing or all label years into RAM.
    values = np.asarray(training['y'][:, :, 0], dtype='float64').reshape(52814, 105)
    mean, std = values.mean(0), values.std(0)
    minimum, maximum = values.min(0), values.max(0)
    del values
    result = {'training_initial_mean': mean.tolist(), 'training_initial_std': std.tolist(), 'groups': {}}
    for split, count in [('val', 338), ('holdout', 1000)]:
        data = frozen.historical(split)
        for start in (0, 20):
            initial = np.asarray(data['y'][:, :, start], dtype='float64').reshape(count, 105)
            active = std > 1e-8
            z = np.zeros_like(initial); z[:, active] = (initial[:, active]-mean[active])/std[active]
            square = np.zeros(136); summed = np.zeros(136); total = 0
            for first in range(0, count, 64):
                ids = data['ids'][first:first+64]
                forcing = np.array(data['x'][ids, start:start+20], dtype='float64')
                valid = stats['x_std'] > np.float32(1.01e-8)
                forcing -= stats['x_mean']; forcing /= np.where(valid, stats['x_std'], 1.)
                forcing[..., ~valid] = 0.
                summed += forcing.sum((0, 1, 2)); square += (forcing**2).sum((0, 1, 2)); total += forcing.shape[0]*20*12
            forcing_mean = summed/total
            outside = ((initial < minimum) | (initial > maximum)).mean(0)
            names = ('height', 'AGB', 'soilC', 'LAI', 'GPP', 'NPP', 'Rh')
            result['groups'][split+'_start'+str(start)] = {
                'initial_by_state': {name: {'mean_abs_initial_population_z': float(np.abs(z[:, column::7]).mean()),
                    'fraction_abs_z_above3': float((np.abs(z[:, column::7]) > 3).mean()),
                    'fraction_outside_training_initial_range': float(outside[column::7].mean())}
                    for column, name in enumerate(names)},
                'climate_z_mean': forcing_mean.tolist(), 'climate_z_std': np.sqrt(np.maximum(square/total-forcing_mean**2, 0.)).tolist(),
                'largest_shifted_climate_channels': [{'channel': int(index), 'mean_z': float(forcing_mean[index])}
                    for index in np.argsort(np.abs(forcing_mean))[-12:][::-1]]}
    write_json(OUTPUT/'初态与环境分布检查.json', result)
    return result


@torch.inference_mode()
def inference_diagnosis(stats):
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    models = {}
    for kind in ('direct', 'diffusion'):
        model = AnnualModel().cuda()
        saved = torch.load(ROOT/('best_'+kind+'.pt'), map_location='cuda', weights_only=True)
        model.load_state_dict(saved['model']); model.eval(); models[kind] = model
    results = {}
    for split, count, window in [('val', 338, 'validation'), ('holdout', 1000, 'historical_check')]:
        data = frozen.historical(split)
        for start, prefix in [(0, ''), (20, 'late_')]:
            label = prefix+window
            # All comparisons were registered before this diagnostic was run.
            variants = ['official_diffusion4x8', 'official_direct']
            if start == 20:
                variants += ['diffusion4x32', 'diffusion16x8', 'diffusion4x8_seed2', 'diffusion4x1']
            predictions = {variant: np.empty((count*15, 2), dtype='float32') for variant in variants}
            annual = {variant: np.zeros((20, 2), dtype='float64') for variant in variants}
            raw_bias = {variant: np.zeros(2, dtype='float64') for variant in variants}
            negatives = {variant: np.zeros(2, dtype='int64') for variant in variants}
            # Separate streams retain the original four samples across all batch boundaries.
            streams = {name: torch.Generator(device='cuda').manual_seed(CFG['sampling_seed']) for name in variants}
            streams['diffusion4x8_seed2'] = torch.Generator(device='cuda').manual_seed(CFG['sampling_seed']+9109)
            extra = [torch.Generator(device='cuda').manual_seed(CFG['sampling_seed']+1009*i) for i in range(1, 4)]
            then = time.monotonic()
            for first in range(0, count, CFG['batch_sites']):
                stop = min(first+CFG['batch_sites'], count)
                inputs, _, reference = frozen.cuda(frozen.batch(data, np.arange(first, stop), stats, 20, start))
                truth = np.array(data['y'][first:stop, :, start+1:start+21, :2], dtype='float64')/SCALE
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    values = {}
                    values['official_diffusion4x8'] = models['diffusion'].predict(inputs, 'diffusion', streams['official_diffusion4x8'], 4, 8)
                    values['official_direct'] = models['direct'].predict(inputs, 'direct', streams['official_direct'], 4, 8)
                    if start == 20:
                        values['diffusion4x32'] = models['diffusion'].predict(inputs, 'diffusion', streams['diffusion4x32'], 4, 32)
                        values['diffusion16x8'] = values['official_diffusion4x8'].clone()
                        for generator in extra:
                            values['diffusion16x8'] += models['diffusion'].predict(inputs, 'diffusion', generator, 4, 8)
                        values['diffusion16x8'] /= 4.
                        values['diffusion4x8_seed2'] = models['diffusion'].predict(inputs, 'diffusion', streams['diffusion4x8_seed2'], 4, 8)
                        values['diffusion4x1'] = models['diffusion'].predict(inputs, 'diffusion', streams['diffusion4x1'], 4, 1)
                for variant, residual in values.items():
                    physical = reference+residual.cpu().numpy().reshape(stop-first, 15, 20, 2)*stats['y_std'][:2]
                    scaled = physical/SCALE
                    if not np.isfinite(scaled).all(): raise ValueError('Nonfinite diagnostic inference')
                    negatives[variant] += (scaled < 0).sum((0, 1, 2))
                    raw_bias[variant] += (scaled[:, :, -1]-truth[:, :, -1]).sum((0, 1))
                    prediction = np.maximum(scaled, 0.)
                    predictions[variant][first*15:stop*15] = prediction[:, :, -1].reshape(-1, 2)
                    annual[variant] += ((prediction-truth)**2).sum((0, 1))
                if time.monotonic()-then > 20:
                    progress('inference', split=label, sites=stop, total_sites=count, variants=variants)
                    then = time.monotonic()
            target = np.array(data['y'][:, :, start+20, :2], dtype='float64').reshape(-1, 2)/SCALE
            summary = {}
            for variant, prediction in predictions.items():
                summary[variant] = endpoint_summary(prediction, target)
                summary[variant].update(annual_mse=(annual[variant]/(count*15)).tolist(),
                    raw_signed_endpoint_bias=(raw_bias[variant]/(count*15)).tolist(),
                    raw_negative_fraction=(negatives[variant]/(count*15*20)).tolist())
                np.save(OUTPUT/(variant+'_'+label+'_endpoint.npy'), prediction, allow_pickle=False)
            for variant, kind in [('official_diffusion4x8', 'diffusion'), ('official_direct', 'direct')]:
                expected = np.load(ROOT/(kind+'_'+label+'_endpoint.npy'), mmap_mode='r')
                np.testing.assert_array_equal(predictions[variant], expected)
                summary[variant]['frozen_endpoint_reproduction_exact'] = True
            results[label] = summary
            write_json(OUTPUT/'采样与重载检查.json', results)
            progress('inference_split_complete', split=label, summary={key: {metric: value[metric] for metric in ('score', 'height_mse', 'agb_mse')} for key, value in summary.items()})
    return results


def main():
    source = Path(__file__).resolve()
    (OUTPUT/'预先登记的诊断范围.md').write_text('''# P2只读诊断范围

只读检查封存数据、模型和结果，不训练、不上传、不改变原门槛。

检查项目：数据/林龄/缩放及标签对齐；参考状态与学习修正的误差分解；全部训练初态与检查集分布；原样重载复现；固定权重的采样设置对照；同一20年任务下仅替换树高。

采样对照提前固定：原4次生成/8步、同4次/32步、16次/8步、另一随机种子的4次/8步、4次/仅最高噪声一步。全部报告，不挑最低者当新盲测或改变正式结果。

树高替换只比较同一预测起点和跨度，不能将20年模型当作已经训练的40年模型。站点重复抽样保留站点内部15林龄，不校正站点间空间相关，不用于宣称统计显著或未来公开榜收益。

原样复现失败则优先定位实现和尺度问题，不先把差异解释成模型泛化。
''', encoding='utf-8')
    write_json(OUTPUT/'diagnostic_source.json', {'path': str(source), 'sha256': sha256(source), 'started_at': now()})
    progress('identity_checks')
    before, stats = audit_identity()
    algebra = algebraic_diagnosis(stats); progress('algebra_complete')
    shift = input_shift(stats); progress('distribution_checks_complete')
    inference = inference_diagnosis(stats)
    if source_fingerprint(CFG)[0] != before['source_fingerprint']: raise ValueError('Original data metadata changed during diagnostic')
    for path, expected in before['checked_files'].items():
        if sha256(path) != expected: raise ValueError('Frozen input changed during diagnostic: '+path)
    result = {'finished_at': now(), 'data_and_scale_checks': before, 'algebraic_diagnosis': algebra,
              'input_distribution': shift, 'inference_checks': inference,
              'trained_new_models': False, 'future_predictions_created': False,
              'posthoc_diagnosis': True, 'public_score_prediction': None}
    write_json(OUTPUT/'完整诊断结果.json', result)
    progress('complete', result=str(OUTPUT/'完整诊断结果.json'))


if __name__ == '__main__': main()
