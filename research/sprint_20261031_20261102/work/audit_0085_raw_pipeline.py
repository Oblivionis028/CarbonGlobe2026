"""Independent full-array semantic audit; all original arrays stay mapped read-only.

Recompute the meanings of cache columns, rather than merely verifying cache hashes.
No weights are changed and no unknown future labels are accessed.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CFG = json.loads((CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json').read_text(encoding='utf-8'))
STAMP = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
OUT = CHAT / 'outputs' / ('0085_原始输入全量复核_' + STAMP)
OUT.mkdir(exist_ok=False)
sys.path.insert(0, str(PROJECT / 'src'))
from carbonglobe.data import zip_memmap

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], dtype='float64')
OFFSET = np.array([-.900947, -.401412, -.532395, .117938, .259026, .127815, .084656])
FACTOR = np.array([.876341, .876, .8413, .954, .844, .8438, .8588])
COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000}
CACHE, DERIVED = Path(CFG['cache']), Path(CFG['derived'])
OLD = Path(CFG['old_full_archive'])
START = time.monotonic()
RESULT = {'created_at': None, 'protocol': {
    'all_historical_sites': 54152, 'all_future_sites': 12342, 'all_ages': 15,
    'site_batch': 64, 'original_access': 'read-only memory mapping',
    'original_raw_x_shape': [54152, 40, 12, 136],
    'no_training': True, 'no_upload': True, 'hidden_future_labels_accessed': False,
    'y0_inverse': 'existing empirical R2; verify implementation only, not physical validity',
    'normalization': 'recompute from 52814 training sites only',
    'tolerances': 'climate: 2e-6 + 2e-7*absolute value; raw annual states, profiles and targets: exact',
}}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def progress(stage, **detail):
    record = {'updated_at': now(), 'stage': stage, 'elapsed_seconds': time.monotonic() - START, **detail}
    write(OUT / 'progress.json', record)
    print(json.dumps(record, ensure_ascii=True), flush=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def raw_summary(values):
    """Independent explicit definitions; do not call the cache feature builder."""
    n = len(values)
    mean = values.reshape(n, 480, 136).mean(axis=1, dtype='float64')
    first = values[:, :5].reshape(n, 60, 136).mean(axis=1, dtype='float64')
    last = values[:, 35:40].reshape(n, 60, 136).mean(axis=1, dtype='float64')
    seasonal = np.sqrt(np.var(values, axis=2, dtype='float64', ddof=0)).sum(axis=1) / 40
    return np.concatenate((mean, last - first, seasonal), axis=1).astype('float32')


def check_close(observed, expected, report, name, atol=2e-6, rtol=2e-7):
    a = np.asarray(observed, dtype='float64')
    b = np.asarray(expected, dtype='float64')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite ' + name)
    diff = np.abs(a - b)
    report[name + '_max_abs'] = max(report.get(name + '_max_abs', 0.), float(diff.max(initial=0.)))
    failed = diff > (atol + rtol * np.abs(b))
    if failed.any():
        where = np.argwhere(failed)[0].tolist()
        raise ValueError(f'{name}: semantic mismatch at {where}, max={diff.max()}')


def exact(observed, expected, name):
    if not np.array_equal(observed, expected):
        difference = np.abs(np.asarray(observed, dtype='float64') - np.asarray(expected, dtype='float64'))
        raise ValueError(f'{name}: nonexact match, max_abs={difference.max()}')


def record_sources():
    paths = [Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy']
    paths += [Path(CFG['data_dir']) / f'data_global/glob_Y{age:03d}.npy' for age in AGES]
    paths += [Path(CFG['test_dir']) / f'test_{s}.npz' for s in ('ssp126', 'ssp585')]
    return {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in paths}


def historical_x():
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r', allow_pickle=False)
    assert not raw.flags.writeable
    summaries = {}
    sums = np.zeros(136, dtype='float64')
    squares = np.zeros(136, dtype='float64')
    low = np.full(136, np.inf)
    high = np.full(136, -np.inf)
    observations = 0
    for split, count in COUNTS.items():
        ids = np.load(CACHE / (split + '_ids.npy'), mmap_mode='r')
        base = np.load(CACHE / (split + '_features.npy'), mmap_mode='r')
        assert base.shape == (count * 15, 416)
        report = {'sites': count, 'climate_rows': count * 15, 'mismatches_above_tolerance': 0}
        last_update = time.monotonic()
        for first in range(0, count, 64):
            stop = min(first + 64, count)
            values = np.array(raw[ids[first:stop]], dtype='float32')
            rebuilt = raw_summary(values)
            cached = base[first * 15:stop * 15].reshape(-1, 15, 416)
            check_close(cached[:, :, :408], rebuilt[:, None], report, 'climate_summary')
            exact(cached[:, :, 415], np.broadcast_to(np.log1p(AGES).astype('float32'), (stop - first, 15)), 'log_age')
            if split == 'train':
                sums += values.sum(axis=(0, 1, 2), dtype='float64')
                squares += np.square(values, dtype='float64').sum(axis=(0, 1, 2))
                low = np.minimum(low, values.min(axis=(0, 1, 2)))
                high = np.maximum(high, values.max(axis=(0, 1, 2)))
                observations += len(values) * 480
            if time.monotonic() - last_update > 20:
                progress('historical_climate', split=split, sites_checked=stop, total=count)
                last_update = time.monotonic()
        summaries[split] = report
        progress('historical_climate_complete', split=split, **report)
    mean = sums / observations
    variance = np.maximum(squares / observations - mean ** 2, 0.)
    # Detect exact constants using raw extrema rather than cancellation in E[x^2]-E[x]^2.
    constant = low == high
    variance[constant] = 0.
    std = np.maximum(np.sqrt(variance), 1e-8)
    norm = dict(np.load(OLD / 'normalization.npz', allow_pickle=False))
    normalization = {'raw_month_observations': observations, 'fit_sites': 52814,
                     'constant_raw_channels': np.flatnonzero(constant).tolist(),
                     'constant_raw_values': low[constant].tolist()}
    check_close(norm['x_mean'], mean.astype('float32'), normalization, 'x_mean', atol=1e-8, rtol=2e-7)
    check_close(norm['x_std'], std.astype('float32'), normalization, 'x_std', atol=1e-8, rtol=2e-7)
    RESULT['historical_climate'] = summaries
    RESULT['climate_normalization'] = normalization
    return norm, low, high, constant


def historical_states():
    mem = {}
    sums, squares = np.zeros(7), np.zeros(7)
    observations = 0
    report = {s: {'sites': n, 'ages': 15, 'all41annual_states_exact': True,
                  'own_initial_features_exact': True, 'initial_profile_exact': True,
                  'endpoint_scale_exact': True} for s, n in COUNTS.items()}
    for split in COUNTS:
        mem[split] = {
            'ids': np.load(CACHE / (split + '_ids.npy'), mmap_mode='r'),
            'y': np.load(CACHE / (split + '_y.npy'), mmap_mode='r'),
            'base': np.load(CACHE / (split + '_features.npy'), mmap_mode='r'),
            'target': np.load(CACHE / (split + '_target.npy'), mmap_mode='r'),
            'initial': np.load(DERIVED / (split + '_initial.npy'), mmap_mode='r'),
            'profile': np.load(OLD / (split + '_profile.npy'), mmap_mode='r'),
        }
    for age_index, age in enumerate(AGES):
        raw = np.load(Path(CFG['data_dir']) / f'data_global/glob_Y{age:03d}.npy', mmap_mode='r', allow_pickle=False)
        assert not raw.flags.writeable
        for split, count in COUNTS.items():
            d = mem[split]
            for first in range(0, count, 256):
                stop = min(first + 256, count)
                values = np.asarray(raw[d['ids'][first:stop], :, 11, :])
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite raw annual states')
                exact(d['y'][first:stop, age_index], values, 'all41_annual_states')
                rows = np.arange(first, stop) * 15 + age_index
                exact(d['base'][rows, 408:415], values[:, 0], 'own_initial_features')
                exact(d['initial'][first:stop, age_index], values[:, 0], 'derived_initial_states')
                exact(d['profile'][first:stop, age_index], values[:, 0, 0], 'height_profile')
                exact(d['profile'][first:stop, 15 + age_index], values[:, 0, 1], 'AGB_profile')
                expected = (np.asarray(values[:, 40, :2], dtype='float64') / SCALE).astype('float32')
                exact(d['target'][rows], expected, 'endpoint_scaled_once')
                if split == 'train':
                    sums += values.sum(axis=(0, 1), dtype='float64')
                    squares += np.square(values, dtype='float64').sum(axis=(0, 1))
                    observations += len(values) * 41
        progress('historical_state_age_complete', age=int(age), ages_complete=age_index + 1, total_ages=15)
    mean = sums / observations
    std = np.maximum(np.sqrt(np.maximum(squares / observations - mean ** 2, 0.)), 1e-8)
    norm = dict(np.load(OLD / 'normalization.npz', allow_pickle=False))
    normal = {'state_observations': observations, 'fit_sites': 52814,
              'all15ages_all41years_in_train_statistics': True}
    check_close(norm['y_mean'], mean.astype('float32'), normal, 'y_mean', atol=1e-7, rtol=2e-7)
    check_close(norm['y_std'], std.astype('float32'), normal, 'y_std', atol=1e-7, rtol=2e-7)
    RESULT['historical_states'] = report
    RESULT['state_normalization'] = normal


def future_inputs(norm, low, high, constant):
    base = np.load(DERIVED / 'future_features.npy', mmap_mode='r')
    initial = np.load(DERIVED / 'future_initial.npy', mmap_mode='r')
    reports = {}
    for scene_index, scenario in enumerate(('ssp126', 'ssp585')):
        path = Path(CFG['test_dir']) / f'test_{scenario}.npz'
        x, y0 = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        assert not x.flags.writeable and not y0.flags.writeable
        summary = {'sites': 6171, 'rows': 92565, 'all15ages_initial_R2_implementation_exact': True,
                   'initial_inverse_officially_confirmed': False, 'mismatches_above_tolerance': 0}
        extreme_count = np.zeros(136, dtype='int64')
        max_z = np.zeros(136)
        outside_count = np.zeros(136, dtype='int64')
        months = 0
        constants_z = 0.
        for first in range(0, 6171, 64):
            stop = min(first + 64, 6171)
            global_start, global_stop = scene_index * 6171 + first, scene_index * 6171 + stop
            values = np.asarray(x[first:stop], dtype='float32')
            expected_initial = ((np.asarray(y0[first:stop], dtype='float64') - OFFSET) / FACTOR).astype('float32')
            exact(initial[global_start:global_stop], expected_initial, 'future_R2_implementation')
            cached = base[global_start * 15:global_stop * 15].reshape(-1, 15, 416)
            check_close(cached[:, :, :408], raw_summary(values)[:, None], summary, 'climate_summary')
            exact(cached[:, :, 408:415], expected_initial, 'future_own_initial')
            exact(cached[:, :, 415], np.broadcast_to(np.log1p(AGES).astype('float32'), (stop - first, 15)), 'future_log_age')
            z = (values - norm['x_mean']) / (norm['x_std'] + np.float32(1e-10))
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite legacy GRU future normalization')
            max_z = np.maximum(max_z, np.abs(z).max(axis=(0, 1, 2)))
            extreme_count += (np.abs(z) > 6).sum(axis=(0, 1, 2))
            outside_count += ((values < low) | (values > high)).sum(axis=(0, 1, 2))
            constants_z = max(constants_z, float(np.abs(z[..., constant]).max(initial=0.)))
            months += len(values) * 480
        summary.update(raw_channel_max_abs_z=max_z.tolist(),
                       raw_channel_fraction_abs_z_gt6=(extreme_count / months).tolist(),
                       raw_channel_fraction_outside_train_raw_range=(outside_count / months).tolist(),
                       constant_training_channels_max_abs_future_z=constants_z,
                       no_nonfinite_GRU_future_normalization=True)
        reports[scenario] = summary
        progress('future_inputs_complete', scenario=scenario, max_abs_z=float(max_z.max()),
                 constant_channel_abs_z=constants_z)
    RESULT['future_inputs'] = reports


def id_order():
    expected_ids = (f'{scenario}_{site}_{int(age)}' for scenario in ('ssp126', 'ssp585')
                    for site in range(6171) for age in AGES)
    sample = Path(CFG['test_dir']) / 'sample_submission.csv'
    best = Path(CFG['best_csv'])
    g1 = Path(json.loads((CHAT / 'outputs/突破0085_提交当前任务.json').read_text(encoding='utf-8'))['candidate'])
    with sample.open(encoding='utf-8-sig', newline='') as a, best.open(encoding='utf-8-sig', newline='') as b, g1.open(encoding='utf-8-sig', newline='') as c:
        readers = [csv.DictReader(a), csv.DictReader(b), csv.DictReader(c)]
        count = 0
        for expected in expected_ids:
            rows = [next(r) for r in readers]
            assert all(row['id'] == expected for row in rows), 'Scenario/site/age id order mismatch'
            assert float(rows[1]['height']) == float(rows[2]['height']), 'G1 height differs from best'
            count += 1
        assert all(next(r, None) is None for r in readers)
    RESULT['submission_order'] = {'rows': count, 'all185130_sample_best_G1_ids_exact': True,
                                  'scenario_site_age_order_explicitly_verified': True,
                                  'G1_height_exact_numeric_values': True}


def main():
    RESULT['created_at'] = now()
    before = record_sources()
    best_pointer = CHAT / 'outputs/CarbonGlobe_当前最佳公开模型.json'
    best_hash = digest(best_pointer)
    write(OUT / 'protocol.json', RESULT)
    write(CHAT / 'outputs/0085_原始输入复核当前任务.json', {'output': str(OUT), 'status': 'running', 'started_at': now()})
    progress('starting_full_readonly_semantic_check')
    norm, low, high, constant = historical_x()
    write(OUT / 'partial_results.json', RESULT)
    historical_states()
    write(OUT / 'partial_results.json', RESULT)
    future_inputs(norm, low, high, constant)
    id_order()
    assert before == record_sources(), 'Original source metadata changed during audit'
    assert best_hash == digest(best_pointer), 'Best pointer changed during audit'
    RESULT.update(finished_at=now(), elapsed_seconds=time.monotonic() - START,
                  status='passed_no_processing_mismatch_found', raw_metadata_unchanged=True,
                  current_best_pointer_unchanged=True, diagnostic_does_not_validate_empirical_inverse=True)
    write(OUT / 'results.json', RESULT)
    write(CHAT / 'outputs/0085_原始输入复核当前任务.json', {'output': str(OUT), 'status': RESULT['status'], 'finished_at': now()})
    progress('complete', status=RESULT['status'])


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        RESULT.update(status='failed_needs_inspection', error=str(error), stopped_at=now())
        write(OUT / 'results.json', RESULT)
        progress('failed_needs_inspection', error=str(error))
        raise
