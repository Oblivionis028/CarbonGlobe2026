"""V3.2 full-site workers. Run one operation per process to release mapped pages."""
from __future__ import annotations
import argparse
import csv
import ctypes
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE/'project'
if not (PROJECT/'src').exists():
    PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.path.insert(0, str(PROJECT/'src'))
sys.path.insert(0, str(PROJECT/'scripts/resilient_v2'))
import numpy as np
import lightgbm as lgb
from io_support import read_json, write_json, replace_retry
from carbonglobe.core import SCALE, now, sha256, source_fingerprint, metric
from carbonglobe.profile_data import restore_future, endpoint, distribution
from carbonglobe.data import zip_memmap, climate_summary
from v32_features import AGES, WIDTHS, InitialSequence, make_features

COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000, 'future': 12342}
TARGETS = ['height', 'agb']


def load_tree(path):
    """Keep Windows Unicode paths outside LightGBM's narrow native file API."""
    return lgb.Booster(model_str=Path(path).read_text(encoding='utf-8'))


def save_tree(booster, path, num_iteration):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(booster.model_to_string(num_iteration=num_iteration), encoding='utf-8')
    replace_retry(temporary, path)


def resources():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in ['total', 'available', 'totalpage', 'availpage', 'virtual', 'availvirtual', 'extended']]]
    class Process(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong),
                    *[(name, ctypes.c_size_t) for name in ['peak', 'working', 'pagedpeak', 'paged', 'nonpagedpeak', 'nonpaged', 'pagefile', 'pagefilepeak']]]
    memory, proc = Memory(), Process()
    memory.length, proc.cb = ctypes.sizeof(memory), ctypes.sizeof(proc)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GlobalMemoryStatusEx(ctypes.byref(memory))
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(proc), proc.cb)
    return {'working_set_GiB': proc.working/2**30, 'peak_working_set_GiB': proc.peak/2**30,
            'free_system_memory_GiB': memory.available/2**30}


def progress(suite, phase, stage, **details):
    item = {'updated_at': now(), 'pid': os.getpid(), 'phase': phase, 'stage': stage,
            **details, 'resources': resources()}
    write_json(Path(suite)/'worker_progress.json', item)
    print(json.dumps(item, ensure_ascii=True), flush=True)


def data(suite, cfg, split):
    root = Path(cfg['cache']) if split != 'future' else Path(suite)/'derived'
    x = np.load(root/(split+'_features.npy'), mmap_mode='r', allow_pickle=False)
    initial = np.load(Path(suite)/'derived'/(split+'_initial.npy'), mmap_mode='r', allow_pickle=False)
    if x.shape != (COUNTS[split]*15, 416) or initial.shape != (COUNTS[split], 15, 7):
        raise ValueError('Data row/age shape mismatch: '+split)
    if x.flags.writeable or initial.flags.writeable:
        raise ValueError('Source arrays must be read-only')
    return x, initial


def model_root(suite, scheme, seed):
    root = Path(suite)/'models'/f'{scheme}_seed{seed}'
    root.mkdir(parents=True, exist_ok=True)
    return root


def model_stem(age_index, target):
    return ('pooled' if age_index is None else f'age{int(AGES[age_index]):03d}')+'_'+target


def preservation(suite, cfg, full=False):
    before = read_json(Path(suite)/'preservation_before.json')
    if source_fingerprint(cfg)[0] != before['historical_fingerprint']:
        raise ValueError('Original historical data metadata changed')
    for path, expected in before['future_metadata'].items():
        st = Path(path).stat()
        if expected != {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}:
            raise ValueError('Original future data metadata changed: '+path)
    for path, expected in before['frozen_manifests'].items():
        if sha256(path) != expected:
            raise ValueError('Frozen reference manifest changed')
    index = read_json(Path(suite)/'source_sha256.json')
    for rel, expected in index.items():
        if sha256(Path(suite)/'source_snapshot'/rel) != expected:
            raise ValueError('Running source snapshot changed: '+rel)
    if full:
        for path, expected in before['verified_files'].items():
            if sha256(path) != expected:
                raise ValueError('Verified cache or frozen reference changed: '+path)
    return {'checked_at': now(), 'original_metadata_unchanged': True,
            'frozen_manifests_unchanged': True, 'source_snapshot_verified': True,
            'all_preverified_hashes_rechecked': full}


def prepare(suite, cfg):
    suite, cache = Path(suite), Path(cfg['cache'])
    started = time.perf_counter()
    derived = suite/'derived'
    derived.mkdir(exist_ok=True)
    meta = read_json(cache/'metadata.json')
    fingerprint, source_metadata = source_fingerprint(cfg)
    if fingerprint != meta['identity']['original_source_fingerprint']:
        raise ValueError('Historical sources differ from frozen cache identity')
    index = read_json(suite/'source_sha256.json')
    for rel, expected in index.items():
        if sha256(suite/'source_snapshot'/rel) != expected:
            raise ValueError('Source snapshot not reproducible')
    verified, split_ids, negative = {}, {}, {}
    for split, count in list(COUNTS.items())[:3]:
        for suffix in ['ids.npy', 'y.npy', 'features.npy', 'target.npy']:
            path = cache/(split+'_'+suffix)
            actual = sha256(path)
            if actual != meta['sha256'][path.name]:
                raise ValueError('Existing cache checksum mismatch: '+path.name)
            verified[str(path)] = actual
        ids = np.load(cache/(split+'_ids.npy'), mmap_mode='r')
        annual = np.load(cache/(split+'_y.npy'), mmap_mode='r')
        features = np.load(cache/(split+'_features.npy'), mmap_mode='r')
        if annual.shape != (count, 15, 41, 7) or features.shape != (count*15, 416):
            raise ValueError('Historical shape mismatch')
        if any(a.flags.writeable for a in [ids, annual, features]) or len(np.unique(ids)) != count:
            raise ValueError('Historical cache read policy or ids invalid')
        split_ids[split] = np.array(ids)
        dest = np.lib.format.open_memmap(derived/(split+'_initial.npy'), mode='w+',
                                         dtype='float32', shape=(count, 15, 7))
        negatives = np.zeros(7, dtype='int64')
        for first in range(0, count, 256):
            stop = min(count, first+256)
            initial = np.array(annual[first:stop, :, 0, :], dtype='float32')
            if not np.isfinite(initial).all():
                raise ValueError('Nonfinite known initial input')
            np.testing.assert_array_equal(features[first*15:stop*15, 408:415], initial.reshape(-1, 7))
            np.testing.assert_array_equal(features[first*15:stop*15, 415],
                                          np.tile(np.log1p(AGES).astype('float32'), stop-first))
            dest[first:stop] = initial
            negatives += (initial < 0).sum((0, 1))
        dest.flush()
        negative[split] = negatives.tolist()
        del dest, annual, features, ids
        gc.collect()
        progress(suite, 'prepare', 'historical_initial_complete', split=split, sites=count)
    if len(np.unique(np.concatenate(list(split_ids.values())))) != 54152:
        raise ValueError('Held-out site overlap or missing historical sites')
    norm = cache/'stats.npz'
    if sha256(norm) != meta['sha256'][norm.name]:
        raise ValueError('Frozen training normalization changed')
    verified[str(norm)] = sha256(norm)
    shutil.copy2(norm, suite/'normalization.npz')
    frozen_manifests = {}
    for archive in [Path(cfg['reference_archive']), Path(cfg['old_full_archive'])]:
        manifest_path = archive/'manifest.json'
        frozen_manifests[str(manifest_path)] = sha256(manifest_path)
        manifest = read_json(manifest_path)['files']
        # Verify the complete best archive, and all source weights/predictions used
        # from the larger archive. Mutable historical logs there are not inputs.
        for rel, expected in manifest.items():
            needed = archive == Path(cfg['reference_archive']) or rel.startswith(('lgb_seed', 'gru_history40_seed'))
            if needed:
                path = archive/rel
                if sha256(path) != expected:
                    raise ValueError('Frozen input checksum mismatch: '+str(path))
                verified[str(path)] = expected
        progress(suite, 'prepare', 'reference_archive_verified', archive=archive.name)
    future_metadata = {}
    for name in ['test_ssp126.npz', 'test_ssp585.npz', 'sample_submission.csv', 'sites_ssp.csv']:
        path = Path(cfg['test_dir'])/name
        st = path.stat()
        future_metadata[str(path)] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    fx = np.lib.format.open_memmap(derived/'future_features.npy', mode='w+', dtype='float32', shape=(185130, 416))
    fi = np.lib.format.open_memmap(derived/'future_initial.npy', mode='w+', dtype='float32', shape=(12342, 15, 7))
    for si, scenario in enumerate(['ssp126', 'ssp585']):
        path = Path(cfg['test_dir'])/('test_'+scenario+'.npz')
        x, y = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        if x.shape != (6171, 40, 12, 136) or y.shape != (6171, 15, 7) or x.flags.writeable or y.flags.writeable:
            raise ValueError('Future source shape/read mode mismatch')
        last_report = time.monotonic()
        for first in range(0, 6171, 32):
            stop = min(6171, first+32)
            initial = restore_future(y[first:stop])
            climate = climate_summary(x[first:stop])
            block = np.empty((stop-first, 15, 416), dtype='float32')
            block[:, :, :408] = climate[:, None]
            block[:, :, 408:415] = initial
            block[:, :, 415] = np.log1p(AGES).astype('float32')[None]
            if not np.isfinite(block).all():
                raise ValueError('Future inputs nonfinite')
            site_start, site_stop = si*6171+first, si*6171+stop
            fi[site_start:site_stop] = initial
            fx[site_start*15:site_stop*15] = block.reshape(-1, 416)
            if time.monotonic()-last_report > 25:
                progress(suite, 'prepare', 'future_features', scenario=scenario, sites=stop)
                last_report = time.monotonic()
        del x, y
        progress(suite, 'prepare', 'future_features_complete', scenario=scenario, sites=6171)
    fx.flush(); fi.flush()
    del fx, fi
    with (Path(cfg['test_dir'])/'sample_submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream)
        if next(rows) != ['id', 'height', 'agb']:
            raise ValueError('Unexpected sample columns')
        expected = (f'{s}_{site}_{age}' for s in ['ssp126', 'ssp585'] for site in range(6171) for age in AGES)
        count = 0
        from itertools import zip_longest
        for actual, identifier in zip_longest(rows, expected):
            if actual is None or identifier is None or actual[0] != identifier:
                raise ValueError('Sample order differs from future cache site/age order')
            count += 1
        if count != 185130:
            raise ValueError('Unexpected sample row count')
    write_json(suite/'preservation_before.json', {'historical_fingerprint': fingerprint,
        'historical_metadata': source_metadata, 'future_metadata': future_metadata,
        'frozen_manifests': frozen_manifests, 'verified_files': verified})
    write_json(suite/'derived_sha256.json', {p.name: sha256(p) for p in derived.glob('*.npy')})
    write_json(suite/'preparation_checks.json', {'finished_at': now(), 'seconds': time.perf_counter()-started,
        'counts': COUNTS, 'splits_disjoint': True, 'all_source_arrays_readonly': True,
        'cache_hashes_verified': True, 'known_initial_state_only': True,
        'base_initial_age_alignment_checked_all_rows': True, 'future_sample_order_checked': True,
        'negative_inputs_preserved_counts': negative, 'R2_officially_confirmed': False,
        'new_full_dense_training_matrix': False, 'uploaded': False})
    progress(suite, 'prepare', 'complete')


def predict_one(booster, x, initial, scheme, age_index, target_index):
    n = len(x) if age_index is None else len(initial)
    result = np.empty(n, dtype='float32')
    for first in range(0, n, 4096):
        local = np.arange(first, min(n, first+4096))
        rows = local if age_index is None else local*15+age_index
        features = make_features(x, initial, rows, scheme)
        own = np.asarray(x[rows, 408+target_index], dtype='float64')/SCALE[target_index]
        result[first:first+len(local)] = booster.predict(features, num_threads=4)+own
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model output')
    return result


def baseline(suite, cfg):
    """Reproduce same-seed old validation and future predictions without retraining."""
    suite = Path(suite)
    source = Path(cfg['old_full_archive'])/'lgb_seed20261026'
    scores = read_json(source/'metrics.json')['results']['profile']
    results = {}
    for split, suffix in [('val', 'val_endpoint'), ('future', 'future_raw_scaled')]:
        x, initial = data(suite, cfg, split)
        result = np.empty((len(x), 2), dtype='float32')
        for j, target in enumerate(TARGETS):
            booster = load_tree(source/('profile_'+target+'.txt'))
            if booster.num_feature() != 446:
                raise ValueError('F0 feature count differs')
            result[:, j] = predict_one(booster, x, initial, 'F0', None, j)
            del booster
        expected = np.load(source/('profile_'+suffix+'.npy'), mmap_mode='r')
        np.testing.assert_array_equal(result, expected)
        results[split] = {'rows': len(result), 'all_predictions_exact': True}
        if split == 'val':
            truth = np.load(Path(cfg['cache'])/'val_target.npy', mmap_mode='r')
            value = endpoint(result, truth, np.tile(AGES, 338))
            np.testing.assert_allclose(value['nonnegative']['score'], scores['validation']['nonnegative']['score'], rtol=0, atol=1e-14)
            results[split]['metrics'] = value
        del x, initial
        gc.collect()
        progress(suite, 'baseline', 'exact_prediction_check', split=split, rows=len(result))
    preservation(suite, cfg)
    write_json(suite/'baseline_checks.json', {'checked_at': now(), 'F0_seed': 20261026,
        'retrained': False, 'results': results, 'all_checks_passed': True})
    progress(suite, 'baseline', 'complete')


def fit(suite, cfg, scheme, seed, age_index, target_index):
    suite = Path(suite)
    if not read_json(suite/'baseline_checks.json')['all_checks_passed']:
        raise ValueError('Frozen control must reproduce before any new training')
    root = model_root(suite, scheme, seed)
    stem = model_stem(age_index, TARGETS[target_index])
    marker, saved = root/(stem+'_fit.json'), root/(stem+'.txt')
    if marker.exists():
        record = read_json(marker)
        for name, expected in record['files'].items():
            if sha256(root/name) != expected:
                raise ValueError('Completed fit artifact changed; will not silently retrain')
        return record
    started = time.perf_counter()
    x, initial = data(suite, cfg, 'train')
    vx, vi = data(suite, cfg, 'val')
    sequence = InitialSequence(x, initial, scheme, age_index)
    rows = sequence.global_rows(np.arange(len(sequence)))
    vrows = np.arange(len(vx)) if age_index is None else np.arange(len(vi))*15+age_index
    y = np.load(Path(cfg['cache'])/'train_target.npy', mmap_mode='r')
    vy = np.load(Path(cfg['cache'])/'val_target.npy', mmap_mode='r')
    label = np.asarray(y[rows, target_index], dtype='float64') - np.asarray(x[rows, 408+target_index], dtype='float64')/SCALE[target_index]
    vlabel = np.asarray(vy[vrows, target_index], dtype='float64') - np.asarray(vx[vrows, 408+target_index], dtype='float64')/SCALE[target_index]
    feature = make_features(vx, vi, vrows, scheme)
    params = dict(cfg['training']['params'])
    params['seed'] = seed
    training = lgb.Dataset(sequence, label=label, params=params)
    validation = lgb.Dataset(feature, label=vlabel, reference=training, params=params)
    history = {}
    phase = f'{scheme}_seed{seed}_{stem}'
    last = [time.monotonic()]
    progress(suite, phase, 'dataset_and_training_start', train_rows=len(sequence),
             train_sites=52814, age=None if age_index is None else int(AGES[age_index]),
             target=TARGETS[target_index], feature_count=WIDTHS[scheme])
    def callback(env):
        if env.iteration == 0 or time.monotonic()-last[0] >= 25:
            item = {'iteration': env.iteration+1, 'validation_delta_MSE': float(env.evaluation_result_list[0][2]),
                    'elapsed_seconds': time.perf_counter()-started, 'train_rows': len(sequence)}
            progress(suite, phase, 'training', **item)
            write_json(root/(stem+'_progress.json'), {'updated_at': now(), **item})
            last[0] = time.monotonic()
    callback.order = 20
    booster = lgb.train(params, training, num_boost_round=cfg['training']['maximum_rounds'],
        valid_sets=[validation], valid_names=['validation'], callbacks=[
            lgb.early_stopping(cfg['training']['early_stopping_rounds'], verbose=False),
            lgb.record_evaluation(history), callback])
    best = booster.best_iteration or booster.current_iteration()
    probe_rows = vrows[:min(240, len(vrows))]
    probe = make_features(vx, vi, probe_rows, scheme)
    before = booster.predict(probe, num_iteration=best, num_threads=4)
    save_tree(booster, saved, num_iteration=best)
    maxread = sequence.largest_read
    iterations_run = len(history['validation']['l2'])
    write_json(root/(stem+'_history.json'), history)
    del booster, training, validation, label, vlabel, feature, sequence, rows, y, vy, x, initial
    gc.collect()
    booster = load_tree(saved)
    np.testing.assert_array_equal(before, booster.predict(probe, num_threads=4))
    files = {saved.name: sha256(saved), stem+'_history.json': sha256(root/(stem+'_history.json'))}
    for split in ['val', 'future']:
        bx, bi = data(suite, cfg, split)
        p = predict_one(booster, bx, bi, scheme, age_index, target_index)
        path = root/(stem+'_'+split+'.npy')
        np.save(path, p, allow_pickle=False)
        files[path.name] = sha256(path)
        del bx, bi, p
        gc.collect()
        progress(suite, phase, 'prediction_saved', split=split)
    result = {'finished_at': now(), 'scheme': scheme, 'seed': seed, 'target': TARGETS[target_index],
              'age_index': age_index, 'initial_age': None if age_index is None else int(AGES[age_index]),
              'train_sites': 52814, 'training_rows': 792210 if age_index is None else 52814,
              'feature_count': WIDTHS[scheme], 'forecast_years': 40,
              'best_iteration': best, 'iterations_run': iterations_run, 'params': params,
              'largest_sequence_read': maxread, 'label': 'scaled year40 minus scaled own initial',
              'seconds': time.perf_counter()-started, 'serialized_model_prediction_exact': True,
              'resources': resources(), 'files': files, 'historical_metrics_not_used_to_select_iterations': True}
    write_json(marker, result)
    progress(suite, phase, 'complete', seconds=result['seconds'], best_iteration=best)
    return result


def assemble(suite, cfg, scheme, seed):
    root = model_root(suite, scheme, seed)
    metrics, files, model_provenance, total_fits = {}, {}, {}, []
    specs = [(age, j) for age in (range(15) if scheme == 'F3' else [None]) for j in range(2)]
    for age, j in specs:
        stem = model_stem(age, TARGETS[j])
        fit_record = read_json(root/(stem+'_fit.json'))
        for name, expected in fit_record['files'].items():
            if sha256(root/name) != expected:
                raise ValueError('Completed training artifact changed: '+name)
        total_fits.append(fit_record)
        model_provenance[stem+'.txt'] = fit_record['files'][stem+'.txt']
    for split in ['val', 'holdout', 'future']:
        p = np.full((COUNTS[split]*15, 2), np.nan, dtype='float32')
        if split == 'holdout':
            x, initial = data(suite, cfg, split)
        for age, j in specs:
            stem = model_stem(age, TARGETS[j])
            if split == 'holdout':
                model = load_tree(root/(stem+'.txt'))
                part = predict_one(model, x, initial, scheme, age, j)
                del model
            else:
                part = np.load(root/(stem+'_'+split+'.npy'), mmap_mode='r')
            if age is None:
                p[:, j] = part
            else:
                p[age::15, j] = part
        if not np.isfinite(p).all():
            raise ValueError('Missing or nonfinite assembled output')
        path = root/(split+'_raw_scaled.npy')
        np.save(path, p, allow_pickle=False)
        files[path.name] = sha256(path)
        if split == 'future':
            metrics[split] = {s: distribution(p[i*92565:(i+1)*92565]) for i, s in enumerate(['ssp126', 'ssp585'])}
        else:
            truth = np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r')
            metrics[split] = endpoint(p, truth, np.tile(AGES, COUNTS[split]))
        progress(suite, 'evaluation', 'scheme_split_complete', scheme=scheme, seed=seed, split=split)
    result = {'finished_at': now(), 'scheme': scheme, 'seed': seed, 'metrics': metrics,
        'train_sites': 52814, 'all_ages': AGES.tolist(), 'trajectories_covered': 792210,
        'fitted_regressors': len(specs), 'model_sha256': model_provenance, 'prediction_sha256': files,
        'fit_seconds': sum(r['seconds'] for r in total_fits), 'fits': total_fits,
        'historical_previously_inspected_not_new_blind_test': True,
        'future_distribution_is_not_accuracy': True}
    write_json(root/'metrics.json', result)
    return result


def gate_item(value, old):
    v = value['metrics']['val']['nonnegative']
    h = value['metrics']['holdout']['nonnegative']
    a = old['validation']['nonnegative']
    b = old['historical_check']['nonnegative']
    checks = {'validation_total_reduction_at_least_2pct': v['score'] <= .98*a['score'],
              'height_validation_no_more_than_2pct_worse': v['height_mse'] <= 1.02*a['height_mse'],
              'agb_validation_no_more_than_2pct_worse': v['agb_mse'] <= 1.02*a['agb_mse'],
              'historical_total_no_more_than_2pct_worse': h['score'] <= 1.02*b['score']}
    return {'passed': all(checks.values()), 'checks': checks,
            'validation_relative_change': v['score']/a['score']-1,
            'historical_relative_change': h['score']/b['score']-1}


def core_evaluate(suite, cfg):
    results, gates = {}, {}
    source = Path(cfg['old_full_archive'])/'lgb_seed20261026'
    old = read_json(source/'metrics.json')['results']['profile']
    for scheme in ['F1', 'F2', 'F3']:
        result = assemble(suite, cfg, scheme, 20261026)
        results[scheme] = result
        gates[scheme] = gate_item(result, old)
    supported = [scheme for scheme in results if gates[scheme]['passed']]
    selected = min(supported, key=lambda s: results[s]['metrics']['val']['nonnegative']['score']) if supported else None
    best = min(results, key=lambda s: results[s]['metrics']['val']['nonnegative']['score'])
    write_json(Path(suite)/'core_results.json', {'finished_at': now(), 'results': results,
        'old_same_seed': old, 'gates': gates, 'replication_selected': selected,
        'best_new_validation_scheme': best, 'core_regressors_fitted': 34,
        'selection_rule_frozen': True, 'historical_set_previously_inspected': True})
    progress(suite, 'evaluation', 'core_complete', replication_selected=selected, best_new_validation_scheme=best)


def old_group(cfg, family, split):
    group = []
    for seed in [20261026, 20261027, 20261028]:
        directory = ('lgb_seed' if family == 'lgb' else 'gru_history40_seed')+str(seed)
        if split == 'future':
            path = Path(cfg['reference_archive'])/directory/'profile_future_raw_scaled.npy'
        else:
            suffix = ({'val': 'profile_val_endpoint.npy', 'holdout': 'profile_holdout_endpoint.npy'}[split] if family == 'lgb'
                      else {'val': 'profile_validation_trajectory.npy', 'holdout': 'profile_historical_check_trajectory.npy'}[split])
            path = Path(cfg['old_full_archive'])/directory/suffix
        p = np.load(path, mmap_mode='r', allow_pickle=False)
        if p.ndim == 3:
            p = p[:, -1]
        group.append(np.maximum(np.asarray(p, dtype='float64'), 0.))
    return group


def checked_csv(path, p, sample, metadata):
    if p.shape != (185130, 2) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Candidate must contain finite nonnegative scaled predictions')
    with Path(sample).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != ['id', 'height', 'agb']:
            raise ValueError('Unexpected sample columns')
        ids = [row[0] for row in reader]
    if len(ids) != 185130 or len(set(ids)) != len(ids):
        raise ValueError('Sample row count or unique ids invalid')
    path = Path(path)
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'height', 'agb'])
        for identifier, value in zip(ids, p):
            writer.writerow([identifier, repr(float(value[0])), repr(float(value[1]))])
    replace_retry(temp, path)
    from itertools import zip_longest
    count = 0
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader) != ['id', 'height', 'agb']:
            raise ValueError('Generated CSV schema invalid')
        for i, (row, identifier) in enumerate(zip_longest(reader, ids)):
            if row is None or identifier is None or len(row) != 3 or row[0] != identifier:
                raise ValueError('CSV row or id order check failed')
            np.testing.assert_array_equal(np.asarray(row[1:], dtype='float64'), p[i])
            count += 1
    if count != 185130:
        raise ValueError('Generated CSV length invalid')
    result = {'filename': path.name, 'sha256': sha256(path), 'rows': count,
        'column_order_and_sample_ids_verified': True, 'unique_ids': len(ids),
        'finite_nonnegative': True, 'parsed_numeric_values_exact': True,
        'already_scaled_no_second_division': True, 'target_scales': SCALE.tolist(),
        'public_score': None, 'uploaded': False, **metadata}
    write_json(path.with_suffix('.checks.json'), result)
    return result


def finalize(suite, cfg):
    suite = Path(suite)
    if (suite/'finalized.json').exists():
        summary = read_json(suite/'完整实验结果.json')
        for item in summary['candidates']:
            if sha256(suite/'提交候选'/item['filename']) != item['sha256']:
                raise ValueError('Previously finalized candidate changed')
        preservation(suite, cfg)
        return summary
    core = read_json(suite/'core_results.json')
    chosen = core['replication_selected'] or core['best_new_validation_scheme']
    seeds = [20261026] + ([20261027, 20261028] if core['replication_selected'] else [])
    new, repeat_gates = {}, {}
    for seed in seeds:
        root = model_root(suite, chosen, seed)
        result = read_json(root/'metrics.json') if (root/'metrics.json').exists() else assemble(suite, cfg, chosen, seed)
        new[seed] = result
        old = read_json(Path(cfg['old_full_archive'])/('lgb_seed'+str(seed))/'metrics.json')['results']['profile']
        repeat_gates[str(seed)] = gate_item(result, old)
    direction_support = {str(seed): {
        'validation_improves': repeat_gates[str(seed)]['validation_relative_change'] < 0,
        **{k: v for k, v in repeat_gates[str(seed)]['checks'].items()
           if k != 'validation_total_reduction_at_least_2pct'}} for seed in seeds}
    supported = len(seeds) == 3 and all(all(v.values()) for v in direction_support.values())
    means, comparison, original = {}, {}, {}
    for split in ['val', 'holdout', 'future']:
        means[split] = np.mean([np.maximum(np.asarray(np.load(model_root(suite, chosen, seed)/(split+'_raw_scaled.npy'), mmap_mode='r'), dtype='float64'), 0.) for seed in seeds], axis=0)
        old_lgb, old_gru = old_group(cfg, 'lgb', split), old_group(cfg, 'gru', split)
        original[split] = .5*np.mean(old_lgb, axis=0)+.5*np.mean(old_gru, axis=0)
        if split != 'future':
            truth = np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r')
            ages = np.tile(AGES, COUNTS[split])
            comparison[split] = {'original0088_ensemble': endpoint(original[split], truth, ages),
                'new_LGB_mean': endpoint(means[split], truth, ages),
                'diagnostic_half_new_LGB_half_old_GRU': endpoint(.5*means[split]+.5*np.mean(old_gru, axis=0), truth, ages),
                'ensemble_model_count_matched': len(seeds) == 3}
    best = Path(cfg['reference_archive'])
    benchmark = read_json(best/'benchmark.json')
    with (best/'candidates'/benchmark['filename']).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream); next(reader)
        scored = np.array([[float(row[1]), float(row[2])] for row in reader])
    np.testing.assert_array_equal(original['future'], scored)
    output = suite/'提交候选'
    output.mkdir(exist_ok=True)
    sample = Path(cfg['test_dir'])/'sample_submission.csv'
    single = np.maximum(np.asarray(np.load(model_root(suite, chosen, 20261026)/'future_raw_scaled.npy'), dtype='float64'), 0.)
    old_single = old_group(cfg, 'lgb', 'future')[0]
    candidates = []
    def candidate(label, values, description, models):
        return checked_csv(output/('CarbonGlobe_V32_'+label+'_CG52814_R2initial_nonnegative.csv'), values, sample,
            {'purpose': description, 'model_provenance': models,
             'source_old_full_archive': cfg['old_full_archive'],
             'source_best_archive': cfg['reference_archive'],
             'test_initial_transform_officially_confirmed': False})
    candidates.append(candidate(chosen+'_single_seed26', single, '新方案独立表现；先与同种子旧LightGBM对照', new[20261026]['model_sha256']))
    candidates.append(candidate('F0_old_single_seed26', old_single, '旧同种子LightGBM独立对照，区别于0.106的旧三次平均', read_json(Path(cfg['old_full_archive'])/'lgb_seed20261026'/'metrics.json')['results']['profile']['model_sha256']))
    if supported:
        fused = .5*means['future']+.5*np.mean(old_group(cfg, 'gru', 'future'), axis=0)
        old_index = read_json(Path(cfg['reference_archive'])/'manifest.json')['files']
        gru_models = {name: digest for name, digest in old_index.items()
                      if name.startswith('gru_history40_seed') and name.endswith('/best_profile.pt')}
        candidates.append(candidate(chosen+'_LGBmean3_GRUmean3', fused,
            '替换整个50%LightGBM分支；三个新LightGBM组与三个原GRU等权平均',
            {'new_LGB': {str(seed): new[seed]['model_sha256'] for seed in seeds}, 'original_GRU': gru_models}))
    full_check = preservation(suite, cfg, full=True)
    fit_count = len(list((suite/'models').glob('*/*_fit.json')))
    expected_fits = 34+(4 if chosen != 'F3' else 60) if core['replication_selected'] else 34
    if fit_count != expected_fits:
        raise ValueError('Unexpected completed full regressor count')
    summary = {'finished_at': now(), 'chosen_new_scheme': chosen, 'seeds_completed': seeds,
        'replication_criteria_met_all_seeds': supported, 'replication_gates': repeat_gates,
        'replication_direction_and_target_support': direction_support,
        'core': core, 'replicated_models': new, 'comparison': comparison,
        'completed_regressors': fit_count, 'expected_regressors': expected_fits,
        'original0088_future_reconstruction_exact': True, 'candidates': candidates,
        'preservation': full_check, 'public_scores_unknown': True, 'uploaded': False,
        'quota': {'status': 'must_confirm_on_Kaggle_before_manual_upload', 'automatic_submission': False},
        'figures_created': 0, 'attention_network_or_stacking_trained': False}
    write_json(suite/'完整实验结果.json', summary)
    lines = ['# V3.2：完整初态与林龄信息全量实验', '', f"完成时间：{summary['finished_at']}。", '',
        f"三个核心方案全部完成，共34个回归器。本轮合计完成{fit_count}个回归器。每套方案覆盖52,814个训练站点、15种林龄和792,210条40年轨迹。", '',
        '338个验证站点和1,000个历史检查站点始终未纳入训练。历史检查集合过去已经查看过，不能称为新盲测。', '',
        '| 同种子方案 | 特征数 | 验证MSE | 历史检查MSE | 验证相对旧对照变化 |',
        '|---|---:|---:|---:|---:|']
    old = core['old_same_seed']
    lines.append(f"| F0 旧初态信息 | 446 | {old['validation']['nonnegative']['score']:.8f} | {old['historical_check']['nonnegative']['score']:.8f} | 基准 |")
    for scheme, label in [('F1', '完整105项初态'), ('F2', '增加林龄参考'), ('F3', '分林龄模型')]:
        value = core['results'][scheme]['metrics']
        lines.append(f"| {scheme} {label} | {WIDTHS[scheme]} | {value['val']['nonnegative']['score']:.8f} | {value['holdout']['nonnegative']['score']:.8f} | {core['gates'][scheme]['validation_relative_change']:+.2%} |")
    lines += ['', '误差越低越好。以上比较都使用20261026同一种子；F3同时增加模型数量，不能把变化全部归因于林龄信息。', '',
        f"后续重复方案：{core['replication_selected'] or '没有方案达到预定门槛，未追加训练'}。已完成种子：{seeds}。", '',
        f"额外种子的改善方向及分目标检查均支持保留：{supported}。首种子需要总MSE降低至少2%才启动重复；额外种子要求改善方向一致，并满足分目标和历史检查的2%上限。这不能代替统计显著性检验。", '',
        '分目标、全部15种林龄（包括边界500年组）、原始负预测比例、最终零值比例、轮数、耗时及权重哈希见完整JSON。', '',
        '林龄参考仅使用同站点的已知初态，按真实林龄的自然对数插值；超过500年时取500年初态作为参考，不限制最终预测。保留有符号GPP/NPP，没有统一裁掉七项输入负值，也没有加入35米上限。', '',
        '未来预测尚无真实标签，分布检查不能证明未来准确率。原经验R2还原仍未获得主办方公式确认。本轮没有改动这一处理，以保证对照一致。', '',
        '## 手动提交候选', '']
    for i, item in enumerate(candidates, 1):
        lines += [f"{i}. `{item['filename']}`：{item['purpose']}。", '']
    lines += ['每份文件均逐行核对185,130行、列名、ID顺序、唯一ID、非负有限数值和保存后数值完全一致；预测已经处于提交尺度，没有二次归一化。', '',
        '请在Kaggle页面确认当天剩余额度后手动提交，建议先提交新独立方案，再根据用途安排对照和融合。没有自动上传或提交。', '',
        '原0.088封存版本继续保留；这些新模型的公开分数尚不清楚。没有制作消融图，没有训练林龄注意力网络或二层融合。', '']
    (suite/'完整实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(suite/'finalized.json', {'completed_at': now(), 'regressors': fit_count, 'candidates': len(candidates)})
    progress(suite, 'finalize', 'complete', regressors=fit_count, candidates=len(candidates))


def archive(suite, cfg):
    suite = Path(suite)
    completed = read_json(suite/'finalized.json')
    path = Path(cfg['project'])/'artifacts/releases'/('V32_initial_age_full_'+cfg['run_id'])
    path.mkdir(parents=True, exist_ok=True)
    selected = []
    for source in suite.rglob('*'):
        if not source.is_file():
            continue
        relative = source.relative_to(suite)
        if relative.parts[0] in ['derived'] or source.name.endswith(('.lock', '.tmp')):
            continue
        if source.name in ['queue_state.json', 'worker_progress.json', '训练进度.md', 'archive_record.json']:
            continue
        if source.suffix in ['.log'] or source.name.endswith('_progress.json'):
            continue
        selected.append((source, relative))
    files = {}
    for source, relative in selected:
        target = path/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = sha256(source)
        if target.exists() and sha256(target) != expected:
            raise ValueError('Archive destination already contains another version: '+str(relative))
        if not target.exists():
            shutil.copy2(source, target)
        if sha256(target) != expected:
            raise ValueError('Archive copy verification failed')
        files[relative.as_posix()] = expected
    write_json(path/'manifest.json', {'created_at': now(), 'files': files, 'derived_inputs_not_copied': True,
        'original_data_not_copied': True, 'completed': completed})
    doc = Path(cfg['project'])/'docs'
    for name, source in [('v32_full_training_results_2026-10-30.md', suite/'完整实验报告.md'),
                         ('v32_full_training_results_2026-10-30.json', suite/'完整实验结果.json')]:
        target = doc/name
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError('Result document name already exists with different content')
        if not target.exists():
            shutil.copy2(source, target)
    write_json(suite/'archive_record.json', {'completed_at': now(), 'archive': str(path),
        'files_copied_and_verified': len(files), 'manifest_sha256': sha256(path/'manifest.json'),
        'original_sources_preserved': preservation(suite, cfg), 'uploaded': False})
    progress(suite, 'archive', 'complete', archive=str(path), files=len(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--operation', choices=['prepare', 'baseline', 'fit', 'core_evaluate', 'finalize', 'archive'], required=True)
    parser.add_argument('--scheme', choices=['F1', 'F2', 'F3'])
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--age-index', type=int, default=-1)
    parser.add_argument('--target-index', type=int, default=0)
    args = parser.parse_args()
    cfg = read_json(args.suite/'config.json')
    if args.operation == 'fit':
        fit(args.suite, cfg, args.scheme, args.seed, None if args.age_index < 0 else args.age_index, args.target_index)
    else:
        globals()[args.operation](args.suite, cfg)
