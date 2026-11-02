"""Read-only sources, train-only scaling and known-initial age references."""
from __future__ import annotations
import csv
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
DEPENDENCIES = Path(__file__).resolve().parent/'project'
if not (DEPENDENCIES/'src').exists(): DEPENDENCIES = PROJECT
sys.path[:0] = [str(DEPENDENCIES/'src'), str(DEPENDENCIES/'scripts/resilient_v2')]
from io_support import read_json, write_json, replace_retry
from carbonglobe.core import AGES, SCALE, SCENARIOS, now, sha256, source_fingerprint, metric
from carbonglobe.data import zip_memmap
from carbonglobe.profile_data import restore_future

COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000, 'future': 12342}


def resources():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ('total', 'available', 'totalpage', 'availpage', 'virtual', 'availvirtual', 'extended')]
    m = Memory(); m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {'free_system_GiB': m.available/2**30, 'physical_total_GiB': m.total/2**30}


def progress(suite, job, stage, **details):
    item = {'updated_at': now(), 'pid': os.getpid(), 'job': job, 'stage': stage,
            **details, 'resources': resources()}
    write_json(Path(suite)/'worker_progress.json', item)
    write_json(Path(suite)/(job+'_progress.json'), item)
    print(json.dumps(item, ensure_ascii=True, allow_nan=False), flush=True)


def reference(raw, years, dtype='float32'):
    """site x age x query-year x 7, using only the seven known initial states."""
    raw = np.asarray(raw, dtype='float64')
    if raw.ndim != 3 or raw.shape[1:] != (15, 7):
        raise ValueError('Initial state must be site x 15 published ages x 7')
    years = np.asarray(years, dtype='float64').reshape(-1)
    query = np.clip(AGES[:, None]+years[None], AGES[0], AGES[-1])
    hi = np.searchsorted(AGES, query, side='right').clip(1, 14)
    lo = hi-1
    w = (np.log(query)-np.log(AGES[lo]))/(np.log(AGES[hi])-np.log(AGES[lo]))
    return (raw[:, lo]+(raw[:, hi]-raw[:, lo])*w[None, :, :, None]).astype(dtype)


def context_features(raw, stats):
    own = (raw-stats['y_mean'])/stats['y_std']
    profile = np.concatenate([own[:, :, 0], own[:, :, 1]], axis=1)
    ref = reference(raw, [20, 40])
    refs = np.concatenate([(ref[:, :, j]-stats['y_mean'])/stats['y_std'] for j in range(2)] +
                          [(ref[:, :, j]-raw)/stats['y_std'] for j in range(2)], axis=-1)
    context = np.concatenate([own, np.broadcast_to(profile[:, None], (len(raw), 15, 30)), refs], axis=-1)
    if context.shape != (len(raw), 15, 65):
        raise ValueError('Known-initial context dimension mismatch')
    return context.astype('float32')


def tree_features(base, initial, rows):
    scalar = np.asarray(rows).ndim == 0
    rows = np.asarray(rows, dtype='int64').reshape(-1)
    s, a = rows//15, rows%15
    raw = np.asarray(initial[s], dtype='float32')
    own = raw[np.arange(len(rows)), a]
    refs = reference(raw, [20, 40], dtype='float64')[np.arange(len(rows)), a]
    result = np.empty((len(rows), 474), dtype='float64')
    result[:, :416] = base[rows]
    result[:, 416:431] = raw[:, :, 0]
    result[:, 431:446] = raw[:, :, 1]
    result[:, 446:453], result[:, 453:460] = refs[:, 0], refs[:, 1]
    result[:, 460:467], result[:, 467:474] = refs[:, 0]-own, refs[:, 1]-own
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite tree feature')
    return result[0] if scalar else result


def sources(cfg, split):
    cache = Path(cfg['cache']); derived = Path(cfg['derived'])
    initial = np.load(derived/(split+'_initial.npy'), mmap_mode='r', allow_pickle=False)
    if split == 'future':
        climate = [zip_memmap(Path(cfg['test_dir'])/('test_'+s+'.npz'), 'test_x.npy') for s in SCENARIOS]
        ids, labels = None, None
    else:
        climate = np.load(Path(cfg['data_dir'])/'data_global/glob_X_fea.npy', mmap_mode='r', allow_pickle=False)
        ids = np.load(cache/(split+'_ids.npy'), mmap_mode='r', allow_pickle=False)
        labels = np.load(cache/(split+'_y.npy'), mmap_mode='r', allow_pickle=False)
    if initial.shape != (COUNTS[split], 15, 7) or initial.flags.writeable:
        raise ValueError('Invalid/writable initial cache')
    return {'split': split, 'initial': initial, 'x': climate, 'ids': ids, 'y': labels, 'sites': COUNTS[split]}


def cpu_batch(data, sites, stats):
    sites = np.asarray(sites, dtype='int64')
    if data['split'] == 'future':
        x = np.empty((len(sites), 40, 12, 136), dtype='float32')
        for si in range(2):
            mask = sites//6171 == si
            if mask.any(): x[mask] = data['x'][si][sites[mask] % 6171]
    else:
        x = np.array(data['x'][data['ids'][sites]], dtype='float32')
    x -= stats['x_mean']
    x /= np.where(stats['x_active'], stats['x_std'], 1.)
    x[..., ~stats['x_active']] = 0.
    raw = np.array(data['initial'][sites], dtype='float32')
    refs = reference(raw, np.arange(1, 41))
    inputs = {'climate': x, 'context': context_features(raw, stats),
              'ref_z': ((refs-stats['y_mean'])/stats['y_std']).astype('float32'),
              'ref_scaled': (refs[..., :2]/SCALE).astype('float32')}
    if not all(np.isfinite(v).all() for v in inputs.values()):
        raise ValueError('Nonfinite input after train-only normalization')
    truth = None
    if data['y'] is not None:
        truth = (np.array(data['y'][sites, :, 1:, :2], dtype='float32')/SCALE).astype('float32')
    return inputs, truth


def cuda_batch(batch):
    import torch
    inputs, truth = batch
    values = {k: torch.from_numpy(np.ascontiguousarray(v)).to('cuda') for k, v in inputs.items()}
    truth = None if truth is None else torch.from_numpy(np.ascontiguousarray(truth)).to('cuda')
    return values, truth


def tree_arrays(cfg, split):
    root = Path(cfg['derived']) if split == 'future' else Path(cfg['cache'])
    base = np.load(root/(split+'_features.npy'), mmap_mode='r', allow_pickle=False)
    initial = np.load(Path(cfg['derived'])/(split+'_initial.npy'), mmap_mode='r', allow_pickle=False)
    target = None if split == 'future' else np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r', allow_pickle=False)
    return base, initial, target


def scalar_score(p, y):
    p, y = np.asarray(p, dtype='float64'), np.asarray(y, dtype='float64')
    return {'raw_mse': float(np.mean((p-y)**2)),
            'nonnegative_mse': float(np.mean((np.maximum(p, 0.)-y)**2)),
            'raw_negative_fraction': float(np.mean(p < 0.))}


def save_torch(path, value):
    import torch
    path = Path(path); temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary); replace_retry(temporary, path)


def check_preservation(cfg, suite, full=False):
    before = read_json(Path(suite)/'preservation_before.json')
    if source_fingerprint(cfg)[0] != before['original_fingerprint']:
        raise ValueError('Original historical metadata changed')
    for path, expected in before['future_metadata'].items():
        p = Path(path); st = p.stat()
        if {'size': st.st_size, 'mtime_ns': st.st_mtime_ns} != expected:
            raise ValueError('Original future metadata changed')
    for rel, expected in read_json(Path(suite)/'source_sha256.json').items():
        if sha256(Path(suite)/'source'/rel) != expected:
            raise ValueError('Frozen running code changed: '+rel)
    if full:
        for path, expected in before['verified'].items():
            if sha256(path) != expected: raise ValueError('Reference/source hash changed: '+path)
    return {'checked_at': now(), 'metadata_preserved': True, 'source_verified': True, 'full_hash_recheck': full}


def prepare(cfg, suite):
    suite = Path(suite); cache = Path(cfg['cache']); derived = Path(cfg['derived'])
    verified = {}; ids = []; metadata = read_json(cache/'metadata.json')
    fingerprint, original = source_fingerprint(cfg)
    if fingerprint != metadata['identity']['original_source_fingerprint']:
        raise ValueError('Historical source identity differs from validated cache')
    for split in ('train', 'val', 'holdout'):
        for suffix in ('ids.npy', 'y.npy', 'features.npy', 'target.npy'):
            path = cache/(split+'_'+suffix); digest = sha256(path)
            if digest != metadata['sha256'][path.name]: raise ValueError('Cache hash changed: '+path.name)
            verified[str(path)] = digest
        d = sources(cfg, split)
        if d['y'].shape != (COUNTS[split], 15, 41, 7): raise ValueError('Unexpected annual label shape')
        ids.append(np.array(d['ids']))
        for first in range(0, COUNTS[split], 512):
            np.testing.assert_array_equal(d['initial'][first:first+512], d['y'][first:first+512, :, 0])
        progress(suite, 'prepare', 'historical_verified', split=split, sites=COUNTS[split])
    if len(np.unique(np.concatenate(ids))) != 54152: raise ValueError('Site split overlap')
    for name, expected in read_json(Path(cfg['derived_suite'])/'derived_sha256.json').items():
        path = derived/name
        if sha256(path) != expected: raise ValueError('Derived source hash changed: '+name)
        verified[str(path)] = expected
    norm = cache/'stats.npz'
    if sha256(norm) != metadata['sha256'][norm.name]: raise ValueError('Train normalization changed')
    verified[str(norm)] = sha256(norm)
    stats = dict(np.load(norm, allow_pickle=False))
    stats['x_active'] = stats['x_std'] > np.float32(1.01e-8)
    np.savez(suite/'normalization.npz', **stats)
    best = Path(cfg['best_archive']); manifest = best/'manifest.json'
    for rel, expected in read_json(manifest)['files'].items():
        path = best/rel
        if sha256(path) != expected: raise ValueError('Frozen 0.085 file changed: '+rel)
        verified[str(path)] = expected
    verified[str(manifest)] = sha256(manifest)
    # Freeze the additional local predictions used for historical comparisons.
    old = Path(cfg['old_full_archive']); old_manifest = read_json(old/'manifest.json')['files']
    for seed in cfg['seeds']:
        for split, window in [('val', 'validation'), ('holdout', 'historical_check')]:
            rels = [f'lgb_seed{seed}/profile_{split}_endpoint.npy',
                    f'gru_history40_seed{seed}/profile_{window}_trajectory.npy']
            for rel in rels:
                path = old/rel
                if sha256(path) != old_manifest[rel]: raise ValueError('Old comparison prediction changed')
                verified[str(path)] = old_manifest[rel]
            path = Path(cfg['derived_suite'])/'models'/f'F4_seed{seed}'/('pooled_height_'+split+'.npy')
            if not path.exists():
                path = path.with_name(split+'_raw_scaled.npy')
            verified[str(path)] = sha256(path)
    from v34_finalize import frozen
    for split, expected in [('val', .00504219), ('holdout', .00968513)]:
        truth = np.load(cache/(split+'_target.npy'), mmap_mode='r')
        score = metric(frozen(cfg, split), truth)['score']
        if abs(score-expected) > 1e-7: raise ValueError('0.085 comparison reconstruction mismatch')
    future_meta = {}
    for name in ('test_ssp126.npz', 'test_ssp585.npz', 'sample_submission.csv', 'sites_ssp.csv'):
        path = Path(cfg['test_dir'])/name; st = path.stat()
        future_meta[str(path)] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    for si, scenario in enumerate(SCENARIOS):
        y0 = zip_memmap(Path(cfg['test_dir'])/('test_'+scenario+'.npz'), 'test_y0.npy')
        ini = np.load(derived/'future_initial.npy', mmap_mode='r')
        for first in range(0, 6171, 256):
            stop = min(6171, first+256)
            np.testing.assert_array_equal(restore_future(y0[first:stop]), ini[si*6171+first:si*6171+stop])
    write_json(suite/'preservation_before.json', {'created_at': now(), 'original_fingerprint': fingerprint,
        'original_metadata': original, 'future_metadata': future_meta, 'verified': verified})
    report = {'finished_at': now(), 'sites': COUNTS, 'train_trajectories': 792210,
        'all_sources_read_only': True, 'splits_disjoint': True, 'all15_initial_age_rows_verified': True,
        'baseline0085_manifest_verified': True, 'future_R2_matches_frozen_cache': True,
        'test_transform_officially_confirmed': False,
        'train_only_inactive_raw_channels': np.flatnonzero(~stats['x_active']).tolist(),
        'future_labels_read': False, 'resources': resources()}
    write_json(suite/'preparation_checks.json', report)
    progress(suite, 'prepare', 'complete', checks=report)


def checked_csv(path, prediction, sample):
    path = Path(path); prediction = np.asarray(prediction, dtype='float64')
    if prediction.shape != (185130, 2) or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError('Final prediction shape, finite or nonnegative check failed')
    ids = []
    with Path(sample).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['id', 'height', 'agb']: raise ValueError('Unexpected sample columns')
        ids = [r['id'] for r in reader]
    if len(ids) != 185130 or len(set(ids)) != len(ids): raise ValueError('Invalid sample ids')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['id', 'height', 'agb'])
        writer.writerows((name, float(row[0]), float(row[1])) for name, row in zip(ids, prediction))
    replace_retry(temporary, path)
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if [r['id'] for r in rows] != ids: raise ValueError('CSV order changed')
    parsed = np.array([[float(r['height']), float(r['agb'])] for r in rows])
    np.testing.assert_array_equal(parsed, prediction)
    return {'file': str(path), 'rows': len(ids), 'sha256': sha256(path), 'sample_order_exact': True,
            'roundtrip_exact': True, 'already_scaled_no_second_normalization': True, 'uploaded': False}
