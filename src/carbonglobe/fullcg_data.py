"""Derived historical splits and bounded, read-only access to the CG sources."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .core import AGES, SCALE, check_splits, now, read_json, sha256, source_fingerprint, write_json
from .data import climate_summary, combine_features

CACHE_VERSION = 'expanded_cg_52814_v1'


class Moments:
    def __init__(self, width):
        self.n = 0
        self.mean = np.zeros(width, dtype=np.float64)
        self.m2 = np.zeros(width, dtype=np.float64)

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1, len(self.mean))
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Empty or nonfinite population-moment block')
        n = len(values)
        center = values.mean(0)
        delta = center - self.mean
        self.m2 += ((values - center) ** 2).sum(0) + delta ** 2 * self.n * n / (self.n + n)
        self.mean += delta * n / (self.n + n)
        self.n += n

    def arrays(self):
        if not self.n:
            raise ValueError('No training observations for normalization')
        return self.mean.astype('float32'), np.maximum(np.sqrt(self.m2 / self.n), 1e-8).astype('float32')


def expanded_partition(n_sites, original_train, validation, historical_check):
    """All historical sites except the two explicitly retained evaluation sets."""
    arrays = [np.asarray(a) for a in [original_train, validation, historical_check]]
    for a in arrays:
        if a.ndim != 1 or not len(a) or a.dtype.kind not in 'iu':
            raise ValueError('Site ids must be nonempty one-dimensional integers')
        if len(np.unique(a)) != len(a) or a.min() < 0 or a.max() >= n_sites:
            raise ValueError('Duplicate or out-of-range site id')
    original_train, validation, historical_check = arrays
    check_splits(original_train, validation, n_sites)
    check_splits(original_train, historical_check, n_sites)
    check_splits(validation, historical_check, n_sites)
    train = np.setdiff1d(np.arange(n_sites, dtype=np.int64), np.concatenate([validation, historical_check]))
    if not np.isin(original_train, train).all():
        raise ValueError('Expanded split lost original training sites')
    return {'train': train, 'val': validation.astype('int64'), 'holdout': historical_check.astype('int64')}


def derived_splits(config):
    root = Path(config['data_dir'])
    x = np.load(root / 'data_global/glob_X_fea.npy', mmap_mode='r', allow_pickle=False)
    old = {s: np.loadtxt(root / (s + '.csv'), dtype='int64', ndmin=1) for s in ['train', 'val', 'test']}
    all_old = np.concatenate(list(old.values()))
    if len(all_old) != len(x) or not np.array_equal(np.sort(all_old), np.arange(len(x))):
        raise ValueError('Original CG split files do not partition the historical array')
    held_path = Path(config['artifact_dir']) / 'runs' / config['historical_check_run'] / 'holdout_site_ids.npy'
    held = np.load(held_path, allow_pickle=False)
    result = expanded_partition(len(x), old['train'], old['val'], held)
    counts = {k: len(v) for k, v in result.items()}
    if counts != {'train': 52814, 'val': 338, 'holdout': 1000} or len(x) != 54152:
        raise ValueError('Unexpected expanded split counts: ' + repr(counts))
    return result, {'historical_sites': len(x), 'original_counts': {k: len(v) for k, v in old.items()},
                    'counts': counts, 'held_ids_sha256': sha256(held_path),
                    'original_test_csv_sha256': sha256(root / 'test.csv'),
                    'id_sha256': {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in result.items()}}


def prepare_expanded(config, report=print):
    started = time.perf_counter()
    fingerprint, sources = source_fingerprint(config)
    split_ids, split_info = derived_splits(config)
    identity = {'version': CACHE_VERSION, 'original_source_fingerprint': fingerprint, 'splits': split_info}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(config['artifact_dir']) / 'cache' / ('cg_expanded_' + identity_hash[:16])
    marker = cache / 'metadata.json'
    if marker.exists():
        metadata = read_json(marker)
        if metadata['identity'] != identity:
            raise ValueError('Expanded cache identity mismatch')
        for name, digest in metadata['sha256'].items():
            if sha256(cache / name) != digest:
                raise ValueError('Changed expanded derived cache: ' + name)
        report('Expanded cache verified: ' + str(cache))
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / 'build_status.json', {'status': 'building', 'started_at': now(), 'identity': identity})
    root = Path(config['data_dir'])
    chunk = int(config['site_chunk'])
    for split, ids in split_ids.items():
        np.save(cache / (split + '_ids.npy'), ids, allow_pickle=False)
        annual = np.lib.format.open_memmap(cache / (split + '_y.npy'), mode='w+', dtype='float32',
                                          shape=(len(ids), 15, 41, 7))
        for j, age in enumerate(AGES):
            raw_y = np.load(root / f'data_global/glob_Y{age:03d}.npy', mmap_mode='r', allow_pickle=False)
            if raw_y.shape != (54152, 41, 12, 7) or raw_y.dtype != np.float32 or raw_y.flags.writeable:
                raise ValueError('Unexpected CG label source')
            for start in range(0, len(ids), 256):
                block = raw_y[ids[start:start + 256], :, 11, :]
                if not np.isfinite(block).all():
                    raise ValueError('Nonfinite annual labels')
                annual[start:start + len(block), j] = block
            report(f'Annual cache {split}: initial age {age}, {len(ids):,} sites')
            del raw_y
        annual.flush()
        del annual
    x_stats = Moments(136)
    raw_x = np.load(root / 'data_global/glob_X_fea.npy', mmap_mode='r', allow_pickle=False)
    if raw_x.shape != (54152, 40, 12, 136) or raw_x.flags.writeable:
        raise ValueError('Unexpected or writable CG forcing source')
    for split, ids in split_ids.items():
        features = np.lib.format.open_memmap(cache / (split + '_features.npy'), mode='w+',
                                            dtype='float32', shape=(len(ids) * 15, 416))
        endpoint = np.lib.format.open_memmap(cache / (split + '_target.npy'), mode='w+',
                                            dtype='float32', shape=(len(ids) * 15, 2))
        y = np.load(cache / (split + '_y.npy'), mmap_mode='r')
        last_report = time.perf_counter()
        for start in range(0, len(ids), chunk):
            selected = ids[start:start + chunk]
            block = np.array(raw_x[selected], dtype='float32')
            if split == 'train':
                x_stats.add(block)
            initial = np.array(y[start:start + len(selected), :, 0])
            rows = slice(start * 15, (start + len(selected)) * 15)
            features[rows] = combine_features(climate_summary(block), initial)
            endpoint[rows] = np.asarray(y[start:start + len(selected), :, -1, :2]).reshape(-1, 2) / SCALE
            if time.perf_counter() - last_report >= 20:
                report(f'Forcing and endpoint features {split}: {start + len(selected):,}/{len(ids):,} sites')
                last_report = time.perf_counter()
        features.flush(); endpoint.flush()
        del features, endpoint, y
        report(f'Forcing and endpoint features {split}: complete, {len(ids) * 15:,} rows')
    del raw_x
    y_stats = Moments(7)
    age_sum = np.zeros((15, 41, 7), dtype='float64')
    y = np.load(cache / 'train_y.npy', mmap_mode='r')
    for start in range(0, len(y), 128):
        block = np.array(y[start:start + 128], dtype='float64')
        y_stats.add(block)
        age_sum += block.sum(0)
    age_series = age_sum / len(y)
    years = np.arange(41, dtype='float64') - 20
    slope = (age_series * years[None, :, None]).sum(1) / (years ** 2).sum()
    xm, xs = x_stats.arrays(); ym, ys = y_stats.arrays()
    np.savez(cache / 'stats.npz', x_mean=xm, x_std=xs, y_mean=ym, y_std=ys,
             age_mean=age_series.mean(1).astype('float32'), age_slope=slope.astype('float32'))
    after, _ = source_fingerprint(config)
    if after != fingerprint:
        raise ValueError('Original source metadata changed during cache construction')
    metadata = {'created_at': now(), 'identity': identity, 'identity_hash': identity_hash, 'sources': sources,
                'normalization_fit': '52,814 training sites only; no validation, historical-check or future values',
                'historical_check_previously_inspected': True,
                'annual_order': 'site, initial_age, state_year_0_to_40, target_7',
                'seconds': time.perf_counter() - started,
                'sha256': {p.name: sha256(p) for p in sorted(cache.iterdir()) if p.suffix in ['.npy', '.npz']}}
    write_json(marker, metadata)
    write_json(cache / 'build_status.json', {'status': 'complete', 'completed_at': now()})
    report('Expanded historical cache complete: ' + str(cache))
    return cache


def site_blocks(n_sites, block_sites, seed, epoch):
    if block_sites < 1:
        raise ValueError('Block size must be positive')
    order = np.random.default_rng(seed + epoch).permutation(n_sites)
    for start in range(0, n_sites, block_sites):
        yield order[start:start + block_sites]


def open_stream(config, cache, split):
    return {'x': np.load(Path(config['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r'),
            'y': np.load(Path(cache) / (split + '_y.npy'), mmap_mode='r'),
            'ids': np.load(Path(cache) / (split + '_ids.npy'), mmap_mode='r')}


def normalized_block(data, positions, stats):
    from .v2 import normalize_initial
    ids = data['ids'][positions]
    climate = np.array(data['x'][ids], dtype='float32')
    climate -= stats['x_mean']; climate /= stats['x_std'] + 1e-10
    annual = np.array(data['y'][positions], dtype='float32')
    initial, base = normalize_initial(annual[:, :, 0].reshape(-1, 7), stats)
    truth = (annual[:, :, 1:, :2].reshape(-1, 40, 2) / SCALE).astype('float32')
    return {'climate': climate, 'initial': initial, 'base': base, 'truth': truth,
            'age': np.tile(AGES, len(positions)).astype('float32')}
