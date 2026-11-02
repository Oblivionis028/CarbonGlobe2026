from __future__ import annotations
from pathlib import Path
import numpy as np
from .core import AGES, check_splits, read_json, sha256, source_fingerprint, write_json


def prepare_annual(config):
    fingerprint, sources = source_fingerprint(config)
    cache = Path(config['artifact_dir']) / 'cache' / ('annual_v1_' + fingerprint[:16])
    marker = cache / 'metadata.json'
    if marker.exists():
        meta = read_json(marker)
        if meta['fingerprint'] != fingerprint:
            raise ValueError('Annual cache provenance mismatch')
        for name, digest in meta['sha256'].items():
            if sha256(cache / name) != digest:
                raise ValueError('Annual cache altered: ' + name)
        return cache
    root = Path(config['data_dir'])
    x = np.load(root / 'data_global/glob_X_fea.npy', mmap_mode='r', allow_pickle=False)
    ids = {s: np.loadtxt(root / f'{s}.csv', dtype=np.int64, ndmin=1) for s in ['train', 'val']}
    check_splits(ids['train'], ids['val'], len(x))
    cache.mkdir(parents=True, exist_ok=True)
    for split, index in ids.items():
        target = np.lib.format.open_memmap(cache / f'{split}_y.npy', mode='w+', dtype='float32',
                                           shape=(len(index), 15, 41, 7))
        for j, age in enumerate(AGES):
            y = np.load(root / f'data_global/glob_Y{age:03d}.npy', mmap_mode='r', allow_pickle=False)
            for start in range(0, len(index), 32):
                target[start:start + 32, j] = y[index[start:start + 32], :, 11, :]
            del y
        target.flush()
        del target
        np.save(cache / f'{split}_ids.npy', index, allow_pickle=False)
        print(f'Annual cache: {split}, {len(index)} sites', flush=True)
    # Training-only population moments; do not fit on validation or future data.
    count, mean, m2 = 0, np.zeros(136), np.zeros(136)
    for start in range(0, len(ids['train']), 16):
        values = np.asarray(x[ids['train'][start:start + 16]], dtype=np.float64).reshape(-1, 136)
        n = len(values)
        center = values.mean(0)
        local_m2 = ((values - center) ** 2).sum(0)
        delta = center - mean
        m2 += local_m2 + delta ** 2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    y = np.load(cache / 'train_y.npy', mmap_mode='r')
    ym = np.asarray(y).mean(axis=(0, 1, 2), dtype=np.float64)
    ys = np.asarray(y).std(axis=(0, 1, 2), dtype=np.float64)
    # Define this prior explicitly instead of importing a full-dataset label prior.
    age_series = y.mean(axis=0, dtype=np.float64)
    years = np.arange(41, dtype=np.float64) - 20.
    slopes = (age_series * years[None, :, None]).sum(1) / (years ** 2).sum()
    np.savez(cache / 'stats.npz', x_mean=mean.astype('float32'),
             x_std=np.maximum(np.sqrt(m2 / count), 1e-8).astype('float32'),
             y_mean=ym.astype('float32'), y_std=np.maximum(ys, 1e-8).astype('float32'),
             age_mean=age_series.mean(1).astype('float32'), age_slope=slopes.astype('float32'))
    write_json(marker, {'fingerprint': fingerprint, 'sources': sources,
                         'annual_order': 'site, initial_age, state_year_0_to_40, target_7',
                         'normalization': 'population moments from official training sites only',
                         'age_mean': 'training-site mean over 41 annual states per initial age',
                         'age_slope': 'OLS slope of training-site mean trajectory against year 0..40',
                         'sha256': {p.name: sha256(p) for p in cache.iterdir() if p.suffix in ['.npy', '.npz']}})
    return cache


def open_annual(config, cache, split):
    root = Path(config['data_dir'])
    return {'x': np.load(root / 'data_global/glob_X_fea.npy', mmap_mode='r'),
            'y': np.load(Path(cache) / f'{split}_y.npy', mmap_mode='r'),
            'ids': np.load(Path(cache) / f'{split}_ids.npy', mmap_mode='r')}


def load_stats(cache):
    with np.load(Path(cache) / 'stats.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
