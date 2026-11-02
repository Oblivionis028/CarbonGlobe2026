"""Read-only full-site data and paired 15-age context features."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .core import AGES, SCALE, SCENARIOS, now, metric, source_fingerprint, sha256
from .data import climate_summary, zip_memmap
from io_support import read_json, write_json, replace_retry

ARMS = ('control', 'profile')
OFFSET = np.array([-.900947, -.401412, -.532395, .117938, .259026, .127815, .084656])
FACTOR = np.array([.876341, .876, .8413, .954, .844, .8438, .8588])


def restore_future(y):
    return ((np.asarray(y, dtype='float64') - OFFSET) / FACTOR).astype('float32')


def age_profile(initial, stats=None):
    initial = np.asarray(initial)
    if initial.ndim != 3 or initial.shape[1:] != (15, 7):
        raise ValueError('Expected site x 15 ages x 7 known initial values')
    h, a = initial[:, :, 0], initial[:, :, 1]
    if stats is not None:
        h = (h - stats['y_mean'][0]) / (stats['y_std'][0] + 1e-10)
        a = (a - stats['y_mean'][1]) / (stats['y_std'][1] + 1e-10)
    return np.concatenate([h, a], 1).astype('float32')


def initial_features(initial, stats, arm):
    from .v2 import normalize_initial
    if arm not in ARMS:
        raise ValueError('Unknown context arm')
    own, base = normalize_initial(initial.reshape(-1, 7), stats)
    context = np.repeat(age_profile(initial, stats), 15, axis=0)
    if arm == 'control':
        context.fill(0.)
    return np.concatenate([own, context], 1).astype('float32'), base


def status(suite, name, stage, **values):
    root = Path(suite)
    data = {'updated_at': now(), 'family': name, 'stage': stage, **values}
    write_json(root / (name + '_progress.json'), data)
    output = Path(read_json(root / 'config.json')['output'])
    write_json(output / (name + '_进度.json'), data)
    print(json.dumps(data, ensure_ascii=True), flush=True)


def endpoint(p, y, ages=None):
    p, y = np.asarray(p), np.asarray(y)
    projected = np.maximum(p, 0.)
    error = (projected - y) * SCALE
    return {'raw': metric(p, y, ages), 'nonnegative': metric(projected, y, ages),
            'rmse_physical': np.sqrt(np.mean(error**2, 0)).tolist(),
            'raw_negative_fraction': (p < 0).mean(0).tolist(),
            'zero_fraction': (projected == 0).mean(0).tolist()}


def distribution(p):
    p = np.maximum(np.asarray(p, dtype='float64'), 0.)
    return {'mean_physical': (p*SCALE).mean(0).tolist(),
            'zero_fraction': (p == 0).mean(0).tolist(),
            'max_physical': (p*SCALE).max(0).tolist(), 'accuracy_estimate': False}


def snapshots(cfg, suite):
    root = Path(cfg['project'])
    paths = [*sorted((root/'src/carbonglobe').glob('*.py')),
             root/'scripts/run_profile_full.py', root/'configs/profile_full.json',
             root/'tests/test_profile_features.py',
             *sorted((root/'scripts/resilient_v2').glob('*.py'))]
    files = {}
    for source in paths:
        rel = source.relative_to(root)
        dest = Path(suite)/'source_snapshot'/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        files[rel.as_posix()] = sha256(dest)
    write_json(Path(suite)/'source_sha256.json', files)


def prepare(cfg, suite):
    """Reuse validated caches; create only compact known-initial-state profiles."""
    suite, cache = Path(suite), Path(cfg['cache'])
    suite.mkdir(parents=True, exist_ok=True)
    write_json(suite/'config.json', cfg)
    before, metadata = source_fingerprint(cfg)
    cached = read_json(cache/'metadata.json')
    if before != cached['identity']['original_source_fingerprint']:
        raise ValueError('Original historical sources differ from validated cache')
    counts = {'train': 52814, 'val': 338, 'holdout': 1000}
    sets, files = {}, {}
    for split, count in counts.items():
        for suffix in ['ids.npy', 'features.npy', 'target.npy', 'y.npy']:
            path = cache/(split+'_'+suffix)
            if sha256(path) != cached['sha256'][path.name]:
                raise ValueError('Existing cache changed: '+path.name)
        ids = np.load(cache/(split+'_ids.npy'), mmap_mode='r')
        if len(ids) != count or len(np.unique(ids)) != count:
            raise ValueError('Site count or unique site ids differ')
        sets[split] = np.array(ids)
        y = np.load(cache/(split+'_y.npy'), mmap_mode='r')
        if y.shape != (count, 15, 41, 7) or y.flags.writeable:
            raise ValueError('Unexpected raw annual label cache')
        p = np.empty((count,30), dtype='float32')
        for start in range(0,count,256):
            p[start:start+256] = age_profile(np.array(y[start:start+256,:,0]))
        np.save(suite/(split+'_profile.npy'),p,allow_pickle=False)
        files[split+'_profile.npy'] = sha256(suite/(split+'_profile.npy'))
    if len(np.unique(np.concatenate(list(sets.values())))) != 54152:
        raise ValueError('Site split overlap or missing sites')
    if sha256(cache/'stats.npz') != cached['sha256']['stats.npz']:
        raise ValueError('Training normalization changed')
    shutil.copy2(cache/'stats.npz', suite/'normalization.npz')
    shutil.copy2(Path(cfg['early_stats']), suite/'early20_normalization.npz')
    future_metadata = {}
    for name in ['test_ssp126.npz','test_ssp585.npz','sample_submission.csv','sites_ssp.csv']:
        path = Path(cfg['test_dir'])/name
        st = path.stat()
        future_metadata[str(path)] = {'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    frozen = Path(cfg['reference_archive'])
    manifest = read_json(frozen/'manifest.json')
    for rel, expected in manifest['files'].items():
        if sha256(frozen/rel) != expected:
            raise ValueError('R2 benchmark archive changed: '+rel)
    write_json(suite/'preservation_before.json', {'historical_fingerprint':before,
        'historical_metadata':metadata, 'R2_manifest_sha256':sha256(frozen/'manifest.json'),
        'R2_files':manifest['files'], 'profile_files':files,'future_metadata':future_metadata})
    snapshots(cfg, suite)
    protocol = {'created_at':now(), 'train_sites':52814, 'validation_sites':338,
        'historical_check_sites':1000, 'trajectories_per_epoch':792210,
        'profile_order':'15 heights then 15 agb values, each in published ascending age order',
        'profile_inputs':'known initial state only, never a future label',
        'history_input':'unchanged CG raw states',
        'future_input':'R2 seven-variable inverse, then original train-only normalization',
        'future_climate':'unchanged published values', 'test_transform_officially_confirmed':False,
        'arms':list(ARMS), 'difference':'30 context slots all zero versus actual same-site profile',
        'historical_check_previously_inspected':True,'uploaded':False}
    write_json(suite/'protocol.json',protocol)
    status(suite,'suite','prepared',counts=counts)


def tree_features(base, profile, indices, arm):
    rows = np.asarray(indices, dtype='int64')
    scalar = rows.ndim == 0
    rows = rows.reshape(-1)
    result = np.empty((len(rows),446), dtype='float64')
    result[:,:416] = base[rows]
    result[:,416:] = profile[rows//15] if arm == 'profile' else 0.
    return result[0] if scalar else result


def future_tree_blocks(cfg, size=32):
    for si, scenario in enumerate(SCENARIOS):
        path = Path(cfg['test_dir'])/('test_'+scenario+'.npz')
        x, y = zip_memmap(path,'test_x.npy'), zip_memmap(path,'test_y0.npy')
        for start in range(0,6171,size):
            stop = min(6171,start+size)
            initial = restore_future(y[start:stop])
            climate = climate_summary(x[start:stop])
            base = np.empty((stop-start,15,416),dtype='float32')
            base[:,:,:408] = climate[:,None]
            base[:,:,408:415] = initial
            base[:,:,415] = np.log1p(AGES)[None]
            yield scenario, si*92565+start*15, base.reshape(-1,416), age_profile(initial), initial


def source_preserved(cfg, suite):
    original = read_json(Path(suite)/'preservation_before.json')
    if source_fingerprint(cfg)[0] != original['historical_fingerprint']:
        raise ValueError('Original historical source metadata changed')
    ref = Path(cfg['reference_archive'])
    if sha256(ref/'manifest.json') != original['R2_manifest_sha256']:
        raise ValueError('Frozen R2 manifest changed')
    for name, expected in original['R2_files'].items():
        if sha256(ref/name) != expected:
            raise ValueError('Frozen R2 model or prediction changed')
    for name, expected in original.get('future_metadata',{}).items():
        st = Path(name).stat()
        if expected != {'size':st.st_size,'mtime_ns':st.st_mtime_ns}:
            raise ValueError('Original future source metadata changed')
    return {'checked_at':now(),'original_metadata_unchanged':True,'R2_hashes_verified':True}
