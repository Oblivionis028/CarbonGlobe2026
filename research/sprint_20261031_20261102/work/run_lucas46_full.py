"""Full-site adaptation of the executable Lucas 46-feature tree benchmark.

Not a reproduction of the unpublished 31-submission 0.060 ensemble.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import ast
import hashlib
import json
import shutil
import sys
import time
import numpy as np
import lightgbm as lgb

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CFG = json.loads((CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json').read_text(encoding='utf-8'))
BASE_SOURCE = CHAT / 'outputs/P2_年度条件生成_20261031_114535/source/base'
sys.path.insert(0, str(BASE_SOURCE))
from v34_common import zip_memmap, checked_csv
from v34_finalize import frozen

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], dtype='float64')
CACHE, DERIVED, OLD = map(Path, (CFG['cache'], CFG['derived'], CFG['old_full_archive']))
COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000, 'future': 12342}
STAMP = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
OUT = CHAT / 'outputs' / ('L46_公开特征全量_' + STAMP)
OUT.mkdir(exist_ok=False)
START = time.monotonic()
POINTER = CHAT / 'outputs/L46_当前任务.json'


def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def progress(stage, **details):
    value = {'updated_at': now(), 'output': str(OUT), 'stage': stage,
             'elapsed_seconds': time.monotonic() - START, **details}
    write(OUT / 'progress.json', value)
    write(POINTER, value)
    print(json.dumps(value, ensure_ascii=True), flush=True)


def climate46(x):
    hourly = x[..., 33:129].reshape(*x.shape[:3], 24, 4)
    t, p = x[..., 0], x[..., 1]
    sw, q = hourly[..., 2].mean(-1), hourly[..., 0].mean(-1)
    annual = t.mean(2)
    return np.c_[annual.mean(1), annual[:, 30:].mean(1) - annual[:, :10].mean(1),
                 p.mean(2).mean(1), sw.mean(2).mean(1), q.mean(2).mean(1),
                 (t.max(2) - t.min(2)).mean(1), x[:, 0, 0, 129:135]]


def rows46(initial, climate, rows):
    rows = np.asarray(rows, dtype='int64').reshape(-1)
    sites, ages = rows // 15, rows % 15
    state = np.asarray(initial[sites, :, :2])
    h, a = state[:, :, 0], state[:, :, 1]
    own = state[np.arange(len(rows)), ages]
    return np.c_[own, np.log(AGES[ages])[:, None], h, a,
                 h.max(1) - own[:, 0], np.asarray(climate[sites])].astype('float32')


class Sequence(lgb.Sequence):
    batch_size = 4096
    def __init__(self, initial, climate): self.initial, self.climate = initial, climate
    def __len__(self): return len(self.initial) * 15
    def __getitem__(self, index):
        scalar = np.asarray(index).ndim == 0 if not isinstance(index, slice) else False
        rows = np.arange(*index.indices(len(self))) if isinstance(index, slice) else index
        out = rows46(self.initial, self.climate, rows).astype('float64')
        return out[0] if scalar else out


def stats(p, y):
    error = np.asarray(p, dtype='float64') - np.asarray(y, dtype='float64')
    return {'total_mse': float(np.mean(error ** 2)), 'target_mse': (error ** 2).mean(0).tolist()}


def main():
    protocol = {
        'created_at': now(), 'run': 'Lucas46_full_site_adaptation', 'training_sites': 52814,
        'ages': AGES.tolist(), 'rows_per_target': 792210, 'horizon_years': 40,
        'validation_sites': 338, 'historical_check_sites': 1000,
        'source': 'https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060',
        'public_notebook_recipe_not_full0060_reproduction': True,
        'features': 'own H,AGB; log(age); all15 H then15 AGB; max(initial H)-own H; 6 climate summaries and6 static129:135',
        'excluded': 'CO2, deep soil temperature, wind, raw channel135, other5 ecological initial variables',
        'warming': 'last10years mean air temperature minus first10years',
        'seasonality': 'annual within12month air-temperature max-minus-min, averaged over40years',
        'target': 'physical year40 minus physical initial, separate target models',
        'parameters': {'objective': 'regression', 'metric': 'l2', 'learning_rate': .05,
                       'num_leaves': 63, 'min_data_in_leaf': 50, 'feature_fraction': .8,
                       'max_bin': 255, 'bagging_fraction': 1., 'lambda_l2': 0.,
                       'seed': 0, 'num_threads': 4, 'deterministic': True,
                       'force_col_wise': True, 'verbosity': -1},
        'rounds': 1500, 'patience': 100,
        'selection': 'validation physical delta MSE per target, no holdout selection',
        'future_initial': 'existing empirical R2 fixed; not officially confirmed',
        'no_input_repair': True, 'source_arrays_readonly': True,
        'candidate_A': '.5 new two-target tree + .5 frozen old three-GRU mean',
        'candidate_B': 'A AGB only, height exactly current0085',
        'candidate_purpose': 'two predeclared exploratory controls, not a promise of public improvement',
        'historical_priority_gate': 'both validation and historical-check totalMSE <= baseline; no target >2pct worse',
        'no_automatic_submission': True,
        'deadline': (datetime.now(timezone(timedelta(hours=8))) + timedelta(hours=24)).isoformat(timespec='seconds'),
    }
    write(OUT / 'protocol.json', protocol)
    shutil.copy2(__file__, OUT / 'source.py')
    reference = CHAT / 'outputs/Lucas公开方案阅读_20261027/source/notebook_reference_code.txt'
    parsed = ast.parse(reference.read_text(encoding='utf-8'))
    selected = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in ('site_climate', 'rows_for')]
    assert len(selected) == 2
    scope = {'np': np, 'AGES': AGES}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(reference), 'exec'), scope)
    write(OUT / 'source_reference.json', {'file': str(reference), 'sha256': sha(reference),
                                        'only_two_inspected_pure_feature_functions_evaluated': True})
    original_metadata = {}
    data = {}
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r')
    for split, count in COUNTS.items():
        initial = np.load(DERIVED / (split + '_initial.npy'), mmap_mode='r')
        target = None if split == 'future' else np.load(CACHE / (split + '_target.npy'), mmap_mode='r')
        climate = np.lib.format.open_memmap(OUT / (split + '_climate12.npy'), mode='w+', dtype='float32', shape=(count, 12))
        ids = None if split == 'future' else np.load(CACHE / (split + '_ids.npy'), mmap_mode='r')
        sources = [zip_memmap(Path(CFG['test_dir']) / f'test_{s}.npz', 'test_x.npy') for s in ('ssp126', 'ssp585')] if split == 'future' else [raw]
        for first in range(0, count, 64):
            stop = min(first + 64, count)
            if split != 'future': x = np.array(raw[ids[first:stop]], dtype='float32')
            else:
                positions = np.arange(first, stop)
                x = np.empty((len(positions), 40, 12, 136), dtype='float32')
                for si in range(2):
                    mask = positions // 6171 == si
                    if mask.any(): x[mask] = sources[si][positions[mask] % 6171]
            climate[first:stop] = climate46(x)
            if first == 0:
                np.testing.assert_array_equal(climate46(x), scope['site_climate'](x))
                state = np.array(initial[first:stop, :, :2])
                np.testing.assert_array_equal(rows46(state, climate[first:stop], np.arange(len(state) * 15)),
                                              scope['rows_for'](state, np.array(climate[first:stop])))
        climate.flush()
        data[split] = {'initial': initial, 'climate': np.load(OUT / (split + '_climate12.npy'), mmap_mode='r'), 'target': target}
        if split != 'future':
            y = np.load(CACHE / (split + '_y.npy'), mmap_mode='r')
            data[split]['delta'] = (np.array(y[:, :, 40, :2]) - np.array(y[:, :, 0, :2])).reshape(-1, 2)
        for source in sources:
            path = Path(source.filename)
            original_metadata[str(path)] = [path.stat().st_size, path.stat().st_mtime_ns]
        progress('features_complete', split=split, sites=count, reference_feature_probe_exact=True)
    predictions = {s: np.empty((n * 15, 2), dtype='float64') for s, n in COUNTS.items() if s != 'train'}
    models = {}
    for target_index, target_name in enumerate(('height', 'agb')):
        tr = data['train']; va = data['val']
        trainset = lgb.Dataset(Sequence(tr['initial'], tr['climate']), label=tr['delta'][:, target_index], params=protocol['parameters'])
        validset = lgb.Dataset(rows46(va['initial'], va['climate'], np.arange(5070)).astype('float64'),
                              label=va['delta'][:, target_index], reference=trainset, params=protocol['parameters'])
        last = [0.]
        def callback(env):
            if time.monotonic() - last[0] >= 20 or env.iteration == 0:
                progress('training', target=target_name, round=env.iteration + 1,
                         validation_physical_delta_mse=float(env.evaluation_result_list[0][2]))
                last[0] = time.monotonic()
            if (env.iteration + 1) % 100 == 0:
                (OUT / (target_name + '_partial.txt')).write_text(env.model.model_to_string(), encoding='utf-8')
        callback.order = 20
        model = lgb.train(protocol['parameters'], trainset, num_boost_round=1500, valid_sets=[validset],
                          callbacks=[lgb.early_stopping(100, verbose=False), callback])
        assert trainset.num_data() == 792210
        path = OUT / (target_name + '.txt')
        path.write_text(model.model_to_string(num_iteration=model.best_iteration), encoding='utf-8')
        reloaded = lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        probe = rows46(va['initial'], va['climate'], np.arange(256)).astype('float64')
        np.testing.assert_array_equal(model.predict(probe, num_iteration=model.best_iteration, num_threads=4), reloaded.predict(probe, num_threads=4))
        for split in predictions:
            d = data[split]
            for first in range(0, len(predictions[split]), 4096):
                rows = np.arange(first, min(first + 4096, len(predictions[split])))
                own = np.asarray(d['initial'][rows // 15, rows % 15, target_index], dtype='float64')
                predictions[split][rows, target_index] = (reloaded.predict(rows46(d['initial'], d['climate'], rows).astype('float64'), num_threads=4) + own) / SCALE[target_index]
        models[target_name] = {'best_iteration': reloaded.current_iteration(), 'sha256': sha(path), 'reload_exact': True}
        del model, reloaded, trainset, validset
        progress('target_complete', target=target_name, **models[target_name])
    comparisons, candidates = {}, {}
    for split, new_tree in predictions.items():
        np.save(OUT / (split + '_raw_scaled.npy'), new_tree, allow_pickle=False)
        if split == 'future':
            grus = [np.load(OLD / f'gru_history40_seed{s}/profile_future_raw_scaled.npy', mmap_mode='r') for s in CFG['seeds']]
        else:
            window = 'validation' if split == 'val' else 'historical_check'
            grus = [np.load(OLD / f'gru_history40_seed{s}' / f'profile_{window}_trajectory.npy', mmap_mode='r')[:, -1] for s in CFG['seeds']]
        gru = np.mean([np.maximum(np.asarray(p, dtype='float64'), 0.) for p in grus], axis=0)
        base = frozen(CFG, split)
        both = .5 * np.maximum(new_tree, 0.) + .5 * gru
        agb_only = both.copy(); agb_only[:, 0] = base[:, 0]
        for name, p in (('A_both', both), ('B_agb_only', agb_only)):
            np.save(OUT / (name + '_' + split + '.npy'), p, allow_pickle=False)
            if split == 'future':
                file = OUT / 'candidates' / f'CarbonGlobe_L46_{name}_CG52814_R2initial_nonnegative.csv'
                candidates[name] = checked_csv(file, p, Path(CFG['test_dir']) / 'sample_submission.csv')
            else:
                comparisons.setdefault(split, {})[name] = stats(p, data[split]['target'])
        if split != 'future':
            comparisons[split]['tree_standalone'] = stats(np.maximum(new_tree, 0.), data[split]['target'])
            comparisons[split]['baseline0085'] = stats(base, data[split]['target'])
    priority = {}
    for name in candidates:
        priority[name] = all(comparisons[s][name]['total_mse'] <= comparisons[s]['baseline0085']['total_mse'] and
                             all(a <= b * 1.02 for a, b in zip(comparisons[s][name]['target_mse'], comparisons[s]['baseline0085']['target_mse']))
                             for s in ('val', 'holdout'))
    for p, before in original_metadata.items(): assert [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] == before
    result = {'finished_at': now(), 'status': 'complete', 'seconds': time.monotonic() - START,
              'models': models, 'comparisons': comparisons, 'candidate_checks': candidates,
              'historical_priority_gate': priority, 'official_public_scores': None,
              'automatic_submission': False, 'all_training_rows_used_each_target': 792210,
              'public_source_feature_probe_exact': True, 'source_metadata_unchanged': True}
    write(OUT / 'results.json', result)
    progress('complete', historical_priority_gate=priority, comparisons=comparisons)


if __name__ == '__main__':
    try: main()
    except Exception as error:
        write(OUT / 'failure.json', {'failed_at': now(), 'error': str(error)})
        progress('failed', error=str(error))
        raise
