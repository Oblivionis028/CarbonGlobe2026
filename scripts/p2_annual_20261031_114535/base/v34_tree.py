"""Full-site AGB residual trees with bounded feature reads and Unicode-safe saves."""
from __future__ import annotations
import gc
from pathlib import Path
import time
import numpy as np
import lightgbm as lgb
from v34_common import (tree_arrays, tree_features, reference, progress, scalar_score,
    write_json, read_json, sha256, now, replace_retry, check_preservation)


class FeatureSequence(lgb.Sequence):
    batch_size = 4096
    def __init__(self, base, initial):
        self.base, self.initial = base, initial
        self.max_read = 0
    def __len__(self): return len(self.base)
    def __getitem__(self, item):
        if isinstance(item, slice): item = np.arange(*item.indices(len(self)))
        values = tree_features(self.base, self.initial, item)
        self.max_read = max(self.max_read, 1 if values.ndim == 1 else len(values))
        return values


def baseline(initial):
    from v34_common import SCALE
    return (reference(initial, [40], dtype='float64')[:, :, 0, 1]/SCALE[1]).reshape(-1)


def run(cfg, suite, seed):
    suite = Path(suite); root = suite/'models'/('tree_'+str(seed)); root.mkdir(parents=True, exist_ok=True)
    if (root/'metrics.json').exists():
        result = read_json(root/'metrics.json')
        if sha256(root/'model.txt') != result['model_sha256']: raise ValueError('Completed tree changed')
        return result
    started = time.monotonic(); job = 'tree_'+str(seed)
    train_x, train_ini, train_y = tree_arrays(cfg, 'train')
    val_x, val_ini, val_y = tree_arrays(cfg, 'val')
    train_baseline, val_baseline = baseline(train_ini), baseline(val_ini)
    sequence = FeatureSequence(train_x, train_ini)
    params = dict(objective='regression_l2', metric='l2', learning_rate=.05, num_leaves=63,
        min_data_in_leaf=50, max_bin=127, feature_fraction=1., bagging_fraction=.9,
        bagging_freq=1, lambda_l2=1., num_threads=cfg['lgb_threads'], deterministic=True,
        force_col_wise=True, verbosity=-1, seed=seed)
    training = lgb.Dataset(sequence, label=np.asarray(train_y[:, 1], dtype='float64')-train_baseline, params=params)
    validation = lgb.Dataset(tree_features(val_x, val_ini, np.arange(len(val_x))),
        label=np.asarray(val_y[:, 1], dtype='float64')-val_baseline, reference=training, params=params)
    last = [0.]
    def callback(env):
        if time.monotonic()-last[0] >= 25 or env.iteration == 0:
            progress(suite, job, 'training', iteration=env.iteration+1, train_sites=52814,
                train_rows=792210, validation_residual_mse=float(env.evaluation_result_list[0][2]))
            last[0] = time.monotonic()
        if (env.iteration+1) % 100 == 0:
            tmp = root/'partial.txt.tmp'
            tmp.write_text(env.model.model_to_string(), encoding='utf-8')
            replace_retry(tmp, root/'partial.txt')
    callback.order = 20
    progress(suite, job, 'constructing_full_dataset', train_sites=52814, train_rows=len(sequence))
    booster = lgb.train(params, training, num_boost_round=cfg['lgb_rounds'], valid_sets=[validation],
        callbacks=[lgb.early_stopping(cfg['lgb_patience'], verbose=False), callback])
    if training.num_data() != 792210: raise ValueError('Full tree training row count changed')
    temporary = root/'model.txt.tmp'
    temporary.write_text(booster.model_to_string(num_iteration=booster.best_iteration), encoding='utf-8')
    replace_retry(temporary, root/'model.txt')
    model = lgb.Booster(model_str=(root/'model.txt').read_text(encoding='utf-8'))
    rows = np.arange(0, min(len(val_x), 128))
    xx = tree_features(val_x, val_ini, rows)
    np.testing.assert_array_equal(booster.predict(xx, num_iteration=booster.best_iteration, num_threads=cfg['lgb_threads']),
                                  model.predict(xx, num_threads=cfg['lgb_threads']))
    iterations = model.current_iteration()
    del training, validation, booster, sequence, train_x, train_ini, train_y, train_baseline
    gc.collect()
    scores = {}
    for split in ('val', 'holdout', 'future'):
        x, ini, y = tree_arrays(cfg, split); base = baseline(ini)
        p = np.lib.format.open_memmap(root/(split+'_endpoint.npy'), mode='w+', dtype='float64', shape=(len(x), 1))
        for first in range(0, len(x), 4096):
            rows = np.arange(first, min(first+4096, len(x)))
            p[rows, 0] = model.predict(tree_features(x, ini, rows), num_threads=cfg['lgb_threads'])+base[rows]
        p.flush()
        if not np.isfinite(p).all(): raise ValueError('Nonfinite tree prediction')
        if y is not None: scores[split] = scalar_score(p[:, 0], y[:, 1])
        progress(suite, job, 'predicted', split=split, rows=len(x))
        del x, ini, y, p, base
    result = {'finished_at': now(), 'seed': seed, 'kind': 'AGB_reference_residual_LightGBM',
        'train_sites': 52814, 'train_rows': 792210, 'features': 474, 'best_iteration': iterations,
        'scores': scores, 'model_sha256': sha256(root/'model.txt'), 'reload_exact': True,
        'seconds': time.monotonic()-started, 'selection': 'raw residual validation AGB MSE; 100-round patience',
        'partial_resume': 'completed models skipped; incomplete tree restarted, not claimed exact round resume',
        'source_preservation': check_preservation(cfg, suite)}
    write_json(root/'metrics.json', result)
    progress(suite, job, 'complete', scores=scores, seconds=result['seconds'])
    return result
