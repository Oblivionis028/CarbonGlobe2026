"""Input-support and target-scale checks for a possible short-transition model.

Read-only audit, not model fitting. No future ecological labels are read.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import sys
import time
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CFG = json.loads((CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json').read_text(encoding='utf-8'))
sys.path.insert(0, str(PROJECT / 'src'))
from carbonglobe.data import zip_memmap

OUT = CHAT / 'work/model_design_audit/annual_transition_support_audit.json'
SCALE = np.array([10.90645, 3.39567])


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def run():
    started = time.monotonic()
    cache = Path(CFG['cache'])
    ids = np.load(cache / 'train_ids.npy', mmap_mode='r')
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r')
    bounds = {1: [np.inf, -np.inf], 5: [np.inf, -np.inf], 40: [np.inf, -np.inf]}
    counts = {1: 0, 5: 0, 40: 0}
    for first in range(0, len(ids), 64):
        selected = ids[first:first + 64]
        co2 = np.asarray(raw[selected, :, :, 8:32], dtype='float64').mean(axis=(2, 3))
        for horizon in bounds:
            values = np.stack([co2[:, t:t + horizon].mean(axis=1) for t in range(41 - horizon)], axis=1)
            bounds[horizon][0] = min(bounds[horizon][0], float(values.min()))
            bounds[horizon][1] = max(bounds[horizon][1], float(values.max()))
            counts[horizon] += values.size
    result = {'recorded_at': now(), 'scope': {'train_sites': 52814, 'ages': 15, 'raw_input_readonly': True,
              'hidden_future_labels_used': False, 'fit_models': False},
              'CO2_mean_feature_support': {'training': {str(h): {'horizon_years': h, 'window_count': counts[h],
                  'origins_each_site': 41 - h, 'minimum': b[0], 'maximum': b[1]} for h, b in bounds.items()},
                  'future': {}}}
    for scenario in ('ssp126', 'ssp585'):
        x = zip_memmap(Path(CFG['test_dir']) / ('test_' + scenario + '.npz'), 'test_x.npy')
        future = {}
        for h in bounds:
            count, outside, lo, hi = 0, 0, np.inf, -np.inf
            for first in range(0, 6171, 64):
                co2 = np.asarray(x[first:first + 64, :, :, 8:32], dtype='float64').mean(axis=(2, 3))
                # Non-overlapping windows correspond to the potential inference rollout.
                windows = np.stack([co2[:, t:t + h].mean(axis=1) for t in range(0, 41 - h, h)], axis=1)
                low, high = bounds[h]
                outside += int(np.sum((windows < low) | (windows > high)))
                count += windows.size
                lo, hi = min(lo, float(windows.min())), max(hi, float(windows.max()))
            future[str(h)] = {'rollout_window_count': count, 'minimum': lo, 'maximum': hi,
                              'fraction_outside_train_window_mean_range': outside / count}
        result['CO2_mean_feature_support']['future'][scenario] = future
    y = np.load(cache / 'train_y.npy', mmap_mode='r')
    annual_sq, endpoint_sq, annual_sum, total = np.zeros((40, 2)), np.zeros(2), np.zeros((40, 2)), 0
    for first in range(0, 52814, 128):
        values = np.asarray(y[first:first + 128, :, :, :2], dtype='float64') / SCALE
        change = values[:, :, 1:] - values[:, :, :-1]
        annual_sq += np.square(change).sum(axis=(0, 1))
        annual_sum += change.sum(axis=(0, 1))
        endpoint_sq += np.square(values[:, :, 40] - values[:, :, 0]).sum(axis=(0, 1))
        total += len(values) * 15
    result['target_checks'] = {'trajectories': total, 'annual_transitions': total * 40,
        'one_year_persistence_target_mse': (annual_sq.sum(axis=0) / (total * 40)).tolist(),
        'year40_initial_persistence_target_mse': (endpoint_sq / total).tolist(),
        'annual_mean_signed_scaled_increments_by_year': (annual_sum / total).tolist(),
        'annual_persistence_mse_by_year': (annual_sq / total).tolist(),
        'warning': 'Low one-step loss is not a40-year rollout accuracy result; observations are correlated within sites.'}
    result['seconds'] = time.monotonic() - started
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'output': str(OUT), 'seconds': result['seconds'],
                     'CO2_support': result['CO2_mean_feature_support'], 'target_checks': {
                        k: result['target_checks'][k] for k in ('annual_transitions', 'one_year_persistence_target_mse', 'year40_initial_persistence_target_mse')}}, ensure_ascii=True))


if __name__ == '__main__': run()
