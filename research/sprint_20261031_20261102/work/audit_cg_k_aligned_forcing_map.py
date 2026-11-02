"""Test whether a simple per-column map explains the provided climate sequences.

Use public inputs only. Do not replace inputs or infer/read future ecological labels.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import sys
import time
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
sys.path.insert(0, str(PROJECT / 'src'))
from carbonglobe.data import zip_memmap

CFG = json.loads((CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json').read_text(encoding='utf-8'))
MAP = CHAT / 'work/cg_k_investigation'
STAMP = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
OUT = CHAT / 'outputs' / ('CG_K_逐列驱动变换复核_' + STAMP)
OUT.mkdir(exist_ok=False)
START = time.monotonic()


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def write(name, value):
    target = OUT / name
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def progress(stage, **details):
    value = {'updated_at': now(), 'elapsed_seconds': time.monotonic() - START, 'stage': stage, **details}
    write('progress.json', value)
    print(json.dumps(value, ensure_ascii=True), flush=True)


def groups(column):
    if column == 0: return 'air_temperature'
    if column == 1: return 'precipitation'
    if 2 <= column <= 7: return 'soil_temperature'
    if 8 <= column <= 31: return 'CO2'
    if column == 32: return 'constant_channel32'
    if 33 <= column <= 128: return ('humidity', 'hourly_air_temperature', 'radiation', 'wind')[(column - 33) % 4]
    return 'static_soil'


def run():
    protocol = {'created_at': now(), 'hypothesis': 'K entire forcing may be a columnwise affine copy of aligned CG forcing',
                'paired_inputs': 'existing 5994 input-only static-fingerprint site correspondences',
                'fit_sites': 3000, 'check_sites': 2994, 'all40years_all12months': True,
                'fit_partition_seed': 20261031, 'one_map_per_raw_channel': True,
                'no_search_of_year_offsets_or_channel_permutations': True,
                'not_independent_validation_of_the_already_selected_site_mapping': True,
                'future_ecological_labels_accessed': False, 'no_input_replacements': True,
                'no_training_or_submission': True,
                'exact_map_criterion_before_run': 'heldout max abs residual / fitted K standard deviation <=3e-6 for nonconstant channels'}
    write('protocol.json', protocol)
    mapping = np.load(MAP / 'tentative_site_mapping.npy', mmap_mode='r')
    confident = np.load(MAP / 'ssp126_static_confident.npy', mmap_mode='r').astype(bool)
    selected = np.random.default_rng(20261031).permutation(np.flatnonzero(confident))
    fit, check = selected[:3000], selected[3000:]
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r')
    scenarios = {}
    for scenario in ('ssp126', 'ssp585'):
        future = zip_memmap(Path(CFG['test_dir']) / f'test_{scenario}.npz', 'test_x.npy')
        total = 0
        sx, sy, sxx, syy, sxy = (np.zeros(136, dtype='float64') for _ in range(5))
        lowx, highx = np.full(136, np.inf), np.full(136, -np.inf)
        for first in range(0, len(fit), 32):
            sites = fit[first:first + 32]
            x = np.asarray(raw[mapping[sites]], dtype='float64').reshape(-1, 136)
            y = np.asarray(future[sites], dtype='float64').reshape(-1, 136)
            sx += x.sum(0); sy += y.sum(0)
            sxx += np.square(x).sum(0); syy += np.square(y).sum(0); sxy += (x * y).sum(0)
            lowx = np.minimum(lowx, x.min(0)); highx = np.maximum(highx, x.max(0))
            total += len(x)
        mx, my = sx / total, sy / total
        vx, vy = np.maximum(sxx / total - mx ** 2, 0.), np.maximum(syy / total - my ** 2, 0.)
        constant = lowx == highx
        cov = sxy / total - mx * my
        slope = np.zeros(136)
        slope[~constant] = cov[~constant] / vx[~constant]
        intercept = my - slope * mx
        fitted_std = np.sqrt(np.maximum(vy, 1e-30))
        progress('affine_fit_complete', scenario=scenario, observations=total)
        ss_res, max_abs = np.zeros(136), np.zeros(136)
        cy, cyy, count = np.zeros(136), np.zeros(136), 0
        for first in range(0, len(check), 32):
            sites = check[first:first + 32]
            x = np.asarray(raw[mapping[sites]], dtype='float64').reshape(-1, 136)
            y = np.asarray(future[sites], dtype='float64').reshape(-1, 136)
            err = x * slope + intercept - y
            ss_res += (err ** 2).sum(0)
            max_abs = np.maximum(max_abs, np.abs(err).max(0))
            cy += y.sum(0); cyy += (y ** 2).sum(0)
            count += len(x)
        variance_y = np.maximum(cyy / count - (cy / count) ** 2, 0.)
        r2 = 1 - ss_res / count / np.maximum(variance_y, 1e-30)
        rows = []
        for col in range(136):
            row = {'column': col, 'group': groups(col), 'slope': float(slope[col]),
                   'intercept': float(intercept[col]), 'constant_CG_channel': bool(constant[col]),
                   'heldout_RMSE_K_units': float(np.sqrt(ss_res[col] / count)),
                   'heldout_max_abs_K_units': float(max_abs[col])}
            if not constant[col]:
                row.update(heldout_r2=float(r2[col]),
                           heldout_max_abs_in_K_std=float(max_abs[col] / fitted_std[col]),
                           heldout_RMSE_in_K_std=float(np.sqrt(ss_res[col] / count) / fitted_std[col]),
                           exact_affine_within_float_tolerance=bool(max_abs[col] / fitted_std[col] <= 3e-6))
            rows.append(row)
        exact_cols = [r['column'] for r in rows if r.get('exact_affine_within_float_tolerance')]
        scenarios[scenario] = {'columns': rows, 'exact_affine_nonconstant_columns': exact_cols,
                               'all_136_simple_affine_copy_supported': len(exact_cols) == 135,
                               'heldout_sites': len(check), 'hidden_labels_used': False}
        write(scenario + '_results.json', scenarios[scenario])
        progress('scenario_complete', scenario=scenario, exact_nonconstant_columns=exact_cols)
    result = {'finished_at': now(), 'elapsed_seconds': time.monotonic() - START, 'status': 'complete',
              'protocol': protocol, 'scenarios': scenarios,
              'limits': 'Tests aligned years/months, one affine map per column only; no proof about arbitrary nonlinear transformations or physical future units.'}
    write('results.json', result)
    progress('complete')


if __name__ == '__main__':
    try:
        run()
    except Exception as error:
        write('failure.json', {'failed_at': now(), 'error': str(error)})
        raise
