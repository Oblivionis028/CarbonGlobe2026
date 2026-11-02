"""Quantify the frozen 0.085 model's sensitivity to the measured static-input map.

Diagnostic only: a synthetic observation-format change is not a future validation set.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch
import lightgbm as lgb

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CFG = json.loads((CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json').read_text(encoding='utf-8'))
BEST, OLD = Path(CFG['best_archive']), Path(CFG['old_full_archive'])
CACHE, DERIVED = Path(CFG['cache']), Path(CFG['derived'])
sys.path[:0] = [str(BEST / 'original_GRU_source/src'),
               str(BEST / 'original_GRU_source/scripts/resilient_v2'),
               str(BEST / 'source_snapshot')]
from carbonglobe.profile_gru import ProfileGRU, make_block
from carbonglobe.profile_data import tree_features as agb_features
from carbonglobe.data import zip_memmap
from v33_features import make_features as height_features

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567])
SEEDS = [20261026, 20261027, 20261028]
MAPDIR = CHAT / 'work/cg_k_investigation'
TABLE = json.loads((MAPDIR / 'overlap.json').read_text(encoding='utf-8'))['scenarios']['ssp126']['static_affine_holdout_check']
A = np.array([r['a'] for r in TABLE])
B = np.array([r['b'] for r in TABLE])
STAMP = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
OUT = CHAT / 'outputs' / ('0085_静态土壤表示对照_' + STAMP)
OUT.mkdir(exist_ok=False)
START = time.monotonic()
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
NORM = dict(np.load(BEST / 'normalization.npz', allow_pickle=False))


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def write(name, value):
    path = OUT / name
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def progress(stage, **details):
    value = {'updated_at': now(), 'stage': stage, 'elapsed_seconds': time.monotonic() - START, **details}
    write('progress.json', value)
    print(json.dumps(value, ensure_ascii=True), flush=True)


def verify_mapping():
    """Existing input-only map, no ecological or hidden future labels used."""
    mapping = np.load(MAPDIR / 'tentative_site_mapping.npy', mmap_mode='r')
    confident = np.load(MAPDIR / 'ssp126_static_confident.npy', mmap_mode='r').astype(bool)
    chosen = np.flatnonzero(confident)
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r')
    origin = np.asarray(raw[mapping[chosen], 0, 0, 129:136], dtype='float64')
    check = []
    for scenario in ('ssp126', 'ssp585'):
        x = zip_memmap(Path(CFG['test_dir']) / f'test_{scenario}.npz', 'test_x.npy')
        provided = np.asarray(x[chosen, 0, 0, 129:136], dtype='float64')
        restored = (provided - B) / A
        residual = np.abs(restored - origin) / NORM['x_std'][129:136]
        assert residual.max() < 3e-6
        check.append({'scenario': scenario, 'input_only_matched_sites': len(chosen),
                      'max_abs_inverse_residual_train_std': residual.max(axis=0).tolist()})
    return check


def baseline_predictions(split):
    window = 'validation' if split == 'val' else 'historical_check'
    trees, grus = [], []
    for seed in SEEDS:
        hp = Path(CFG['derived_suite']) / 'models' / f'F4_seed{seed}' / ('pooled_height_' + split + '.npy')
        h = (np.load(hp, mmap_mode='r') if hp.exists() else
             np.load(hp.with_name(split + '_raw_scaled.npy'), mmap_mode='r')[:, 0])
        a = np.load(OLD / f'lgb_seed{seed}' / ('profile_' + split + '_endpoint.npy'), mmap_mode='r')[:, 1]
        trees.append(np.maximum(np.stack((h, a), axis=-1).astype('float64'), 0.))
        g = np.load(OLD / f'gru_history40_seed{seed}' / ('profile_' + window + '_trajectory.npy'), mmap_mode='r')[:, -1]
        grus.append(np.maximum(np.asarray(g, dtype='float64'), 0.))
    return np.stack(trees), np.stack(grus)


def score(prediction, target):
    error = np.asarray(prediction, dtype='float64') - np.asarray(target, dtype='float64')
    return {'total_mse': float(np.mean(error ** 2)), 'target_mse': np.mean(error ** 2, axis=0).tolist(),
            'bias': error.mean(axis=0).tolist()}


@torch.inference_mode()
def evaluate():
    raw = np.load(Path(CFG['data_dir']) / 'data_global/glob_X_fea.npy', mmap_mode='r')
    output = {}
    manifest = json.loads((BEST / 'manifest.json').read_text(encoding='utf-8'))['files']
    normpath = BEST / 'normalization.npz'
    assert sha(normpath) == manifest['normalization.npz']
    weights = {}
    for seed in SEEDS:
        for rel in (f'lgb_seed{seed}/profile_height.txt', f'lgb_seed{seed}/profile_agb.txt',
                    f'gru_history40_seed{seed}/best_profile.pt'):
            assert sha(BEST / rel) == manifest[rel]
            weights[rel] = manifest[rel]
    for split, count in (('val', 338), ('holdout', 1000)):
        ids = np.load(CACHE / (split + '_ids.npy'), mmap_mode='r')
        y = np.load(CACHE / (split + '_y.npy'), mmap_mode='r')
        base = np.load(CACHE / (split + '_features.npy'), mmap_mode='r')
        initial = np.load(DERIVED / (split + '_initial.npy'), mmap_mode='r')
        profile = np.load(OLD / (split + '_profile.npy'), mmap_mode='r')
        truth = np.load(CACHE / (split + '_target.npy'), mmap_mode='r')
        rows = np.arange(count * 15)
        shifted = np.array(base)
        shifted[:, 129:136] = (np.asarray(shifted[:, 129:136], dtype='float64') * A + B).astype('float32')
        # A and B apply to static means; zero trends and seasonal variation stay zero.
        assert np.all(np.asarray(base[:, 136 + 129:136 + 136]) == 0.)
        assert np.all(np.asarray(base[:, 272 + 129:272 + 136]) == 0.)
        back = (np.asarray(shifted[:, 129:136], dtype='float64') - B) / A
        inverse_error = float(np.max(np.abs(back - base[:, 129:136]) / NORM['x_std'][129:136]))
        treebase, grubase = baseline_predictions(split)
        treechange, gruchange = [], []
        direct_checks = []
        for seed_index, seed in enumerate(SEEDS):
            hp = BEST / f'lgb_seed{seed}/profile_height.txt'
            ap = BEST / f'lgb_seed{seed}/profile_agb.txt'
            ht = lgb.Booster(model_str=hp.read_text(encoding='utf-8'))
            at = lgb.Booster(model_str=ap.read_text(encoding='utf-8'))
            bp = np.asarray(base[:, 408:410], dtype='float64') / SCALE
            tp = np.empty((count * 15, 2), dtype='float32')
            probe = np.arange(256)
            treeprobe = np.stack((ht.predict(height_features(base, initial, probe, 'F4'), num_threads=4),
                                  at.predict(agb_features(base, profile, probe, 'profile'), num_threads=4)), axis=-1) + bp[probe]
            np.testing.assert_allclose(np.maximum(treeprobe.astype('float32'), 0.), treebase[seed_index, probe], rtol=2e-6, atol=1e-6)
            for first in range(0, len(rows), 4096):
                r = rows[first:first + 4096]
                tp[r, 0] = ht.predict(height_features(shifted, initial, r, 'F4'), num_threads=4) + bp[r, 0]
                tp[r, 1] = at.predict(agb_features(shifted, profile, r, 'profile'), num_threads=4) + bp[r, 1]
            treechange.append(np.maximum(tp.astype('float64'), 0.))
            model = ProfileGRU().cuda().eval()
            checkpoint = torch.load(BEST / f'gru_history40_seed{seed}/best_profile.pt', map_location='cuda', weights_only=True)
            model.load_state_dict(checkpoint['state_dict'])
            gp = np.empty((count * 15, 2), dtype='float32')
            last_update = time.monotonic()
            for first in range(0, count, 32):
                stop = min(first + 32, count)
                block = make_block({'x': raw, 'ids': ids, 'y': y}, np.arange(first, stop), NORM)
                if first == 0:
                    r = torch.arange(256, device='cuda')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        original = model(block['climate'][r // 15], block['profile'][r], block['base'][r], block['age'][r], 'anchored')[:, -1].float().cpu().numpy()
                    np.testing.assert_allclose(np.maximum(original.astype('float64'), 0.), grubase[seed_index, :256], rtol=2e-6, atol=1e-6)
                    direct_checks.append({'seed': seed, 'GRU_probe_max_abs': float(np.max(np.abs(np.maximum(original, 0.) - grubase[seed_index, :256])))})
                actual = np.array(raw[ids[first:stop]], dtype='float32')
                actual[..., 129:136] = (np.asarray(actual[..., 129:136], dtype='float64') * A + B).astype('float32')
                actual -= NORM['x_mean']
                actual /= NORM['x_std'] + np.float32(1e-10)
                block['climate'] = torch.as_tensor(actual, device='cuda')
                for offset in range(0, (stop - first) * 15, 256):
                    r = torch.arange(offset, min(offset + 256, (stop - first) * 15), device='cuda')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        values = model(block['climate'][r // 15], block['profile'][r], block['base'][r], block['age'][r], 'anchored')[:, -1]
                    gp[first * 15 + offset:first * 15 + offset + len(r)] = values.float().cpu().numpy()
                if time.monotonic() - last_update > 20:
                    progress('soil_format_inference', split=split, seed=seed, sites=stop, total=count)
                    last_update = time.monotonic()
            gruchange.append(np.maximum(gp.astype('float64'), 0.))
            del model, checkpoint
            torch.cuda.empty_cache()
            progress('soil_format_seed_complete', split=split, seed=seed)
        old = .5 * np.mean(treebase, axis=0) + .5 * np.mean(grubase, axis=0)
        changed = .5 * np.mean(treechange, axis=0) + .5 * np.mean(gruchange, axis=0)
        np.save(OUT / (split + '_baseline.npy'), old, allow_pickle=False)
        np.save(OUT / (split + '_synthetic_soil_format.npy'), changed, allow_pickle=False)
        relative = float(((changed - truth) ** 2).mean() / ((old - truth) ** 2).mean() - 1)
        output[split] = {
            'sites': count, 'rows': count * 15, 'baseline': score(old, truth),
            'synthetic_soil_format': score(changed, truth), 'relative_total_MSE_change': relative,
            'tree_original': score(np.mean(treebase, axis=0), truth),
            'tree_soil_format': score(np.mean(treechange, axis=0), truth),
            'GRU_original': score(np.mean(grubase, axis=0), truth),
            'GRU_soil_format': score(np.mean(gruchange, axis=0), truth),
            'soil_roundtrip_max_abs_train_std': inverse_error,
            'direct_weight_probe_checks': direct_checks,
            'fraction_sites_higher_error': float(np.mean(np.mean((changed - truth).reshape(count, 15, 2) ** 2, axis=(1, 2)) > np.mean((old - truth).reshape(count, 15, 2) ** 2, axis=(1, 2))))}
        progress('soil_format_split_complete', split=split, relative_total_MSE_change=relative)
    return output, weights


def main():
    protocol = {'created_at': now(), 'objective': 'Measure representation sensitivity of the actual 0.085 weights',
                'arm': 'Apply measured CG-to-K static affine map to historical inputs only',
                'changed_raw_columns': list(range(129, 136)), 'a_CG_to_K': A.tolist(), 'b_CG_to_K': B.tolist(),
                'all_other_raw_inputs_and_true_labels_preserved': True,
                'full_retained_historical_sets': {'validation_sites': 338, 'historical_check_sites': 1000, 'all_ages': 15, 'all_years': 40},
                'known_inputs_only_for_mapping': True, 'no_future_label_access': True,
                'no_training': True, 'no_public_score_optimization': True, 'no_submission_created': True,
                'sets_previously_inspected': True,
                'decision_before_run': 'If both sets deteriorate by >=5%, consider one soil-only inverse future comparison; otherwise deprioritize as main bottleneck',
                'not_a_future_accuracy_estimate': True,
                'not_official_confirmation_of_K_encoding': True}
    write('protocol.json', protocol)
    progress('start')
    checks = verify_mapping()
    progress('input_only_mapping_verified')
    comparisons, weights = evaluate()
    result = {'finished_at': now(), 'status': 'complete', 'seconds': time.monotonic() - START,
              'protocol': protocol, 'input_mapping_checks': checks, 'historical_comparisons': comparisons,
              'verified_weights': weights,
              'both_sets_deteriorate_at_least5pct': all(r['relative_total_MSE_change'] >= .05 for r in comparisons.values()),
              'no_future_accuracy_conclusion': True, 'no_original_or_weight_changes': True}
    write('results.json', result)
    write('complete.json', {'status': 'complete', 'finished_at': now()})
    progress('complete', both_sets_deteriorate_at_least5pct=result['both_sets_deteriorate_at_least5pct'])


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write('failure.json', {'status': 'failed', 'error': str(error), 'stopped_at': now()})
        progress('failed', error=str(error))
        raise
