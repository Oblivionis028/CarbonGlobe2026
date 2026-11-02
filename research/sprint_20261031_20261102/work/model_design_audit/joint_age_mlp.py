"""Fixed 43-input, 30-output joint-age MLP; default is CPU engineering checks.

Explicit --train starts one fixed fit, selecting CUDA only with >=2GiB free.
Otherwise it uses four CPU threads. Every completed epoch uses all 52,814
sites and all 15 age endpoints. The training clock is capped at 300 seconds,
checked after complete epochs. No Kaggle client or automatic submission exists.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch
from torch import nn

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
CONFIG = CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json'
ET43 = CHAT / 'outputs/ET43_全站点联合林龄_20261031_174413'
COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000, 'future': 12342}
AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], dtype='float64')
SEEDS = [20261026, 20261027, 20261028]
SEED, BATCH, MAX_EPOCHS, PATIENCE, BUDGET = 20261026, 1024, 150, 15, 300.
POINTER = CHAT / 'outputs/JointMLP43_当前任务.json'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    replace(temporary, path)


def replace(origin, target):
    for attempt in range(10):
        try:
            Path(origin).replace(target)
            return
        except PermissionError:
            if attempt == 9: raise
            time.sleep(.1)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def mmap(path):
    value = np.load(path, mmap_mode='r', allow_pickle=False)
    if value.flags.writeable: raise ValueError('Writable source array')
    return value


class JointAgeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(43, 256), nn.SiLU(),
                                     nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 30))
    def forward(self, values):
        if values.ndim != 2 or values.shape[1] != 43: raise ValueError('Expected site x43 input')
        return self.network(values)


def choose_device():
    """Query free memory without creating a CUDA context on a busy GPU."""
    receipt = {'checked_at': now(), 'minimum_free_GPU_MiB': 2048,
               'CUDA_context_initialized_during_selection': False,
               'selection_changes_data_architecture_or_budget': False}
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                text=True, check=True, timeout=5)
        free = int(result.stdout.strip().splitlines()[0].strip())
        receipt['GPU0_free_MiB_at_selection'] = free
        if free >= 2048 and torch.cuda.is_available():
            receipt.update(device='cuda', CPU_threads=2, reason='GPU0 free memory meets2GiB threshold')
        else:
            receipt.update(device='cpu', CPU_threads=4, reason='GPU0 free memory below2GiB or CUDA unavailable')
    except (OSError, ValueError, subprocess.SubprocessError, IndexError) as error:
        receipt.update(device='cpu', CPU_threads=4, reason='Could not safely confirm2GiB free GPU memory',
                       device_query_error=str(error))
    return torch.device(receipt['device']), receipt


def context():
    cfg = read(CONFIG)
    et = read(ET43 / 'results.json')
    protocol = read(ET43 / 'protocol.json')
    if et['status'] != 'complete' or protocol['train_sites'] != 52814 or protocol['outputs'] != 30:
        raise ValueError('ET43 reference is incomplete or differs in scope')
    return cfg, Path(protocol['l46_source'])


def open_split(cfg, l46, split):
    n = COUNTS[split]
    initial = mmap(Path(cfg['derived']) / (split + '_initial.npy'))
    climate = mmap(l46 / (split + '_climate12.npy'))
    if initial.shape != (n, 15, 7) or climate.shape != (n, 12): raise ValueError('Source dimensions differ')
    data = {'initial': initial, 'climate': climate, 'count': n}
    if split != 'future':
        cache = Path(cfg['cache'])
        data.update(ids=mmap(cache / (split + '_ids.npy')),
                    y=mmap(cache / (split + '_y.npy')),
                    target=mmap(cache / (split + '_target.npy')))
    return data


def wide_features(data, sites):
    initial = np.asarray(data['initial'][sites, :, :2], dtype='float32')
    h, a = initial[:, :, 0], initial[:, :, 1]
    result = np.concatenate([h, a, h.max(axis=1, keepdims=True), data['climate'][sites]], axis=1).astype('float32')
    if result.shape != (len(sites), 43) or not np.isfinite(result).all(): raise ValueError('Invalid 43-input features')
    return result


def target_delta(data, sites):
    initial = np.asarray(data['initial'][sites, :, :2], dtype='float64')
    end = np.asarray(data['y'][sites, :, 40, :2], dtype='float64')
    return ((end - initial) / SCALE).reshape(len(sites), 30)


def normalization(train_x):
    if train_x.shape != (52814, 43): raise ValueError('Fit normalization only on all training sites')
    mean = train_x.mean(axis=0, dtype='float64')
    raw_std = train_x.std(axis=0, dtype='float64', ddof=0)
    std = np.where(raw_std < 1e-8, 1., raw_std)
    return mean.astype('float32'), std.astype('float32'), raw_std


def metadata(paths):
    return {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in paths}


def source_inputs(cfg, l46):
    paths = [CONFIG, ET43 / 'protocol.json', ET43 / 'results.json',
             ET43 / 'training_features43.npy', ET43 / 'training_delta30.npy']
    for split in COUNTS:
        paths += [l46 / (split + '_climate12.npy'), Path(cfg['derived']) / (split + '_initial.npy')]
        if split != 'future':
            paths += [Path(cfg['cache']) / (split + '_' + key + '.npy') for key in ('ids', 'y', 'target')]
    return paths + [Path(cfg['test_dir']) / 'sample_submission.csv', Path(cfg['best_csv'])]


def engineering_check(out, cfg, l46):
    """Fixed CPU-only checks; a synthetic gradient step does not select settings."""
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    manifest = read(ET43 / 'manifest.json')['files']
    for name in ('training_features43.npy', 'training_delta30.npy'):
        if sha(ET43 / name) != manifest[name]: raise ValueError('ET43 training table changed')
    x = mmap(ET43 / 'training_features43.npy')
    delta = mmap(ET43 / 'training_delta30.npy')
    if x.shape != (52814, 43) or delta.shape != (52814, 30): raise ValueError('Full training table shape differs')
    train = open_split(cfg, l46, 'train')
    for first in range(0, 52814, 256):
        sites = np.arange(first, min(first + 256, 52814))
        np.testing.assert_array_equal(wide_features(train, sites), x[sites])
        np.testing.assert_array_equal(target_delta(train, sites), delta[sites])
    indices, checks = [], {}
    for split in ('train', 'val', 'holdout'):
        data = open_split(cfg, l46, split)
        ids = np.asarray(data['ids'])
        if len(ids) != COUNTS[split] or len(np.unique(ids)) != len(ids): raise ValueError('Invalid site ids')
        indices.append(ids)
        sites = np.unique([0, 1, data['count'] // 2, data['count'] - 1])
        raw = np.asarray(data['initial'][sites, :, :2], dtype='float64')
        reconstructed = target_delta(data, sites).reshape(-1, 15, 2) + raw / SCALE
        rows = (np.asarray(sites)[:, None] * 15 + np.arange(15)).ravel()
        np.testing.assert_array_equal(reconstructed.astype('float32').reshape(-1, 2), data['target'][rows])
        checks[split] = {'sampled_positions': list(map(int, sites)), 'site_age_target_order_exact': True}
    if len(np.unique(np.concatenate(indices))) != 54152: raise ValueError('Overlapping or incomplete site split')
    future = open_split(cfg, l46, 'future')
    if wide_features(future, np.array([0, 6170, 6171, 12341])).shape != (4, 43): raise ValueError('Future scenario order differs')
    mean, std, raw_std = normalization(np.asarray(x))
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0): raise ValueError('Invalid training normalization')
    torch.manual_seed(SEED)
    model = JointAgeMLP().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device='cpu').manual_seed(7821)
    toy_x = torch.randn(32, 43, generator=generator)
    toy_y = torch.randn(32, 30, generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss = (model(toy_x) - toy_y).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    model.eval()
    with torch.inference_mode(): before = model(toy_x[:9]).clone()
    save_torch(out / '中文工程检查模型.pt', {'state_dict': model.state_dict(), 'architecture': [43, 256, 256, 30]})
    restored = JointAgeMLP().cpu().eval()
    restored.load_state_dict(torch.load(out / '中文工程检查模型.pt', map_location='cpu', weights_only=True)['state_dict'])
    with torch.inference_mode(): torch.testing.assert_close(before, restored(toy_x[:9]), rtol=0, atol=0)
    # Sentinel age/target values establish H/AGB interleaving independently of real data.
    sentinel = np.arange(2 * 15 * 2).reshape(2, 15, 2)
    flat = sentinel.reshape(2, 30)
    np.testing.assert_array_equal(flat[:, 0::2], sentinel[:, :, 0])
    np.testing.assert_array_equal(flat[:, 1::2], sentinel[:, :, 1])
    result = {'checked_at': now(), 'status': 'engineering_checks_passed',
              'formal_training_started': False, 'GPU_used': False,
              'synthetic_CPU_gradient_steps': 1, 'synthetic_samples': 32,
              'parameters': sum(p.numel() for p in model.parameters()),
              'full_train43_and_delta30_exactly_ET43': True, 'all52814_training_rows_checked': True,
              'historical_target_order': checks, 'future_scenario_boundaries_checked': True,
              'target30_interleaving_checked': True, 'unicode_torch_reload_exact': True,
              'normalization_fitted_sites': 52814, 'low_variance_feature_indices': np.flatnonzero(raw_std < 1e-8).tolist(),
              'hyperparameters_selected_from_synthetic_data': False, 'torch_version': torch.__version__}
    write(out / 'engineering_checks.json', result)
    return result


def frozen_grus(cfg, split, verified):
    root = Path(cfg['old_full_archive'])
    manifest = read(root / 'manifest.json')['files']
    predictions = []
    for seed in SEEDS:
        if split == 'future': rel = f'gru_history40_seed{seed}/profile_future_raw_scaled.npy'
        else:
            window = 'validation' if split == 'val' else 'historical_check'
            rel = f'gru_history40_seed{seed}/profile_{window}_trajectory.npy'
        path = root / rel
        digest = sha(path)
        if digest != manifest[rel]: raise ValueError('Old GRU prediction hash differs')
        verified[str(path)] = digest
        values = mmap(path)
        if split != 'future': values = values[:, -1]
        predictions.append(np.maximum(np.asarray(values, dtype='float64'), 0.))
    return np.mean(predictions, axis=0)


@torch.inference_mode()
def infer(model, x, initial_scaled, mean, std, device):
    model.eval()
    result = np.empty((len(x), 30), dtype='float32')
    for first in range(0, len(x), 4096):
        stop = min(first + 4096, len(x))
        values = torch.from_numpy(np.ascontiguousarray((x[first:stop] - mean) / std)).to(device)
        result[first:stop] = model(values).cpu().numpy()
    raw = result.astype('float64').reshape(-1, 15, 2) + initial_scaled
    if not np.isfinite(raw).all(): raise ValueError('Nonfinite MLP endpoint')
    return raw.reshape(-1, 2)


def group_scores(cfg, split, data, pure, combined):
    n = COUNTS[split]
    y = np.asarray(data['target'], dtype='float64')
    baseline = np.asarray(mmap(CHAT / 'outputs/V34_完整双路线_20261031_024755/combined' / (split + '_benchmark0085.npy')), dtype='float64')
    fixed = read(CHAT / 'work/independent_recovery_plan/matched_site_historical_validation.json')
    selected = np.isin(data['ids'], fixed['splits'][split]['matched_global_site_ids'])
    assert selected.sum() == (50 if split == 'val' else 100)
    masks = {'all': np.ones(n, dtype=bool), 'static_matched_to_K': selected, 'other_historical_sites': ~selected}
    et_manifest = read(ET43 / 'manifest.json')['files']
    models = {'baseline0085': baseline, 'MLP43_pure': pure, 'MLP43_half_oldGRU3': combined}
    for label, suffix in (('ET43_pure', '_pure_nonnegative_scaled.npy'), ('ET43_half_oldGRU3', '_half_oldGRU3.npy')):
        path = ET43 / (split + suffix)
        if sha(path) != et_manifest[path.name]: raise ValueError('ET43 reference prediction changed')
        models[label] = np.asarray(mmap(path), dtype='float64')
    groups = {}
    for group, mask in masks.items():
        groups[group] = {}
        base_error = (baseline - y).reshape(n, 15, 2)[mask] ** 2
        for name, prediction in models.items():
            sq = (prediction - y).reshape(n, 15, 2)[mask] ** 2
            groups[group][name] = {'sites': int(mask.sum()), 'rows': int(mask.sum() * 15),
                                  'total_mse': float(sq.mean()), 'target_mse': sq.mean(axis=(0, 1)).tolist(),
                                  'paired_total_MSE_difference_vs0085': float((sq - base_error).mean()),
                                  'paired_target_MSE_difference_vs0085': (sq - base_error).mean(axis=(0, 1)).tolist()}
    return groups


def checked_csv(out, cfg, prediction):
    if prediction.shape != (185130, 2) or not np.isfinite(prediction).all() or np.any(prediction < 0): raise ValueError('Invalid final candidate')
    with (Path(cfg['test_dir']) / 'sample_submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'height', 'agb']: raise ValueError('Sample columns differ')
        ids = [row['id'] for row in reader]
    expected = [f'{scenario}_{site}_{age}' for scenario in ('ssp126', 'ssp585') for site in range(6171) for age in AGES]
    if ids != expected or len(set(ids)) != 185130: raise ValueError('Sample site-age order differs')
    path = out / 'CarbonGlobe_JMLP43_half_oldGRU3_CG52814_R2initial_nonnegative.csv'
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'height', 'agb'])
        writer.writerows((name, float(p[0]), float(p[1])) for name, p in zip(ids, prediction))
    replace(temp, path)
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [r['id'] for r in rows] != ids: raise ValueError('Candidate IDs changed')
    reread = np.array([[float(r['height']), float(r['agb'])] for r in rows])
    np.testing.assert_array_equal(reread, prediction)
    return {'file': str(path), 'rows': 185130, 'sha256': sha(path), 'sample_order_exact': True,
            'finite_nonnegative': True, 'roundtrip_exact': True, 'already_scaled_no_second_division': True,
            'weights': {'MLP43': .5, 'oldGRU3_mean': .5}, 'public_score': None, 'uploaded': False}


def train(out, cfg, l46):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / key).exists() for key in ('best.pt', 'last.pt', 'results.json', 'failure.json')):
        raise RuntimeError('Preserve previous training artifacts; register a fresh output directory')
    source = out / 'source/joint_age_mlp.py'
    source.parent.mkdir(exist_ok=True)
    if Path(__file__).resolve() != source.resolve(): shutil.copy2(__file__, source)
    source_hash = sha(source)
    device, device_receipt = choose_device()
    protocol = {'created_at': now(), 'name': 'JMLP43_full_joint15age', 'train_sites': 52814,
                'ages': AGES.tolist(), 'endpoint_horizon_years': 40, 'scalar_endpoint_labels': 1584420,
                'supervised_age_trajectories': 792210, 'one_site_is_one_30output_training_row': True,
                'architecture': [43, 256, 256, 30], 'activation': 'SiLU; no final activation',
                'input43_order': 'H15,AGB15,max(initialH)1,L46climate12, identical to ET43',
                'output30_order': 'age1 H,age1 AGB,age10 H,age10 AGB,...age500 H,age500 AGB',
                'target': '(physical endpoint-initial)/SCALE; add initial/SCALE at inference',
                'input_normalization': '43 population means and std fitted only on all52814 training sites; std<1e-8 becomes1',
                'optimizer': 'AdamW', 'learning_rate': 1e-3, 'weight_decay': 1e-4, 'batch_size': BATCH,
                'seed': SEED, 'max_epochs': MAX_EPOCHS, 'validation_patience': PATIENCE,
                'validation_selection': 'pure-model final nonnegative endpoint MSE on338 sites only',
                'holdout_and_matched_subgroups_do_not_select_epochs': True,
                'historical_priority_condition': 'both full historical sets combined totalMSE<=0085 and neither target>2pct worse; descriptive resource priority only',
                'budget_seconds': BUDGET, 'budget_scope': 'training epochs, validation, epoch logs and checkpoints; excludes setup and final inference',
                'budget_rule': 'stop after first complete epoch reaching300s; one complete-epoch overrun allowed, never discard last minibatch',
                'all_sites_once_per_epoch': True, 'shuffle': 'seeded torch.randperm over52814 sites',
                'float_precision': 'float32 training; no AMP; float64 baseline addition and final metric',
                'candidate_formula': '.5*max(new MLP scaled endpoint,0)+.5*mean3(max(each oldGRU scaled endpoint,0))',
                'one_fixed_candidate_only': True, 'pure_model_only_as_arrays': True,
                'no_initial_input_clipping_or_height_cap': True, 'no_hyperparameter_grid': True,
                'execution_device': device_receipt,
                'device_rule': 'CUDA only if nvidia-smi GPU0 free memory>=2048MiB; otherwise CPU4threads, no CUDA initialization required',
                'source': {'ET43': str(ET43), 'L46': str(l46)}, 'source_sha256': source_hash,
                'initial_R2_officially_confirmed': False, 'raw_sources_readonly': True,
                'previously_inspected_historical_sets': True, 'matched_group_auxiliary_only': True,
                'automatic_submission': False}
    write(out / 'protocol.json', protocol)
    paths = source_inputs(cfg, l46)
    before = metadata(paths)
    write(out / 'source_metadata_before.json', before)
    def progress(stage, **details):
        item = {'updated_at': now(), 'stage': stage, 'pid': os.getpid(), 'output': str(out),
                'status': stage if stage in ('complete', 'failed') else 'running',
                'device': device.type, **details}
        write(out / 'progress.json', item)
        write(POINTER, item)
        print(json.dumps(item, ensure_ascii=True), flush=True)
    model, optimizer, history = None, None, []
    completed_epochs, seen = 0, 0
    try:
        progress('engineering_check_CPU')
        engineering_check(out / 'engineering_check', cfg, l46)
        torch.set_num_threads(device_receipt['CPU_threads'])
        torch.manual_seed(SEED)
        if device.type == 'cuda': torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
        x = np.array(mmap(ET43 / 'training_features43.npy'), dtype='float32')
        y = np.array(mmap(ET43 / 'training_delta30.npy'), dtype='float32')
        mean, std, raw_std = normalization(x)
        np.savez(out / 'normalization.npz', mean=mean, std=std, raw_std=raw_std,
                 fit_sites=np.array(52814), fit_source_sha256=np.array(sha(ET43 / 'training_features43.npy')))
        compact_sources = {str(p): sha(p) for p in paths if p.stat().st_size < 40 * 1024 * 1024}
        write(out / 'compact_source_sha256.json', compact_sources)
        train_x = torch.from_numpy((x - mean) / std).to(device)
        train_y = torch.from_numpy(y).to(device)
        validation = open_split(cfg, l46, 'val')
        vx = wide_features(validation, np.arange(338))
        vi = np.asarray(validation['initial'][:, :, :2], dtype='float64') / SCALE
        vy = np.asarray(validation['target'], dtype='float64')
        model = JointAgeMLP().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_score, best_epoch, stale = float('inf'), 0, 0
        training_started = time.monotonic()
        last_log = training_started
        stop_reason = 'max_epochs'
        progress('training_started', train_sites=52814, trajectories=792210, max_epochs=MAX_EPOCHS, budget_seconds=BUDGET)
        for epoch in range(1, MAX_EPOCHS + 1):
            tick = time.monotonic()
            order = torch.randperm(52814, device=device)
            model.train()
            accumulator = torch.zeros((), device=device, dtype=torch.float64)
            seen = 0
            for first in range(0, 52814, BATCH):
                indices = order[first:first + BATCH]
                optimizer.zero_grad(set_to_none=True)
                loss = (model(train_x[indices]) - train_y[indices]).square().mean()
                if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('Nonfinite MLP gradient')
                optimizer.step()
                accumulator += loss.detach().double() * len(indices)
                seen += len(indices)
            if seen != 52814: raise ValueError('Incomplete training epoch')
            raw = infer(model, vx, vi, mean, std, device)
            current_score = float(np.mean((np.maximum(raw, 0.) - vy) ** 2))
            if not np.isfinite(current_score): raise ValueError('Nonfinite validation score')
            improved = current_score < best_score
            if improved:
                best_score, best_epoch, stale = current_score, epoch, 0
                save_torch(out / 'best.pt', {'state_dict': model.state_dict(), 'architecture': [43, 256, 256, 30],
                           'epoch': epoch, 'validation_score': current_score, 'source_sha256': source_hash})
            else: stale += 1
            completed_epochs = epoch
            elapsed = time.monotonic() - training_started
            record = {'epoch': epoch, 'seen_sites': seen, 'supervised_age_endpoints': seen * 15,
                      'training_MSE': float(accumulator.item()) / seen, 'validation_final_MSE': current_score,
                      'best_epoch': best_epoch, 'best_validation_MSE': best_score,
                      'epoch_seconds': time.monotonic() - tick, 'training_elapsed_seconds': elapsed}
            history.append(record)
            write(out / 'history.json', history)
            save_torch(out / 'last.pt', {'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                       'completed_epochs': epoch, 'seen_sites_in_epoch': seen, 'best_epoch': best_epoch,
                       'best_score': best_score, 'stale': stale, 'torch_rng': torch.get_rng_state(),
                       'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None,
                       'training_elapsed_seconds': elapsed,
                       'source_sha256': source_hash, 'partial_epoch': False})
            if epoch == 1 or epoch % 10 == 0 or time.monotonic() - last_log >= 15:
                progress('epoch_complete', **record)
                last_log = time.monotonic()
            if time.monotonic() - training_started >= BUDGET:
                stop_reason = '300second_budget_at_complete_epoch_boundary'
                break
            if stale >= PATIENCE:
                stop_reason = 'validation_patience15'
                break
        training_seconds = time.monotonic() - training_started
        checkpoint = torch.load(out / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        probe = torch.from_numpy((vx[:17] - mean) / std).to(device)
        with torch.inference_mode(): before_probe = model(probe).clone()
        restored = JointAgeMLP().to(device).eval()
        restored.load_state_dict(torch.load(out / 'best.pt', map_location=device, weights_only=True)['state_dict'])
        with torch.inference_mode(): torch.testing.assert_close(before_probe, restored(probe), rtol=0, atol=0)
        del restored, train_x, train_y, optimizer
        optimizer = None
        comparison, verified, candidate = {}, {}, None
        for split in ('val', 'holdout', 'future'):
            data = open_split(cfg, l46, split)
            xx = wide_features(data, np.arange(data['count']))
            initial_scaled = np.asarray(data['initial'][:, :, :2], dtype='float64') / SCALE
            raw = infer(model, xx, initial_scaled, mean, std, device)
            pure = np.maximum(raw, 0.)
            combined = .5 * pure + .5 * frozen_grus(cfg, split, verified)
            np.save(out / (split + '_raw_scaled.npy'), raw, allow_pickle=False)
            np.save(out / (split + '_pure_nonnegative_scaled.npy'), pure, allow_pickle=False)
            np.save(out / (split + '_half_oldGRU3.npy'), combined, allow_pickle=False)
            if split == 'future': candidate = checked_csv(out, cfg, combined)
            else: comparison[split] = group_scores(cfg, split, data, pure, combined)
            progress('evaluation_complete', split=split)
        if before != metadata(paths): raise ValueError('Source metadata changed during run')
        for path, expected in compact_sources.items():
            if sha(path) != expected: raise ValueError('Compact input changed during run')
        if sha(source) != source_hash or sha(__file__) != source_hash: raise ValueError('Running frozen source changed')
        priority = all(comparison[s]['all']['MLP43_half_oldGRU3']['total_mse'] <= comparison[s]['all']['baseline0085']['total_mse']
                       and np.all(np.asarray(comparison[s]['all']['MLP43_half_oldGRU3']['target_mse']) <= 1.02 * np.asarray(comparison[s]['all']['baseline0085']['target_mse']))
                       for s in ('val', 'holdout'))
        result = {'status': 'complete', 'finished_at': now(), 'epochs_completed': completed_epochs,
                  'best_epoch': best_epoch, 'best_validation_MSE': best_score, 'stop_reason': stop_reason,
                  'training_seconds': training_seconds, 'full_sites_every_completed_epoch': 52814,
                  'full_age_endpoints_every_completed_epoch': 792210, 'architecture': [43, 256, 256, 30],
                  'comparisons': comparison, 'candidate': candidate, 'historical_priority_gate': priority,
                  'model_sha256': sha(out / 'best.pt'), 'best_weight_reload_exact': True,
                  'training_only_normalization': True, 'source_metadata_and_compact_hashes_unchanged': True,
                  'old_GRU_hashes_verified': verified, 'device': device.type, 'device_receipt': device_receipt,
                  'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else 0.,
                  'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20 if device.type == 'cuda' else 0.,
                  'public_score': None, 'automatic_submission': False, 'hyperparameters_searched': False}
        write(out / 'results.json', result)
        lines = ['# 43项输入、联合15林龄MLP结果', '',
                 '架构43→256→256→30，SiLU。输入、标签和林龄顺序与ET43相同，改变的是模型形式。全部52,814站点及15林龄保留，每轮监督792,210个年龄终点。', '',
                 f'完成{completed_epochs}个完整轮次，最佳第{best_epoch}轮，训练阶段{training_seconds:.1f}秒；停止原因：{stop_reason}。', '',
                 '只使用训练站点拟合43项输入均值和标准差，没有输入裁负、35米上限或超参搜索。纯模型的原始与最终非负预测均保存为数组。唯一CSV按新MLP及旧三个GRU均值各50%生成；没有根据分组调权。', '',
                 '| 集合 | 分组 | 模型 | 总MSE | 树高MSE | AGB MSE |', '|---|---|---|---:|---:|---:|']
        for split, groups in comparison.items():
            for group, models in groups.items():
                for label, row in models.items():
                    lines.append(f"| {split} | {group} | {label} | {row['total_mse']:.8f} | {row['target_mse'][0]:.8f} | {row['target_mse'][1]:.8f} |")
        lines += ['', '全局历史优先条件通过：' + str(priority), '',
                  '历史集合此前已查看；静态对应子组不是未来真值，也不参与选轮次。未通过不代表未来必然无效，通过也不能保证公开提分。当前公开成绩未知，不自动上传或提交。', '',
                  '原数据、旧模型和其他实验代码保持不变。300秒预算在完整epoch边界检查，允许最后一个完整epoch越过边界；没有把未完成epoch算作全量轮次。', '']
        (out / '训练结果.md').write_text('\n'.join(lines), encoding='utf-8')
        write(out / 'manifest.json', {'created_at': now(), 'files': {
            p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*')
            if p.is_file() and p.name not in ('manifest.json', 'progress.json')}, 'uploaded': False})
        progress('complete', epochs=completed_epochs, best_epoch=best_epoch, training_seconds=training_seconds,
                 historical_priority_gate=priority, candidate=candidate['file'])
        return result
    except Exception as error:
        if model is not None:
            save_torch(out / 'failed_checkpoint.pt', {'state_dict': model.state_dict(),
                       'optimizer': None if optimizer is None else optimizer.state_dict(),
                       'completed_epochs': completed_epochs, 'seen_sites_in_active_epoch': seen,
                       'partial_epoch_not_counted_complete': seen != 52814,
                       'source_sha256': source_hash})
        write(out / 'failure.json', {'status': 'failed', 'stopped_at': now(), 'error': str(error),
                                     'completed_epochs': completed_epochs, 'traceback': traceback.format_exc()})
        progress('failed', error=str(error), completed_epochs=completed_epochs)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    if not out.is_relative_to(CHAT): raise ValueError('Output must remain inside the chat workspace')
    cfg, l46 = context()
    if args.train: train(out, cfg, l46)
    else:
        result = engineering_check(out, cfg, l46)
        _, device_receipt = choose_device()
        write(out / 'device_preflight.json', device_receipt)
        result['formal_device_if_started_now'] = device_receipt
        print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__': main()
