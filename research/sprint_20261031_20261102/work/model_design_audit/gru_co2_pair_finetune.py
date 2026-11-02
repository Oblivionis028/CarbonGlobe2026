"""Five-epoch pretrained ProfileGRU CO2-ignore pair; default is CPU read-only checks.

Reuses the original PairedSteps and complete-cursor training loop. --gpu-check
uses only disposable engineering models. --train requires free GPU/RAM and a
successful GPU check. All candidates use fixed NC1 trees and old GRU27/28.
"""
from __future__ import annotations
import argparse
import copy
import csv
import ctypes
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
PROJECT = Path(r'D:\KAGGLE\CarbonGlobe2026')
ORIGINAL = PROJECT / 'artifacts/releases/V33_height_only_public0085_20261030_133258'
BASE_CFG = CHAT / 'outputs/B085_AGB_full_recovery_20261031_125503/config.json'
NC1 = CHAT / 'outputs/NCO2_AGB_full_20261031_173343'
NC1_CSV_SHA = '5d8345fea89e6d1ff77e2e719d99f68525d1f8ae98d2fc48c700fcebb751a764'
POINTER = CHAT / 'outputs/GRU_CO2_pair_当前任务.json'
SEED, EPOCHS, BUDGET = 20261026, 5, 1800.
MIN_GPU_MIB, MIN_RAM_GIB = 3072, 5.
ARMS = ('control', 'profile')
LABELS = {'control': 'unmasked', 'profile': 'CO2_ignored'}


class TrialBudgetExceeded(RuntimeError):
    pass


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def replace(origin, target):
    for attempt in range(10):
        try:
            Path(origin).replace(target)
            return
        except PermissionError:
            if attempt == 9: raise
            time.sleep(.15)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    replace(temporary, path)


def save_pt(path, value):
    path = Path(path)
    temp = path.with_suffix('.pt.tmp')
    torch.save(value, temp)
    replace(temp, path)


def resources():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'totalpage', 'availpage', 'virtual', 'availvirtual', 'extended')]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    info = {'checked_at': now(), 'free_RAM_GiB': memory.available / 2**30,
            'minimum_RAM_GiB': MIN_RAM_GIB, 'minimum_free_GPU_MiB': MIN_GPU_MIB,
            'CUDA_context_created_by_query': False}
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, check=True, timeout=5)
        info['free_GPU0_MiB'] = int(query.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        info.update(free_GPU0_MiB=0, GPU_query_error=str(error))
    info['may_initialize_GPU'] = bool(info['free_RAM_GiB'] >= MIN_RAM_GIB and info['free_GPU0_MiB'] >= MIN_GPU_MIB)
    return info


def ignore_co2(climate):
    changed = climate.clone()
    changed[..., 8:32] = 0.
    return changed


def build_context(out):
    """Copy verified old sources; adapt only their in-memory bindings and run function."""
    out.mkdir(parents=True, exist_ok=True)
    original_manifest = read(ORIGINAL / 'manifest.json')['files']
    source_dir = out / 'source'
    source_dir.mkdir(exist_ok=True)
    worker = source_dir / 'gru_co2_pair_finetune.py'
    if worker.exists() and sha(worker) != sha(__file__): raise ValueError('A different frozen worker exists')
    if Path(__file__).resolve() != worker.resolve(): shutil.copy2(__file__, worker)
    hashes = {'source/gru_co2_pair_finetune.py': sha(worker)}
    prefix = 'original_GRU_source/'
    for rel, expected in original_manifest.items():
        if not rel.startswith(prefix) or not rel.endswith('.py'): continue
        old = ORIGINAL / rel
        if sha(old) != expected: raise ValueError('Old GRU source changed: ' + rel)
        dest = source_dir / 'base' / rel[len(prefix):]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha(dest) != expected: raise ValueError('Preserve differing frozen source')
        if not dest.exists(): shutil.copy2(old, dest)
        hashes[dest.relative_to(out).as_posix()] = expected
    sys.path[:0] = [str(source_dir / 'base/src'), str(source_dir / 'base/scripts/resilient_v2')]
    from carbonglobe import profile_gru as pg
    from carbonglobe import profile_data as pd
    cfg = read(ORIGINAL / 'original_GRU_config.json')
    paths = read(BASE_CFG)
    cfg.update({k: paths[k] for k in ('project', 'data_dir', 'test_dir', 'artifact_dir', 'cache')})
    cfg.update(seed=SEED, epochs=EPOCHS, learning_rate=3e-5, weight_decay=1e-4, lr_decay=.97,
               output=str(out), batch_size=256, validation_batch_size=256, evaluation_site_block=32,
               training_site_block=512, checkpoint_interval_seconds=120, gru_threads=2,
               annual_cuda_graph=True, patience=8)
    for rel, dest_name in (('normalization.npz', 'normalization.npz'),
                           ('gru_history40_seed20261026/best_profile.pt', 'pretrained_seed26.pt')):
        old = ORIGINAL / rel
        if sha(old) != original_manifest[rel]: raise ValueError('Original weights/statistics changed')
        dest = out / dest_name
        if dest.exists() and sha(dest) != original_manifest[rel]: raise ValueError('Differing copied normalization/weight')
        if not dest.exists(): shutil.copy2(old, dest)
    old_state = torch.load(out / 'pretrained_seed26.pt', map_location='cpu', weights_only=True)['state_dict']
    stats = dict(np.load(out / 'normalization.npz', allow_pickle=False))
    state_sha, stats_sha = sha(out / 'pretrained_seed26.pt'), sha(out / 'normalization.npz')
    base_class, base_steps = pg.ProfileGRU, pg.PairedSteps
    base_initial = pg.initial_features

    class PretrainedProfileGRU(base_class):
        def __init__(self, monthly_hidden=128, annual_hidden=256):
            super().__init__(monthly_hidden, annual_hidden)
            self.load_state_dict(old_state)
            self.ignore_CO2 = False
        def forward(self, climate, initial_z, initial_scaled, initial_age, arm='anchored'):
            if self.ignore_CO2: climate = ignore_co2(climate)
            return super().forward(climate, initial_z, initial_scaled, initial_age, arm)

    class ClimatePairedSteps(base_steps):
        def __init__(self, models, optimizers, batch_size, use_graph=True):
            models['control'].ignore_CO2 = False
            models['profile'].ignore_CO2 = True
            super().__init__(models, optimizers, batch_size, use_graph)
        def run(self, arm, inputs, truth):
            if arm == 'profile': inputs = (ignore_co2(inputs[0]), *inputs[1:])
            return super().run(arm, inputs, truth)

    # Both logical arms receive actual profile37. The old control's zero context
    # is deliberately not reused in this new comparison.
    def actual_profile(initial, statistics, arm):
        return base_initial(initial, statistics, 'profile')

    pg.ProfileGRU = PretrainedProfileGRU
    pg.PairedSteps = ClimatePairedSteps
    pg.initial_features = actual_profile
    nc1_result = read(NC1 / 'results.json')
    baseline_file = Path(nc1_result['candidate']['file'])
    if sha(baseline_file) != NC1_CSV_SHA: raise ValueError('NC1 fixed baseline changed')
    baseline_copy = out / 'reference_NC1_public0084.csv'
    if baseline_copy.exists() and sha(baseline_copy) != NC1_CSV_SHA: raise ValueError('Different trial baseline exists')
    if not baseline_copy.exists(): shutil.copy2(baseline_file, baseline_copy)
    with baseline_copy.open(encoding='utf-8-sig', newline='') as stream:
        baseline_future = np.array([[float(row['height']), float(row['agb'])] for row in csv.DictReader(stream)])
    trial_clock = {'started': None, 'previous': 0.}
    tracked_raw_paths = [Path(cfg['data_dir']) / 'data_global/glob_X_fea.npy']
    for split in ('train', 'val', 'holdout'):
        tracked_raw_paths += [Path(cfg['cache']) / (split + '_ids.npy'),
                              Path(cfg['cache']) / (split + '_y.npy')]
    tracked_raw_paths += [Path(cfg['test_dir']) / ('test_' + s + '.npz') for s in ('ssp126', 'ssp585')]
    def source_metadata():
        return {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in tracked_raw_paths}
    metadata_file = out / 'source_metadata_before.json'
    if metadata_file.exists():
        raw_metadata = read(metadata_file)
        if raw_metadata != source_metadata(): raise ValueError('Source metadata changed since trial preparation')
    else:
        raw_metadata = source_metadata()
        write(metadata_file, raw_metadata)
    def elapsed():
        return trial_clock['previous'] + (0. if trial_clock['started'] is None else time.monotonic() - trial_clock['started'])
    def status(suite, name, stage, **details):
        state = ('not_started_resources_insufficient' if stage == 'not_started_resources_insufficient' else
                 'failed' if stage == 'failed' else
                 'budget_stopped' if stage == 'budget_stopped_complete_cursor_preserved' else
                 'complete' if stage == 'complete' and name == 'trial' else 'running')
        item = {'updated_at': now(), 'output': str(out), 'stage': stage, 'job': name, 'pid': os.getpid(),
                'status': state,
                'training_active': state == 'running',
                'trial_elapsed_seconds': elapsed(), **details}
        write(out / 'progress.json', item)
        write(POINTER, item)
        print(json.dumps(item, ensure_ascii=True), flush=True)
    def guarded_save(path, value):
        if Path(path).name == 'last.pt':
            value['trial_elapsed_seconds'] = elapsed()
            value['best_file_sha256'] = {a: sha(Path(path).parent / ('best_' + a + '.pt'))
                                         for a in ARMS if (Path(path).parent / ('best_' + a + '.pt')).exists()}
        save_pt(path, value)
    def preserved(*unused):
        for rel, expected in hashes.items():
            if sha(out / rel) != expected: raise ValueError('Frozen trial source changed: ' + rel)
        if sha(out / 'pretrained_seed26.pt') != state_sha or sha(out / 'normalization.npz') != stats_sha:
            raise ValueError('Copied start weights or statistics changed')
        if sha(baseline_copy) != NC1_CSV_SHA: raise ValueError('Fixed baseline changed')
        if raw_metadata != source_metadata(): raise ValueError('Original source metadata changed')
        return {'checked_at': now(), 'frozen_sources_weights_statistics_and_baseline_unchanged': True,
                'raw_source_metadata_unchanged': True}
    pg.status, pg.save_pt, pg.source_preserved = status, guarded_save, preserved
    run_source = inspect.getsource(pg.run)
    marker = "                    for offset in range(begin,len(order),cfg['batch_size']):\n"
    insertion = marker + """                        if trial_elapsed_seconds() >= 1800.:
                            checkpoint(epoch,bi,offset,seen,{a:float(v.item()) for a,v in accum.items()})
                            raise TrialBudgetExceeded('30-minute training budget reached; complete cursor saved')
"""
    if run_source.count(marker) != 1: raise ValueError('Original training cursor marker changed')
    run_source = run_source.replace(marker, insertion)
    selection = "score=scores['endpoint']['nonnegative']['score'];record[arm]=scores"
    if run_source.count(selection) != 1: raise ValueError('Original selection marker changed')
    run_source = run_source.replace(selection, "score=scores['endpoint']['nonnegative']['agb_mse'];record[arm]=scores")
    generated = source_dir / 'run_finetune_generated.py'
    generated.write_text(run_source, encoding='utf-8')
    hashes[generated.relative_to(out).as_posix()] = sha(generated)
    namespace = dict(pg.__dict__)
    namespace.update(trial_elapsed_seconds=elapsed, TrialBudgetExceeded=TrialBudgetExceeded)
    exec(compile(run_source, str(generated), 'exec'), namespace)
    cfg['trial_source_sha256'] = hashes
    cfg['start_weights_sha256'] = state_sha
    cfg['initial_profile_mode_both_arms'] = 'actual profile37'
    config_file = out / 'config.json'
    if config_file.exists() and read(config_file) != cfg: raise ValueError('Existing training config differs')
    if not config_file.exists(): write(config_file, cfg)
    write(out / 'source_sha256.json', hashes)
    protocol = {'registered_at': now(), 'name': 'pretrained_ProfileGRU_CO2_ignore_pair',
                'start_checkpoint': str(ORIGINAL / 'gru_history40_seed20261026/best_profile.pt'),
                'start_checkpoint_sha256': state_sha, 'normalization_sha256': stats_sha,
                'same_pretrained_initial_weights': True, 'seed': SEED, 'epochs_max': EPOCHS,
                'train_sites': 52814, 'train_ages': 15, 'years': 40, 'trajectories_per_complete_epoch': 792210,
                'actual_input_both_arms': 'own7 plus known initial15H and15AGB =profile37',
                'control': 'all136 normalized climate channels',
                'masked': 'normalized raw climate columns8:32 set0 in independent batches, training/evaluation/future all identical policy',
                'optimizer': 'fresh AdamW', 'lr': 3e-5, 'weight_decay': 1e-4, 'lr_epoch_multiplier': .97,
                'loss': '.5 endpoint H/AGB MSE + .5 annual H/AGB MSE',
                'gradient_clip': 1., 'batch_size': 256, 'same_site_and_trajectory_order': True,
                'runtime': 'original validated PairedSteps/CapturedAnnualStep; no new GPU optimizer',
                'selection': 'best338-site pure-member endpoint AGB MSE among completed epochs1..5, same criterion for both arms',
                'change_vs_original_frozen_training': 'low-lr continuation and AGB endpoint checkpoint selection; old frozen model selected total endpoint MSE; paired arms differ only by CO2 policy',
                'holdout_not_used_for_epoch_selection': True, 'no_extra_epoch_seed_or_weight_search': True,
                'budget_seconds': BUDGET, 'budget_scope': 'run initialization, training, validation, checkpointing; final inference excluded',
                'budget_checkpoint': 'checked before paired minibatch; both-arm safe complete cursor persisted, partial epoch not called complete',
                'resource_threshold': {'GPU0_free_MiB': MIN_GPU_MIB, 'RAM_free_GiB': MIN_RAM_GIB},
                'candidate_formulas': ['control AGB-only seed26 replacement, NC1 H unchanged',
                                       'masked AGB-only seed26 replacement, NC1 H unchanged',
                                       'masked both-target seed26 replacement; same fine-tuned weights'],
                'old_seed27_seed28_GRUs_and_NC1_AGB_tree_kept': True,
                'baseline_NC1_CSV_sha256': NC1_CSV_SHA, 'baseline_public_score': .084,
                'control_both_targets_internal_only': True, 'not_a_claim_of_environment_data_correction': True,
                'initial_R2_officially_confirmed': False, 'original_data_readonly': True,
                'no_automatic_submission': True}
    if not (out / 'protocol.json').exists(): write(out / 'protocol.json', protocol)
    return {'out': out, 'cfg': cfg, 'paths': paths, 'pg': pg, 'pd': pd, 'stats': stats,
            'hashes': hashes, 'run': namespace['run'], 'clock': trial_clock, 'elapsed': elapsed,
            'preserved': preserved, 'baseline_future': baseline_future, 'status': status}


def readonly_check(ctx):
    pg, cfg, out = ctx['pg'], ctx['cfg'], ctx['out']
    train = pg.open_stream(cfg, cfg['cache'], 'train')
    if len(train['ids']) != 52814: raise ValueError('Training site count differs')
    block = pg.make_block(train, np.arange(2), ctx['stats'], 0, 40, device='cpu')
    torch.testing.assert_close(block['control'], block['profile'], rtol=0, atol=0)
    if block['profile'].shape != (30, 37): raise ValueError('Both arms must use real profile37')
    original = block['climate'].clone()
    changed = ignore_co2(block['climate'])
    torch.testing.assert_close(block['climate'], original, rtol=0, atol=0)
    torch.testing.assert_close(changed[..., :8], original[..., :8], rtol=0, atol=0)
    torch.testing.assert_close(changed[..., 32:], original[..., 32:], rtol=0, atol=0)
    if torch.count_nonzero(changed[..., 8:32]): raise ValueError('CO2 mask is not zero')
    model = pg.ProfileGRU().cpu()
    loaded = torch.load(out / 'pretrained_seed26.pt', map_location='cpu', weights_only=True)['state_dict']
    for key, value in model.state_dict().items(): torch.testing.assert_close(value, loaded[key], rtol=0, atol=0)
    save_pt(out / '中文权重只读重载核查.pt', {'state_dict': model.state_dict()})
    reloaded = torch.load(out / '中文权重只读重载核查.pt', map_location='cpu', weights_only=True)['state_dict']
    for key in loaded: torch.testing.assert_close(loaded[key], reloaded[key], rtol=0, atol=0)
    report = {'checked_at': now(), 'status': 'CPU_readonly_checks_passed', 'formal_training_started': False,
              'GPU_used': False, 'pretrained_state_exact': True, 'both_actual_profile37_exact': True,
              'unicode_torch_weight_roundtrip_exact': True,
              'only_normalized_climate8to31_changes': True, 'initial_state_base_age_unchanged': True,
              'original_climate_batch_unchanged': True, 'CUDA_prediction_reproduction': 'deferred until explicit GPU check',
              'resource_snapshot': resources()}
    write(out / 'readonly_preflight.json', report)
    return report


def gpu_check(ctx):
    info = resources()
    write(ctx['out'] / 'GPU_resource_check.json', info)
    if not info['may_initialize_GPU']: return {'status': 'not_started_resources_insufficient', 'resources': info}
    pg, cfg, stats, out = ctx['pg'], ctx['cfg'], ctx['stats'], ctx['out']
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    val = pg.open_stream(cfg, cfg['cache'], 'val')
    block = pg.make_block(val, np.arange(32), stats, 0, 40)
    probe = pg.ProfileGRU().cuda().eval()
    rows = torch.arange(256, device='cuda')
    inputs = (block['climate'][rows // 15], block['profile'][rows], block['base'][rows], block['age'][rows])
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        got = probe(*inputs, 'anchored').float().cpu().numpy()
    old = Path(ctx['paths']['old_full_archive']) / 'gru_history40_seed20261026/profile_validation_trajectory.npy'
    old_manifest = read(Path(ctx['paths']['old_full_archive']) / 'manifest.json')['files']
    if sha(old) != old_manifest['gru_history40_seed20261026/profile_validation_trajectory.npy']: raise ValueError('Old validation prediction changed')
    expected = np.load(old, mmap_mode='r')[:256]
    np.testing.assert_array_equal(got, expected)
    del probe, block, inputs, rows
    train = pg.open_stream(cfg, cfg['cache'], 'train')
    block = pg.make_block(train, np.arange(18), stats, 0, 40)
    largest_parameter_delta, largest_gradient_delta = 0., 0.
    elapsed_pairs = []
    for ignore in (False, True):
        graph_model = pg.ProfileGRU().cuda()
        graph_model.ignore_CO2 = ignore
        eager_model = copy.deepcopy(graph_model)
        opt = torch.optim.AdamW(graph_model.parameters(), lr=3e-5, weight_decay=1e-4)
        eopt = torch.optim.AdamW(eager_model.parameters(), lr=3e-5, weight_decay=1e-4)
        arm = 'profile' if ignore else 'control'
        # The wrapper requires both logical keys; sharing this test model is safe
        # because this disposable manager runs only the chosen key.
        class SingleArmSteps:
            def __init__(self):
                from annual_graph_optimization import CapturedAnnualStep
                self.capture = None
                self.capture_type = CapturedAnnualStep
            def run(self, inp, truth):
                if ignore: inp = (ignore_co2(inp[0]), *inp[1:])
                if self.capture is None: self.capture = self.capture_type(graph_model, opt, inp, truth, 'anchored')
                return self.capture.run(inp, truth)
        manager = SingleArmSteps()
        for count in (256, 146, 256):
            r = torch.arange(count, device='cuda')
            inp = (block['climate'][r // 15], block['profile'][r], block['base'][r], block['age'][r])
            truth = block['truth'][r]
            before = time.monotonic()
            eager_p, eager_loss, _ = pg.eager_step(eager_model, eopt, inp, truth)
            graph_p, graph_loss, _ = manager.run(inp, truth)
            torch.testing.assert_close(eager_p, graph_p, rtol=0, atol=0)
            torch.testing.assert_close(eager_loss, graph_loss, rtol=0, atol=0)
            for p, q in zip(eager_model.parameters(), graph_model.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                largest_parameter_delta = max(largest_parameter_delta, float((p - q).abs().max()))
                largest_gradient_delta = max(largest_gradient_delta, float((p.grad - q.grad).abs().max()))
            if count == 256: elapsed_pairs.append(time.monotonic() - before)
        del manager, graph_model, eager_model, opt, eopt, r, inp, truth, eager_p, eager_loss, graph_p, graph_loss
        gc.collect()
        torch.cuda.empty_cache()
    del block
    gc.collect()
    torch.cuda.empty_cache()
    report = {'checked_at': now(), 'status': 'GPU_engineering_checks_passed', 'formal_training_started': False,
              'actual_pretrained_val_rows': 256, 'all40year_predictions_exact': True,
              'maximum_val_replay_difference': float(np.max(np.abs(got - expected))),
              'disposable_train_batch_sizes': [256, 146, 256], 'both_climate_policies_checked': True,
              'capture_eager_predictions_losses_parameters_gradients_exact': True,
              'largest_parameter_delta': largest_parameter_delta, 'largest_gradient_delta': largest_gradient_delta,
              'measured_full_batch_engineering_step_seconds': elapsed_pairs,
              'no_hyperparameters_selected': True}
    write(out / 'GPU_engineering_checks.json', report)
    return report


def frozen_parts(ctx, split):
    """Independent fixed components used to check the three candidate formulas."""
    paths, out = ctx['paths'], ctx['out']
    old = Path(paths['old_full_archive'])
    old_manifest = read(old / 'manifest.json')['files']
    nc_manifest = read(NC1 / 'manifest.json')['files']
    original_manifest = read(ORIGINAL / 'manifest.json')['files']
    v33 = Path(read(ORIGINAL / 'benchmark.json')['source_primary_archive'])
    v33_manifest = read(v33 / 'manifest.json')['files']
    def load(root, rel, manifest):
        if sha(root / rel) != manifest[rel]: raise ValueError('Frozen prediction changed: ' + str(root / rel))
        return np.load(root / rel, mmap_mode='r', allow_pickle=False)
    gru, heights = [], []
    for seed in (20261026, 20261027, 20261028):
        if split == 'future':
            g = load(old, f'gru_history40_seed{seed}/profile_future_raw_scaled.npy', old_manifest)
            h = load(ORIGINAL, f'lgb_seed{seed}/profile_future_raw_scaled.npy', original_manifest)[:, 0]
        else:
            window = 'validation' if split == 'val' else 'historical_check'
            g = load(old, f'gru_history40_seed{seed}/profile_{window}_trajectory.npy', old_manifest)[:, -1]
            rel = f'models/F4_seed{seed}/pooled_height_{split}.npy'
            if rel in v33_manifest: h = load(v33, rel, v33_manifest)
            else: h = load(v33, f'models/F4_seed{seed}/{split}_raw_scaled.npy', v33_manifest)[:, 0]
        gru.append(np.maximum(np.asarray(g, dtype='float64'), 0.))
        heights.append(np.maximum(np.asarray(h, dtype='float64').reshape(-1), 0.))
    tree = np.maximum(np.asarray(load(NC1, split + '_tree_raw_scaled.npy', nc_manifest), dtype='float64'), 0.)
    baseline = np.asarray(load(NC1, split + '_candidate.npy', nc_manifest), dtype='float64')
    height = np.mean(heights, axis=0)
    canonical = np.stack([.5 * height + .5 * np.mean(gru, axis=0)[:, 0],
                          .5 * tree + .5 * np.mean(gru, axis=0)[:, 1]], axis=1)
    np.testing.assert_allclose(baseline, canonical, rtol=0, atol=1e-12)
    if split == 'future': np.testing.assert_array_equal(baseline, ctx['baseline_future'])
    return baseline, height, tree, gru


def checked_candidate(ctx, name, p):
    out, cfg = ctx['out'], ctx['cfg']
    if p.shape != (185130, 2) or not np.isfinite(p).all() or (p < 0).any(): raise ValueError('Invalid candidate')
    with (Path(cfg['test_dir']) / 'sample_submission.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['id', 'height', 'agb']: raise ValueError('Sample columns differ')
        ids = [row['id'] for row in reader]
    if len(ids) != 185130 or len(set(ids)) != 185130: raise ValueError('Sample IDs differ')
    path = out / 'candidates' / ('CarbonGlobe_FT5_' + name + '_NC1trees_oldGRU27_28_R2initial_nonnegative.csv')
    path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'height', 'agb'])
        writer.writerows((identifier, float(row[0]), float(row[1])) for identifier, row in zip(ids, p))
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [row['id'] for row in rows] != ids: raise ValueError('CSV order changed')
    restored = np.array([[float(row['height']), float(row['agb'])] for row in rows])
    np.testing.assert_array_equal(restored, p)
    return {'file': str(path), 'rows': len(p), 'sha256': sha(path), 'roundtrip_exact': True,
            'sample_order_exact': True, 'finite_nonnegative': True,
            'already_scaled_no_second_division': True, 'public_score': None, 'uploaded': False}


def finalize(ctx, result, budget_stopped=False):
    out, cfg, pg = ctx['out'], ctx['cfg'], ctx['pg']
    root = out / 'gru_history40_seed20261026'
    comparisons, candidates = {}, {}
    for split in ('val', 'holdout', 'future'):
        baseline, height, tree, old_gru = frozen_parts(ctx, split)
        if split == 'future': names = {a: a + '_future_raw_scaled.npy' for a in ARMS}
        else:
            window = 'validation' if split == 'val' else 'historical_check'
            names = {a: a + '_' + window + '_trajectory.npy' for a in ARMS}
        p = {}
        for arm, name in names.items():
            values = np.load(root / name, mmap_mode='r')
            raw = np.asarray(values if split == 'future' else values[:, -1], dtype='float32')
            np.save(out / (LABELS[arm] + '_' + split + '_raw_scaled.npy'), raw, allow_pickle=False)
            p[arm] = np.maximum(np.asarray(raw, dtype='float64'), 0.)
        combinations = {}
        for arm in ARMS:
            direct = np.stack([.5 * height + .5 * np.mean([p[arm], old_gru[1], old_gru[2]], axis=0)[:, 0],
                               .5 * tree + .5 * np.mean([p[arm], old_gru[1], old_gru[2]], axis=0)[:, 1]], axis=1)
            isolated = baseline.copy()
            isolated[:, 1] = direct[:, 1]
            np.testing.assert_array_equal(isolated[:, 0], baseline[:, 0])
            combinations[LABELS[arm] + '_AGB_only'] = isolated
            combinations[LABELS[arm] + '_both_internal'] = direct
        combinations['CO2_ignored_both'] = combinations['CO2_ignored_both_internal']
        for name, values in combinations.items(): np.save(out / (name + '_' + split + '.npy'), values, allow_pickle=False)
        if split == 'future':
            for name in ('unmasked_AGB_only', 'CO2_ignored_AGB_only', 'CO2_ignored_both'):
                candidates[name] = checked_candidate(ctx, name, combinations[name])
        else:
            y = np.asarray(np.load(Path(cfg['cache']) / (split + '_target.npy'), mmap_mode='r'), dtype='float64')
            def metric(prediction):
                error = np.asarray(prediction, dtype='float64') - y
                return {'total_mse': float(np.mean(error ** 2)), 'target_mse': np.mean(error ** 2, axis=0).tolist()}
            comparisons[split] = {'NC1_public0084': metric(baseline),
                                  'unmasked_pure': metric(p['control']), 'CO2_ignored_pure': metric(p['profile'])}
            comparisons[split].update({name: metric(values) for name, values in combinations.items()})
    result.update(status='complete', finalization_finished_at=now(), fine_tuning_budget_stopped=budget_stopped,
                  comparisons=comparisons, candidates=candidates,
                  current_baseline_remains_fixed_NC1=True, source_preservation=ctx['preserved'](),
                  no_new_epoch_seed_weight_search=True, automatic_submission=False)
    write(out / 'results.json', result)
    write(out / 'manifest.json', {'created_at': now(), 'files': {
        path.relative_to(out).as_posix(): sha(path) for path in out.rglob('*')
        if path.is_file() and path.name not in ('manifest.json', 'progress.json')}, 'uploaded': False})
    ctx['status'](out, 'trial', 'complete', completed_epochs=result.get('epochs_run'),
                  budget_stopped=budget_stopped, candidate_names=list(candidates))
    return result


def main(args):
    out = Path(args.output).resolve()
    if not out.is_relative_to(CHAT): raise ValueError('Output must stay in workspace')
    ctx = build_context(out)
    check = readonly_check(ctx)
    print(json.dumps(check, ensure_ascii=True), flush=True)
    if not args.train and not args.gpu_check: return
    gpu = gpu_check(ctx)
    print(json.dumps(gpu, ensure_ascii=True), flush=True)
    if gpu['status'] != 'GPU_engineering_checks_passed':
        write(out / 'state.json', gpu)
        ctx['status'](out, 'trial', 'not_started_resources_insufficient', resources=gpu.get('resources'))
        return
    if not args.train: return
    gate = resources()
    if not gate['may_initialize_GPU']:
        write(out / 'state.json', {'status': 'not_started_resources_insufficient', 'resources': gate})
        ctx['status'](out, 'trial', 'not_started_resources_insufficient', resources=gate)
        return
    root = out / 'gru_history40_seed20261026'
    if (root / 'last.pt').exists():
        if not args.resume: raise RuntimeError('Existing checkpoint preserved; use explicit --resume')
        checkpoint = torch.load(root / 'last.pt', map_location='cpu', weights_only=True)
        for arm, expected in checkpoint.get('best_file_sha256', {}).items():
            if sha(root / ('best_' + arm + '.pt')) != expected: raise ValueError('Resume best-file identity differs')
        ctx['clock']['previous'] = float(checkpoint['trial_elapsed_seconds'])
    ctx['clock']['started'] = time.monotonic()
    try:
        result = ctx['run'](ctx['cfg'], out, SEED, 'history40')
        finalize(ctx, result)
    except TrialBudgetExceeded:
        write(out / 'state.json', {'status': 'budget_stopped_complete_cursor_preserved', 'updated_at': now(),
                                   'checkpoint': str(root / 'last.pt'), 'elapsed_seconds': ctx['elapsed']()})
        # Finalization needs fully evaluated selected weights. No partial epoch
        # is silently treated as complete, and this branch never adds training.
        ctx['status'](out, 'trial', 'budget_stopped_complete_cursor_preserved')
    except Exception as error:
        write(out / 'failure.json', {'failed_at': now(), 'error': str(error), 'traceback': traceback.format_exc(),
                                     'recoverable_checkpoint': str(root / 'last.pt')})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpu-check', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
