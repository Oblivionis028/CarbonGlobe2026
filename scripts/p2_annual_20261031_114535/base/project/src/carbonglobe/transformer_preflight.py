"""Bounded functional checks on disposable models; never start an epoch."""
from __future__ import annotations

import copy
import gc
import io
import math
from pathlib import Path
import time
import unittest

import numpy as np
import torch

from .core import AGES, SCENARIOS, now, sha256
from .data import zip_memmap
from .fullcg_data import open_stream, site_blocks
from .profile_data import ARMS, initial_features, restore_future, read_json, write_json, source_preserved
from .profile_gru import make_block, save_pt
from .transformer import build_model
from .transformer_train import assert_sources, setup_runtime, update


def preflight(cfg, suite):
    suite = Path(suite)
    assert_sources(cfg, suite)
    if list(suite.glob('transformer_*/last.pt')):
        raise ValueError('Preflight must not modify an already-started training suite')
    capture = io.StringIO()
    tests = unittest.TestSuite()
    for pattern in ['test_transformer.py', 'test_transformer_stream.py', 'test_profile_features.py', 'test_fullcg.py']:
        tests.addTests(unittest.defaultTestLoader.discover(str(Path(cfg['project']) / 'tests'), pattern=pattern))
    result = unittest.TextTestRunner(stream=capture, verbosity=2).run(tests)
    (suite / 'unit_checks.txt').write_text(capture.getvalue(), encoding='utf-8')
    if not result.wasSuccessful():
        raise RuntimeError('Preflight unit checks failed; see unit_checks.txt')
    setup_runtime(cfg, 701)
    with np.load(suite / 'normalization.npz', allow_pickle=False) as f:
        stats = dict(f)
    train = open_stream(cfg, cfg['cache'], 'train')
    validation = open_stream(cfg, cfg['cache'], 'val')
    held = open_stream(cfg, cfg['cache'], 'holdout')
    sets = [np.asarray(d['ids']) for d in [train, validation, held]]
    if [len(x) for x in sets] != [52814, 338, 1000] or len(np.unique(np.concatenate(sets))) != 54152:
        raise ValueError('Split size or disjointness check failed')
    # Check coverage of the actual row scheduler without reading a full epoch.
    scheduled = list(site_blocks(52814, cfg['training_site_block'], cfg['seed'], 1))
    scheduled_ids = np.concatenate(scheduled)
    np.testing.assert_array_equal(np.sort(scheduled_ids), np.arange(52814))
    batch_sizes = [min(cfg['batch_size'], n * 15 - j)
                   for n in map(len, scheduled) for j in range(0, n * 15, cfg['batch_size'])]
    expected_tail = (len(scheduled[-1]) * 15 - 1) % cfg['batch_size'] + 1
    if sum(batch_sizes) != 792210 or batch_sizes[-1] != expected_tail:
        raise ValueError('Full-epoch coverage/tail differs from the declared schedule')

    # Changing supervision after the initial year must not alter any model input.
    changed = dict(train)
    changed['ids'] = np.array(train['ids'][:2])
    changed['y'] = np.array(train['y'][:2])
    changed['y'][:, :, 1:] += 123.
    a = make_block(train, np.arange(2), stats, 0, 40, device='cpu')
    b = make_block(changed, np.arange(2), stats, 0, 40, device='cpu')
    for key in ['climate', 'control', 'profile', 'base', 'age']:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    if torch.equal(a['truth'], b['truth']):
        raise ValueError('Supervision perturbation was ineffective')
    del a, b, changed

    if cfg.get('cpu_prefetch', False):
        from .transformer_stream import cpu_block, to_cuda
        reference = make_block(train, np.arange(3), stats, 0, 40)
        staged = to_cuda(cpu_block(train, np.arange(3), stats, 40, cfg.get('pin_memory', True)), True)
        for key in reference:
            torch.testing.assert_close(reference[key], staged[key], rtol=0, atol=0)
        del reference, staged

    base = build_model(cfg).cuda()
    torch.nn.init.normal_(base.head[-1].weight, std=.01)
    models = {'control': base, 'profile': copy.deepcopy(base)}
    for x, y in zip(models['control'].parameters(), models['profile'].parameters()):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    optimizers = {a: torch.optim.AdamW(m.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
                  for a, m in models.items()}
    block = make_block(train, np.arange(max(18, math.ceil(cfg['batch_size'] / 15))), stats, 0, 40)
    torch.cuda.reset_peak_memory_stats()
    for n in [cfg['batch_size'], expected_tail, cfg['batch_size']]:
        rows = torch.arange(n, device='cuda')
        for arm in ARMS:
            update(models[arm], optimizers[arm], (block['climate'][rows // 15], block[arm][rows],
                   block['base'][rows], block['age'][rows]), block['truth'][rows], cfg)

    # Save/reload optimizer and RNG, then compare an actual subsequent update.
    check_dir = suite / 'preflight_checks'
    check_dir.mkdir(exist_ok=True)
    save_pt(check_dir / 'resume_check.pt', {'model': models['profile'].state_dict(),
        'optimizer': optimizers['profile'].state_dict(), 'cpu_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state()})
    checkpoint = torch.load(check_dir / 'resume_check.pt', map_location='cpu', weights_only=True)
    resumed = build_model(cfg).cuda()
    resumed.load_state_dict(checkpoint['model'])
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    resumed_optimizer.load_state_dict(checkpoint['optimizer'])
    rows = torch.arange(cfg['batch_size'], device='cuda')
    inputs = (block['climate'][rows // 15], block['profile'][rows], block['base'][rows], block['age'][rows])
    p, loss, _ = update(models['profile'], optimizers['profile'], inputs, block['truth'][rows], cfg)
    torch.set_rng_state(checkpoint['cpu_rng'].cpu()); torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu())
    q, other_loss, _ = update(resumed, resumed_optimizer, inputs, block['truth'][rows], cfg)
    torch.testing.assert_close(p, q, atol=0, rtol=0)
    torch.testing.assert_close(loss, other_loss, atol=0, rtol=0)
    for x, y in zip(models['profile'].parameters(), resumed.parameters()):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
        for key, value in optimizers['profile'].state[x].items():
            torch.testing.assert_close(value, resumed_optimizer.state[y][key], atol=0, rtol=0)
    del resumed, resumed_optimizer, checkpoint, inputs, p, q, loss, other_loss
    gc.collect(); torch.cuda.empty_cache()

    seconds = []
    for _ in range(5):
        torch.cuda.synchronize(); tick = time.perf_counter()
        for arm in ARMS:
            update(models[arm], optimizers[arm], (block['climate'][rows // 15], block[arm][rows],
                   block['base'][rows], block['age'][rows]), block['truth'][rows], cfg)
        torch.cuda.synchronize(); seconds.append(time.perf_counter() - tick)
    io_seconds = []
    for positions in [scheduled[0], scheduled[1]]:
        torch.cuda.synchronize(); tick = time.perf_counter()
        temporary = make_block(train, positions, stats, 0, 40)
        torch.cuda.synchronize(); io_seconds.append(time.perf_counter() - tick)
        del temporary

    with np.load(suite / 'early20_normalization.npz', allow_pickle=False) as f:
        early_stats = dict(f)
    short = make_block(train, np.arange(2), early_stats, 0, 20)
    r = torch.arange(30, device='cuda')
    for arm in ARMS:
        update(models[arm], optimizers[arm], (short['climate'][r // 15], short[arm][r],
               short['base'][r], short['age'][r]), short['truth'][r], cfg)
    del short

    val_block = make_block(validation, np.arange(32), stats, 0, 40)
    for model in models.values():
        model.eval()
    torch.cuda.synchronize(); tick = time.perf_counter()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for offset in range(0, 480, cfg['validation_batch_size']):
            r = torch.arange(offset, min(offset + cfg['validation_batch_size'], 480), device='cuda')
            for arm in ARMS:
                pred = models[arm](val_block['climate'][r // 15], val_block[arm][r],
                                   val_block['base'][r], val_block['age'][r])
                if not torch.isfinite(pred).all():
                    raise ValueError('Nonfinite validation output')
    torch.cuda.synchronize(); val_seconds = time.perf_counter() - tick

    future_checked = 0
    for scenario in SCENARIOS:
        path = Path(cfg['test_dir']) / ('test_' + scenario + '.npz')
        x, y = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        climate = np.array(x[[0, 3085, 6170]], dtype='float32')
        climate = (climate - stats['x_mean']) / (stats['x_std'] + 1e-10)
        initial = restore_future(y[[0, 3085, 6170]])
        for arm in ARMS:
            context, anchor = initial_features(initial, stats, arm)
            inputs = [torch.as_tensor(z, device='cuda') for z in
                      [climate, context, anchor, np.tile(AGES, 3).astype('float32')]]
            r = torch.arange(45, device='cuda')
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = models[arm](inputs[0][r // 15], *inputs[1:])
            if pred.shape != (45, 40, 2) or not torch.isfinite(pred).all():
                raise ValueError('Future initial-state/forcing inference failed')
        future_checked += 45
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    compute = float(np.median(seconds)) * len(batch_sizes)
    loading = float(np.mean(io_seconds)) * len(scheduled)
    validation_seconds = val_seconds * 338 / 32
    base_epoch_seconds = compute + loading + validation_seconds
    interval = [base_epoch_seconds * 1.15 / 60, base_epoch_seconds * 1.90 / 60]
    record = {'checked_at': now(), 'passed': True, 'scientific_training': False,
        'full_training_started': False, 'source_lock_sha256': sha256(suite / 'source_lock.json'),
        'config_sha256': sha256(suite / 'config.json'),
        'unit_tests_passed': result.testsRun, 'parameters_per_arm': sum(p.numel() for p in base.parameters()),
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'dtype': 'BF16 autocast, FP32 weights/loss/optimizer',
        'real_batches_checked': [cfg['batch_size'], expected_tail, cfg['batch_size']], 'optimizer_resume_next_update_exact': True,
        'prefetch_inputs_match_original_exactly': cfg.get('cpu_prefetch', False),
        'future_labels_do_not_change_inputs': True, 'site_splits_disjoint': True,
        'all_52814_sites_scheduled_once': True, 'trajectories_per_epoch': sum(batch_sizes),
        'paired_batches_per_epoch': len(batch_sizes), 'years_checked': [20, 40],
        'future_rows_spot_checked_each_arm': future_checked,
        'peak_torch_allocated_MiB': peak_allocated, 'peak_torch_reserved_MiB': peak_reserved,
        'paired_update_seconds': seconds, 'block_read_transfer_seconds': io_seconds,
        'estimated_paired_epoch_minutes_range': interval,
        'estimated_60_epoch_training_hours_range': [x for x in interval],
        'estimate_note': '60 epochs * minutes per epoch / 60 gives the same numeric hours; excludes final full inference and reports. Limited warm-batch measurements plus 15-90 percent margin; first real epoch must recalibrate. Early stopping epoch is unknown.',
        'preflight_models_discarded_before_training': True,
        'source_preservation': source_preserved(cfg, suite), 'uploaded_by_agent': False}
    write_json(suite / 'preflight.json', record)
    write_json(Path(cfg['output']) / '运行检查.json', record)
    write_json(Path(cfg['output']) / '任务状态.json', {'updated_at': now(), 'stage': 'ready_before_full_training',
        'full_training_started': False, 'suite': str(suite), 'preflight_passed': True,
        'parameters_per_arm': record['parameters_per_arm'], 'awaiting_user_notice': True})
    del models, optimizers, base, block, val_block, inputs, pred
    gc.collect(); torch.cuda.empty_cache()
    return record
