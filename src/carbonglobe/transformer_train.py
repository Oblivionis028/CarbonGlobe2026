"""Full-site paired V3 training. Preparation/preflight never call run_pair."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch

from .core import AGES, now, sha256
from .fullcg_data import open_stream, site_blocks
from .profile_data import ARMS, prepare as prepare_profile, read_json, write_json, source_preserved, status
from .profile_gru import make_block, evaluate, future_predict, save_pt
from .transformer import build_model
from .transformer_stream import training_blocks
from .v2 import matched_loss


def prepare(cfg, suite):
    suite = Path(suite)
    if (suite / 'v3_prepared.json').exists():
        if read_json(suite / 'config.json') != cfg:
            raise ValueError('Prepared configuration changed; use a new suite')
        assert_sources(cfg, suite)
        return read_json(suite / 'v3_prepared.json')
    prepare_profile(cfg, suite)
    project = Path(cfg['project'])
    sources = [*sorted((project / 'src/carbonglobe').glob('*.py')),
               project / 'scripts/run_transformer.py', project / 'scripts/supervise_transformer.py',
               project / 'configs/v3_transformer.json',
               project / 'tests/test_transformer.py', project / 'tests/test_transformer_stream.py',
               *sorted((project / 'scripts/resilient_v2').glob('*.py'))]
    lock = {}
    for source in sources:
        rel = source.relative_to(project)
        dest = suite / 'source_snapshot' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        lock[rel.as_posix()] = sha256(source)
    write_json(suite / 'source_lock.json', lock)
    best = Path(cfg['best_archive'])
    manifest = read_json(best / 'manifest.json')
    for rel, expected in manifest['files'].items():
        if sha256(best / rel) != expected:
            raise ValueError('Current-best archive changed: ' + rel)
    record = {'prepared_at': now(), 'full_training_started': False,
              'train_sites': 52814, 'validation_sites': 338, 'historical_check_sites': 1000,
              'trajectories_per_epoch': 792210, 'context': '30 known initial values versus 30 zeros',
              'architecture': '1 monthly attention block, 2 causal annual attention blocks, initial-state anchor',
              'current_best_public_mse': .088, 'best_archive_manifest_sha256': sha256(best / 'manifest.json'),
              'first_run': 'one full-site matched pair, seed 20261026, at most 60 epochs',
              'repeats_and_early20': 'separate explicit jobs after first full result',
              'input_and_loss': 'same raw inputs, train-only statistics, target scaling, loss and output floor as profile GRU',
              'architecture_comparison': 'whole encoder and batch size differ from frozen GRU; compare complete recipes, not an architecture-only causal effect',
              'test_transform_officially_confirmed': False,
              'uploaded_by_agent': False}
    write_json(suite / 'v3_prepared.json', record)
    write_json(Path(cfg['output']) / '任务定位.json', {'suite': str(suite), 'config': str(suite / 'config.json')})
    write_json(Path(cfg['output']) / '任务状态.json', record)
    return record


def assert_sources(cfg, suite):
    project, suite = Path(cfg['project']), Path(suite)
    for rel, expected in read_json(suite / 'source_lock.json').items():
        if sha256(project / rel) != expected or sha256(suite / 'source_snapshot' / rel) != expected:
            raise ValueError('Source changed after preparation; use a new suite: ' + rel)


def setup_runtime(cfg, seed):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU training')
    if cfg['device'] != 'cuda' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This experiment requires the checked CUDA/BF16 setup')
    torch.set_num_threads(cfg['torch_threads'])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def update(model, optimizer, inputs, truth, cfg):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['amp_bfloat16']):
        prediction = model(*inputs)
        loss = matched_loss(prediction, truth, cfg['endpoint_loss_weight'])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
        raise ValueError('Nonfinite Transformer loss or gradient')
    optimizer.step()
    return prediction.detach(), loss.detach(), norm.detach()


def run_pair(cfg, suite, seed=None, window='history40'):
    suite = Path(suite)
    assert_sources(cfg, suite)
    preflight = read_json(suite / 'preflight.json')
    if cfg != read_json(suite / 'config.json'):
        raise ValueError('Use the prepared suite configuration for training')
    if (not preflight['passed'] or preflight['source_lock_sha256'] != sha256(suite / 'source_lock.json')
            or preflight['config_sha256'] != sha256(suite / 'config.json')):
        raise ValueError('Matching preflight has not passed')
    if window not in {'history40', 'early20'}:
        raise ValueError('Invalid training window')
    seed = cfg['seed'] if seed is None else seed
    if seed not in [cfg['seed'], *cfg['repeat_seeds']]:
        raise ValueError('Seed not declared in experiment configuration')
    setup_runtime(cfg, seed)
    name = f'transformer_{window}_seed{seed}'
    root = suite / name
    root.mkdir(exist_ok=True)
    if (root / 'metrics.json').exists():
        if window == 'history40':
            from .transformer_report import report
            report(cfg, suite)
        return read_json(root / 'metrics.json')
    started = time.perf_counter()
    years = 40 if window == 'history40' else 20
    stats_path = suite / ('normalization.npz' if years == 40 else 'early20_normalization.npz')
    with np.load(stats_path, allow_pickle=False) as f:
        stats = dict(f)
    original = build_model(cfg).cuda()
    models = {'control': original, 'profile': copy.deepcopy(original)}
    optimizers = {a: torch.optim.AdamW(m.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
                  for a, m in models.items()}
    identity = {'config_sha256': sha256(suite / 'config.json'), 'seed': seed, 'window': window,
                'source_lock_sha256': sha256(suite / 'source_lock.json'), 'normalization_sha256': sha256(stats_path)}
    history, best, stale = [], {}, {a: 0 for a in ARMS}
    first_epoch, first_block, first_offset, seen = 1, 0, 0, 0
    sums = {a: 0. for a in ARMS}
    if (root / 'last.pt').exists():
        # Keep non-capturable AdamW step counters on CPU; load_state_dict moves
        # moment tensors to each CUDA parameter's device automatically.
        old = torch.load(root / 'last.pt', map_location='cpu', weights_only=True)
        if old['identity'] != identity:
            raise ValueError('Resume checkpoint identity differs')
        for arm in ARMS:
            models[arm].load_state_dict(old['models'][arm])
            optimizers[arm].load_state_dict(old['optimizers'][arm])
        history, best, stale = old['history'], old['best'], old['stale']
        first_epoch, first_block, first_offset, seen = [old[k] for k in ['epoch', 'block', 'offset', 'seen']]
        sums = old['sums']
        torch.set_rng_state(old['torch_rng'].cpu())
        torch.cuda.set_rng_state(old['cuda_rng'].cpu())
        del old
    train, val = [open_stream(cfg, cfg['cache'], s) for s in ['train', 'val']]
    if len(train['ids']) != 52814 or len(val['ids']) != 338:
        raise ValueError('Training/validation site counts changed')
    write_json(root / 'protocol.json', {
        'created_at': now(), **identity, 'train_sites': 52814, 'trajectories_per_epoch': 792210,
        'parameters_per_arm': sum(p.numel() for p in original.parameters()), 'years': years,
        'paired_initial_weights_equal': True, 'same_minibatch_order': True,
        'worker_pid': os.getpid(), 'batch_size': cfg['batch_size'],
        'cpu_prefetch': cfg.get('cpu_prefetch', False), 'training_site_block': cfg['training_site_block'],
        'selection': '338-site endpoint MSE with final negative predictions floored at zero',
        'loss': '0.5 endpoint MSE + 0.5 all-year MSE, raw signed outputs during training',
        'automatic_repeats': False, 'future_labels_as_input': False})
    write_json(Path(cfg['output']) / '任务状态.json', {'updated_at': now(), 'full_training_started': True,
               'name': name, 'stage': 'running', 'suite': str(suite), 'worker_pid': os.getpid()})
    torch.cuda.reset_peak_memory_stats()

    def checkpoint(epoch, block, offset, count, accum):
        save_pt(root / 'last.pt', {'identity': identity,
            'models': {a: m.state_dict() for a, m in models.items()},
            'optimizers': {a: o.state_dict() for a, o in optimizers.items()},
            'history': history, 'best': best, 'stale': stale,
            'epoch': epoch, 'block': block, 'offset': offset, 'seen': count, 'sums': accum,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})

    try:
        for epoch in range(first_epoch, cfg['epochs'] + 1):
            if all(stale[a] >= cfg['patience'] for a in ARMS):
                break
            tick = save_at = report_at = time.perf_counter()
            resume = epoch == first_epoch and (first_block > 0 or first_offset > 0)
            if not resume:
                seen = 0; sums = {a: 0. for a in ARMS}
            initial_seen = seen
            accum = {a: torch.tensor(sums[a], dtype=torch.float64, device='cuda') for a in ARMS}
            for m in models.values():
                m.train()
            for bi, positions, block in training_blocks(train, stats, cfg, seed, epoch, years,
                                                        first_block if resume else 0):
                order = np.random.default_rng(np.random.SeedSequence([seed, epoch, bi])).permutation(len(positions) * 15)
                begin = first_offset if resume and bi == first_block else 0
                for offset in range(begin, len(order), cfg['batch_size']):
                    rows = torch.as_tensor(order[offset:offset + cfg['batch_size']], device='cuda')
                    climate = block['climate'][rows // 15]
                    for arm in ARMS:
                        p, loss, norm = update(models[arm], optimizers[arm],
                            (climate, block[arm][rows], block['base'][rows], block['age'][rows]), block['truth'][rows], cfg)
                        accum[arm].add_(loss.double() * len(rows))
                    seen += len(rows)
                    clock = time.perf_counter()
                    if clock - report_at >= 25:
                        status(suite, name, 'training', epoch=epoch, seen=seen, total=792210, best=best,
                               estimated_epoch_training_seconds=(clock - tick) * 792210 / max(1, seen - initial_seen))
                        report_at = clock
                    if clock - save_at >= cfg['checkpoint_interval_seconds']:
                        nb, no = bi, offset + len(rows)
                        if no >= len(order):
                            nb, no = bi + 1, 0
                        checkpoint(epoch, nb, no, seen, {a: float(v.item()) for a, v in accum.items()})
                        save_at = time.perf_counter()
                del block, rows, climate, p, loss, norm
            if seen != 792210:
                raise ValueError('A training epoch did not cover all site-age trajectories')
            record = {'epoch': epoch, 'training_loss': {a: float(v.item()) / seen for a, v in accum.items()}}
            for arm, model in models.items():
                prediction, scores = evaluate(model, arm, val, stats, cfg, 0, years)
                score = scores['endpoint']['nonnegative']['score']
                record[arm] = scores
                if arm not in best or score < best[arm]['score'] - cfg['min_delta']:
                    best[arm] = {'score': score, 'epoch': epoch}; stale[arm] = 0
                    save_pt(root / ('best_' + arm + '.pt'), {'state_dict': model.state_dict(), 'arm': arm,
                            'seed': seed, 'years': years, 'identity': identity})
                    np.save(root / (arm + '_validation_trajectory.npy'), prediction, allow_pickle=False)
                else:
                    stale[arm] += 1
                for group in optimizers[arm].param_groups:
                    group['lr'] *= cfg['lr_decay']
            record['seconds'] = time.perf_counter() - tick
            history.append(record)
            write_json(root / 'history.json', history)
            checkpoint(epoch + 1, 0, 0, 0, {a: 0. for a in ARMS})
            status(suite, name, 'epoch_complete', epoch=epoch, seconds=record['seconds'], best=best,
                   validation={a: record[a]['endpoint']['nonnegative']['score'] for a in ARMS})
        held = open_stream(cfg, cfg['cache'], 'holdout')
        results = {}
        for arm, model in models.items():
            saved = torch.load(root / ('best_' + arm + '.pt'), map_location='cuda', weights_only=True)
            model.load_state_dict(saved['state_dict'])
            vp, vs = evaluate(model, arm, val, stats, cfg, 0, years)
            np.testing.assert_allclose(vp, np.load(root / (arm + '_validation_trajectory.npy'), mmap_mode='r'), rtol=1e-5, atol=1e-6)
            hp, hs = evaluate(model, arm, held, stats, cfg, 0, years)
            np.save(root / (arm + '_historical_check_trajectory.npy'), hp, allow_pickle=False)
            item = {'validation': vs, 'historical_check': hs, 'best_epoch': best[arm]['epoch'],
                    'model_sha256': sha256(root / ('best_' + arm + '.pt')), 'reload_verified': True}
            if years == 20:
                for split, data in [('validation', val), ('historical_check', held)]:
                    p, score = evaluate(model, arm, data, stats, cfg, 20, 20)
                    np.save(root / (arm + '_late_' + split + '_trajectory.npy'), p, allow_pickle=False)
                    item['late_' + split] = score
            results[arm] = item
        if years == 40:
            future = future_predict(models, stats, cfg, root, suite, name)
            for arm in ARMS:
                results[arm]['future'] = future[arm]
        result = {'finished_at': now(), 'window': window, 'seed': seed, 'epochs_run': len(history),
                  'results': results, 'seconds_this_attempt': time.perf_counter() - started,
                  'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
                  'source_preservation': source_preserved(cfg, suite), 'uploaded': False}
        write_json(root / 'metrics.json', result)
        status(suite, name, 'complete', epochs_run=len(history), best=best)
        if years == 40:
            from .transformer_report import report
            report(cfg, suite)
        write_json(Path(cfg['output']) / '任务状态.json', {'updated_at': now(), 'full_training_started': True,
                   'name': name, 'stage': 'complete', 'suite': str(suite), 'automatic_repeats': False})
        return result
    except Exception:
        error = traceback.format_exc()
        (root / 'error.txt').write_text(error, encoding='utf-8')
        status(suite, name, 'failed', error=error[-1800:])
        write_json(Path(cfg['output']) / '任务状态.json', {'updated_at': now(), 'name': name,
                   'stage': 'failed', 'full_training_started': True, 'error': error[-1800:]})
        raise
