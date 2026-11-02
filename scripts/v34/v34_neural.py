"""Full coverage, grouped-site training and exact mid-epoch checkpoint positions."""
from __future__ import annotations
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import torch
from v34_common import (sources, cpu_batch, cuda_batch, progress, save_torch, scalar_score,
    metric, AGES, SCALE, now, sha256, write_json, read_json, check_preservation)
from v34_models import build_model, loss_value


def setup(seed, cfg):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required, no silent CPU fallback')
    torch.set_num_threads(cfg['torch_threads']); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('high')


def step(model, optimizer, inputs, truth, kind):
    model.train(); optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p = model(**inputs); loss = loss_value(p, truth, kind)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not torch.isfinite(loss.detach()): raise ValueError('Nonfinite neural loss')
    optimizer.step()
    return float(loss.detach()), float(norm)


def batches(data, stats, order, cfg, offset=0):
    """Only one CPU block prefetched. Returned position is the next exact site offset."""
    block_size, batch_size = cfg['training_site_block'], cfg['batch_sites']
    blocks = [(first, order[first:min(first+block_size, len(order))]) for first in range(offset, len(order), block_size)]
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='v34_readonly_prefetch')
    try:
        if not blocks: return
        pending = pool.submit(cpu_batch, data, blocks[0][1], stats)
        for bi, (first, selected) in enumerate(blocks):
            host = pending.result()
            if bi+1 < len(blocks): pending = pool.submit(cpu_batch, data, blocks[bi+1][1], stats)
            for start in range(0, len(selected), batch_size):
                stop = min(start+batch_size, len(selected))
                subset = ({k: v[start:stop] for k, v in host[0].items()}, host[1][start:stop])
                yield first+stop, stop-start, cuda_batch(subset)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


@torch.inference_mode()
def evaluate(model, kind, cfg, suite, root, split, stats, save=False):
    data = sources(cfg, split); model.eval(); dims = 1 if kind == 'gru' else 2
    shape = (data['sites'], 15, 40, dims)
    if save:
        annual = np.lib.format.open_memmap(root/(split+'_annual.npy'), mode='w+', dtype='float32', shape=shape)
    else: annual = None
    endpoint = np.empty((data['sites']*15, dims), dtype='float32')
    annual_sq = np.zeros((40, dims), dtype='float64'); last = time.monotonic()
    for first in range(0, data['sites'], cfg['evaluation_batch_sites']):
        stop = min(first+cfg['evaluation_batch_sites'], data['sites'])
        inputs, truth = cuda_batch(cpu_batch(data, np.arange(first, stop), stats))
        with torch.autocast('cuda', dtype=torch.bfloat16): p = model(**inputs)
        value = p.float().cpu().numpy()
        if not np.isfinite(value).all(): raise ValueError('Nonfinite neural prediction: '+split)
        if annual is not None: annual[first:stop] = value
        endpoint[first*15:stop*15] = value[:, :, -1].reshape(-1, dims)
        if truth is not None:
            y = truth.float().cpu().numpy()
            if kind == 'gru': y = y[..., 1:2]
            annual_sq += ((np.maximum(value, 0.).astype('float64')-y)**2).sum((0, 1))
        if time.monotonic()-last >= 25:
            progress(suite, root.name, 'evaluation', split=split, sites=stop,
                     cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            last = time.monotonic()
    if annual is not None: annual.flush()
    score = None
    if data['y'] is not None:
        truth = (np.array(data['y'][:, :, -1, :2], dtype='float64')/SCALE).reshape(-1, 2)
        if kind == 'gru':
            score = scalar_score(endpoint[:, 0], truth[:, 1]); score['score'] = score['nonnegative_mse']
        else:
            score = metric(np.maximum(endpoint, 0.), truth, np.tile(AGES, data['sites']))
        score['annual_mse_by_year_target'] = (annual_sq/(data['sites']*15)).tolist()
    if save: np.save(root/(split+'_endpoint.npy'), endpoint, allow_pickle=False)
    return endpoint, score


def run(cfg, suite, kind, seed):
    suite = Path(suite); root = suite/'models'/(kind+'_'+str(seed)); root.mkdir(parents=True, exist_ok=True)
    if (root/'metrics.json').exists():
        saved = read_json(root/'metrics.json')
        if sha256(root/'best.pt') != saved['model_sha256']: raise ValueError('Completed network changed')
        return saved
    setup(seed, cfg); started = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    stats = dict(np.load(suite/'normalization.npz', allow_pickle=False))
    data = sources(cfg, 'train')
    model = build_model(kind, cfg).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], fused=True)
    identity = {'config_sha256': sha256(suite/'config.json'), 'source_sha256': sha256(suite/'source_sha256.json'),
                'stats_sha256': sha256(suite/'normalization.npz'), 'kind': kind, 'seed': seed}
    history = []; best = float('inf'); stale = 0; epoch = 1; offset = 0; loss_sum = 0.; active_seconds = 0.
    if (root/'last.pt').exists():
        old = torch.load(root/'last.pt', map_location='cuda', weights_only=True)
        if old['identity'] != identity: raise ValueError('Checkpoint experiment identity mismatch')
        model.load_state_dict(old['model']); optimizer.load_state_dict(old['optimizer'])
        epoch, offset, best, stale = old['epoch'], old['next_site_offset'], old['best'], old['stale']
        history, loss_sum, active_seconds = old['history'], old['loss_sum'], old['active_seconds']
        torch.set_rng_state(old['torch_rng'].cpu()); torch.cuda.set_rng_state(old['cuda_rng'].cpu())
        del old
    prior_seconds = active_seconds
    def checkpoint(next_epoch, next_offset):
        save_torch(root/'last.pt', {'identity': identity, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'epoch': next_epoch, 'next_site_offset': next_offset, 'history': history, 'best': best,
            'stale': stale, 'loss_sum': loss_sum, 'active_seconds': prior_seconds+time.monotonic()-started,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})
    write_json(root/'protocol.json', {'created_at': now(), 'identity': identity, 'kind': kind, 'seed': seed,
        'train_sites': 52814, 'ages': 15, 'trajectories_each_complete_epoch': 792210, 'years': 40,
        'parameters': sum(p.numel() for p in model.parameters()), 'batch_sites': cfg['batch_sites'],
        'climate_encoded_once_per_site': True, 'known_initial_context_dimensions': 65,
        'loss': '0.5 all40 annual normalized squared error + 0.5 endpoint40; GRU AGB only; attention both targets equal',
        'future_labels_input': False, 'source_test_inverse_officially_confirmed': False})
    checkpoint_epoch = epoch
    training_finished = False
    try:
        if stale < cfg['patience']:
            for epoch in range(epoch, cfg['epochs']+1):
                checkpoint_epoch = epoch
                tick = time.monotonic(); report_at = tick; save_at = tick
                order = np.random.default_rng(seed+epoch).permutation(52814)
                start_offset = offset
                for next_offset, count, (inputs, truth) in batches(data, stats, order, cfg, offset):
                    loss, norm = step(model, optimizer, inputs, truth, kind)
                    loss_sum += loss*count; offset = next_offset
                    if time.monotonic()-save_at >= cfg['checkpoint_seconds']:
                        checkpoint(epoch, offset); save_at = time.monotonic()
                    if time.monotonic()-report_at >= 25 or offset == count:
                        processed = offset-start_offset
                        elapsed = time.monotonic()-tick
                        progress(suite, root.name, 'training', epoch=epoch, sites_seen=offset,
                            trajectories_seen=offset*15, expected_trajectories=792210, total_epochs_limit=cfg['epochs'],
                            train_loss_mean=loss_sum/max(offset, 1), gradient_norm=norm,
                            estimated_training_epoch_seconds=elapsed*52814/max(processed, 1),
                            cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                        report_at = time.monotonic()
                if offset != 52814 or offset*15 != 792210: raise ValueError('Incomplete full epoch coverage')
                checkpoint(epoch, offset)
                _, validation = evaluate(model, kind, cfg, suite, root, 'val', stats)
                score = validation['score']
                improved = score < best-cfg['min_delta']
                if improved:
                    best, stale = score, 0
                    save_torch(root/'best.pt', {'identity': identity, 'model': model.state_dict(), 'epoch': epoch,
                                               'validation': validation, 'kind': kind, 'seed': seed})
                else: stale += 1
                record = {'epoch': epoch, 'train_sites': offset, 'train_trajectories': offset*15,
                    'train_loss': loss_sum/offset, 'validation': validation, 'best': best,
                    'improved': improved, 'stale': stale, 'epoch_wall_seconds': time.monotonic()-tick,
                    'learning_rate': optimizer.param_groups[0]['lr']}
                history.append(record); write_json(root/'history.json', history)
                for group in optimizer.param_groups: group['lr'] *= cfg['lr_decay']
                offset, loss_sum = 0, 0.
                checkpoint_epoch = epoch+1
                checkpoint(epoch+1, 0)
                progress(suite, root.name, 'epoch_complete', epoch=epoch, validation_score=score,
                    best=best, stale=stale, train_sites=52814, train_trajectories=792210,
                    epoch_wall_seconds=record['epoch_wall_seconds'],
                    cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                if stale >= cfg['patience']: break
        training_finished = True
        best_state = torch.load(root/'best.pt', map_location='cuda', weights_only=True)
        if best_state['identity'] != identity: raise ValueError('Best checkpoint identity mismatch')
        model.load_state_dict(best_state['model'])
        best_epoch = best_state['epoch']; del best_state
        scores = {}
        for split in ('val', 'holdout', 'future'):
            _, scores[split] = evaluate(model, kind, cfg, suite, root, split, stats, save=True)
        reloaded = build_model(kind, cfg).cuda()
        reloaded.load_state_dict(torch.load(root/'best.pt', map_location='cuda', weights_only=True)['model'])
        reloaded.eval(); model.eval()
        inputs, _ = cuda_batch(cpu_batch(data, np.arange(2), stats))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.testing.assert_close(model(**inputs), reloaded(**inputs), rtol=0., atol=0.)
        result = {'finished_at': now(), 'kind': kind, 'seed': seed, 'train_sites': 52814,
            'train_trajectories_each_epoch': 792210, 'epochs_completed': len(history), 'best_epoch': best_epoch,
            'best_validation': best, 'scores': scores, 'model_sha256': sha256(root/'best.pt'),
            'reload_exact': True, 'seconds': prior_seconds+time.monotonic()-started,
            'cuda_peak_GiB': torch.cuda.max_memory_allocated()/2**30,
            'source_preservation': check_preservation(cfg, suite)}
        write_json(root/'metrics.json', result)
        progress(suite, root.name, 'complete', best_epoch=best_epoch, scores={k:None if v is None else v['score'] for k,v in scores.items()},
                 seconds=result['seconds'])
        return result
    except BaseException:
        if not training_finished: checkpoint(checkpoint_epoch, offset)
        raise
