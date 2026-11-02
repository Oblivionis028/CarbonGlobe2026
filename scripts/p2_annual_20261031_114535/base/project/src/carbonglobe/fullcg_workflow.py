"""Expanded historical V1/V2 experiments. Frozen submissions are never edited."""
from __future__ import annotations
import copy
import ctypes
import gc
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import torch
from .core import AGES, PROJECT, SCALE, SCENARIOS, log, metric, now, read_json, sha256, source_fingerprint, write_json
from .data import climate_summary, combine_features, zip_memmap
from .fullcg_data import normalized_block, open_stream, site_blocks
from .v1_data import load_stats
from .v2 import TemporalGRU, matched_loss
from .v2_workflow import atomic_save, evaluate_external


def snapshot(run, config):
    paths = [*sorted((PROJECT / 'src/carbonglobe').glob('*.py')),
             *sorted((PROJECT / 'scripts').glob('*fullcg*.py')),
             PROJECT / 'configs/v1_cg_expanded.json', PROJECT / 'configs/v2_cg_expanded.json',
             PROJECT / 'pyproject.toml', PROJECT / 'uv.lock']
    hashes = {}
    for path in paths:
        relative = path.relative_to(PROJECT)
        target = run / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(path)
    write_json(run / 'source_sha256.json', hashes)
    write_json(run / 'config.json', config)


def status(run, output, stage, **fields):
    config = read_json(Path(run) / 'config.json')
    family = config['family']
    value = {'updated_at': now(), 'run': str(run), 'pid': os.getpid(), 'status': stage,
             'train_sites': 52814, 'validation_sites': 338, 'historical_check_sites': 1000,
             'training_trajectories': 792210, **fields}
    write_json(Path(run) / 'progress.json', value)
    write_json(Path(output) / (family + '_CG扩展训练进度.json'), value)
    labels = {'preparing': '准备数据', 'queued': '等待前一项完成', 'training': '训练中',
              'final_evaluation': '最终检查', 'complete': '已完成', 'failed': '运行异常'}
    lines = [f'# {family} CG扩展训练进度', '', f'更新时间：{value["updated_at"]}。', '',
             f'状态：{labels.get(stage, stage)}。训练52,814个站点、792,210条轨迹；保留338个验证站点和1,000个历史检查站点。', '',
             '这是扩大历史训练覆盖面的新实验。此前3,035站点模型保留作对照。历史检查集已经在前期报告中查看过，不属于全新的盲测集。', '']
    if 'epoch' in fields:
        lines += [f'当前第{fields["epoch"]}轮；本轮已训练{fields.get("seen", 0):,}/792,210条轨迹。', '']
    if 'target' in fields:
        lines += [f'当前目标：{fields["target"]}；已训练{fields.get("iteration", 0)}轮。', '']
    if fields.get('best'):
        for mode, item in fields['best'].items():
            lines += [f'{mode}：最佳验证MSE {item["score"]:.8f}，第{item["epoch"]}轮。', '']
    if fields.get('estimated_epoch_seconds'):
        lines += [f'依据当前速度估计，每轮约{fields["estimated_epoch_seconds"] / 60:.1f}分钟；早停时间尚未确定。', '']
    if fields.get('error'):
        lines += ['异常：' + fields['error'], '']
    lines += [f'运行目录：`{run}`。', '', '本地成绩不能代替未来排行榜成绩。测试初始状态仍按原值使用。', '']
    (Path(output) / (family + '_CG扩展训练进度.md')).write_text('\n'.join(lines), encoding='utf-8')


def protocol(config, cache):
    metadata = read_json(Path(cache) / 'metadata.json')
    return {'created_at': now(), 'cache': str(cache), 'cache_identity_hash': metadata['identity_hash'],
            'data_scope': 'all 54,152 CG historical sites partitioned as 52,814 train + 338 validation + 1,000 historical check',
            'training_sites': 52814, 'validation_sites': 338, 'historical_check_sites': 1000,
            'trajectories': 792210, 'annual_transitions': 31688400,
            'normalization_fit': metadata['normalization_fit'],
            'historical_check_previously_inspected': True,
            'test_initial_state_policy': 'as_provided', 'future_initial_state_semantics_confirmed': False,
            'competition_score': 'MSE of height/10.90645 and agb/3.39567',
            'negative_outputs': 'floor at zero for final evaluation; no intermediate feedback clamp',
            'old_models_and_original_data': 'read-only', 'uploaded': False}


def endpoint_scores(prediction, truth, n_sites):
    ages = np.tile(AGES, n_sites)
    return {'raw': metric(prediction, truth, ages),
            'nonnegative': metric(np.maximum(prediction, 0), truth, ages),
            'raw_negative_fraction': (prediction < 0).mean(0).tolist()}


def train_v1(config, cache, run, output):
    import lightgbm as lgb
    from .fullcg_lgb import MappedSequence
    started = time.perf_counter()
    np.random.seed(config['seed'])
    snapshot(run, config)
    details = protocol(config, cache)
    details.update({'model': 'same two independent LightGBM endpoint regressors as frozen V1.0.1',
                    'reading': 'read-only float32 mmap; LightGBM Sequence converts at most 4096 rows per range request',
                    'training': 'standard boosting on one global binned dataset; not separate models for individual data chunks',
                    'reference_release': 'V1.0.1_LightGBM_nonnegative_20261025'})
    write_json(run / 'protocol.json', details)
    params = dict(objective='regression_l2', metric='l2', learning_rate=.05, num_leaves=31,
                  min_data_in_leaf=30, max_bin=127, feature_fraction=.8, bagging_fraction=.9,
                  bagging_freq=1, lambda_l2=1., num_threads=config['cpu_threads'], verbosity=-1,
                  deterministic=True, force_col_wise=True, seed=config['seed'])
    train_y = np.load(cache / 'train_target.npy', mmap_mode='r')
    val_x = np.load(cache / 'val_features.npy', mmap_mode='r')
    val_y = np.load(cache / 'val_target.npy', mmap_mode='r')
    predictions = np.empty_like(val_y)
    iterations, histories, reads = {}, {}, {}
    for j, target in enumerate(['height', 'agb']):
        # The previous target's C++ binned dataset is released before the next is constructed.
        sequence = MappedSequence(cache / 'train_features.npy', config['lightgbm_read_rows'])
        training = lgb.Dataset(sequence, label=np.array(train_y[:, j]), params=params)
        validation = lgb.Dataset(val_x, label=np.array(val_y[:, j]), reference=training, params=params)
        evaluation = {}
        last_report = time.perf_counter()
        last_save = last_report

        def progress(env):
            nonlocal last_report, last_save
            iteration = env.iteration + 1
            score = float(env.evaluation_result_list[0][2])
            if time.perf_counter() - last_report >= 20 or iteration == 1:
                log(run, f'{target}: round {iteration}, validation MSE={score:.8f}')
                status(run, output, 'training', target=target, iteration=iteration, validation_mse=score)
                last_report = time.perf_counter()
            if time.perf_counter() - last_save >= config['checkpoint_interval_seconds']:
                temp = run / (target + '_last.txt.tmp')
                env.model.save_model(str(temp))
                temp.replace(run / (target + '_last.txt'))
                last_save = time.perf_counter()

        progress.order = 20
        status(run, output, 'preparing', target=target, iteration=0)
        log(run, f'Constructing {target} dataset through bounded Sequence reads: {len(sequence):,} rows')
        booster = lgb.train(params, training, num_boost_round=config['lightgbm_rounds'],
                            valid_sets=[validation], valid_names=['val'],
                            callbacks=[lgb.early_stopping(config['lightgbm_patience'], verbose=False),
                                       lgb.record_evaluation(evaluation), progress])
        booster.save_model(str(run / (target + '.txt')), num_iteration=booster.best_iteration)
        reloaded = lgb.Booster(model_file=str(run / (target + '.txt')))
        predictions[:, j] = reloaded.predict(val_x, num_threads=config['cpu_threads'])
        np.testing.assert_allclose(predictions[:, j], booster.predict(val_x, num_threads=config['cpu_threads']), rtol=2e-7, atol=1e-7)
        iterations[target] = booster.best_iteration
        histories[target] = evaluation
        reads[target] = sequence.largest_range
        write_json(run / 'history.json', histories)
        log(run, f'{target} complete: best round {booster.best_iteration}, largest dense read={sequence.largest_range} rows')
        sequence.close()
        del booster, reloaded, validation, training, sequence
        gc.collect()
    np.save(run / 'validation_pred.npy', predictions, allow_pickle=False)
    status(run, output, 'final_evaluation')
    hold_x = np.load(cache / 'holdout_features.npy', mmap_mode='r')
    hold_y = np.load(cache / 'holdout_target.npy', mmap_mode='r')
    models = [lgb.Booster(model_file=str(run / (name + '.txt'))) for name in ['height', 'agb']]
    hold_pred = np.stack([model.predict(hold_x, num_threads=config['cpu_threads']) for model in models], axis=1)
    np.save(run / 'historical_check_pred.npy', hold_pred, allow_pickle=False)
    future = {}
    for scenario in SCENARIOS:
        path = Path(config['test_dir']) / ('test_' + scenario + '.npz')
        x, y0 = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        ids = np.unique(np.linspace(0, len(x) - 1, 128, dtype=np.int64))
        values = []
        for start in range(0, len(ids), config['site_chunk']):
            chosen = ids[start:start + config['site_chunk']]
            features = combine_features(climate_summary(x[chosen]), np.array(y0[chosen]))
            values.append(np.stack([m.predict(features, num_threads=config['cpu_threads']) for m in models], 1))
        values = np.concatenate(values)
        future[scenario] = {'sites': len(ids), 'raw_negative_fraction': (values < 0).mean(0).tolist(),
                            'mean_after_projection': np.maximum(values, 0).mean(0).tolist(),
                            'is_distribution_check_not_error_estimate': True}
    result = {'finished_at': now(), 'validation': endpoint_scores(predictions, val_y, 338),
              'historical_check': endpoint_scores(hold_pred, hold_y, 1000),
              'future_sample': future, 'best_iterations': iterations,
              'largest_dense_range_rows': reads, 'seconds': time.perf_counter() - started,
              'model_sha256': {name + '.txt': sha256(run / (name + '.txt')) for name in ['height', 'agb']},
              'reload_verified': True, 'uploaded': False}
    write_json(run / 'metrics.json', result)
    write_json(Path(output) / 'V1_CG扩展训练结果.json', result)
    status(run, output, 'complete', results=result)
    log(run, f'Expanded V1 complete: validation nonnegative MSE={result["validation"]["nonnegative"]["score"]:.8f}')
    return result


def device_block(data, positions, stats, device):
    return {name: torch.as_tensor(value, device=device) for name, value in normalized_block(data, positions, stats).items()}


@torch.inference_mode()
def evaluate_stream(model, mode, data, stats, config):
    model.eval()
    n_sites = len(data['ids'])
    prediction = np.empty((n_sites * 15, 40, 2), dtype='float32')
    truth = np.empty_like(prediction)
    for start in range(0, n_sites, config['evaluation_site_block']):
        positions = np.arange(start, min(start + config['evaluation_site_block'], n_sites))
        block = device_block(data, positions, stats, config['device'])
        for offset in range(0, len(block['base']), config['validation_batch_size']):
            rows = torch.arange(offset, min(offset + config['validation_batch_size'], len(block['base'])), device=config['device'])
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['amp_bfloat16']):
                values = model(block['climate'][rows // 15], block['initial'][rows], block['base'][rows], block['age'][rows], mode)
            if not torch.isfinite(values).all():
                raise ValueError('Nonfinite streamed prediction')
            output_rows = slice(start * 15 + offset, start * 15 + offset + len(rows))
            prediction[output_rows] = values.float().cpu().numpy()
        truth[start * 15:(start + len(positions)) * 15] = block['truth'].cpu().numpy()
        del block
    curves = {str(year): endpoint_scores(prediction[:, year - 1], truth[:, year - 1], n_sites) for year in [1, 10, 20, 30, 40]}
    return prediction, {'endpoint': curves['40'], 'year_scores': curves}


def save_v2_last(run, models, optimizers, best, stale, history, epoch, block_index, offset, sums, seen, resume_identity):
    atomic_save(run / 'last.pt', {'models': {k: v.state_dict() for k, v in models.items()},
                'optimizers': {k: v.state_dict() for k, v in optimizers.items()},
                'best': best, 'stale': stale, 'history': history, 'epoch': epoch,
                'block_index': block_index, 'offset': offset, 'sums': sums, 'seen': seen,
                'resume_identity': resume_identity, 'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state()})


def train_v2(config, cache, run, output, resume=False):
    started = time.perf_counter()
    torch.set_num_threads(config['cpu_threads'])
    torch.manual_seed(config['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not resume:
        snapshot(run, config)
    stats = load_stats(cache)
    shutil.copy2(cache / 'stats.npz', run / 'normalization.npz')
    details = protocol(config, cache)
    resume_identity = {'cache_identity_hash': details['cache_identity_hash'],
                       'seed': config['seed'], 'training_site_block': config['training_site_block'],
                       'batch_size': config['batch_size']}
    if resume and read_json(run / 'protocol.json')['resume_identity'] != resume_identity:
        raise ValueError('Resume data or sample-order identity differs')
    details.update({'model': 'paired original V2 monthly/annual GRUs, same architecture and loss',
                    'reading': 'read-only mmap; one shuffled block of at most 512 sites on GPU',
                    'sample_order': 'shuffle all training sites per epoch; shuffle all 15 ages within each site block',
                    'same_initial_weights': True, 'same_minibatch_order_for_two_arms': True,
                    'loss': '0.5 endpoint MSE + 0.5 average MSE over 40 years',
                    'stop': 'both arms stale for 8 epochs, or maximum 60 epochs',
                    'resume_identity': resume_identity, 'device': torch.cuda.get_device_name(0)})
    write_json(run / 'protocol.json', details)
    data, validation = open_stream(config, cache, 'train'), open_stream(config, cache, 'val')
    base = TemporalGRU(config['monthly_hidden'], config['annual_hidden']).to(config['device'])
    models = {'direct': base, 'recursive': copy.deepcopy(base)}
    optimizers = {k: torch.optim.AdamW(m.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay']) for k, m in models.items()}
    history, best, stale = [], {}, {'direct': 0, 'recursive': 0}
    first_epoch, first_block, first_offset, seen = 1, 0, 0, 0
    sums = {'direct': 0., 'recursive': 0.}
    if resume:
        old = torch.load(run / 'last.pt', map_location=config['device'], weights_only=True)
        if old['resume_identity'] != resume_identity:
            raise ValueError('Checkpoint identity mismatch')
        for k in models:
            models[k].load_state_dict(old['models'][k]); optimizers[k].load_state_dict(old['optimizers'][k])
        history, best, stale = old['history'], old['best'], old['stale']
        first_epoch, first_block, first_offset, seen = old['epoch'], old['block_index'], old['offset'], old['seen']
        sums = old['sums']
        torch.set_rng_state(old['torch_rng_state'].cpu())
        torch.cuda.set_rng_state(old['cuda_rng_state'].cpu())
        if all(value >= config['patience'] for value in stale.values()):
            first_epoch = config['epochs'] + 1
    torch.cuda.reset_peak_memory_stats()
    log(run, f'Expanded V2: 52,814 training sites, 792,210 trajectories; {sum(p.numel() for p in base.parameters()):,} parameters per arm')
    count = len(data['ids']) * 15
    for epoch in range(first_epoch, config['epochs'] + 1):
        epoch_start = time.perf_counter()
        last_report = epoch_start
        last_save = epoch_start
        epoch_resume = epoch == first_epoch and (first_block > 0 or first_offset > 0)
        if not epoch_resume:
            sums, seen = {'direct': 0., 'recursive': 0.}, 0
        starting_seen = seen
        for model in models.values():
            model.train()
        for block_index, positions in enumerate(site_blocks(len(data['ids']), config['training_site_block'], config['seed'], epoch)):
            if epoch_resume and block_index < first_block:
                continue
            block = device_block(data, positions, stats, config['device'])
            order = np.random.default_rng(np.random.SeedSequence([config['seed'], epoch, block_index])).permutation(len(positions) * 15)
            begin = first_offset if epoch_resume and block_index == first_block else 0
            for offset in range(begin, len(order), config['batch_size']):
                rows = torch.as_tensor(order[offset:offset + config['batch_size']], device=config['device'])
                climate = block['climate'][rows // 15]
                for mode, model in models.items():
                    optimizers[mode].zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['amp_bfloat16']):
                        pred = model(climate, block['initial'][rows], block['base'][rows], block['age'][rows], mode)
                        loss = matched_loss(pred, block['truth'][rows], config['endpoint_loss_weight'])
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite expanded training loss')
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if not torch.isfinite(grad_norm):
                        raise ValueError('Nonfinite expanded gradient')
                    optimizers[mode].step()
                    sums[mode] += float(loss.detach()) * len(rows)
                seen += len(rows)
                if time.perf_counter() - last_report >= 25:
                    elapsed = time.perf_counter() - epoch_start
                    estimate = elapsed * count / max(seen - starting_seen, 1)
                    log(run, f'Epoch {epoch}: {seen:,}/{count:,}; direct loss={sums["direct"] / seen:.6f}; recursive loss={sums["recursive"] / seen:.6f}; estimated epoch {estimate / 60:.1f} minutes')
                    status(run, output, 'training', epoch=epoch, seen=seen, best=best, estimated_epoch_seconds=estimate)
                    last_report = time.perf_counter()
                if time.perf_counter() - last_save >= config['checkpoint_interval_seconds']:
                    next_offset = offset + len(rows)
                    next_block = block_index
                    if next_offset >= len(order):
                        next_block, next_offset = block_index + 1, 0
                    save_v2_last(run, models, optimizers, best, stale, history, epoch, next_block,
                                 next_offset, sums, seen, resume_identity)
                    last_save = time.perf_counter()
            del block, climate, rows, pred, loss
        if seen != count:
            raise ValueError(f'Not every trajectory was trained exactly once: {seen} vs {count}')
        row = {'epoch': epoch, 'training_loss': {k: v / count for k, v in sums.items()}}
        for mode, model in models.items():
            prediction, scores = evaluate_stream(model, mode, validation, stats, config)
            score = scores['endpoint']['nonnegative']['score']
            row[mode] = scores
            if mode not in best or score < best[mode]['score'] - config['min_delta']:
                best[mode] = {'score': score, 'epoch': epoch}
                stale[mode] = 0
                atomic_save(run / ('best_' + mode + '.pt'), {'state_dict': model.state_dict(), 'mode': mode,
                            'monthly_hidden': config['monthly_hidden'], 'annual_hidden': config['annual_hidden']})
                np.save(run / (mode + '_validation_trajectory.npy'), prediction, allow_pickle=False)
            else:
                stale[mode] += 1
            for group in optimizers[mode].param_groups:
                group['lr'] *= config['lr_decay']
        row['seconds'] = time.perf_counter() - epoch_start
        history.append(row)
        write_json(run / 'history.json', history)
        log(run, f'Epoch {epoch} complete ({row["seconds"] / 60:.1f} minutes): direct={row["direct"]["endpoint"]["nonnegative"]["score"]:.8f}, recursive={row["recursive"]["endpoint"]["nonnegative"]["score"]:.8f}')
        save_v2_last(run, models, optimizers, best, stale, history, epoch + 1, 0, 0,
                     {'direct': 0., 'recursive': 0.}, 0, resume_identity)
        status(run, output, 'training', epoch=epoch, seen=count, best=best)
        if all(value >= config['patience'] for value in stale.values()):
            log(run, 'Both arms reached the declared early stopping rule.')
            break
    status(run, output, 'final_evaluation', best=best)
    holdout = open_stream(config, cache, 'holdout')
    results = {}
    for mode, model in models.items():
        model.load_state_dict(torch.load(run / ('best_' + mode + '.pt'), map_location=config['device'], weights_only=True)['state_dict'])
        prediction, scores = evaluate_stream(model, mode, validation, stats, config)
        np.testing.assert_allclose(prediction, np.load(run / (mode + '_validation_trajectory.npy'), mmap_mode='r'), rtol=1e-5, atol=1e-6)
        held_prediction, held_scores = evaluate_stream(model, mode, holdout, stats, config)
        np.save(run / (mode + '_historical_check_endpoint.npy'), held_prediction[:, -1], allow_pickle=False)
        scores.update({'historical_check': held_scores, 'future_sample': evaluate_external(model, mode, config, stats),
                       'best_epoch': best[mode]['epoch'], 'reload_verified': True,
                       'model_sha256': sha256(run / ('best_' + mode + '.pt'))})
        results[mode] = scores
    result = {'finished_at': now(), 'results': results, 'epochs_run': len(history),
              'seconds_this_process': time.perf_counter() - started,
              'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
              'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20, 'uploaded': False}
    write_json(run / 'metrics.json', result)
    write_json(Path(output) / 'V2_CG扩展训练结果.json', result)
    status(run, output, 'complete', best=best, results=result)
    return result


def execute(config, cache, run, output, resume=False):
    run, output, cache = Path(run), Path(output), Path(cache)
    awake = False
    before, _ = source_fingerprint(config)
    try:
        if os.name == 'nt':
            awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if config['family'] == 'V1':
            result = train_v1(config, cache, run, output)
        else:
            result = train_v2(config, cache, run, output, resume)
        after, _ = source_fingerprint(config)
        if before != after:
            raise ValueError('Original source metadata changed')
        write_json(run / 'source_unchanged.json', {'before': before, 'after': after, 'unchanged': True})
        return result
    except Exception as error:
        (run / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        status(run, output, 'failed', error=str(error))
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
