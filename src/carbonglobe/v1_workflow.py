from __future__ import annotations
import argparse
import csv
from pathlib import Path
import time
import numpy as np
import torch

from .core import AGES, SCALE, SCENARIOS, load_config, metric, new_run, log, now, read_json, sha256, write_json
from .data import prepare, load_split, climate_summary, combine_features, zip_memmap
from .submission import validate_file, review_forecast_distribution


def initialize(config):
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])


def train_lightgbm(config):
    import lightgbm as lgb
    initialize(config)
    run = new_run(config, 'v1_lightgbm')
    start = time.perf_counter()
    cache = prepare(config)
    train, val = load_split(cache, 'train'), load_split(cache, 'val')
    pred = np.empty_like(val['target'])
    gains, history, iterations, hashes = [], {}, {}, {}
    params = dict(objective='regression_l2', metric='l2', learning_rate=0.05,
                  num_leaves=31, min_data_in_leaf=30, max_bin=127,
                  feature_fraction=0.8, bagging_fraction=0.9, bagging_freq=1,
                  lambda_l2=1., num_threads=config['cpu_threads'], verbosity=-1,
                  deterministic=True, force_col_wise=True, seed=config['seed'])
    for j, name in enumerate(['height', 'agb']):
        evaluation = {}
        booster = lgb.train(params, lgb.Dataset(train['features'], label=train['target'][:, j]),
                            num_boost_round=config['lightgbm_rounds'],
                            valid_sets=[lgb.Dataset(val['features'], label=val['target'][:, j])],
                            valid_names=['val'], callbacks=[lgb.early_stopping(config['lightgbm_patience'], verbose=False),
                                                           lgb.record_evaluation(evaluation)])
        path = run / f'{name}.txt'
        booster.save_model(str(path), num_iteration=booster.best_iteration)
        reloaded = lgb.Booster(model_file=str(path))
        pred[:, j] = reloaded.predict(val['features'], num_threads=config['cpu_threads'])
        np.testing.assert_allclose(pred[:, j], booster.predict(val['features'], num_threads=config['cpu_threads']), rtol=2e-7, atol=1e-7)
        gains.append(reloaded.feature_importance(importance_type='gain'))
        history[name] = evaluation
        iterations[name] = booster.best_iteration
        hashes[path.name] = sha256(path)
        log(run, f'{name}: best round {booster.best_iteration}, validation MSE {np.mean((pred[:, j]-val["target"][:, j])**2):.8f}')
    np.save(run / 'validation_pred.npy', pred, allow_pickle=False)
    score = metric(pred, val['target'], val['age'])
    baseline = metric(val['base'], val['target'])
    write_json(run / 'model.json', {'kind': 'v1_lightgbm', 'cache': str(cache), 'scale': SCALE.tolist(),
                                   'model_hashes': hashes, 'best_iterations': iterations,
                                   'source': 'two independent endpoint regressors; original V0.1 416 features'})
    gain = np.stack(gains)
    groups = {'environment_mean': [0, 136], 'environment_trend': [136, 272],
              'environment_seasonality': [272, 408], 'initial_ecosystem': [408, 415], 'age': [415, 416]}
    explanation = {'interpretation': 'Training gain describes model use, not biological causation.',
                   'group_gain_fraction': {k: (gain[:, a:b].sum(1) / np.maximum(gain.sum(1), 1e-20)).tolist() for k, (a, b) in groups.items()},
                   'top_features': {n: [{'index': int(k), 'gain': float(gain[j, k])} for k in np.argsort(gain[j])[-20:][::-1]]
                                    for j, n in enumerate(['height', 'agb'])}}
    write_json(run / 'explanation.json', explanation)
    write_json(run / 'history.json', history)
    result = {'validation': score, 'persistence': baseline, 'full_official_split': True,
              'improvement_vs_persistence': baseline['score'] - score['score'],
              'seconds': time.perf_counter() - start, 'best_iterations': iterations, 'model_hashes': hashes}
    write_json(run / 'metrics.json', result)
    log(run, f'V1 LightGBM complete: endpoint score={score["score"]:.9f}, seconds={result["seconds"]:.1f}; RUN={run}')
    return run


@torch.inference_mode()
def rollout(model, climate, initial, stats, config, height_rule=True, checkpoints=None):
    from .v1_deeped import age_features, apply_height_rule
    device = torch.device(config['device'])
    model.eval()
    sites = len(initial)
    n = sites * 15
    output = np.empty((sites, 15, 40, 7), dtype=np.float32)
    # Every sample starts at y0; no future observed ecological states are read.
    xm = torch.as_tensor(stats['x_mean'], device=device)
    xs = torch.as_tensor(stats['x_std'], device=device)
    ym = torch.as_tensor(stats['y_mean'], device=device)
    ys = torch.as_tensor(stats['y_std'], device=device)
    batch = int(config.get('deeped_rollout_batch', 512))
    for start in range(0, n, batch):
        rows = np.arange(start, min(start + batch, n))
        s, a = rows // 15, rows % 15
        drivers = torch.as_tensor(np.array(climate[s], dtype=np.float32), device=device)
        drivers = (drivers - xm) / (xs + 1e-10)
        current = torch.as_tensor(np.array(initial[s, a], dtype=np.float32), device=device)
        for year in range(40):
            age = torch.as_tensor(age_features(a, year, stats), device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['deeped_amp'] and device.type == 'cuda'):
                state = (current - ym) / (ys + 1e-10)
                next_normalized = model(drivers[:, year], state, age)
            next_raw = next_normalized.float() * (ys + 1e-10) + ym
            next_raw = apply_height_rule(next_raw, current, height_rule)
            if not torch.isfinite(next_raw).all():
                raise ValueError(f'Nonfinite autoregressive prediction at year {year + 1}')
            output[s, a, year] = next_raw.cpu().numpy()
            current = next_raw
    return output


def sequence_scores(pred, true, ages):
    result = {}
    for year in [1, 10, 20, 30, 40]:
        endpoint = metric(pred[:, :, year - 1, :2].reshape(-1, 2) / SCALE,
                          true[:, :, year, :2].reshape(-1, 2) / SCALE, ages)
        rmse = np.sqrt(np.mean((pred[:, :, year - 1].astype(np.float64) - true[:, :, year])**2, axis=(0, 1)))
        result[str(year)] = {'competition_targets': endpoint, 'raw_rmse_seven': rmse.tolist()}
    return result


def train_deeped(config):
    from .v1_data import prepare_annual, open_annual, load_stats
    from .v1_deeped import DeepED, age_features, cumulative_loss
    initialize(config)
    if not torch.cuda.is_available() and config['device'] == 'cuda':
        raise RuntimeError('CUDA required for this full-size run')
    run = new_run(config, 'v1_deeped_full')
    started = time.perf_counter()
    cache = prepare_annual(config)
    data = open_annual(config, cache, 'train')
    val = open_annual(config, cache, 'val')
    stats = load_stats(cache)
    device = torch.device(config['device'])
    model = DeepED(config['deeped_hidden']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['deeped_lr'])
    xm, xs, ym, ys = [torch.as_tensor(stats[k], device=device) for k in ['x_mean', 'x_std', 'y_mean', 'y_std']]
    val_x = np.array(val['x'][val['ids']], dtype=np.float32)
    val_y = np.array(val['y'])
    ages = np.tile(AGES, len(val_y))
    total = len(data['ids']) * 15
    batch = int(config['deeped_trajectory_batch'])
    best, stale, history, best_epoch = float('inf'), 0, [], None
    torch.cuda.reset_peak_memory_stats()
    log(run, f'Full architecture: {sum(p.numel() for p in model.parameters()):,} parameters; training sites={len(data["ids"])}; validation sites={len(val["ids"])}; maximum epochs={config["deeped_epochs"]}.')
    for epoch in range(1, config['deeped_epochs'] + 1):
        model.train()
        order = np.random.default_rng(config['seed'] + epoch).permutation(total)
        total_loss, seen, epoch_start = 0., 0, time.perf_counter()
        last_progress = epoch_start
        for start in range(0, total, batch):
            rows = order[start:start + batch]
            local_site, a = rows // 15, rows % 15
            global_site = np.asarray(data['ids'][local_site])
            climate = torch.as_tensor(np.array(data['x'][global_site], dtype=np.float32), device=device)
            target = torch.as_tensor(np.array(data['y'][local_site, a], dtype=np.float32), device=device)
            climate = ((climate - xm) / (xs + 1e-10)).reshape(-1, 12, 136)
            initial = ((target[:, :40] - ym) / (ys + 1e-10)).reshape(-1, 7)
            truth = ((target[:, 1:] - ym) / (ys + 1e-10)).reshape(-1, 7)
            age = age_features(np.repeat(a, 40), np.tile(np.arange(40), len(a)), stats)
            age = torch.as_tensor(age, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config['deeped_amp']):
                pred = model(climate, initial, age)
                loss, mse, cumul = cumulative_loss(pred, truth, len(rows), config['deeped_cumulative_weight'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite gradient norm')
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            seen += len(rows)
            if time.perf_counter() - last_progress > 30:
                log(run, f'Epoch {epoch}: {seen}/{total} trajectories; loss={total_loss/seen:.7f}; elapsed={time.perf_counter()-epoch_start:.0f}s')
                last_progress = time.perf_counter()
        val_pred = rollout(model, val_x, val_y[:, :, 0], stats, config, config['deeped_height_rule'])
        scores = sequence_scores(val_pred, val_y, ages)
        score = scores['40']['competition_targets']['score']
        row = {'epoch': epoch, 'loss': total_loss / seen, 'validation_score': score,
               'seconds': time.perf_counter() - epoch_start, 'learning_rate': optimizer.param_groups[0]['lr'],
               'validation_years': scores}
        history.append(row)
        write_json(run / 'history.json', history)
        improved = score < best - 1e-5
        if improved:
            best, stale, best_epoch = score, 0, epoch
            torch.save({'state_dict': model.state_dict(), 'hidden': config['deeped_hidden']}, run / 'model.pt')
            np.save(run / 'validation_trajectory.npy', val_pred, allow_pickle=False)
            write_json(run / 'best.json', row)
        else:
            stale += 1
        write_json(run / 'progress.json', {'status': 'running', 'epoch': epoch, 'best_epoch': best_epoch,
                                          'best_score': best, 'updated_at': now()})
        log(run, f'Epoch {epoch} complete: endpoint score={score:.9f}; best={best:.9f} at {best_epoch}; seconds={row["seconds"]:.1f}')
        # Per-epoch decay; explicit departure from source's step-based scheduler.
        for group in optimizer.param_groups:
            group['lr'] *= 0.96
        if stale >= config['deeped_patience']:
            log(run, 'Early stop: no endpoint improvement in configured consecutive epochs.')
            break
    checkpoint = torch.load(run / 'model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    reloaded = rollout(model, val_x[:2], val_y[:2, :, 0], stats, config, config['deeped_height_rule'])
    saved = np.load(run / 'validation_trajectory.npy', mmap_mode='r')
    # cuDNN batch-size differences can yield small BF16 arithmetic differences.
    reload_delta = float(np.max(np.abs(reloaded - saved[:2])))
    off = rollout(model, val_x, val_y[:, :, 0], stats, config, not config['deeped_height_rule'])
    np.save(run / 'validation_trajectory_rule_off.npy', off, allow_pickle=False)
    final = np.asarray(saved[:, :, -1, :2]).reshape(-1, 2) / SCALE
    np.save(run / 'validation_pred.npy', final, allow_pickle=False)
    validation = metric(final, val_y[:, :, -1, :2].reshape(-1, 2) / SCALE, ages)
    persistence = metric(val_y[:, :, 0, :2].reshape(-1, 2) / SCALE, val_y[:, :, -1, :2].reshape(-1, 2) / SCALE)
    hashes = {'model.pt': sha256(run / 'model.pt'), 'stats.npz': sha256(cache / 'stats.npz')}
    write_json(run / 'model.json', {'kind': 'v1_deeped_full', 'cache': str(cache), 'scale': SCALE.tolist(),
                                   'hidden': config['deeped_hidden'], 'model_hashes': hashes,
                                   'upstream_commit': 'a99036367b76a2a7c738bc0e8530a5e57415c2dc',
                                   'framework': 'PyTorch adaptation; full 256 hidden units; not exact TF reproduction',
                                   'height_rule': config['deeped_height_rule']})
    metrics = {'validation': validation, 'persistence': persistence, 'full_official_split': True,
               'improvement_vs_persistence': persistence['score'] - validation['score'],
               'best_epoch': best_epoch, 'epochs_run': len(history), 'seconds': time.perf_counter() - started,
               'parameters': sum(p.numel() for p in model.parameters()),
               'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
               'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20,
               'reload_first_two_sites_max_raw_delta': reload_delta,
               'height_rule_disabled': sequence_scores(off, val_y, ages), 'model_hashes': hashes}
    write_json(run / 'metrics.json', metrics)
    write_json(run / 'progress.json', {'status': 'complete', 'best_epoch': best_epoch, 'best_score': validation['score'], 'updated_at': now()})
    log(run, f'V1 DeepED finished: score={validation["score"]:.9f}; RUN={run}')
    return run


def predict(config, run):
    run = Path(run).resolve()
    meta, metrics = read_json(run / 'model.json'), read_json(run / 'metrics.json')
    for name, expected in meta['model_hashes'].items():
        path = Path(meta['cache']) / name if name == 'stats.npz' else run / name
        if sha256(path) != expected:
            raise ValueError('Changed model artifact: ' + name)
    kind = meta['kind']
    if kind == 'v1_lightgbm':
        import lightgbm as lgb
        models = [lgb.Booster(model_file=str(run / f'{n}.txt')) for n in ['height', 'agb']]
    else:
        from .v1_data import load_stats
        from .v1_deeped import DeepED
        stats = load_stats(meta['cache'])
        model = DeepED(meta['hidden']).to(config['device'])
        model.load_state_dict(torch.load(run / 'model.pt', map_location=config['device'], weights_only=True)['state_dict'])
    root = Path(config['test_dir'])
    folder = Path(config['artifact_dir']) / 'submissions'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'DRAFT_{run.name}.csv'
    if target.exists():
        raise FileExistsError('Existing draft preserved')
    temp = target.with_suffix('.csv.tmp')
    scenario_metrics = {}
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'height', 'agb'])
        for scenario in SCENARIOS:
            x, y0 = [zip_memmap(root / f'test_{scenario}.npz', key) for key in ['test_x.npy', 'test_y0.npy']]
            if x.shape != (6171, 40, 12, 136) or y0.shape != (6171, 15, 7):
                raise ValueError('Unexpected test format')
            values = []
            for start in range(0, len(x), config['site_chunk']):
                end = min(start + config['site_chunk'], len(x))
                initial = np.array(y0[start:end], dtype=np.float32)
                if kind == 'v1_lightgbm':
                    features = combine_features(climate_summary(x[start:end]), initial)
                    pred = np.column_stack([m.predict(features, num_threads=config['cpu_threads']) for m in models]).reshape(-1, 15, 2)
                else:
                    trajectory = rollout(model, np.array(x[start:end]), initial, stats, config, meta['height_rule'])
                    pred = trajectory[:, :, -1, :2] / SCALE
                values.append(pred.reshape(-1, 2))
                for s in range(end - start):
                    for a, age in enumerate(AGES):
                        writer.writerow([f'{scenario}_{start+s}_{age}', format(float(pred[s, a, 0]), '.9g'), format(float(pred[s, a, 1]), '.9g')])
                if start % 512 == 0:
                    log(run, f'Draft {scenario}: {end}/{len(x)} sites')
            arr = np.concatenate(values)
            scenario_metrics[scenario] = {'mean': arr.mean(0).tolist(), 'negative_count': (arr < 0).sum(0).tolist(),
                                           'initial_height_lt1_fraction': float((y0[:, :, 0] < 1).mean())}
            del x, y0
    report = validate_file(temp, root / 'sample_submission.csv', 185130)
    temp.replace(target)
    historical_cache = prepare(config)
    val, train = load_split(historical_cache, 'val'), load_split(historical_cache, 'train')
    with target.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        values = np.array([[float(r['height']), float(r['agb'])] for r in reader])
    review, reasons = review_forecast_distribution(values, val['target'])
    low, high = train['target'].min(0), train['target'].max(0)
    outside = ((values < low) | (values > high)).mean(0)
    if (values < 0).any():
        reasons.append('Negative predictions require review; no output clipping applied.')
    if outside.max() > .05:
        reasons.append('More than 5 percent of a target is outside historical endpoint range; this is a heuristic flag, not known physical bounds.')
    reasons.append('Initial test values used as provided; their negative-value preparation formula remains unconfirmed.')
    report.update({'file': str(target), 'created_at': now(), 'run': str(run), 'model_hashes': meta['model_hashes'],
                   'local_validation_score': metrics['validation']['score'], 'scenario_stats': scenario_metrics,
                   'output_distribution_review': review, 'prediction_fraction_outside_train_target_range': outside.tolist(),
                   'pipeline_already_scaled': True, 'scale': SCALE.tolist(), 'ready_for_submission': False,
                   'unresolved_reasons': reasons, 'uploaded': False,
                   'height_rule': meta.get('height_rule', False)})
    write_json(target.with_suffix('.json'), report)
    target.with_suffix('.md').write_text(f'# V1 本地预测草稿\n\n文件：{target.name}\n\n格式检查通过，185130 行；未上传。\n\n本地验证分数：{metrics["validation"]["score"]:.9f}，不是排行榜成绩。\n\n负预测数量：{report["negative_count"]}。\n\n预测超出历史终点范围比例：{outside.tolist()}。\n\n输入初始状态按原值使用；含义待确认。完整检查见同名 JSON。\n', encoding='utf-8')
    log(run, f'Draft complete: {target}; negatives={report["negative_count"]}; outside={outside.tolist()}')
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['lightgbm', 'deeped', 'predict'])
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[2] / 'configs/v1.json'))
    parser.add_argument('--run')
    args = parser.parse_args()
    config = load_config(args.config)
    initialize(config)
    if args.command == 'predict':
        if not args.run:
            parser.error('--run required')
        print(predict(config, args.run), flush=True)
    else:
        run = train_lightgbm(config) if args.command == 'lightgbm' else train_deeped(config)
        print('FINISHED_RUN=' + str(run), flush=True)
        predict(config, run)
