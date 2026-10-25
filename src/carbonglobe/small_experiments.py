"""Three predeclared, bounded experiments before V2; no submission or upload."""
from __future__ import annotations
import copy
import csv
import hashlib
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch import nn

from .core import AGES, SCALE, SCENARIOS, PROJECT, load_config, log, metric, new_run, now, read_json, sha256, source_fingerprint, write_json
from .data import build_split, prepare, load_split, climate_summary, combine_features, zip_memmap
from .release import RELEASE_ID, SOURCE_RUN, SUBMISSION_NAME, read_prediction_csv, distribution_by_scenario_age
from .models import Predictor, transform
from .v1_workflow import train_lightgbm, initialize


def select_holdout(train, val, historical, size, seed):
    train, val, historical = [np.asarray(v, dtype=np.int64) for v in [train, val, historical]]
    if np.intersect1d(train, historical).size or np.intersect1d(val, historical).size:
        raise ValueError('Historical check overlaps fitting/selection sites')
    if len(np.unique(historical)) != len(historical) or size > len(historical):
        raise ValueError('Invalid historical check pool')
    return np.sort(np.random.default_rng(seed).choice(historical, size, replace=False))


def paired_model(hidden):
    dimensions = [416, *hidden, 7]
    layers = []
    for a, b in zip(dimensions[:-1], dimensions[1:]):
        layers.append(nn.Linear(a, b))
        if b != 7:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def paired_loss(pred, truth, main_scale, auxiliary_weight):
    # Main loss is exactly the competition-scale squared error. Five auxiliary
    # residual errors are divided by training-only per-target standard deviations.
    main = ((pred[:, :2] - truth[:, :2]) * main_scale).square().mean()
    auxiliary = (pred[:, 2:] - truth[:, 2:]).square().mean()
    return main + auxiliary_weight * auxiliary, main, auxiliary


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group_errors(pred, true, ages):
    pred, true = np.asarray(pred, dtype=np.float64), np.asarray(true, dtype=np.float64)
    result = {}
    for age in AGES:
        mask = ages == age
        difference = pred[mask] - true[mask]
        result[str(int(age))] = {'rows': int(mask.sum()), 'mse': (difference ** 2).mean(0).tolist(),
            'signed_bias_scaled': difference.mean(0).tolist(),
            'mae_raw': (np.abs(difference) * SCALE).mean(0).tolist()}
    return result


def save_source(run):
    sources = [*sorted((PROJECT / 'src/carbonglobe').glob('*.py')),
               PROJECT / 'configs/v1_closeout.json', PROJECT / 'scripts/run_closeout.py',
               PROJECT / 'pyproject.toml', PROJECT / 'uv.lock']
    snapshot = run / 'source_snapshot'
    records = {}
    for p in sources:
        rel = p.relative_to(PROJECT)
        dst = snapshot / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        records[rel.as_posix()] = sha256(p)
    write_json(run / 'source_sha256.json', records)


def predict_lgb(run, features, threads):
    import lightgbm as lgb
    meta = read_json(Path(run) / 'model.json')
    for name, digest in meta['model_hashes'].items():
        if sha256(Path(run) / name) != digest:
            raise ValueError('Altered LightGBM model')
    models = [lgb.Booster(model_file=str(Path(run) / (n + '.txt'))) for n in ['height', 'agb']]
    return np.maximum(np.column_stack([m.predict(features, num_threads=threads) for m in models]), 0.)


def small_future_sample(config):
    features, counts = [], {}
    sites = np.unique(np.linspace(0, 6170, 128, dtype=np.int64))
    for scenario in SCENARIOS:
        archive = Path(config['test_dir']) / ('test_' + scenario + '.npz')
        x, y = [zip_memmap(archive, k) for k in ['test_x.npy', 'test_y0.npy']]
        rows = []
        for start in range(0, len(sites), 16):
            selected = sites[start:start + 16]
            rows.append(combine_features(climate_summary(x[selected]), np.array(y[selected])))
        features.append(np.concatenate(rows))
        counts[scenario] = len(sites) * 15
    return np.concatenate(features), counts, sites


def fit_paired(config, parent, seed, train, val, hold, targets, mean, std, target_std, future_features):
    initialize({**config, 'seed': seed})
    device = torch.device(config['device'])
    folder = parent / ('paired_seed_' + str(seed))
    folder.mkdir()
    basic = paired_model(config['paired_hidden_dims']).to(device)
    models = {'two_targets': basic, 'seven_targets': copy.deepcopy(basic)}
    initial_hashes = {name: state_hash(model) for name, model in models.items()}
    if len(set(initial_hashes.values())) != 1:
        raise AssertionError('Paired initial weights differ')
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=config['paired_learning_rate'],
                                        weight_decay=config['paired_weight_decay']) for name, model in models.items()}
    x_train = torch.as_tensor(transform(train['features'], mean, std), device=device)
    x_val = torch.as_tensor(transform(val['features'], mean, std), device=device)
    y0_train = np.array(train['features'][:, 408:415])
    y0_val = np.array(val['features'][:, 408:415])
    truth_train = torch.as_tensor((targets['train'] - y0_train) / target_std, device=device)
    main_scale = torch.as_tensor((target_std[:2] / SCALE).astype('float32'), device=device)
    best = {name: float('inf') for name in models}
    best_epochs, history = {}, []
    started = time.perf_counter()
    for epoch in range(1, config['paired_epochs'] + 1):
        for model in models.values():
            model.train()
        order = np.random.default_rng(seed + epoch * 100).permutation(len(x_train))
        sums = {name: 0. for name in models}
        for start in range(0, len(order), config['paired_batch_size']):
            rows = torch.as_tensor(order[start:start + config['paired_batch_size']], device=device)
            for name, model in models.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                output = model(x_train[rows])
                weight = config['auxiliary_weight'] if name == 'seven_targets' else 0.
                loss, main, auxiliary = paired_loss(output, truth_train[rows], main_scale, weight)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite paired loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite paired gradient')
                optimizer.step()
                sums[name] += float(loss.detach()) * len(rows)
        row = {'epoch': epoch}
        for name, model in models.items():
            model.eval()
            with torch.inference_mode():
                raw = (model(x_val).cpu().numpy() * target_std + y0_val)[:, :2] / SCALE
            prediction = np.maximum(raw, 0.)
            score = metric(prediction, val['target'])['score']
            row[name] = {'validation_score': score, 'training_loss': sums[name] / len(x_train)}
            if score < best[name]:
                best[name], best_epochs[name] = score, epoch
                torch.save(model.state_dict(), folder / (name + '.pt'))
                np.save(folder / (name + '_validation.npy'), prediction, allow_pickle=False)
        history.append(row)
        if epoch == 1 or epoch % 5 == 0:
            log(parent, f'Paired seed={seed}, epoch={epoch}/{config["paired_epochs"]}: two={row["two_targets"]["validation_score"]:.7f}, seven={row["seven_targets"]["validation_score"]:.7f}')
    write_json(folder / 'history.json', history)
    output = {}
    for name, model in models.items():
        model.load_state_dict(torch.load(folder / (name + '.pt'), map_location=device, weights_only=True))
        model.eval()
        def inference(features):
            values = []
            with torch.inference_mode():
                for start in range(0, len(features), 4096):
                    part = features[start:start + 4096]
                    x = torch.as_tensor(transform(part, mean, std), device=device)
                    raw = model(x).cpu().numpy() * target_std + np.asarray(part[:, 408:415])
                    values.append(raw[:, :2] / SCALE)
            return np.concatenate(values)
        vp = np.maximum(inference(val['features']), 0.)
        saved = np.load(folder / (name + '_validation.npy'), mmap_mode='r')
        np.testing.assert_allclose(vp, saved, rtol=5e-5, atol=1e-6)
        hp = np.maximum(inference(hold['features']), 0.)
        fp_raw = inference(future_features)
        fp = np.maximum(fp_raw, 0.)
        np.save(folder / (name + '_holdout.npy'), hp, allow_pickle=False)
        output[name] = {'validation': metric(vp, val['target'], val['age']),
            'holdout': metric(hp, hold['target'], hold['age']), 'best_epoch': best_epochs[name],
            'model_sha256': sha256(folder / (name + '.pt')), 'reload_verified': True,
            'future_sample': {'rows': len(fp), 'negative_fraction_before_projection': (fp_raw < 0).mean(0).tolist(),
                              'zero_fraction_after_projection': (fp == 0).mean(0).tolist(),
                              'mean_after_projection': fp.mean(0).tolist()}}
    result = {'seed': seed, 'epochs_each': config['paired_epochs'], 'seconds': time.perf_counter() - started,
              'parameters_each': sum(p.numel() for p in basic.parameters()), 'initial_weights_hash': initial_hashes,
              'same_inputs_and_batch_order': True, 'auxiliary_weight': config['auxiliary_weight'], 'results': output}
    write_json(folder / 'metrics.json', result)
    del models, optimizers, x_train, x_val, truth_train
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def run_experiments(config, deliverables):
    initialize(config)
    deliverables = Path(deliverables)
    release = Path(config['artifact_dir']) / 'releases' / RELEASE_ID
    seal = read_json(release / 'manifest.json')
    for name, digest in seal['files'].items():
        if sha256(release / name) != digest:
            raise ValueError('Frozen release altered: ' + name)
    run = new_run(config, 'v1_small_experiments')
    started = time.perf_counter()
    save_source(run)
    root = Path(config['data_dir'])
    train_ids, val_ids, historical = [np.loadtxt(root / (s + '.csv'), dtype=np.int64, ndmin=1) for s in ['train', 'val', 'test']]
    held_ids = select_holdout(train_ids, val_ids, historical, config['holdout_sites'], config['holdout_seed'])
    # Freeze the plan and the holdout IDs before any new experiment scores.
    np.save(run / 'holdout_site_ids.npy', held_ids, allow_pickle=False)
    plan = {'created_at': now(), 'seeds': config['experiment_seeds'], 'historical_holdout_sites': len(held_ids),
        'holdout_ids_sha256': sha256(run / 'holdout_site_ids.npy'),
        'holdout_role': 'fixed reporting set; never used for training, checkpoint choice, seed choice or tuning',
        'historical_test_csv_sha256': sha256(root / 'test.csv'),
        'frozen_first_submission': RELEASE_ID, 'first_submission_will_not_be_reselected': True,
        'paired_control': 'identical seven-output 416-256-128-7 networks; identical initialization, minibatches, inputs, epochs and primary loss; only five auxiliary losses enabled/disabled',
        'paired_epochs': config['paired_epochs'], 'auxiliary_weight': config['auxiliary_weight'],
        'initial_states_available': 'same seven initial ecological variables for both arms',
        'output_projection': 'max(height,0),max(agb,0) for all scored models',
        'future_sampling': '128 fixed evenly spaced sites per scenario; inputs only, no future labels',
        'normalization_fit': 'official training sites only; no validation, holdout or future fitting'}
    write_json(run / 'predeclared_plan.json', plan)
    cache = prepare(config)
    train, val = load_split(cache, 'train'), load_split(cache, 'val')
    hold = build_split(root, held_ids, config['site_chunk'])
    for key, value in hold.items():
        np.save(run / ('holdout_' + key + '.npy'), value, allow_pickle=False)
    log(run, f'Frozen check cohort: {len(held_ids)} historical sites, disjoint from train and validation; no tuning on this cohort.')
    stability = []
    for seed in config['experiment_seeds']:
        lgb_run = Path(config['artifact_dir']) / 'runs' / SOURCE_RUN if seed == 20261025 else train_lightgbm({**config, 'seed': seed})
        vp = predict_lgb(lgb_run, val['features'], config['cpu_threads'])
        hp = predict_lgb(lgb_run, hold['features'], config['cpu_threads'])
        np.save(run / f'lgb_{seed}_validation.npy', vp, allow_pickle=False)
        np.save(run / f'lgb_{seed}_holdout.npy', hp, allow_pickle=False)
        item = {'seed': seed, 'run': str(lgb_run), 'validation': metric(vp, val['target'], val['age']),
                'holdout': metric(hp, hold['target'], hold['age'])}
        stability.append(item)
        log(run, f'LightGBM seed={seed}: validation={item["validation"]["score"]:.7f}, held-out history={item["holdout"]["score"]:.7f}')
        write_json(run / 'stability_progress.json', stability)
    annual_cache = Path(config['artifact_dir']) / 'cache' / ('annual_v1_' + read_json(cache / 'metadata.json')['fingerprint'][:16])
    annual_meta = read_json(annual_cache / 'metadata.json')
    targets = {}
    for split, values in [('train', train), ('val', val)]:
        file = annual_cache / (split + '_y.npy')
        if sha256(file) != annual_meta['sha256'][file.name]:
            raise ValueError('Annual labels altered')
        y = np.load(file, mmap_mode='r')
        np.testing.assert_array_equal(np.asarray(y[:, :, 0]).reshape(-1, 7), values['features'][:, 408:415])
        targets[split] = np.array(y[:, :, -1]).reshape(-1, 7)
        np.testing.assert_allclose(targets[split][:, :2] / SCALE, values['target'], rtol=1e-6, atol=1e-7)
    pooled_run = Path(config['artifact_dir']) / 'runs/20261025_154640_808649_mlp'
    pooled_meta = read_json(pooled_run / 'model.json')
    if sha256(pooled_run / 'normalization.npz') != pooled_meta['normalization_sha256'] or pooled_meta['fingerprint'] != annual_meta['fingerprint']:
        raise ValueError('Training-only normalizer provenance mismatch')
    with np.load(pooled_run / 'normalization.npz', allow_pickle=False) as f:
        mean, std = f['mean'], f['std']
    target_std = targets['train'].std(0, dtype=np.float64).astype('float32')
    target_std[target_std < 1e-6] = 1.
    np.savez(run / 'paired_normalization.npz', feature_mean=mean, feature_std=std, target_std=target_std)
    future_features, future_counts, sampled = small_future_sample(config)
    np.save(run / 'future_sample_site_ids.npy', sampled, allow_pickle=False)
    paired = []
    for seed in config['experiment_seeds']:
        item = fit_paired(config, run, seed, train, val, hold, targets, mean, std, target_std, future_features)
        paired.append(item)
        write_json(run / 'paired_progress.json', paired)
        a, b = item['results']['two_targets'], item['results']['seven_targets']
        log(run, f'Paired seed={seed} complete: two={a["validation"]["score"]:.7f}, seven={b["validation"]["score"]:.7f}; history check two={a["holdout"]["score"]:.7f}, seven={b["holdout"]["score"]:.7f}')
    # Error analysis uses historical answers; future arrays are distributions only.
    lgb_pred = np.load(run / 'lgb_20261025_validation.npy', mmap_mode='r')
    deep_run = Path(config['artifact_dir']) / 'runs/20261025_185112_655898_v1_deeped_full'
    deep_pred = np.maximum(np.load(deep_run / 'validation_pred.npy', mmap_mode='r'), 0.)
    mlp_run = Path(config['artifact_dir']) / 'runs/20261025_093410_121768_mlp'
    mlp = Predictor(mlp_run, device=config['device'])
    mlp_val = np.maximum(mlp.predict(val['features'], val['base']), 0.)
    mlp_hold = np.maximum(mlp.predict(hold['features'], hold['base']), 0.)
    pooled = Predictor(pooled_run, device=config['device'])
    pooled_val = np.maximum(pooled.predict(val['features'], val['base']), 0.)
    pooled_hold = np.maximum(pooled.predict(hold['features'], hold['base']), 0.)
    reference = {'MLP': {'validation': metric(mlp_val, val['target']), 'holdout': metric(mlp_hold, hold['target'])},
                 'pooled_MLP': {'validation': metric(pooled_val, val['target']), 'holdout': metric(pooled_hold, hold['target'])}}
    historical = {'LightGBM': group_errors(lgb_pred, val['target'], val['age']),
                  'MLP': group_errors(mlp_val, val['target'], val['age']),
                  'DeepED': group_errors(deep_pred, val['target'], val['age'])}
    with (run / 'errors_by_age.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'initial_age', 'rows', 'height_mse', 'agb_mse', 'height_bias_scaled', 'agb_bias_scaled', 'height_mae_m', 'agb_mae_raw'])
        for name, groups in historical.items():
            for age, stats in groups.items():
                writer.writerow([name, age, stats['rows'], *stats['mse'], *stats['signed_bias_scaled'], *stats['mae_raw']])
    deep_raw = read_prediction_csv(Path(config['artifact_dir']) / 'submissions' / ('DRAFT_' + deep_run.name + '.csv'))
    lgb_future = read_prediction_csv(release / SUBMISSION_NAME)
    future = {'LightGBM_nonnegative': distribution_by_scenario_age(lgb_future),
              'DeepED_raw': distribution_by_scenario_age(deep_raw),
              'DeepED_if_nonnegative': distribution_by_scenario_age(np.maximum(deep_raw, 0.))}
    write_json(run / 'future_errors_are_not_measurable.json', {'explanation': 'There are no future labels here. This file contains prediction distributions, not forecast errors.', 'distributions': future})
    deep_history = read_json(deep_run / 'best.json')['validation_years']
    # Recheck the immutable release after every follow-up experiment.
    for name, digest in seal['files'].items():
        if sha256(release / name) != digest:
            raise ValueError('Experiments changed the frozen first-submission release')
    fingerprint, _ = source_fingerprint(config)
    if fingerprint != read_json(cache / 'metadata.json')['fingerprint']:
        raise ValueError('Original training sources changed during experiments')
    result = {'finished_at': now(), 'seconds': time.perf_counter() - started, 'run': str(run),
        'plan': plan, 'lightgbm_stability': stability, 'paired_two_vs_seven': paired,
        'historical_reference_models': reference, 'validation_errors_by_age': historical,
        'deeped_best_checkpoint_year_errors': deep_history, 'future_distribution_summary': {
            name: {'negative_fraction': (arr < 0).mean(0).tolist(), 'zero_fraction': (arr == 0).mean(0).tolist(),
                   'mean': arr.mean(0).tolist()} for name, arr in [('LightGBM_nonnegative', lgb_future),
                    ('DeepED_raw', deep_raw), ('DeepED_if_nonnegative', np.maximum(deep_raw, 0.))]},
        'new_model_future_check': {'sites_per_scenario': 128, 'rows_by_scenario': future_counts,
                                   'not_a_future_accuracy_estimate': True},
        'release_unchanged': True, 'original_training_source_fingerprint_unchanged': True,
        'uploaded': False, 'holdout_used_for_tuning': False}
    write_json(run / 'results.json', result)
    write_json(deliverables / 'V1.1_三个小实验_完整结果.json', result)
    shutil.copy2(run / 'errors_by_age.csv', deliverables / 'V1.1_历史验证按林龄误差.csv')
    log(run, f'Three bounded experiments complete, seconds={result["seconds"]:.1f}; frozen release unchanged. RUN={run}')
    print('SMALL_EXPERIMENT_RUN=' + str(run), flush=True)
    return run
