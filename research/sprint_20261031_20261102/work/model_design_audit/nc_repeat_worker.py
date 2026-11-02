"""Repeat the frozen NC1 AGB tree with seed27 or seed28, changing only the seed.

Default is a read-only-model preflight. Explicit --train starts one 4-thread
full-data fit. Outputs are model/metrics and raw scaled float32 arrays only;
this worker does not blend predictions, create CSVs, upload, or submit anything.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import lightgbm as lgb
import numpy as np

CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
NC1 = CHAT / 'outputs/NCO2_AGB_full_20261031_173343'
NC1_SOURCE = NC1 / 'source/no_co2_agb.py'
COUNTS = {'train': 52814, 'val': 338, 'holdout': 1000, 'future': 12342}
ALLOWED_SEEDS = (20261027, 20261028)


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


def write_model(model, path, iteration=None):
    path = Path(path)
    temporary = path.with_suffix('.txt.tmp')
    temporary.write_text(model.model_to_string(num_iteration=iteration), encoding='utf-8')
    replace(temporary, path)


def read_model(path):
    return lgb.Booster(model_str=Path(path).read_text(encoding='utf-8'))


def load_reference(path):
    spec = importlib.util.spec_from_file_location('frozen_nc1_feature_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze_sources(out):
    expected = read(NC1 / 'manifest.json')['files']['source/no_co2_agb.py']
    if sha(NC1_SOURCE) != expected: raise ValueError('Frozen NC1 source changed')
    sources = out / 'source'
    sources.mkdir(parents=True, exist_ok=True)
    files = [(Path(__file__).resolve(), sources / 'nc_repeat_worker.py'),
             (NC1_SOURCE, sources / 'nc1_reference.py')]
    hashes = {}
    for origin, dest in files:
        if dest.exists() and sha(dest) != sha(origin):
            raise RuntimeError('Preserve a differing frozen source; register a fresh output')
        if origin.resolve() != dest.resolve(): shutil.copy2(origin, dest)
        hashes[dest.relative_to(out).as_posix()] = sha(dest)
    if hashes['source/nc1_reference.py'] != expected: raise ValueError('Copied reference differs')
    write(out / 'source_sha256.json', hashes)
    return load_reference(sources / 'nc1_reference.py'), hashes


def parameters(reference, seed):
    nc1 = read(NC1 / 'protocol.json')
    params = dict(nc1['parameters'])
    if params['seed'] != 20261026 or params['num_threads'] != 4: raise ValueError('NC1 control parameters differ')
    params['seed'] = seed
    old_metrics = read(reference.OLD / f'lgb_seed{seed}/metrics.json')
    if old_metrics['params'] != params:
        raise ValueError('Original same-seed metrics differ beyond NC1 seed substitution')
    if old_metrics['params']['seed'] != seed: raise ValueError('Original metrics have wrong seed')
    if nc1['round_cap'] != 1500 or nc1['validation_early_stop'] != 100:
        raise ValueError('NC1 training budget differs')
    if not np.array_equal(reference.KEEP, nc1['kept_columns']): raise ValueError('Feature order changed')
    if not np.array_equal(reference.REMOVED, nc1['removed_zero_based_columns']): raise ValueError('Removed columns differ')
    return params, old_metrics


def preflight(out, reference, seed, params):
    old_manifest = read(reference.OLD / 'manifest.json')['files']
    model_rel = f'lgb_seed{seed}/profile_agb.txt'
    path = reference.OLD / model_rel
    if sha(path) != old_manifest[model_rel]: raise ValueError('Original same-seed tree changed')
    model = read_model(path)
    folder = out / 'preflight'
    folder.mkdir(exist_ok=True)
    replica = folder / f'旧seed{seed}_中文UTF8重载检查.txt'
    write_model(model, replica)
    restored = read_model(replica)
    checks, verified = {}, {str(path): sha(path)}
    for split in ('val', 'holdout'):
        data = reference.data(split)
        p = reference.predict(model, data, remove=False, threads=1)
        rel = f'lgb_seed{seed}/profile_{split}_endpoint.npy'
        saved_path = reference.OLD / rel
        if sha(saved_path) != old_manifest[rel]: raise ValueError('Old same-seed predictions changed')
        saved = np.load(saved_path, mmap_mode='r', allow_pickle=False)[:, 1]
        np.testing.assert_array_equal(p, saved)
        rows = np.arange(256)
        before = model.predict(reference.features(data, rows, remove=False), num_threads=1)
        after = restored.predict(reference.features(data, rows, remove=False), num_threads=1)
        np.testing.assert_array_equal(before, after)
        if reference.features(data, rows, remove=True).shape != (256, 374):
            raise ValueError('374-column feature builder differs')
        checks[split] = {'rows': len(p), 'old_same_seed_raw_scaled_float32_exact': True,
                         'maximum_absolute_difference': float(np.max(np.abs(p - saved)))}
        verified[str(saved_path)] = sha(saved_path)
    result = {'checked_at': now(), 'seed': seed, 'original_metrics_seed': params['seed'],
              'original_params_equal_NC1_except_seed': True,
              'parameters': params, 'control_replay': checks,
              'full_feature_width': 446, 'NC_feature_width': 374,
              'unicode_model_write_and_reload_exact': True,
              'preflight_prediction_threads': 1, 'formal_training_started': False,
              'CUDA_imported': False, 'verified_old_sources': verified}
    write(out / 'preflight.json', result)
    return result


def verify_inputs(out, reference):
    metadata = read(reference.CACHE / 'metadata.json')
    old_manifest = read(reference.OLD / 'manifest.json')['files']
    checked, ids = {}, []
    for split, count in (('train', 52814), ('val', 338), ('holdout', 1000)):
        d = reference.data(split)
        if d['x'].shape != (count * 15, 416) or d['profile'].shape != (count, 30) or d['y'].shape != (count * 15, 2):
            raise ValueError('Full dataset shape differs')
        if any(value.flags.writeable for value in d.values()): raise ValueError('Writable source mapping')
        for suffix in ('ids.npy', 'features.npy', 'target.npy'):
            path = reference.CACHE / (split + '_' + suffix)
            actual = sha(path)
            if actual != metadata['sha256'][path.name]: raise ValueError('Changed source cache: ' + str(path))
            checked[str(path)] = actual
        profile = reference.OLD / (split + '_profile.npy')
        if sha(profile) != old_manifest[profile.name]: raise ValueError('Initial profile changed')
        checked[str(profile)] = sha(profile)
        site_ids = np.load(reference.CACHE / (split + '_ids.npy'), mmap_mode='r', allow_pickle=False)
        if len(site_ids) != count: raise ValueError('Wrong site count')
        ids.append(np.array(site_ids))
    if len(np.unique(np.concatenate(ids))) != 54152: raise ValueError('Site splits overlap or are incomplete')
    # The raw data are not rewritten by this worker. Check their recorded metadata.
    for row in metadata['sources']['files']:
        source = Path(row['path'])
        stat = source.stat()
        if stat.st_size != row['size'] or stat.st_mtime_ns != row['mtime_ns']:
            raise ValueError('Original source metadata differs: ' + str(source))
    future_index = read(Path(reference.CFG['derived_suite']) / 'derived_sha256.json')
    for name in ('future_features.npy', 'future_initial.npy'):
        path = Path(reference.CFG['derived']) / name
        digest = sha(path)
        if digest != future_index[name]: raise ValueError('Future derived cache changed')
        checked[str(path)] = digest
    record = {'checked_at': now(), 'checked_source_sha256': checked,
              'splits_disjoint': True, 'training_rows': 792210, 'train_sites': 52814,
              'all15ages_and40years': True, 'source_access': 'read-only memory maps',
              'raw_metadata_matches_registered_cache': True}
    write(out / 'input_checks.json', record)
    return record


def array_metrics(p, y):
    p, y = np.asarray(p, dtype='float64'), np.asarray(y, dtype='float64')
    nonnegative = np.maximum(p, 0.)
    return {'raw_AGB_mse': float(np.mean((p - y) ** 2)),
            'nonnegative_AGB_mse': float(np.mean((nonnegative - y) ** 2)),
            'nonnegative_AGB_bias': float(np.mean(nonnegative - y)),
            'raw_negative_fraction': float(np.mean(p < 0))}


def main(args):
    seed, out = args.seed, Path(args.output).resolve()
    if seed not in ALLOWED_SEEDS: raise ValueError('Only the two fixed repeat seeds are allowed')
    if not out.is_relative_to(CHAT): raise ValueError('Output must remain in the chat workspace')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.json').exists():
        result = read(out / 'metrics.json')
        if result['status'] == 'complete':
            if sha(out / 'model.txt') != result['model_sha256']: raise ValueError('Completed model changed')
            for rel, digest in result['prediction_sha256'].items():
                if sha(out / rel) != digest: raise ValueError('Completed predictions changed')
            print(json.dumps({'status': 'already_complete_verified', 'output': str(out), 'seed': seed}), flush=True)
            return
    if args.train and any((out / name).exists() for name in ('model.txt', 'last_model.txt', 'history.json', 'failure.json')):
        raise RuntimeError('Preserve earlier incomplete artifacts and register a fresh output directory')
    reference, source_hashes = freeze_sources(out)
    params, old_metrics = parameters(reference, seed)
    start = time.monotonic()
    def progress(stage, **details):
        item = {'updated_at': now(), 'seed': seed, 'output': str(out), 'pid': os.getpid(),
                'stage': stage, 'seconds': time.monotonic() - start, **details}
        write(out / 'progress.json', item)
        print(json.dumps(item, ensure_ascii=True), flush=True)
    protocol = {'registered_at': now(), 'name': 'NC_AGB_fixed_seed_repeat', 'seed': seed,
                'reference_NC1_seed': 20261026, 'reference_NC1': str(NC1),
                'sole_training_change_vs_NC1': 'LightGBM global seed',
                'input_width': 374, 'full_input_before_removal': 446,
                'removed_zero_based_columns': reference.REMOVED.tolist(),
                'kept_columns': reference.KEEP.tolist(),
                'label': 'scaled year40 AGB minus scaled known initial AGB',
                'SCALE': reference.SCALE.tolist(),
                'prediction': 'tree residual plus known initial AGB /3.39567, stored float32',
                'parameters': params, 'round_cap': 1500, 'validation_early_stop_rounds': 100,
                'round_selection': '338-site raw residual MSE only',
                'train_sites': 52814, 'train_ages': 15, 'train_rows': 792210, 'horizon_years': 40,
                'bagging_note': 'Full Dataset has all792210 rows; original0.9 per-tree row bagging remains unchanged',
                'old_same_seed_parameters_checked': old_metrics['params'],
                'raw_data_access': 'mmap_mode=r; source files never rewritten',
                'all_other_models_and_ensemble_weights_unchanged_by_worker': True,
                'raw_predictions_only': True, 'output_Kaggle_CSV_count': 0,
                'automatic_submission': False, 'hidden_future_labels_accessed': False,
                'initial_R2_officially_confirmed': False,
                'source_sha256': source_hashes,
                'partial_checkpoint_policy': 'Preserve checkpoint; no claim of exact stochastic resumption; use a fresh registered run for restart'}
    if (out / 'protocol.json').exists():
        previous = read(out / 'protocol.json')
        if previous['seed'] != seed or previous['parameters'] != params or previous['source_sha256'] != source_hashes:
            raise ValueError('Prior protocol differs; register a fresh output')
    else: write(out / 'protocol.json', protocol)
    try:
        progress('old_same_seed_preflight')
        pre = preflight(out, reference, seed, params)
        progress('old_same_seed_reproduced_exactly', control_replay=pre['control_replay'])
        if not args.train:
            write(out / 'state.json', {'status': 'preflight_complete_no_training', 'seed': seed, 'updated_at': now()})
            return
        verify = verify_inputs(out, reference)
        progress('all_sources_verified', training_rows=792210, input_width=374)
        train, val = reference.data('train'), reference.data('val')
        train_own = np.asarray(train['x'][:, 409], dtype='float64') / reference.SCALE[1]
        val_own = np.asarray(val['x'][:, 409], dtype='float64') / reference.SCALE[1]
        labels = np.asarray(train['y'][:, 1], dtype='float64') - train_own
        val_label = np.asarray(val['y'][:, 1], dtype='float64') - val_own
        sequence = reference.FullSequence(train)
        training = lgb.Dataset(sequence, label=labels, params=params)
        validation = lgb.Dataset(reference.features(val, np.arange(5070)), label=val_label,
                                 reference=training, params=params)
        history, last_report, last_save = [], [0.], [time.monotonic()]
        def callback(env):
            iteration = env.iteration + 1
            item = {'iteration': iteration, 'validation_residual_mse': float(env.evaluation_result_list[0][2]),
                    'elapsed_seconds': time.monotonic() - start}
            history.append(item)
            if iteration == 1 or time.monotonic() - last_report[0] > 25:
                write(out / 'history.json', history)
                progress('training', **item, round_cap=1500, training_rows=792210)
                last_report[0] = time.monotonic()
            if time.monotonic() - last_save[0] > 120:
                write_model(env.model, out / 'last_model.txt', iteration)
                last_save[0] = time.monotonic()
        callback.order = 20
        write(out / 'state.json', {'status': 'training', 'seed': seed, 'started_at': now()})
        progress('constructing_full_dataset', rows=len(sequence), threads=4)
        model = lgb.train(params, training, num_boost_round=1500, valid_sets=[validation],
                          callbacks=[lgb.early_stopping(100, verbose=False), callback])
        if training.num_data() != 792210: raise ValueError('Some training rows were omitted')
        best_iteration, largest_read = int(model.best_iteration), sequence.max_read
        write_model(model, out / 'model.txt', best_iteration)
        write(out / 'history.json', history)
        loaded = read_model(out / 'model.txt')
        probe = reference.features(val, np.arange(256))
        np.testing.assert_array_equal(model.predict(probe, num_iteration=best_iteration, num_threads=4),
                                      loaded.predict(probe, num_threads=4))
        del training, validation, labels, val_label, sequence, train_own, val_own, train, val, model
        gc.collect()
        metrics, predictions = {}, {}
        for split in ('val', 'holdout', 'future'):
            d = reference.data(split)
            p = reference.predict(loaded, d, remove=True, threads=4)
            expected_rows = COUNTS[split] * 15
            if p.shape != (expected_rows,) or p.dtype != np.float32: raise ValueError('Prediction shape or dtype differs from NC1')
            name = split + '_tree_raw_scaled.npy'
            np.save(out / name, p, allow_pickle=False)
            predictions[name] = sha(out / name)
            probe_count = min(256, len(p))
            r = np.arange(probe_count)
            reloaded = read_model(out / 'model.txt').predict(reference.features(d, r), num_threads=4)
            reloaded += np.asarray(d['x'][r, 409], dtype='float64') / reference.SCALE[1]
            np.testing.assert_array_equal(reloaded.astype('float32'), p[:probe_count])
            if split != 'future':
                target = np.asarray(d['y'][:, 1], dtype='float64')
                old = np.load(reference.OLD / f'lgb_seed{seed}/profile_{split}_endpoint.npy', mmap_mode='r')[:, 1]
                metrics[split] = {'new_tree': array_metrics(p, target), 'old_same_seed_tree': array_metrics(old, target),
                                  'raw_prediction_rows': len(p), 'raw_prediction_dtype': str(p.dtype)}
            else:
                metrics[split] = {'raw_prediction_rows': len(p), 'raw_prediction_dtype': str(p.dtype),
                                  'raw_negative_fraction': float(np.mean(p < 0)), 'future_accuracy_unknown': True}
            progress('predictions_saved', split=split, rows=len(p), dtype=str(p.dtype))
        for relative, expected in source_hashes.items():
            if sha(out / relative) != expected: raise ValueError('Frozen worker or NC1 dependency changed')
        if sha(__file__) != source_hashes['source/nc_repeat_worker.py']: raise ValueError('Running source changed')
        # Recheck compact source hashes; large matrices were streamed and verified before fitting.
        for path, expected in verify['checked_source_sha256'].items():
            if Path(path).stat().st_size < 40 * 1024 * 1024 and sha(path) != expected:
                raise ValueError('Compact input changed during training')
        result = {'status': 'complete', 'finished_at': now(), 'seed': seed, 'seconds': time.monotonic() - start,
                  'train_sites': 52814, 'train_ages': 15, 'train_rows': 792210, 'horizon_years': 40,
                  'feature_width': 374, 'parameters': params, 'NC1_only_seed_changed': True,
                  'best_iteration': best_iteration, 'iterations_evaluated': len(history),
                  'largest_sequence_read': largest_read, 'model_sha256': sha(out / 'model.txt'),
                  'reload_exact': True, 'preflight_old_same_seed_full_sets_exact': True,
                  'prediction_sha256': predictions, 'metrics': metrics,
                  'new_Kaggle_CSV_files': 0, 'ensemble_or_height_changed': False,
                  'official_public_score': None, 'automatic_submission': False}
        write(out / 'metrics.json', result)
        write(out / 'state.json', {'status': 'complete', 'seed': seed, 'finished_at': now()})
        manifest = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob('*')
                    if p.is_file() and p.name not in ('manifest.json', 'progress.json')}
        write(out / 'manifest.json', {'created_at': now(), 'files': manifest, 'uploaded': False})
        progress('complete', best_iteration=best_iteration, model_sha256=result['model_sha256'],
                 raw_prediction_files=list(predictions), new_Kaggle_CSV_files=0)
    except Exception as error:
        write(out / 'failure.json', {'status': 'failed', 'seed': seed, 'stopped_at': now(),
                                     'error': str(error), 'traceback': traceback.format_exc()})
        write(out / 'state.json', {'status': 'failed', 'seed': seed, 'stopped_at': now()})
        progress('failed', error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=ALLOWED_SEEDS)
    parser.add_argument('--output', required=True)
    parser.add_argument('--train', action='store_true')
    main(parser.parse_args())
