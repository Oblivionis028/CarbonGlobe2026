"""Full-site annual paired test, gated forty-year training, and local checks."""
from __future__ import annotations
import copy
import ctypes
import gc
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

SUITE = Path(sys.argv[1]).resolve()
CFG = json.loads((SUITE/'config.json').read_text(encoding='utf-8'))
sys.path.insert(0, str(SUITE/'source/base'))
from v34_common import (AGES, SCALE, now, sha256, source_fingerprint, read_json,
                        write_json, save_torch, resources, sources, checked_csv)
from carbonglobe.core import metric
from annual_model import AnnualModel, objective

POINTER = Path(CFG['task_pointer'])


def progress(stage, **details):
    item = {'updated_at': now(), 'pid': os.getpid(), 'stage': stage,
            **details, 'resources': resources()}
    write_json(SUITE/'worker_progress.json', item)
    pointer = read_json(POINTER)
    pointer.update(last_update=item['updated_at'], native_pid=os.getpid(), phase=stage)
    if 'years' in details: pointer['active_training_years'] = details['years']
    if 'epoch' in details: pointer['active_epoch'] = details['epoch']
    write_json(POINTER, pointer)
    lines = ['# P2年度条件生成训练进度', '', '最近更新：'+item['updated_at'], '',
             '阶段：'+stage, '',
             '全部52,814训练站点、15林龄；每个完整轮次792,210条轨迹。',
             '先做前20年训练、后20年检查；达到登记门槛才自动进入40年正式训练。', '',
             '0.085封存模型保留；不自动上传或提交。', '']
    lines += [f'- {key}: {value}' for key, value in details.items()]
    (SUITE/'训练进度.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(item, ensure_ascii=True, allow_nan=False), flush=True)


def historical(split):
    cache = Path(CFG['cache'])
    return {'ids': np.load(cache/(split+'_ids.npy'), mmap_mode='r'),
            'y': np.load(cache/(split+'_y.npy'), mmap_mode='r'),
            'x': np.load(Path(CFG['data_dir'])/'data_global/glob_X_fea.npy', mmap_mode='r')}


def age_reference(initial, start, years):
    # At the late boundary each of the fifteen known age rows is twenty years older.
    base = AGES.astype('float64')+start
    query = np.clip(base[:, None]+np.arange(1, years+1)[None], base[0], base[-1])
    upper = np.searchsorted(base, query, side='right').clip(1, 14)
    lower = upper-1
    weight = (np.log(query)-np.log(base[lower]))/(np.log(base[upper])-np.log(base[lower]))
    return (initial[:, lower]+(initial[:, upper]-initial[:, lower])*weight[None, :, :, None]).astype('float32')


def batch(data, sites, stats, years, start=0):
    sites = np.asarray(sites, dtype='int64')
    if data.get('split') == 'future':
        if years != 40 or start != 0: raise ValueError('Invalid competition horizon')
        climate = np.empty((len(sites), 40, 12, 136), dtype='float32')
        for index in range(2):
            selected = sites//6171 == index
            if selected.any(): climate[selected] = data['x'][index][sites[selected] % 6171]
        initial = np.array(data['initial'][sites], dtype='float32')
        truth = None
    else:
        climate = np.array(data['x'][data['ids'][sites], start:start+years], dtype='float32')
        initial = np.array(data['y'][sites, :, start], dtype='float32')
        truth = np.array(data['y'][sites, :, start+1:start+years+1, :2], dtype='float32')
    active = stats['x_std'] > np.float32(1.01e-8)
    climate -= stats['x_mean']; climate /= np.where(active, stats['x_std'], 1.)
    climate[..., ~active] = 0.
    reference = age_reference(initial, start, years)
    inputs = {'climate': climate,
              'initial': ((initial-stats['y_mean'])/stats['y_std']).astype('float32'),
              'reference': ((reference-stats['y_mean'])/stats['y_std']).astype('float32'),
              'age': np.broadcast_to((AGES+start).astype('float32'), (len(sites), 15)).copy()}
    clean = None if truth is None else ((truth-reference[..., :2])/stats['y_std'][:2]).astype('float32').reshape(-1, years, 2)
    if not all(np.isfinite(v).all() for v in [*inputs.values(), reference]+([] if clean is None else [clean])):
        raise ValueError('Nonfinite source or normalized batch')
    return inputs, clean, reference[..., :2]


def cuda(host):
    inputs, clean, reference = host
    inputs = {key: torch.from_numpy(np.ascontiguousarray(value)).cuda() for key, value in inputs.items()}
    clean = None if clean is None else torch.from_numpy(np.ascontiguousarray(clean)).cuda()
    return inputs, clean, reference


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=CFG['learning_rate'],
                             weight_decay=CFG['weight_decay'], fused=True)


def step(model, opt, inputs, clean, kind, ratio):
    model.train(); opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = objective(model.training_prediction(inputs, clean, kind), clean, ratio)
    if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(norm)


@torch.inference_mode()
def evaluate(model, kind, data, stats, years, start, root, label, save=False):
    model.eval()
    count = data['sites'] if data.get('split') == 'future' else len(data['ids'])
    out = np.empty((count*15, 2), dtype='float32')
    negative = np.zeros(2, dtype='int64'); annual = np.zeros((years, 2), dtype='float64')
    generator = torch.Generator(device='cuda').manual_seed(CFG['sampling_seed'])
    then = time.monotonic()
    for first in range(0, count, CFG['batch_sites']):
        stop = min(first+CFG['batch_sites'], count)
        inputs, _, reference = cuda(batch(data, np.arange(first, stop), stats, years, start))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            residual = model.predict(inputs, kind, generator, CFG['samples'], CFG['sampling_steps'])
        physical = reference+residual.cpu().numpy().reshape(stop-first, 15, years, 2)*stats['y_std'][:2]
        if not np.isfinite(physical).all(): raise ValueError('Nonfinite generation')
        negative += (physical < 0).sum((0, 1, 2))
        prediction = np.maximum(physical/SCALE, 0.)
        out[first*15:stop*15] = prediction[:, :, -1].reshape(-1, 2)
        if data['y'] is not None:
            truth = np.array(data['y'][first:stop, :, start+1:start+years+1, :2], dtype='float64')/SCALE
            annual += ((prediction-truth)**2).sum((0, 1))
        if time.monotonic()-then > 25:
            progress('evaluation', model=kind, years=years, split=label, sites_seen=stop, total_sites=count)
            then = time.monotonic()
    scores = {'raw_negative_fraction': (negative/(count*15*years)).tolist()}
    if data['y'] is not None:
        truth = (np.array(data['y'][:, :, start+years, :2], dtype='float64')/SCALE).reshape(-1, 2)
        scores.update(metric(out, truth, np.tile(AGES+start, count)), annual_mse=(annual/(count*15)).tolist())
    if save: np.save(root/(kind+'_'+label+'_endpoint.npy'), out, allow_pickle=False)
    return out, scores


def validate_inputs():
    metadata = read_json(Path(CFG['cache'])/'metadata.json')
    fingerprint, _ = source_fingerprint(CFG)
    if fingerprint != metadata['identity']['original_source_fingerprint']: raise ValueError('Original data identity changed')
    identifiers = []
    checked = {}
    for split, count in [('train', 52814), ('val', 338), ('holdout', 1000)]:
        data = historical(split)
        if len(data['ids']) != count or data['y'].shape != (count, 15, 41, 7): raise ValueError('Invalid cache shape')
        if any(value.flags.writeable for value in data.values()): raise ValueError('Writable source map')
        identifiers.append(np.array(data['ids']))
        for suffix in ('ids.npy', 'y.npy'):
            path = Path(CFG['cache'])/(split+'_'+suffix)
            digest = sha256(path)
            if digest != metadata['sha256'][path.name]: raise ValueError('Cache hash changed')
            checked[str(path)] = digest
    if len(np.unique(np.concatenate(identifiers))) != 54152: raise ValueError('Overlapping site split')
    protocol = read_json(CFG['stats_protocol'])
    if sha256(CFG['early_stats']) != protocol['early_sha256']: raise ValueError('Early statistics changed')
    if protocol['early_forcing_values_per_channel'] != 52814*20*12 or protocol['early_state_values_per_target'] != 52814*15*21:
        raise ValueError('Late data entered early normalization')
    full = Path(CFG['cache'])/'stats.npz'
    if sha256(full) != metadata['sha256'][full.name] or sha256(full) != protocol['full_sha256']:
        raise ValueError('Full train-only statistics changed')
    checked[str(full)] = sha256(full)
    checked[CFG['early_stats']] = sha256(CFG['early_stats'])
    checked[str(Path(CFG['best_archive'])/'manifest.json')] = sha256(Path(CFG['best_archive'])/'manifest.json')
    future_metadata = {}
    for name in ('test_ssp126.npz', 'test_ssp585.npz', 'sample_submission.csv', 'sites_ssp.csv'):
        path = Path(CFG['test_dir'])/name; info = path.stat()
        future_metadata[str(path)] = {'size': info.st_size, 'mtime_ns': info.st_mtime_ns}
    p1 = read_json(Path(CFG['p1_suite'])/'results.json')
    if p1['followup_full40_resource_gate']: raise ValueError('P2 is registered as the P1-failed branch')
    result = {'checked_at': now(), 'original_fingerprint': fingerprint, 'checked_files': checked,
              'all_sources_readonly': True, 'all_sites_ages': True, 'splits_disjoint': True,
              'early_normalization_isolated': True, 'P1_gate_passed': False,
              'source_hashes': read_json(SUITE/'source_sha256.json'), 'future_metadata': future_metadata}
    write_json(SUITE/'input_checks.json', result)
    progress('inputs_checked', train_sites=52814, initial_ages=15)
    return result


def preserve(record):
    if source_fingerprint(CFG)[0] != record['original_fingerprint']: raise ValueError('Original source metadata changed')
    for relative, expected in record['source_hashes'].items():
        if sha256(SUITE/'source'/relative) != expected: raise ValueError('Frozen source changed')
    for path in [CFG['early_stats'], str(Path(CFG['cache'])/'stats.npz'), str(Path(CFG['best_archive'])/'manifest.json')]:
        if sha256(path) != record['checked_files'][path]: raise ValueError('Normalization or frozen reference changed')
    for path, expected in record['future_metadata'].items():
        info = Path(path).stat()
        if {'size': info.st_size, 'mtime_ns': info.st_mtime_ns} != expected: raise ValueError('Competition source metadata changed')


def engineering_checks():
    stats = dict(np.load(CFG['early_stats'], allow_pickle=False))
    data = historical('train'); model = AnnualModel().cuda()
    ratio = torch.as_tensor(stats['y_std'][:2]/SCALE, device='cuda', dtype=torch.float32)
    torch.manual_seed(7821); torch.cuda.manual_seed_all(7821)
    torch.nn.init.normal_(model.output.weight, std=.002)
    inputs, clean, _ = cuda(batch(data, np.arange(2), stats, 20))
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        condition = model.encode(**inputs)
        changed = {key: value.clone() for key, value in inputs.items()}
        changed['climate'][:, 10:] += 2.
        alternative = model.encode(**changed)
        torch.testing.assert_close(condition[:, :10], alternative[:, :10], rtol=0, atol=0)
        noisy = torch.randn_like(clean); altered = noisy.clone(); altered[:, 10:] += 5.
        timestep = torch.full((len(clean),), 63, device='cuda', dtype=torch.long)
        left = model.denoise(condition, noisy, timestep)
        right = model.denoise(alternative, altered, timestep)
        torch.testing.assert_close(left[:, :10], right[:, :10], rtol=0, atol=0)
        torch.testing.assert_close(model.alpha_bar[-1], torch.tensor(5.9291e-7, device='cuda'), rtol=.01, atol=0)
    mock = dict(data); mock['ids'] = data['ids'][:2]; mock['y'] = np.array(data['y'][:2])
    before = batch(mock, np.arange(2), stats, 20)[0]
    mock['y'][:, :, 1:] += 100.
    after = batch(mock, np.arange(2), stats, 20)[0]
    for key in before: np.testing.assert_array_equal(before[key], after[key])
    # At the later boundary only state20 is supplied, with the age grid shifted by20.
    later, _, _ = batch(data, np.arange(2), stats, 20, 20)
    np.testing.assert_array_equal(later['age'][0], AGES+20)
    opt = optimizer(model)
    step(model, opt, inputs, clean, 'diffusion', ratio)
    save_torch(SUITE/'工程检查断点.pt', {'model': model.state_dict(), 'optimizer': opt.state_dict(),
               'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})
    loss, _ = step(model, opt, inputs, clean, 'diffusion', ratio)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    other = AnnualModel().cuda(); other_opt = optimizer(other)
    saved = torch.load(SUITE/'工程检查断点.pt', map_location='cuda', weights_only=True)
    other.load_state_dict(saved['model']); other_opt.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    repeated, _ = step(other, other_opt, inputs, clean, 'diffusion', ratio)
    if loss != repeated or not all(torch.equal(expected[key], value) for key, value in other.state_dict().items()):
        raise ValueError('Resumed stochastic update differs')
    for years in (20, 40):
        values, targets, _ = cuda(batch(data, np.arange(CFG['batch_sites']), stats, years))
        step(model, opt, values, targets, 'diffusion', ratio)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            generator = torch.Generator(device='cuda').manual_seed(71)
            prediction = model.predict(values, 'diffusion', generator, CFG['samples'], CFG['sampling_steps'])
        if prediction.shape != (CFG['batch_sites']*15, years, 2) or not torch.isfinite(prediction).all():
            raise ValueError('Full-batch generation shape or finite check failed')
    report = {'checked_at': now(), 'causal_prefix_exact': True, 'future_targets_do_not_change_inputs': True,
              'stochastic_checkpoint_next_update_exact': True, 'full20_and40_batch_fit': True,
              'batch_sites': CFG['batch_sites'], 'parameters_per_arm': sum(p.numel() for p in model.parameters()),
              'cuda_peak_GiB': torch.cuda.max_memory_allocated()/2**30,
              'attention_layers': 0, 'official_EcoDiffusion_replication': False}
    write_json(SUITE/'preflight_checks.json', report)
    progress('engineering_checks_complete', **report)
    del model, opt, other, other_opt, inputs, clean, expected, saved, values, targets, prediction
    gc.collect(); torch.cuda.empty_cache()


def fit(name, years, seed, arms):
    root = SUITE/'models'/name; root.mkdir(parents=True, exist_ok=True)
    if (root/'metrics.json').exists(): return read_json(root/'metrics.json')
    stats_path = CFG['early_stats'] if years == 20 else str(Path(CFG['cache'])/'stats.npz')
    stats = dict(np.load(stats_path, allow_pickle=False))
    shutil.copy2(stats_path, root/'normalization.npz')
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    original = AnnualModel().cuda()
    models = {arm: copy.deepcopy(original) for arm in arms}; del original
    opts = {arm: optimizer(model) for arm, model in models.items()}
    identity = {'config': sha256(SUITE/'config.json'), 'source': sha256(SUITE/'source_sha256.json'),
                'stats': sha256(stats_path), 'seed': seed, 'years': years, 'arms': arms}
    history = []; best = {arm: float('inf') for arm in arms}; stale = {arm: 0 for arm in arms}
    sums = {arm: 0. for arm in arms}; epoch = 1; offset = 0; next_epoch = 1
    if (root/'last.pt').exists():
        saved = torch.load(root/'last.pt', map_location='cuda', weights_only=True)
        if saved['identity'] != identity: raise ValueError('Resume identity differs')
        for arm in arms:
            models[arm].load_state_dict(saved['models'][arm]); opts[arm].load_state_dict(saved['optimizers'][arm])
        epoch, offset, history, best, stale, sums = [saved[key] for key in ('epoch', 'offset', 'history', 'best', 'stale', 'sums')]
        torch.set_rng_state(saved['rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        next_epoch = epoch
        del saved
    ratio = torch.as_tensor(stats['y_std'][:2]/SCALE, device='cuda', dtype=torch.float32)
    train, val, held = (historical(split) for split in ('train', 'val', 'holdout'))

    def checkpoint(e, o):
        save_torch(root/'last.pt', {'identity': identity, 'models': {a: m.state_dict() for a, m in models.items()},
            'optimizers': {a: op.state_dict() for a, op in opts.items()}, 'epoch': e, 'offset': o,
            'history': history, 'best': best, 'stale': stale, 'sums': sums,
            'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})

    try:
        if not all(stale[a] >= CFG['patience'] for a in arms):
            for epoch in range(epoch, CFG['epochs']+1):
                next_epoch = epoch; started = time.monotonic(); then = started; saved_at = started; initial_offset = offset
                order = np.random.default_rng(seed+epoch).permutation(52814)
                for first in range(offset, 52814, CFG['batch_sites']):
                    stop = min(first+CFG['batch_sites'], 52814)
                    inputs, clean, _ = cuda(batch(train, order[first:stop], stats, years))
                    for arm, model in models.items():
                        loss, _ = step(model, opts[arm], inputs, clean, arm, ratio)
                        sums[arm] += loss*(stop-first)
                    offset = stop
                    if time.monotonic()-saved_at >= CFG['checkpoint_seconds']:
                        checkpoint(epoch, offset); saved_at = time.monotonic()
                    if first == initial_offset or time.monotonic()-then > 25:
                        progress('training', fit=name, years=years, epoch=epoch, sites_seen=offset,
                                 trajectories_seen=offset*15, expected_trajectories=792210, arms=arms,
                                 elapsed_seconds=time.monotonic()-started)
                        then = time.monotonic()
                if offset != 52814: raise ValueError('Incomplete full-site epoch')
                checkpoint(epoch, offset); scores = {}
                for arm, model in models.items():
                    _, score = evaluate(model, arm, val, stats, years, 0, root, 'validation')
                    scores[arm] = score
                    if score['score'] < best[arm]-CFG['min_delta']:
                        best[arm] = score['score']; stale[arm] = 0
                        save_torch(root/('best_'+arm+'.pt'), {'model': model.state_dict(), 'identity': identity,
                                   'epoch': epoch, 'validation': score})
                    else: stale[arm] += 1
                item = {'epoch': epoch, 'train_sites': 52814, 'train_trajectories': 792210, 'years': years,
                        'loss': {a: sums[a]/52814 for a in arms}, 'validation': scores,
                        'best': best.copy(), 'stale': stale.copy(), 'seconds': time.monotonic()-started}
                history.append(item); write_json(root/'history.json', history)
                for op in opts.values():
                    for group in op.param_groups: group['lr'] *= CFG['lr_decay']
                offset = 0; next_epoch = epoch+1; sums = {a: 0. for a in arms}; checkpoint(next_epoch, 0)
                progress('epoch_complete', fit=name, years=years, epoch=epoch, validation={a: scores[a]['score'] for a in arms},
                         stale=stale, epoch_seconds=item['seconds'], train_trajectories=792210)
                if all(stale[a] >= CFG['patience'] for a in arms): break
        results = {}
        for arm, model in models.items():
            saved = torch.load(root/('best_'+arm+'.pt'), map_location='cuda', weights_only=True)
            model.load_state_dict(saved['model'])
            labels = [('validation', val, 0), ('historical_check', held, 0)]
            if years == 20: labels += [('late_validation', val, 20), ('late_historical_check', held, 20)]
            scores = {}
            for label, data, start in labels:
                _, scores[label] = evaluate(model, arm, data, stats, years, start, root, label, save=True)
            results[arm] = {'best_epoch': saved['epoch'], 'evaluations': scores,
                            'model_sha256': sha256(root/('best_'+arm+'.pt'))}
        record = {'finished_at': now(), 'name': name, 'years': years, 'seed': seed, 'epochs': len(history),
                  'all_epochs_full_sites_ages': True, 'late_used_for_checkpoint_selection': False,
                  'identity': identity, 'results': results}
        write_json(root/'metrics.json', record)
        return record
    except BaseException:
        checkpoint(next_epoch, offset)
        raise
    finally:
        models.clear(); opts.clear(); gc.collect(); torch.cuda.empty_cache()


def beats_old(score, baseline):
    return bool(score['score'] <= baseline['score']*.9 and
                all(score[target] <= baseline[target]*1.02 for target in ('height_mse', 'agb_mse')))


def candidate_gate(record, kind):
    root = SUITE/'models'/record['name']
    from v34_finalize import frozen
    comparisons = {}; passed = {'single': True, 'fixed_half': True}
    for split, label, window in [('val', 'validation', 'validation'), ('holdout', 'historical_check', 'historical_check')]:
        prediction = np.load(root/(kind+'_'+label+'_endpoint.npy'), mmap_mode='r')
        truth = np.load(Path(CFG['cache'])/(split+'_target.npy'), mmap_mode='r')
        old_relative = 'gru_history40_seed20261026/profile_'+window+'_trajectory.npy'
        old_path = Path(CFG['old_full_archive'])/old_relative
        if sha256(old_path) != read_json(Path(CFG['old_full_archive'])/'manifest.json')['files'][old_relative]:
            raise ValueError('Old GRU comparison prediction changed')
        old = np.load(old_path, mmap_mode='r')
        old = np.maximum(np.asarray(old[:, -1], dtype='float64'), 0.)
        baseline = frozen(CFG, split)
        values = {'old_gru_seed20261026': metric(old, truth), 'benchmark0085': metric(baseline, truth),
                  'single': metric(prediction, truth), 'fixed_half': metric(.5*prediction+.5*baseline, truth)}
        expected = .005042194592 if split == 'val' else .009685129703
        if abs(values['benchmark0085']['score']-expected) > 1e-7:
            raise ValueError('Frozen baseline reconstruction mismatch')
        for candidate, reference in [('single', 'old_gru_seed20261026'), ('fixed_half', 'benchmark0085')]:
            passed[candidate] &= (values[candidate]['score'] <= values[reference]['score']*.95 and
                                  all(values[candidate][target] <= values[reference][target]*1.02 for target in ('height_mse', 'agb_mse')))
        comparisons[split] = values
    return {'comparisons': comparisons, 'passed': passed, 'not_significance_or_public_score_guarantee': True}


def finalize_candidates(record, kind, gate):
    if not any(gate['passed'].values()): return {}
    root = SUITE/'models'/record['name']; stats = dict(np.load(root/'normalization.npz', allow_pickle=False))
    # Verify the full frozen reference and initial cache before future inference.
    manifest = read_json(Path(CFG['best_archive'])/'manifest.json')['files']
    for relative, expected in manifest.items():
        if sha256(Path(CFG['best_archive'])/relative) != expected: raise ValueError('Frozen baseline file changed')
    initial_hash = read_json(Path(CFG['derived_suite'])/'derived_sha256.json')['future_initial.npy']
    if sha256(Path(CFG['derived'])/'future_initial.npy') != initial_hash: raise ValueError('Future initial cache changed')
    model = AnnualModel().cuda()
    state = torch.load(root/('best_'+kind+'.pt'), map_location='cuda', weights_only=True)
    if sha256(root/('best_'+kind+'.pt')) != record['results'][kind]['model_sha256']: raise ValueError('Best checkpoint changed')
    model.load_state_dict(state['model'])
    data = sources(CFG, 'future')
    prediction, distribution = evaluate(model, kind, data, stats, 40, 0, root, 'future', save=True)
    # An exact repeat from disk catches stochastic sampling/config/order drift.
    again = AnnualModel().cuda(); again.load_state_dict(torch.load(root/('best_'+kind+'.pt'), map_location='cuda', weights_only=True)['model'])
    left, _, _ = cuda(batch(data, np.arange(CFG['batch_sites']), stats, 40))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        generators = [torch.Generator(device='cuda').manual_seed(CFG['sampling_seed']) for _ in range(2)]
        first = model.predict(left, kind, generators[0], CFG['samples'], CFG['sampling_steps'])
        second = again.predict(left, kind, generators[1], CFG['samples'], CFG['sampling_steps'])
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    from v34_finalize import frozen
    candidates = {'single': prediction, 'fixed_half': .5*prediction+.5*frozen(CFG, 'future')}
    files = {}
    for name, values in candidates.items():
        if not gate['passed'][name]: continue
        path = SUITE/'提交候选'/('CarbonGlobe_P2_'+kind+'_'+name+'_CG52814_R2initial_nonnegative.csv')
        files[name] = checked_csv(path, values, Path(CFG['test_dir'])/'sample_submission.csv')
        files[name].update(checkpoint_reload_exact=True, public_score=None, empirical_initial_inverse_officially_confirmed=False,
                           future_distribution={scenario: {'mean_scaled': values[index*92565:(index+1)*92565].mean(0).tolist(),
                               'zero_fraction': (values[index*92565:(index+1)*92565] == 0).mean(0).tolist()}
                               for index, scenario in enumerate(('ssp126', 'ssp585'))})
    return {'files': files, 'raw_prediction_distribution': distribution}


def archive(result):
    release = Path(CFG['release'])
    release.mkdir(parents=True, exist_ok=True)
    for file in sorted(SUITE.rglob('*')):
        if not file.is_file(): continue
        relative = file.relative_to(SUITE)
        if relative.parts[0] in ('logs', 'runtime_cache') or file.name.endswith('.tmp') or file.name in ('last.pt', '工程检查断点.pt'):
            continue
        destination = release/relative; destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(file, destination)
    completed_state = read_json(SUITE/'state.json')
    completed_state.update(status='complete', finished_at=result['finished_at'], full40_trained=result['full40_trained'])
    write_json(release/'state.json', completed_state)
    hashes = {file.relative_to(release).as_posix(): sha256(file) for file in release.rglob('*') if file.is_file() and file.name != 'manifest.json'}
    write_json(release/'manifest.json', {'created_at': now(), 'files': hashes, 'uploaded': False})
    for relative, expected in hashes.items():
        if sha256(release/relative) != expected: raise ValueError('Archive verification failed')
    return str(release)


def run():
    torch.set_num_threads(CFG['torch_threads'])
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    before = validate_inputs(); engineering_checks()
    early = fit('early20_seed20261031', 20, 20261031, ['direct', 'diffusion'])
    old = read_json(Path(CFG['reference_gru'])/'metrics.json')['results']['profile']['late_historical_check']['endpoint']['nonnegative']
    direct = early['results']['direct']['evaluations']['late_historical_check']
    diffusion = early['results']['diffusion']['evaluations']['late_historical_check']
    diffusion_pass = beats_old(diffusion, old) and diffusion['score'] <= direct['score']*.95
    direct_pass = beats_old(direct, old)
    decision = {'decided_at': now(), 'old_gru_late_reference': old, 'direct': direct, 'diffusion': diffusion,
                'diffusion_full40_gate': bool(diffusion_pass), 'direct_repeat_gate': bool(direct_pass),
                'gate_registered_before_fit': True, 'late_is_previously_inspected_historical_data': True}
    write_json(SUITE/'跨时期分支判断.json', decision)
    chosen = None
    if diffusion_pass:
        chosen = 'diffusion'
    elif direct_pass:
        repeat = fit('early20_direct_repeat_seed20261101', 20, 20261101, ['direct'])
        repeat_score = repeat['results']['direct']['evaluations']['late_historical_check']
        decision['direct_repeat'] = repeat_score
        if beats_old(repeat_score, old): chosen = 'direct'
    result = {'finished_at': None, 'P1_failed_branch': True, 'early20': early, 'decision': decision,
              'selected_for_full40': chosen, 'full40_trained': False, 'public_score': None,
              'automatic_submission': False, 'candidate_files': {}}
    if chosen is not None:
        progress('full40_gate_passed', chosen=chosen, years=40)
        full = fit('history40_'+chosen+'_seed20261026', 40, 20261026, [chosen])
        gate = candidate_gate(full, chosen)
        write_json(SUITE/'提交候选门槛.json', gate)
        result.update(full40_trained=True, full40=full, candidate_gate=gate,
                      candidate_files=finalize_candidates(full, chosen, gate))
    preserve(before); result['finished_at'] = now(); result['archive'] = CFG['release']
    write_json(SUITE/'完整流程结果.json', result)
    lines = ['# P2年度条件生成结果', '', '完成时间：'+result['finished_at'], '',
             '论文启发的无注意力改编，包含直接预测对照；不是EcoDiffusion官方复现。', '',
             '| 后20年历史检查 | 总MSE | 树高MSE | AGB MSE |', '|---|---:|---:|---:|']
    for label, score in [('旧GRU', old), ('直接预测', direct), ('条件生成四次均值', diffusion)]:
        lines.append(f"| {label} | {score['score']:.8f} | {score['height_mse']:.8f} | {score['agb_mse']:.8f} |")
    lines += ['', '是否训练40年：'+str(result['full40_trained']),
              '跨时期未通过时按协议停止，不能把20年实验称为40年全量模型。',
              '每个完整轮次包含全部52,814站点与15林龄。历史留出集已多次查看，不是新的盲测。',
              '公开分数未知。保留0.085版本，不自动上传或提交。', '']
    (SUITE/'实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    archive(result)
    progress('complete', full40_trained=result['full40_trained'], selected=chosen, archive=result['archive'])
    return result


def main():
    state = {'started_at': now(), 'pid': os.getpid(), 'status': 'running', 'suite': str(SUITE),
             'automatic_submission': False, 'full40_conditional_on_registered_gate': True}
    write_json(SUITE/'state.json', state)
    kernel = ctypes.windll.kernel32
    kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel.SetThreadExecutionState.restype = ctypes.c_uint
    kernel.SetThreadExecutionState(0x80000001)
    try:
        result = run(); state.update(status='complete', finished_at=now(), full40_trained=result['full40_trained'])
    except BaseException:
        state.update(status='failed', finished_at=now(), error=traceback.format_exc())
        (SUITE/'error.txt').write_text(state['error'], encoding='utf-8')
        raise
    finally:
        write_json(SUITE/'state.json', state)
        pointer = read_json(POINTER); pointer.update(status=state['status'], finished_at=state['finished_at'])
        if 'full40_trained' in state: pointer['full40_trained'] = state['full40_trained']
        write_json(POINTER, pointer); kernel.SetThreadExecutionState(0x80000000)
        if state['status'] == 'failed': notice = 'P2任务异常，日志与已保存断点保留，请检查任务状态。'
        elif state['full40_trained']: notice = 'P2完整40年训练及检查完成，请查看实验报告。'
        else: notice = 'P2跨时期实验完成，未达到40年训练门槛；已保存结果，请查看报告。'
        (SUITE/'完成通知.txt').write_text(now()+'\n'+notice, encoding='utf-8')
        helper = SUITE/'notice.py'
        helper.write_text('import ctypes,sys\nctypes.windll.user32.MessageBoxW(None,sys.argv[1],"CarbonGlobe P2",0x40)\n', encoding='utf-8')
        subprocess.Popen([str(Path(CFG['project'])/'.venv/Scripts/pythonw.exe'), '-B', str(helper), notice],
                         creationflags=subprocess.CREATE_NO_WINDOW)


if __name__ == '__main__': main()
