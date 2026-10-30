"""Full-site, matched fixed/varied-origin GRUs. All source data remain read-only."""
from __future__ import annotations
import copy
import gc
import hashlib
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
from io_support import read_json, write_json, replace_retry
from annual_graph_optimization import annual_prediction
from carbonglobe.core import AGES, SCALE, SCENARIOS, now, sha256, source_fingerprint, metric
from carbonglobe.fullcg_data import open_stream, site_blocks
from carbonglobe.profile_data import initial_features, restore_future, endpoint, distribution
from carbonglobe.profile_gru import ProfileGRU, make_block, evaluate
from carbonglobe.v2 import matched_loss
from carbonglobe.data import zip_memmap

ARMS = ('fixed', 'varied')
ROWS = 52814 * 15


def progress(suite, phase, stage, **values):
    item = {'updated_at': now(), 'phase': phase, 'stage': stage, **values}
    write_json(Path(suite) / (phase + '_progress.json'), item)
    print(__import__('json').dumps(item, ensure_ascii=True), flush=True)


def save_pt(path, value):
    path = Path(path)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    replace_retry(temporary, path)


def settings(cfg):
    torch.set_num_threads(cfg['gru_threads'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU fallback is disabled')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable; do not silently change numerics')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])


def stats_file(suite, years):
    return Path(suite) / ('early20_normalization.npz' if years == 20 else 'normalization.npz')


def prepare(suite, cfg):
    suite = Path(suite)
    started = time.perf_counter()
    cache = Path(cfg['cache'])
    meta = read_json(cache / 'metadata.json')
    fingerprint, source_meta = source_fingerprint(cfg)
    assert fingerprint == meta['identity']['original_source_fingerprint']
    sets, verified = {}, {}
    for split, count in [('train', 52814), ('val', 338), ('holdout', 1000)]:
        for suffix in ['ids.npy', 'y.npy']:
            path = cache / (split + '_' + suffix)
            assert sha256(path) == meta['sha256'][path.name], str(path)
            verified[str(path)] = meta['sha256'][path.name]
        data = open_stream(cfg, cache, split)
        assert data['y'].shape == (count, 15, 41, 7)
        assert data['x'].shape == (54152, 40, 12, 136)
        assert all(not a.flags.writeable for a in data.values())
        assert len(data['ids']) == count and len(np.unique(data['ids'])) == count
        sets[split] = np.array(data['ids'])
        progress(suite, 'preparation', 'source_check', split=split, sites=count)
    assert len(np.unique(np.concatenate(list(sets.values())))) == 54152
    early = Path(cfg['early_stats'])
    norm_protocol = read_json(early.parents[2] / 'normalization/protocol.json')
    assert norm_protocol['cache_identity_hash'] == meta['identity_hash']
    assert norm_protocol['training_sites'] == 52814
    assert sha256(early) == norm_protocol['early_sha256']
    assert sha256(cache / 'stats.npz') == meta['sha256']['stats.npz']
    for original, destination in [(early, stats_file(suite, 20)),
                                   (cache / 'stats.npz', stats_file(suite, 40))]:
        if destination.exists():
            assert sha256(destination) == sha256(original)
        else:
            shutil.copy2(original, destination)
        with np.load(destination, allow_pickle=False) as stats:
            for key, width in [('x_mean', 136), ('x_std', 136), ('y_mean', 7), ('y_std', 7)]:
                assert stats[key].shape == (width,) and np.isfinite(stats[key]).all()
            assert (stats['x_std'] > 0).all() and (stats['y_std'] > 0).all()
    best = Path(cfg['reference_archive'])
    manifest = read_json(best / 'manifest.json')
    for rel, expected in manifest['files'].items():
        assert sha256(best / rel) == expected, rel
    future = {}
    for name in ['test_ssp126.npz', 'test_ssp585.npz', 'sample_submission.csv', 'sites_ssp.csv']:
        path = Path(cfg['test_dir']) / name
        st = path.stat()
        future[str(path)] = {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    sources = {p.relative_to(suite / 'source_snapshot').as_posix(): sha256(p)
               for p in sorted((suite / 'source_snapshot').rglob('*.py'))}
    write_json(suite / 'source_sha256.json', sources)
    write_json(suite / 'preservation_before.json', {
        'historical_fingerprint': fingerprint, 'historical_metadata': source_meta,
        'verified_cache_sha256': verified, 'future_metadata': future,
        'best_manifest_sha256': sha256(best / 'manifest.json'),
        'best_files': manifest['files'], 'early_statistics_provenance': norm_protocol})
    write_json(suite / 'preparation_checks.json', {
        'completed_at': now(), 'seconds': time.perf_counter() - started,
        'split_counts': {k: len(v) for k, v in sets.items()}, 'splits_disjoint': True,
        'source_arrays_readonly_memmap': True, 'original_cache_hashes_verified': True,
        'best0088_archive_hashes_verified': True, 'early_stats_train_first20_only': True,
        'full_stats_train40_only': True, 'normalization_recomputed': False,
        'new_ablation_figures': False, 'uploaded': False})


def source_preserved(suite, cfg, full_hash=False):
    before = read_json(Path(suite) / 'preservation_before.json')
    assert source_fingerprint(cfg)[0] == before['historical_fingerprint']
    for name, expected in before['future_metadata'].items():
        st = Path(name).stat()
        assert expected == {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    best = Path(cfg['reference_archive'])
    assert sha256(best / 'manifest.json') == before['best_manifest_sha256']
    if full_hash:
        for rel, expected in before['best_files'].items():
            assert sha256(best / rel) == expected
        for name, expected in before['verified_cache_sha256'].items():
            assert sha256(name) == expected
    return {'checked_at': now(), 'original_metadata_unchanged': True,
            'frozen_best_manifest_unchanged': True, 'full_hash_check': full_hash}


def window(data, positions, stats, start, years, device='cuda'):
    if start < 0 or years < 1 or start + years > 40:
        raise ValueError('Invalid chronological window')
    block = make_block(data, positions, stats, start, years, device=device)
    del block['control']
    return block


def shorten(block, years):
    return {k: (v[:, :years] if k in ['climate', 'truth'] else v) for k, v in block.items()}


def batch(block, rows):
    return ((block['climate'][rows // 15], block['profile'][rows],
             block['base'][rows], block['age'][rows]), block['truth'][rows])


def auxiliary_origin(seed, epoch, block, years):
    return int(np.random.default_rng(np.random.SeedSequence([seed, epoch, block, 831])).integers(1, years // 2 + 1))


def eager_dual(model, optimizer, main, auxiliary, predictions=None):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for weight, (inputs, truth) in zip([.75, .25], [main, auxiliary]):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(*inputs, 'anchored')
            loss = matched_loss(prediction, truth, .5)
        (weight * loss).backward()
        losses.append(loss.detach())
        if predictions is not None:
            predictions.append(prediction.detach().clone())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    total = .75 * losses[0] + .25 * losses[1]
    if not (torch.isfinite(total) & torch.isfinite(norm)).item():
        raise ValueError('Nonfinite dual-task gradient/loss')
    optimizer.step()
    return total, losses[0], losses[1], norm.detach()


class AnnualTask:
    """Capture one weighted annual backward; eager monthly encoder stays trainable."""
    def __init__(self, model, task, weight):
        self.model, self.weight = model, weight
        inputs, truth = task
        climate, initial, base, age = inputs
        self.n = len(truth)
        self.params = [*model.initial.parameters(), *model.annual.parameters(), *model.head.parameters()]
        self.initial, self.base, self.age, self.truth = [x.clone() for x in [initial, base, age, truth]]
        self.annual = torch.empty((self.n, truth.shape[1], 128), device='cuda',
                                  dtype=torch.float32, requires_grad=True)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            code, _ = model.monthly(climate.reshape(self.n * truth.shape[1], 12, 136))
            self.annual.copy_(code[:, -1].reshape_as(self.annual))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for p in self.params:
                    p.grad = None
                self.annual.grad = None
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    p = annual_prediction(model, self.annual, self.initial, self.base, self.age, 'anchored')
                    loss = matched_loss(p, self.truth, .5)
                (weight * loss).backward()
        torch.cuda.current_stream().wait_stream(stream)
        for p in self.params:
            p.grad = None
        self.annual.grad = None
        self.graph = torch.cuda.CUDAGraph()
        # Pools are intentionally separate: main gradients must survive auxiliary replay.
        with torch.cuda.graph(self.graph, stream=stream):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                self.prediction = annual_prediction(model, self.annual, self.initial, self.base, self.age, 'anchored')
                self.loss = matched_loss(self.prediction, self.truth, .5)
            (weight * self.loss).backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.gradients = [p.grad for p in self.params]
        self.annual_gradient = self.annual.grad

    def backward(self, task):
        inputs, truth = task
        climate, initial, base, age = inputs
        with torch.autocast('cuda', dtype=torch.bfloat16):
            code, _ = self.model.monthly(climate.reshape(self.n * truth.shape[1], 12, 136))
            annual = code[:, -1].reshape(self.n, truth.shape[1], 128)
        with torch.no_grad():
            self.annual.copy_(annual)
            self.initial.copy_(initial)
            self.base.copy_(base)
            self.age.copy_(age)
            self.truth.copy_(truth)
        for p, gradient in zip(self.params, self.gradients):
            p.grad = gradient
        self.annual.grad = self.annual_gradient
        self.graph.replay()
        annual.backward(self.annual_gradient)
        return self.loss.detach()


class DualSteps:
    def __init__(self, model, optimizer, batch_size, enabled=True):
        self.model, self.optimizer, self.n = model, optimizer, batch_size
        self.enabled, self.tasks = enabled, None

    def run(self, main, auxiliary):
        if not self.enabled or len(main[1]) != self.n:
            return eager_dual(self.model, self.optimizer, main, auxiliary)
        if self.tasks is None:
            self.tasks = [AnnualTask(self.model, main, .75), AnnualTask(self.model, auxiliary, .25)]
        self.optimizer.zero_grad(set_to_none=True)
        lm = self.tasks[0].backward(main)
        la = self.tasks[1].backward(auxiliary)
        for p, gm, ga in zip(self.tasks[0].params, self.tasks[0].gradients, self.tasks[1].gradients):
            p.grad = gm + ga
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        total = .75 * lm + .25 * la
        if not (torch.isfinite(total) & torch.isfinite(norm)).item():
            raise ValueError('Nonfinite dual-graph loss/gradient')
        self.optimizer.step()
        return total, lm, la, norm.detach()


def data_checks(suite, cfg):
    stats = dict(np.load(stats_file(suite, 20), allow_pickle=False))
    real = open_stream(cfg, cfg['cache'], 'train')
    pos = np.arange(3)
    fake = {'x': np.array(real['x'][real['ids'][pos]], copy=True),
            'y': np.array(real['y'][pos], copy=True), 'ids': np.arange(3)}
    tested = []
    for start, years in [(0, 20), (5, 10), (10, 10), (20, 20)]:
        a = window(fake, pos, stats, start, years, device='cpu')
        initial = fake['y'][:, :, start]
        features, base = initial_features(initial, stats, 'profile')
        np.testing.assert_array_equal(a['profile'], features)
        np.testing.assert_array_equal(a['base'], base)
        np.testing.assert_array_equal(a['age'], np.tile(AGES + start, 3))
        expected = (fake['y'][:, :, start+1:start+years+1, :2].reshape(-1, years, 2) / SCALE).astype('float32')
        np.testing.assert_array_equal(a['truth'], expected)
        climate = (fake['x'][:, start:start+years] - stats['x_mean']) / (stats['x_std'] + 1e-10)
        np.testing.assert_array_equal(a['climate'], climate)
        changed = {**fake, 'y': fake['y'].copy()}
        changed['y'][:, :, start+1:] += 123.
        b = window(changed, pos, stats, start, years, device='cpu')
        for key in ['climate', 'profile', 'base', 'age']:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        assert not torch.equal(a['truth'], b['truth'])
        tested.append([start, years])
    a = window(fake, pos, stats, 0, 20, device='cpu')
    late = {'x': fake['x'].copy(), 'y': fake['y'].copy(), 'ids': fake['ids']}
    late['x'][:, 20:] += 10000.
    late['y'][:, :, 21:] += 10000.
    b = window(late, pos, stats, 0, 20, device='cpu')
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    # Moving the auxiliary origin may change its initial state, never the main task.
    for years in [20, 40]:
        blocks = list(site_blocks(52814, cfg['training_site_block'], cfg['seed'], 1))
        ids = np.concatenate(blocks)
        assert len(ids) == 52814 and len(np.unique(ids)) == 52814
        origins = [auxiliary_origin(cfg['seed'], 1, i, years) for i in range(len(blocks))]
        assert min(origins) >= 1 and max(origins) <= years // 2
        assert all(o + years // 2 <= years for o in origins)
    result = {'checked_at': now(), 'window_alignment_checks': tested,
              'own_and_15age_context_from_same_origin': True,
              'future_labels_do_not_change_window_inputs': True,
              'late20_changes_leave_early_pipeline_unchanged': True,
              'early_statistics_frozen_with_verified_first20_provenance': True,
              'main_window_built_separately_from_auxiliary': True,
              'full_site_epoch_coverage': 52814, 'main_and_auxiliary_rows_each': ROWS,
              'scientific_training': False}
    write_json(Path(suite) / 'data_integrity_check.json', result)


def gpu_checks(suite, cfg):
    settings(cfg)
    records = []
    for years in [20, 40]:
        stats = dict(np.load(stats_file(suite, years), allow_pickle=False))
        data = open_stream(cfg, cfg['cache'], 'train')
        b = window(data, np.arange(18), stats, 0, years)
        a = window(data, np.arange(18), stats, years // 4, years // 2)
        base = ProfileGRU().cuda()
        torch.nn.init.normal_(base.head[-1].weight, std=.01)
        graph_model, ref_model = copy.deepcopy(base), copy.deepcopy(base)
        opt = torch.optim.AdamW(graph_model.parameters(), lr=.0003, weight_decay=.0001)
        ropt = torch.optim.AdamW(ref_model.parameters(), lr=.0003, weight_decay=.0001)
        steps = DualSteps(graph_model, opt, cfg['batch_size'])
        max_delta = 0.
        for n in [256, 256, 146, 256]:
            rows = torch.arange(n, device='cuda')
            main, aux = batch(b, rows), batch(a, rows)
            got = steps.run(main, aux)
            reference_predictions = []
            ref = eager_dual(ref_model, ropt, main, aux, reference_predictions)
            if n == cfg['batch_size']:
                for capture, reference in zip(steps.tasks, reference_predictions):
                    torch.testing.assert_close(capture.prediction, reference, rtol=0, atol=0)
            for x, y in zip(got, ref):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            for p, q in zip(graph_model.parameters(), ref_model.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                max_delta = max(max_delta, float((p-q).abs().max()))
                for key, value in opt.state[p].items():
                    torch.testing.assert_close(value, ropt.state[q][key], rtol=0, atol=0)
        # A serialized optimizer/model must produce exactly the same next update.
        checkpoint = Path(suite) / f'check_resume_{years}.pt'
        save_pt(checkpoint, {'model': graph_model.state_dict(), 'optimizer': opt.state_dict()})
        new_model = ProfileGRU().cuda()
        new_opt = torch.optim.AdamW(new_model.parameters(), lr=.0003, weight_decay=.0001)
        restored = torch.load(checkpoint, map_location='cuda', weights_only=True)
        new_model.load_state_dict(restored['model'])
        new_opt.load_state_dict(restored['optimizer'])
        new_steps = DualSteps(new_model, new_opt, cfg['batch_size'])
        rows = torch.arange(256, device='cuda')
        got = steps.run(batch(b, rows), batch(a, rows))
        resumed = new_steps.run(batch(b, rows), batch(a, rows))
        for p, q in zip(graph_model.parameters(), new_model.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        for x, y in zip(got, resumed):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        records.append({'years': years, 'batch_sizes': [256, 256, 146, 256],
                        'graph_vs_eager_max_parameter_delta': max_delta,
                        'predictions_gradients_optimizer_exact': True,
                        'serialized_next_update_exact': True})
        del base, graph_model, ref_model, new_model, opt, ropt, new_opt, steps, new_steps
        del b, a, main, aux, got, ref, resumed, restored
        gc.collect()
        torch.cuda.empty_cache()
    write_json(Path(suite) / 'gpu_runtime_checks.json', {
        'checked_at': now(), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
        'records': records, 'weighted_tasks_one_optimizer_update': True,
        'scientific_training': False, 'ablation_figures': False})


@torch.inference_mode()
def future(models, cfg, suite, root, stats):
    arrays = {a: np.lib.format.open_memmap(root/(a+'_future_raw_scaled.npy'), mode='w+',
                                          dtype='float32', shape=(185130, 2)) for a in ARMS}
    for m in models.values():
        m.eval()
    last = time.perf_counter()
    for si, scenario in enumerate(SCENARIOS):
        path = Path(cfg['test_dir']) / ('test_'+scenario+'.npz')
        x, y = zip_memmap(path, 'test_x.npy'), zip_memmap(path, 'test_y0.npy')
        for first in range(0, 6171, cfg['evaluation_site_block']):
            stop = min(first+cfg['evaluation_site_block'], 6171)
            climate = np.array(x[first:stop], dtype='float32')
            climate -= stats['x_mean']
            climate /= stats['x_std'] + 1e-10
            initial = restore_future(y[first:stop])
            context, base = initial_features(initial, stats, 'profile')
            block = {k: torch.as_tensor(v, device='cuda') for k, v in {
                'climate': climate, 'profile': context, 'base': base,
                'age': np.tile(AGES, stop-first).astype('float32')}.items()}
            for offset in range(0, len(base), cfg['validation_batch_size']):
                rows = torch.arange(offset, min(offset+cfg['validation_batch_size'], len(base)), device='cuda')
                inputs = (block['climate'][rows//15], block['profile'][rows], block['base'][rows], block['age'][rows])
                for arm, m in models.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        p = m(*inputs, 'anchored')[:, -1]
                    assert torch.isfinite(p).all()
                    begin = si*92565 + first*15 + offset
                    arrays[arm][begin:begin+len(rows)] = p.float().cpu().numpy()
            if time.perf_counter()-last >= 25:
                progress(suite, 'history40', 'future_prediction', scenario=scenario, sites=stop)
                last = time.perf_counter()
        for array in arrays.values():
            array.flush()
    return {a: {s: distribution(p[i*92565:(i+1)*92565]) for i, s in enumerate(SCENARIOS)}
            for a, p in arrays.items()}


def run(suite, cfg, years):
    suite = Path(suite)
    phase = 'early20' if years == 20 else 'history40'
    root = suite / phase
    root.mkdir(exist_ok=True)
    if (root / 'metrics.json').exists():
        return read_json(root / 'metrics.json')
    settings(cfg)
    check = read_json(suite / 'checks_complete.json')
    assert check['source_manifest_sha256'] == sha256(suite / 'source_sha256.json')
    for rel, digest in read_json(suite / 'source_sha256.json').items():
        assert sha256(suite / 'source_snapshot' / rel) == digest
    started = time.perf_counter()
    stats = dict(np.load(stats_file(suite, years), allow_pickle=False))
    base = ProfileGRU(cfg['monthly_hidden'], cfg['annual_hidden']).cuda()
    models = {'fixed': base, 'varied': copy.deepcopy(base)}
    for p, q in zip(models['fixed'].parameters(), models['varied'].parameters()):
        assert torch.equal(p, q)
    opts = {a: torch.optim.AdamW(m.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
            for a, m in models.items()}
    history, best, stale = [], {}, {a: 0 for a in ARMS}
    e0, b0, o0, seen = 1, 0, 0, 0
    sums = {a: [0., 0., 0.] for a in ARMS}
    identity = {'config_sha256': sha256(suite/'config.json'), 'phase': phase,
                'source_manifest_sha256': sha256(suite/'source_sha256.json'),
                'normalization_sha256': sha256(stats_file(suite, years))}
    if (root/'last.pt').exists():
        old = torch.load(root/'last.pt', map_location='cuda', weights_only=True)
        assert old['identity'] == identity
        for a in ARMS:
            models[a].load_state_dict(old['models'][a])
            opts[a].load_state_dict(old['optimizers'][a])
        history, best, stale = old['history'], old['best'], old['stale']
        e0, b0, o0, seen = [old[k] for k in ['epoch', 'block', 'offset', 'seen']]
        sums = old['sums']
        torch.set_rng_state(old['torch_rng'].cpu())
        torch.cuda.set_rng_state(old['cuda_rng'].cpu())
        del old
    train, val = [open_stream(cfg, cfg['cache'], s) for s in ['train', 'val']]
    assert len(train['ids']) == 52814
    write_json(root/'protocol.json', {'created_at': now(), 'phase': phase, 'arms': list(ARMS),
        'train_sites': 52814, 'ages': 15, 'main_trajectories_per_epoch': ROWS,
        'auxiliary_trajectories_per_epoch': ROWS, 'main_years': years, 'auxiliary_years': years//2,
        'fixed_auxiliary_origin': 0, 'varied_auxiliary_origin_inclusive': [1, years//2],
        'main_weight': .75, 'auxiliary_weight': .25, 'one_combined_update_per_batch': True,
        'paired_initial_weights_equal': True, 'both_use_15age_context': True,
        'selection': '338-site fitted-window endpoint MSE after final zero floor',
        'late20_evaluated_only_after_training': years == 20, 'stop': 'both stale 8 epochs or 60 epochs',
        'parameters_per_arm': sum(p.numel() for p in base.parameters()), 'identity': identity})
    steps = {a: DualSteps(m, opts[a], cfg['batch_size'], cfg['annual_cuda_graph']) for a, m in models.items()}
    torch.cuda.reset_peak_memory_stats()

    def checkpoint(epoch, block, offset, seen, sums):
        save_pt(root/'last.pt', {'identity': identity,
            'models': {a: m.state_dict() for a, m in models.items()},
            'optimizers': {a: o.state_dict() for a, o in opts.items()},
            'history': history, 'best': best, 'stale': stale, 'epoch': epoch,
            'block': block, 'offset': offset, 'seen': seen, 'sums': sums,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})

    try:
        if not (best and all(stale[a] >= cfg['patience'] for a in ARMS)):
            for epoch in range(e0, cfg['epochs']+1):
                tick = save_at = report_at = time.perf_counter()
                resume = epoch == e0 and (b0 > 0 or o0 > 0)
                if not resume:
                    seen, sums = 0, {a: [0., 0., 0.] for a in ARMS}
                initial_seen = seen
                accum = {a: torch.tensor(sums[a], dtype=torch.float64, device='cuda') for a in ARMS}
                for m in models.values():
                    m.train()
                for bi, positions in enumerate(site_blocks(52814, cfg['training_site_block'], cfg['seed'], epoch)):
                    if resume and bi < b0:
                        continue
                    main_block = window(train, positions, stats, 0, years)
                    origin = auxiliary_origin(cfg['seed'], epoch, bi, years)
                    varied_block = window(train, positions, stats, origin, years//2)
                    fixed_block = shorten(main_block, years//2)
                    order = np.random.default_rng(np.random.SeedSequence([cfg['seed'], epoch, bi])).permutation(len(positions)*15)
                    begin = o0 if resume and bi == b0 else 0
                    for offset in range(begin, len(order), cfg['batch_size']):
                        rows = torch.as_tensor(order[offset:offset+cfg['batch_size']], device='cuda')
                        main = batch(main_block, rows)
                        auxiliaries = {'fixed': batch(fixed_block, rows), 'varied': batch(varied_block, rows)}
                        for arm in ARMS:
                            losses = steps[arm].run(main, auxiliaries[arm])
                            for j in range(3):
                                accum[arm][j].add_(losses[j].double()*len(rows))
                        seen += len(rows)
                        current = time.perf_counter()
                        if current-report_at >= 25:
                            elapsed = current-tick
                            speed = (seen-initial_seen)/max(elapsed, 1e-6)
                            progress(suite, phase, 'training', epoch=epoch, seen=seen, total=ROWS,
                                best=best, validation_sites=338, auxiliary_origin=origin,
                                estimated_epoch_seconds=ROWS/max(speed, 1e-6),
                                rows_per_second=speed, allocated_MiB=torch.cuda.memory_allocated()/2**20,
                                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
                            report_at = current
                        if current-save_at >= cfg['checkpoint_interval_seconds']:
                            nb, no = bi, offset+len(rows)
                            if no >= len(order):
                                nb, no = bi+1, 0
                            checkpoint(epoch, nb, no, seen, {a: v.tolist() for a, v in accum.items()})
                            save_at = time.perf_counter()
                    del main_block, varied_block, fixed_block, main, auxiliaries, losses
                assert seen == ROWS, 'Incomplete full-data epoch'
                record = {'epoch': epoch, 'main_rows_each_arm': seen, 'auxiliary_rows_each_arm': seen,
                          'training_loss_total_main_aux': {a: (v/seen).tolist() for a, v in accum.items()}}
                for arm, m in models.items():
                    pred, scores = evaluate(m, 'profile', val, stats, cfg, 0, years)
                    score = scores['endpoint']['nonnegative']['score']
                    record[arm] = scores
                    if arm not in best or score < best[arm]['score']-cfg['min_delta']:
                        best[arm], stale[arm] = {'score': score, 'epoch': epoch}, 0
                        save_pt(root/('best_'+arm+'.pt'), {'state_dict': m.state_dict(), 'arm': arm,
                                'years': years, 'identity': identity})
                        np.save(root/(arm+'_validation_trajectory.npy'), pred, allow_pickle=False)
                    else:
                        stale[arm] += 1
                    for group in opts[arm].param_groups:
                        group['lr'] *= cfg['lr_decay']
                record['seconds'] = time.perf_counter()-tick
                history.append(record)
                write_json(root/'history.json', history)
                checkpoint(epoch+1, 0, 0, 0, {a: [0., 0., 0.] for a in ARMS})
                progress(suite, phase, 'epoch_complete', epoch=epoch, seconds=record['seconds'], best=best,
                         validation={a: record[a]['endpoint']['nonnegative']['score'] for a in ARMS})
                if all(stale[a] >= cfg['patience'] for a in ARMS):
                    break
        peak = torch.cuda.max_memory_allocated()/2**20
        del steps
        gc.collect()
        torch.cuda.empty_cache()
        progress(suite, phase, 'final_evaluation', best=best)
        held = open_stream(cfg, cfg['cache'], 'holdout')
        results = {}
        for arm, m in models.items():
            m.load_state_dict(torch.load(root/('best_'+arm+'.pt'), map_location='cuda', weights_only=True)['state_dict'])
            vp, vs = evaluate(m, 'profile', val, stats, cfg, 0, years)
            np.testing.assert_array_equal(vp, np.load(root/(arm+'_validation_trajectory.npy'), mmap_mode='r'))
            hp, hs = evaluate(m, 'profile', held, stats, cfg, 0, years)
            np.save(root/(arm+'_historical_check_trajectory.npy'), hp, allow_pickle=False)
            result = {'validation': vs, 'historical_check': hs, 'best_epoch': best[arm]['epoch'],
                      'model_sha256': sha256(root/('best_'+arm+'.pt')), 'reload_predictions_exact': True}
            if years == 20:
                for split, data in [('validation', val), ('historical_check', held)]:
                    p, s = evaluate(m, 'profile', data, stats, cfg, 20, 20)
                    np.save(root/(arm+'_late_'+split+'_trajectory.npy'), p, allow_pickle=False)
                    result['late_'+split] = s
            results[arm] = result
        if years == 40:
            for arm, summary in future(models, cfg, suite, root, stats).items():
                results[arm]['future'] = summary
        final = {'completed_at': now(), 'years': years, 'epochs_run': len(history), 'results': results,
                 'seconds_this_attempt': time.perf_counter()-started, 'peak_allocated_MiB': peak,
                 'source_preservation': source_preserved(suite, cfg), 'uploaded': False}
        write_json(root/'metrics.json', final)
        progress(suite, phase, 'complete', epochs_run=len(history), best=best)
        return final
    except Exception:
        (root/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        progress(suite, phase, 'failed', error=traceback.format_exc()[-1800:])
        raise


def paired_gate(suite):
    item = read_json(Path(suite)/'early20/metrics.json')['results']
    a, b = item['fixed'], item['varied']
    av, bv = [r['late_validation']['endpoint']['nonnegative'] for r in [a, b]]
    early_a, early_b = [r['validation']['endpoint']['nonnegative']['score'] for r in [a, b]]
    checks = {'late_total_reduction_at_least_3percent': bv['score'] <= .97*av['score'],
              'late_height_increase_at_most_5percent': bv['height_mse'] <= 1.05*av['height_mse'],
              'late_agb_increase_at_most_5percent': bv['agb_mse'] <= 1.05*av['agb_mse'],
              'early_total_increase_at_most_2percent': early_b <= 1.02*early_a}
    result = {'computed_at': now(), 'checks': checks, 'original_gate_passed': all(checks.values()),
              'fixed_late_MSE': av['score'], 'varied_late_MSE': bv['score'],
              'relative_late_MSE_reduction': 1.-bv['score']/av['score'],
              'controls_scheduling': False, 'execute_history40': True,
              'reason': 'User explicitly authorized all four models, regardless of gate.'}
    write_json(Path(suite)/'early20_comparison.json', result)
    return result


def report(suite, cfg):
    """Produce two matched candidates and numeric reports; no ablation figures."""
    import csv
    suite = Path(suite)
    early = read_json(suite/'early20/metrics.json')
    full = read_json(suite/'history40/metrics.json')
    gate = paired_gate(suite)
    best = Path(cfg['reference_archive'])
    benchmark = read_json(best/'benchmark.json')
    original = Path(benchmark['source_archive'])
    original_manifest = read_json(original/'manifest.json')['files']
    seeds = [20261026, 20261027, 20261028]
    sources = []

    def old_predictions(split):
        families = []
        for family in ['lgb', 'gru']:
            group = []
            for seed in seeds:
                directory = ('lgb_seed' if family == 'lgb' else 'gru_history40_seed')+str(seed)
                if split == 'future':
                    path = best/directory/'profile_future_raw_scaled.npy'
                    expected = read_json(best/'manifest.json')['files'][path.relative_to(best).as_posix()]
                else:
                    suffix = ({'val': 'profile_val_endpoint.npy', 'holdout': 'profile_holdout_endpoint.npy'}[split]
                              if family == 'lgb' else
                              {'val': 'profile_validation_trajectory.npy', 'holdout': 'profile_historical_check_trajectory.npy'}[split])
                    path = original/directory/suffix
                    expected = original_manifest[path.relative_to(original).as_posix()]
                digest = sha256(path)
                assert digest == expected
                p = np.load(path, mmap_mode='r', allow_pickle=False)
                assert not p.flags.writeable
                endpoint_pred = p[:, -1] if p.ndim == 3 else p
                assert np.isfinite(endpoint_pred).all()
                group.append(np.maximum(np.asarray(endpoint_pred, dtype='float64'), 0.))
                sources.append({'split': split, 'path': str(path), 'sha256': digest})
            families.append(group)
        return families

    def combinations(groups, split):
        lgb, gru = groups
        baseline = .5*np.mean(lgb, axis=0)+.5*np.mean(gru, axis=0)
        combos = {'baseline0088': baseline}
        for arm in ARMS:
            if split == 'future':
                path = suite/'history40'/(arm+'_future_raw_scaled.npy')
            else:
                path = suite/'history40'/(arm+('_validation_trajectory.npy' if split == 'val' else '_historical_check_trajectory.npy'))
            p = np.load(path, mmap_mode='r', allow_pickle=False)
            p = p[:, -1] if p.ndim == 3 else p
            replacement = np.maximum(np.asarray(p, dtype='float64'), 0.)
            assert replacement.shape == gru[0].shape and np.isfinite(replacement).all()
            combos[arm] = .5*np.mean(lgb, axis=0)+.5*np.mean([replacement, gru[1], gru[2]], axis=0)
        return combos

    fusion_scores = {}
    for split in ['val', 'holdout']:
        truth = np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r', allow_pickle=False)
        combos = combinations(old_predictions(split), split)
        ages = np.tile(AGES, 338 if split == 'val' else 1000)
        fusion_scores[split] = {a: endpoint(p, truth, ages) for a, p in combos.items()}
    combos = combinations(old_predictions('future'), 'future')
    sample = Path(cfg['test_dir'])/'sample_submission.csv'
    with sample.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['id', 'height', 'agb'] and len(rows) == 185131
    ids = [row[0] for row in rows[1:]]
    assert len(set(ids)) == len(ids) == 185130
    # The unchanged six members must still reproduce the scored file exactly.
    with (best/'candidates'/benchmark['filename']).open(encoding='utf-8', newline='') as stream:
        scored = list(csv.reader(stream))
    assert scored[0] == rows[0] and [r[0] for r in scored[1:]] == ids
    scored_array = np.array([[float(r[1]), float(r[2])] for r in scored[1:]], dtype='float64')
    np.testing.assert_array_equal(combos['baseline0088'], scored_array)
    output = suite/'提交候选'
    output.mkdir(exist_ok=True)
    candidates = {}
    for arm, label in [('fixed', 'A_fixed'), ('varied', 'B_varied')]:
        p = combos[arm]
        assert p.shape == (185130, 2) and np.isfinite(p).all() and (p >= 0).all()
        path = output/f'CarbonGlobe_V31_{label}_replace1_CG52814_R2initial_nonnegative.csv'
        temporary = path.with_suffix('.csv.tmp')
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(rows[0])
            for identifier, value in zip(ids, p):
                writer.writerow([identifier, repr(float(value[0])), repr(float(value[1]))])
        replace_retry(temporary, path)
        with path.open(encoding='utf-8', newline='') as stream:
            check = csv.reader(stream)
            assert next(check) == rows[0]
            count = 0
            for i, row in enumerate(check):
                assert len(row) == 3 and row[0] == ids[i]
                np.testing.assert_array_equal(np.array(row[1:], dtype='float64'), p[i])
                count += 1
        assert count == 185130
        candidates[arm] = {'path': str(path), 'sha256': sha256(path), 'rows': count,
            'columns_and_ID_order_checked': True, 'finite_nonnegative': True,
            'parsed_values_exact': True, 'scaled_once': True, 'public_score': None,
            'only_replaces_GRU_seed20261026': True}
    preservation = source_preserved(suite, cfg, full_hash=True)
    result = {'completed_at': now(), 'early20': early, 'history40': full,
              'early_comparison': gate, 'fusion_scores': fusion_scores,
              'candidates': candidates, 'baseline_future_reconstruction_exact': True,
              'frozen_prediction_sources': sources, 'preservation': preservation,
              'ablation_figures_created': False, 'uploaded': False}
    write_json(suite/'完整实验结果.json', result)
    lines = ['# V3.1四个全量GRU训练结果', '', f'完成时间：{now()}。', '',
        '四个模型均覆盖52,814个训练站点和15个初始林龄。20年与40年阶段分别比较固定起点、变化起点；两组都使用15林龄信息。', '',
        '按用户要求，无论20年门槛是否通过都完成40年阶段；本轮不补消融图，也不自动提交。', '',
        '| 模型 | 实际轮数 | 最佳轮次 | 338站点验证MSE | 1000站点历史MSE | 后20年验证MSE |',
        '|---|---:|---:|---:|---:|---:|']
    for years, data in [(20, early), (40, full)]:
        for arm in ARMS:
            r = data['results'][arm]
            v = r['validation']['endpoint']['nonnegative']['score']
            h = r['historical_check']['endpoint']['nonnegative']['score']
            late = f"{r['late_validation']['endpoint']['nonnegative']['score']:.6f}" if years == 20 else '不适用'
            name = f"{years}年{'固定' if arm == 'fixed' else '变化'}起点"
            lines.append(f"| {name} | {data['epochs_run']} | {r['best_epoch']} | {v:.6f} | {h:.6f} | {late} |")
    lines += ['', '## 只替换一个GRU成员的融合对照', '',
        '| 组合 | 338站点验证MSE | 1000站点历史MSE | 公开榜MSE |', '|---|---:|---:|---:|']
    for arm, name in [('baseline0088', '原封存组合'), ('fixed', '候选A：新固定起点成员'), ('varied', '候选B：新变化起点成员')]:
        v, h = [fusion_scores[s][arm]['nonnegative']['score'] for s in ['val', 'holdout']]
        public = '0.088（已确认）' if arm == 'baseline0088' else '尚未提交'
        lines.append(f'| {name} | {v:.6f} | {h:.6f} | {public} |')
    lines += ['', f"20年后期验证的MSE相对变化：{gate['relative_late_MSE_reduction']:.2%}；原门槛通过：{gate['original_gate_passed']}。",
        '', '上述历史集合此前已多次查看，不是新盲测。未来测试没有真值，预测范围和零值率不代表准确率；经验R2初态还原也未获官方公式确认。',
        '', '## 文件与核查', '',
        '两份候选位于“提交候选”目录，均为185,130行；列名、ID顺序、非负有限值、来源及尺度已核对。原0.088六成员预测与已评分CSV逐元素一致。', '',
        'LightGBM三个旧成员和GRU两个旧成员全部保留，家族权重各50%，只替换GRU的20261026成员。每个成员先处理最终负值再平均。', '',
        '原始数据只读、封存最佳版本哈希未变。源代码快照、配置、训练日志、最佳权重、恢复权重及完整预测均保留。没有创建消融图，没有上传文件。', '']
    (suite/'实验结果与候选说明.md').write_text('\n'.join(lines), encoding='utf-8')
    # Seal immutable scientific outputs; ongoing queue/progress publications stay outside.
    excluded = {'queue_state.json', '训练进度.md', 'supervisor.lock', 'sealed_manifest.json'}
    sealed = {p.relative_to(suite).as_posix(): sha256(p) for p in sorted(suite.rglob('*'))
              if p.is_file() and p.name not in excluded and not p.name.endswith('_progress.json')
              and p.suffix not in ['.log', '.tmp'] and p.name != 'last.pt'}
    write_json(suite/'sealed_manifest.json', {'created_at': now(), 'files': sealed,
               'original_sources_copied': False, 'uploaded': False})
    progress(suite, 'report', 'complete', candidates=2, figures_created=0)
