"""One full-site cross-age attention network with target-specific input views."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser()
parser.add_argument('--suite', type=Path, required=True)
parser.add_argument('--operation', choices=['check', 'train'], required=True)
ARGS = parser.parse_args()
SUITE = ARGS.suite.resolve()
sys.path.insert(0, str(SUITE/'source_snapshot'))
import numpy as np
import torch
from torch import nn
import v33_worker as trees
from v32_features import INTERPOLATION
from v32_worker import (AGES, SCALE, COUNTS, read_json, write_json, sha256, now,
    endpoint, distribution, progress, checked_csv, replace_retry)


class AgeBranch(nn.Module):
    def __init__(self, mode, cfg):
        super().__init__()
        self.channels = [0, 1] if mode in ['F0', 'F4'] else list(range(7))
        self.use_references = mode in ['F2', 'F4']
        d = cfg['d_model']
        self.token = nn.Linear(len(self.channels)+1, d)
        layer = nn.TransformerEncoderLayer(d, cfg['heads'], cfg['feedforward'], cfg['dropout'],
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg['layers_each_target'], enable_nested_tensor=False,
                                              norm=nn.LayerNorm(d))
        self.local = nn.Sequential(nn.Linear(8+(28 if self.use_references else 0), d), nn.GELU(), nn.LayerNorm(d))
        self.output = nn.Sequential(nn.Linear(3*d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, climate, initial, refs, age):
        token = self.token(torch.cat([initial[:, :, self.channels], age], dim=-1))
        code = self.encoder(token+climate[:, None])
        own = [initial, age]+([refs] if self.use_references else [])
        local = self.local(torch.cat(own, dim=-1))
        return self.output(torch.cat([code, local, climate[:, None].expand(-1, 15, -1)], dim=-1)).squeeze(-1)


class AgeAttention(nn.Module):
    def __init__(self, modes, cfg):
        super().__init__()
        self.climate = nn.Sequential(nn.Linear(408, cfg['feedforward']), nn.GELU(),
            nn.Linear(cfg['feedforward'], cfg['d_model']), nn.LayerNorm(cfg['d_model']))
        self.branches = nn.ModuleList([AgeBranch(mode, cfg) for mode in modes])
        self.register_buffer('age_codes', torch.tensor(np.log1p(AGES)/np.log1p(500), dtype=torch.float32)[:, None])

    def forward(self, climate, initial, refs, base, age_codes=None):
        climate = self.climate(climate)
        age = (self.age_codes if age_codes is None else age_codes)[None].expand(len(initial), -1, -1)
        delta = torch.stack([branch(climate, initial, refs, age) for branch in self.branches], dim=-1)
        # Keep the residual anchor in float32, outside the BF16 linear head output.
        return base.float()+delta.float()


def verify_source():
    index = read_json(SUITE/'neural_source_sha256.json')
    for relative, expected in index.items():
        if sha256(SUITE/'neural_source'/relative) != expected:
            raise ValueError('Neural implementation changed after registration')


def settings(cfg):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required; CPU fallback disabled')
    torch.set_num_threads(cfg['torch_threads'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)


def save_pt(path, item):
    temp = Path(path).with_suffix('.pt.tmp')
    torch.save(item, temp)
    replace_retry(temp, path)


def normalizer(cfg):
    root = SUITE/'neural'
    root.mkdir(exist_ok=True)
    path = root/'normalization.npz'
    if path.exists():
        info = read_json(root/'normalization_provenance.json')
        if sha256(path) != info['sha256']:
            raise ValueError('Neural normalization changed')
        return dict(np.load(path, allow_pickle=False))
    x = np.load(Path(cfg['cache'])/'train_features.npy', mmap_mode='r')
    n, mean, m2 = 0, np.zeros(408), np.zeros(408)
    for first in range(0, 52814, 256):
        sites = np.arange(first, min(first+256, 52814))
        block = np.asarray(x[sites*15, :408], dtype='float64')
        center = block.mean(axis=0)
        delta = center-mean
        m2 += ((block-center)**2).sum(axis=0)+delta**2*n*len(block)/(n+len(block))
        mean += delta*len(block)/(n+len(block))
        n += len(block)
    if n != 52814:
        raise ValueError('Incomplete training-only normalization')
    initial_stats = dict(np.load(Path(cfg['cache'])/'stats.npz', allow_pickle=False))
    site_std = np.sqrt(m2/n)
    active = site_std > np.maximum(1e-8, 1e-6*np.maximum(1., np.abs(mean)))
    monthly_floor = np.tile(initial_stats['x_std'], 3)
    values = {'climate_mean': mean.astype('float32'),
        'climate_std': np.maximum(np.maximum(site_std, monthly_floor), 1e-8).astype('float32'),
        'climate_active': active,
        'initial_mean': initial_stats['y_mean'], 'initial_std': initial_stats['y_std']}
    np.savez(path, **values)
    write_json(root/'normalization_provenance.json', {'created_at': now(), 'training_sites': n,
        'climate_fit': 'one408summary per training site, complete40year forcing',
        'initial_stats_source': str(Path(cfg['cache'])/'stats.npz'),
        'initial_stats_source_sha256': sha256(Path(cfg['cache'])/'stats.npz'),
        'climate_scaling_rule': 'max across-site summary std and same-variable training monthly std',
        'nearly_constant_summary_dimensions_zeroed': int((~active).sum()),
        'constant_rule_fit_training_only': True,
        'validation_or_future_stats_fit': False, 'sha256': sha256(path)})
    return values


def open_data(cfg, split):
    x, initial = trees.base.data(SUITE, cfg, split)
    y = None if split == 'future' else np.load(Path(cfg['cache'])/(split+'_target.npy'), mmap_mode='r')
    return {'x': x, 'initial': initial, 'y': y, 'sites': COUNTS[split]}


def batch(data, sites, stats):
    sites = np.asarray(sites, dtype='int64')
    raw = np.asarray(data['initial'][sites], dtype='float64')
    references = []
    for years in [20, 40]:
        low, high, weight = INTERPOLATION[years]
        left = raw[:, low]
        references.append(left+(raw[:, high]-left)*weight[None, :, None])
    initial_std = stats['initial_std']+1e-10
    ref = np.concatenate([(references[0]-stats['initial_mean'])/initial_std,
        (references[1]-stats['initial_mean'])/initial_std,
        (references[0]-raw)/initial_std, (references[1]-raw)/initial_std], axis=-1)
    climate = (np.array(data['x'][sites*15, :408])-stats['climate_mean'])/(stats['climate_std']+1e-10)
    climate *= stats['climate_active'][None]
    inputs = {'climate': climate.astype('float32'),
        'initial': ((raw-stats['initial_mean'])/initial_std).astype('float32'),
        'refs': ref.astype('float32'), 'base': (raw[:, :, :2]/SCALE).astype('float32')}
    if not all(np.isfinite(a).all() for a in inputs.values()):
        raise ValueError('Nonfinite neural input')
    inputs = {k: torch.as_tensor(v, device='cuda') for k, v in inputs.items()}
    truth = None
    if data['y'] is not None:
        rows = (sites[:, None]*15+np.arange(15)[None]).reshape(-1)
        truth = torch.as_tensor(np.array(data['y'][rows]).reshape(-1, 15, 2), device='cuda')
    return inputs, truth


@torch.inference_mode()
def evaluate(model, data, stats, nc, split):
    model.eval()
    p = np.empty((data['sites']*15, 2), dtype='float32')
    last = time.monotonic()
    for first in range(0, data['sites'], nc['evaluation_batch_sites']):
        stop = min(data['sites'], first+nc['evaluation_batch_sites'])
        inputs, _ = batch(data, np.arange(first, stop), stats)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            value = model(**inputs)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite neural output: '+split)
        p[first*15:stop*15] = value.float().cpu().numpy().reshape(-1, 2)
        if time.monotonic()-last >= 25:
            progress(SUITE, 'attention', 'evaluation', split=split, sites=stop,
                     cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            last = time.monotonic()
    score = None if data['y'] is None else endpoint(p, data['y'], np.tile(AGES, data['sites']))
    return p, score


def identity(cfg, modes):
    selected = read_json(SUITE/'tree_selection.json')
    semantic_selection = {'selected': selected['selected'], 'neural_input_modes': modes,
        'source_models': selected['selected_same_seed_metrics']['model_provenance']}
    return {'config_sha256': sha256(SUITE/'config.json'),
        'tree_selection_semantic_sha256': hashlib.sha256(json.dumps(semantic_selection, sort_keys=True).encode()).hexdigest(),
        'neural_source_index_sha256': sha256(SUITE/'neural_source_sha256.json'),
        'normalization_sha256': sha256(SUITE/'neural/normalization.npz'),
        'modes': modes, 'seed': cfg['neural']['seed']}


def check(cfg):
    verify_source()
    trees.verify_references(SUITE, cfg)
    nc = cfg['neural']
    settings(nc)
    selection = read_json(SUITE/'tree_selection.json')
    modes = selection['neural_input_modes']
    stats = normalizer(cfg)
    ident = identity(cfg, modes)
    previous = SUITE/'neural/runtime_checks.json'
    if previous.exists():
        if read_json(previous)['identity'] != ident:
            raise ValueError('Prior neural checks belong to another configuration')
        return
    train = open_data(cfg, 'train')
    inputs, truth = batch(train, np.arange(nc['batch_sites']), stats)
    model = AgeAttention(modes, nc).cuda()
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        before = model(**inputs)
    torch.testing.assert_close(before, inputs['base'], rtol=0, atol=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=nc['learning_rate'], weight_decay=nc['weight_decay'])
    def step(m, opt):
        m.train(); opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = m(**inputs)
            loss = torch.mean((p.float()-truth.float())**2)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), nc['grad_clip'])
        if not (torch.isfinite(loss).item() and torch.isfinite(norm).item()):
            raise ValueError('Nonfinite preflight loss or gradient')
        opt.step()
        return float(loss.item())
    loss = step(model, optimizer)
    probe = SUITE/'neural/runtime_check_state.pt'
    save_pt(probe, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})
    loaded = torch.load(probe, map_location='cuda', weights_only=True)
    restored = AgeAttention(modes, nc).cuda()
    restored.load_state_dict(loaded['model'])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=nc['learning_rate'], weight_decay=nc['weight_decay'])
    restored_optimizer.load_state_dict(loaded['optimizer'])
    model.eval(); restored.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        a, b = model(**inputs), restored(**inputs)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        permutation = torch.tensor([14, 0, 7, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8], device='cuda')
        permuted = {key: (value[:, permutation] if key in ['initial', 'refs', 'base'] else value) for key, value in inputs.items()}
        equivariant = restored(**permuted, age_codes=restored.age_codes[permutation])
        torch.testing.assert_close(equivariant, b[:, permutation], rtol=3e-3, atol=5e-4)
    torch.set_rng_state(loaded['torch_rng'].cpu()); torch.cuda.set_rng_state(loaded['cuda_rng'].cpu())
    step(model, optimizer)
    torch.set_rng_state(loaded['torch_rng'].cpu()); torch.cuda.set_rng_state(loaded['cuda_rng'].cpu())
    step(restored, restored_optimizer)
    maximum = 0.
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)
        maximum = max(maximum, float(torch.max(torch.abs(a-b)).item()))
    write_json(previous, {'checked_at': now(), 'identity': ident, 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(), 'bf16': True, 'batch_sites': nc['batch_sites'],
        'known_initial_only': True, 'zero_head_equals_scaled_persistence': True,
        'site_and_age_permutation_checked': True, 'unicode_checkpoint_roundtrip_exact': True,
        'optimizer_rng_resume_step_allclose': True, 'maximum_parameter_resume_difference': maximum,
        'finite_loss': loss, 'parameters': sum(p.numel() for p in model.parameters()),
        'cuda_peak_GiB': torch.cuda.max_memory_allocated()/2**30,
        'bounded_runtime_check_not_a_model_selection_experiment': True})
    # Formal training starts in a fresh process with its original seed, not these test weights.
    progress(SUITE, 'attention_check', 'complete', modes=modes,
        cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)


def train_model(cfg):
    verify_source()
    nc = cfg['neural']
    settings(nc)
    selection = read_json(SUITE/'tree_selection.json')
    modes = selection['neural_input_modes']
    stats = normalizer(cfg)
    ident = identity(cfg, modes)
    if read_json(SUITE/'neural/runtime_checks.json')['identity'] != ident:
        raise ValueError('Formal training requires matching runtime checks')
    root = SUITE/'neural'
    if (root/'metrics.json').exists():
        return
    model = AgeAttention(modes, nc).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=nc['learning_rate'], weight_decay=nc['weight_decay'])
    data, validation = open_data(cfg, 'train'), open_data(cfg, 'val')
    epoch_start, offset_start, seen, loss_sum = 1, 0, 0, 0.
    best, stale, history = {'score': float('inf'), 'epoch': 0}, 0, []
    elapsed_before = 0.
    last = root/'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cuda', weights_only=True)
        if saved['identity'] != ident:
            raise ValueError('Network checkpoint identity changed')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        epoch_start, offset_start, seen, loss_sum = [saved[k] for k in ['epoch', 'offset', 'sites_seen', 'loss_sum']]
        best, stale, history = saved['best'], saved['stale'], saved['history']
        elapsed_before = saved['elapsed_seconds']
        torch.set_rng_state(saved['torch_rng'].cpu()); torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    write_json(root/'protocol.json', {'created_at': now(), 'identity': ident, 'config': nc,
        'target_input_modes': modes, 'train_sites': 52814, 'all_ages': AGES.tolist(),
        'formal_trajectories_each_epoch': 792210, 'prediction': '40year endpoint, not annual trajectory',
        'tokens': '15known initial ages at same site', 'separate_target_attention_branches': True,
        'climate_context': '408summary from all40years; shared by same-site age tokens',
        'initial_state_normalization_fit_train_only': True, 'carbon_conservation_constraint': False,
        'historical_set_previously_inspected': True})
    def checkpoint(epoch, offset, n, total):
        save_pt(last, {'identity': ident, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'epoch': epoch, 'offset': offset, 'sites_seen': n, 'loss_sum': total,
            'best': best, 'stale': stale, 'history': history,
            'elapsed_seconds': elapsed_before+time.perf_counter()-started,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})
    if stale < nc['patience']:
        for epoch in range(epoch_start, nc['epochs']+1):
            tick = time.perf_counter()
            resumed = epoch == epoch_start and offset_start > 0
            if not resumed:
                seen, loss_sum = 0, 0.
            start = offset_start if resumed else 0
            initial_seen = seen
            order = np.random.default_rng(np.random.SeedSequence([nc['seed'], epoch])).permutation(52814)
            lr = nc['min_learning_rate']+.5*(nc['learning_rate']-nc['min_learning_rate'])*(1+math.cos(math.pi*(epoch-1)/nc['epochs']))
            for group in optimizer.param_groups:
                group['lr'] = lr
            model.train()
            accumulated = torch.tensor(loss_sum, device='cuda', dtype=torch.float64)
            report_at = save_at = time.monotonic()
            for offset in range(start, 52814, nc['batch_sites']):
                sites = order[offset:min(offset+nc['batch_sites'], 52814)]
                inputs, truth = batch(data, sites, stats)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    prediction = model(**inputs)
                    loss = torch.mean((prediction.float()-truth.float())**2)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), nc['grad_clip'])
                if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
                    raise ValueError('Nonfinite network loss or gradient')
                optimizer.step()
                seen += len(sites)
                accumulated.add_(loss.detach().double()*len(sites))
                if time.monotonic()-report_at >= 25:
                    estimate = (time.perf_counter()-tick)*52814/max(1, seen-initial_seen)
                    progress(SUITE, 'attention', 'training', epoch=epoch, sites_seen=seen,
                        trajectories_seen=seen*15, total_trajectories=792210,
                        estimated_epoch_seconds=estimate, best_score=None if not history else best['score'],
                        cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                    report_at = time.monotonic()
                if time.monotonic()-save_at >= nc['checkpoint_seconds']:
                    checkpoint(epoch, offset+len(sites), seen, float(accumulated.item()))
                    save_at = time.monotonic()
            if seen != 52814:
                raise ValueError('Incomplete full-site network epoch')
            predicted, vs = evaluate(model, validation, stats, nc, 'val')
            score = vs['nonnegative']['score']
            if score < best['score']-nc['min_delta']:
                best = {'score': score, 'epoch': epoch}
                stale = 0
                save_pt(root/'best.pt', {'identity': ident, 'state_dict': model.state_dict(),
                    'epoch': epoch, 'validation_MSE': score, 'modes': modes, 'model_config': nc})
                np.save(root/'val_raw_scaled.npy', predicted, allow_pickle=False)
            else:
                stale += 1
            record = {'epoch': epoch, 'sites_seen': seen, 'trajectories_seen': seen*15,
                'training_MSE': float(accumulated.item())/seen, 'validation': vs, 'learning_rate': lr,
                'seconds': time.perf_counter()-tick, 'best': best.copy(), 'stale': stale}
            history.append(record)
            write_json(root/'history.json', history)
            checkpoint(epoch+1, 0, 0, 0.)
            progress(SUITE, 'attention', 'epoch_complete', epoch=epoch, sites_seen=seen,
                validation_MSE=score, best_epoch=best['epoch'], best_score=best['score'],
                epoch_seconds=record['seconds'], cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            if stale >= nc['patience']:
                break
    saved = torch.load(root/'best.pt', map_location='cuda', weights_only=True)
    model.load_state_dict(saved['state_dict'])
    predicted, vs = evaluate(model, validation, stats, nc, 'val')
    np.testing.assert_allclose(predicted, np.load(root/'val_raw_scaled.npy'), rtol=1e-5, atol=1e-6)
    hp, hs = evaluate(model, open_data(cfg, 'holdout'), stats, nc, 'holdout')
    np.save(root/'holdout_raw_scaled.npy', hp, allow_pickle=False)
    fp, _ = evaluate(model, open_data(cfg, 'future'), stats, nc, 'future')
    np.save(root/'future_raw_scaled.npy', fp, allow_pickle=False)
    baseline = selection['selected_same_seed_metrics']['metrics']
    original = {'validation': baseline['val'], 'historical_check': baseline['holdout']}
    retention = trees.base.gate_item({'metrics': {'val': vs, 'holdout': hs}}, original)
    model_hash = sha256(root/'best.pt')
    candidates = []
    if retention['passed']:
        (SUITE/'提交候选').mkdir(exist_ok=True)
        candidates.append(checked_csv(SUITE/'提交候选/CarbonGlobe_V33_age_attention_seed26_CG52814_R2initial_nonnegative.csv',
            np.maximum(np.asarray(fp, dtype='float64'), 0.), Path(cfg['test_dir'])/'sample_submission.csv',
            {'purpose': '单个全量林龄注意力网络，尚无线上的成绩',
             'model_provenance': {'path': str(root/'best.pt'), 'sha256': model_hash},
             'input_modes': modes, 'retention_gate': retention, 'initial_R2_officially_confirmed': False}))
    result = {'completed_at': now(), 'full_training_completed': True, 'seed': nc['seed'],
        'train_sites': 52814, 'trajectories_each_epoch': 792210, 'input_modes': modes,
        'all_epochs_full_data': all(item['trajectories_seen'] == 792210 for item in history),
        'epochs_completed': len(history), 'best_epoch': best['epoch'], 'validation': vs, 'historical': hs,
        'retention_gate': retention, 'retention_baseline': 'selected targetwise tree single seed26',
        'model_sha256': model_hash, 'parameters': sum(p.numel() for p in model.parameters()),
        'normalization_sha256': sha256(root/'normalization.npz'), 'reload_verified': True,
        'cuda_peak_GiB': torch.cuda.max_memory_allocated()/2**30,
        'seconds': elapsed_before+time.perf_counter()-started,
        'future': {name: distribution(fp[i*92565:(i+1)*92565]) for i, name in enumerate(['ssp126', 'ssp585'])},
        'future_accuracy_estimated': False, 'candidates': candidates,
        'prediction_sha256': {name: sha256(root/name) for name in ['val_raw_scaled.npy', 'holdout_raw_scaled.npy', 'future_raw_scaled.npy']},
        'historical_previously_inspected': True, 'uploaded': False}
    if not result['all_epochs_full_data']:
        raise ValueError('A recorded network epoch omitted training data')
    write_json(root/'metrics.json', result)
    lines = ['# V3.3林龄注意力网络结果', '', f"完成时间：{result['completed_at']}。", '',
        '网络同时读取同站点15种林龄的已知初态，分别为树高和AGB学习林龄之间的联系；气候分支使用完整40年的408项摘要。输出第40年终点，不输出逐年轨迹。', '',
        f"树高/AGB输入模式：{modes}。每轮全部52,814站点和15林龄，共792,210条预测目标；完成{len(history)}轮，最佳第{best['epoch']}轮。", '',
        f"验证MSE={vs['nonnegative']['score']:.8f}；历史检查MSE={hs['nonnegative']['score']:.8f}。保留门槛通过：{retention['passed']}。", '',
        f"参数数：{result['parameters']:,}；PyTorch显存峰值{result['cuda_peak_GiB']:.2f}GB；实际训练与评估耗时{result['seconds']/60:.1f}分钟。", '',
        '归一化仅由训练数据拟合。林龄参考只用已知初态；所有验证站点均未训练。保留有符号生态输入；仅最终树高和AGB预测做非负处理，没有35米上限，也没有宣称加入碳守恒约束。', '',
        '源代码和输入模式固定后进行正式训练，没有根据公开分数调整参数。断点保留模型、优化器、随机状态及下一批位置，最佳权重已重新载入核对。', '',
        '这是一次新结构的完整检验；网络和树模型的容量不同，不能把误差变化单独归因于注意力机制。未来分布指标不是未来准确率。网络仅在达到预设门槛时生成第三份提交候选，没有自动上传。', '']
    (SUITE/'林龄注意力网络报告.md').write_text('\n'.join(lines), encoding='utf-8')
    progress(SUITE, 'attention', 'complete', epochs=len(history), best_epoch=best['epoch'],
        validation_MSE=vs['nonnegative']['score'], historical_MSE=hs['nonnegative']['score'],
        retention_passed=retention['passed'], cuda_peak_GiB=result['cuda_peak_GiB'])


def train(cfg):
    """Allow CPU-tree and GPU-network stages to overlap without duplicate networks."""
    from v32_queue import alive
    root = SUITE/'neural'
    root.mkdir(exist_ok=True)
    lock = root/'training.lock'
    waiting_since = time.monotonic()
    while True:
        if lock.exists():
            owner = int(lock.read_text(encoding='ascii'))
            if alive(owner):
                if time.monotonic()-waiting_since > 43200:
                    raise RuntimeError('An existing neural process is still active after12hours')
                time.sleep(5)
                continue
            lock.rename(root/f'training_stale_{owner}_{int(time.time())}.lockrecord')
        if (root/'metrics.json').exists():
            result = read_json(root/'metrics.json')
            if not result['full_training_completed'] or sha256(root/'best.pt') != result['model_sha256']:
                raise ValueError('Completed network artifacts changed')
            verify_source()
            return
        try:
            with lock.open('x', encoding='ascii') as stream:
                stream.write(str(os.getpid()))
            break
        except FileExistsError:
            continue
    try:
        train_model(cfg)
    finally:
        if lock.exists() and int(lock.read_text(encoding='ascii')) == os.getpid():
            lock.unlink()


if __name__ == '__main__':
    CFG = read_json(SUITE/'config.json')
    globals()[ARGS.operation](CFG)
