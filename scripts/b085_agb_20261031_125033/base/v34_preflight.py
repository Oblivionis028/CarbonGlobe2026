"""Meaningful pipeline checks, using training examples for optimizer updates only."""
from __future__ import annotations
import gc
from pathlib import Path
import sys
import time
import numpy as np
import torch
from v34_common import (sources, cpu_batch, cuda_batch, reference, tree_features, tree_arrays,
    progress, write_json, read_json, now, save_torch, sha256)
from v34_models import build_model
from v34_neural import setup, step


def run(cfg, suite):
    suite = Path(suite); stats = dict(np.load(suite/'normalization.npz', allow_pickle=False))
    setup(456789, cfg)
    d = sources(cfg, 'train'); a = np.array(d['initial'][:2])
    np.testing.assert_array_equal(reference(a, [0])[:, :, 0], a)
    # An exact reference-label target is permitted to have a negative residual.
    frozen_legacy = Path(__file__).resolve().parent/'legacy_v33'
    sys.path.insert(0, str(frozen_legacy if frozen_legacy.exists() else Path(cfg['project'])/'scripts/v33'))
    import v33_features
    x, ini, _ = tree_arrays(cfg, 'train')
    rows = np.array([0, 14, 15, 29])
    np.testing.assert_allclose(tree_features(x, ini, rows),
                               v33_features.make_features(x, ini, rows, 'F4'), rtol=1e-12, atol=1e-12)
    # Change supervision without changing initial state or forward inputs.
    mock = dict(d); mock['ids'] = d['ids'][:2]; mock['initial'] = a
    mock['y'] = np.array(d['y'][:2]); before, truth_before = cpu_batch(mock, np.arange(2), stats)
    mock['y'][:, :, 1:] += 123.
    after, truth_after = cpu_batch(mock, np.arange(2), stats)
    for key in before: np.testing.assert_array_equal(before[key], after[key])
    if np.array_equal(truth_before, truth_after): raise ValueError('Label perturbation did not alter truth')
    checks = {'year0_reference_identity': True, 'tree_F4_inputs_match_previous_implementation': True,
              'future_label_perturbation_cannot_change_inputs': True, 'models': {}}
    for kind in ('gru', 'attention'):
        setup(456789, cfg); torch.cuda.reset_peak_memory_stats(); started = time.monotonic()
        model = build_model(kind, cfg).cuda()
        # Nonzero output weights make the causality check substantive.
        torch.nn.init.normal_(model.head[-1].weight, std=.01)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], fused=True)
        inputs, truth = cuda_batch(cpu_batch(d, np.arange(2), stats))
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            p0 = model(**inputs)
            perturbed = dict(inputs); perturbed['climate'] = inputs['climate'].clone()
            perturbed['climate'][:, 20:] += 4.
            p1 = model(**perturbed)
            torch.testing.assert_close(p0[:, :, :20], p1[:, :, :20], rtol=0., atol=0.)
            swapped = {k: v.flip(0) for k, v in inputs.items()}
            torch.testing.assert_close(p0.flip(0), model(**swapped), rtol=2e-4, atol=2e-5)
        loss1, _ = step(model, optimizer, inputs, truth, kind)
        path = suite/('预检断点_'+kind+'.pt')
        save_torch(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})
        loss2, _ = step(model, optimizer, inputs, truth, kind)
        expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
        restore = build_model(kind, cfg).cuda()
        restored_opt = torch.optim.AdamW(restore.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], fused=True)
        state = torch.load(path, map_location='cuda', weights_only=True)
        restore.load_state_dict(state['model']); restored_opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'].cpu()); torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        loss2_restored, _ = step(restore, restored_opt, inputs, truth, kind)
        exact = all(torch.equal(expected[k], v) for k, v in restore.state_dict().items())
        if not exact: raise ValueError('Optimizer resume changed next parameter update: '+kind)
        if loss2 != loss2_restored: raise ValueError('Resume loss differs')
        del restore, restored_opt, state, expected
        large, large_truth = cuda_batch(cpu_batch(d, np.arange(cfg['batch_sites']), stats))
        loss_full, norm = step(model, optimizer, large, large_truth, kind)
        future = sources(cfg, 'future')
        extremes, _ = cuda_batch(cpu_batch(future, np.array([0, 6170, 6171, 12341]), stats))
        model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): value = model(**extremes)
        if not torch.isfinite(value).all(): raise ValueError('Nonfinite future preflight')
        checks['models'][kind] = {'causal_prefix_unchanged_exact': True, 'no_cross_site_attention': True,
            'unicode_checkpoint_optimizer_next_update_exact': exact, 'optimizer_steps_finite': True,
            'future_two_scenarios_finite': True, 'full_actual_batch_sites': cfg['batch_sites'],
            'full_actual_batch_trajectories': cfg['batch_sites']*15,
            'loss_initial': loss1, 'loss_full_batch': loss_full, 'gradient_norm': norm,
            'parameters': sum(p.numel() for p in model.parameters()),
            'cuda_peak_GiB': torch.cuda.max_memory_allocated()/2**30, 'seconds': time.monotonic()-started}
        progress(suite, 'preflight', kind+'_passed', checks=checks['models'][kind])
        del model, optimizer, inputs, truth, large, large_truth, extremes, value, p0, p1, swapped, perturbed
        gc.collect(); torch.cuda.empty_cache()
    checks.update(finished_at=now(), training_examples_only_for_updates=True, formal_training_started=False,
                  small_sample_model_selection=False, config_sha256=sha256(suite/'config.json'),
                  source_sha256=sha256(suite/'source_sha256.json'))
    write_json(suite/'preflight_checks.json', checks)
    progress(suite, 'preflight', 'complete', checks=checks)
    return checks
