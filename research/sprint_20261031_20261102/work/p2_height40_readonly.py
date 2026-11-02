"""Forty-year inference audit of twenty-year fitted weights, never new training."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from diagnose_p2_agb_height import (CFG, ROOT, OUTPUT, SUITE, AnnualModel, SCALE,
    frozen, read, write_json, endpoint_summary, bootstrap, progress, sha256, now)
from v34_finalize import frozen as best0085


@torch.inference_mode()
def main():
    (OUTPUT/'树高40年推理_事前范围.md').write_text('''# 树高能否单独保留：40年只读推理

固定P2已训练20年的生成权重、4次/8步采样，对338验证与1,000历史检查站点输入全部40年环境。另比较纯林龄参考。0.085方案的AGB逐行保留，只替换树高。

不重新训练，不改变权重、初态处理或采样参数。20年权重的40年输出属于未训练跨度推理检查，不能称为40年全量训练模型。全部结果报告，不据此修改原P2通过条件，也不生成提交文件。

基准采用封存0.085方案的既有40年历史重建，读取的预测文件先核验历史封存哈希，重建MSE再核对。结果用于判断线索，不承诺未来公开榜表现。
''', encoding='utf-8')
    write_json(OUTPUT/'height40_probe_source.json', {'source': str(Path(__file__).resolve()), 'sha256': sha256(__file__), 'started_at': now()})
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    stats = dict(np.load(ROOT/'normalization.npz', allow_pickle=False))
    model = AnnualModel().cuda()
    model.load_state_dict(torch.load(ROOT/'best_diffusion.pt', map_location='cuda', weights_only=True)['model'])
    model.eval()
    previous = Path(CFG['project'])/'artifacts/releases/V34_complete_routes_20261031_024755'
    verified = read(previous/'preservation_before.json')['verified']
    old_manifest = read(Path(CFG['old_full_archive'])/'manifest.json')['files']
    result = {}
    for split, count, window, expected in [('val', 338, 'validation', .005042194592),
                                          ('holdout', 1000, 'historical_check', .009685129703)]:
        files = []
        for seed in CFG['seeds']:
            files += [Path(CFG['old_full_archive'])/f'lgb_seed{seed}'/('profile_'+split+'_endpoint.npy'),
                      Path(CFG['old_full_archive'])/f'gru_history40_seed{seed}'/('profile_'+window+'_trajectory.npy')]
            hp = Path(CFG['derived_suite'])/'models'/f'F4_seed{seed}'/('pooled_height_'+split+'.npy')
            if not hp.exists(): hp = hp.with_name(split+'_raw_scaled.npy')
            files.append(hp)
        for path in files:
            digest = sha256(path)
            if str(path) in verified:
                if digest != verified[str(path)]: raise ValueError('Baseline local source changed')
            else:
                relative = path.relative_to(CFG['old_full_archive']).as_posix()
                if digest != old_manifest[relative]: raise ValueError('Old baseline source changed')
        data = frozen.historical(split)
        target = np.array(data['y'][:, :, 40, :2], dtype='float64').reshape(-1, 2)/SCALE
        base = best0085(CFG, split)
        if abs(endpoint_summary(base, target)['score']-expected) > 1e-7: raise ValueError('0.085 reconstruction mismatch')
        pure_reference = frozen.age_reference(np.array(data['y'][:, :, 0], dtype='float32'), 0, 40)[:, :, -1, :2].reshape(-1, 2)/SCALE
        predictions = np.empty((count*15, 2), dtype='float32')
        generator = torch.Generator(device='cuda').manual_seed(CFG['sampling_seed'])
        for first in range(0, count, CFG['batch_sites']):
            stop = min(first+CFG['batch_sites'], count)
            inputs, _, reference = frozen.cuda(frozen.batch(data, np.arange(first, stop), stats, 40, 0))
            with torch.autocast('cuda', dtype=torch.bfloat16): residual = model.predict(inputs, 'diffusion', generator, 4, 8)
            prediction = np.maximum((reference+residual.cpu().numpy().reshape(stop-first, 15, 40, 2)*stats['y_std'][:2])/SCALE, 0.)
            predictions[first*15:stop*15] = prediction[:, :, -1].reshape(-1, 2)
        cases = {'best0085': base}
        for name, alternative in [('P2_frozen20weight_height40', predictions), ('initial_age_reference_height40', pure_reference)]:
            mixed = base.copy(); mixed[:, 0] = alternative[:, 0]
            np.testing.assert_array_equal(mixed[:, 1], base[:, 1])
            cases[name] = mixed
            np.save(OUTPUT/(name+'_'+split+'_endpoint.npy'), mixed, allow_pickle=False)
        result[split] = {'scores': {name: endpoint_summary(prediction, target) for name, prediction in cases.items()},
                        'height_diff_vs_best0085': {name: bootstrap((((prediction[:, 0]-target[:, 0])**2-(base[:, 0]-target[:, 0])**2).reshape(count, 15)).mean(1))
                                                  for name, prediction in cases.items() if name != 'best0085'},
                        'AGB_kept_exactly': True, 'new_training': False, 'frozen_weights_trained_years': 20,
                        'inference_years': 40, 'future_competition_labels_read': False}
        write_json(OUTPUT/'树高40年同跨度检查.json', result)
        progress('height40_split_complete', split=split,
                 scores={name: {key: score[key] for key in ('score', 'height_mse', 'agb_mse')} for name, score in result[split]['scores'].items()})


if __name__ == '__main__': main()
