"""Fixed-weight sensitivity probes; counterfactual inputs are never candidates."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import torch

from diagnose_p2_agb_height import (CFG, ROOT, OUTPUT, SUITE, AnnualModel, SCALE,
    frozen, read, write_json, endpoint_summary, progress, sha256, now)


@torch.inference_mode()
def main():
    scope = '''# 输入敏感度：附加诊断范围

在第一轮误差分解和采样检查之后登记，属于事后机制诊断，不是新盲测，不更改正式P2结果。

固定四种输入：原样；只把通道8至31换成同站点前20年的对应值；只把初态第2至6列换成同站点第0年的值；两者同时。其余输入、林龄、参考输出、权重、采样种子和真值不变。两个模型、两个后期检查集合全部报告。

通道编号为从0开始，8至31的CO2名称依据本项目已核验的特征字典；即使不使用变量名称，实验仍明确指向这24个数值通道。第2至6列是土壤碳、LAI和3项通量，树高与AGB初态保留。

这些人为输入组合可能不对应真实生态环境，只能判断冻结模型对某组输入的敏感性。误差降低不证明未来应降低CO2或替换真实初态，不生成K包预测、不上传、不训练。
'''
    (OUTPUT/'输入敏感度_事前范围.md').write_text(scope, encoding='utf-8')
    write_json(OUTPUT/'input_probe_source.json', {'path': str(Path(__file__).resolve()), 'sha256': sha256(__file__), 'started_at': now()})
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    stats = dict(np.load(ROOT/'normalization.npz', allow_pickle=False))
    models = {}
    for kind in ('direct', 'diffusion'):
        model = AnnualModel().cuda()
        model.load_state_dict(torch.load(ROOT/('best_'+kind+'.pt'), map_location='cuda', weights_only=True)['model'])
        model.eval(); models[kind] = model
    results = {}
    variants = ('original', 'early_CO2_only', 'early_aux_initial_only', 'both')
    for split, count, window in [('val', 338, 'validation'), ('holdout', 1000, 'historical_check')]:
        data = frozen.historical(split)
        predictions = {kind: {variant: np.empty((count*15, 2), dtype='float32') for variant in variants} for kind in models}
        streams = {kind: {variant: torch.Generator(device='cuda').manual_seed(CFG['sampling_seed']) for variant in variants} for kind in models}
        for first in range(0, count, CFG['batch_sites']):
            stop = min(first+CFG['batch_sites'], count); sites = np.arange(first, stop)
            inputs, _, reference = frozen.cuda(frozen.batch(data, sites, stats, 20, 20))
            early_x = np.array(data['x'][data['ids'][sites], :20, :, 8:32], dtype='float32')
            early_x = (early_x-stats['x_mean'][8:32])/stats['x_std'][8:32]
            early_aux = np.array(data['y'][sites, :, 0, 2:7], dtype='float32')
            early_aux = (early_aux-stats['y_mean'][2:7])/stats['y_std'][2:7]
            for variant in variants:
                changed = {key: value.clone() for key, value in inputs.items()}
                if variant in ('early_CO2_only', 'both'):
                    changed['climate'][..., 8:32] = torch.from_numpy(np.ascontiguousarray(early_x)).cuda()
                if variant in ('early_aux_initial_only', 'both'):
                    changed['initial'][..., 2:7] = torch.from_numpy(np.ascontiguousarray(early_aux)).cuda()
                for kind, model in models.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        residual = model.predict(changed, kind, streams[kind][variant], 4, 8)
                    physical = reference+residual.cpu().numpy().reshape(stop-first, 15, 20, 2)*stats['y_std'][:2]
                    values = np.maximum(physical/SCALE, 0.)[:, :, -1].reshape(-1, 2)
                    predictions[kind][variant][first*15:stop*15] = values
        target = np.array(data['y'][:, :, 40, :2], dtype='float64').reshape(-1, 2)/SCALE
        results[split] = {kind: {variant: endpoint_summary(values, target) for variant, values in variants_data.items()}
                          for kind, variants_data in predictions.items()}
        for kind in models:
            expected = np.load(ROOT/(kind+'_late_'+window+'_endpoint.npy'), mmap_mode='r')
            np.testing.assert_array_equal(predictions[kind]['original'], expected)
        write_json(OUTPUT/'固定权重输入敏感度.json', results)
        progress('input_sensitivity_split_complete', split=split,
            scores={kind: {variant: {key: value[key] for key in ('score', 'height_mse', 'agb_mse')} for variant, value in variants_data.items()}
                    for kind, variants_data in results[split].items()})
    write_json(OUTPUT/'输入敏感度完成.json', {'finished_at': now(), 'frozen_weights': True,
        'original_predictions_reproduced_exactly': True, 'counterfactuals_are_not_submission_inputs': True})


if __name__ == '__main__': main()
