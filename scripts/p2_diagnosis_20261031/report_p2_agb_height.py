"""Summarize completed read-only diagnostics and compute train-period targets."""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import shutil
import sys
import numpy as np

OUTPUT = Path(sys.argv[1]).resolve()
CHAT = Path(r'D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2')
SUITE = CHAT/'outputs/P2_年度条件生成_20261031_114535'
read = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def reference(initial, start, years):
    ages = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500], dtype='float64')+start
    query = np.clip(ages+years, ages[0], ages[-1])
    hi = np.searchsorted(ages, query, side='right').clip(1, 14); lo = hi-1
    weight = (np.log(query)-np.log(ages[lo]))/(np.log(ages[hi])-np.log(ages[lo]))
    return initial[:, lo]+(initial[:, hi]-initial[:, lo])*weight[None, :, None]


def main():
    cfg = read(SUITE/'config.json')
    data = np.load(Path(cfg['cache'])/'train_y.npy', mmap_mode='r')
    scale = np.array([10.90645, 3.39567])
    train = {}
    for start in (0, 20):
        total = np.zeros(2); squares = np.zeros(2); count = 0
        for first in range(0, len(data), 256):
            initial = np.array(data[first:first+256, :, start, :2], dtype='float64')
            ref = reference(initial, start, 20)
            required = (np.array(data[first:first+256, :, start+20, :2], dtype='float64')-ref)/scale
            total += required.sum((0, 1)); squares += (required**2).sum((0, 1)); count += len(initial)*15
        train[str(start)] = {'rows': count, 'required_correction_mean_scaled': (total/count).tolist(),
                            'required_correction_std_scaled': np.sqrt(np.maximum(squares/count-(total/count)**2, 0.)).tolist()}
    write(OUTPUT/'全部训练站点_参考修正需求.json', train)
    algebra = read(OUTPUT/'误差分解与树高替换.json')
    sampling = read(OUTPUT/'采样与重载检查.json')
    probes = read(OUTPUT/'固定权重输入敏感度.json')
    height = read(OUTPUT/'树高40年同跨度检查.json')
    check_y = np.load(Path(cfg['cache'])/'holdout_y.npy', mmap_mode='r')
    truth_agb = np.array(check_y[:, :, 40, 1], dtype='float64').ravel()/scale[1]
    new_agb = np.load(SUITE/'models/early20_seed20261031/diffusion_late_historical_check_endpoint.npy', mmap_mode='r')[:, 1]
    old_agb = np.maximum(np.asarray(np.load(Path(cfg['reference_gru'])/'profile_late_historical_check_trajectory.npy', mmap_mode='r')[:, -1, 1], dtype='float64'), 0.)
    errors = (new_agb-truth_agb)**2
    quantiles = np.quantile(truth_agb[truth_agb > 0], [.5, .9])
    masks = {'zero_AGB': truth_agb == 0,
             'positive_lower_half': (truth_agb > 0) & (truth_agb <= quantiles[0]),
             'positive_middle40': (truth_agb > quantiles[0]) & (truth_agb <= quantiles[1]),
             'positive_top10': truth_agb > quantiles[1]}
    groups = {name: {'rows': int(mask.sum()), 'row_fraction': float(mask.mean()),
                    'error_fraction': float(errors[mask].sum()/errors.sum()), 'mse': float(errors[mask].mean()),
                    'old_GRU_mse': float(((old_agb-truth_agb)[mask]**2).mean()),
                    'signed_bias': float((new_agb-truth_agb)[mask].mean())} for name, mask in masks.items()}
    groups['positive_AGB_quantiles_50_90'] = quantiles.tolist()
    write(OUTPUT/'AGB误差按真值分组.json', groups)
    main = algebra['holdout']['late_historical_check']
    early = algebra['holdout']['historical_check']
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    notes = ['# P2诊断：AGB为什么变差，树高能否单独保留', '', '完成时间：'+now, '',
        '结论：当前AGB在同一时期的预测能力就弱于旧GRU，跨时期时又出现参考修正失效；现有P2树高权重也不适合直接加入0.085方案。本轮没有新训练，没有修改原始数据或封存模型，没有生成比赛提交文件。', '',
        '所有表格都是历史数据上的归一化均方误差，越小越好，不是未来公开排行榜分数。历史检查集合此前已多次查看，本次属于事后诊断。', '',
        '## 1. 已核对：没有发现这几类处理错误', '',
        '- 训练、验证与历史检查站点没有重叠；40个完整轮次均记录52,814站点、15林龄和792,210条轨迹。',
        '- 原数据的文件信息指纹未变；缓存、模型与归一化文件通过封存哈希检查。没有重新对14GB原始环境数组做全文件哈希。大数组使用只读内存映射。',
        '- 后期起点的林龄整体加20，林龄参考在相应年龄网格上计算；常数与独立插值检查通过。',
        '- 物理输出只除一次竞赛尺度，缓存标签的微小差异不超过2.4×10⁻⁷。',
        '- 重载两个模型后，前期和后期、两个检查集合的已保存终点预测全部逐值复现。',
        '- P2两组最佳轮次均为39，上限40轮时结束；损失仍在下降，不能声称模型已经充分收敛。旧GRU预算与结构不同，属于实用参考。', '',
        '这些检查排除了已检查的错位、尺度和重载问题，不等于证明全部实现或建模假设都正确。', '',
        '## 2. AGB的直接问题：修正幅度过大，且整体偏低', '',
        '模型先按已知的15种林龄初态插值得到一个参考值，再学习加减多少。这个参考不是未来真实生长曲线。', '',
        '| 后20年历史检查，1,000站点 | 树高MSE | AGB MSE |', '|---|---:|---:|']
    for name, label in [('old_GRU','旧GRU'), ('reference_only','只用林龄参考'), ('diffusion','P2生成模型'), ('direct','P2直接预测对照')]:
        row = main['scores'][name]
        notes.append(f"| {label} | {row['height_mse']:.6f} | {row['agb_mse']:.6f} |")
    required = main['reference_correction_decomposition']['diffusion']['required_correction']['mean'][1]
    actual = main['reference_correction_decomposition']['diffusion']['correction']['mean'][1]
    notes += ['', f'AGB的参考误差为0.076075，加上P2修正后变为0.149071。后期实际平均需要减去{abs(required):.4f}，模型平均减去了{abs(actual):.4f}，造成整体偏低。这里的修正值使用竞赛尺度，属于最终非负处理后的有效修正。', '',
        '前20年的历史检查中，P2生成模型AGB误差已经是0.011755，旧GRU为0.005437。因此不能把相对旧模型的全部差距只归因于换时期；目前的预测配方在同一时期也较弱。', '',
        f"全体52,814训练站点的标签计算也支持修正需求发生变化：前期平均所需AGB修正为{train['0']['required_correction_mean_scaled'][1]:.4f}，后期为{train['20']['required_correction_mean_scaled'][1]:.4f}。这是诊断阶段计算，没有用于重新训练或改选轮次。", '',
        '误差还不只是整体偏低。后期平均偏差的平方仅占AGB总误差约13.5%，简单给所有预测加一个常数，不能解决主要的样本间错误。误差分解显示，修正的相关性下降、幅度过大，共同抵消了参考本来的优势。', '',
        f"按真值分组后，非零AGB最高10%的样本占全部样本{groups['positive_top10']['row_fraction']*100:.1f}%，贡献P2总AGB平方误差的{groups['positive_top10']['error_fraction']*100:.1f}%，且总体低估。问题主要集中在高生物量样本；真值为0的样本仅贡献约0.005%的误差。", '',
        '## 3. 生成次数与去噪步数不是主要原因', '',
        '| 后期历史检查，固定同一权重 | AGB MSE |', '|---|---:|']
    for variant, label in [('official_diffusion4x8','原方案：4次生成、8步'), ('diffusion16x8','16次生成、8步'),
                           ('diffusion4x32','4次生成、32步'), ('diffusion4x8_seed2','4次生成、8步，另一个噪声种子'), ('diffusion4x1','4次生成，只用最高噪声的一步预测')]:
        notes.append(f"| {label} | {sampling['late_historical_check'][variant]['agb_mse']:.6f} |")
    notes += ['', '增加次数和步数未改变结论：AGB仍明显差于旧GRU的0.066920。直接预测对照也失败，因此不能把问题只归因于扩散采样。完整结果包含两个检查集合，未按最低误差挑选新方案。', '',
        '## 4. 哪些输入变化与失败有关', '',
        '后期CO₂通道的均值约高于训练期3个标准差；另一些初始生态状态也改变。为判断冻结模型受哪些输入影响，做了两组人为敏感度检查：只替换CO₂通道，或只替换土壤碳、LAI及三项通量初态，其他条件固定。', '',
        '| P2生成模型，后期输入敏感度 | 338站点AGB MSE | 1,000站点AGB MSE |', '|---|---:|---:|---:|']
    for variant, label in [('original','真实后期输入'), ('early_CO2_only','仅CO₂换为同站点前期值'),
                           ('early_aux_initial_only','仅5项辅助初态换为同站点前期值'), ('both','两组同时换为前期值')]:
        notes.append(f"| {label} | {probes['val']['diffusion'][variant]['agb_mse']:.6f} | {probes['holdout']['diffusion'][variant]['agb_mse']:.6f} |")
    notes += ['', '两个集合方向一致，说明这两组输入的时期变化对本模型误差有很强影响；两组一起变化还存在交互影响。结合修正需求变化，这支持“学到的参考修正规则无法适应新的环境和初态”的解释。', '',
        '**这些人为组合不是合法的未来输入处理方案。** 它们可能不对应真实生态环境，不能据此把未来CO₂调回过去，也不能把真实初态换掉。这个检查证明冻结模型的输入敏感性，不能独立证明自然生态因果，亦不能认定105项初态本身必然有害。究竟是哪些通道、训练覆盖或变量组合产生问题，仍需保持其他条件一致的训练对照。', '',
        '## 5. 树高：旧对照比较不够，现有权重不能直接使用', '',
        '此前只强调树高比旧GRU改善约29%，少了“只用林龄参考”的比较。补上后发现，参考本身的后期树高MSE为0.025086，优于P2的0.044036。P2的修正反而损害了这个参考。因此，不能把这次树高提升归功于生成网络。前20年的参考很差，也不能把纯参考当作通用替代模型。', '',
        '进一步固定P2的20年权重，输入完整40年环境，与0.085方案按同一预测起点和跨度比较。只替换树高，AGB逐值保持0.085原输出：', '',
        '| 40年历史任务 | 验证总MSE | 历史检查总MSE |', '|---|---:|---:|']
    for variant, label in [('best0085','0.085封存方案'), ('P2_frozen20weight_height40','替换为P2现有权重的树高'),
                           ('initial_age_reference_height40','替换为纯林龄参考树高')]:
        notes.append(f"| {label} | {height['val']['scores'][variant]['score']:.6f} | {height['holdout']['scores'][variant]['score']:.6f} |")
    notes += ['', '**决定：不把当前P2树高输出加入0.085，也不为它生成提交文件。** 这次40年检查是现有20年权重的跨度外延推理，没有训练40年模型；它只能说明现有权重不能直接替换，不能证明从头训练40年一定无效。', '',
        '## 6. 下一步应做什么', '',
        '1. 保留0.085完整模型与AGB分支，停止给当前P2追加种子或扩大网络。',
        '2. 下一轮若继续，优先检验初态与环境变化下的修正方式。保留真实CO₂，不把输入强行拉回旧分布。先区分“自身7项初态”和“其他林龄的辅助初态”各自的影响，再考虑是否保留全部105项。',
        '3. V3.1已经做过变化起点训练，其公开成绩没有超过当时0.088基准；不能把同样的想法包装成新实验再原样跑。需要新对照时，明确相对V3.1和P2究竟只改变什么，先写判据。',
        '4. 当前诊断还不能将历史跨时期失败完全等同于未来排行榜瓶颈，也不能据此预测0.05分数。下一步训练需要单独安排，本轮没有启动。', '',
        '## 文件与复现', '',
        '- 数据与尺度检查.json：哈希、站点、林龄、归一化与标签对齐。',
        '- 误差分解与树高替换.json：两个时期、两个集合、15林龄、偏差与参考修正。',
        '- 采样与重载检查.json：原样复现与预先固定的采样设置对照。',
        '- 固定权重输入敏感度.json：两个模型、两组输入的全部组合。',
        '- 树高40年同跨度检查.json：AGB保持不变的40年树高替换。',
        '- 全部训练站点_参考修正需求.json：完整训练站点的目标修正分布。',
        '- AGB误差按真值分组.json：高生物量样本的误差贡献及方向。',
        '- figures/：英文可编辑矢量图、无文字底图及预览。',
        '- source/：本次诊断与绘图来源；manifest.json记录输出哈希。', '']
    (OUTPUT/'AGB恶化与树高分支_诊断报告.md').write_text('\n'.join(notes), encoding='utf-8')
    source = OUTPUT/'source'; source.mkdir(exist_ok=True)
    for name in ('diagnose_p2_agb_height.py', 'p2_input_sensitivity.py', 'p2_height40_readonly.py', 'report_p2_agb_height.py'):
        shutil.copy2(CHAT/'work'/name, source/name)
    write(OUTPUT/'诊断结论.json', {'finished_at': now, 'frozen_predictions_reproduced_exactly': True,
        'data_scaling_age_order_error_found': False, 'learned_correction_hurts_late_AGB_vs_reference': True,
        'sampling_changes_do_not_rescue_AGB': True, 'frozen_model_sensitivity_to_CO2_and_aux_initial': True,
        'causal_natural_ecosystem_conclusion': False, 'current_P2_height_ready_for_reuse': False,
        'new_training_started': False, 'new_submission_csv_created': False,
        'best_public_score_retained': .085, 'followup_requires_distinct_preregistered_experiment': True})
    combined = read(OUTPUT/'完整诊断结果.json')
    combined.update(finished_at=now, input_sensitivity=read(OUTPUT/'固定权重输入敏感度.json'),
                    same_horizon_height40=height, all_training_sites_required_correction=train,
                    AGB_groups=groups, final_decision=read(OUTPUT/'诊断结论.json'))
    write(OUTPUT/'完整诊断结果.json', combined)
    print(json.dumps({'report': str(OUTPUT/'AGB恶化与树高分支_诊断报告.md'), 'all_train_reference_correction': train}, ensure_ascii=True, indent=2))


if __name__ == '__main__': main()
