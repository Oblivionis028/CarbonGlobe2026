"""Redraw saved CarbonGlobe results; do not train models or change submissions.

Requires NumPy 2.5.4 and Matplotlib 3.11.2. Run in the existing figure environment.
All uncertainty estimates resample sites, preserving the 15 ages at each site.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

def apply_submission_result(text, record):
    """Keep report status current without changing any historical experiment."""
    if not record or record.get('platform_status') != 'Complete':
        return text
    score = record['public_score_display']
    text = text.replace('所有分数均来自历史数据上的本地评价，不是Kaggle排行榜分数。',
                        '除单独列出的Kaggle公开榜结果外，其余分数均来自历史数据上的本地评价。')
    text = text.replace('**按上一轮明确安排的任务，本地准备工作和三项补充实验已完成。首次提交及其成绩记录还没有在本地留下结果，数据解释问题也仍未解决。**',
                        f'**本地准备工作、三项补充实验和首次探索性提交均已完成。首次公开榜分数为{score}，排名尚未取得，测试初始状态的解释仍待确认。**')
    text = text.replace('| 首次Kaggle提交与分数、排名记录 | 本地记录尚未填写；如已手动提交，应补录 |',
                        f'| 首次Kaggle提交与分数、排名记录 | 已提交成功，公开榜{score}；截图未显示排名，待补录 |')
    text = text.replace('可以开始V2的小规模模型设计。建议先取得并记录一次探索性提交结果，再决定后续完整训练的重点。',
                        '已获得首次公开榜反馈，可以开始V2的小规模对照。下一步应先检查历史验证与未来测试之间的差异，再确定完整训练的重点。')
    heading = '### 4.1 首次公开榜结果'
    if heading not in text:
        section = f'''{heading}

用户提供的Kaggle截图显示，本次提交状态为Complete，文件名为`{record['submission_filename']}`，公开榜分数显示为**{score}**。截图没有显示排名和绝对提交时间，因此这两项不作推断；结果记录时间为{record['recorded_at']}。

本地验证MSE为0.036097，另一个历史测试子集上该模型的MSE为0.036881，均明显低于本次公开榜显示值。这些数值来自不同的数据和预测环境，不能直接据此判断误差差距的唯一原因，但它们提示，现有历史验证不足以代表未来测试表现。V2应先检查输入处理假设和历史与未来环境差异，再比较不同预测方式。

平台接受并完成评分，说明本次文件通过了提交处理流程。这不等于输入含义和未来预测能力均已得到确认。当前仍不能据此评价在参赛队伍中的排名，也不应只凭一次分数认定某个模型结构无效。

'''
        text = text.replace('## 5. V2之前是否已全部完成',section+'## 5. V2之前是否已全部完成')
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--outputs', required=True, type=Path)
    parser.add_argument('--install-project-docs', action='store_true')
    args = parser.parse_args()
    root, out = args.project.resolve(), args.outputs.resolve()
    os.environ.setdefault('MPLCONFIGDIR', str(out.parent / 'work/mpl-config'))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker

    def read(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))
    def digest(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            while block := f.read(8 * 1024 * 1024):
                h.update(block)
        return h.hexdigest()

    r = read(out / 'V1.1_三个小实验_完整结果.json')
    checks = read(out / '首次探索性提交_检查证据.json')
    run = Path(r['run'])
    cache = root / 'artifacts/cache/1c9ed4bfbceaead8'
    deep_run = root / 'artifacts/runs/20261025_185112_655898_v1_deeped_full'
    original_report = out / '首次提交收尾与V1.1三个小实验报告.md'
    stamp = datetime.now().astimezone().isoformat(timespec='seconds')
    archive = out / '历史版本' / ('报告与图表初稿_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    archive.mkdir(parents=True)
    if original_report.exists():
        shutil.copy2(original_report, archive / original_report.name)
    legacy_images = out / 'V1.1_实验图表'
    if legacy_images.exists():
        shutil.copytree(legacy_images, archive / '原始图表')
    paper = out / 'V1.1_论文图表'
    paper.mkdir(exist_ok=True)
    ages = np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500])
    scale = np.array([10.90645, 3.39567])
    true = np.asarray(np.load(cache / 'val_target.npy', mmap_mode='r'), dtype=np.float64)
    sites = np.load(cache / 'val_site.npy', mmap_mode='r').reshape(-1, 15)
    age_rows = np.load(cache / 'val_age.npy', mmap_mode='r').reshape(-1, 15)
    if not np.all(sites == sites[:, :1]) or not np.all(age_rows == ages[None, :]):
        raise ValueError('Validation site-age layout mismatch')
    n_sites = len(sites)
    if n_sites != 338 or len(np.unique(sites[:, 0])) != n_sites:
        raise ValueError('Expected 338 distinct validation sites')
    pred_files = {
        'LightGBM': run / 'lgb_20261025_validation.npy',
        'MLP': root / 'artifacts/runs/20261025_093410_121768_mlp/validation_predictions_scaled.npy',
        'DeepED': deep_run / 'validation_pred.npy',
    }
    predictions = {name: np.maximum(np.asarray(np.load(path, mmap_mode='r'), dtype=np.float64), 0.)
                   for name, path in pred_files.items()}
    error = {name: ((p - true)**2).reshape(n_sites, 15, 2) for name, p in predictions.items()}
    repetitions, bootstrap_seed = 2000, 20261028
    counts = np.random.default_rng(bootstrap_seed).multinomial(n_sites, np.full(n_sites, 1/n_sites), repetitions)
    weights = counts.astype(np.float64) / n_sites
    intervals, point = {}, {}
    for name, e in error.items():
        point[name] = e.mean(0)
        expected = np.array([r['validation_errors_by_age'][name][str(int(a))]['mse'] for a in ages])
        np.testing.assert_allclose(point[name], expected, rtol=1e-6, atol=1e-8)
        boot = (weights @ e.reshape(n_sites, -1)).reshape(repetitions, 15, 2)
        intervals[name] = np.quantile(boot, [.025, .975], axis=0)
    years = np.array([1,10,20,30,40])
    trajectory = np.load(deep_run / 'validation_trajectory.npy', mmap_mode='r')
    raw_true = np.load(root / 'artifacts/cache/annual_v1_1c9ed4bfbceaead8/val_y.npy', mmap_mode='r')
    horizon_site_errors = []
    for year in years:
        p = np.maximum(np.asarray(trajectory[:, :, year-1, :2], dtype=np.float64), 0.)
        t = np.asarray(raw_true[:, :, year, :2], dtype=np.float64)
        horizon_site_errors.append((((p-t)/scale)**2).mean(axis=(1,2)))
    horizon_site_errors = np.column_stack(horizon_site_errors)
    horizon_mean = horizon_site_errors.mean(0)
    horizon_ci = np.quantile(weights @ horizon_site_errors, [.025,.975], axis=0)
    endpoint_ci = np.quantile(weights @ error['LightGBM'].mean(axis=(1,2)), [.025,.975])
    endpoint_mean = float(error['LightGBM'].mean())
    for font in [Path(r'C:\Windows\Fonts\arial.ttf'), Path(r'C:\Windows\Fonts\arialbd.ttf'),
                 Path(r'C:\Windows\Fonts\simsun.ttc')]:
        if font.exists():
            font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({
        'font.family': ['Arial', 'SimSun'], 'font.size': 9,
        'axes.labelsize': 9.5, 'axes.titlesize': 9.5, 'xtick.labelsize': 9,
        'ytick.labelsize': 9, 'legend.fontsize': 9,
        'axes.linewidth': .65, 'lines.linewidth': 1.1,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    })
    colors = {'LightGBM': '#0072B2', 'MLP': '#626262', 'DeepED': '#D55E00'}
    markers = {'LightGBM': 'o', 'MLP': 's', 'DeepED': '^'}
    styles = {'LightGBM': '-', 'MLP': '--', 'DeepED': '-.'}
    sizes = {}
    figures = []
    chart_names = ['Fig2_error_by_initial_age', 'Fig1_paired_two_vs_seven', 'Fig3_error_by_forecast_horizon']
    legacy_names = ['01_不同林龄的预测误差.png','02_两个目标与七项指标的对照.png','03_DeepED不同预测年限的误差.png']
    labels = {
        'zh': {'age': '初始林龄（年）', 'mse': '均方误差（MSE）',
               'targets': ['树高', '地上生物量'], 'conditions': ['两目标训练', '七指标训练'],
               'sets': ['验证集', '历史测试子集'], 'horizon': '预测年限（年）', 'endpoint': 'LightGBM（第40年）'},
        'en': {'age': 'Initial stand age (yr)', 'mse': 'Mean squared error',
               'targets': ['Height', 'Aboveground biomass'], 'conditions': ['Two targets', 'Seven targets'],
               'sets': ['Validation set', 'Historical test subset'], 'horizon': 'Forecast horizon (yr)', 'endpoint': 'LightGBM (year 40)'},
    }

    def axis_style(ax):
        ax.grid(axis='y', linewidth=.4, alpha=.17, zorder=0)
        ax.tick_params(pad=3)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    def save(fig, folder, stem, number):
        base = folder / stem
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        outside = []
        elements = [(f'axes_{i}', ax.get_tightbbox(renderer)) for i, ax in enumerate(fig.axes)]
        elements += [(f'legend_{i}', legend.get_window_extent(renderer)) for i, legend in enumerate(fig.legends)]
        for name, box in elements:
            if box is None:
                continue
            if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                outside.append(name)
        if outside:
            raise ValueError('Text extends outside figure: ' + repr(outside))
        fig.savefig(str(base) + '.png', dpi=600)
        fig.savefig(str(base) + '.pdf', metadata={'Title': stem, 'Author': 'CarbonGlobe2026 project'})
        fig.savefig(str(base) + '.svg')
        svg_path = Path(str(base) + '.svg')
        svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
        fig.savefig(str(base) + '_preview.png', dpi=180)
        sizes[base.relative_to(paper).as_posix()] = {'width_mm': fig.get_figwidth()*25.4,
            'height_mm': fig.get_figheight()*25.4, 'png_dpi': 600, 'font_pt': 9,
            'pdf_font_embedding': 'TrueType (fonttype 42)', 'all_text_within_canvas': True}
        if folder.name == 'zh':
            shutil.copy2(str(base) + '.png', legacy_images / legacy_names[number-1])
        figures.append(base)
        plt.close(fig)

    for lang in ['zh','en']:
        folder = paper / lang
        folder.mkdir(exist_ok=True)
        lab = labels[lang]
        fig, axes = plt.subplots(1, 2, figsize=(182/25.4, 82/25.4))
        fig.subplots_adjust(left=.085, right=.986, bottom=.17, top=.81, wspace=.28)
        for j, ax in enumerate(axes):
            for name in ['LightGBM','MLP','DeepED']:
                low, high = intervals[name][:, :, j]
                ax.fill_between(ages, low, high, color=colors[name], alpha=.10, linewidth=0)
                ax.plot(ages, point[name][:,j], marker=markers[name], markersize=3.2,
                        linestyle=styles[name], color=colors[name], label=name, zorder=3)
            ax.set_title(f'({chr(97+j)}) {lab["targets"][j]}', loc='left', pad=7)
            ax.set_xlabel(lab['age'])
            ax.set_ylabel(lab['mse'])
            ax.set_xlim(-8, 512)
            ax.set_xticks([0,100,200,300,400,500])
            ax.set_ylim(0, max(v[1,:,j].max() for v in intervals.values())*1.08)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, min_n_ticks=4))
            axis_style(ax)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, ncol=3, loc='upper center', bbox_to_anchor=(.54,.985),
                   frameon=False, columnspacing=2.3, handlelength=2.5)
        save(fig, folder, chart_names[0], 1)

        fig, axes = plt.subplots(1, 2, figsize=(182/25.4, 80/25.4), sharey=True)
        fig.subplots_adjust(left=.09, right=.986, bottom=.18, top=.88, wspace=.26)
        for j, (ax, split) in enumerate(zip(axes,['validation','holdout'])):
            a = np.array([v['results']['two_targets'][split]['score'] for v in r['paired_two_vs_seven']])
            b = np.array([v['results']['seven_targets'][split]['score'] for v in r['paired_two_vs_seven']])
            offsets = [-.065,0,.065]
            for k, offset in enumerate(offsets):
                ax.plot([offset,1+offset], [a[k],b[k]], color='.6', linewidth=.8, zorder=1)
                ax.scatter([offset], [a[k]], color='#0072B2', marker='o', s=23, edgecolors='white', linewidths=.4, zorder=3)
                ax.scatter([1+offset], [b[k]], color='#D55E00', marker='s', s=23, edgecolors='white', linewidths=.4, zorder=3)
            for x, values in [(0,a),(1,b)]:
                ax.plot([x-.16,x+.16],[values.mean(),values.mean()], color='black', linewidth=1.6, zorder=4)
            ax.set_xlim(-.38,1.38)
            ax.set_ylim(.0415,.051)
            ax.set_xticks([0,1],lab['conditions'])
            ax.set_title(f'({chr(97+j)}) {lab["sets"][j]}', loc='left', pad=8)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
            ax.yaxis.set_major_locator(ticker.MultipleLocator(.002))
            ax.grid(axis='y', linewidth=.4, alpha=.17)
            ax.tick_params(pad=3)
            if j == 0:
                ax.set_ylabel(lab['mse'])
            else:
                ax.tick_params(labelleft=True)
        save(fig, folder, chart_names[1], 2)

        fig, ax = plt.subplots(figsize=(88.9/25.4, 67/25.4))
        fig.subplots_adjust(left=.19,right=.97,bottom=.19,top=.965)
        ax.fill_between(years,horizon_ci[0],horizon_ci[1],color=colors['DeepED'],alpha=.13,linewidth=0)
        ax.plot(years,horizon_mean,color=colors['DeepED'],linestyle='-.',marker='^',markersize=3.7,label='DeepED')
        ax.errorbar([40],[endpoint_mean],yerr=np.array([[endpoint_mean-endpoint_ci[0]],[endpoint_ci[1]-endpoint_mean]]),
                    fmt='D',color=colors['LightGBM'],markersize=4,capsize=2,elinewidth=.9,label=lab['endpoint'],zorder=4)
        ax.set_xlim(-.5,42)
        ax.set_xticks(years)
        ax.set_ylim(0,max(horizon_ci[1].max(),endpoint_ci[1])*1.11)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=4))
        ax.set_xlabel(lab['horizon'])
        ax.set_ylabel(lab['mse'])
        axis_style(ax)
        ax.legend(loc='upper left',frameon=False,handlelength=1.9,fontsize=8.5)
        save(fig, folder, chart_names[2], 3)

    method = {'updated_at':stamp,'bootstrap_repetitions':repetitions,'bootstrap_seed':bootstrap_seed,
        'resampling_unit':'validation site; all 15 initial ages are kept together; same site draws for all models',
        'interval':'2.5th and 97.5th percentiles of site-resampled means (conditional on fitted model and validation sites)',
        'does_not_account_for':['training randomness','checkpoint selection','spatial dependence between distinct sites'],
        'validation_sites':n_sites,'initial_ages':ages.tolist(),
        'error_by_age':{name:{'mean':point[name].tolist(),'ci95':intervals[name].tolist()} for name in point},
        'horizon_years':years.tolist(),'horizon_mean':horizon_mean.tolist(),'horizon_ci95':horizon_ci.tolist(),
        'lightgbm_endpoint_mean':endpoint_mean,'lightgbm_endpoint_ci95':endpoint_ci.tolist(),
        'paired_trial_plot':'all three paired seeds shown; black horizontal lines are arithmetic means; no CI from n=3 seeds',
        'evaluation_projection':'negative height/agb set to zero only when evaluating saved outputs; original autoregressive feedback unchanged',
        'source_hashes':{str(p):digest(p) for p in [out/'V1.1_三个小实验_完整结果.json',cache/'val_target.npy',*pred_files.values(),
                deep_run/'validation_trajectory.npy',root/'artifacts/cache/annual_v1_1c9ed4bfbceaead8/val_y.npy']},
        'figure_specs':sizes}
    (paper/'figure_data_and_methods.json').write_text(json.dumps(method,ensure_ascii=False,indent=2),encoding='utf-8')
    captions = {
        'zh': [
            '图2 不同初始林龄下的预测误差。(a) 树高；(b) 地上生物量。各模型在相同的338个验证站点评价，每个站点包含15个初始林龄。横坐标按实际林龄间隔绘制，线段仅连接相邻观测点。阴影为按站点有放回抽样2000次计算的95%百分位区间；每次抽取站点时，其15个林龄同时保留。两个面板的纵轴范围不同。区间仅描述既定模型在这批站点上的误差变动，没有计入模型训练、模型选择或不同站点间空间相关的影响。',
            '图1 两目标训练与七指标训练的配对比较。(a) 338站点验证集；(b) 1000站点历史测试子集。每条灰线连接同一随机种子下的两组结果，共3个种子。彩色点为单次结果，黑色横线为三次均值；图中未绘制置信区间。两组使用相同输入、初始权重、样本顺序和30轮训练，仅改变额外五项指标是否参与训练误差。纵轴未从0开始，用于显示两组的小幅差异。',
            '图3 预测年限与误差的关系。DeepED从初始状态连续预测40年，图中给出第1、10、20、30和40年的结果；LightGBM仅直接预测第40年。阴影和误差棒为与图2相同的按站点重抽样95%区间，样本为相同的338个验证站点。各时点均在计算误差前将两个目标的负预测值置为0；此处理未改变已有的逐年预测过程。',
        ],
        'en': [
            'Figure 2. Prediction error by initial stand age for (a) height and (b) aboveground biomass. All models were evaluated at the same 338 validation sites and 15 initial ages per site. Ages are plotted at their numerical spacing; segments connect adjacent observations. Shading denotes 95% percentile intervals from 2,000 site-level bootstrap samples, retaining all ages from a resampled site. Panel y-axis limits differ. Intervals are conditional on the fitted models and validation sites and exclude training, checkpoint-selection and intersite spatial uncertainty.',
            'Figure 1. Paired comparison of two-target and seven-target training on (a) the 338-site validation set and (b) a disjoint 1,000-site historical test subset. Gray lines connect results obtained with the same random seed (n = 3). Colored points represent individual runs; black horizontal lines indicate arithmetic means. No confidence intervals are shown. Inputs, initialization, minibatch order and 30-epoch budgets were matched; only the five auxiliary loss terms differed. The y-axis does not start at zero.',
            'Figure 3. Error across forecast horizons. DeepED was rolled forward from the initial states without observed intermediate states. LightGBM predicts year 40 directly. Shading and the error bar represent 95% site-bootstrap percentile intervals on the same 338 validation sites. Negative height and biomass predictions were set to zero for evaluation only; the saved autoregressive trajectories were unchanged.',
        ],
    }
    for lang in captions:
        (paper/lang/'captions.txt').write_text('\n\n'.join(captions[lang][j] for j in [1,0,2])+'\n',encoding='utf-8')

    stability = r['lightgbm_stability']
    paired = r['paired_two_vs_seven']
    stats = {arm:{split:(float(np.mean([v['results'][arm][split]['score'] for v in paired])),
                        float(np.std([v['results'][arm][split]['score'] for v in paired],ddof=1)))
                  for split in ['validation','holdout']} for arm in ['two_targets','seven_targets']}
    lgb_stats = {split:(float(np.mean([v[split]['score'] for v in stability])),
                       float(np.std([v[split]['score'] for v in stability],ddof=1))) for split in ['validation','holdout']}
    improvement = {s:1-stats['seven_targets'][s][0]/stats['two_targets'][s][0] for s in ['validation','holdout']}
    future_negative = [p['results']['seven_targets']['future_sample']['negative_fraction_before_projection'][1] for p in paired]
    deep_mse = np.mean(point['DeepED'],axis=0)
    receipt = read(out/'本地版本保存记录.json')
    release = root/'artifacts/releases/V1.0.1_LightGBM_nonnegative_20261025'
    result_path = root/'artifacts/submission_results/V1.0.1_LightGBM_nonnegative_20261025.json'
    submission_result = read(result_path) if result_path.exists() else None
    def fig_ref(number):
        return f'__FIGURE_{number}__'
    report = [
        '# CarbonGlobe V1 阶段实验报告', '', f'修订日期：{stamp[:10]}。本次仅重绘图表、修订报告并补充误差范围，没有重新训练模型。', '',
        '## 1. 研究目的与评价方法', '',
        '本阶段比较了树模型LightGBM、基础神经网络MLP和逐年预测模型DeepED对第40年树高和地上生物量的预测，并检查了训练结果是否稳定。补充实验进一步考察：在输入信息相同的条件下，同时学习其他生态指标，能否降低两个比赛目标的预测误差。', '',
        '本报告使用比赛规定的均方误差（MSE），数值越小越好。计算时，先将树高除以10.90645，将地上生物量除以3.39567，再分别计算预测与真实值之差的平方，最后对样本和两个目标取平均。此处缩放仅指分别除以比赛规定的常数。', '',
        '为统一评价，计算误差前将两个目标的负预测值置为0，非负预测值保持不变。训练本身未因此改变；对DeepED，这项处理也没有改变已保存的逐年预测过程。所有分数均来自历史数据上的本地评价，不是Kaggle排行榜分数。', '',
        '## 2. 数据划分与实验设置', '',
        '| 数据 | 站点数 | 用途 |', '|---|---:|---|',
        '| 训练集 | 3,035 | 学习模型参数和训练所需的数据缩放参数 |',
        '| 验证集 | 338 | 选择模型训练轮次并进行主要比较 |',
        '| 历史测试子集 | 1,000 | 从CG提供的历史测试站点中抽取，检验结论能否在另一批站点上重复出现 |', '',
        '三组数据没有站点交叉，每个站点均包含15个初始林龄。历史测试子集的站点在补充实验开始前确定，没有用于训练、选择训练轮次、选择随机种子或调参。这组历史数据与比赛中没有未来标签的K包测试数据不同。', '',
        'LightGBM采用相同设置重复训练三次，仅改变随机种子。随机种子用于控制训练中的随机过程。两目标与七指标的比较也使用这三个种子，并对相同种子下的两组结果进行配对比较。', '',
        '## 3. 实验结果', '',
        '### 3.1 LightGBM在重复训练和历史测试子集上表现接近', '',
        '| 随机种子 | 验证集 MSE | 历史测试子集 MSE |', '|---|---:|---:|',
    ]
    for item in stability:
        report += [f'| {item["seed"]} | {item["validation"]["score"]:.6f} | {item["holdout"]["score"]:.6f} |']
    report += [f'| 均值 ± 标准差 | {lgb_stats["validation"][0]:.6f} ± {lgb_stats["validation"][1]:.6f} | {lgb_stats["holdout"][0]:.6f} ± {lgb_stats["holdout"][1]:.6f} |', '',
        f'三次训练的验证误差介于{min(x["validation"]["score"] for x in stability):.6f}和{max(x["validation"]["score"] for x in stability):.6f}之间。在历史测试子集上，平均误差为{lgb_stats["holdout"][0]:.6f}，与验证集接近；普通MLP在同一历史测试子集上的误差为{r["historical_reference_models"]["MLP"]["holdout"]["score"]:.6f}。这些结果支持继续将LightGBM作为当前基线，但三次训练尚不足以全面评价训练随机性的影响，也不能证明未来环境下同样可靠。', '',
        '表中标准差由三个随机种子的结果计算，表示重复训练之间的波动，不是置信区间。首次提交继续使用补充实验前已经选定的模型，没有根据这次结果重新选择随机种子。', '',
        '### 3.2 同时学习七项指标可小幅降低历史预测误差', '',
        '两组采用相同的神经网络，共140,551个参数，并读取完全相同的环境信息和七项初始生态状态。两目标组只用树高和地上生物量的误差更新模型；七指标组还加入土壤碳、叶面积指数、总初级生产力、净初级生产力和异养呼吸的误差。后五项误差按训练数据的标准差缩放，权重预先设为0.2。', '',
        '对于每个随机种子，两组的初始权重、样本顺序和30轮训练预算一致。两目标组保留其余五个输出，但不让它们参与训练误差，因此两组参数数量相同。各模型均按验证集表现选择保存的训练轮次。', '',
        '| 训练方式 | 验证集 MSE（均值 ± 标准差） | 历史测试子集 MSE（均值 ± 标准差） |', '|---|---:|---:|',
        f'| 两目标训练 | {stats["two_targets"]["validation"][0]:.6f} ± {stats["two_targets"]["validation"][1]:.6f} | {stats["two_targets"]["holdout"][0]:.6f} ± {stats["two_targets"]["holdout"][1]:.6f} |',
        f'| 七指标训练 | {stats["seven_targets"]["validation"][0]:.6f} ± {stats["seven_targets"]["validation"][1]:.6f} | {stats["seven_targets"]["holdout"][0]:.6f} ± {stats["seven_targets"]["holdout"][1]:.6f} |', '',
        f'七指标组在三个配对种子下的误差均较低。与两目标组相比，验证集和历史测试子集的平均误差分别降低{improvement["validation"]:.2%}和{improvement["holdout"]:.2%}。目前可以认为，其他生态指标在这组实验设置下提供了有用的训练信息；仅凭三次重复，仍不能断言这种改善适用于其他网络或所有训练条件。', '',
        f'两种未来情景各抽取128个站点、每站点15个林龄后，七指标组的生物量负预测比例仍为{min(future_negative):.1%}～{max(future_negative):.1%}。因此，历史误差的小幅下降尚未解决未来预测中的异常问题，不足以支持用它替换当前提交模型。部分模型的最佳轮次接近30轮上限，这次比较也不能排除训练预算的影响。', '',
        fig_ref(1), '', captions['zh'][1], '',
        '### 3.3 不同模型的主要误差分布不同', '',
        '| 模型 | 树高 MSE | 地上生物量 MSE | 两目标平均 MSE |', '|---|---:|---:|---:|',
        f'| LightGBM | {checks["validation_nonnegative"]["height_mse"]:.6f} | {checks["validation_nonnegative"]["agb_mse"]:.6f} | {checks["validation_nonnegative"]["score"]:.6f} |',
        f'| 普通MLP | {r["historical_reference_models"]["MLP"]["validation"]["height_mse"]:.6f} | {r["historical_reference_models"]["MLP"]["validation"]["agb_mse"]:.6f} | {r["historical_reference_models"]["MLP"]["validation"]["score"]:.6f} |',
        f'| DeepED（PyTorch改写） | {deep_mse[0]:.6f} | {deep_mse[1]:.6f} | {deep_mse.mean():.6f} |', '',
        'LightGBM的总误差最低，其生物量误差随初始林龄增加而总体上升，较大的误差出现在350～500年的初始林龄。DeepED的树高误差在70年和100年初始林龄处较明显；它的历史生物量误差低于LightGBM，但树高误差较大，因此总分未超过LightGBM。', '',
        fig_ref(2), '', captions['zh'][0], '',
        f'DeepED在第1年的两目标平均误差约为{horizon_mean[0]:.5f}，到第40年增加至{horizon_mean[-1]:.5f}。较长预测年限与较大误差同时出现，这与逐年误差累积的解释一致，但也可能反映长期预测本身更难。现有结果没有将这两个因素分开，需要在V2中进行直接预测与逐年预测的对照。', '',
        fig_ref(3), '', captions['zh'][2], '',
        '未来数据没有真实答案，目前只能检查输出分布。若把DeepED的负预测值置为0，其未来生物量预测中47.11%会变为0；当前LightGBM提交版本的这一比例约为0.02%。这说明，将负值置为0只能满足输出的非负要求，不能代替对模型预测能力的检验。', '',
        '## 4. 首次提交版本与当前限制', '',
        '首次探索性提交使用已保存的LightGBM，仅将输出中的27,938个树高负预测和34个生物量负预测置为0，其他数值保持不变。本地MSE由0.036119008变为0.036096787。历史标签中的两个目标均非负，因此这种处理不会增加这些标签上的平方误差；它不能解释测试输入为什么有负值。', '',
        '提交CSV共185,130行，已逐行核对编号和顺序，并检查了缺失值、无穷值和负输出。保存的模型重新加载后验证通过，另对两种情景共120行重新推理，核对了数值尺度和样本对应关系。输入初始状态仍按原值使用，未尝试无依据的反归一化。', '',
        '当前结论有三项限制：第一，尚无未来真实标签，历史数据上的优势不能直接等同于未来预测可靠；第二，测试初始状态的负值含义仍未得到官方确认；第三，DeepED使用的是保留完整结构的PyTorch改写版，包含数据缩放、初始化和训练设置上的差异，不能作为官方TensorFlow实验的严格复现。', '',
        '## 5. V2之前是否已全部完成', '',
        '**按上一轮明确安排的任务，本地准备工作和三项补充实验已完成。首次提交及其成绩记录还没有在本地留下结果，数据解释问题也仍未解决。**', '',
        '| 事项 | 当前状态 |', '|---|---|',
        '| 非负输出处理、最终CSV检查、模型与配置保存 | 已完成 |',
        '| LightGBM三次训练与1000站点历史测试 | 已完成 |',
        '| 同条件两目标与七指标训练对照 | 已完成 |',
        '| 按指标、林龄和预测年限分析误差 | 已完成 |',
        '| 首次Kaggle提交与分数、排名记录 | 本地记录尚未填写；如已手动提交，应补录 |',
        '| 测试初始状态负值的官方解释 | 仍待确认，当前保持按原值使用 |',
        '| 较早规划中的生态关系约束实验 | 尚未开展；上一轮已作为可选研究保留，不是进入V2的强制条件 |', '',
        '可以开始V2的小规模模型设计。建议先取得并记录一次探索性提交结果，再决定后续完整训练的重点。V2应优先比较相近规模、相同输入条件下的“直接预测第40年”和“逐年预测到第40年”，再检验增加其他生态指标是否仍有帮助。', '',
        '## 附：文件与复现记录', '',
        '手动提交文件：`CarbonGlobe_V1.0.1_LightGBM_nonnegative.csv`。该文件已经按比赛常数缩放，不能再次归一化。', '',
        f'CSV校验值（SHA-256）：`{checks["sha256"]}`。', '',
        f'模型归档目录：`{release}`。', '',
        f'补充实验目录：`{run}`。详细设置、原始结果和训练代码均已保存。三个补充实验程序合计约{r["seconds"]/60:.1f}分钟，不包括代码准备、文件检查和报告修订；23项自动检查通过。', '',
        f'首次提交版本对应本地Git记录：`{receipt["local_git_commit"][:7]}`，标签为`{receipt["local_tag"]}`。后续发布记录见仓库Releases。此次图表修订没有更改提交文件、模型权重或原始数据。', '',
        '图表提供中文和英文版本，包括600 dpi PNG、矢量PDF及可编辑SVG。按IEEE常见栏宽准备双栏图（182 mm）与单栏图（88.9 mm），统一字体、线型和符号；图内不放结论式大标题，解释写在图注中。矢量格式、图宽和字体处理参考[IEEE图表指南](https://proceedingsoftheieee.ieee.org/resources/guidelines-for-figures-and-tables/)。最终投稿仍应按目标期刊模板调整。', '',
    ]
    text = apply_submission_result('\n'.join(report), submission_result)
    output_text = text
    project_text = text
    for number, stem in [(2,chart_names[0]),(1,chart_names[1]),(3,chart_names[2])]:
        preview = paper/'zh'/(stem+'_preview.png')
        output_text = output_text.replace(fig_ref(number), f'![图{number}](<{preview.as_posix()}>)')
        project_text = project_text.replace(fig_ref(number), f'![图{number}](figures/v1_publication/zh/{stem}_preview.png)')
    original_report.write_text(output_text,encoding='utf-8')
    (out/'V1阶段实验报告_修订版.md').write_text(output_text,encoding='utf-8')
    figure_readme = '''# 论文图表文件说明

zh：中文图；en：英文图。两种语言的数据、样本和区间完全相同。

每图包含600 dpi PNG、矢量PDF、可编辑SVG与180 dpi预览PNG。论文排版优先使用PDF，SVG保留文字供后续编辑。PDF嵌入TrueType字体；SVG的文字显示需要相应字体。

图1、图2宽182 mm；图3宽88.9 mm。Arial用于英文与数字，宋体用于中文，正文标签约9–9.5 pt。图注见各语言目录的captions.txt。

图2和图3的阴影/误差棒为338站点重抽样2000次的95%百分位区间。同一站点的15个林龄一起抽取，多个模型使用同一组抽样。它们不包括训练随机性、模型选择和不同站点间空间相关的影响。

图1展示3个随机种子的配对原始结果与均值，不将3次训练的标准差画成置信区间。

figure_data_and_methods.json保存数据来源校验值、均值、区间及图形尺寸。所有统计均由已有预测重新计算，没有训练新模型。原始数据、权重和提交文件不在此压缩包内。

参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/resolution-and-size/
参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/file-formatting/
'''
    (paper/'README.md').write_text(figure_readme,encoding='utf-8')
    shutil.copy2(Path(__file__),paper/'render_v1_publication_report.py')
    if args.install_project_docs:
        docs = root/'docs'
        (docs/'v1_closeout_and_small_experiments_2026-10-25.md').write_text(project_text,encoding='utf-8')
        target = docs/'figures/v1_publication'
        for path in paper.rglob('*'):
            if path.is_file():
                dest = target/path.relative_to(paper)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,dest)
        for name in legacy_names:
            shutil.copy2(legacy_images/name,docs/'figures/v1_20261025'/name)
        shutil.copy2(Path(__file__),root/'scripts/render_v1_publication_report.py')
    zip_path = out/'V1.1_论文图表_中英文与矢量文件.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paper.rglob('*')):
            if p.is_file():
                z.write(p,'V1.1_论文图表/'+p.relative_to(paper).as_posix())
    # Protect the exact manually submitted bytes and all archived model files.
    seal = read(release/'manifest.json')
    for name, expected in seal['files'].items():
        if digest(release/name) != expected:
            raise ValueError('Archived submission version changed: '+name)
    if digest(out/'CarbonGlobe_V1.0.1_LightGBM_nonnegative.csv') != checks['sha256']:
        raise ValueError('Delivered submission CSV changed')
    print(json.dumps({'report':str(original_report),'figure_archive':str(zip_path),'figures':len(figures),
                     'bootstrap_repetitions':repetitions,'validation_sites':n_sites,
                     'source_predictions_consistent_with_report':True,'submission_archive_unchanged':True,
                     'previous_report_backup':str(archive)},ensure_ascii=False))

if __name__ == '__main__':
    main()
