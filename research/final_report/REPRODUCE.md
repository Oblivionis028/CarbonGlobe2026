# 图表复算与数据说明

[项目首页](README.md) · [中文报告](REPORT.zh.md) · [English report](REPORT.en.md)

## 重绘七张图 | Regenerate the figures

我随报告附上了绘图使用的统计汇总、模型结构记录和 Natural Earth 底图。在本目录使用 Python 3.12 运行以下命令即可重绘。

I included the statistical summaries, model architecture record, and Natural Earth land polygons used to produce the figures. Run the commands below from this directory with Python 3.12.

```shell
python -m pip install -r requirements.txt
python code/figures.py --out regenerated-figures
```

| 图 | 可编辑英文 SVG | 无文字 SVG | 汇总数据 |
| --- | --- | --- | --- |
| 1　公榜与融合 | [SVG](figures/01_score_and_blend.svg) | [SVG](figures/01_score_and_blend_unlabeled.svg) | [Milestones](results/milestones.json) |
| 网络结构　封存方案与 ProfileGRU | [SVG](figures/01s_network_architecture.svg) | [SVG](figures/01s_network_architecture_unlabeled.svg) | [Architecture and sources](results/model_architecture.json) |
| 2　分林龄情景差 | [SVG](figures/02_scenario_by_age.svg) | [SVG](figures/02_scenario_by_age_unlabeled.svg) | [Future predictions](results/future_predictions.json) |
| 3　情景差贡献的二维密度 | [SVG](figures/03_scenario_contribution_density.svg) | [SVG](figures/03_scenario_contribution_density_unlabeled.svg) | [Future predictions](results/future_predictions.json) |
| 4　历史趋势的条件分布 | [SVG](figures/04_historical_growth_ribbons.svg) | [SVG](figures/04_historical_growth_ribbons_unlabeled.svg) | [Historical comparison](results/historical_trend.json) |
| 5　分林龄与跨度的误差比 | [SVG](figures/05_age_horizon_forest.svg) | [SVG](figures/05_age_horizon_forest_unlabeled.svg) | [Historical comparison](results/historical_trend.json) |
| 6　全球地理块误差图谱 | [SVG](figures/06_geographic_error_atlas.svg) | [SVG](figures/06_geographic_error_atlas_unlabeled.svg) | [Historical comparison](results/historical_trend.json) |

## 从官方数据复算 | Recalculate from the source files

历史分析需要官方 CarbonGlobe 历史包下的 `data_global/glob_Y*.npy`、`data_stats/mask2d.npy` 与原划分 CSV。脚本校验地理掩膜和索引对应，再从 15 个数组只读分批提取四个年末的前两项指标。请把示例路径换成自己的解压目录。[历史数据（CC BY 4.0）](https://huggingface.co/datasets/ai-spatial/CarbonGlobe)

The historical analysis needs the official outcome arrays, spatial mask and split CSVs. It verifies the mask against the three split files and reads four December snapshots in batches. Substitute the path to your own dataset copy. [Historical data and license](https://huggingface.co/datasets/ai-spatial/CarbonGlobe)

```shell
python code/analyze.py --historical /path/to/CarbonGlobe --out replay
python code/figures.py --results replay --section history --out replay/figures
```

情景诊断还需要官方竞赛的 `public` 目录，以及封存的 P8 和最终提交 CSV。程序只打开两个大压缩包中的初态数组 `test_y0`，从原始提供值重建林龄参考。它逐行核对预测 ID 与官方样例，并比较重建的 85:15 融合与实际提交。最终最大绝对差约为 **5.0 × 10⁻¹¹**，对应 CSV 保留十位小数的舍入量级。两份预测的 SHA-256 见[汇总结果](results/future_predictions.json)。[Kaggle 竞赛数据](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data) · [P8 档案](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-p8-joint-0056) · [最终提交档案](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

The scenario analysis uses the competition `public` folder and the archived P8 and final submission CSVs. It loads only the small `test_y0` members of the two scenario archives, reconstructs the age reference and checks every row against the official sample order. The maximum difference between the reconstructed blend and the final CSV was about **5.0 × 10⁻¹¹**, consistent with rounding to ten decimal places. File checksums are in the [aggregate results](results/future_predictions.json). [Kaggle data](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data) · [P8 archive](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-p8-joint-0056) · [Final submission archive](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

```shell
python code/analyze.py --competition /path/to/competition/public --p8 /path/to/P8.csv --final /path/to/final.csv --out replay
python code/figures.py --results replay --section scenarios --out replay/figures
```

## 情景差分箱 | Binning the scenario contrasts

图 3 按目标分别将 P8 情景差与林龄参考的加权贡献划入 60×50 个网格。每个坐标轴以零为中心，半宽取该变量第 0.5 和第 99.5 百分位绝对值中的较大者。图中省略计数小于 2 的网格。报告表中的统计使用全部有效配对。

Figure 3 assigns the P8 contrast and the weighted age-reference contribution to a 60×50 grid for each target. Each axis is symmetric about zero and extends to the larger absolute value of the 0.5th and 99.5th percentiles. Cells with fewer than two pairs are omitted. The report table uses all valid pairs.

## 历史比较的计算口径 | Historical comparison

各方法使用同一预测式。$h$ 为预测跨度（10 或 20 年），$\alpha$ 为历史变化量的倍数。

$$
\widehat{Y}_{20+h}=\max\{0,\,Y_{20}+\alpha(Y_{20}-Y_{10})\}.
$$

- 前一期变化量为第 20 年状态减第 10 年状态。四种方法均从第 20 年起报，分别预测第 30 年和第 40 年。保持状态的倍数为 0，线性外推的倍数为预测跨度除以 10。
- 对拟合倍数的方法，逐次完整留出一个 10° 经纬块。用其他块的前一期变化和目标变化做单变量无截距最小二乘。每种初始林龄、目标和预测跨度各有一个倍数。倍数限制为 0–2，输出裁至非负。每条地点与林龄轨迹只用该地理块的留出预测评分。
- 在相同的留出划分和约束下，另将所有初始林龄合并拟合，得到每个目标与跨度的共用倍数。两种拟合的误差对照使用同块配对重抽样。
- 报告用所有 **812,280** 条地点与林龄记录计算每个跨度的 RMSE。重抽样以地理块为单位，固定已有的留出预测，抽样 2,000 次并取 2.5% 与 97.5% 分位数。区间表示块间变异。两段预测共享起报点，倍数在同一历史时期的其他地点拟合，时间迁移需要另外检验。
- 图 4 在各林龄段取外推变化量的 5%–95% 区间并按分位点分箱。作图限制仅作用于显示。图 6 先用 10.90645 和 3.39567 分别缩放树高和 AGB，再按等权 MSE 算所在块相对保持状态的比值。222 个图示地理块都至少有 30 个地点。

The fitted predictor learns one no-intercept multiplier per age, target and horizon using all blocks except the held-out one. The common-multiplier control pools the ages using the same folds and constraints. The multiplier is clipped to 0–2 and forecasts are clipped at zero. Intervals summarize 2,000 resamples of the held-out block errors conditional on the fitted predictions. The atlas displays only blocks with at least 30 sites and weights height and biomass equally after scaling by the competition divisors. The full historical scores include all occupied blocks.

网络结构图的来源包括 P1、P8 的封存预测校准记录和 ProfileGRU 的源码。用封存权重核对了输入投影、月度 GRU、年度 GRU 和输出头的形状，该 ProfileGRU 有 473,218 个参数。[结构与源码索引](results/model_architecture.json)

The architecture diagram follows the archived P1 and P8 calibration records and the ProfileGRU source. The saved tensors confirm the shapes of the initial projection, both recurrent units and the prediction head. The illustrated ProfileGRU has 473,218 parameters. [Architecture and source index](results/model_architecture.json)

历史模拟与官方指标说明来自 [CarbonGlobe](https://huggingface.co/datasets/ai-spatial/CarbonGlobe) 与 [IEEE Big Data Cup 竞赛](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge)。底图为 Natural Earth 1:110m 陆地边界，按其公共领域条款使用。[Natural Earth 使用条款](https://www.naturalearthdata.com/about/terms-of-use/)
