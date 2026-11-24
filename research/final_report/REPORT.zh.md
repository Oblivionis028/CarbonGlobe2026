# CarbonGlobe 2026 林龄参考与情景预测

[项目首页](README.md) · [English report](REPORT.en.md)

[罗宇轩](https://github.com/Oblivionis028) · 2026-11-17

在 11 月 15 日的最终提交中，我以 P8 为基础，为同地点林龄参考分配了 15% 的预测权重。公榜显示的 MSE 由 0.056 降至 0.055。我按地点和初始林龄配对两种情景的预测，发现两个目标的情景差绝对值中位数均有所降低。 [P8 提交](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-p8-joint-0056) · [最终提交](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

## 两条预测怎样合在一起

竞赛要预测 SSP1-2.6 和 SSP5-8.5 下第 40 年的树高及地上生物量（AGB）。官方评分将树高除以 10.90645、AGB 除以 3.39567，再对两个目标等权计算均方误差。首个 LightGBM 版本的公榜 MSE 为 0.275。图 1 中较早的一次下降来自初态处理。在 C2 的模型和权重固定时，只对树高和 AGB 应用经验逆变换，成绩从 0.165 降至 0.131。将变换扩展至七项生态状态后，成绩为 0.128。[比赛页面](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [CarbonGlobe 数据集论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0b82662b6c32e887bb252a74d8cb2d5e-Abstract-Datasets_and_Benchmarks_Track.html) · [提交记录](results/milestones.json)

![20 次封存提交的公榜分数和最终融合权重](figures/01_score_and_blend.png)

**图 1**　20 次封存提交按先后等距排列。纵轴为对数刻度，日期按北京时间标注。[SVG](figures/01_score_and_blend.svg)

我用公榜反馈校准封存模型的预测，得到 P8。林龄参考分支使用同地点不同林龄的已知初态，在对数林龄轴上插值到初始林龄加 40 年，超出节点范围时取相邻边界值。ProfileGRU 是 P8 上游融合使用的模型之一。它用每年最后一个月的 GRU 隐状态表征该年的环境输入。年度单元逐年更新状态，输出头估计树高和 AGB 的变化量，再分别加到对应的初始值上。 [林龄参考公开实现](https://github.com/Agnuxo1/carbonglobe-emulator-2026/blob/master/TECHNICAL_REPORT.md) · [架构参数和源码索引](results/model_architecture.json)

![0.055 版本的预测链路与 ProfileGRU 结构](figures/01s_network_architecture.png)

**网络结构图**　(a) ProfileGRU 按年展开，虚线将缩放后的初始树高和地上生物量加到网络预测的变化量上。(b) 封存预测经校准后，与同地点林龄参考按 85:15 融合。层宽已与封存权重核对。[SVG](figures/01s_network_architecture.svg)

## 这次融合对两种情景的影响

我将 6,171 个地点的预测按地点和初始林龄配对，共 92,565 对。下表中的情景差为 SSP5-8.5 减 SSP1-2.6，使用提交文件的归一化尺度。

| 第 40 年目标 | P8 情景差绝对值中位数 | 最终融合 | 降幅 |
| --- | ---: | ---: | ---: |
| 树高 | 0.02390 | 0.02030 | 15.05% |
| 地上生物量 | 0.05915 | 0.05030 | 14.96% |

![情景差的分布随初始林龄变化](figures/02_scenario_by_age.png)

**图 2**　上排是情景差绝对值的中位数。下排是最终预测的有符号差值。两层阴影分别覆盖第 10–90 和第 25–75 百分位。[SVG](figures/02_scenario_by_age.svg) · [分组统计](results/future_predictions.json)

图 2 显示，两个目标的情景差随林龄呈现不同变化。从 1 年组到 500 年组，最终方案的树高情景差绝对值中位数由 0.0329 降至 0.0123，AGB 的对应值由 0.0307 升至 0.0708。林龄参考分支在多数配对中的情景差幅度较小。在 P8 与最终预测的情景差绝对值均达到 0.01 的配对中，树高有 1 / 61,528 对改变符号，AGB 有 10 / 67,699 对。 [配对统计](results/future_predictions.json)

![P8 的情景差以及林龄参考对最终差值的贡献](figures/03_scenario_contribution_density.png)

**图 3**　横轴为 P8 的情景差。纵轴为林龄参考的情景差乘以 0.15，即参考分支实际贡献的部分。在纵轴接近零的样本上，最终差值主要由原 P8 差值的 85% 决定。[SVG](figures/03_scenario_contribution_density.svg) · [分箱说明](REPRODUCE.md)

情景差是否更接近模拟结果，需要用成对的模拟终点评价。设同一地点、同一初始林龄下，两种情景的预测误差分别为 $e_{126}$ 和 $e_{585}$。在两种情景权重相同时，配对 MSE 可分解为以下两项。

$$
\frac{e_{126}^2+e_{585}^2}{2}=
\left(\frac{e_{126}+e_{585}}{2}\right)^2+
\frac{(e_{585}-e_{126})^2}{4}.
$$

第一项是两种情景平均水平的平方误差，第二项是情景差的平方误差乘以四分之一。总误差下降时，其中一项仍可能增加。因此，判断本次收窄是否准确，要用两套情景的成对模拟终点分别评分。若进一步要估计环境驱动的作用，还需把初态固定。现有两套输入中，84,293 对（91.1%）的至少一项初始状态相差超过 10⁻⁶。

## 同一条生长趋势用到不同林龄

在生态系统动态模型（ED）的历史模拟中，我先以线性外推为对照。预测第 40 年状态时，我将第 10 到第 20 年的变化量乘以二，并加到起报状态上。以保持起报状态为基准，初始林龄为 1 年时，AGB MSE 降低 34.6%，500 年组增加 134.1%。汇总所有林龄，线性外推使 AGB MSE 增加 71.5%。

![分林龄的线性外推变化量与 ED 模拟变化量](figures/04_historical_growth_ribbons.png)

**图 4**　横轴是截断负值前的二十年外推变化量，纵轴是 ED 模拟的二十年变化量。线为分箱中位数，带为第 10–90 百分位，虚线表示两种变化量相等。[SVG](figures/04_historical_growth_ribbons.svg)

为了检验是否有必要按年龄拟合，历史试验用 54,152 个网格点的 15 种初始林龄，依次留出 263 个 10°×10° 地理块。每轮用其余块的同期模拟数据拟合趋势倍数。共用倍数与分林龄倍数的比较采用相同的留出划分，拟合规则也相同。[原始历史数据](https://huggingface.co/datasets/ai-spatial/CarbonGlobe) · [实验设置](REPRODUCE.md)

| 二十年预测 | 树高 RMSE（m） | AGB RMSE（kg C/m²） |
| --- | ---: | ---: |
| 保持第 20 年状态 | 2.737 | 0.921 |
| 线性外推 | 2.874 | 1.206 |
| 共用拟合倍数 | 2.400 | 0.864 |
| 分林龄拟合倍数 | 2.180 | 0.822 |

相对于共用倍数，分林龄拟合把树高和 AGB 的 MSE 分别降低 17.5% 和 9.6%。对应的地理块重抽样 95% 区间为 [14.6%, 20.7%] 和 [1.6%, 19.0%]。以保持第 20 年状态为基准，两项 MSE 分别降低 36.6% 和 20.4%。这个对照检验的是同一时段内能否推广到留出的地点。倍数能否沿用到另一个时段，可以在更换历史窗口后复查。[完整结果与区间](results/historical_trend.json)

![按初始林龄和预测跨度对照相对误差](figures/05_age_horizon_forest.png)

**图 5**　补充十年预测和各初始林龄的结果。点是相对保持状态的 MSE 比值，线是地理块重抽样区间。[SVG](figures/05_age_horizon_forest.svg)

![二十年历史预测误差的经纬度分布](figures/06_geographic_error_atlas.png)

**图 6**　图中 222 个地理块各包含至少 30 个地点。与保持状态相比，线性外推在 83 块降低合并误差，分林龄拟合在 205 块降低误差。树高和 AGB 分别按竞赛尺度归一化后等权合并。[SVG](figures/06_geographic_error_atlas.svg) · [Natural Earth 底图](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/)

[数据来源、出图脚本及复算命令](REPRODUCE.md)
