# CarbonGlobe 2026

简体中文 · [English](README.en.md)

**Aether** 团队在 2026 IEEE Big Data Cup AI Emulation Challenge 中获得 **二等奖**。

<p align="center">
  <a href="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.pdf">
    <img src="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.png" width="528" alt="罗宇轩、冯子哲获 2026 IEEE Big Data Cup AI Emulation Challenge 二等奖的证书">
  </a><br>
  罗宇轩、冯子哲<br>
  2026 年 12 月 17 日 · <a href="docs/awards/IEEE_Big_Data_Cup_2026_Award_Top2.pdf">获奖证书（PDF）</a>
</p>

我们以森林初始状态和未来环境序列为输入，预测 SSP1-2.6 和 SSP5-8.5 两种情景下第 40 年的冠层高度与地上生物量（AGB）。模型以 CarbonGlobe 的生态系统动力学模拟结果为训练目标。

- 主办方在留出测试集上重新运行参赛模型后，Aether **入围八强**。
- **Kaggle 公榜归一化 MSE 为 0.055**。首个 LightGBM 基线得分为 0.275，最终融合方案的提交编号为 `58366747`。 [最终版本](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055) · [成绩核验](docs/history/2026-11-15/reports/2026-11-15_0.055官方成绩和提交时间核验.md)

## 参赛团队

| 成员 | 所属单位 |
| --- | --- |
| [罗宇轩](https://github.com/Oblivionis028) | 海南师范大学生命科学学院 |
| 冯子哲 | 湖北文理学院湖北科创学院（隆中） |

## 最终解法

一片 20 年生的森林，再过 40 年，冠层会有多高，地上生物量会有多少？我们对这两个目标分别做加权预测。

- **模型预测占 85%**。LightGBM 使用气候统计特征，GRU 和 Transformer 处理逐月环境数据。我们将 19 份预测加权融合为 LB3，在 P1 中调整冠层高度，再在 P8 中联合校准两个目标。
- **同地点林龄参考占 15%**。官方测试数据为每个地点提供了 15 个林龄下的森林初始状态。要估算林龄 60 年时的参考值，我们在同一地点选取 50 年和 70 年两个林龄的初始值，在对数林龄轴上插值。

![19 份预测经 LB3 融合、P1 高度调整和 P8 联合校准后，与同地点林龄参考按 85% 和 15% 融合](docs/figures/architecture/overview.svg)

[查看全部五张图（PDF）](docs/figures/architecture/CarbonGlobe-2026-Figures.pdf) · [模型参数与融合权重](research/final_report/results/model_architecture.json)

| 阶段 | Kaggle 公榜 MSE ↓ |
| --- | ---: |
| 首次 LightGBM | 0.275 |
| 多林龄 LightGBM 与 GRU 等权融合 | 0.088 |
| LB3 多版本融合 | 0.064 |
| P1 冠层高度调整 | 0.062 |
| P8 联合校准 | 0.056 |
| P8 与林龄参考融合 | **0.055** |

我们使用公榜反馈选择融合方案并校准预测。各项历史模拟实验的评价划分、时段和指标均在对应报告中说明。

### 模型结构与林龄参考

下面三个模型处理 40 年环境数据的方式各不相同。它们都先预测冠层高度和地上生物量相对初始状态的变化量，再将变化量加到相应的归一化初始值上。

<details>
<summary><strong>LightGBM</strong> · 用气候统计特征分别预测两个目标</summary>

我们对 136 个环境变量分别计算均值、趋势和季节性，得到 408 个气候特征。加上 7 项初始状态、初始林龄的对数编码，以及同一地点 15 个林龄的冠层高度和地上生物量，共有 446 个输入特征。两组树分别预测冠层高度和地上生物量的变化。

![LightGBM 将 446 个特征输入两组提升树，分别估计冠层高度和地上生物量的变化](docs/figures/architecture/lightgbm.svg)

[特征构建](src/carbonglobe/profile_data.py) · [模型训练](src/carbonglobe/profile_lgb.py)

</details>

<details>
<summary><strong>ProfileGRU</strong> · 逐月读取环境数据，逐年更新森林状态</summary>

月度 GRU 依次读取一年中 12 个月的数据，用最后一个月的隐状态表示这一年的环境条件。年度 GRU 从森林初始状态出发，结合每年的环境信息和同地点的林龄数据，逐年更新隐状态，直到第 40 年。

![月度 GRU 用 128 个单元编码每年的环境条件，年度 GRU 用 256 个单元逐年更新隐状态](docs/figures/architecture/profile-gru.svg)

[模型定义](src/carbonglobe/profile_gru.py) · [逐年计算过程](src/carbonglobe/v2_closeout.py)

</details>

<details>
<summary><strong>ProfileTransformer</strong> · 在年内和年际使用不同的注意力范围</summary>

在同一年内，每个月都可以关注全部 12 个月。我们对各月的编码取平均，再加入森林初始状态、林龄和时间信息。年度编码器使用因果注意力，计算某一年的表示时只能看到当年及之前的年份。

![方形矩阵表示年内 12 个月之间的完整注意力，下三角矩阵表示 40 年间的因果注意力](docs/figures/architecture/profile-transformer.svg)

[模型定义](src/carbonglobe/transformer.py) · [训练配置](configs/v3_transformer.json)

</details>

<details>
<summary><strong>同地点林龄参考</strong> · 从 20 年生到 60 年生的预测示例</summary>

以 SSP1-2.6 情景下 2306 号地点的 20 年生森林为例，40 年后林龄为 60 年。按对数林龄插值时，50 年和 70 年的权重分别为 45.8% 和 54.2%，得到的归一化冠层高度参考值为 0.5599。将 P8 预测值 0.7715 与参考值 0.5599 按 85% 和 15% 加权，最终预测为 **0.7398**。地上生物量也按相同方法计算。

![2306 号地点不同林龄的初始冠层高度、60 年的插值结果及两项指标的最终预测](docs/figures/architecture/age-reference.svg)

[林龄插值与融合代码](docs/history/2026-11-15/scripts/github_release_anchor15_replay.py) · [复现最终提交](docs/final_replay.md)

</details>

## 复现与资料

| 入口 | 可以核对的内容 |
| --- | --- |
| [最终融合复现](docs/final_replay.md) | 从封存 P8 预测和官方初态重建 185,130 行提交值，并核对 SHA-256 |
| [中文技术报告](research/final_report/REPORT.zh.md) · [English report](research/final_report/REPORT.en.md) | 模型结构、情景差异、分林龄和地理块的历史模拟结果 |
| [技术报告图表复算](research/final_report/REPRODUCE.md) | 用随附汇总数据重画报告中的七张图，或用官方数据重算分析 |
| [20 个里程碑](docs/history/2026-11-15/reports/2026-11-15_GitHub公榜里程碑发布记录.md) · [Releases](https://github.com/Oblivionis028/CarbonGlobe2026/releases) | 历次封存提交、公开分数及提交和发布时刻 |
| [前期训练流程](docs/baseline_workflow.md) · [实验档案](docs/history/README.md) · [变更记录](CHANGELOG.md) | 历史基线、训练命令和实验记录 |

## 参考文献

1. Z. Wang et al. *CarbonGlobe: A Global-Scale, Multi-Decade Dataset and Benchmark for Carbon Forecasting in Forest Ecosystems*. NeurIPS 2025, Datasets and Benchmarks Track. [论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0b82662b6c32e887bb252a74d8cb2d5e-Abstract-Datasets_and_Benchmarks_Track.html) · [数据集](https://huggingface.co/datasets/ai-spatial/CarbonGlobe) · [基线代码](https://github.com/zhwang0/carbon-globe)
2. L. Ma et al. *Global evaluation of the Ecosystem Demography model (ED v3.0)*. Geoscientific Model Development, 15(5), 1971–1994, 2022. [论文](https://gmd.copernicus.org/articles/15/1971/2022/)
3. G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017. [论文](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
4. K. Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014, 1724–1734. [GRU 论文](https://aclanthology.org/D14-1179/)
5. A. Vaswani et al. *Attention Is All You Need*. NeurIPS 2017. [Transformer 论文](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
6. IEEE Big Data Cup 2026. *AI Emulation Challenge*. [Kaggle 竞赛页面](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge)
7. Lucas Bruzzone. *CarbonGlobe: from 0.142 to 0.060*. [Kaggle 公榜融合笔记](https://www.kaggle.com/code/lucasbruzzone/carbonglobe-from-0-142-to-0-060)
8. Francisco Angulo de Lafuente (Agnuxo1). *Technical report — IEEE BigData Cup 2026, AI Emulation Challenge (CarbonGlobe)*. 2026. [林龄参考技术报告](https://github.com/Agnuxo1/carbonglobe-emulator-2026/blob/master/TECHNICAL_REPORT.md) · [代码](https://github.com/Agnuxo1/carbonglobe-emulator-2026)
