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

我们使用 LightGBM 根据气候统计特征和初始状态预测终点，并用 GRU、Transformer 等模型处理环境时间序列。LB3 汇集各模型的预测，P8 在此基础上进行联合校准。最终方案按 **85% P8** 和 **15% 同地点林龄参考**融合。林龄参考使用官方测试数据中同一地点、不同林龄的原始初态，在对数林龄轴上插值到初始林龄加 40 年。

![最终融合流程及其中一个 ProfileGRU 分支的结构](research/final_report/figures/01s_network_architecture.png)

| 阶段 | Kaggle 公榜 MSE ↓ |
| --- | ---: |
| 首次 LightGBM | 0.275 |
| 多林龄 LightGBM 与 GRU 等权融合 | 0.088 |
| LB3 多版本融合 | 0.064 |
| P8 联合校准 | 0.056 |
| P8 与林龄参考融合 | **0.055** |

我们使用公榜反馈选择融合方案并校准预测。各项历史模拟实验的评价划分、时段和指标均在对应报告中说明。

## 复现与资料

| 入口 | 可以核对的内容 |
| --- | --- |
| [最终融合复现](docs/final_replay.md) | 从封存 P8 预测和官方初态重建 185,130 行提交值，并核对 SHA-256 |
| [中文技术报告](research/final_report/REPORT.zh.md) · [English report](research/final_report/REPORT.en.md) | 模型结构、情景差异、分林龄和地理块的历史模拟结果 |
| [图表复算](research/final_report/REPRODUCE.md) | 用随附汇总数据重画七张图，或用官方数据重算分析 |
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
