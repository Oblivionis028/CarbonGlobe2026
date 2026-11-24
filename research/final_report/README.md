# CarbonGlobe 2026

简体中文 · [English](README.en.md) · [研究报告](REPORT.zh.md)

这是我的 IEEE Big Data Cup 2026 CarbonGlobe 参赛项目。赛题给出森林的初始状态和未来环境序列，要求预测第 40 年的树高与地上生物量。首个 LightGBM 提交的公榜均方误差（MSE）是 0.275。11 月 15 日，封存的融合方案得到 **0.055**。[比赛页面](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [最终提交](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

![最终提交的融合流程与 ProfileGRU 结构](figures/01s_network_architecture.png)

最后一次提交沿用 P8 的预测，把其中 15% 换成了同地点的林龄参考。回看 92,565 对同地点、同初始林龄的预测，两种未来情景的差值绝对值中位数缩小了约 15%。有了成对的模拟终点，就能把两个情景的平均水平和情景间差值分别评分。

历史模拟也给了一个值得保留的对照。把前十年的变化速度外推二十年，对初始林龄为 1 年的林分，地上生物量 MSE 比保持起报状态低 34.6%。同样的方法用在 500 年组，误差反而高 134.1%。[历史误差地图](figures/06_geographic_error_atlas.png)

[复算与矢量图](REPRODUCE.md) · [20 次提交记录](results/milestones.json)
