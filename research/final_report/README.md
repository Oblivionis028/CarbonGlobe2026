# CarbonGlobe 2026

简体中文 · [English](README.en.md) · [研究报告](REPORT.zh.md)

我在本报告中复核了 **Aether** 参加 IEEE Big Data Cup 2026 CarbonGlobe 竞赛的最终方案。我们根据森林初态与未来环境序列预测第 40 年的树高和地上生物量。首个 LightGBM 提交的公榜均方误差（MSE）为 0.275。11 月 15 日，最终融合方案的公榜 MSE 为 **0.055**。 [比赛页面](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge) · [最终提交](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055)

![最终提交的融合流程与 ProfileGRU 结构](figures/01s_network_architecture.png)

最终提交为同地点林龄参考赋予 15% 权重，其余权重由 P8 预测承担。我复查了 92,565 对同地点、同初始林龄的预测，发现两种未来情景之间的预测差值绝对值中位数缩小了约 15%。若能取得成对的模拟终点，即可分别评价平均预测水平与情景差的误差。

我在历史模拟中以保持起报状态为基准，检验将过去十年的变化率外推二十年的效果。初始林龄为 1 年时，地上生物量 MSE 降低 34.6%。初始林龄为 500 年时，MSE 增加 134.1%。 [历史误差地图](figures/06_geographic_error_atlas.png)

[复算与矢量图](REPRODUCE.md) · [20 次提交记录](results/milestones.json)
