# 11 月 9 日成绩归属与公开方法核对

参赛者最新回报为 `0.056`，并于 11 月 9 日明确确认：这条回报对应 **P14（25% 延长训练）**。此前的只读 Kaggle 查询也查到 P14（编号 58126802）为 `COMPLETE / 0.056`，P8（编号 57933085）同为 `COMPLETE / 0.056`。P15 未提交、没有公榜成绩。最佳指针继续指向 P8。

核对了竞赛公开的三个笔记本。ForestCast 冻结权重仅以 12,000 个历史地点训练，作者随权重提供的旧公榜分数为 0.309；不构成当前 0.056 的替代方案。另一个四折 LightGBM/XGBoost 笔记本提出使用全部约 54,000 个历史地点与按地点分组验证；本项目已用 52,814 个地点训练主要模型，故“扩大到全量”不是尚未尝试的突破点。公开笔记本未提供可核实的优于当前 P8 的竞赛分数。

P15 保持备选未评分。CO₂ 修正实验独立于 P15，但其历史模拟结果不能直接推断未来公榜，因此暂不声称它能达到 0.04。

公开来源：[ForestCast 笔记本](https://www.kaggle.com/code/giswlh/forestcast-climate-fingerprints-lightgbm)、[ForestCast 权重说明](https://www.kaggle.com/datasets/giswlh/forestcast-reference-lightgbm-weights)、[全量折叠训练笔记本](https://www.kaggle.com/code/amirhosseinkarimiee/notebook04039c2d24)。下载的公开源码仅用于阅读，保存在 `work/public_methods_20261109/`；原始 CG/K 数据未改动。
