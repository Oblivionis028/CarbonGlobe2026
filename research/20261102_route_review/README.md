# 技术路线复查的可核查摘要

我保留了当前最佳的融合权重、36次实际公开成绩、历史复查分项统计、CO₂范围核查和本阶段只读检查。这些都是汇总或配置，不包含原始样本、逐行预测、模型权重或账号凭据。

- [完整审查](../../docs/technical_route_review_2026-11-02.md)
- [实际公开成绩](public_scores.json)
- [LB3权重及处理顺序](best_blend.json)
- [历史重放统计](historical_replay_summary.json)
- [CO₂单变量范围](CO2_support_summary.json)
- [本轮只读检查](read_only_checks.json)

`replay_best_historical.py`与`finalize_best_replay.py`保留原工作区版本；它们依赖本地训练缓存、旧权重、原预测和工作区位置，部分脚本会写入新的本地分析目录。请先阅读，不要把它们当作可无条件重复执行的安装检查。汇总结果中的R2模拟不是官方编码证明，也不是未来或私榜评价。

实际冻结训练源码另见[训练源码索引](trained_source_index.json)，其中记录源码与封存包哈希的对应关系。
