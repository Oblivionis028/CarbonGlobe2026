# 给主办方的数据处理问题草案

我整理了以下拟提交至竞赛讨论区的问题，用于向主办方核实数据处理约定。记录时，草案仍处于内部审阅阶段。

**中文说明**

我希望主办方明确测试初始状态中负值的含义、是否存在适用的还原参数，以及隐藏终点标签是否经过相同的转换。

下方英文草案以聚合统计说明问题，可供审阅。

---

**Title: Clarification on test_y0 units, forcing transformations, and historical/future overlap**

Hello organizers,

We are training on the designated CarbonGlobe release and would like to clarify the preprocessing of the public competition arrays before finalizing inference.

1. In both scenarios, `test_y0` contains negative height, AGB and soil-carbon values. Their minima are approximately -0.900947, -0.401412 and -0.532395. Are these values physical states, standardized states, or outputs of another transformation? Could you provide the exact transformation and parameters, or a minimal loading example?

2. Is the hidden year-40 target in the same numerical representation as `test_y0` before the documented division by 10.90645 and 3.39567? In particular, should any inverse transformation be applied to the initial states or model outputs?

3. We found that many static soil-feature profiles in the public forcing arrays correspond to historical CarbonGlobe profiles after a fixed per-feature scaling and offset. The Kaggle and Hugging Face training `data_stats.npz` arrays are identical. Is there a separate transformation for the competition forcing arrays, and are its parameters available?

4. Is historical/future reuse of locations intended, and were the hidden future labels generated independently of the published historical trajectories? We found no byte-identical full forcing sequences, but would like to avoid accidentally using overlapping target information.

The public README mentions `tutorials/03_submission_tutorial.ipynb`; could you share its current official location, together with any test-data preparation documentation?

Thank you.
