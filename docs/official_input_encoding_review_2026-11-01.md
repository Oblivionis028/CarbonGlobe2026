# 官方输入编码来源复核

记录　2026-11-01T12:14:52+08:00

本阶段仍未找到K测试包的官方生成程序或七项初态变换参数，不能将现用R2经验还原标记成官方公式。没有修改数据或追加变换。

已核对的来源：

- 官方模型仓库当前main仍为a9903636，递归目录中未发现K测试打包生成链或提交教程。来源：https://github.com/zhwang0/carbon-globe/tree/a99036367b76a2a7c738bc0e8530a5e57415c2dc
- 历史shapeCO2、shapeMCH和shapeSOI执行转置、重排或时间复制；这些函数本身没有数值平移或缩放。来源：https://github.com/zhwang0/carbon-globe/blob/a99036367b76a2a7c738bc0e8530a5e57415c2dc/LSTM-LSTNet-DeepED/utils/preprocess.py#L161
- 历史标准化使用(value−mean)/(std+1e−10)，不能据此证明K已使用同一变换。来源：https://github.com/zhwang0/carbon-globe/blob/a99036367b76a2a7c738bc0e8530a5e57415c2dc/LSTM-LSTNet-DeepED/utils/func.py#L125
- 官网未来CO₂曲线标为示意，不能用展示值反推或纠正K真实输入。来源：https://github.com/zhwang0/carbon-globe-website/blob/b097d5e0aadf6dfd2b2efeae5335b7c7f9b75ed4/js/forecast.js#L70

本机另直接核对官方小型统计文件：height的标准化为0.09642545*h−1.05165890，AGB 为0.19080649*a−0.64791672；与R2斜率和偏移不同。它们不是同一公式，现有证据也不支持直接替换R2。

需要官方生成程序或处理参数，才能确定K初态及环境编码。静态站点对应只支持来源关系，不能把同地点历史状态当成未来答案。

此次仅只读核查，不训练、不调用 GPU、不发issue、不改数据。完整数值记录：D:\Codex program\2026-10-24\ieee-big-data-cup-2026-carbonglobe-2\outputs\20261101_官方编码来源复核.json
