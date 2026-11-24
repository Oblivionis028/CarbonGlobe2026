# 论文图表文件说明

我为同一组结果制作了中文（`zh`）和英文（`en`）图件。两个版本共用数据、样本和区间估计。

每幅图提供 600 dpi PNG、矢量 PDF、可编辑 SVG 和 180 dpi 预览 PNG。PDF 嵌入 TrueType 字体，适合排版。SVG 保留可编辑文本，渲染时依赖相应字体。

图1、图2宽182 mm；图3宽88.9 mm。Arial用于英文与数字，宋体用于中文，正文标签约9–9.5 pt。图注见各语言目录的captions.txt。

图2和图3的阴影/误差棒为338站点重抽样2000次的95%百分位区间。同一站点的15个林龄一起抽取，多个模型使用同一组抽样。它们不包括训练随机性、模型选择和不同站点间空间相关的影响。

图1展示3个随机种子的配对原始结果与均值，不将3次训练的标准差画成置信区间。

`figure_data_and_methods.json` 记录数据来源校验值、均值、区间和图形尺寸。我依据已有预测复算统计量，原始数据、模型权重和提交文件由原项目存放。

参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/resolution-and-size/
参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/file-formatting/
