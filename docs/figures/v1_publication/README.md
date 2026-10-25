# 论文图表文件说明

zh：中文图；en：英文图。两种语言的数据、样本和区间完全相同。

每图包含600 dpi PNG、矢量PDF、可编辑SVG与180 dpi预览PNG。论文排版优先使用PDF，SVG保留文字供后续编辑。PDF嵌入TrueType字体；SVG的文字显示需要相应字体。

图1、图2宽182 mm；图3宽88.9 mm。Arial用于英文与数字，宋体用于中文，正文标签约9–9.5 pt。图注见各语言目录的captions.txt。

图2和图3的阴影/误差棒为338站点重抽样2000次的95%百分位区间。同一站点的15个林龄一起抽取，多个模型使用同一组抽样。它们不包括训练随机性、模型选择和不同站点间空间相关的影响。

图1展示3个随机种子的配对原始结果与均值，不将3次训练的标准差画成置信区间。

figure_data_and_methods.json保存数据来源校验值、均值、区间及图形尺寸。所有统计均由已有预测重新计算，没有训练新模型。原始数据、权重和提交文件不在此压缩包内。

参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/resolution-and-size/
参考：https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/file-formatting/
