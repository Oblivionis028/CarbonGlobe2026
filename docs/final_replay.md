# 复现最终提交 | Replay the final submission

[项目首页](../README.md) · [Project home](../README.en.md) · [图表复算 / Reproduce the figures](../research/final_report/REPRODUCE.md)

我使用封存的 P8 预测和两个情景的官方测试初态复现了最终融合。脚本在 Python 3.12 和 NumPy 环境下运行，从两个官方 NPZ 文件中各读取 `test_y0`。

I reproduced the final blend from the archived P8 predictions and the official test initial states for both scenarios. The script runs with Python 3.12 and NumPy and reads `test_y0` from each official NPZ.

## 输入 | Inputs

1. 从 [P8 Release](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-p8-joint-0056) 下载 `CarbonGlobe_P0040_P8_joint6_roundingAware_nonnegative.csv`，存到仓库根目录下的 `artifacts/replay/`。 Download the P8 file to `artifacts/replay/` under the repository root.
2. 将 Kaggle 提供的 `test_ssp126.npz` 和 `test_ssp585.npz` 放在同一个目录，下面以 `/path/to/competition/public` 表示。 Put the two official test archives in the same directory. [Kaggle 数据 / Data](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data)
3. 核对原始 P8 CSV 的 SHA-256，保留其原始行顺序。 Verify the P8 file digest and keep its original row order.

```text
e2593f90cbe57fe1b59611b04e3fe1df297504533969f4f9d507b30428d686b2
```

## 重放 | Run

在仓库根目录运行，替换测试数据路径，输出文件使用新路径。 Run from the repository root with your test directory and a new output filename.

```shell
python -m pip install "numpy>=2.0"
python docs/history/2026-11-15/scripts/github_release_anchor15_replay.py --p8 "artifacts/replay/CarbonGlobe_P0040_P8_joint6_roundingAware_nonnegative.csv" --test-dir "/path/to/competition/public" --output "artifacts/replay/anchor15_rebuilt.csv"
```

## 核对 | Verify

本次重新运行生成了 185,130 行预测，和 [0.055 Release](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/milestone-anchor15-0055) 中的 `CarbonGlobe_Final_P8_85_Anchor15_nonnegative.csv` 逐字节一致。 The rebuilt CSV has 185,130 prediction rows and matched the archived final CSV byte for byte.

```text
rows=185130 sha256=45b7907fdf9e99d10f695f4ecb548789f33ed8e572c15b6c4343ba1b1610bb19
```

还可以用 [情景分析脚本](../research/final_report/REPRODUCE.md#从官方数据复算--recalculate-from-the-source-files) 对照官方 `sample_submission.csv` 核对行 ID 和顺序，并复算两情景的变化。 The scenario analysis also checks the row IDs against the official sample and recomputes the scenario contrasts.

完整权重重新运行需单独取得含 38 个模型检查点的封存包，入口为包内的 `reproduce.py`，依赖和运行方式见包内 README。 Checkpoint replay requires the separate frozen archive with 38 checkpoints. Its `reproduce.py` and README describe that workflow.
