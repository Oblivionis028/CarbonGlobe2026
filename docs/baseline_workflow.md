# 前期训练流程与 LB3 实验记录

我整理了截至 2026 年 11 月 2 日的技术路线、历史成绩和训练入口。以下示例命令均从仓库根目录运行。 [最终参赛方案](../README.md)

**当时已确认的最佳公榜 MSE 为 0.064，由 LB3 多版本融合取得。** 成绩来自我手动提交后的官方评分。当时的实验目标是将公榜 MSE 降至 0.051 以下。

这一阶段以既有实验复查和版本整理为主。LB4、LB5、LB6 的公榜 MSE 分别为 0.066、0.065、0.068，均高于 LB3 的 0.064。我保留了 LB3 及各对照版本。

- [我对完整技术路线的复查与后续顺序](technical_route_review_2026-11-02.md)
- [0.064模型的重建与历史检查](LB3_historical_replay_2026-11-02.md)
- [36次实际公开成绩](public_score_registry_2026-11-02.md)
- [LB3的融合权重与处理顺序](../research/20261102_route_review/best_blend.json)
- [10月31日至11月2日的实验源码](../research/sprint_20261031_20261102/README.md)
- [版本沿革](../CHANGELOG.md)

## 目前的判断

我按 R2 假设在两组历史检查集上重放预测，LB4、LB5、LB6 的误差均低于 LB3。公榜上的排序相反。这一差异限制了按历史结果选择未来候选的可靠性。我将核对初态处理、环境响应和验证任务的对应关系列为优先事项。

R2仍是经验还原，未得到官方生成公式确认。林龄参考可以提供已知初态信息，但不是未来真实生长轨迹。完整模型、训练规模和历史分数，都不能直接换算成排行榜提升。

## 当前结果

| 方案 | 实际公开 MSE | 说明 |
|---|---:|---|
| LB3 | **0.064** | 当前最佳，利用既有公开反馈校准的多版本融合 |
| LB2 | 0.068 | 较早的反馈融合 |
| LB1 | 0.071 | 三种既有预测的固定凸组合 |
| LB4 | 0.066 | 75% LB3＋25%新 XGBoost 预测 |
| LB5 | 0.065 | 树高保持LB3，AGB 采用LB4 |
| LB6 | 0.068 | 85% LB3＋15% DHT1 |
| NC1 / NCW5 | 0.084 / 0.084 | 去CO₂及地点加权路线 |
| V3.3仅更新树高的融合 | 0.085 | 原0.085版本保留 |
| V3.4完整 AGB 路线 | 0.086 | 完善 AGB 分支及三个 GRU |
| V3.4完整时序注意力 | 0.119 | 月度、年度、林龄的完整注意力单模型 |
| 原 LightGBM—GRU 等权融合 | 0.088 | 早期有15林龄信息的工作基准 |

这些公开成绩已用于项目迭代，不是独立研究测试。不同版本的历史输入规则可能不同；需要比较时请查相应报告，不能把旧历史分数都当作统一测试输入下的新测量。完整成绩见[提交记录](public_score_registry_2026-11-02.md)。

## 训练范围与保存

主要后续模型使用52,814训练站点、15种林龄、40年环境，共792,210条轨迹；保留338个验证站点及1000个历史检查站点。历史检查集已多次查看，不能继续称为新的盲测。LB3还包含早期3,035站点 LightGBM 的冻结预测，是不同版本的组合。

原始大数组只读、分批读取；数据、权重和完整提交CSV留在本地，Kaggle 由我手动提交。GitHub只保存代码、配置、图表和结果摘要。本次没有新建Release或更改 Kaggle 最终选择。

项目主代码位于`src/carbonglobe/`；V3.4及年度实验位于`scripts/v34/`、`scripts/p1_state_process/`、`scripts/p2_annual_20261031_114535/`。近期外部工作区代码保留在`research/sprint_20261031_20261102/`，含本机路径和冻结快照依赖；它是追溯记录，不是已经完成的新机器一键训练工具。

主环境使用`pyproject.toml`和`uv.lock`。XGBoost、SciPy及scikit-learn的部分分析另用独立环境，实际版本见[源码快照说明](../research/sprint_20261031_20261102/README.md)。本次整理没有升级依赖或覆盖旧权重。

以下保留V0.1—V1的历史运行说明，具体输入策略和训练规模按对应版本解释。

## V1训练与补充实验

在按下方说明配置环境和数据后，可运行：

```powershell
.\.venv\Scripts\python.exe -B scripts/run_v1.py lightgbm
.\.venv\Scripts\python.exe -B scripts/run_v1.py deeped
```

配置位于`configs/v1.json`。DeepED保留256单元、七指标分支的完整结构，约1,210万参数，最多60轮，并按完整40年验证结果提前停止。本机记录为30轮停止、最佳第25轮。它是 PyTorch 改写实验，不能视为官方 TensorFlow 代码的严格复现。

`scripts/run_closeout.py`和`configs/v1_closeout.json`保存了首次提交处理与补充实验入口；它们依赖已归档的本地运行目录和模型，用于复现本项目的已有记录。新训练的模型会得到新的运行目录，不会自动替换首次提交版本。作图脚本为`scripts/render_v1_publication_report.py`，另需NumPy 2.5.4、Matplotlib 3.11.2；它只读取已有预测，不重新训练。

## 保留的V0.1流程


这是一个本地训练、验证和候选生成项目。原始数据只读，数据、模型权重和预测文件不纳入 Git。程序没有上传或 Kaggle 正式提交命令。

### V0.1基础路线

固定官方站点划分 → 分块提取气候均值、趋势及季节变化 → Ridge 对照 → 小型 PyTorch 残差 MLP → 重载验证 → 双情景草稿预测 → 提交前检查。

- 训练站点 3,035，验证站点 338，全部 15 个林龄；同一站点的全部林龄一起划分。
- 输入 `(site,40,12,136)`，历史标签 `(site,41,12,7)`；初始年为 0，终点年为 40。
- 预测最终 height、agb；固定除数为 10.90645、3.39567；按两列等权 MSE 选模型。
- `res_train4_test8.npz` 的训练部分含官方验证站点，本流程不使用它。
- 测试初态提供值中存在负数，两个情景的初态也有差异，推理时须分别读取。V0.1当时按原样读取，后续R1/R2经验处理与它分别保留。

## 环境

Windows 11 / Python 3.12 / uv，GPU 为 RTX 4060 Laptop。依赖定义在 pyproject.toml，锁定文件在 uv.lock。

在 PowerShell 打开项目目录后：

```powershell
uv sync --inexact --frozen
.\.venv\Scripts\python.exe -B scripts/run.py doctor
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`--inexact` 保留环境中已有的 Kaggle 等额外工具；`--frozen` 使用已保存的锁定文件。doctor 检查 NumPy 数据桥接、CUDA 前向/反向、优化器更新、混合精度和小型合成任务收敛，不读取比赛数据。

## 数据位置

默认相对路径：

```text
data/carbonglobe/
  train.csv, val.csv
  data_global/glob_X_fea.npy
  data_global/glob_Y001.npy ... glob_Y500.npy
data/competition/public/
  test_ssp126.npz, test_ssp585.npz
  sites_ssp.csv, sample_submission.csv
```

原始测试目录的项目内副本在前期审计中已确认逐文件一致。需要切换路径时，在项目根目录创建 `paths.local.json`，仅覆盖 data_dir、test_dir、artifact_dir；该文件被 Git 忽略。

```json
{
  "test_dir": "D:/datasets/CarbonGlobe/competition/public"
}
```

V0.1训练参数位于configs/baseline.json，V1参数位于configs/v1.json。原始数据目录中不能放衍生输出。

## 从训练到候选

```powershell
.\.venv\Scripts\python.exe -B scripts/run.py prepare
.\.venv\Scripts\python.exe -B scripts/run.py train --kind ridge
.\.venv\Scripts\python.exe -B scripts/run.py train --kind mlp
```

另有只改变标准化输入限幅的对照配置：

```powershell
.\.venv\Scripts\python.exe -B scripts/run.py train --kind mlp --config configs/robust_mlp.json
```

该配置将模型收到的全部标准化特征（包括标准化后的初始状态特征）限制在 [-8,8]，不改动原始数组、初始状态单位、残差基值或预测输出。它是减轻分布外外推的启发式对照，不代表恢复了真实未来分布；预测使用模型自身保存的同一限幅参数。

训练命令末尾打印 `RUN_DIR=...`，并生成模型、训练集归一化参数、每轮历史、验证指标和 Markdown 日志。缓存保存在 artifacts/cache，输入文件元数据及索引哈希变化会生成新的缓存；已有缓存会核验其内容哈希。

选择经过检查的运行目录后，将下方路径换成真实运行目录：

```powershell
$runDir = 'artifacts/runs/实际运行目录'
.\.venv\Scripts\python.exe -B scripts/run.py evaluate --run-dir $runDir
.\.venv\Scripts\python.exe -B scripts/run.py predict --run-dir $runDir
.\.venv\Scripts\python.exe -B scripts/run.py validate --submission 'artifacts/submissions/DRAFT_实际运行目录.csv'
```

候选共 185,130 行，顺序与样例完全一致。模型输出已经按竞赛固定均值缩放，不要再除一次。两情景分别读取各自的气候及初始状态，按 32 个站点分块推理。

`validate` 只验证列、ID、行数和有限值，不能单从 CSV 数字证明尺度正确；尺度依据来自模型配置和预测记录。

`predict` 还会抽样检查未限幅输入的分布变化、负预测，以及预测超出历史训练终点范围的比例。超过 20 个训练标准差、或某目标超出历史范围的比例超过 5%，都会要求进一步审查。这些阈值是首轮审查规则，不是官方竞赛规则或物理硬边界。已经生成的草稿也可单独运行 `diagnose --run-dir ... --submission ...`。

## 提交条件

每个候选旁边都有 JSON 与 Markdown 检查记录。默认 `test_initial_state_semantics_confirmed=false`，因此即使格式通过，记录也会显示未完全具备正式提交条件。这个标记不是数值修正开关，只有取得明确的数据处理依据后才应调整并重新生成候选。

另需确认使用完整官方训练/验证划分、超过本地初始状态保持不变参照、模型重载一致。技术检查通过不等于预测已可靠。首次探索性提交已由我手动完成，本项目代码不自动执行 Kaggle 提交。

## 输出和日志

| 位置 | 内容 |
|---|---|
| artifacts/environment/doctor.md | PyTorch / CUDA 检查日志 |
| artifacts/cache/.../prepare.md | 特征构建日志 |
| artifacts/runs/.../run.md | 参数、每轮训练/验证、最终分数、林龄分数和模型哈希 |
| artifacts/runs/.../metrics.json | 可机器读取的指标及重载验证结果 |
| artifacts/submissions/DRAFT_...md | 提交文件检查与未解决问题 |
| docs/ | 适合版本控制的流程说明、建仓指导和整理后的工作日志 |

artifacts 整体被 Git 忽略，包含从数据派生的特征、权重和预测。可将不包含原始样本的结果摘要手工整理到 docs 中。

## 复现与限制

首轮固定随机种子、数据划分和 CPU 线程，固定依赖版本；GPU 结果跨硬件或软件版本不保证逐位一致。MLP 最多 20 epoch、4 轮早停，FP32，批次 256；Ridge 只比较三个预定强度。

直接终点基线压缩了输入，不能替代对逐年动力学的评估。后续应以同划分对照年度状态更新模型，且完整递推到第 40 年。初次公榜成绩不能作为大改架构的唯一依据。

实际安装、三次训练结果、草稿问题和首次提交前待办见 [执行日志](execution_log_2026-10-25.md)。GitHub 建仓步骤见 [建仓指南](github_setup.md)。

参考：[竞赛数据说明](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data)、[原基准代码](https://github.com/zhwang0/carbon-globe)、[官方 PyTorch 安装](https://pytorch.org/get-started/locally/)。
