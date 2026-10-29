# CarbonGlobe 2026

**V3.1实验设计已整理，尚未启动。** 先做全站点20年固定／变化起点对照，通过预设门槛再做40年；候选保持原0.088家族权重，只替换同一个GRU成员。见[具体设计与继续条件](docs/v31_experiment_design_2026-10-29.md)。

**2026-10-29三份候选已完成评分：Transformer为0.124，U1为0.156，U2为0.131。** U1、U2分别比旧版降低约16.1%、25.1%的公开MSE；当前最佳保持0.088。11:13核对时今日剩余2次额度，下一轮训练尚未启动。见[结果与下一步](docs/three_submission_results_2026-10-29.md)。

**四项补充诊断已完成。** 旧S2/C3原样预测完整复现，两份还原候选核验通过；Transformer前20年全站点训练与后20年检查完成。 见[执行安排与进度入口](docs/followup_launch_2026-10-28.md)及[汇总报告](docs/followup_diagnostics_2026-10-28.md)。

**V3首轮两组全量模型已于2026-10-28 15:57完成。** 58轮提前停止，3份完整候选及封存复核通过；单独Transformer尚未超过旧GRU，固定融合虽改善本地误差，公开榜为0.096，未胜过原0.088；见[实际评分与调整](docs/v3_first_submission_result_2026-10-28.md)。详见[完成结果](docs/v3_first_full_results_2026-10-28.md)。

**V3首轮两组全量训练已于2026-10-28 13:29启动。** 保留全部52,814训练站点和15林龄；批次512、1,024站点分块及单块预读。17项检查通过，首轮154.9秒，断点已保存，见[实际启动与加速记录](docs/v3_transformer_running_2026-10-28.md)。跨时期训练已完成，另外两个40年随机起点尚未启动。

**15林龄全量实验已于2026-10-28 08:43完成**：8次配对运行、16组方案，全部52,814训练站点；168项封存文件复核通过。新增信息改善验证，但历史检查与跨时期结论有差异，见[完成复核](docs/profile_full_results_2026-10-28.md)及[推荐提交](docs/profile_submission_plan_2026-10-28.md)。本地前置工作已完成，四份推荐文件已由用户手动提交，当前V3进度见上方。

**当前最佳公开榜为0.088**：有15林龄初态信息的LightGBM与GRU各占一半，各类内部平均三个随机起点。相对旧R2的0.128，MSE降低31.25%；官方于2026-10-28 12:13查询返回第94名。四份新提交均评分完成，见[实际结果与封存记录](docs/profile_submission_results_2026-10-28.md)。旧R2及全部对照保留。

V2全量收尾实验已于**2026-10-27 19:24完成**：52,814训练站点，12个模型全部完成重载检查并本地归档；见[完成复核与主要结论](docs/v2_closeout_review_2026-10-27.md)和[完整实验报告](docs/v2_closeout_results_2026-10-27.md)。本轮未自动提交Kaggle，V3尚未启动。

论文分析图组与补充实验见[15幅图、图注与质量记录](docs/paper_evidence_2026-10-26.md)。

已发布版本：**[V2.0.0](https://github.com/Oblivionis028/CarbonGlobe2026/releases/tag/v2.0.0)**，包含公开榜0.088及本轮全量实验记录；V1.1.0继续保留。V1与V2扩大历史数据后的训练已于**2026-10-26 13:56完成**：使用52,814个训练站点，保留338个验证站点和1,000个历史检查站点。V2两组在第30轮提前停止、最佳均为第22轮，见[完整结果与限制](docs/cg_expanded_results_2026-10-26.md)。此前V2在原始3,035站点划分上的首轮实验已完成（28轮停止），见[旧实验报告](docs/v2_first_full_run_2026-10-26.md)。首次提交模型仍为V1.0.1，旧模型和提交CSV保存在本地。

版本沿革见[CHANGELOG](CHANGELOG.md)，旧模型清单见[对照记录](docs/baseline_registry_2026-10-26.md)，当前假设与V2设置见[分析报告](docs/public_score_gap_and_v2_plan_2026-10-26.md)。

用户已累计手动完成19次探索性提交。当前最佳为0.088；旧R2为0.128、原C2为0.165、原S3为0.171、首次提交为0.275。此前各次提交计划与结果保留作历史记录。

## 当前结果

| 模型 | 历史验证MSE | 历史检查MSE | Kaggle公开榜 |
|---|---:|---:|---:|
| 原V1.0.1，3,035站点 | 0.036097 | 0.036881 | 0.275 |
| S1 扩大数据后的V1 LightGBM | 0.014951 | 0.019418 | 0.277 |
| S2 V2逐年预测 | 0.008210 | 0.009317 | 0.186 |
| U1 S2初态还原 | 同S2 | 同S2 | 0.156 |
| S3 V2直接预测 | 0.008210 | 0.009672 | 0.171 |
| S4 V2两组各占一半 | 0.007721 | 0.008879 | 0.172 |
| S5 V1与V2综合各占一半 | 0.008644 | 0.010932 | 0.184 |
| C1 V2六模型等权平均 | 0.006726 | 0.008418 | 0.168 |
| C2 V2保留初态相加，三次平均 | 0.006932 | 0.009265 | 0.165 |
| C3 V2取消初态相加，三次平均 | 0.007447 | 0.008672 | 0.175 |
| U2 C3初态还原，三次平均 | 同C3 | 同C3 | 0.131 |
| R1 C2测试初态还原两项 | 同C2 | 同C2 | 0.131 |
| R2 C2测试初态还原七项 | 同C2 | 同C2 | 0.128 |
| GRU 无新增林龄信息，三次平均 | 0.006559 | 0.007723 | 0.131 |
| GRU 有15林龄初态信息，三次平均 | 0.004725 | 0.008328 | 0.117 |
| LightGBM 有15林龄初态信息，三次平均 | 0.009026 | 0.014543 | 0.106 |
| 有林龄信息的LightGBM与GRU各占一半 | 0.005432 | 0.009791 | **0.088** |
| V3 Transformer有林龄信息，单个起点 | 0.005393 | 0.009103 | 0.124 |
| V3 Transformer与原0.088方案各占一半 | 0.004611 | 0.008484 | 0.096 |

新候选均使用52,814个训练站点。公开榜成绩由用户手动提交取得；C1/C2/C3、原S3、R1/R2及本轮四份初态信息候选均已通过官方只读接口核对，按三位小数记录。R1/R2权重未变且历史输入保持原样，历史分数沿用C2；并非新训练取得的验证结果。最新排名只对应实际结果报告中的查询时间。本地验证与未来公开榜的排序不同，下一阶段优先检查跨时期验证和初始状态适应性。

补充实验已完成：LightGBM三个随机种子的结果较接近；在相同输入、初始化和训练预算下，七指标训练相对两目标训练，在历史验证集和历史测试子集上的平均误差分别降低约1.96%和2.84%；按指标、林龄和预测年限的误差分析已整理。七指标模型的未来抽样预测仍存在异常。当前公开榜最佳更新为有林龄信息的LightGBM与GRU等权融合0.088，旧R2、原C2、S3及早期LightGBM继续作为历史对照保留。

- [V1阶段实验报告与论文图表](docs/v1_closeout_and_small_experiments_2026-10-25.md)
- [首次Kaggle提交结果](docs/first_submission_result_2026-10-25.md)
- [完整规模DeepED实验记录](docs/v1_experiment_2026-10-25.md)
- [CG与K包调查报告](docs/cg_k_audit_2026-10-25.md)
- [版本发布](https://github.com/Oblivionis028/CarbonGlobe2026/releases)

## V1训练与补充实验

在按下方说明配置环境和数据后，可运行：

```powershell
.\.venv\Scripts\python.exe -B scripts/run_v1.py lightgbm
.\.venv\Scripts\python.exe -B scripts/run_v1.py deeped
```

配置位于`configs/v1.json`。DeepED保留256单元、七指标分支的完整结构，约1,210万参数，最多60轮，并按完整40年验证结果提前停止。本机记录为30轮停止、最佳第25轮。它是PyTorch改写实验，不能视为官方TensorFlow代码的严格复现。

`scripts/run_closeout.py`和`configs/v1_closeout.json`保存了首次提交处理与补充实验入口；它们依赖已归档的本地运行目录和模型，用于复现本项目的已有记录。新训练的模型会得到新的运行目录，不会自动替换首次提交版本。作图脚本为`scripts/render_v1_publication_report.py`，另需NumPy 2.5.4、Matplotlib 3.11.2；它只读取已有预测，不重新训练。

## 保留的V0.1流程


这是一个本地训练、验证和候选生成项目。原始数据只读，数据、模型权重和预测文件不纳入 Git。程序没有上传或 Kaggle 正式提交命令。

### V0.1基础路线

固定官方站点划分 → 分块提取气候均值、趋势及季节变化 → Ridge 对照 → 小型 PyTorch 残差 MLP → 重载验证 → 双情景草稿预测 → 提交前检查。

- 训练站点 3,035，验证站点 338，全部 15 个林龄；同一站点的全部林龄一起划分。
- 输入 `(site,40,12,136)`，历史标签 `(site,41,12,7)`；初始年为 0，终点年为 40。
- 预测最终 height、agb；固定除数为 10.90645、3.39567；按两列等权 MSE 选模型。
- `res_train4_test8.npz` 的训练部分含官方验证站点，本流程不使用它。
- 测试初始状态存在负值且两个情景不同；默认原样读取，禁止猜测性的裁剪或额外反标准化。

## 环境

Windows 11 / Python 3.12 / uv，GPU 为 RTX 4060 Laptop。依赖定义在 pyproject.toml，锁定文件在 uv.lock。

在 PowerShell 打开项目目录后：

```powershell
Set-Location 'D:\Kaggle\CarbonGlobe2026'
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
  "test_dir": "D:/KAGGLE/森林生境预测/ieee-bigdata-cup-2026-ai-emulation-challenge/public"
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

另需确认使用完整官方训练/验证划分、超过本地初始状态保持不变参照、模型重载一致。技术检查通过不等于预测已可靠。首次探索性提交已由用户手动完成，本项目代码不自动执行Kaggle提交。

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

直接终点基线压缩了输入，不能替代对逐年动力学的评估。后续应以同划分对照年度状态更新模型，且完整递推到第 40 年。初次公开榜成绩不能作为大改架构的唯一依据。

实际安装、三次训练结果、草稿问题和首次提交前待办见 [执行日志](docs/execution_log_2026-10-25.md)。GitHub 建仓步骤见 [建仓指南](docs/github_setup.md)。

参考：[竞赛数据说明](https://www.kaggle.com/competitions/ieee-bigdata-cup-2026-ai-emulation-challenge/data)、[原基准代码](https://github.com/zhwang0/carbon-globe)、[官方 PyTorch 安装](https://pytorch.org/get-started/locally/)。
