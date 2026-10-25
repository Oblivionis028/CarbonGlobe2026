# CarbonGlobe 2026 首次提交流程

这是一个本地训练、验证和候选生成项目。原始数据只读，数据、模型权重和预测文件不纳入 Git。程序没有上传或 Kaggle 正式提交命令。

## 当前路线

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

所有训练参数在 configs/baseline.json 中。原始数据目录中不能放衍生输出。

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

另需确认使用完整官方训练/验证划分、超过本地初始状态保持不变参照、模型重载一致。技术检查通过不代表已经获得上传授权。当前用户要求暂不正式提交，本项目没有自动提交动作。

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
