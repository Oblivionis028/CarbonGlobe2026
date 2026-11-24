# 建立 GitHub 仓库

我在这里记录了 `Oblivionis028/CarbonGlobe2026` 的建仓流程。比赛期间仓库可见性设为 **Private**。下方保留创建、检查和首次推送的人工操作步骤。

## 1. 在网页创建空仓库

打开[已填写名称和私有可见性的创建页面](https://github.com/new?name=CarbonGlobe2026&visibility=private&owner=Oblivionis028)。核对 Owner 是自己的账户、名称可用、可见性为 Private。

不要在网页上额外初始化 README、.gitignore 或 License，因为本地已有代码和说明。点击 Create repository。若同名仓库已经存在且不是本项目，不要覆盖它，应改名并使用实际地址。[GitHub 官方建仓说明](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)

## 2. 检查本地将上传的文件

在 PowerShell 中运行：

```powershell
Set-Location 'D:\Kaggle\CarbonGlobe2026'
git status --short
git ls-files
```

应仅包含代码、测试、配置示例、依赖锁文件和文档。数据、缓存、.venv、模型、预测、Kaggle 凭据均被 .gitignore 排除。本次已初始化 main 分支，并暂存 17 个源代码、配置和文档文件；尚无首次 commit 或远端。后续状态以你自己执行的命令为准。

若尚未暂存文件，明确添加源文件目录：

```powershell
git add .gitignore .gitattributes README.md pyproject.toml uv.lock configs scripts src tests docs
git diff --cached --stat
```

不要用强制添加参数把被忽略的数据或凭据纳入版本控制。

## 3. 第一次提交到本地 Git

先检查 Git 身份：

```powershell
git config user.name
git config user.email
```

如果尚未设置，在当前仓库配置你的名字和 GitHub Settings → Emails 页面给出的邮箱或私密 noreply 邮箱。不要把密码或访问令牌填在这里，也不需要把令牌发给助手。下面两项使用自己的真实设置替换：

```powershell
git config user.name '你的提交显示名称'
git config user.email 'GitHub设置页给出的提交邮箱'
git commit -m 'Set up reproducible CarbonGlobe baseline workflow'
```

如果日志显示已有首次提交，则不必重复提交。

## 4. 关联空仓库并推送

仓库名称采用上面的建议时：

```powershell
git remote -v
git remote add origin https://github.com/Oblivionis028/CarbonGlobe2026.git
git push -u origin main
```

若已有 origin，先核对其地址，不要直接改成新地址。如果创建时用了其他名称，使用网页显示的实际 HTTPS 地址。

需要登录时，使用 Git Credential Manager 提供的浏览器登录；GitHub 网页密码不能代替 Git HTTPS 的凭据。若机器未提供浏览器登录，可使用 GitHub Desktop 的交互登录并添加这个本地仓库。没有必要为了本项目单独安装 gh。[GitHub 官方本地代码导入说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

## 5. 日常记录

每个有意义的修改单独提交，例如评分实现、一个模型变化、一次结果摘要。机器生成的详细运行日志放 artifacts，精选的实验结论整理进 docs 后再提交。

推送代码不包含原始数据或预测文件；正式 Kaggle 提交是另一项操作，不会由 git push 触发。本项目没有自动上传或自动训练的 GitHub Actions。
