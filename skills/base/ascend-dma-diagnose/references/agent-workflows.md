# 用 Agent 从安装走到报告

支持两种部署方式。Agent 需要有终端和文件操作能力；Skill 提供诊断流程与脚本，不包含 Agent 客户端、模型服务、驱动或 CANN。

| 使用方式 | Skill 放在哪里 | 检测命令在哪里执行 | 结果在哪里 |
| --- | --- | --- | --- |
| 本地 Agent 经 SSH 操作服务器 | 本地 Agent 能读取 Skill；完整 Skill 目录再传到远端宿主机 | 目标 Linux 宿主机；后端可使用宿主机环境或已有容器 | `--out` 是宿主机目录，完成后取回整个目录 |
| 服务器内的 Agent 直接检测 | 在服务器的 Agent 项目中安装完整 Skill | 该服务器的 Linux 宿主机；不必再 SSH 回本机 | 同样写入宿主机 `--out` 目录 |

开始前先让 Agent 完成一次简短对话和读取文件/执行只读命令的检查。客户端能启动或 `--version` 成功，不代表模型服务、认证和命令权限已可用；`Model is unavailable`、认证或网络失败时，先修复 Agent 环境，再加载 Skill。

Agent 只在容器内运行、且没有宿主机执行入口时，不能默认获得完整 PCIe/CPU 拓扑。先准备授权的宿主机入口，再用本页流程。`--container` 的作用是选择已有后端环境，不是把控制器放进容器。

## 路径一：本地 Agent 经 SSH 检测

### 1. 在本地安装 Skill

当前功能仍在 PR 中，从功能分支取得完整目录；不要从尚未合并的上游 main 安装：

```bash
set -eu
test ! -e awesome-ascend-skills-dma && test ! -L awesome-ascend-skills-dma || { echo '源码目录已存在，请选择新目录'; exit 1; }
git clone --single-branch --branch feature/ascend-dma-diagnose \
  https://github.com/easiercloud/awesome-ascend-skills.git awesome-ascend-skills-dma
cd awesome-ascend-skills-dma
```

为这次排查新建一个 Agent 项目。以下命令拒绝覆盖已有同名 Skill；已有项目可以把 `dma_project` 改为其实际路径：

```bash
dma_project="$HOME/dma-investigation"
dma_install="$dma_project/.agents/skills/ascend-dma-diagnose"
test ! -e "$dma_install" && test ! -L "$dma_install" || { echo '已有同名 Skill，请先保留并比对版本'; exit 1; }
mkdir -p "$dma_project/.agents/skills"
cp -R skills/base/ascend-dma-diagnose "$dma_install"
```

从该项目启动或重新加载本地 Agent。Codex 可在项目目录运行 `codex`；其他 Agent 按其技能目录规则加载。若未自动发现，明确让它读取 `$HOME/dma-investigation/.agents/skills/ascend-dma-diagnose/SKILL.md`。只复制这一个 Markdown 文件不够，`scripts/`、`assets/`、`references/` 都要保留。

### 2. 建立目标机连接，把脚本放到宿主机

下面假设已按组织流程配置 SSH 别名 `npu-target`，包含账号、端口、跳板和主机身份记录。认证在用户终端完成；不在 Skill、prompt 或脚本里填写密码、私钥、验证码。有项目专用连接工具时，使用其等价的远端执行和传输方式，不另开连接绕过项目规则。

在本地仓库目录执行：

```bash
set -eu
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes npu-target 'hostname; python3 --version'
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes npu-target 'bash -s' <<'REMOTE'
set -eu
mkdir -p "$HOME/dma-investigation"
test ! -e "$HOME/dma-investigation/ascend-dma-diagnose" && test ! -L "$HOME/dma-investigation/ascend-dma-diagnose" || {
  echo '远端已有同名 Skill，请先比对，或选择新目录'; exit 1;
}
REMOTE
scp -o BatchMode=yes -o StrictHostKeyChecking=yes -r \
  skills/base/ascend-dma-diagnose npu-target:dma-investigation/
```

传输完成后，远端控制脚本位于 `$HOME/dma-investigation/ascend-dma-diagnose/scripts/dma.py`。该路径属于远端宿主机，不是本地安装目录，也不是容器内目录。远端不能访问 GitHub 时，这条传输路径仍可使用。

### 3. 让本地 Agent 执行检测

向本地 Agent 提供以下任务，替换连接入口和已有环境信息即可：

> 读取本项目的 ascend-dma-diagnose。通过已配置的 npu-target 连接目标宿主机，遵守目标项目的 AGENTS.md。远端完整 Skill 在 `$HOME/dma-investigation/ascend-dma-diagnose`，结果写到 `$HOME/dma-investigation/results` 下的新目录。先检查连接、Python、NPU 查询和运行环境，再用同一组解释器、CANN 脚本、容器参数运行 doctor 与检测。按项目调度取得资源且全机满足空闲准入后，先快测，再做单卡/并发、pinned/pageable、H2D/D2H/双向矩阵与异常对照。不要安装或升级驱动、终止训练。完成后取回完整结果目录，给出独立宽表、中文互联图和诊断报告。

实际命令见下文“宿主机检测命令”。本地 Agent 通过 SSH 执行该段；不能在笔记本本地运行目标机的 `run`。

### 4. 取回结果

命令正常结束后，在本地执行。输出目录存在时先换名字，避免把两轮结果混在一起：

```bash
test ! -e ./received-smoke && test ! -L ./received-smoke || { echo '本地接收目录已存在，请选择新目录'; exit 1; }
scp -o BatchMode=yes -o StrictHostKeyChecking=yes -r \
  npu-target:dma-investigation/results/smoke ./received-smoke
```

完整矩阵取回 `results/full`，方法相同。先打开取回目录的 `dma_bandwidth.html` 或 CSV，再打开 `report.html`、`topology-interconnect.html`。`raw/`、`receipts/`、命令和复现脚本一起取回，不只拷贝截图。

如果服务器没有 Graphviz，可在已有 Graphviz 的本地报告机，从本地 Skill 目录执行：

```bash
python3 scripts/dma.py report --run /path/to/received-smoke
```

这一步只重算派生报告，不启动 NPU；不需要本地安装 CANN。`report` 会更新该副本，原远端记录保留。没有 Graphviz 时仍有 DOT 与明确标记的后备图，准备好绘图工具后再重渲染。

## 路径二：服务器内的 Agent 直接检测

### 1. 准备 Agent 与 Skill

先通过组织批准的方式在服务器宿主机安装并认证 Agent。以 Codex 为例，安装与认证按[官方 CLI 指南](https://developers.openai.com/codex/cli)操作；已有客户端时检查 `codex --version`，从项目目录运行 `codex`。其他 Agent 使用各自的安装与认证流程。Skill 不代装 Agent，也不提供账号或模型服务。

在服务器宿主机终端执行前面的功能分支 `git clone` 和项目安装命令，它们此时使用的是服务器的 `$HOME`。服务器不能访问 GitHub 时，可由本地按路径一传入完整目录，再在服务器项目中安装：

```bash
dma_project="$HOME/dma-investigation"
dma_install="$dma_project/.agents/skills/ascend-dma-diagnose"
test ! -e "$dma_install" && test ! -L "$dma_install" || { echo '已有同名 Skill，请先保留并比对版本'; exit 1; }
mkdir -p "$dma_project/.agents/skills"
cp -R "$HOME/dma-investigation/ascend-dma-diagnose" "$dma_install"
cd "$dma_project"
```

Agent 使用宿主机当前账号的权限，Skill 安装成功不代表已有 NPU、Docker 或 PMU 权限。遇到缺项按 [preflight.md](preflight.md)处理，不统一要求 root。

### 2. 从该项目启动 Agent 并提出任务

例如在宿主机项目目录运行已有的 `codex`，新建会话或重新加载技能，提出：

> 读取 `.agents/skills/ascend-dma-diagnose/SKILL.md`，在本机宿主机执行检测。先读项目规则，检查现有 Python、CANN、torch_npu/ACL、设备与权限。运行库在已有容器时使用 --container，控制器仍留在宿主机。按项目调度和全机空闲准入，先快测验证通路，再执行约定的完整矩阵及异常对照。结果写到本项目 results 下的新目录，输出每卡宽表、中文互联图、诊断报告与命令。缺少条件先列明并给出恢复步骤，不自动安装或升级软件。

该 Agent 直接运行下节命令；本机检测不需要额外配置 SSH。若没有可用的服务器 Agent，也可以由操作者直接执行同一 CLI，但应如实称为 CLI 路径，不能把它写成已完成服务器 Agent 的安装/登录验证。

## 宿主机检测命令：两种 Agent 共用

以下从目标 Linux 宿主机执行。路径一可把这段放进 `ssh ... 'bash -s' <<'REMOTE'`；路径二由服务器 Agent 在终端执行。需要多次远端调用时，每次重新 `cd` 并传执行环境参数，不依赖上次 shell 的变量或激活状态。

**先选择安装目录，再复制检测命令。** 路径一使用 `$HOME/dma-investigation/ascend-dma-diagnose`；路径二使用 `$HOME/dma-investigation/.agents/skills/ascend-dma-diagnose`。下面的 `cd` 按此二选一，不把两条都执行。

```bash
set -euo pipefail
# 路径一保留下一行；路径二删去下一行，启用其后的 cd。
cd "$HOME/dma-investigation/ascend-dma-diagnose"
# cd "$HOME/dma-investigation/.agents/skills/ascend-dma-diagnose"

hostname
python3 --version
npu-smi info

# 选择已有的宿主机后端；将路径替换为真实可执行文件/环境脚本。
dma_environment=(--python /usr/bin/python3 --env-script /usr/local/Ascend/cann/set_env.sh)
# 如果运行库在已有容器内，用下面一行替换上面一行：
# dma_environment=(--container existing-name --python /usr/bin/python3 --env-script /usr/local/Ascend/cann/set_env.sh)

python3 scripts/dma.py doctor --load-backend torch "${dma_environment[@]}" \
  --out "$HOME/dma-investigation/checks/backend.json"

# 仍需核对后端/设备映射、全机空闲及项目调度。调度要求的租约在此之前取得。
# 快测只验证一次全卡并发 H2D 通路，不代表完整矩阵或峰值性能。
python3 scripts/dma.py run --out "$HOME/dma-investigation/results/smoke" \
  --cards all --memory pinned --directions H2D --modes concurrent --quick \
  --backend torch "${dma_environment[@]}" --performance record
```

`set -e` 确保 `doctor` 非零退出时不继续 `run`。检查 `execution_environment.status`、`backend_load.status` 均为 `available`，并核对执行环境的 `discovery.executable`。后端 `--python` 推荐使用该环境中真实的绝对可执行路径；不要只依赖环境脚本激活出的别名，因为容器传输准备也要调用该解释器。

用户要求 CPU 高性能时，将 `record` 换为 `require` 核验；需要临时设置且已获授权时用 `set`。无可用 governor 时不能把记录模式说成高性能已满足。宿主机与容器的路径、Python、CANN 需要分别确认。

快测成功且资源仍可用后，用新目录运行完整矩阵（在同一个 shell 保留上述 `dma_environment`；新调用须重新定义）：

```bash
python3 scripts/dma.py run --out "$HOME/dma-investigation/results/full" \
  --cards all --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend torch "${dma_environment[@]}" \
  --diagnose --performance record
```

已有容器由 Skill 自动准备本轮 worker 文件，不要求手工 `docker cp`，也不假设与宿主机有同名目录挂载。`--out`、`--source-code` 属于控制器宿主机；`--python`、`--env-script` 按选中的后端环境解释。

完整矩阵随设备数、初始化开销和对照预算增加，不能承诺几秒结束。保持前台会话等待退出，检查 CLI 状态和报告覆盖；未完成、忙碌或不支持不算成功。当前准入检查要求全机满足空闲条件，选中子集空闲不能绕过其他训练。SSH 中断后先查看本轮状态，确认原任务是否结束再重试；不盲目重复启动或终止其他作业。

## 什么叫这条路径验收通过

依次核对：Agent 已读取正确版本 → 完整 Skill 在目标宿主机 → 同一环境的 `doctor` 通过 → 满足权限、映射、调度与空闲准入 → 快测内容和回执验证完成 → 完整矩阵覆盖如实列出 → 原始证据连同报告可取回/打开。

连接失败、后端导入失败、无设备权限或资源忙时，应停在对应阶段并给出具体恢复步骤。`doctor` 成功不等于已有设备独占权，也不等于整个矩阵或硬件归因已通过。验证记录应区分“本地 Agent 经 SSH”“宿主机 CLI”和“实际服务器 Agent 会话”；没有执行的环节不写成已实测。
