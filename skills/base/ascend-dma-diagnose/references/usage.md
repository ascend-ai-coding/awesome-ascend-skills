# 运行和复现

安装命令从你选择的工作目录执行；后面的测试命令从已安装或源码中的 skill 目录执行。例子中的路径、设备和容器名须替换为本机实际值，不包含真实机器地址或认证信息。

从安装走到报告的完整操作见 [本地 Agent 经 SSH / 服务器内 Agent](agent-workflows.md)。两条路径共用宿主机 CLI，文档列出完整目录传输、同一环境自检与快测、完整矩阵及结果取回。

## 首次使用先确认执行位置

- **Agent 对话路径：**安装 Skill 让 Agent 获得诊断方法；实际采集与测试仍需已授权的目标 Linux 宿主机、可用连接和执行环境。Agent 在本地电脑也可以工作，但不能在本地电脑误跑目标机的 CLI。首次连接、账号权限或运行库不齐时按 [preflight.md](preflight.md) 准备，不要求在聊天中发送口令。
- **CLI 路径：**把完整 skill 目录置于目标宿主机，进入该目录运行。控制脚本使用 Python 3.9+ 标准库；正式整机图使用 Graphviz `dot`（可在独立报告机安装）；torch 后端需要配套的 torch/torch_npu/CANN，ACL 后端只需要配套 CANN Runtime。pytest 是开发回归依赖，实际测试不依赖 pytest。
- **已有结果路径：**使用 `report` 分析归档，或用 `replay` 看合成示例，无需 SSH、驱动或 NPU。归档环境与本机条件分开判断。

首次环境核验、host/container 权限、各依赖的作用以及缺失后的恢复步骤见 [前置条件与故障恢复](preflight.md)。

## 安装入口

### 当前 GitHub 功能分支 → 本地 Codex

下面是首次安装到默认 `~/.codex/skills` 的简便方式；设置了 `CODEX_HOME` 时使用 `$CODEX_HOME/skills`。这里只提供命令，不会自动安装软件或修改本机 skill。目标已有同名目录时先比对并保留自己的改动。

```bash
git clone --single-branch --branch feature/ascend-dma-diagnose \
  https://github.com/easiercloud/awesome-ascend-skills.git awesome-ascend-skills-dma
cd awesome-ascend-skills-dma
codex_skills_dir="${CODEX_HOME:-$HOME/.codex}/skills"
test ! -e "$codex_skills_dir/ascend-dma-diagnose" && test ! -L "$codex_skills_dir/ascend-dma-diagnose" || { echo '已有同名 Skill，请先保留并比对版本'; exit 1; }
mkdir -p "$codex_skills_dir"
cp -R skills/base/ascend-dma-diagnose "$codex_skills_dir/"
```

也可以从已经检出的仓库根目录，运行上面的安装路径、保护检查和复制步骤。随后从安装目录查看 CLI；在 Codex 请求中可显式引用 `$ascend-dma-diagnose` 或提供 `SKILL.md` 的路径：

```bash
cd "${CODEX_HOME:-$HOME/.codex}/skills/ascend-dma-diagnose"
python3 scripts/dma.py --help
```

如果希望只供一个项目使用，从仓库根目录复制到该项目：

```bash
test ! -e /path/to/project/.agents/skills/ascend-dma-diagnose && test ! -L /path/to/project/.agents/skills/ascend-dma-diagnose || { echo '已有同名 Skill，请先保留并比对版本'; exit 1; }
mkdir -p /path/to/project/.agents/skills
cp -R skills/base/ascend-dma-diagnose /path/to/project/.agents/skills/
```

### 主上游合并后的标准安装

功能尚未合并时，上游 main 不包含此 skill，使用前面的功能分支方式。合并后沿用本仓标准入口：

```bash
npx skills add ascend-ai-coding/awesome-ascend-skills -s ascend-dma-diagnose
# 或安装整个基础技能包
npx skills add https://github.com/ascend-ai-coding/awesome-ascend-skills/tree/main/skills/base -s '*'
```

这里用 Git 的 `--branch` 选择功能分支，不额外编造 npx 分支参数。CLI 使用 Python 3.9+ 标准库；硬件采集面向有 sysfs/proc 的 Linux 宿主机，torch 测试需要现有 torch/torch_npu/CANN，ACL 需要现有 CANN Runtime。平台、驱动或 API 不满足时保留 unsupported/failed，不承诺所有 CPU/NPU/Runtime 组合可测。非硬件环境可使用离线 replay/report；PMU 适配范围与 DMA backend 的可用性分开判断。

## 一条命令完成基准和诊断

从源码或项目内安装时，将下方 `cd` 替换成目标宿主机的实际 skill 目录。后续代码块均以该目录为基准，各 run 使用自己的输出目录。先核验运行库，再进行采集与测试：

```bash
cd "${CODEX_HOME:-$HOME/.codex}/skills/ascend-dma-diagnose"
python3 scripts/dma.py doctor --load-backend torch --out checks/torch.json
```

检查通过、环境和设备范围确认后，在空闲准入条件下执行：

```bash
python3 scripts/dma.py run --out runs/dma-full --cards all \
  --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend torch --diagnose --performance require
```

这覆盖每个选择设备的 solo，以及选择集的并发三方向、两种 host 内存类型。`all` 按本机发现和验证的映射选择，设备数量随本机发现结果而定。一次请求即可让 agent 继续设计异常对照，CLI 每轮默认追加上限由 `--max-diagnostic-cases` 控制。

需要激活已有环境或使用现有容器时：

```bash
python3 scripts/dma.py doctor --load-backend torch --out checks/container-torch.json \
  --env-script /path/to/set_env.sh --container existing-name
```

容器检查通过后，用相同选项测试：

```bash
python3 scripts/dma.py run --out runs/dma-container --cards all \
  --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend torch --diagnose --performance require \
  --env-script /path/to/set_env.sh --container existing-name
```

拓扑、CPU 策略和 PMU 在 host 采集；benchmark 在指定环境中执行。保留容器实际设备可见性、cpuset、版本和 mapping 证据，不把容器限制当成整机硬件。脚本不重启容器、不终止训练。连接与跳板使用你已有的项目工具或 SSH 配置；不要把口令写进脚本/hosts 文件。

只检查环境或预览矩阵、暂不启动 DMA。`plan` 使用已经采集的 topology；没有时先执行后文的 `collect`：

```bash
python3 scripts/dma.py doctor --out capabilities.json
# 可选：子进程实际检查现有库能否加载；不选择设备或分配 NPU 内存
python3 scripts/dma.py doctor --container existing-name --load-backend torch \
  --env-script /path/to/set_env.sh --out backend-capabilities.json
python3 scripts/dma.py plan --topology runs/topology-only/topology.json \
  --out planned-cases.json --cards all --memory pinned pageable \
  --directions H2D D2H HD --modes solo concurrent
```

`doctor` 顶层 `tools/frameworks/python` 描述控制器宿主机；`execution_environment` 描述由 `--python`、`--env-script`、`--container` 共同选定的执行环境。容器里有 torch 而 host 没有时，不根据 host 的 `frameworks=false` 拒绝容器路径。`doctor` 在所选环境不可用或显式请求的 `backend_load` 失败时退出 `3`，仍保存诊断 JSON；参数/文件等错误退出 `2`。退出 `0` 只表示本次请求的发现/加载检查成功，不保证设备、映射、空闲或所有 API 可用；未传 `--load-backend` 时不导入运行库。具体故障按 [排障表](preflight.md#5-常见阻塞怎样处理) 处理。

## 单卡、子集和匹配 ACL 对照

只测逻辑设备 0 的单卡基准：

```bash
python3 scripts/dma.py run --out runs/single-0 --cards 0 \
  --memory pinned pageable --directions H2D D2H HD --modes solo \
  --backend torch --performance require
```

同时测一个经过验证的设备子集，并允许诊断：

```bash
python3 scripts/dma.py run --out runs/subset --cards 0 1 2 3 \
  --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend torch --diagnose --performance require
```

将同一矩阵换成底层 ACL 作匹配佐证，使用新输出目录：

```bash
python3 scripts/dma.py run --out runs/acl-control --cards 0 1 \
  --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend acl --performance require
```

比较前对齐 buffer、迭代、repeat、CPU/内存策略及 copy/sync 协议。默认 byte buffer 不做 dtype/布局转换。Pinned HD 使用两个设备 stream；pageable 同步 API 的 HD 使用两个 host 线程。具体协议在每个结果的 worker metadata 中，不因写了 HD 就假定硬件已完全重叠。

## 映射不确定时

多芯片、非连续物理 ID、可见设备重排或输出无法唯一关联时，提供显式 JSON 列表。下面仅演示格式；BDF、设备和 chip 编号均为虚构占位值，硬件运行前必须用本机已核验映射替换：

```json
[
  {"logical_id": 0, "physical_id": 0, "chip_id": 0, "bdf": "f000:10:00.0"},
  {"logical_id": 1, "physical_id": 0, "chip_id": 1, "bdf": "f000:10:00.0"}
]
```

使用 `--device-map /path/to/device-map.json` 传给 `run`/`collect`。上面只演示格式；实际应对齐 backend 的完整可见逻辑设备集合，再用 `--cards` 选测试子集。连续 `0..N-1` 映射会与 Runtime device_count 核对，映射条目须覆盖 backend 的完整可见集合，不能用部分条目代表更多设备。容器的可见集可能不同于 host 全部物理设备，须明确匹配。相同 BDF 的两个 logical ID 只有在该多芯片映射已确证并显式给出时才接受，不按列表位置猜 chip。跨机器必须重新生成此文件。

## 只采集、生成报告和离线示例

```bash
python3 scripts/dma.py collect --out runs/topology-only
python3 scripts/dma.py report --run runs/dma-full
python3 scripts/dma.py replay --input examples/synthetic-demo.json --out runs/replay-example
```

`collect` 保存本机完整 PCI 树、命令与原始证据；`report` 重校验并渲染已有结果，会在 `--run` 目录中刷新派生记录、报告与归档，处理唯一历史副本前先按 [历史结果指引](preflight.md#7-只有历史结果时) 复制到新的私有分析目录；`replay` 不访问 NPU。仓内 `synthetic-demo.json` 的设备、连接、元数据和数值全部手工构造，没有由真实采集替换标识后导出。导入后的结果、receipt 和报告必须显著标记 `measurement_kind=synthetic_fixture`、合成示例和非实测；合成数值只演示算术、布局与状态处理，不能作为硬件性能或因果结论。私有历史数据可使用保留的 legacy 导入接口，公开仓库不附带真实历史记录。

## 精确重跑一个 case

保留本机已采集且当前仍有效的 topology，将 case JSON 中的设备、方向和参数核对后运行：

```bash
python3 scripts/dma.py run-case --topology runs/dma-full/topology.json \
  --case runs/dma-full/cases/solo-0-pinned-H2D-torch.json --out runs/retest-single-0
```

Case 只使用已验证 logical ID。新目录保留旧结果；不要拿一台机器的归档 topology 在另一台直接执行。实际 case 文件名以 `cases/` 内保存的 ID 为准。

`reproduce.sh` 与 `reproduce-kit/` 保留可执行实现，不能替代原来的驱动、CANN 或框架安装。硬件 run 从 `execution-config.json` 带入容器、环境脚本、Python、CPU 策略和超时等执行选项，`reproduce-cases/` 去除已过期的 fleet gate/epoch，再由 `run-case` 执行；仍要核对当前环境与设备身份。离线 replay 生成的复现脚本只再次离线导入，不启动 DMA。输出使用新目录，脚本内的相对路径以归档 run 目录为基准。

## 高性能、短烟测和续跑

| 选项 | 含义 |
| --- | --- |
| `--performance record` | CLI 默认；只保存 governor/频率证据，不能据此声称已经高性能 |
| `--performance require` | 核验已有 governor；不满足就返回明确状态 |
| `--performance set` | 本轮将可写 governor 设为 performance，退出时恢复；不改 BIOS |
| `--quick` | 64 MiB × 8 次、1 warmup、3 repeats 的短烟测；不能当峰值保证 |
| `--resume` | 校验原有完整结果后续跑，不把未验证/参数不匹配的文件当成功 |
| `--max-diagnostic-cases 12` | 一轮自动异常对照预算，可在既有授权范围内调整 |

用户明确要求高性能时，用 `set` 或以 `require` 证明已满足。若只记录现状，报告保留相应限制。Governor、CPU MHz 快照、BIOS、DDR/NPS 是不同证据，不互相替代。训练忙时等待或选择授权空闲机器，不能以删除进程解决。

`run`/`plan` 的基准参数可用 `--mib 256 --iters 32 --warmup 3 --repeats 5` 调整；这是默认值。`run-case` 从 case JSON 读取这些参数，不能在它后面添加 `--mib` 等矩阵参数。

| 选项 | 适用及边界 |
| --- | --- |
| `--cpu-node 0` | `run`/`plan` 的 CPU affinity 目标为 NUMA node ID，不是 socket ID；单 case 写在 JSON 中 |
| `--memory-node 0` | 申请内存绑定并严格验证实际页位置；EFAULT/权限受限不会被标成绑定成功 |
| `--event-timing` | 额外请求设备 stream Events，默认关闭；ACL pageable 明确 unsupported，不影响未请求 Event 的 host wall 测试 |
| `--python /path/to/python3` | 执行器 Python 路径；指定容器时是容器内路径，默认 `python3` |
| `--no-pmu` | `run`/`run-case` 不启动 host PMU observer；已有拓扑证据仍保留 |
| `--case-timeout 600` | 每个 case 的有界执行时间，单位秒 |
| `--wait-idle-timeout 300 --idle-stable 15` | 空闲准入最长等待与稳定窗口，单位秒；超时保留明确状态，不终止训练 |

CPU/内存和 Event 选项通过 `run`/`plan` 写入 case；`run-case` 读取 JSON。执行环境、CPU governor、准入和 PMU 选项则由 `run`/`run-case` 的执行参数指定。完整子命令参数以 `python3 scripts/dma.py <subcommand> --help` 为准。

## 用户代码与多机

用 `--source-code /path/to/benchmark` 指定需要检查的代码；可补充与安装版本一致的 torch_npu、op-plugin 源码。自动候选扫描是有范围上限的索引，深入方法见 [code-paths.md](code-paths.md)。不会改应用代码或凭关键词命中宣称因果。

```bash
python3 scripts/dma.py inspect-code --source /path/to/benchmark /path/to/version-matched-source \
  --out code-candidates.json
```

```bash
python3 scripts/dma.py fleet --hosts /path/to/hosts.json --out runs/fleet
```

多机 hosts 配置、同步放行、逐机结果和跨机比较按 [fleet.md](fleet.md)。不直接相加各主机未经同步的 monotonic 时间窗。

## 手动核对拓扑与 CPU I/O

CLI 已保存完整原始证据。需要在终端逐项确认时，可以查询：

```bash
npu-smi info
npu-smi info -m
npu-smi info -t topo
lspci -Dtv
lscpu
numactl --hardware
```

NPU 间 UB/SYS 等信息不能代替 Host↔NPU DMA 的 PCIe/CPU 路径。沿一张设备的真实 sysfs 祖先逐端口查看时，不预设固定三级 switch：

```bash
bdf=f000:10:00.0  # 虚构占位值，替换为本机已核验 BDF
pci_path=$(readlink -f "/sys/bus/pci/devices/$bdf")
while [[ -n "$pci_path" && "$pci_path" != / ]]; do
  node=${pci_path##*/}
  if [[ "$node" =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]]; then
    lspci -D -s "$node" -vv
  fi
  pci_path=${pci_path%/*}
done
```

对照端点、downstream、upstream 与 Root Port 的 Express 类型、LnkCap/LnkSta、AER，以及其他同类端口。BDF 的 bus 字节标识设备所在总线，不编码它上面全部桥的身份。Link 当前低于一端最大能力只是观察，仍需两端能力、布线与横向对照才能判断是否降 lane。

只发现 CPU PMU 能力，不配置任何计数器：

```bash
PYTHONPATH=scripts python3 - <<'PY'
import json
from pathlib import Path
from dmalib.pmu import discover
topology = json.loads(Path('runs/topology-only/topology.json').read_text())
print(json.dumps(discover(topology), ensure_ascii=False, indent=2))
PY
```

输出含支持状态、PMU format、符号事件、单位和型号限制；`io_mapping` 则保存在 `topology.json`。Intel/AMD 适配与流量校准边界见 [pmu-platforms.md](pmu-platforms.md)。不要用未知型号的 raw perf 编码“试一试”，或拿 IOMMU group 代替 IOM/IIO。

## 交付文件和解释

| 文件 | 用途 |
| --- | --- |
| `dma_bandwidth.csv`、`.md`、`.html` | 主宽表：机器/模式/方向/总带宽/cardN各列/memory/测试参数；solo 不虚构合计 |
| `device-map.csv`、`.md` | 独立 rank→BDF→RootBus→CPU/NUMA→IOM/IIO 映射及置信度 |
| `bandwidth-details.csv`、`.md`；`bandwidth.csv`、`.md` | 状态、计时字节量、raw/receipt/软件协议；兼容原逐卡长表 |
| `topology-machine.svg`、`.dot`；`hardware-profile.json`、`.md` | Graphviz 整机图与源图；带来源的硬件规格、unknown 与推导口径 |
| `topology.svg`、`topology-overview.svg` | 完整所有 PCI functions 和可读概览，包含 NIC/NVMe |
| `topology-evidence.md`、`commands.md` | 精确父子关系、命令、stdout/stderr、sysfs 读数和证据来源 |
| `report.html` | 离线交互报告：假设、对照、证据、决策、范围和限制 |
| `reproduce.sh`、`cases/`、`reproduce-cases/`、`reproduce-kit/` | Case/实现/执行配置归档；硬件 run 与离线 replay 各按自身协议在新目录复现 |
| `raw/`、`commands.jsonl`、PMU receipts | 原始证据和哈希，不以表格覆盖原始结果 |

空白/unknown/unsupported 不等于零带宽。HD 为 H+D 合计，不能与单向容量混用；group total 使用共同窗口。PMU 平台与单位限制见 [pmu-platforms.md](pmu-platforms.md)。

公开验收方法与范围见 [validation.md](validation.md)；发布材料按 [publication.md](publication.md) 检查。

表格列顺序、拓扑图排版、规格资料补充与重渲染见 [报告与表格](reporting.md)。已有结果可以直接 `python3 scripts/dma.py report --run runs/dma-full` 重算并生成新表，不需要重新启动 DMA。
