# 首次使用：环境、权限与故障排查

先按 [Agent 两条操作路径](agent-workflows.md) 确认本地 SSH 或服务器内 Agent 的安装与执行位置，再完成本页的发现与加载检查，再按 [usage.md](usage.md) 开始测量。下列自检只读取环境、导入包或加载动态库，并写出 JSON；不选择 NPU、不初始化 ACL、不分配设备内存。运行目录须为已安装或源码中的 skill 目录。

## 1. 区分 Agent、宿主机和执行环境

| 位置 | 需要准备什么 | 路径和检查属于哪里 |
| --- | --- | --- |
| Agent 所在电脑 | 已安装本 skill；用户授权的机器范围、已有 SSH alias 或项目连接工具 | 本机可没有 NPU/CANN；先按项目规则连接目标宿主机 |
| Linux 宿主机控制器 | Python 3.9+、可写输出目录、设备查询权限；可读 sysfs/proc | PCIe、CPU、设备准入和 PMU 始终在宿主机采集 |
| Backend 执行环境 | 宿主机已有环境，或已有且正在运行的容器；Python 3.9+ 及对应 backend 依赖 | `--python` 是该环境内的解释器；`--env-script` 也是该环境内的脚本 |

`--container existing-name` 只把 benchmark 和执行环境检查放进该容器；不能在笔记本直接运行它来替代远端宿主机控制器。容器内路径不必与宿主机相同，也不能由同名路径推断挂载关系。

## 2. 最低条件与可选能力

| 用途 | 条件 | 不满足时 |
| --- | --- | --- |
| 控制脚本、离线 report/replay | Python 3.9+ 标准库；输出目录可写 | 选择已有合适解释器；离线示例无需 CANN/NPU |
| 真实 DMA 准入与映射 | 宿主机 `npu-smi` 可执行且查询成功；驱动设备已暴露；账号获准访问选中设备 | 先处理驱动、设备权限或映射，不绕过准入 |
| `--backend torch` | 目标执行环境已有配套的 PyTorch、torch_npu、CANN Runtime 及其依赖 | 按官方版本表修复该环境，不在另一套 Python 里补包 |
| `--backend acl` | 目标执行环境能加载 CANN Runtime 共享库和所需 ACL API；不依赖 torch | 按配套 CANN 安装与环境脚本排查；加载检查只检验基础符号 |
| 已有容器 | 宿主机账号有授权的 Docker exec 权限；容器运行中；设备与运行库已正确映射 | 由容器负责人核对配置；不自动创建、提权或重启容器 |
| 完整链路、PMU、绑定证据 | `lspci`、perf/平台事件及相应读权限；绑定接口可用 | 保存缺失/权限限制；PMU 不可用不等于 DMA 为零 |
| Linux CPU performance | `require` 需可读且满足 governor；`set` 另需写 policy 的授权 | 保留失败条件；不自动 sudo，也不据此改 BIOS/BMC |

控制脚本不需要 pip 依赖；`pytest` 只用于开发回归。工具发现成功不证明驱动、设备权限、每个 Runtime API 或硬件支持已通过。普通账号能否使用以现场策略为准，不统一要求 root。

## 3. Agent 路径：先补齐可执行范围

开始前确认：授权的目标机器/连接入口、宿主机或已有容器、backend、该环境的 Python 和 CANN 脚本，以及输出位置。已有项目包装器或 SSH alias 时优先沿用。还没有配置连接时，按下面的清单准备：

1. 确认目标地址或组织入口、登录账号、端口、是否经过跳板，以及允许测试的设备范围和输出位置；这些连接参数不包括密码或私钥。
2. 用户或管理员在终端按组织规范完成公钥/其他认证与主机身份核验，并配置可用 alias 或项目连接工具。认证由用户在终端或组织流程中完成，不索要或保存密码、私钥、验证码。
3. 组织允许标准 SSH 且已配置 alias 时，可用 `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes npu-target 'true'` 检查已建立的非交互连接；这里 `npu-target` 是占位 alias。有专用项目入口时用其等价只读检查，不绕过入口。
4. 连接成功后，在目标宿主机确认已有软件和设备，再进入下节 CLI 自检。连接未建立时交付缺项清单，不能在笔记本启动目标测量。

可直接提出：

> 使用 ascend-dma-diagnose，先检查已授权目标的连接、执行环境和依赖。列清缺少的条件并给出处理办法；环境确认后，再在空闲设备上执行约定矩阵与诊断。连接沿用项目工具，使用已有容器/解释器，不自动安装或升级软件。

连接、依赖或权限尚缺时，先交付“已发现条件、阻塞错误、具体处理人/动作、修复后重查命令”。安装/部署可按同仓 `remote-server-guide`、`ascend-docker`、`torch_npu` 的对应场景继续；它们是可选帮助入口，不是本 leaf skill 的强制运行依赖。转交不扩大既有授权，仍遵守项目连接与认证信息保护，不自动提权、重启或删除已有容器。

## 4. CLI 路径：先在目标宿主机自检

将示例路径替换为已有环境的实际路径。第一组检查宿主机，`doctor` 的顶层 `python/tools/frameworks` 属于 `controller_host`；宿主机没有 torch 不代表容器 backend 不可用。

```bash
python3 --version
id
command -v npu-smi
npu-smi info
python3 scripts/dma.py doctor --out checks/host.json
```

检查宿主机已有 torch 执行环境。`--python` 可指向已有虚拟环境，不需要切换或修改全局 Python：

```bash
python3 scripts/dma.py doctor --python /path/to/backend/python3 \
  --env-script /path/to/set_env.sh --load-backend torch \
  --out checks/torch.json
```

已有容器时，解释器和环境脚本均写容器内路径；先确认容器存在且运行中：

```bash
docker inspect --format '{{.State.Running}}' existing-name
python3 scripts/dma.py doctor --container existing-name \
  --python /path/in/container/python3 \
  --env-script /path/in/container/set_env.sh --load-backend torch \
  --out checks/container-torch.json
```

ACL 路径使用相同的执行环境选项，将 `--load-backend torch` 换成 `--load-backend acl`。它只做 dlopen/基础符号检查，不调用 `aclInit`；torch 路径只导入包，不执行 `set_device` 或设备分配。检查不自动获取设备独占权；后续真实快测仍须满足项目调度、空闲准入和映射条件。

### 怎样读 JSON 和退出码

| 项目 | 解释 |
| --- | --- |
| `controller_host` / 顶层字段 | 宿主机控制器的能力发现；某个可选工具为 null 需按其用途判断 |
| `execution_environment.status` | 同一 `--python`、`--env-script`、`--container` 下的元数据发现；需为 `available`，并核对 Python 版本与环境路径 |
| `backend_load.status` | 显式 `--load-backend` 的导入/dlopen 结果；需为 `available`，失败先读 stderr/error 与 command |
| 退出 0 | 请求的发现/加载检查已完成；未请求 backend 加载时，不代表已经具备 DMA 条件 |
| 退出 3 | 所选执行环境发现失败，或显式请求的 backend 加载失败；JSON 仍会保存 |
| 退出 2 | 参数、输出写入或命令级错误；先检查终端 stderr，不把它当成硬件降速 |

只有执行环境发现和所请求 backend 检查通过，才继续 [usage.md](usage.md) 的测试入口。结果为 `available` 也不是峰值性能或全部 API 支持保证。

## 5. 常见阻塞怎样处理

| 错误或现象 | 定位与处理 | 修复后重查 |
| --- | --- | --- |
| Agent 报模型不可用、认证/网络失败或命令权限被拒 | 先确认所选模型服务、Agent 登录与终端/连接权限；客户端已安装不等于服务可用。此时尚未进入硬件检测 | 先完成最小对话和只读命令，再加载 Skill |
| SSH 失败、无授权机器 | 检查项目连接入口、公钥认证/主机密钥和账号授权；用户在终端完成认证 | 用同一项目入口连接，再执行宿主机自检 |
| `npu-smi` 缺失/查询失败、设备不可见 | 核对是否在目标宿主机、驱动安装和设备权限；容器另查设备映射。涉及驱动/重启交运维处理 | `npu-smi info`；随后核验本机映射 |
| `source` 报路径不存在/权限错误 | 从 `execution_environment` 的 command/stderr 确认 host/container；使用该环境已存在且可信的 CANN 脚本 | 保持解释器和容器不变，重跑加载检查 |
| `ModuleNotFoundError: torch/torch_npu/...` | 核对所选解释器和包位置；缺包按已安装 CANN 与架构选择配套版本。不要对系统 Python 盲目 pip upgrade | 同一 `--python` 的 torch 加载检查 |
| `.so` 无法加载、`undefined symbol`、ABI 错误 | 核对环境脚本、动态库来源及 PyTorch/torch_npu/CANN/驱动配套；保留完整错误，按官方兼容表处理 | 相同 backend 的加载检查；再做获准的短测 |
| Docker 权限拒绝、容器不存在/停止 | 核对账号权限和准确容器名；由负责人授权访问或准备已有环境，不放宽 socket 权限 | `docker inspect`，再重跑容器 doctor |
| perf 权限不足/型号未适配 | 记录缺失的 PMU 证据；需要额外权限时由管理员按平台策略授予，不自动改全局 perf 配置 | PMU 采集；只需 DMA 时可显式 `--no-pmu` 并保留限制 |
| performance 或 NUMA 验证失败 | 核对 Linux policy、cpuset 和实际页查询证据；申请必要授权。Governor 不代替 BIOS；EFAULT 不算绑定成功 | 相同策略复测；条件不能满足时报告受限 |
| 设备繁忙或逻辑号映射不明 | 等待/换已授权空闲资源，或提供本机已核验 map；不终止训练、不按 BDF 排序猜编号 | 重新采集并按约定准入测试 |

## 6. 裸环境的准备与恢复

确实需要安装时，先记录硬件/架构、系统、驱动与固件、CANN、Python、PyTorch/torch_npu 现状，依据官方配套表列出具体版本组合、安装位置、权限和恢复办法，再由获准人员实施。优先使用组织已有镜像或独立虚拟环境；驱动、固件、系统服务、重启和全局配置变更需另有相应授权。不要靠循环升级、重装或关闭准入来尝试跑通。

只修改一次 shell 的环境可在退出后结束；依赖安装则按变更前记录恢复原环境，不自动卸载或覆盖已有业务环境。准备完成后重跑本页检查，再做授权空闲条件下的短测；保留版本、错误和不支持状态。

官方入口按目标版本选择，不照抄其他机器或“最新版本”的安装命令：

- [CANN 产品与软件入口](https://www.hiascend.com/cann)、[昇腾文档中心](https://www.hiascend.com/document)：选择相应 CANN/驱动版本的安装指南。
- [Ascend/pytorch 中文安装说明](https://github.com/Ascend/pytorch/blob/master/README.zh.md)、[版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)：核对 Python、PyTorch、torch_npu、CANN 与驱动/固件组合；对已部署版本优先阅读对应发布分支。

## 7. 只有历史结果时

解释原有 HTML/CSV/JSON 可以保持只读，不需要服务器账号。需要重新生成报告时，先核对归档版本及 `topology.json`、`results.json`、原始样本和 receipts 是否齐全，再将完整 run 复制到尚不存在的私有分析目录。`report --run` 会重写该目录内的派生记录、报告、复现脚本、manifest 和 bundle；它没有单独的 `--out` 参数。

```bash
cp -R /path/to/original-run /path/to/new-private-analysis
python3 scripts/dma.py report --run /path/to/new-private-analysis
```

保持原目录不变；新版本无法验证的旧数据保留错误或版本限制，不补造字段。不执行归档的 `reproduce.sh` 来“看报告”，因为真实 run 的复现脚本可能启动 DMA。合成 replay 是独立演示入口，不替换历史实测，也不构成本轮新实测。

## 报告绘图环境

正式整机拓扑使用 Graphviz 的 `dot`。先运行 `dot -V` 检查；它只负责离线排版，不参与测量，也不要求安装在被测服务器。可把完整结果目录复制到已有 Graphviz 的报告机，再执行 `python3 scripts/dma.py report --run RUN`。缺少工具时仍生成 DOT、带宽表、证据和明确标记的内置后备图，不应把后备图写成 Graphviz 已验证交付。支持安装方式与规格资料格式见 [reporting.md](reporting.md)。
