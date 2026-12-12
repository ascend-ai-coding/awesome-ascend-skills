---
name: ascend-dma-diagnose
description: "当用户要测昇腾主机↔NPU 的单卡或并发搬运带宽、排查 H2D/D2H/双向降速或比较 pinned/pageable、torch/ACL 时使用。组织基准和匹配实验，联查 PCIe、CPU/NUMA、型号适配的 IIO/IOM 及代码证据，交付带宽表、拓扑与诊断报告；多机仅协调各机本地 DMA，不替代环境部署、Profiler 分析或 HCCL 测试。"
---

# Ascend DMA 带宽与拓扑诊断

用户请求测试或排查主机↔NPU 搬运性能时，完成采集、基准、异常对照和报告。一次请求足以启动授权机器与设备范围内的整套流程，不要求用户为每个常规对照重写 prompt。用户只要求解释已有输出时，先分析已有证据，保持其只读范围。

## 何时选择这个 Skill

这是 `base` 域的独立 leaf：任务是用可比较的 Host↔NPU 微基准定位搬运差异，环境准备、拓扑和源码核对都服务于这项任务，不承担通用部署或整网调优。

| 用户目标 | 选择与边界 |
| --- | --- |
| 比较 pinned/pageable、单卡/并发、方向或 torch/ACL 的搬运差异 | 使用本 Skill，按匹配实验推进并保存复现证据 |
| 使用厂商现成工具做健康、算力、功耗、压力或常规带宽检查 | 优先 `ascend-dmi`；本 Skill 不复制其设备管理或复位流程 |
| 准备 SSH、容器或框架环境 | 使用已有项目连接流程；同仓可选 `remote-server-guide`、`ascend-docker`、`torch_npu`。未安装这些技能时仍可按本文的前置检查处理 |
| 分析已有 Profiler 文件中的计算、通信、下发瓶颈 | 使用 `profiling-analysis`；本 Skill 不替代整网 Profiling 分析 |
| 测试 HCCL 集合通信或跨机网络 | 使用 `hccl-test` 等对应工具；`fleet` 仅协调各机本地 DMA |

## 快速开始

先确认 Agent 能通过已授权的连接访问目标 Linux 宿主机，或操作者已在目标宿主机终端。控制器需要 Python 3.9+；torch 后端需要已有配套 torch/torch_npu/CANN，ACL 后端需要已有 CANN Runtime。运行库可位于已有容器，控制器、拓扑和占用检查仍在 host。首次配置、权限不足或缺少依赖时，先按 [前置条件与故障恢复](references/preflight.md) 列出缺项并准备环境；不要把安装了 Skill 当成已安装运行库。

在目标宿主机的 skill 目录中，先检查准备运行的同一环境，再测量：

```bash
python3 scripts/dma.py doctor --load-backend torch --out checks/torch.json
```

检查通过、设备已获准且满足空闲条件后，再运行：

```bash
python3 scripts/dma.py run --out runs/dma --cards all \
  --memory pinned pageable --directions H2D D2H HD \
  --modes solo concurrent --backend torch --diagnose --performance require
```

已有 CANN 需要激活时，给两条命令都加 `--env-script /path/to/set_env.sh`；选用 `--container existing-name` 或 `--python /path/to/python3` 时也在两条命令保持一致。路径按所选 host/container 解释。核对 `execution_environment.status` 和请求的 `backend_load.status` 均为 `available`；失败时依据保存的 stderr 恢复，不能继续把环境错误当作带宽异常。导入成功仍需设备映射、权限与空闲准入。源码分析可另加用户提供的 `--source-code PATH`。

默认只使用已有环境，不保存认证信息，不自动安装软件、提权或修改驱动。连接或部署条件缺失时给出明确准备步骤；只有已获得授权的环境配置才可继续执行。安装、单卡、重跑和完整参数见 [usage.md](references/usage.md)。

完成后先打开 `runs/dma/dma_bandwidth.html`，按每行条件比较各卡；`runs/dma/report.html` 提供拓扑、实验判断和证据。原始记录、CSV、命令与复现脚本一起保存在该目录及 `bundle.zip`，无需从报告截图整理数据。已有归档只需执行 `python3 scripts/dma.py report --run RUN` 即可重建表和图。

## 诊断工作流

1. **确认可测试范围。** 发现实际设备数和 runtime logical ID↔physical ID↔BDF。多芯片、非连续物理 ID、部分可见或重排无法确证时，要求明确的 device map，禁止按 BDF 排序造 rank。区分整机设备数与本次选择数。
2. **先采完整证据。** 包含所有 PCI functions、NPU、NIC、NVMe、其他设备，记录真实 parent 链、RootBus、Root Port、链路两端 current/max、AER、DSN、CPU socket/NUMA。一个 CPU 可有多个 NUMA node，不能拿 node ID 当 socket ID。
3. **在空闲机器做完整基准。** 环境不明确时按 [前置指引](references/preflight.md) 用 `doctor --load-backend torch`（或 `acl`）核验同样的 python/container/env-script。先解释不可用项，准备完成后再测试。默认 pinned/pageable × H2D/D2H/HD × 逐设备 solo/选中设备 concurrent。用户限制的设备、内存类型或方向优先。训练忙则等待或换已授权空闲机器，不结束训练、不重启容器来腾资源。
4. **异常后主动定维对照。** 用同一上游对卡同向/反向、独立上游同向、各设备双向、CPU/NUMA 绑定和 torch/ACL 匹配对照缩小原因。每轮只改变一个关键维度。CLI 默认诊断预算 12 个追加 case；仍缺关键证据时在授权范围内调整预算或追加独立 case，不把预算耗尽当成根因已确认。
5. **联结计数器和代码。** CPU/DDR/BIOS、逐跳链路和背景负载补证按 [hardware-checks.md](references/hardware-checks.md)；需要 IIO/IOM/IMC 时读 [pmu-platforms.md](references/pmu-platforms.md)；需要解释框架与底层 API 差异时读 [code-paths.md](references/code-paths.md)。没有型号适配、权限或源码时保留未知，不能补造解释。
6. **完成证据归因与交付。** 每项结论列出假设、若真/若假的预期、实验、原始结果、决策及限制。受控对照支持到哪一级就写到哪一级，未定位的内部资源/调度层级明确保留。

详细的触发条件、实验选择和停止条件见 [diagnostic-playbook.md](references/diagnostic-playbook.md)。多机统一采集和跨主机对照按 [fleet.md](references/fleet.md) 执行。维护或接入脚本时再读 [data-contract.md](references/data-contract.md)。

## 必须保持的测量口径

- 主控制器在 spawn worker 前不导入 NPU 框架。分配、first touch、warmup 和内容验证在计时外；同一 repeat 的所有选中设备重复 barrier，核验完整样本和内容。
- HD 使用独立 H/D 缓冲区；pinned 为两个设备 stream，pageable 同步 API 用两个 host 线程。HD 的字节数是 H+D 各计一次，不能把串行 H 再 D 改名为双向并发。
- GB/s 为十进制。每卡按自己的完成时间计算；group total 按共同时间窗计算，不直接相加每卡中位数。Pageable 同步 enqueue 已包含复制完成与 HD 线程 join；Event 包含 stream 等待和提交间隙，不能叫纯 DMA engine busy time。
- 对照保持 CPU/NUMA、backend、张量 dtype/layout、copy/sync 协议和软件版本一致。Pinned 页查询 EFAULT、容器限制或整段 VMA 信息都不能证明精确缓冲区已落在本地 NUMA。
- 按实际 PCIe 代际、协商宽度和两端能力计算容量，不使用跨代、跨宽度的固定带宽阈值。Pageable 包含 staging/CPU 路径，不与 pinned 的 PCIe 理论值作硬性比较。
- 同 RootBus 不等于同一条共享链路；DSN 重复不确定物理 ASIC；IOMMU group 不等于 IOM/IIO。拓扑中的共同路径只是观测事实，其降速因果需要匹配实验。
- PMU unsupported/未计数不是零；方向标签按该型号事件语义保存，再用定向流量校准。计数率或一次平台值不等于 IOM/IIO 上限，双向合计也不等于单向容量。

## CPU 性能模式

`--performance record` 只记录，`require` 核验现有 governor，`set` 在本轮修改并恢复 governor。用户明确要求高性能时，使用 `set` 或以 `require` 证明已满足；不能只写“已优化”。这不代表 BIOS/BMC 高性能、DDR/NPS 或内存通道配置已核验，缺少的硬件证据单独列出。

## 三组交付

1. 独立 `dma_bandwidth.csv`、`dma_bandwidth.md`、`dma_bandwidth.html`：每行是机器 × solo/并发 × 方向 × pinned/pageable，每列 `cardN_GBs` 对应实际 logical ID。沿用测试包的宽表布局；缓冲区、迭代、预热、重复次数保留在行内。BDF / CPU / NUMA / IOM/IIO 另存 `device-map.csv`，状态和字节量见 `bandwidth-details.csv`。原长表 `bandwidth.csv` 继续提供。表格由随包 Python 代码生成，不手抄数值、不用模型临时拼表。
2. `topology-machine.svg` 用专门画图工具 **Graphviz dot** 绘制：CPU 在第一层，I/O / RootBus / 端口居中，NPU 在下层，层数服从实测桥链。主图按 CPU/根总线标出 NIC/NVMe 精确 BDF 清单，另附它们逐设备展开图。`topology-interconnect.svg/.html` 把 NPU 链、UB/HCCS 逻辑矩阵、网卡和存储完整路径分区组合，可整图导出 PNG；接口名/网络速率、PCIe current/max、NVMe 型号分别标注。交付可编辑 DOT、完整 `topology.svg`、概览图及 `topology-evidence.md`；完整树不丢节点，分组公开精确成员，命令可追到 stdout/stderr 与哈希。缺少 Graphviz 时保留 DOT、标明后备图；在有 Graphviz 的报告机重渲染后再交付正式整机图。
3. 离线 `report.html`：怀疑 → 区分性实验 → 证据 → 决策 → 限制；结论分 measured/derived/inferred/unknown。仓内 replay 只提供独立构造的合成样例，必须标记 synthetic_fixture 和非实测；合成数据不进入真实硬件因果确认。

报告的表头、分组、画图、规格来源和导出用法见 [reporting.md](references/reporting.md)。报告保留算力各精度、HBM、CPU/DDR/NUMA、架构/缓存/调度、互联/组网/RAS、单卡与整机口径及来源日期。采集不到的规格显示未知；需要补充时使用带来源的 `--hardware-profile`，不能把产品示意图当实测连接。

交付前检查图中节点/父子边与采集数据一致、CSV 与原始 sample 可重算、复现记录不含口令或真实认证信息。源码候选命中、硬件配置未读到、PMU 不支持等限制保留在最终报告。

## 公开发布边界

真实采集、运行报告和拓扑保留在用户私有输出中。隐藏 IP、序列号或改名 BDF 仍会保留连接关系，不能据此将数据放入公开 PR。默认公开示例使用从零构造的虚构数据；不包含真实设备规模、连接、rank→IOM/IIO 归属、性能数值、截图或私有命令输出。公开 PR 默认使用通用说明和合成验证；材料所有者明确授权后，可附带来源的公开资料示意或不含连接关系的聚合实测预览，分别标注来源与限制。发布检查见 [publication.md](references/publication.md)。
