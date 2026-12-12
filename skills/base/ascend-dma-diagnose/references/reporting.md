# 表格、拓扑和报告交付

这份说明用于检查一次测试是否已经交付完整，也用于把已有归档重新排版。`report` 只读已有测量和采集证据，不启动 NPU 测试；报告重渲染会更新派生表格、图和归档包。原始拓扑、sample、receipt 与其哈希保持原样。

## 先看哪些文件

| 文件 | 用途 |
| --- | --- |
| `dma_bandwidth.html` / `.csv` / `.md` | 独立宽表：按机器和测试条件比较各 logical rank |
| `device-map.csv` / `.md` | rank、physical ID、BDF、PCI 祖先链、CPU/NUMA 与 I/O 单元归属 |
| `bandwidth-details.csv` / `.md` | 每卡状态、请求/验证字节量和原始 sample/receipt 路径 |
| `switches/index.html`、`switch-overview.svg`、`summary.csv/.json` | Switch 图册：每支上行/下行与终端数量、NPU/NIC/NVMe 展开、缩放和逐分支切换；层级从上到下 |
| `topology-interconnect.svg` / `.html` / `.json` | 整机互联总图、分区图册与来源索引；同设备多视图引用不累计数量 |
| `topology-fabric.svg`、`fabric.json` | NPU 工具报告的 UB/HCCS/SYS 等逻辑关系矩阵，保留原始 token 与未知项 |
| `io-*.svg` / `.dot`、`io-drawing.json` | 网卡、NVMe 按根总线分区绘图，包含完整 PCIe 祖先链、接口速率、驱动和型号 |
| `topology-machine.svg` / `.dot` | 用 Graphviz 绘制的 CPU 起始整机 I/O 图，以及可编辑源图 |
| `topology-machine-detail.svg` / `.dot` | 网卡/NVMe 与 NPU 全部关键设备逐节点展开；大图可缩放查看 |
| `topology.svg`、`topology-overview.svg` | 完整 PCI 树与概览；完整树保留每个 function 和直接父子边 |
| `topology-evidence.md` | 连接、分组与采集命令的对应关系，可追到 stdout/stderr 和哈希 |
| `hardware-profile.json` / `.md` | 已采集上下文、补充规格及未知字段，各自附来源与口径 |
| `commands.md`、`reproduce.sh` | 本轮命令记录与新输出目录中的复现入口 |
| `report.html`、`report-metadata.json` | 离线诊断报告与渲染器、口径、来源元数据 |

原逐 case 长表 `bandwidth.csv` / `.md` 继续提供。不要从截图手抄表格或用模型重新猜测数值；这些文件均由同一份已验证结果生成。

## 宽表怎样读

主表每行是一台机器的一组可比较条件：`memory`、`direction`、`mode`、backend、CPU/内存绑定、buffer、iters、warmup、repeats 和复制协议都需一致。表头中的 `cardN_GBs` 使用实际 logical ID；编号不连续时也不补造中间设备。BDF、物理槽位和 IOM/IIO 不塞进带宽格，统一到 `device-map` 查。

- `machine_ip` 只取明确记录或补充资料中的 IP；不把 SSH 别名当 IP，也不做 DNS 猜测。没有 IP 时保留 `hostname`。
- `solo` 行合并同一条件下先后执行的单卡结果。它不是同时运行：各 rank 有自己的 GB/s，组总速率留空。
- `concurrent` 行保留同一 case 的并发卡速率和共同时间窗得到的组总速率。`total_GBs` 不是各卡中位数相加；不同主机也不合成一个全局带宽。
- 同一 case 的混向对照在 `direction` 中逐卡列出方向，例如 `card1:H2D;card4:D2H`，可以直接区分两种反向组合。
- `H2D+D2H` 为两方向字节数和速率合计。不能平均拆成 H2D 和 D2H，也不能与单向 PCIe 容量直接比较。方向细分只有原始测量实际提供时才展示。
- 十进制 `GB/s` 与二进制缓冲大小 `MiB` 分开标明。一次 repeat 的请求字节量由 `buffer_MiB × 2^20 × iters` 得出；HD 再乘 2。多卡总请求量按选卡求和，所有 repeats 的总量再乘 repeats；预热、分配和内容校验不计入。
- 请求量与已验证搬运量分别保存。原始 sample 不全或内容/时间/receipt 核验失败时，不把请求量冒充成功量；缺测、失败、不支持留空，状态另列，不能填零。
- `CPU_performance=verified` 只表示 receipt 中记录的 Linux scaling governor 都为 performance，不代表 BIOS/BMC、DDR/NPS 已核验。

宽表旁的状态与字节明细需一并交付。检查某个格子时，先用 `source_cases` / `case_id` 找到对应原始记录，再核对 `validated`、`measurement_kind`、复制协议、字节量、时间窗和版本。合成样例始终带 `synthetic_fixture`，不能用来证明机器性能或硬件因果。

## 拓扑怎样画、怎样核验

先看 `switches/index.html`。图册按实际 Upstream Port 建立逻辑交换分支，每支列出下行端口数和所有后代 NPU、NIC functions、NVMe、管理/占位终端；“带几个下行端口”和“带几张 NPU”分别计数，不预设某种一带多形态。总览、CPU 分区和单支展开均由采集数据生成，NIC/NVMe 默认显示。无 Switch 或角色不明时如实显示已知路径，不补造分支。图册提供 SVG/DOT、计数表、精确成员、父边和来源哈希；报告内有总览及独立入口。

所有视图统一从上到下：CPU → RootBus / Root Port → Switch 上行 → 下行端口 → NPU、网卡、NVMe 或其他终端。相同层级可以横向并排。网卡按 PCI 设备地址列出实际 function 与接口速率，不能把多个 function 说成多张卡或多条物理链路。DSN 相等只保留候选关系，不据此合并或计算物理 ASIC 数。外部 UB、网络线缆仍使用独立证据，不借 PCIe 扇出补画。

正式整机图使用专门布局工具 **Graphviz `dot`**。CPU 在第一层；I/O 单元（有可信映射时）、RootBus、Root Port 和 switch 端口按真实祖先链向下；NPU 在下方。主图把 NIC/NVMe 按 CPU/RootBus 列为精确 BDF 清单，清单框不表示物理设备或连线；`topology-machine-detail.svg` 则展开它们的真实祖先链。桥层数由采集决定，不能为了凑齐三行而跳过上游端口。其他 PCI functions 可以在整机概览按根分组，但分组必须列出精确成员，完整树仍保留全部节点。

实线表示已采集的 PCI 父子链路，点线区分 switch 上下游端口的内部父层级；两者都可回到 sysfs 父子关系。CPU 与 RootBus 的虚线表示逻辑归属。链路标注区分 current/max 速率与宽度，端点与端口的能力不要互相替代。DSN 是所读 function 报告的标识，不自动证明同一物理交换 ASIC；共同 RootBus、IOMMU group 或相同 DSN 也不能单独证明共享瓶颈。

没有证据的 CPU 内部 I/O 路径、peer 物理连接、内存插槽布局保持未知。产品图中的比例推断、示意 DIMM 或汇总吞吐不能写成实测父子关系。补充规格只进入硬件资料区，不会改写拓扑原始连线。

在报告机检查渲染器后重新生成已有报告：

```bash
dot -V
python3 scripts/dma.py report --run runs/dma-full
```

Graphviz 可以只装在已有归档的报告机，测试机不因此增加依赖。遵从本机的软件安装规则；脚本不自动安装 Graphviz。找不到 `dot` 或渲染失败时，保留 DOT 和标明来源的后备图，并在元数据中记录状态；正式交付前在可用报告机重渲染并确认 `drawing.status=complete`。

`report.html` 支持明暗主题、搜索/根总线导航、设备证据细页和当前视图 SVG/PNG 导出。SVG 和 DOT 适合后续编辑；PNG 为当前视图的浏览器栅格导出。导出不能替代源图、设备映射和原始证据。

## 补充有来源的硬件规格

PCI/sysfs 只能直接提供一部分信息。算力各精度、设备内存峰值、芯片架构/缓存/调度、DDR 插槽、互联协议和 RAS 通常需要厂家手册、BMC 记录或额外测量。默认报告保留这些类别并显示未知，不从型号名字或设备数倒推出规格。

将私有补充资料写成独立 JSON，然后从 skill 目录运行：

```bash
python3 scripts/dma.py report --run runs/dma-full \
  --hardware-profile /private/path/hardware-specification.json
```

输入会先校验，再归档为 `hardware-profile-source.json`；之后同一 run 的 `report` 会复用它。它与生成后的 `hardware-profile.json` 是两种格式，后者不是下一次 `--hardware-profile` 的输入。要更新资料，再传新的输入文件。原始 `topology.json` 和测量 receipt 不受补充资料覆盖。

输入结构如下；文档地址为保留示例，字段为未知，不代表任何机器配置。填写实际规格时应替换为已核验资料，并补齐来源、日期和适用范围：

```json
{
  "schema_version": "1.0",
  "host": "替换为本次topology.json的host原值",
  "machine_ip": "192.0.2.19",
  "notice": "私有规格补充；来源须由操作者核验",
  "fields": {
    "npu_memory_capacity": {
      "value": null,
      "unit": "GiB",
      "source_type": "unknown",
      "scope": "单个逻辑 NPU；容量尚未补证"
    },
    "npu_memory_bandwidth": {
      "value": null,
      "unit": "GB/s",
      "source_type": "unknown",
      "scope": "单个 NPU；规格与实测分开",
      "direction": "未确定单向/双向口径"
    }
  }
}
```

`host` 可省略；提供时必须与采集对象完全一致。`machine_ip` 可省略；提供时只能是明确的 IPv4/IPv6 地址，不接受主机名。输入最大 1 MiB，拒绝重复 JSON key、非有限数字、未知顶层字段和不支持的字段 ID。来源字符串只作为文本保存，不下载、不执行，也不作为额外文件包含。

每个非空规格字段须有 `source_type`、`source`、ISO 格式 `source_date` 和 `scope`。数字还须有显式 `unit`；带宽须有 `direction`（写清单向、双向合计、端口合计等）；`derived` 还须有 `method`，写明推导公式与输入。`evidence_refs` 可列出归档中的命令 ID、文件/页码等。不要把来源标记当作独立核验结果：

| `source_type` | 适用含义 | 报告如何呈现 |
| --- | --- | --- |
| `official` | 有明确版本/页码的厂家规格 | 提供的规格，未自动验证 |
| `measured` | 外部实测记录，有命令或原始文件来源 | 提供的实测引用，与本次采集分开 |
| `derived` | 有公式和输入证据的推导 | 推导资料，不自动升级为观测 |
| `inferred` | 尚待验证的解释或结构推断 | 推断资料，不能画成确定物理边 |
| `unknown` | 没有充分资料 | 值必须为 `null` |

已采集字段遇到同名补充资料时保留采集值，另列补充引用；值不一致时产生警告。单个设备规格不会自动乘设备数量得到节点峰值。`node_*` 汇总必须有自己的范围、来源和算法；带宽合计还要解释端口、方向及是否可同时达到。

## 可填写的字段 ID

以下 ID 均稳定保留在生成的硬件资料中。已采集的数据自动填入；未采集的不填。自定义资料使用 `custom.` 前缀，避免把拼错的正式 ID 静默当成新规格。

| 类别 | 字段 ID |
| --- | --- |
| 对象与型号 | `machine_name`, `cpu_model`, `cpu_vendor`, `cpu_architecture`, `cpu_sockets`, `logical_cpu_count`, `logical_npu_count`, `npu_models`, `form_factor` |
| CPU / 内存 / NUMA | `numa_mapping`, `os_memory_kib`, `ddr_rate`, `dimm_capacity`, `dimm_population`, `memory_channels`, `nps_configuration`, `cpu_performance_policy`, `bios_performance_policy`, `cpu_interconnect`, `cpu_interconnect_bandwidth` |
| 单 NPU 计算规格 | `compute_mxfp4`, `compute_fp8`, `compute_int8`, `compute_bf16`, `compute_fp16`, `compute_tf32` |
| 单 NPU 内存与架构 | `npu_memory_capacity`, `npu_memory_bandwidth`, `die_architecture`, `cache_configuration`, `scheduling`, `auxiliary_cpu` |
| 主机与 PCIe | `host_pcie_capability`, `pcie_links`, `pcie_encoded_ceiling`, `device_affinity`, `io_mapping`, `nic_inventory`, `nvme_inventory` |
| 互联与可靠性 | `peer_protocol`, `peer_topology`, `peer_ports`, `npu_io_peak`, `external_fabric`, `external_fabric_bandwidth`, `network_interface`, `expansion_topology`, `expansion_scale`, `reliability`, `communication_offload`, `thermal_power` |
| 节点汇总 | `node_compute`, `node_memory_capacity`, `node_memory_bandwidth`, `node_interconnect_bandwidth` |

算力需在 `scope` 中写明稠密/稀疏、精度、单芯片/板卡/逻辑设备；内存需区分单芯片/单设备/整机、设备内存/OS 可见内存；I/O 需区分编码后理论容量、线速、payload 实测和汇总带宽。单位原样呈现，不暗中换算或把单向数值变成双向。

## 需要公开规格示意时

用户希望隐去真实拓扑、改用公开白皮书说明能力时，另做一份明确标注“公开规格示意、非实测”的图。仅采用用户授权公开且实际核验过的官方资料，保留文档链接、版本/查阅日期、PDF页码、配置档位和方向口径；使用 Graphviz 输出独立 DOT/SVG。公开资料未给出的 Host CPU、根端口、IOM/IIO、NIC/NVMe 和实际设备数量应保留未知，不参照私有机器补齐，也不把支持能力画成已启用物理连线。

这种图和 `hardware-profile-source.json` 是说明资料，不替代 `topology.json`、测试表或因果证据。NPU片上AI CPU与主机CPU分开，产品支持的多种档位与实装SKU分开；原文用GB就保留GB。可将公开规格输入 `--hardware-profile`，但生成的采集图仍忠实保留原始采集，不能悄悄替换。若用户要求只展示公开资料，单独交付规格示意页，真实测量表与原始证据保存在私有附件中。

## 交付检查

1. 主表独立打开可读，机器、条件、rank 列和字节量齐全；未知和失败不伪装为零。
2. 图中任一 NPU 可沿真实父子边回溯到根；NIC/NVMe 没有丢失；完整树的 function 数和父子边与采集一致。
3. 逻辑归属、推断、已采集、未知和合成数据能一眼区分；IOM/IIO 名称与方向必须有型号适配和校准证据。
4. 报告每项结论串起怀疑、可区分预期、实验、原始结果、决策与限制；未定位到的内部层级仍标未知。
5. 私有报告不进入公开 PR。公开回归只用独立虚构的 fixtures；不能把真实机器改名、抹 IP 后当作合成样例。发布前按 [publication.md](publication.md) 检查内容和历史。

## 整机互联图如何达到可读的架构图效果

先看 `topology-interconnect.html`：NPU 主链、逻辑互联矩阵、网卡/存储路径各自分区，每个设备可沿 BDF 与根端口对应。下载的 `topology-interconnect.svg` 是同一批分区的完整总图；报告内可一键导出 PNG。子图保留原尺寸 SVG，避免为把所有 function 挤在一排而缩成小字。

网卡分区标出 interface、网络端口 Mb/s 和驱动；PCIe 分别标 current/max 代际、lane，不能把网络端口速率当作 PCIe 速率。NVMe 标出控制器与型号。多 function 仍逐一保留，分支不代表独立物理插卡或独立物理链路。CPU/桥在多页出现是同一设备的视图引用。

`collect` 自动保存 `npu-smi info -t topo` 的命令和原始 stdout。矩阵按明确 logical ID 与已核验 BDF 对应，UB/HCCS 与 SYS/PCI 路径分色；不对称、缺行或身份不明确时保持未知。该矩阵显示逻辑访问关系，不能单独证明具体 UB switch、物理端口、lane 或全连接布线。

物理机箱、刀片、slot、外部交换机/网线、UB 端口 map 需要额外的 BMC/FRU、厂家文档或明确采集。用户提供架构图可借鉴分层、图例和信息布局，不能把那台机器的连接关系套到被测机上。公开规格图与实机路径图分别标注来源。

旧归档可提供同机的补充逻辑拓扑 JSON：`python3 scripts/dma.py report --run RUN --fabric-capture CAPTURE.json`。输入包含 `schema_version` 为 `1.0`、与归档一致的 `host`、`command` 为 `["npu-smi","info","-t","topo"]`、带时区的 ISO `collected_at`、整数 `exit_code: 0` 和完整 `stdout`；可加 `stdout_sha256` 与 `capture_scope` 说明读取区间。文件最大 8 MiB，stdout 最大 1 MiB。先在目标机执行原命令并保留真实输出，不能编造采集时间或成功状态。输入另存 `fabric-source.json`，保留原 topology/receipt；来源、采集时刻与哈希进入图的证据索引。

## 中文图表与字体

所有面向读者的图标题、图例、坐标轴、注释、悬浮说明、状态和结论默认中文，包含拓扑主图、完整树、后备图、UB 矩阵、网卡/存储分区、公开示意及 PNG 导出。专有名词、设备型号、接口标识、BDF、命令、单位和原始证据保留原文。英文数据字段只用于机器接口，展示标签另写中文。

绘图工具使用可显示中文的字体，例如 Noto Sans CJK SC、思源黑体、苹方或微软雅黑。先检查生成的中文 PNG/SVG，确认没有方框、缺字、标签重叠或截断。没有中文字体时应说明缺项，不静默生成缺字图片。
