# 融合算子 DFX Dump 定界（卡死 / AIC·AIV Error / CCU·AICPU 错误）

> 适用：通算融合算子（通信 + 计算融合；当前实现为 MC2 系列，如 AllGatherMatmul / AlltoAllMatmul / MatmulReduceScatter / MoeDistribute / mega_moe 等）在**卡死（超时）/ AIC·AIV Error / CCU·AICPU 内部错误**时使用。**仅当现场存在 DFX dump（`tiling_data_*`、`workspace_segN_typeM_*` 等）时加载本页**；无 dump 时不加载。
> 当前 DFX 工具与布局来自 ops-transformer 仓 `mc2/tools/dump_analysis/`；后续融合算子若沿用同一 DFX 方案可直接沿用本流程。
> ⚠️ **现场无 dump 时不要自行仿真**：dump 路径不存在时先与用户确认路径、DFX 开关与采集条件；**禁止从 kernel 源码反推格式、自行构造仿真 dump 来"跑通"解析工具**。仅当用户明确要求验证工具功能时，才可构造样例。

## 1. DFX 判定工作流

```text
卡死/AIC·AIV Error + DFX dump 可用？
│
├─ [1] 识别算子与通路（6 通路表；CCU 通路有 xn/cke 地址表，URMA 通路有 comm_context）
├─ [2] 一键解析（先 source set_env.sh）：parse_mc2_dump.py <operator> <dump_dir>
│       工具位于 ops-transformer 仓 mc2/tools/dump_analysis/；批量解析生成 TilingData / ArgsInfo / Workspace TXT
│       文件缺失排查：DFX 开关（MC2_DFX_ENABLE）/异常回调注册/WorkspaceLayout/目录选择
│       路径不存在 → 与用户确认采集条件，不要自行构造仿真 dump
├─ [3] StateDump 多核状态判定（定界核心）→ 见下表
├─ [4] tilingData / workspace 对账（WorkspaceLayout offset/size；parse_matrix.py 看数值）
├─ [5] 定界出口（强制）：
│       通信引入 → HCCL 组件定位（communication 域），附 StateDump 卡点证据
│       算子引入 → 模式C/D/G + [aicore-errcode-pc.md](aicore-errcode-pc.md) PC 反汇编定位缺陷行
└─ [6] 辅助工具：bandwidth_test（带宽压测区分带宽瓶颈 vs 逻辑缺陷、构造复现用例）
```

### StateDump 判定规则表（核心）

> ⚠️ **计数回绕（必读）**：`commit` / `wait` 为 **uint8_t**，由 DoDump `+=` 累加，**256 次后回绕**（例如 256 次 commit、255 次 wait 时表现为 `commit=0, wait=255`）。因此判定必须用**模 256 差** `(commit - wait) & 0xFF`，不能直接用原始计数的大小关系。
>
> 且必须结合 `phase`、`position` 与**预期通信轮次计数**共同判断，防止漏判整轮未完成通信；"模 256 相等"不能单独证明通信全部完成，无法排除整轮回绕时应标记为**证据不足**，不得据此做强因果结论。

| StateDump 信号 | 判定 | 下一步 |
|---------------|------|--------|
| `magicValid=0`（activeSlots=0） | 该核未执行到 Init 写入点 | 查 Kernel 初始化/地址/采集时机 |
| `(commit - wait) & 0xFF == 0` 且全部核 `phase` 达 `COMM_FINALIZE`（或 `COMM_WAIT` 后无新增），且 position/预期轮次一致 | 通信均已等待完成（模 256 相等仅作必要条件，需三项一致） | 卡死不在通信等待 → 查计算侧（模式C）；任一不一致 → 证据不足 |
| `(commit - wait) & 0xFF > 0`（某核，模差）且 `phase` 处于 `COMM_COMMIT`（已提交未等待） | 已提交未等待完成，卡死在通信等待 | 定位 handle/轮次 → 通信侧（HCCL 组件定位） |
| 各核 `turn` 不一致 | 执行轮次错位 → 执行序/快慢卡 | log_graph_analysis.py 看各卡执行次数/顺序 |
| 某核 `position` 停滞不变 | 卡死在该执行位置 | position 枚举 → 对应 kernel 代码段 |
| 某核 `phase` 停滞 | 卡死在该通信阶段 | phase 枚举 → 通信 API 调用点 |
| 单核异常而多核正常 | 局部核逻辑问题 | 结合 PC 反汇编定位（模式G/K） |
| 全核同 PC 异常 + position/phase 一致 | 共同输入/上下文非法 | 模式G（上下文）/模式M（规格超限） |

### 定界细则（通信 vs 算子）

| 判据 | 指向 |
|------|------|
| commit 后 wait 不返回（按模 256 差判定）、phase 停滞在 `COMM_COMMIT`/`COMM_WAIT` | 通信引入 → HCCL 组件定位 |
| 通信数据区（COMM_OUT/RECV_BUF/GATHER）内容异常 | 先查算子写入逻辑（偏移/轮次计算），再查通信 |
| MM_RESULT/PERMUTE_OUT 内容异常、计算 position 停滞 | 算子引入 → 本 skill 模式C/D/G |
| xn/cke 地址表异常（CCU 通路） | CCU/通信资源 → 联动 HCCL 组件定位 + CCU 维测 |

### 局限性

DFX 记录为平衡性能做了精简（劣化要求 ≤2%），只能大致定界；被踩内存类问题可用前后半段保护、特殊填充、只读属性、临终副本校验或 oom/msSanitizer 辅助。

## 2. DFX Dump 解析工具用法

> 精简自 ops-transformer `mc2/tools/dump_analysis/MC2_DUMP_USAGE.md`。脚本维护在代码仓，本文件只收录分析所需用法与结果解读；完整细节以仓内原文档为准。

```bash
# 工具目录：CANN ops-transformer 仓 mc2/tools/dump_analysis/；入口 parse_mc2_dump.py（仅标准库，Python 3.8+）
# 解析前先 source set_env.sh：脚本靠 ASCEND_CANN_PACKAGE_PATH 等环境变量定位 kernel_tiling.h
# 未加载环境时会告警并回退默认布局（Mc2InitTiling=64 / Mc2CcTiling=512 / TCubeTiling=200），跨版本偏移可能不准

python3 parse_mc2_dump.py <operator> <dump_dir>       # 批量解析 → 生成 TilingData / ArgsInfo / Workspace TXT，输出到 <dump_dir>/mc2_dump_analysis/<标准算子名>/
python3 parse_mc2_dump.py /path/to/workspace_seg2_type12_MatmulReduceScatterV2.xxx  # 单文件解析
```

### 支持的算子与通路

| 算子 | 通路 | 别名 |
|------|------|------|
| AllGatherMatmulV2 | CCU | `agmmv2` |
| AllGatherMatmulV3 | AIV + URMA | `agmmv3` |
| AlltoAllMatmul | 主线 CCU / Apace CCU（按 TilingData 自动识别） | `a2amm` |
| AlltoAllMatmulV2 | AIV + URMA | `a2ammv2` |
| MatmulReduceScatterV2 | CCU | `mmrs` |

### Dump 文件类型与预期集合

| 文件 | 通路 | 解析内容 |
|------|------|---------|
| `tiling_data_*` | 所有通路必有 | Tiling 参数、通信参数、WorkspaceLayout 及各 Segment 的 offset/size |
| `args_info_*` | 所有通路必有 | Kernel 参数名及对应 GM 地址 |
| `workspace_segN_typeM_*` | 所有通路必有 | 实际采集到的 Workspace Segment（N=段序号，M=数据语义） |
| `xn_addr_info_*` / `cke_addr_info_*` | 仅 CCU 通路（AGMMV2/A2AMM/MMRS） | XN/CKE 地址表（小端 uint64，每行 64 个地址） |
| `comm_context_*` | 仅 AIV + URMA 通路（AGMMV3/A2AMMV2） | URMA 通信上下文（rank/channel/通信缓冲区地址） |

不参与统一解析：`exception_info.*`、`peermem_window_*`、`peermem_segN_typeM_*`、算子 `.o`/`.json`。

> **文件缺失排查四步**：① DFX 开关（TilingData 中 `DfxDumpInfo.MC2_DFX_ENABLE`）→ ② 异常回调是否注册（`IMPL_OP(...).ExceptionDumpParseFunc`）→ ③ TilingData 的 WorkspaceLayout → ④ Dump 目录/算子名是否选对。
>
> ⚠️ 确认后现场仍无 dump 时，按"采集条件不满足"回报用户；**不要从源码反推格式、写脚本构造仿真 dump**（会得到看似跑通的假证据）。

### type12 / STATE_DUMP 解析（定界核心）

按核划分的运行状态区，**不是矩阵数据**：每核 512 字节为一个 slot。

| 字段 | 含义 |
|------|------|
| `magic`/`magicValid` | slot 是否已被 Kernel 初始化；有效值 `0x5A5A5A5A` |
| `coreId`/`coreType` | 核编号与核类型（C 核/V 核；从同目录 tiling_data 读 AIC 核数判定） |
| `turn` | 当前执行轮次 |
| `position` | Kernel 记录的执行位置（标签与算子/通路相关） |
| `phase` | 当前通信阶段 |
| `commit` | 该核已提交的通信次数（**uint8_t，256 次回绕**） |
| `wait` | 该核已等待完成的通信次数（**uint8_t，256 次回绕**） |

要点：

- `commit`/`wait` 为 uint8_t 且由 `+=` 累加，判断完成/等待必须用**模 256 差** `(commit - wait) & 0xFF`，并同时核对 `phase`（代码枚举 `COMM_INIT`/`COMM_PREPARE`/`COMM_COMMIT`/`COMM_WAIT`/`COMM_FINALIZE`）、`position` 与预期轮次；无法排除整轮回绕时按证据不足处理
- 多数后端只展开 `magicValid=true` 的 slot；`activeSlots=0` → 检查 StateDump 起始地址、Kernel 初始化、异常采集时机
- **Wait 只在 `notifyFlag_` 核执行**：部分算子（如 AGMMV2）仅指定核（如 AIC 或 AIV `blockIdx==0`）调用 `hccl_.Wait`，其余核 `(commit - wait) & 0xFF > 0` 属正常；判断"卡在通信等待"前先确认该核是否本应执行 Wait
- MMRS：AIC 核数 N 对应 AIV 核数 2N，预期 `3N` 个 slot（`expectedSlots`/`validExpectedSlots` 为展示辅助字段）
- 单文件解析 StateDump 时脚本自动关联同目录时间戳最近的 `tiling_data_*` 取 AIC 核数；核类型"未知"时检查两文件是否同目录同名算子

### parse_matrix.py（按行列查看数据）

```bash
python3 parse_matrix.py <bin_file> --dtype <type> --rows <M> --cols <N> [范围参数]
# 范围：--row-range S E / --col-range S E（左闭右开）/ --row R... / --col C...（离散）
# --transpose：列优先布局；未指定行范围时固定显示前 16 行
# dtype：bf16/fp16/fp32/int8/uint8/fp8_e4m3/fp8_e5m2/e8m0/fp4_e2m1
# 元素下标 = row × cols + col；rows/cols 必须结合 TilingData 与 Kernel 数据流确认
```

### 通用辅助脚本

| 脚本 | 用途 |
|------|------|
| `log_graph_analysis.py` | graph 图文件分析：各卡各轮执行的算子次数/名称 → 定位执行序不一致导致的卡死 |
| `profiling_analysis.py` | profiling 分析：Duration/aiv_vec_time/aiv_scalar_time/aiv_mte2_time/aiv_mte3_time 平均抖动 → 定位快慢卡 |
| `dump_analysis.py`/`_A2`/`_megamoe`/`_moe_ep` | dispatch&combine（Moe）多卡 win 区 dump 一键分析 |

### 常见检查项

| 现象 | 检查 |
|------|------|
| "没有找到受支持 Dump 文件" | Dump 根目录/算子名正确？文件名含算子名？ |
| 无 xn/cke 文件 | 当前是否真为 CCU 通路？ |
| 无 comm_context | 当前是否真为 URMA 通路？ |
| workspace 文件大小 ≠ Segment size | 段偏移/对齐 padding/采集时机 |
| StateDump 全部无效 | Kernel 初始化/StateDump 起始地址/异常发生阶段 |
| 核类型"未知" | tiling_data 与 StateDump 同目录且文件名含相同算子名 |

## 3. Workspace Segment 语义与 DFX 布局

> 解析以本次 TilingData 中实际 `segCount/type/offset/size` 为准。

### Workspace Segment type 语义

文件名 `segN` 是本次 WorkspaceLayout 的段序号，`typeM` 才是数据语义；段序号随通路/条件变化（可选段长度为 0 时不出现），**不能只凭 segN 判断内容**。

| type | 含义 |
|-----:|------|
| 0 | `LIB_API`，系统库预留 Workspace |
| 1 | `ND2NZ`，格式转换缓冲区 |
| 2 | `GATHER`，Gather 数据缓冲区 |
| 3 | `GATHER_SCALE1` |
| 4 | `GATHER_SCALE` |
| 5 | `COMM_OUT`，通信输出缓冲区 |
| 6 | `PERMUTE_OUT`，转置输出缓冲区 |
| 7 | `BIAS` |
| 8 | `MM_RESULT`，Matmul 结果/部分通路通信发送区 |
| 9 | `RECV_BUF`，通信接收区 |
| 10 | `COMM_INT8` |
| 11 | `DYNAMIC_QUANT` |
| 12 | `STATE_DUMP`，每核运行和通信状态（DFX 核心） |
| 13 | `MM_WORKSPACE`，Matmul 内部临时区（不是结果矩阵） |
| 255 | `RESERVED`，对齐或预留区域 |

### 各算子当前 Segment 顺序

| 算子/通路 | Segment 顺序（可选段 >0 才出现，segN 实际可能不连续） |
|-----------|------------------------------------------------------|
| AllGatherMatmulV2 | `LIB_API → GATHER_SCALE1(可选) → GATHER(可选) → BIAS(可选) → STATE_DUMP` |
| AllGatherMatmulV3 | `LIB_API → STATE_DUMP` |
| AlltoAllMatmul 主线 CCU | `DYNAMIC_QUANT/commX1Scale(可选) → COMM_OUT(可选) → DYNAMIC_QUANT/transX1Scale(可选) → PERMUTE_OUT(可选) → STATE_DUMP` |
| AlltoAllMatmul Apace CCU | `DYNAMIC_QUANT/commX1Scale(可选) → COMM_OUT(可选) → STATE_DUMP` |
| AlltoAllMatmulV2 | `LIB_API → STATE_DUMP` |
| MatmulReduceScatterV2 Direct RS | `MM_RESULT → MM_WORKSPACE(可选) → RESERVED/padding(可选) → STATE_DUMP` |
| MatmulReduceScatterV2 A2A+ReduceSum | `MM_RESULT → RECV_BUF → MM_WORKSPACE(可选) → RESERVED/padding(可选) → STATE_DUMP` |

> A2AMM 与 MMRS 的段表从 Kernel 收到的用户 Workspace 起点开始，不登记 `LIB_API`；其他三类登记。

最终含义须同时核对：① 当前分支 `WorkspaceSegType` 枚举；② Tiling 侧 `BuildWorkspaceLayout()` 的顺序/offset/size；③ Kernel 侧 GlobalTensor 的 Workspace 地址偏移与数据类型。

### STATE_DUMP slot 布局（每核 512B，共 64K = 128 × 512B）

| 字段 | 大小 | 说明 |
|------|------|------|
| MagicNum | 4 字节 | `0x5A5A5A5A`，Kernel Init 时写入（`WriteGmByPassDCache`） |
| coreID | 2 字节 | 先 C 核再 V 核 |
| 执行轮次 | 1 字节 | 已执行轮数，每轮 +1 |
| 执行位置 | 1 字节 | 枚举见下 |
| 通信阶段 | 1 字节 | 枚举见下 |
| 通信 Commit 次数 | 1 字节 | uint8_t，回绕 |
| 通信 Wait 次数 | 1 字节 | uint8_t，回绕 |
| 预留 | 至 512B | |

#### 执行位置枚举

枚举值 0~3（`op_state_dump_struct.h` 与各 kernel 源码实际定义）：

| 值 | 含义 |
|---:|------|
| 0 | `COMM_BEFORE` |
| 1 | `SCALE_COMM_BEFORE` |
| 2 | `COMP_CUBE_MATMUL_BEFORE` |
| 3 | 计算侧位置，随算子/通路而异：如 `COMP_VEC_PERMUTE_BEFORE`（A2A MX 量化）、`POS_COMP_VEC_REDUCE_BEFORE`（MMRS 量化） |

#### 通信阶段枚举

以**代码侧枚举名**为准（`RUNTIME_PHASE_MAP` 实现）：`COMM_INIT`(0) → `COMM_PREPARE`(1) → `COMM_COMMIT`(2) → `COMM_WAIT`(3) → `COMM_FINALIZE`(4)。
阶段枚举一律使用上述代码侧枚举名，不使用叙事性描述名。

判定时**优先使用解析报告中的 `commPhaseName` 字段**，同时保留**数值枚举与当前算子源码核对**（`RUNTIME_PHASE_MAP` 可能随版本存在命名差异，不得只做字符串匹配而跳过源码版本核对）。

### TilingData / DfxDumpInfo 关键布局

| 项 | 值 |
|----|-----|
| 开启 DFX 时 WorkspaceLayout 相对 DfxDumpInfo | offset 0 |
| Peermem 总大小（相对 DfxDumpInfo） | offset 208 |
| PeermemLayout（相对 DfxDumpInfo） | offset 216 |
| DfxDumpInfo 总大小 | 424 字节 |
| AGMMV2/A2AMM/MMRS 的 TilingData 前缀 | `Mc2InitTiling → Mc2CcTiling → DfxDumpInfo`（WorkspaceLayout 默认 offset 576） |
| AGMMV3/A2AMMV2 的 TilingData 前缀 | `DfxDumpInfo` 位于第一个成员（offset 0） |
| DFX 开关 | `DfxDumpInfo.MC2_DFX_ENABLE` |
