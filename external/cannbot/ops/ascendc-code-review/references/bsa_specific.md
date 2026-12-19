# BSA/GBSA 块稀疏注意力检视规则

```
<适用>
语言: 不限
侧别: All
默认启用: true

领域: true
触发: BlockSparseAttention,block_sparse_attention,blockSparseMask,sparseBlockIdx,sparseBlockCount,BSATiling,bsaContext,BlockSparseAttentionInfer
</适用>
```

## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| BSA-1 | 接口约束须在 Host 校验并与文档支持集一致 | 输入验证 | 高 | [适用: All] |
| BSA-2 | 块掩码网格与稀疏索引容量须与实际分块闭合 | 边界安全 | 高 | [适用: All] |
| BSA-3 | GBSA metadata 协议须与主算子定义两端一致 | 输入验证 | 高 | [适用: All] |
| BSA-4 | tilingKey 须由基数加偏移生成并与分派表一致 | Tiling设计 | 高 | [适用: Host] |
| BSA-5 | 分核与任务裁剪须覆盖空 batch、空 Q 块与尾块 | Tiling设计 | 高 | [适用: Host] |
| BSA-6 | 片上内存预算与生命周期须闭合 | 内存安全 | 高 | [适用: Kernel] |
| BSA-7 | 流水线与跨核同步须覆盖依赖、空块与提前返回 | 通信同步 | 高 | [适用: Kernel] |
| BSA-8 | 累加序、LSE 与量化 P 须与参考语义一致 | 数值安全 | 高 | [适用: Kernel] |
| BSA-9 | 块稀疏算子的高频低级错误须前置拦截 | 数值安全 | 中 | [适用: All] |

---

## BSA-1: 接口约束须在 Host 校验并与文档支持集一致

**严重级别**：高

### 问题描述

适用于 BSA（`attention/block_sparse_attention`、`experimental/attention/block_sparse_attention`）与 GBSA（`attention/generic_block_sparse_attention`）的 ACLNN 入参、infershape 和 op_host 校验变更。以算子 `docs/` 下 V 编号最大的接口文档为基准，双向核对三类偏差：文档开放但代码拒绝、文档未开放但代码放行、属性取值不支持但未校验。检查 layout 组合、dtype、D 轴、blockShape 倍数、attenMask/blockTable 空指针约束、actualSeqLengths 配对、head 数关系、maskType/blockSize/preTokens/nextTokens 固定值，以及 innerPrecise、softmaxLseFlag、quantMode/quantType 随 SoC 的组合收窄。本条不重复 BSA-4 的 tilingKey 分派与 BSA-9 的单点除 0/空指针。

### 错误示例

```text
❌ 文档规定 Ascend 950 上 FP8/MX 量化（quantMode=1/2/3/4/6/7）innerPrecise 仅支持 4，
   op_host 只校验 innerPrecise ∈ {0,1,4}；quantMode=1 + innerPrecise=0 通过校验进入 tiling。
❌ 文档写明 BSA V3 的 blockTable 仅支持 nullptr、maskType 仅支持 0，
   代码却按非空 blockTable 走分页分支，且 op_host 未拦截。
```

### 正确示例

```text
✅ 校验函数同时接收 SoC、quantMode/quantType 与属性值，按组合返回 ACLNN_ERR_PARAM_INVALID，
   错误信息写明当前平台允许的取值集合。
✅ 文档支持集与 host 接受集逐项对照；发现文档内部枚举口径不一致时，记录为待确认差异，
   以 op_host 实现与对应小节交叉确认，不直接判代码缺陷。
```

### 注意事项

1. 文档基准取 V 编号最大者（BSA 当前 V3）；V1/V2/V3 的约束不同，不能用 V3 约束套 V1/V2。
2. SoC 差异以文档产品标签为准：例如 BSA 的 blockShapeY 在 950 上为 16 的倍数、A2/A3 上为 128 的倍数；MX 量化时两维为 64 的倍数。
3. 文档写明支持但代码拒绝、或文档未开放但代码放行的，均属功能路由问题；只校验取值集合而未按模式收窄的，也归此类。

---

## BSA-2: 块掩码网格与稀疏索引容量须与实际分块闭合

**严重级别**：高

### 问题描述

适用于 BSA 的 `blockSparseMaskOptional` 形状与读取、GBSA 的 `sparseBlockIdx`/`sparseBlockCount` 容量、以及 qSeqlen/kvSeqlen 不被 blockShape 整除的尾块路径。核对 `ceilDiv(maxQS, blockShapeX)`、`ceilDiv(maxKVS, blockShapeY)` 网格维度、最后一块有效 token 数、索引上界与 `maxKvBlockCount` 的关系，以及 GBSA Union 的 `G = Σ ceilDiv(qEffectiveLen_i, 8)` 与索引容量。本条不检查 tilingKey 编码（见 BSA-4）和 metadata 跨算子协议（见 BSA-3）。

### 错误示例

```text
❌ 按固定 blockShapeY 读取最后一个 KV 块，未按 kvSeqLen 截断，
   读到 padding 或下一个 batch 的数据。
❌ sparseBlockCount 未校验 ≤ maxKvBlockCount 就直接作为下标上界访问 sparseBlockIdx。
❌ Union 场景按 ceilDiv(qStorageLen_i, 8) 分组，与文档要求的 qEffectiveLen 口径不一致。
```

### 正确示例

```text
✅ 尾块按 min(blockShapeY, kvSeqLen - blockStart) 截断，越界读有明确边界保护。
✅ 按文档校验索引维度容量（1..INT32_MAX 且不小于有效计数最大值）与
   maxKvBlockCount >= max(sparseBlockCount)，并在 kernel 侧用同一上界。
```

### 注意事项

1. q/kv 序列长度不要求被 blockShape 整除，实际分块数按向上取整计算；尾块不得按满块处理。
2. Union 的有效组须按 batch 顺序紧密排布，容量不足时应在 host 侧拒绝而不是截断。
3. 只校验 mask 维度数、未校验各维取值与内容时，不能证明路径闭合。

### 专属检视方法

**步骤1 — 列网格**：从 host 的 mask shape 计算与 kernel 的 mask 读取点分别记录 blockShapeX/Y、ceilDiv 结果和尾块长度。

**步骤2 — 代入非对齐**：取 kvSeqLen 不是 blockShapeY 整数倍的输入，展开首块、尾块和空块，确认读取区间落在有效 token 内。

**步骤3 — 核对容量**：对 GBSA 取稀疏计数最大值与索引最后一维容量，确认 host 校验与 kernel 上界一致；不一致判 FAIL/HIGH，容量依据缺失判 SUSPICIOUS/MED。

---

## BSA-3: GBSA metadata 协议须与主算子定义两端一致

**严重级别**：高

### 问题描述

适用于 GBSA 主算子与 `attention/generic_block_sparse_attention_metadata` 前置算子的联合变更。GBSA 必须先由 `aclnnGenericBlockSparseAttentionMetadata` 生成 metadata，主算子只消费；检查 AICPU 侧 `EncodeMetadata` 与 kernel 侧解码的字段布局、`METADATA_MAGIC`/`METADATA_VERSION`、已用长度、`totalQBlocks`、Union 分组数与稀疏容量定义是否成对同步，以及旧 producer 未写可选字段时的 worst-case 回退。本条不检查主算子自身的 tiling 分核（见 BSA-5）。

### 错误示例

```text
❌ 主算子新增 Union 分组策略，metadata 编码端未同步，两侧对 totalQBlocks 定义不一致，
   主机侧算出的块数与核内遍历错位，出现漏算或越界。
❌ metadata 版本号未升级但字段布局已变，旧 producer 的 reserved 字段被当作有效值读取。
```

### 正确示例

```text
✅ 两侧在同一提交内同步字段、版本与已用长度；magic/version 变更成对升级。
✅ 旧 producer 的可选字段为 0 时按 bounded worst-case plan 处理，kernel 不假设字段已填。
```

### 注意事项

1. metadata 是 `INT32[1024]` 共享协议，字段布局、下标与 used size 必须与 AICPU 编码侧保持同步。
2. GBSA 的稀疏下标约定为「升序有效前缀」；乱序或含无效尾项时几何计算会失真。
3. 只改主算子、未核对 metadata 算子的一侧，不能判定协议闭合。

---

## BSA-4: tilingKey 须由基数加偏移生成并与分派表一致

**严重级别**：高

### 问题描述

适用于 BSA/GBSA 的 `GenerateTilingKey`、`*_tilingkey.h` 宏与 kernel 分派表变更。tilingKey 是「基数 + 加性十进制偏移」，不是连续位段；核对每个维度的偏移量与实际生成代码一致，并与 kernel 的 `TILING_KEY_IS`/注册表一一对应。检查量化/Union/分页/LSE/Residual 偏移、架构基数、同一量级偏移的互斥性（如 Union 与 MXFP8 都是 `+2×10^9`）、INT8 硬编码基数与 FP8 512-tile 偏移。本条不检查 tiling 数值策略本身（见 BSA-5）。

### 错误示例

```text
❌ 按头文件注释的位段号解码：把 KV layout 当成 [11-13]，paged 当成 [8-10]。
   实际上 KV layout 是 +30/50/60×10^6（占用 10^7、10^6 两位），paged 是 +1×10^6，
   于是 9200000071001002 被误读成 NoCache，与真实 PA_BBND 分页结论相反。
❌ host 新增一个量化偏移，但 kernel 分派表没有对应宏，key 落到默认分支。
```

### 正确示例

```text
✅ 按「基数 + 加性偏移」解码：9200000071001002 = 920 基数 + PA_BBND(70×10^6)
   + paged(1×10^6) + Causal(10^3) + TND Q(2)。
✅ 新增维度同时改生成函数、*_tilingkey.h 宏与 kernel 分派表三处，并用实际 key 回代验证。
```

### 注意事项

1. BSA 基数 `9000000000000000`/`9050000000000000`/`9060000000000000`；GBSA arch22 基数 `9200000000000000`、arch35 基数 `9250000000000000`。
2. BSA 偏移：Q `+2/3/4`、mask `+3000`、softmax `+10^5`（innerPrecise=1）或 `+4×10^5`（=4）、paged `+10^6`、KV `+30/50/60×10^6`、LSE `+10^8`、转置 `+10^9`、量化后缀 `+10..+81`、FP8 512-tile `+10^14`、BF16 `+22220`。
3. GBSA 偏移：KV `+10/20/30/70/80×10^6`、paged `+1~2×10^6`、softmax `+10^5`、mask `+10^3×maskType`、Q `+2/3/4`、LSE `+10^8`、Residual `+10^9`、Union/MXFP8 `+2×10^9`、A8C4 `+10^12`、MXFP4 `+6×10^9`、BF16 `+22220`、FP8 输出 `+10/+20`。
4. GBSA 的 INT8 全量化走硬编码基数 `9200000071001032`（FP16 输出）/`9200000071001042`（BF16 输出），只再叠加 LSE；arch22 非 Union 时 `layoutInKey=false`，KV 只写 TND/PA_BBND、Q 固定 TND。

### 专属检视方法

**步骤1 — 取生成函数**：读 `BSATiling::GenerateTilingKey` 或 `GBSATiling::GenerateTilingKey`，逐行记录每个偏移的常量与触发条件。

**步骤2 — 对照宏**：在 `*_tilingkey.h`/`_tilingkey_register.h` 找到同语义宏，确认数值一致且分派表可达。

**步骤3 — 代入解码**：用真实 key 回代（首块、尾块、量化、Union、分页各取一个），展开为「基数 + 偏移」核对语义；解释不一致判 FAIL/HIGH。

---

## BSA-5: 分核与任务裁剪须覆盖空 batch、空 Q 块与尾块

**严重级别**：高

### 问题描述

适用于 BSA/GBSA 的 tiling 分核、任务映射与 kernel 入口裁剪变更。检查 Q 块到核的映射是否均衡、`blockDim` 推导、`totalTaskNum == 0` 的提前返回、尾核空转、空 Q 块与 GBSA Union 分组任务的处理，以及分页场景物理页到任务的换算。本条不检查片上内存容量（见 BSA-6）和同步协议（见 BSA-7）。

### 错误示例

```text
❌ 空 batch 时 totalTaskNum=0，kernel 仍按 blockDim 进入主循环并读取未初始化 tiling。
❌ 核数为 0 时直接 ceilDiv(totalTask, usedCoreNum)，出现除 0 或任务分配越界。
```

### 正确示例

```text
✅ 入口在 totalTaskNum==0 时整体提前返回；核数按 ceilDiv 推导且保证非 0。
✅ 用 batch=1、Q 块数=1、KV 块数小于核数、Union G=0 等极端输入逐一推演任务分配。
```

### 注意事项

1. 任务数为 0 的提前返回必须发生在流水线初始化与除零计算之前。
2. 尾核空转不代表错误，需确认其不消费未初始化数据、不破坏同步。
3. 分核不均衡需给出任务分配公式与极端输入下每核任务数，不能只看 `blockDim` 数值。

---

## BSA-6: 片上内存预算与生命周期须闭合

**严重级别**：高

### 问题描述

适用于 BSA/GBSA kernel 的 buffer 划分与生命周期变更。以 `op_kernel/attn_infra/arch/<算子前缀>_local_tensor_buffer.hpp` 与 `<算子前缀>_resource.hpp` 为入口，核对 L1（K/V tile、Q 复用）、L0A/L0B（Q/K 分形）、L0C（S/PV 累加）、UB（softmax、LSE、稀疏下标、mask）与 workspace 的容量、对齐和复用区间；检查单 Q 块 + KV 双缓冲是否超预算、尾块 padding 是否被后续计算读到、量化 scale 是否有独立槽位。本条不检查同步事件（见 BSA-7）。

### 错误示例

```text
❌ 为省 L1 让 Q 与 K/V 复用同一区间，但 Q 在下一个 sparse 块仍被读取，发生覆盖。
❌ 尾块按满块长度写入 UB，后续 reduce 读取到 padding 区，参与数值计算。
```

### 正确示例

```text
✅ 按生命周期画 buffer 区间表，尾块按实际长度裁剪，P/O 驻留与 UB 预算逐项核对。
```

### 注意事项

1. 踩踏结论必须给出两块 buffer 的地址区间与生命周期重叠证据，容量接近不构成证据。
2. 跨核 workspace 的切分要分别确认 AIC/AIV 的可见范围。
3. 量化模式下 scale 的中间结果需要独立空间，不能与 S/P 复用。

---

## BSA-7: 流水线与跨核同步须覆盖依赖、空块与提前返回

**严重级别**：高

### 问题描述

适用于 BSA/GBSA kernel 的流水编排、事件与跨核 flag 变更。核对 MTE2 搬入 L1 → Cube 读 L1/L0 → Vector 读 L0C → Cube 读 P → MTE3 写出的级间 event 配对、双缓冲轮转、AIC/AIV 跨核 flag（`FFTS_MAX_FLAG = 7`，8/9/10 为 barrier，`MAX_REVERSE_DEPTH = 16`）、`KERNEL_TYPE_MIX_AIC_1_1`/`1_2` 差异，以及空 sparse 块短路、`totalTaskNum == 0` 提前返回时的事件平衡。本条不检查累加数值语义（见 BSA-8）。

### 错误示例

```text
❌ 空 sparse 块直接 continue，已 Set 的 flag 没有对应 Wait 或释放，对端死等。
❌ arch92 入口在 totalTaskNum==0 时返回，但返回前已发出的跨核 barrier 未排空。
```

### 正确示例

```text
✅ 空块路径补偿事件或按分支成对 Set/Wait；提前返回前排空在途 flag。
✅ 新增同步点复用 flagId 前先核对占用表，reverse 深度不超过 MAX_REVERSE_DEPTH。
```

### 注意事项

1. 报告写明 flagId、方向、槽位与可达条件；框架自动插入的同步不算缺失。
2. 复用仍在途的 flagId、或嵌套等待超过 reverse 深度，都属真实风险。
3. 首块、尾块、空块、提前返回四类边界必须逐个核对事件归属。

### 专属检视方法

**步骤1 — 画依赖**：按 Q 块 × sparse KV 块列出每条数据通路的「生产者 → 载体 → 消费者 → 同步」。

**步骤2 — 查边界**：对首块、尾块、空块、提前返回分别确认 Set/Wait 成对且顺序正确。

**步骤3 — 查跨核**：核对 flagId 分配表、barrier 常量与 reverse 深度；给出具体 flag 与路径，无法闭合判 SUSPICIOUS/MED。

---

## BSA-8: 累加序、LSE 与量化 P 须与参考语义一致

**严重级别**：高

### 问题描述

适用于 BSA/GBSA kernel 的 online softmax、rescale、LSE 输出与量化 P 路径变更。检查 sparse 块遍历顺序（升序有效前缀）、每块 max/sum 更新与 O rescale、跨块累加是否漏 rescale、LSE 计算时机与输出布局、量化 P 的 scale 计算位置与 `dstTypeMax` 使用，以及无有效 KV 块时输出语义（如 BSA quantMode=6/7 要求保留调用前内容）。本条不检查 buffer 容量（见 BSA-6）。

### 错误示例

```text
❌ 为并行把 KV 块分组求和后只做一次 rescale，漏掉块间 max 更新，数值偏差随块数增大。
❌ 量化 P 的 scale 在 rescale 之前计算，导致下一块沿用上一块的量化基准。
```

### 正确示例

```text
✅ 保持 online softmax 逐块 max/rescale 语义；确需重排时给出数值等价证明与对照结果。
✅ LSE 在最终 rescale 后计算并按约定布局写出；空 KV 块按文档语义处理输出。
```

### 注意事项

1. 遍历顺序改变但数值等价的重排不算错误，需在报告中说明对照依据。
2. 累加序问题必须给出「顺序差异 + 数值影响 + 参考实现」三项证据。
3. 量化模式的公式以接口文档为准（OCP/CX 的 scale 公式不同），不要套用非量化路径。

---

## BSA-9: 块稀疏算子的高频低级错误须前置拦截

**严重级别**：中

### 问题描述

适用于 BSA/GBSA 的 host 校验与 kernel 边界计算。检查 blockShape 作为除数前的非 0 校验、`numKeyValueHeads=0` 时的 `N1 % N2`、`blockSize=0` 的分页除法、核数/任务数为 0 的 `ceilDiv`、必选输入（`blockSparseMask`、`sparseBlockIdx`、`sparseBlockCount`、metadata）与 TND 长度数组的判空、shape 累乘与索引容量乘法的 int32 溢出，以及 `ceilDiv` 的 `(a + b - 1)` 先溢出。本条只覆盖单点数值安全，不覆盖功能路由（BSA-1）与容量闭合（BSA-2）。

### 错误示例

```text
❌ ceilDiv(maxKVS, blockShapeY) 在 blockShapeY=0 时除 0；TND 布局下 actualSeqLengths 为空仍直接 GetData。
❌ 用未校验的 sparseBlockCount 索引 sparseBlockIdx；shape 累乘用 int32 在超大 shape 下翻转。
```

### 正确示例

```text
✅ 入口统一校验并钳制除数、分母和必选输入；容量运算升位到 uint64 并做上界检查。
```

### 注意事项

1. 归类边界：直接造成越界、除 0、空指针或整数溢出的归低级错误；仅在支持集合或开关层面与文档不一致的归功能路由。
2. 工具告警要逐条判定真伪，模板/宏展开导致的误报需给出排除理由。
3. 报告必须带 `【代码行：a~b】` 与具体问题类型，便于复核。
