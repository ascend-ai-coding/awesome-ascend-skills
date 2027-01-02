# 小 shape 通用优化模式：Prologue 削减、分核与数据通路选型

> 适用架构：arch35（A5 / DAV_3510）；SIMD+SIMT / Reg VF 内容为 arch35 独占。
> 目标读者：任何"单 case 小/中等、固定开销或访存效率主导"的算子——elementwise、reshape/permute/transpose、小轴 reduce、小规模 gather/scatter、shape 变换等。
> 本文只讲**可跨算子复用的模式**；转置类算子的完整落地见 [转置类算子小 shape 三档模板](../../../conversion/transpose_small_shape_tiers.md)。

## 何时读本文

- 已按 [小 shape 时延优化指南](index.md) 判定为固定开销 / 访存效率主导，需要在"GM 直读 / UB 中转 / SIMD+SIMT 混合"之间选型。
- 想把一套已验证的提速模式迁移到另一个算子，而不是只针对某个算子调参。
- 需要一套"**先分 Prologue 层 / 数据通路层，再逐项做单变量对照实验（A/B）**"的归因框架。

不适用：大 shape 计算/带宽主路径（先做 roofline 与常规 tiling）、Cube/MatMul 主路径、精度或功能未通过的算子。

## 目录

- [0. 两层优化维度：Prologue 与数据通路](#0-两层优化维度prologue-与数据通路)
- [1. Prologue 层：削减固定开销](#1-prologue-层削减固定开销)
- [2. 数据通路层：分核——块大小优先，再取最多核](#2-数据通路层分核块大小优先再取最多核)
- [3. 数据通路层：连续 vs 跨步](#3-数据通路层连续-vs-跨步)
- [4. 数据通路层：SIMD+SIMT 混合（搬运算 + VF 重排）](#4-数据通路层simdsimt-混合搬运算--vf-重排)
- [5. 数据通路层：阈值分层、fast path 与门控](#5-数据通路层阈值分层fast-path-与门控)
- [6. 迁移清单、反模式与验证](#6-迁移清单反模式与验证)

---

## 0. 两层优化维度：Prologue 与数据通路

小 shape 的优化常被笼统叫作"头开销优化"，但**归因必须分开**，否则会误导后续决策：

- **Prologue 层（固定开销）**：数据流动前的成本，包括 Tiling 搬入/解析、`TPipe`/`TQue` 建立、kernel 侧冗余 scalar 计算。数据量越小占比越高。
- **数据通路层（并行与访存）**：分核策略、访存连续性、SIMD/SIMT 协同、双缓冲流水。数据量越大越主导。

两者收益来源不同、回滚粒度不同。**做单变量对照实验（A/B）时，一次只动一层里的一根杆**，否则无法判断收益来自哪里。

---

## 1. Prologue 层：削减固定开销

| 模式 | 改造前 | 改造后 | 适用 |
|---|---|---|---|
| 紧凑 Tiling header | 多模板共用一个很大的公共结构（几百字节~1KB） | 各路径私有紧凑结构，只保留 kernel 必需字段，按 8B→4B→2B→1B 排布 | 全部 |
| Tiling 指针直读 | 整块值拷贝到栈 | 小 header 用 GM 指针直读（如 `GET_TILING_DATA_PTR_WITH_STRUCT`），按需标量取字段 | 全部 |
| 核数用 `GetBlockNum()` | `realCoreNum` 写进 TilingData | 不下发，kernel 用 `GetBlockNum()` | 全部 |
| 静态 tensor 编程 | `TPipe` + `TQue/TQueBind` + `EnQue/DeQue` | 静态 `LocalTensor` + 按 stage 选 `Mutex::Lock/Unlock` | 含 SIMD/UB 的路径 |
| 减少冗余 scalar | 64 位运算、逐维硬件除法 | 32 位中间量；非必要不做除法（末维免除）；魔术数乘法+位移 | SIMT/标量路径 |

### 1.1 为什么"紧凑 Tiling + 指针直读"能省

小 shape 下每个核都要先读一遍 Tiling。公共结构里往往有大量本路径不消费的字段（给别的策略用的扩展 shape、UB 中间 shape 等）。裁掉后：搬运字节、栈拷贝、解析字段数都下降；小 header 用指针直读可避免整体栈拷贝。header 尽量压到一个 cache line 内，但**不要默认做"多核分组复制"**——小 tiling 下复制+分组寻址的开销常大于同址争用收益（见 [index.md](index.md) 的 L6，实测可能负收益）。

### 1.2 减少冗余 scalar 计算（SIMT / 标量路径）

- 中间量统一 `int32/uint32`（小 shape 不会溢出 32 位）；
- 线性索引做**混合基分解**时，**末维天然是余数，不必再除**；
- 非末维除法用预算好的魔术数乘法+位移（如 `GetUintDivMagicAndShift` / fast-division）替代硬件除法；
- 把能在 host 预算的量（magic/shift、stride、outputSize 等）移到 host，kernel 只做必要的乘法/加法。

这类改动通常是"结构性几 %"，但对小 shape 的 prologue 占比很敏感，值得先做。

### 1.3 静态 tensor 编程与 DCACHE（仅含 SIMD/UB 的路径）

若路径同时有 MTE(搬运) 与 VF(计算)，可用静态 `LocalTensor` 手动切分 UB，用按 stage 选择的 `MutexID` 做双缓冲同步，取代 `TPipe` + `TQue` 的建队/入队开销。

> ⚠️ 为 SIMD+SIMT 混合预留 DCACHE（如 `SetLocalMemorySize(ubSize-32KB)`）是**混合编程的必选项**，不是性能优化点；可用 UB = `ubSize - DCACHE`，再在各缓冲间分配。

---

## 2. 数据通路层：分核——块大小优先，再取最多核

小 shape 分核要平衡：**多开核**（并行度高）与**块足够大**（单核有足够工作量摊薄 prologue、访存规整）。通用做法是"先满核均分 → 再按对齐下界放大块 → 最后反推核数"：

```cpp
alignElements = ALIGN_BYTES / eleLen;             // 块大小下界（按目标硬件标定，如 1024B）
rawBlk        = CeilDiv(total, coreNum);          // ① 以"开满 coreNum 核"为起点
blkFactor     = CeilAlign(rawBlk, alignElements); // ② 块向上对齐（硬下界）
realCoreNum   = CeilDiv(total, blkFactor);        // ③ 块变大后，反推"刚好覆盖"的核数
blkTail       = total % blkFactor;                // ④ 余数；0 = 能整除，无尾块
if (blkTail == 0) blkTail = blkFactor;            // 末核按整块处理，避免 0 元素核
// blockDim = realCoreNum；第 i 核：start = i*blkFactor，len = Min(blkFactor, total-start)
```

**原理**：

- ① 先把总元素按 `coreNum` 均分，代表"尽量开满核"；
- ② 对齐只会把块**变大**，把"每核至少 `ALIGN_BYTES`"钉成硬下界——**块大小优先**；
- ③ 每个对齐块分配一个核，末核处理余数；余数为 0 时所有核均为整块，不产生 0 元素核。

**不变式**：`realCoreNum × blkFactor ≥ total`；`realCoreNum ≤ coreNum`；每个主核块 `= blkFactor ≥ ALIGN_BYTES`。

**退化分支**：`total < alignElements`（凑不满一个下界块）或 `total < coreNum`（元素不够每核 1 个）→ 单核承载全部。

**对齐粒度的选择**：

- 太小（如一个最小访存块）→ 单核工作量太小，prologue 占比高、负载波动大；
- 太大 → 块被放大后核数下降，并行度不足；
- 常用量级为 cache line / 有效发送粒度的整数倍（例如 1KB 级）；**按目标硬件与单核 prologue 成本标定，不要跨代照抄常数**。
- 关键不是某个具体字节数，而是"**块大小下界优先，再在该块大小下取最多核**"的顺序。

> 反例提醒：分核公式若只做 `CeilDiv(total, coreNum)` 而不设块下界，极小 shape 会出现"每核几个元素、核数很多但都很快卡在 prologue"的情况；若只追求大块又会牺牲并行。用上面的顺序可同时兼顾。

### 2.1 超核数（realCoreNum > coreNum）与安全实现

上面的配方用 `CeilDiv(total, coreNum)` 求 `rawBlk`，天然保证 `realCoreNum ≤ coreNum`。但若把"均分"实现成**向下取整** `b = total / coreNum`（floor），再 `CeilAlign`、再 `CeilDiv` 反推核数，就可能算出 `realCoreNum > coreNum`：

- **根因**：`total = C·b + r`（`0 ≤ r < C`）。当 `b` 恰好是 `ALIGN_BYTES/eleLen` 的整数倍时 `blk = b`，于是 `realCoreNum = CeilDiv(C·b + r, b) = C + CeilDiv(r, b)`。`b ≥ C` 时最多 `C+1`；`b < C` 时可达 `C + ceil((C-1)/b)`（参数扫描曾出现 `C=108, b=32` 超 `+4`）。
- **后果**：`blockDim > 物理核数`，多出的 block 进第二波，重做一遍 prologue 却只处理少量尾元素。
- **不能只做 `realCoreNum = min(realCoreNum, coreNum)`**：覆盖范围是 `(R-1)·blk + tail`；强行令 `R=C` 且 `tail = total % blk` 会少覆盖一段（例如 `T=1800, C=56, blk=32, tail=8` → `55·32+8=1768 < 1800`），直接丢元素。

两种安全改法：

1. **保守向上对齐**（推荐，即上面的配方）：`b = CeilDiv(total, coreNum)` → `blk = CeilAlign(b, align)` → `R = CeilDiv(total, blk)`。可证 `R ≤ C`：`blk ≥ T/C ⇒ T/blk ≤ C ⇒ ceil(T/blk) ≤ C`。代价是块被放大后核数可能不满。
2. **尾块吸收**（需要满核时）：保持 `R = C`，令 `tail = total - (C-1)·blk`，**允许 `tail > blk`**；kernel 末核从 `(C-1)·blk` 起处理 `tail` 个元素即可，覆盖 `(C-1)·blk + tail = total`，不产生第二波。

---

## 3. 数据通路层：连续 vs 跨步

### 3.1 判据：按遍历顺序访问时地址是否连续

- **连续**：线程/块沿最内维推进时 GM 地址连续 → 直接向量化或 `DataCopy` 即可。
- **跨步（strided / 非合并）**：沿遍历顺序推进时，地址以固定步长跳（例如按输出序访问、而数据在输入里按另一维排布）。当步长较大时，一个 warp 的 lane 会落到多个分散 sector，逐元素按地址取数，带宽利用率低。

> 术语：这类访问叫**跨步/非合并/逐元素读取**，不要叫"随机"（地址是规则可预测的），也不要与硬件的 `DataCopyGather` 指令混为一谈。

### 3.2 跨步时：把连续的一侧"分段搬入 + 就地重排 + 连续搬出"

当读/写有一侧必然跨步时，常见有效模式是：

```
GM --(MTE2 连续块搬入)--> UB --(VF/向量重排)--> UB --(MTE3 连续块搬出)--> GM
```

- 用**连续的一侧**（通常是天然行主序的那一侧）做分段 `DataCopyPad` 搬入/搬出，保证 GM 两侧都是连续大块；
- 把跨步/置换只留在 UB 内部（UB 访存代价远小于 GM 跨步）；
- 用 **double buffer + 按 stage 的 Mutex** 让搬运与计算重叠，隐藏启动/搬运延迟。

### 3.3 行间距与 bank

- 在搬入/搬出的行缓冲上，行间距常需 `+pad`（如 32B 或一个 UB block）。目的是**打破行间距为 2 的幂**，让相邻行 bank 起始错开，降低 UB bank 多路冲突；同时满足 32B 对齐便于 `dstStride/srcStride` 换算。
- 分块粒度优先选"让重排后的一侧天然对齐"的尺寸（见转置案例中"stripe 高度 = 128B"的做法）。

### 3.4 何时不中转

数据量极小、跨步代价可接受时，直接 GM 读写的 prologue 更低，反而更快。用 [index.md](index.md) 的 floor/roofline 与单变量 A/B 决定，不要默认"一律 UB 中转"。

---

## 4. 数据通路层：SIMD+SIMT 混合（搬运算 + VF 重排）

- **适用**：数据通路需要"连续搬运 + 带索引/重排的计算"。纯连续流量优先纯 SIMD/MTE；纯不规则计算才用纯 SIMT；混合场景用"MTE 搬 + VF 算"。
- **线程组织**：用多维 `threadIdx`（如 `dim3(x, y, z)`）把 tile 内坐标直接映射到线程，避免 VF 内做除法/分支；用 `if constexpr`/模板在外层分发，消除 VF 内由 dtype/mode 决定的运行期分支。
- **每线程工作量**：让相邻线程访问连续地址（合并），让单线程一次处理一个 AU（如 4 个连续元素）做向量化读写；对不支持向量存的位宽（如 8B 某些编译器路径）退回多次标量写。
- **双缓冲与同步**：`x0/x1/y0/y1` + 按 stage 的 `MutexID`；预取下一块与当前计算/搬出重叠。
- **DCACHE**：混合编程必须按平台预留（见 1.3），不作为性能杆归因。

---

## 5. 数据通路层：阈值分层、fast path 与门控

- 先按"**prologue 成本 vs 带宽效率**"的交叉点分层：极小 → 少做事（直读/少中转）；中等 → 把访存做整齐（UB 中转/向量化）；大 → 常规带宽/计算路径。
- 新路径用**独立 tiling key** 命中，并加 `CanUse<...>()` 式门控，只对满足条件的 shape/dtype/属性启用；其余自动回退原路径。
- 门控条件要机器可判（rank、元素位宽、索引 dtype、总量 ≤ uint32、布局约束等）。
- **不要改动原路径来"顺手优化"**：先隔离 fast path，任何一根杆不达标可单独回滚。

---

## 6. 迁移清单、反模式与验证

### 6.1 迁移到新算子的清单

1. 用 floor/roofline 判断是 prologue 主导还是访存主导。
2. prologue 主导 → 先做 Prologue 层（紧凑 tiling、`GetBlockNum`、scalar 降级、去 TPipe）。
3. 访存主导 → 判断按遍历顺序是否跨步；跨步则评估"连续侧搬入 + UB 重排 + 连续搬出"。
4. 分核按"块大小下界优先、再取最多核"，退化条件写清。
5. 含 SIMD 才用静态 tensor + Mutex；纯 SIMT 直读不要引 TPipe/TQue。
6. 每加一根杆做单变量 A/B（总体 + 分档 + 最差单例）。

### 6.2 反模式

| 反模式 | 风险 | 结论 |
|---|---|---|
| 把 Prologue 层与数据通路层混称"头开销优化" | 归因错误、回滚困难 | 分开归因、分开做对照实验 |
| 小 shape 强行 UB 中转 | 中转/同步开销 > 收益 | 先测 floor/roofline |
| 纯 SIMT 直读也搭 TPipe/TQue | 无谓固定开销 | 纯 SIMT 不需要 |
| 把跨步访问说成"随机 gather" | 与 `DataCopyGather` 指令混淆 | 用"跨步/非合并/逐元素读取" |
| 把 DCACHE 预留当性能点 | 它是混合编程必选项 | 不做性能归因 |
| 只看平均不看最差单例 | 平均变好、个别严重退化 | 保留判据含最差单例 |

### 6.3 验证

按 [index.md](index.md) 的 S0–S4：冻结用例 → 空核 floor + 逐档 roofline → 独立 fast path + 门控 → 单变量 A/B → 收敛。保留判据：总体更快 **且** 最差单例 ≥0.9x。

---

## 交叉引用

- 转置类算子的完整落地（10001/10011/10012 三档、stripe×chunk、4×4 SIMT）：[transpose_small_shape_tiers.md](../../../conversion/transpose_small_shape_tiers.md)。
- 通用骨架代码：[code-patterns.md](code-patterns.md)。
- 小 shape 方法论与测量协议：[index.md](index.md)。
