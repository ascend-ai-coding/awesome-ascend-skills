# Kirin 端侧 Matmul Tiling 设计

> **适用算子**：MatMul / MatMulBias（单组矩阵乘）。BatchMatMul 涉及 batch 维度处理，暂不在本文范围。
> **适用平台**：Kirin9030（`DAV_3113`）/ KirinX90（`DAV_3003`）单核平台。
> **不适用**：Atlas A2 / A3（`DAV_2201`）见 [ascendc-api-matmul-tiling.md](ascendc-api-matmul-tiling.md)；Ascend 950（`DAV_3510`）见 `ascendc-blaze-best-practice`。
> **开发路径**：Ascend C 基础 API（直接编排 Cube 指令）。Host tiling 只传基础描述，不套用服务器侧的 Matmul 高阶 API 与其自动 tiling 入口。
> **文档结构**：面向 Kirin9030 / KirinX90（单核）平台。
> **硬件参数**：所有 Buffer 容量、核数、Cube 阵列尺寸运行时获取，禁止硬编码；参数真源见 npu-arch 的硬件参数文档。
> **前提说明**："端侧""无 L2 Cache"等平台结论需结合目标 SoC 规格确认；本文不固化具体容量。

| 平台 | NpuArch | 章节 |
|---|---|---|
| Kirin9030 | `DAV_3113` | 第 1 章（单核） |
| KirinX90 | `DAV_3003` | 第 1 章（单核） |

---

## 1. Kirin9030（`DAV_3113`）/ KirinX90（`DAV_3003`）——单核

本章适用 1 核平台：无核间切分层，核内即整矩阵。

本章定位：以 Kirin 单核基础 API 差异为主（单核语义、无 L2 的 L1 优先策略）；L0 BaseBlock 与尾块仅保留单核所需内容，通用规则参见 A2/A3 文档。

### 1.1 单核 Tiling 架构

**单核语义**：

- 单核处理整矩阵 M/N/K，不再做核内单核切分；M/N 未对齐时按 §1.5 处理
- Host 只传 M/N/K/dtype 等基础描述，不产生多核切分
- 启动核数恒为 1

A2/A3 多核方案的 **L2 级**与**核间 Block 级**在单核下不存在；本文仍按 **L1 驻留层、L0 BaseBlock 层、K 累加层** 三个正交维度组织（见 §1.2）。

**数据流**：

1. GM 中 A[M,K] × B[K,N] → C[M,N]
2. GM → L1（A1/B1）；分块侧开 L1 双缓冲（depth=2）隐藏 GM 延迟
3. **BaseBlock 级**（Cube 一次发射）：baseM × baseN × baseK
   - mBaseCnt = ceil(M / baseM)
   - nBaseCnt = ceil(N / baseN)
   - kBaseCnt = ceil(K / baseK)
   - 由 kernel 按 mBaseCnt/nBaseCnt/kBaseCnt 显式循环串行遍历
4. MTE2: GM → L1(A1/B1)；MTE1: L1(A1/B1) → L0A/L0B（深度按 §1.3.2 选择）
5. Cube: L0A × L0B → L0C 累加（K 方向 baseK 片段循环累加）
6. FixPipe: L0C → GM（写回使能必开，需配置输出格式转换与量化方式）

### 1.2 切分模型：三个正交层次

Matmul Tiling 由三个**正交**（相互独立）的切分层级组成：**L1 驻留层、L0 BaseBlock 层、K 累加层**。每层有独立的切分维度、参数和约束，可独立调整。

**层次总览**

| 层次 | 切分维度 | 核心参数 | 容量约束 | 决定什么 |
|---|---|---|---|---|
| **① L1 驻留层** | A/B 在 L1 中的驻留量 | A/B 驻留方式（整驻/分块）、M/N/K 方向步进 | L1 容量 | 数据复用模式与 GM 搬运量 |
| **② L0 BaseBlock 层** | Cube 一次发射的 BaseBlock（baseM×baseN） | baseM, baseN, dA, dB, dC | L0A/L0B/L0C 容量、Cube 阵列 M×N×K | Cube 吞吐与 FixPipe 写回粒度 |
| **③ K 累加层** | K 方向切分与累加策略 | baseK, M/N/K 循环顺序, 累加标志, 部分和累加 | K 维度、L0C 累加容量 | K 遍历方式、部分和累加 |

### 1.3 L0 BaseBlock 设计

本章的 L0 切分层以 **BaseBlock（`baseM×baseN×baseK`）** 为单位；BaseBlock 由若干硬件分形（fractal，如 int8 的 16×32）组成，不要与 fractal 混用。

BaseBlock 决定"一次 MMAD 的粒度"。目标是在 L0A/L0B/L0C 容量约束下，让 BaseBlock 尽量大。BaseBlock 越大，MTE1 装载次数和 MMAD 次数越少，L0C 写出次数也越少。

#### 1.3.1 L0 容量约束

符号：`dSizeA`/`dSizeB` = A/B 输入元素字节数（int8=1、fp16=2、bf16=2；A、B 可为不同 dtype）；`dSizeC` = 累加结果字节数（int32/fp32=4）；`dA`/`dB`/`dC` = 各 L0 buffer 的队列深度（1=单缓冲，2=双缓冲）。

- **L0A 约束**：`dA × baseM × baseK × dSizeA ≤ L0A 容量`
- **L0B 约束**：`dB × baseK × baseN × dSizeB ≤ L0B 容量`
- **L0C 约束**：`dC × baseM × baseN × dSizeC ≤ L0C 容量`

**求解顺序**：先由 L0C 定 `baseM×baseN` 的上界（通常最紧）→ 再由 L0A/L0B 定 `baseK` 与 M/N 组合 → 最后校验利用率；满配（100%）须以精确申请实测通过，失败按 `baseK → 队列深度 → baseN/baseM` 回退并记录。

> `baseM/baseN/baseK` 由本节 L0 约束先行求解，后续 §1.4 直接使用。

#### 1.3.2 L0 缓冲方案

应在容量允许时尽量提高 L0A/L0B/L0C 的利用率。满配须以精确申请实测通过，失败按 `baseK → 队列深度 → baseN/baseM` 回退并记录；具体取值与依据写入方案设计的选型记录。

**L0A/L0B**

L0A/L0B 是 Cube 的左右操作数缓冲，分块侧默认双缓冲（队列深度 2），用于把 MTE1 装载与 MMAD 重叠：

- `baseK` 的上界由双缓冲下的 L0A/L0B 容量共同决定；容量不足以容纳双缓冲时，优先降 `baseK`，其次降队列深度或 `baseM/baseN`。

**L0C**

L0C 存储 Cube 累加结果，由 FixPipe 读出写回 GM。默认单缓冲（队列深度 1）。双缓冲的核心收益是**重叠 Cube 计算与 FixPipe 写回**：

| 模式 | dC | 行为 | 每块可用 L0C | 收益 / 代价 |
|---|---|---|---|---|
| **单缓冲** | 1（默认） | Cube 写 → FixPipe 读，串行 | 全部 L0C | baseM×baseN 可用满；Cube 与 FixPipe 不重叠 |
| **双缓冲** | 2 | Cube 写 buffer A 时 FixPipe 读 buffer B | L0C / 2 | 重叠计算与写回；baseM×baseN 上界减半 |

**关键约束**：双缓冲使每块仅 L0C/2，对 baseM×baseN 上界压力显著。默认 dC = 1，仅在候选 baseM×baseN 足够小且重叠收益显著时才升级为 2。

### 1.4 L1 排布策略

#### 1.4.1 候选方案与占用

记 `aSize = M·K·dSizeA`、`bSize = K·N·dSizeB`、`mCnt = ceil(M/baseM)`、`nCnt = ceil(N/baseN)`；有效块尺寸 `bM=min(baseM,M)`、`bN=min(baseN,N)`、`bK=min(baseK,K)`。单核下 `每核M=M`、`每核N=N`。

| 方案 | A 放法 | B 放法 | K | 占用式 | 搬运字节 |
|---|---|---|---|---|---|
| **Both Full** | A 整矩阵驻 L1 | B 整矩阵驻 L1 | 不分片 | `每核M·K·dSizeA + K·每核N·dSizeB ≤ L1` | `aSize + bSize` |
| **A 全驻** | A 整载 L1（每核M×K） | B 按 K 片流入 | 分片 | `每核M·K·dSizeA + 2·bK·bN·dSizeB ≤ L1` | `aSize + bSize` |
| **B 全驻** | A 按 K 片流入 | B 整载 L1 | 分片 | `2·bM·bK·dSizeA + K·每核N·dSizeB ≤ L1` | `aSize + bSize` |
| **切 K** | A 按 baseK 片装载，M 不分块 | B 按 baseK 片装载，N 不分块 | 分片 | `2·每核M·baseK·dSizeA + 2·baseK·每核N·dSizeB ≤ L1` | `aSize + bSize` |
| **A K-Full** | A 的 K 轴整驻，M 按 baseM 分块 | B 按 baseK 分片 | A 覆盖整 K | `bM·K·dSizeA + 2·bK·bN·dSizeB ≤ L1` | `aSize + mCnt·bSize` |
| **B K-Full** | A 按 baseK 分片，M 分块 | B 的 K 轴整驻，N 按 baseN 分块 | B 覆盖整 K | `2·bM·bK·dSizeA + K·bN·dSizeB ≤ L1` | `bSize + nCnt·aSize` |
| **M/N/K 全切** | A 按 baseM/baseK 分块 | B 按 baseN/baseK 分块 | 分片 | `2·bM·bK·dSizeA + 2·bK·bN·dSizeB ≤ L1` | `nCnt·aSize + mCnt·bSize` |

> 占用式中的 `2×` 表示分块侧双缓冲；整驻侧按 `1×`。M/N/K 全切且两 K-Full 均不满足时走本行（兜底）。容量的具体取值与求解顺序见 §1.3.1。

**方案对 Tiling 参数的影响**

| 方案 | M/N 步进 | K 步进 | 收益 |
|---|---|---|---|
| Both Full | 覆盖整 M/N | 覆盖整 K | A、B 全复用，GM 搬运最少 |
| A K-Full | M 按 baseM 分块 | A 覆盖整 K；B 按 baseK 分块 | A 的 K 轴复用，B 按 K 流水 |
| B K-Full | N 按 baseN 分块 | A 按 baseK 分块；B 覆盖整 K | B 的 K 轴复用，A 按 K 流水 |
| Neither Full（M/N/K 全切） | M/N 分块 | K 分块 | A、B 双缓冲掩盖 GM 延迟 |

> **K 轴整驻侧可以避免重复读取**：A K-Full 的 A 总量为 `M·K·dSizeA`，不再随 `nCnt` 重复；B K-Full 的 B 总量为 `N·K·dSizeB`，不再随 `mCnt` 重复。另一侧仍按分块重复读取。
> 以上按有效元素 M/N 计算。双缓冲只影响重叠，不改变总 GM 读量。

#### 1.4.2 选取算法

**目标**：在满足 L1 容量的方案中，选择 **GM 读量最小** 者。K-Full 之间按"重读代价"（重读次数 × 矩阵大小）择优，而非固定的 A 优先。

**输入**：M, N, K, dSizeA, dSizeB, L1 容量；`baseM/baseN/baseK` 已由 §1.3.1 的 L0 约束求解。

```text
# 派生量
mCnt = ceil(M/baseM);  nCnt = ceil(N/baseN)
aSize = M·K·dSizeA;    bSize = K·N·dSizeB
bM = min(baseM,M);  bN = min(baseN,N);  bK = min(baseK,K)

# 各方案 L1 占用（可行性预算）
needBoth = aSize + bSize
needA    = bM·K·dSizeA + 2·bK·bN·dSizeB
needB    = 2·bM·bK·dSizeA + K·bN·dSizeB
needN    = 2·bM·bK·dSizeA + 2·bK·bN·dSizeB
needK    = 2·M·baseK·dSizeA + 2·baseK·N·dSizeB      # 切 K：M/N 不分块；单核下 M/N 即每核M/每核N；mCnt=nCnt=1 时与 Neither 同值，任选

# 各方案 GM 读量
gmBoth = aSize + bSize
gmA    = aSize + mCnt·bSize        # A 整驻，重读 B
gmB    = bSize + nCnt·aSize        # B 整驻，重读 A
gmN    = nCnt·aSize + mCnt·bSize

# 可行性过滤 + 取最小 GM 读量
cands = []
if needBoth ≤ L1: cands += (Both,    gmBoth)
if needA    ≤ L1: cands += (A_KF,    gmA)
if needB    ≤ L1: cands += (B_KF,    gmB)
if needN    ≤ L1: cands += (Neither, gmN)
if needK    ≤ L1: cands += (CutK,    gmBoth)

if cands 为空:
    → 报错 / 回退降 baseK、队列深度后重解        # 不再静默返回不可行方案
return argmin(cands, by (GM 读量, L1 占用))    # 同 GM 读量时取 L1 占用更小者，不按枚举顺序
```

> **K-Full 择优等价式**：Both Full 不可行、但 A/B K-Full 都可行时，选 A K-Full 当且仅当 `(mCnt−1)·bSize ≤ (nCnt−1)·aSize`——即让冗余（重读代价）更小的那一侧去重读。`aSize>bSize` 仅在 `mCnt≈nCnt` 时近似成立。
> **搬运量下界**：`aSize+bSize` 是搬运量下界；Both Full、A 全驻、B 全驻、切 K 都达到该下界。达到下界时按 L1 占用取舍：两者能同时整驻才选 Both Full，否则选占用更小的全驻或切 K。
> **表项与算法项的对应**：表中 A 全驻 / B 全驻 分别是 A K-Full 在 `mCnt=1`、B K-Full 在 `nCnt=1` 的情形，算法里由同一项覆盖，不单列；平局取 L1 占用更小者，是为 bias、量化参数和更深的流水留余量。
> **兜底须校验**：Neither Full 也必须通过 `needN ≤ L1` 才可用；全部不可行时报错或回退降 `baseK`、队列深度。

### 1.5 尾块处理原理

#### 1.5.1 尾块计算

当 M、N、K 不被 baseM、baseN、baseK 整除时，最后一个 BaseBlock 实际尺寸小于 base：

- `mBaseTail = M − (mBaseCnt − 1) × baseM`，`mBaseCnt = ceil(M / baseM)`
- `nBaseTail = N − (nBaseCnt − 1) × baseN`，`nBaseCnt = ceil(N / baseN)`
- `kBaseTail = K − (kBaseCnt − 1) × baseK`，`kBaseCnt = ceil(K / baseK)`

#### 1.5.2 尾块处理策略

基础 API 下 M/N/K 循环与尾块均由 kernel 显式处理：

| 场景 | 做法 |
|---|---|
| **M/N 尾块** | 循环边界用 `ceil` 计算，最后一块实际长度取 `min(baseM, M − m × baseM)` / `min(baseN, N − n × baseN)` |
| **K 尾块** | 最后一片实际长度取 `min(baseK, K − k × baseK)`，仅装载该长度参与 MMAD 累加 |
| **NZ 格式** | 搬运和地址计算使用对齐到 `c0Size` 后的原始维度，尾块由硬件 padding |

> 尾块无需对齐到 baseM/baseN：Cube 硬件对不足 fractal 的部分自动 padding。NZ 格式必须传入对齐后的原始维度，否则地址计算错误。
> 循环次数与尾块长度由 kernel 从 `M/N/K` 和 `baseM/baseN/baseK` 直接推导（§1.5.1），不作为 Host 配置项，避免冗余传参。
