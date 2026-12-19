# 转置类算子小 shape 三档模板优化（10001 / 10011 / 10012）

> 适用架构：arch35（A5 / DAV_3510）；SIMD+SIMT / Reg VF 内容为 arch35 独占。
> 适用算子族：Transpose / Permute / 任意"形状置换"类（2~8D，单 case 几微秒到数 MB）。
> 通用手段（prologue 削减、分核、数据通路选型、SIMD+SIMT 混合）见 [小 shape 通用优化模式](../common/arch35/small_shape/optimization_patterns.md)；本文只讲**转置类专属**的落地。
> 证据来源：`ops-math` `conversion/transpose` 的 `perf: transpose头开销优化`（commit `7e0864171`）及 Host UT；加速比按目标 SoC/SDK 复验。

## 何时读本文

- 算子语义是转置/置换（输出某维是输入的置换），且数据量落在小/中等档。
- 需要决定"用纯 SIMT GM 直读，还是 UB 中转 + 就地转置"。
- 想复用"竖向读 4、横向写 4"的 4×4 SIMT 转置与 stripe×chunk 切分。

> 改造前版本（公共 936B TilingData、128B 对齐、固定 2048 线程）见 [transpose_small_shape.md](transpose_small_shape.md)；冲突处以本文为准。

## 目录

- [1. 三档模板与分流](#1-三档模板与分流)
- [2. 10001 / 10011：纯 SIMT GM 直读](#2-10001--10011纯-simt-gm-直读)
- [3. 10012：UB 中转 + 4×4 SIMT 转置](#3-10012ub-中转--44-simt-转置)
- [4. 为什么这样分档](#4-为什么这样分档)
- [5. 转置专属反模式与验证](#5-转置专属反模式与验证)

---

## 1. 三档模板与分流

```
                    Transpose arch35（支持 SIMT 的平台）
                                 │
        ┌────────────────────────┼─────────────────────────┐
   <64KB 或 cols<=4          64KB ~ 小shape阈值           >= 阈值
   2~3D / 4~8D              2D perm=[1,0]               走 GATHER/NDDMA/
        │                        │                       TransDataTo5HD...
        ▼                        ▼
 ┌──────────────┐        ┌──────────────┐
 │ 10011 (2~3D) │        │ 10012 (2D)   │
 │ 10001 (4~8D) │        │ UB 4x4 SIMT  │
 │ GM→GM 直读直写│        │ MTE2/MTE3+VF │
 └──────────────┘        └──────────────┘
```

| 模板 | TilingKey | 维度/形状 | 数据量 | 执行方式 | TilingData |
|---|---|---|---|---|---|
| SMALL_SHAPE | 10001 | 4~8D | < 阈值（DAV_5102 1MB，其余 4MB） | SIMT **GM→GM 直读** | 52B |
| SMALL_SHAPE_23D | 10011 | 2~3D | 同上 | SIMT **GM→GM 直读** | 24B |
| SMALL_SHAPE_2D | 10012 | 2D，`perm=[1,0]`，`dsize∈{1,2,4,8}`，`cols>4` | 64KB ~ 阈值 | **MTE2 搬入 UB → VF 4×4 → MTE3 搬出** | 24B |

分流要点：

- 2/3D 与 4~8D 都优先走"直读"，只是 TilingData 容量不同（`<3>` 24B vs `<8>` 52B）。
- 只有 **2D `perm=[1,0]`、`dsize∈{1,2,4,8}`、`cols>4`、且 64KB~阈值** 才进 10012；不满足或 UB 预算不足自动 `FALLBACK` 回 10001。
- 注册顺序保证 10012 在 GATHER/SMALL_SHAPE 之前命中。

> prologue 削减（紧凑 Tiling、指针直读、`GetBlockNum()`、scalar 降级）与分核（块大小优先、再取最多核）属于通用手段，见 [通用优化模式](../common/arch35/small_shape/optimization_patterns.md)，本文不再重复。

---

## 2. 10001 / 10011：纯 SIMT GM 直读

每个 SIMT 线程负责输出张量的一个线性元素，自己算输入地址直接读写：

```
输出线性索引 yIdx = coreOffset + idx
  ↓ 混合基分解（2D 只需 1 次除法；3D 2 次；末维免除法）
(y 各维索引) ──× 输入各维 stride ──► xIdx
outputGM[yIdx] = inputGM[xIdx]
```

### 2.1 索引反算的维数特化

- **2D（10011）**：一次除法即可。`q = UintDiv(yIdx, magic0)`，首维索引 = `yIdx - q*outShape0`（余数），末维索引 = `q`。
- **3D（10011）**：两次除法，末维免除法；按 `perm` 预计算 `outputShape[]` 与 `dstStride[]`。
- **4~8D（10001）**：`dim-1` 次除法，末维直接用商；`dstStride[i]` 表示"输出第 i 维走一步，对应到输入线性地址跳多少"。

改造点：2D 从改造前的 3 次 `UintDiv`（`m0` 两次、`m1` 一次）降到 1 次；所有维数末维不再除法。魔术数在 kernel 侧用 `GetUintDivMagicAndShift` 求得（或 host 预算）。

### 2.2 直读的访存特征（重要）

按**输出线性序**遍历时：输出写连续（相邻线程写相邻地址，合并）；但输入读是**跨步**的——同一输出行内相邻线程的输入地址相差一整行（`stride = N`）。当 N 较大时 warp 的 32 个 lane 落到 32 个分散 sector，只能逐元素按地址取数，是**跨步/非合并访问**（地址规则、可预测，不是"随机"，也与 10006 的 `DataCopyGather` 指令无关）。

这就是为什么"数据量一旦够大，就要换 10012 的 UB 中转 + 合并搬入搬出"。

---

## 3. 10012：UB 中转 + 4×4 SIMT 转置

### 3.1 数据流与适用

`2D && perm=[1,0] && dsize∈{1,2,4,8} && cols>4 && 64KB≤bytes<阈值`。

```
GM(x) --MTE2(DataCopyPad)--> UB(x0/x1) --VF 4x4--> UB(y0/y1) --MTE3(DataCopyPad)--> GM(y)
```

MTE2 按行连续搬入、MTE3 按行连续搬出，**跨步只发生在 UB 内**，GM 两侧都是连续大块。

### 3.2 Tiling：stripe × chunk

基本粒度 **128B**：`tile = 128/eleLen`（元素数）。

- **M 方向**：按 `tile` 行切 **stripe**，`totalStripes = ceil(rows/tile)`；
- **N 方向**：按 `chunkCols` 列切 **chunk**；
- `(stripe, chunk)` = 一个 work item。

```
            N (cols) →
    ┌─────────┬─────────┬─────────┬─────┐
    │ chunk0  │ chunk1  │ chunk2  │ ... │   ← chunkCols 列
    ├─────────┼─────────┼─────────┼─────┤
 M  │ stripe0 │  w0     │  w1     │  w2 │
 ↑  ├─────────┼─────────┼─────────┼─────┤
    │ stripe1 │  w..    │         │     │   ← stripe 高 = tile 行 = 128B
    ├─────────┼─────────┼─────────┼─────┤
    │  ...    │         │         │     │
    └─────────┴─────────┴─────────┴─────┘
```

**为什么 stripe 高度 = tile（128B）**：转置后每条输出行正好装一个 stripe 的 `tile` 个元素 = 128B，MTE3 搬出就是规整 128B 块，天然对齐、无需拆包。

UB 预算与切分：

```
kernelUb  = ubSize - 32KB(DCACHE)
bufBytes  = FloorAlign(kernelUb/4, 32B)              // x0/x1/y0/y1 四等分
chunkCols = min(chunkTiles*tile, (4095/tile)*tile, cols)
  → 并行度修正（按目标 chunk 数切，避免核数悬崖）
  → 收缩到 inBytes/outBytes 都 ≤ bufBytes
totalWork = totalStripes * ceil(cols/chunkCols)
blockNum  = min(coreNum, totalWork)
```

UT 实例（`[1000,20]` fp32，`coreNum=48, ubSize=253952`）：`tile=32, totalStripes=32, bufBytes=55296, chunkCols=20, inPitch=32, totalWork=32, blockNum=32`。

### 3.3 UB 排布与 pitch / pad

```
UB = 253952 B
┌────────────────────────────────┐
│  32KB DCACHE（混合编程必选预留）│
├────────────────────────────────┤
│  x0  bufBytes                  │  ┐
│  x1  bufBytes                  │  │ 输入双缓冲
│  y0  bufBytes                  │  │ 输出双缓冲
│  y1  bufBytes                  │  ┘
└────────────────────────────────┘
        stage = w & 1  →  x[stage]/y[stage]
```

输入行间距 `inPitch`、输出行间距 `OUT_PITCH` 均在数据后额外 +32B pad：

```
x 行（chunkCols 列 + 对齐 + 32B pad）   ← 128B/行
y 行（tile 个元素 + 32B pad）           ← 160B/行（fp32）
```

32B pad 的作用：**打破行间距为 2 的幂**，让相邻行 bank 起始错开，降低 UB bank 多路冲突；同时满足 32B 对齐便于 stride 换算。

MTE2/MTE3 均为二维 `DataCopyPad`：`CopyIn` 的 `blockCount=actRows, blockLen=chunkCols*dsize`；`CopyOut` 的 `blockCount=chunkCols, blockLen=actRows*dsize`。

> 32KB DCACHE 是 SIMD+SIMT 混合编程的**必选项**，不是性能优化点；可用 UB = `ubSize - 32KB`。

### 3.4 4×4 读写：竖向读 4、横向写 4

一个 4×4 子块由 4 个线程协作，每个线程负责"输入的一列 = 输出的一行"：

```
输入 4×4 子块（行 4br..4br+3, 列 4bc..4bc+3）：
          col 4bc   +1    +2    +3
        ┌───────┬───────┬───────┬───────┐
row 4br │  x00  │  x01  │  x02  │  x03  │
row +1  │  x10  │  x11  │  x12  │  x13  │
row +2  │  x20  │  x21  │  x22  │  x23  │
row +3  │  x30  │  x31  │  x32  │  x33  │
        └───────┴───────┴───────┴───────┘
 g=0 读 col0: x00,x10,x20,x30 ─向量写→ 输出 row(4bc+0) 的 col[4br..4br+3]
 g=1 读 col1 ─向量写→ 输出 row(4bc+1)
 g=2 / g=3 同理
```

每个线程 4 次竖向取数 + 1 次 4 元素向量写：

```cpp
T v0 = src[0];
T v1 = src[inPitch];
T v2 = src[2*inPitch];
T v3 = src[3*inPitch];
// 4B→int4, 2B→short4, 1B→char4；8B 因编译器对 longlong4 UB store 会崩，用 4 次标量写
*(__ubuf__ int4*)dst = make_int4(v0, v1, v2, v3);
```

4 次读对单线程是竖向跨行，但对相邻线程（g 连续）是同一行的连续元素，因此一条 load 在整个 warp 上是连续地址。

### 3.5 线程分组 `dim3(4, SUB_AXIS, zDim)`

```
threadIdx.x = g   ∈ [0,4)          → 4x4 子块内的列（= 输出子块的行）
threadIdx.y = bc  ∈ [0,SUB_AXIS)   → 列组（每组 4 列），覆盖一个 128B tile 的列
threadIdx.z = br  ∈ [0,zDim)       → 行组（每组 4 行），跨 brLimit 行组循环

SUB_AXIS = TILE/4 = (128/dsize)/4
zDim  = min( 2048/(4*SUB_AXIS), SUB_AXIS, ceil(actRows/4) )
```

- fp32：`TILE=32, SUB_AXIS=8, zDim≤8` → 最多 `4×8×8 = 256` 线程；
- int8：`TILE=128, SUB_AXIS=32, zDim≤16` → 最多 `4×32×16 = 2048` 线程。

线程线性化顺序 `x→y→z`：先让 g、bc 把一个 4 行 band 的整行宽度铺满，再让 z 前进到下一组 4 行。

### 3.6 每个线程 / 相邻线程一个迭代做什么

```cpp
colBase = 4*bc + g;
colLimit = cols - tileBase*TILE;
if (colBase >= colLimit) return;            // 水平尾块：整列无效
for (br = br0; br < brLimit; br += zDim) {   // 逐个行组
    src = xBase + 4*br*inPitch + colBase;
    dst = yBase + colBase*outPitch + 4*br;
    for (tile = 0; tile < tileCnt && (colBase+tile*TILE) < colLimit; ++tile) {
        // 读 4 行、写 1 个 int4/short4/char4
        src += TILE; dst += TILE*outPitch;
    }
}
```

以 fp32 `[1000,20]`、`br=0` 为例：

| 线程 | colBase | 读（4 行同列） | 写（输出） |
|---|---|---|---|
| `(g=1,bc=0,br=0)` | 1 | 行0..3, 列1 | 输出 row1, col0..3 |
| `(g=2,bc=0,br=0)` | 2 | 行0..3, 列2 | 输出 row2, col0..3 |
| `(g=0,bc=1,br=0)` | 4 | 行0..3, 列4 | 输出 row4, col0..3 |
| `(g=1,bc=0,br=1)` | 1 | 行4..7, 列1 | 输出 row1, col4..7 |

规律：g+1 → 输入列+1、输出行+1；bc+1 → 列+4、输出行+4；br+1 → 输入行+4、输出列+4。

### 3.7 双缓冲流水

```
Process():
  CopyIn(w0)
  for w in [begin,end):
      if w+1 < end: CopyIn(w+1)   // MTE2 预取下一块
      Compute(w)                  // PIPE_V 跑 4x4 VF
      CopyOut(w)                  // MTE3 搬出
```

4 个 `MutexID`（x0/x1/y0/y1）：`CopyIn` 锁 `x[stage]`（MTE2）；`Compute` 锁 `x[stage]` 与 `y[stage]`（V）；`CopyOut` 锁 `y[stage]`（MTE3）。MTE2 预取与当前 V/MTE3 重叠。

---

## 4. 为什么这样分档

```
 <64KB / cols<=4   → 10011/10001：不做 UB 中转，纯直读，把 prologue 压到最低
 64KB~4MB, 2D[1,0] → 10012：数据够大，合并访存 + 4x4 向量化收益超过中转成本
 >= 阈值           → GATHER/NDDMA/TransDataTo5HD 等
```

- **极小**：`launch/prologue` 占比最高，直读最划算。
- **中等**：数据量足以让"把跨步访问变成连续搬入搬出"的收益超过 UB 中转/同步成本。
- **大**：走带宽/指令更强的 NDDMA、TransDataTo5HD、Gather 等。

本质是按"prologue 成本 vs 带宽效率"的交叉点分流；10012 预算不足会回退 10001，保证不退化。

---

## 5. 转置专属反模式与验证

| 反模式 | 风险 | 结论 |
|---|---|---|
| 小 shape 也一律 UB 中转 | 中转/同步开销 > 收益 | 用 floor/roofline + A/B 判档 |
| 10012 未处理 cols 尾块/actRows 尾块 | 越界或算错 | `colLimit`、`brLimit` 双重保护 |
| 把 32KB DCACHE 当性能点 | 它是混合编程必选项 | 不做性能归因 |

验证：按 [小 shape 通用优化模式 §6](../common/arch35/small_shape/optimization_patterns.md#6-迁移清单反模式与验证) 与 [index.md](../common/arch35/small_shape/index.md) 的 S0–S4；正确性需覆盖 dsize、`cols<=4`、行/列尾块、非 2 次幂、空 tensor。

## 交叉引用

- 通用手段（prologue / 分核 / 数据通路 / SIMD+SIMT / 分档门控）：[optimization_patterns.md](../common/arch35/small_shape/optimization_patterns.md)
- 小 shape 方法论与测量协议：[index.md](../common/arch35/small_shape/index.md)
- 改造前 10001 逐行说明：[transpose_small_shape.md](transpose_small_shape.md)
