# Conv2D L1 预加载（跨 Batch / 跨 Group）高性能实现最佳实践

> 适用架构：arch35（A5 / DAV_3510）；具体型号、SDK 与验证范围以正文为准。
>
> 定位：把「计算当前块的同时预取下一块」抽象为可迁移的通用范式，重点覆盖最容易暴露搬运延迟的两类边界——**批（batch）边界**与**组（group）边界**。正文用职责化命名，不绑定具体工程的文件名、类名与代码行号。

---

## 1. 优化目标

卷积的 GM→L1 搬运（MTE2）若与计算串行，会直接暴露搬运延迟。**预加载**的核心是：在计算当前数据块时，提前把下一块 fmap / weight（以及 bias/scale）搬入 L1 的另一半，使 MTE2 与 CUBE / MTE1 重叠，把搬运藏到计算之后。

批内预取相对好做；真正的痛点在**串行循环的边界**：

- **批边界**：每进入下一个 batch，fmap 需要重搬，默认会形成一次串行暴露；
- **组边界**：每进入下一个 group，fmap + weight 都需要重搬，气泡更大。

目标：把批内、跨 batch、跨 group 三类搬运统一进一条「消费当前块、预取下一块」的流水，并在 L1 容量允许时把它们全部掩盖。

---

## 2. 架构概览

### 2.1 存储层级与半区划分

```
GM (fmap / weight / bias / scale)
  │  MTE2（GM→L1）
  ▼
L1 [ fmap_half0 | fmap_half1 | weight_half0 | weight_half1 | bias | scale | relu ]
  │  MTE1（L1→L0）
  ▼
L0A / L0B（乒乓） → CUBE(Mmad) → L0C → Fixpipe → GM
```

- **fmap 两个半区**、**weight 两个半区**：当前单元读一个半区，下一单元的拷贝写入另一个半区，形成 ping-pong。
- **bias / scale / relu** 走一条串行头链（不参与 ping-pong），在本组/本单元的搬运入队之后再投递，使其与上一组的 Fixpipe 尾部重叠。

### 2.2 预取层级

预取分四层：L0 乒乓一层，L1 级三层（批内 / 跨 batch / 跨 group）。

| 层级 | 触发点 | 作用 |
|---|---|---|
| L0A/L0B 乒乓 | 每个 kL0 循环 | L1→L0 搬运与 CUBE 重叠 |
| L1 批内 | 当前 chunk 最后一个 cin 块 | 预取下一 N tile / 下一 chunk |
| L1 跨 batch | batch 双缓冲 | 计算当前 batch 时预取下一 batch 的 fmap |
| L1 跨 group | group 轴预加载 | 扁平 (group×batch) 单元流，预取下一单元 fmap + 下一组 weight |

---

## 3. 批内预取（next-unit prefetch）

流式策略在每个「单元」的最后一个 cin 块处，发出**下一个目标**的预取：

1. 若本 chunk 还有下一个 cin 块 → 预取下一 cin 块（同一窗口）；
2. 否则若还有下一个 N tile（同窗口）→ 预取该 N tile 的 cin 块 0；
3. 否则若还有下一个空间 chunk → 预取该 chunk 的窗口；
4. 否则若还有下一个 batch（或下一个 group 的首个 batch）→ 预取该 batch 的 chunk 0。

只 peek「下一个窗口」而不推进迭代器；双缓冲轮流写入；用「本缓冲被消费完」的事件 arm/wait 保证覆盖安全。伪代码：

```
for each chunk:
  peek = NextWindow()                      // 不推进
  for each nOff (N tile):
    for each cinBlock:
      target = 下一 cinBlock / 下一 N / 下一 chunk / 下一 batch
      if 该目标缓冲空闲: WaitFree(buf); 搬入 target; SetReady(buf)
      WaitReady(curBuf); 计算(curBuf); 消费完 SetFree(curBuf)
```

---

## 4. 跨 Batch 预取

### 4.1 batch 双缓冲（fmap ×2）

- **开启条件**：`singleCoreBatch > 1` 且「fmap×2 + weight + bias/scale/relu 尾部」整套 layout 能放进 L1。
- **预取策略**：计算当前 batch 时，把下一 batch 的 fmap 搬入另一个 fmap 半区；当前 batch 算完后直接切到已就绪的半区，跳过等待。
- **事件**：每个半区一对「就绪 / 空闲」；释放只在「该半区最后一次被读取之后」发生。
- **关键顺序**：延迟的 bias/scale 装载必须放在**下一 batch 预取发出之前**完成 MTE2_FIX 的 arm，否则该门控会误覆盖下一次 batch 的预取。

### 4.2 串行回退（放不下双缓冲）

若 L1 不足以容纳 fmap×2 整套，退化为「每 batch 串行重搬」：装载 → 就绪 → 计算 → 释放，严格 arm/wait 配对。此时无跨 batch 重叠，但仍保持与批内预取、批间计算的正确性。

---

## 5. 跨 Group 预取（group 轴预加载）

跨 group 预加载把「批内 + 跨 batch + 跨 group」统一成一条 **扁平 (group × batch) 单元流**。

### 5.1 触发条件

- `GroupIters > 1`（存在多组）；
- 且 fmap 两个半区 + weight 两个半区能放进 L1（即 `2×fmap + 2×weight` 半区布局可容纳）。

满足时开启；否则回退到串行整块装载。

### 5.2 单元与编号

把 (group g, batch b) 拍平成一个单元序列，单元序号 `u = g × batchCount + b`（`batchCount = 单核 batch 数`）。每个单元对应「一组、一个 batch」的整块 fmap + 该组 weight。

### 5.3 每个单元的计划（下一步预取什么、释放什么）

```
plan.hasFmapNext  = (u + 1 < totalUnits)
plan.fmapNext     = (b + 1 < batchCount) ? (g, b+1)   // 组内跨 batch
                                         : (g+1, 0)   // 跨 group 的首个 batch
plan.fmapNextHalf = (当前 pingpong + 1) & 1
plan.fmapNextCin  = clampCin(下一单元所属 group)      // 跨 group 时按该组剩余通道裁剪（尾合并组）
plan.weightNext   = (b == 0) && (g + 1 < validGroups) // 组内首个单元预取 weight(g+1)
plan.groupTail    = (b + 1 == batchCount)             // 组内最后一个 batch → 释放 weight 半区
```

要点：

- **fmap 的下一单元既可能是同组的下一个 batch，也可能是下一组的第一个 batch**——这就是「跨 batch」与「跨 group」在 fmap 侧的合流；
- **weight 按组粒度预取**：在该组**首个单元**预取 weight(g+1)，因为组内所有 batch 共用同一组 weight；
- **尾合并组**要按剩余通道裁剪下一单元的 cin，避免越界或多搬。

### 5.4 单槽 prologue

预加载启动时只做**单槽**预热：

1. 搬入 unit0 的 fmap 半区 0 + weight 半区 0，置就绪；
2. 为「第二半区」显式置「初始空闲」事件（否则首次预取会死等一个永远不来的空闲信号）。

unit1 的拷贝不单独预热，而是「骑」在 unit0 的首个 kIter 上发出。

### 5.5 首 kIter 预取、末 kIter 释放

在单元粒度上，把预取和释放挂到 K 循环的两端：

```
// 首 chunk、首 N tile（单元的 FIRST kIter）：
if plan.hasFmapNext:
    WaitFree(目标 fmap 半区)                 // 只等目标半区，不整块等
    搬入 next fmap 半区（含 clamp 后 cin）
    SetReady(目标 fmap 半区)
if plan.weightNext:
    WaitFree(目标 weight 半区)
    搬入 weight(g+1)
    SetReady(目标 weight 半区)

// 末 chunk、末 N tile（单元的 LAST kIter 结束）：
SetFree(当前 fmap 半区)
if plan.groupTail: SetFree(当前 weight 半区) // weight 仅在该组最后单元释放
```

> **targeted half-free wait**（只等目标半区空闲）是关键：它让下一次拷贝只等待「另一半被消费完」，从而把拷贝完全藏到本单元计算之后；若改成整块等待，ping-pong 就退化为串行。

### 5.6 Epilogue 排空（事件配平）

「空闲」事件是「授予方 / 消费方」成对记账：授予来自 prologue 为第二半区置的初始空闲臂 + 每个单元末 kIter 的 `SetFree`；消费来自每个单元首 kIter 在预取前对目标半区的 `WaitFree`。

最后一个单元不再预取（`hasFmapNext=false`），最后一个组也不再预取下一组 weight，因此其末 kIter 的 `SetFree` **没有后续消费方**；prologue 的初始空闲臂在「没有发生预取」时同样会残留。这些残留必须在 **epilogue 主动 drain**，否则单次 launch 结束时事件链不配平，下一次 launch 的首个 `WaitFree` 会被历史 flag 立即满足 → 预取可能在另一 half 仍被读取时覆盖写入（脏读 / hang）。

```
// 单元循环结束后的 epilogue drain：
WaitFree(最后单元末 kIter SetFree 的 fmap 半区)
if 最后组 groupTail: WaitFree(最后组末 kIter SetFree 的 weight 半区)
// 若 prologue 初始空闲臂未被任何预取消费，也在此一并 drain
```

> 配平红线（§7）：fmap / weight 各链在**单次 launch 内**必须「授予数 == 消费数」；epilogue drain 就是补齐末端那几次未被消费的释放。

---

## 6. L1 预算与开关

预加载不是无条件开启，需按 L1 预算门控。**门控必须计入整套常驻布局，且以「实际可用 L1」为基准**：

1. **计入完整占用**：fmap 两半区 + weight 两半区 + **bias / scale / relu 尾部**（预加载下 bias/scale/relu 同样常驻 L1，不能漏算）；再加地址对齐预留。
2. **基准用可用 L1**：用「本 kernel 实际可用的剩余 L1（总 L1 扣除其它常驻缓冲与对齐预留）」，而不是整块 `TOTAL_L1_SIZE`，否则会在临界 shape 上误判「放得下」而越界。

```cpp
// 可用 L1 = 总容量 - 其它常驻缓冲 - 对齐预留
uint32_t usableL1 = TOTAL_L1_SIZE - otherResidentBytes - ALIGN_RESERVE;

// 跨 group 预加载布局：fmap 两半区 + weight 两半区 + bias/scale/relu 尾部 + 对齐
L1Layout l1Preload = Layout(fmapBufCount = 2, fmapHalfElems,
                            weightHalfElems * 2, channelWiseTails, align);
bool preload = (GroupIters > 1) && (l1Preload.endBytes <= usableL1);

// batch 双缓冲布局：fmap×2 + weight 单份 + bias/scale/relu 尾部 + 对齐
bool batchDb = (singleCoreBatch > 1) && (l1TwoBuf.endBytes <= usableL1);
```

放不下时按优先级回退：跨 group 预加载 → batch 双缓冲 → 纯串行。回退只影响「是否重叠」，不改变计算正确性；但门控本身必须严格，否则「开着预加载却越界」是正确性问题，不是性能问题。

---

## 7. 事件与同步协议

典型事件分工（按 (源管道, 目标管道, id) 记账，id 可按模板实例复用不相交路径）：

| 事件 | 方向 | 含义 |
|---|---|---|
| fmap 半区就绪 | MTE2→MTE1 | 本半区 fmap 已搬好，可被 Load3D 读取 |
| weight 半区就绪 | MTE2→MTE1 | 本半区 weight 已搬好 |
| fmap 半区空闲 | MTE1→MTE2 | 本半区已被消费完，可被下一次预取覆盖 |
| weight 半区空闲 | MTE1→MTE2 | 组尾释放后，可被下一组覆盖 |
| 组 L1 / bias 链 | MTE1→MTE2 | 串行模式下组间复用（预加载下由半区自管，不再用整组闸门） |
| scale/relu drain | FIX→MTE2 | 保护单缓冲的 scale/relu 被 Fixpipe 读完后才覆写 |

**bias/scale 串行头链**（两种模式共用）：
1. 本组 fmap/weight 的 DMAs 入队后，再投递 bias/scale 装载（延迟，利用 MTE2 覆盖上一组 Fixpipe 尾）；
2. 用 FIX→MTE2 令牌确保「单缓冲的 scale/relu」不被下一组覆写，直到上一组最后一个 Fixpipe 读完；
3. 用 MTE2→FIX 门控后续 Fixpipe，保证「先搬完、再使用」。

**事件账目**：fmap / weight / bias / scale / FIX 各链必须 1:1 配平，且 N-split 变体也要配平；否则下一次 launch 会串 flag 或 hang。

---

## 8. 从串行到预加载的关键改造

| 维度 | 串行（基线） | 预加载 |
|---|---|---|
| L1 加载粒度 | 整块（每 batch / 每 group 重搬） | 半区 ping-pong（单元间重叠） |
| 组边界 | 组头整块 load + 组尾释放（整组闸门） | 单元流：weight(g+1) 在组首单元预取、组尾单元释放 |
| 批边界 | 每 batch 重搬 fmap | 下一单元即下一 batch，自动跨批预取 |
| bias/scale | 组头串行装载 | 延迟投递 + FIX 令牌保护 |
| 预取点 | 无 | 单元首 kIter 预取 / 末 kIter 释放 |
| 回退 | —— | L1 不足时回退串行 |

---

## 9. 注意事项 / 常见问题

1. **半区分配与视图**：fmap/weight 两个半区的地址偏移、元素数、以及「当前/下一」半区索引必须严格对应；错一个半区就会读写同一块。
2. **prologue 单槽**：第二半区的「初始空闲」必须显式置位，否则首次预取等不到空闲。
3. **只等目标半区**：预取/释放按半区事件配对；用整块等待会破坏 ping-pong，退化为串行。
4. **weight 释放时机**：weight 半区只能在「该组最后一个单元」释放（组内多个 batch 共享同组 weight），提前释放会被覆盖。
5. **尾合并组裁剪**：`fmapNextCin`、当前组 cin 与 Mmad 的 K 上界都要按剩余通道裁剪；否则越界或读到脏权重。
6. **bias/scale 延迟位置**：延迟装载要在「下一 batch 预取」之前完成 MTE2→FIX 的 arm，避免门控误覆盖预取；scale/relu 单缓冲必须由 FIX→MTE2 令牌保护。
7. **单 batch 退化**：`batchCount == 1` 时，fmap 的「单元」即组窗口，跨 batch 自然消失，但仍保留跨 group 的 weight(g+1) 预取。
8. **事件 ID 分配**：预加载会额外占用事件 id，需与 L0 乒乓、batch、bias 等既有 id 区分离；不相交路径可复用 id，但共存路径不可冲突。
9. **准确性优先**：任何预取/释放都必须保证「半区被读取完成之后才释放」，否则下一次拷贝会踩到正在被 Load3D 读取的数据。

---

## 10. 取舍与验证

- **何时用**：`GroupIters > 1` 或 `singleCoreBatch > 1`，且 L1 余量足够容纳两套半区；组多、batch 多、单组/单批搬运较大的场景收益最明显。
- **何时不用**：L1 紧张（放不下双套半区）、或单组单批时，串行即可，强行预加载反而挤占计算资源。
- **验证口径**：
  - 形状覆盖：单/多 batch、单/多 group、尾合并组、N-split、A16W8 等混合精度；
  - L1 边界：刚好放得下 / 放不下的两档都要跑（验证回退正确）；
  - 精度：与 golden 逐元素比对（预加载只影响时序，不应改变数值）；
  - 性能：以 profiling 观察 GM→L1（MTE2）在组边界/批边界是否被计算掩盖、气泡是否下降。
