# Conv2D HW 模式（HW_Split）高性能实现最佳实践

> 适用架构：arch35（A5 / DAV_3510）；具体型号、SDK 与验证范围以正文为准。
>
> 定位：把「输出按 H/W 独立分核」的卷积实现抽象为**可迁移的通用范式**。正文采用职责化的模块与参数命名，
> 不绑定具体工程的文件名、类名与代码行号；不同工程映射到自己的命名体系后即可直接套用。

---

## 1. 优化目标

输出在核间有两种切分方式，由霍夫模式位（下文称 `OutputOrder`）决定：

| `OutputOrder` | 含义 | 核间切分维度 |
|---|---|---|
| M 模式 | 把输出 `hout*wout` 拍平成一维 M 轴后切分 | `batch × N × M × group` |
| **HW 模式** | 输出按 H、W 两个空间轴分别切分 | `batch × N × Ho × Wo` |

HW 模式下每个核拿到的是**矩形空间窗口**（`actualHo` 行 × `actualWo` 列），而不是一段拍平的 M 区间。收益：

- 每个核只装载自己那块 H×W 邻域，避免 M 模式在行边界处把「半行输出」对应的整行输入都搬进来；
- 小块 / 窄 H 场景下分核更贴合真实数据量，减少冗余搬运与空转。

本文把 HW 模式拆成「分核 → 块窗口 → 块内 chunk → 搬运 → 回写 → 尾块」几个可独立实现的环节，并单列尾核/尾块易错点。

---

## 2. 架构概览

### 2.1 分层与职责

```
入口 (按 OutputOrder 选空间方案)
  └─ 空间方案 Scheme    HW / M 的全部模式相关决策：分核、分组、窗口、chunk、POSM、搬运
       └─ 处理器 Processor  L1 驻留策略编排（全载 / fmap 流式 / weight 分块）
            └─ 叶子算子 TileOps  Load3D / Mmad / Fixpipe / DataCopy
分块调度器：模式无关的派生量（K 几何、每核 N1 数量）
```

> **通用设计原则**：M/HW 的差异全部收敛进「空间方案」，处理器与叶子算子保持与模式无关。新增一种空间切分只需替换空间方案，不必改各 L1 策略。

### 2.2 空间方案接口（职责契约）

一个 HW 空间方案至少提供下列职责（命名可自定）：

| 职责 | 作用 |
|---|---|
| `Schedule` | 分核 + 组参数 + H/W 区间，产出每核分块上下文 |
| `GroupIters / GroupAt` | 组轴迭代（HW 退化为单步） |
| `ResolveBlockWindow` | 本核覆盖的 fmap 输入窗口（H/W + pad） |
| `MaxChunkHoSpan` | 最宽 chunk 跨的 Ho 行数（L1 高度预算） |
| `ChunkFirst / ChunkNext` | 块内空间 chunk 迭代，填充每 chunk 的窗口与几何 |
| `PeekNextWindow / FirstChunkWindow` | 预取下一个 chunk / 下一 batch 首个 chunk 的窗口 |
| `LoadFmapWindow` | GM→L1 窗口搬运（Nd2Nz / Dn2Nz） |
| `OutBaseOff / BlockBasePosM` | 输出块基址 / 块级 Load3D 起始位置 |

### 2.3 关键数据载体

- **分块上下文**：每核一份的静态划分结果。HW 相关字段：
  `hoIdxStart / woIdxStart / actualHo / actualWo / singleCoreWo / woL0`，
  `actualM = actualHo*actualWo`，`hoL0`（chunk 高度），`nIdxStart / n1PerCore / actualCo`。
- **输入装载窗口**：整块 fmap 窗口 `curHi / padTop / padBottom / hiStart / curWi / padLeft / padRight / wiStart / orgWin`。
- **空间分块上下文**：一个 chunk 的窗口 + L0 几何 + Load3D 起始位置 + 回写几何。
- **组计划**：组轴一步的 N 范围（HW 下 `valid=true, actualCo=actualCo, 偏移=0`）。

---

## 3. 分核与调度契约

### 3.1 编号顺序：batch → N → Ho → Wo

```cpp
uint32_t totalBlocks = batchDim * nDim * hoDim * woDim;   // 组维恒为 1
if (blockIdx >= totalBlocks) return inactive;
uint32_t nxhxw = nDim * hoDim * woDim;
uint32_t blockBatchIdx = blockIdx / nxhxw;
uint32_t rem = blockIdx % nxhxw;
uint32_t blockNIdx = rem / (hoDim * woDim);
rem = rem % (hoDim * woDim);
uint32_t blockHoIdx = rem / woDim;
uint32_t blockWoIdx = rem % woDim;
```

`blockDim = batchDim*nDim*hoDim*woDim`；各维大小由 Host tiling 给出，`singleCoreX = ceil(X / xDim)`。
**必须严格按上面顺序解码**，否则 N 片与 H 片会错位。

### 3.2 组轴退化为单步

HW 模式要求 `groups == 1`，组轴迭代直接退化为单步：

```cpp
blockCtx.groupIdx = 0;
blockCtx.singleGroupIter = 1;
blockCtx.groupCinStep = cin;
blockCtx.groupCoutStep = cout;
blockCtx.perGroupCo = cout;
```

组迭代返回 1，组计划返回 `{valid=true, actualCo=actualCo, 偏移=0}`；处理器的统一组循环恰好执行一次，事件握手仍须保持平衡（见 §9.7）。

### 3.3 N 方向（输出通道 tail）

```cpp
uint32_t coutStart = nIdx * singleCoreCo;
if (coutStart >= cout)                  actualCo = 0;              // 空 N 片
else if (coutStart + singleCoreCo > cout) actualCo = cout - coutStart; // N 尾片
else                                    actualCo = singleCoreCo;
nIdxStart = coutStart;
```

`actualCo == 0` 的核须在入口直接返回。

### 3.4 H 方向（输出行 tail）

```cpp
hoIdxStart = blockHoIdx * singleCoreHo;
if (hoIdxStart >= hout) return inactive;          // 空 H 片
actualHo = singleCoreHo;
if (hoIdxStart + actualHo > hout) actualHo = hout - hoIdxStart;
```

> **为什么会有 H 尾**：`hoDim` 不一定是 `hout` 的因数（分核时还会混入目标核数的因数），
> 所以末片可能缺行甚至整片越界。**必须同时处理「整片越界 → 返回 inactive」和「片内缺行 → clamp actualHo」两种情况。**

### 3.5 W 方向（仅一维卷积有 tail）

```cpp
singleCoreWo = singleCoreWoTiling;   // 标准二维卷积 = wout（woDim=1）
woIdxStart = blockWoIdx * singleCoreWo;
if (woIdxStart >= wout) return inactive;
actualWo = singleCoreWo;
if (woIdxStart + actualWo > wout) actualWo = wout - woIdxStart;
```

### 3.6 收尾派生量

```cpp
actualM = actualHo * actualWo;
hoL0    = hoL0Tiling;   // HW 下 hoL0 是「Ho 行数」，不是 M 元素数
woL0    = woL0Tiling;
active  = true;
```

分块调度器再补模式无关量：`cinAligned = AlignB(singleCoreCi, GK0)`、
`kTotalFmap = AlignB(singleCoreCi, GK0Fmap)*kh*kw`、`n1PerCore = CeilDiv(actualCo, GN0)`、`k1Total = CeilDiv(cinAligned*kh*kw, GK0)`。

---

## 4. 块窗口（ResolveBlockWindow）

HW 的「块窗口」= 本核 `actualHo × actualWo` 输出对应的 fmap 输入邻域，含四周 pad。

```cpp
// H
hiStart = hoIdxStart * strideH;
hiEnd   = hiStart + (actualHo-1)*strideH + dilationH*(kh-1);
topPad  = hiStart < padTop;
botPad  = hiEnd >= hin + padTop;
window.padTop    = topPad ? (padTop - hiStart) : 0;
window.padBottom = botPad ? (hiEnd - (hin + padTop) + 1) : 0;
window.hiStart   = topPad ? 0 : (hiStart - padTop);              // GM 真实起始行
window.curHi     = hiEnd - hiStart + 1 - padTop - padBottom;     // 真实装载行数

// W：与 H 同构（用 strideW/dilationW/kw/padLeft/padRight/win）
window.orgWin = window.curWi;   // HW 下 L1 每行宽度 = 块 W 窗口宽，不是整行 win
```

要点：

1. `padTop` 是「窗口顶部缺的真实行」（交给 Load3D 的 padList），不是全局 pad；`padBottom` 只用于算真实行数 `curHi`，Load3D 底部 pad 用哨兵值让硬件自动补齐。
2. `orgWin`（L1 每行宽度）在 HW 下是**块 W 窗口宽度**；M 模式才是整行 `win`。它决定 `al1ElemPerBuf`、行拆分回写与 POSM 的全部几何。
3. `hiStart / wiStart` 是压掉 pad 后的 GM 真实起点，直接用于 GM 偏移。

---

## 5. 块内 chunk 迭代

### 5.1 遍历顺序：W 先走，回卷到下一行

```cpp
ChunkFirst: hoOff=0; woOff=0; FillChunk(0,0)
ChunkNext : woOff += woL0;
            if (woOff >= actualWo) { woOff=0; hoOff += hoL0;
                if (hoOff >= actualHo) return false; }
```

块内按 `(hoOff, woOff)` 行优先遍历，chunk 尺寸上限 `hoL0 × woL0`。

### 5.2 填充每 chunk 上下文（tail 全在这里出现）

```cpp
curHo = hoL0; if (hoOff + curHo > actualHo) curHo = actualHo - hoOff;  // 行尾块
curWo = woL0; if (woOff + curWo > actualWo) curWo = actualWo - woOff;  // 列尾块
chunk.curM      = curHo * curWo;
chunk.curMAlign = AlignB(curM, GM0);          // 对齐到 16，给 Mmad/Fixpipe 的 m 维度

// 用全局输出行列换算真实 hi/wi 窗口（tail 处会被 clamp）
CalcHiWindow(hoIdxStart+hoOff, hoIdxStart+hoOff+curHo-1,
             chunk.curHi, chunk.padTop, chunk.hiLoadOff);
CalcWiWindow(woIdxStart+woOff, curWo,
             chunk.curWi, chunk.padLeft, chunk.padRight, chunk.wiLoadOff);
```

**两个窗口计算是 tail 处理的核心，务必逐行正确：**

```cpp
// CalcHiWindow
hiStart = hoStart * strideH;
hiEnd   = hoEnd * strideH + dilationH*(kh-1);
padTop    = (hiStart < padTop) ? (padTop - hiStart) : 0;
hiLoadOff = (hiStart < padTop) ? 0 : (hiStart - padTop);
needHi    = (hoEnd-hoStart)*strideH + dilationH*(kh-1) - padTop + 1;
maxGmRows = hin - hiLoadOff;                          // 剩余真实行
curHi     = (needHi > maxGmRows) ? maxGmRows : needHi; // ★ 底部 clamp，防越界

// CalcWiWindow
wiStart = woStart * strideW;
wiEnd   = (woStart+curWo-1)*strideW + dilationW*(kw-1);
curWi = wiEnd - wiStart + 1; padLeft = padRight = 0;
if (wiStart < padLeft) { padLeft = padLeft - wiStart; curWi -= padLeft; wiLoadOff = 0; }
else                    wiLoadOff = wiStart - padLeft;
if (wiEnd >= win + padLeft) { padRight = wiEnd - (win + padLeft) + 1; curWi -= padRight; }
```

> **易错点 1**：底部/右侧 clamp 用 `hin - hiLoadOff`、`win + padLeft`，不要直接用 `hin`/`win`，否则带 pad 的尾块会把 pad 当真实行搬入并越界。
> **易错点 2**：`padLeft/padRight` 是「chunk 窗口」相对真实输入的左右缺列；写反会导致整体平移错位。

### 5.3 起始位置（POSM）两种粒度

```cpp
chunk.chunkWinPosM = 0;                    // 流式：每个 chunk 自带独立窗口
chunk.blockWinPosM = hoOff * wout + woOff; // 全载：块窗口常驻，chunk 在块内选子窗口
```

- **流式策略（fmap 分块 / weight 分块）**：L1 缓冲只放当前 chunk 窗口，起始位置恒为 0。
- **全载策略**：整块窗口常驻 L1，chunk 通过块内偏移 `blockWinPosM` 读取。标准二维卷积因 `woDim==1`（`actualWo==wout`），块窗口即全宽，`blockWinPosM = hoOff*wout + woOff` 是正确的输出拍平偏移；W 被切核的一维卷积走流式策略。

### 5.4 输出几何 + 行拆分判定

```cpp
needRowSplit = (actualWo < wout);                                // 仅 W 被切核时为真
chunk.outOff = (hoIdxStart + hoOff) * wout + woIdxStart + woOff; // 绝对拍平坐标
chunk.fpMSize       = needRowSplit ? curWo : chunk.curM;
chunk.fpDnNum       = needRowSplit ? curHo : 1;
chunk.fpDstDnStride = needRowSplit ? wout : hout*wout;
```

`chunk.curMAlign` 恒为 `AlignB(curM, GM0)`；`fpMSize` 是回写真正的一段长度（行拆分时是 `curWo`，否则是 `curM`）。详见 §7。

---

## 6. GM → L1 窗口搬运（LoadFmapWindow）

HW 的 W 窗口可能窄于整行 `win`，搬运分两条路。

### 6.1 NHWC 输入（Nd2Nz）

```cpp
Nd2NzParams p;
if (curWi == win) {                 // 全宽：单次 Nd
    p.ndNum = 1; p.nValue = curHi*curWi; p.srcNdMatrixStride = 0; p.dstNzMatrixStride = 0;
} else {                           // W 窗口：每个 H 行一个 Nd
    p.ndNum = curHi; p.nValue = curWi;
    p.srcNdMatrixStride = win * cin;          // GM 行步长（整行）
    p.dstNzMatrixStride = curWi * GK0Fmap;    // ★ 目标行步长按 fmap c0，不是 weight GK0
}
p.dValue = curCin; p.srcDValue = cin;
p.dstNzC0Stride = curHi*curWi; p.dstNzNStride = 1;
gmOff = hiLoadOff*win*cin + wiLoadOff*cin + cinOff;
DataCopy(al1, fmapGm[gmOff], p);
```

### 6.2 NCHW 输入（Dn2Nz）

```cpp
Dn2NzParams p;
if (curWi == win) { p.dnNum=1; p.nValue=curHi*curWi; p.srcDnMatrixStride=0; p.dstNzMatrixStride=0; }
else { p.dnNum=curHi; p.nValue=curWi;
       p.srcDnMatrixStride = win;              // GM 行步长
       p.dstNzMatrixStride = curWi * GK0Fmap; } // ★ 同上
p.dValue = curCin; p.srcDValue = hin*win;
p.dstNzC0Stride = curHi*curWi; p.dstNzNStride = 1;
gmOff = cinOff*hin*win + hiLoadOff*win + wiLoadOff;
DataCopy(al1, fmapGm[gmOff], p);
```

### 6.3 ★ 最易踩的搬运坑：`dstNzMatrixStride` 误用 `GK0`

**`dstNzMatrixStride` 必须用 `curWi * GK0Fmap`，不能用 `curWi * GK0`。**

- `GK0 = C0_SIZE/sizeof(weightT)`（int8 权重时 =32），`GK0Fmap = C0_SIZE/sizeof(fmapT)`（half =16）。
- 混合精度（如 A16W8）下两者不等。误用 `GK0` 会把 L1 相邻 H 行塞进「2 倍行距」，Load3D 读出来等价于连续行 → 输出整体错位，且只在 `cin` 非对齐或 W 窗口窄时暴露。
- 全宽分支 `dstNzMatrixStride=0` 是特例（单 Nd/Dn 连续），不要套公式。

---

## 7. 输出回写（fixpipe）与行拆分

### 7.1 两种布局

```cpp
Layout = isNHWCout ? ROW_MAJOR : COLUMN_MAJOR;
fixpipeParams.nSize    = actualCo;   // N 片真实通道
fixpipeParams.mSize    = curM;       // 回写形参 curM = 调用方传入的 chunk.fpMSize
fixpipeParams.srcStride = curMAlign; // L0C 内部 M 行距（16 对齐）
```

- **NCHW**：`dstStride = hwOut`，`dnNum = fpDnNum`，`srcNzMatrixStride = (fpDnNum==1) ? curMAlign*CeilDiv(actualCo,GM0) : curM`，`dstDnMatrixStride = fpDstDnStride`，`srcNzC0Stride = 1`。
- **NHWC**：`dstStride = effectiveCout`，`ndNum = fpDnNum`，`srcNdStride = (fpDnNum==1) ? 0 : curM`，`dstNdStride = fpDstDnStride*effectiveCout`。

### 7.2 行拆分回写（W 被切核时）

当 `actualWo < wout`（本核只覆盖部分输出宽度），一个 chunk 的 `curHo` 行在输出里不连续（每行只写 `curWo` 列、行间跨 `wout`），必须用多 dn/nd 段回写：

```cpp
fpDnNum       = curHo;   // 每个输出行一段
fpMSize       = curWo;   // 每段长度 = 本核宽度
fpDstDnStride = wout;    // 段间在输出拍平空间跨整行
```

标准二维卷积（`woDim=1`）`actualWo==wout`，`needRowSplit=false`，走单段回写。

### 7.3 ★ 回写尾块坑：`srcStride` 与 `srcNd/NzStride` 语义不同

- `srcStride` 是 **L0C 内部 M 行距**，用对齐值 `curMAlign`；
- `srcNdStride / srcNzMatrixStride` 是**段间步长**，行拆分多段时用**真实 `curM`**，绝不能用对齐值。

```cpp
srcNdStride       = (fpDnNum==1) ? 0 : curM;                                       // NHWC 行拆分
srcNzMatrixStride = (fpDnNum==1) ? (curMAlign*CeilDiv(actualCo,GM0)) : curM;       // NCHW
```

原因：L0C 有效数据只有 `curM` 行，M0 补齐的 16 行是垃圾。段间步长用对齐值会让回写跨段读到垃圾，在 `curWo % 16 != 0` 时地址错乱甚至 fault。**规则：`nSize/mSize` 用真实值，`srcStride` 用对齐值，段间步长用真实 `curM`。**

### 7.4 unitFlag 协议

```
仅单输出            ：唯一 fixpipe = WITH_FLIP
双输出              ：先输出 ENABLE_ONLY，最后输出 WITH_FLIP（只允许最后一个翻转）
innerbatch 折叠     ：unitFlag=DISABLE，改用 M<->FIX 事件握手
```

---

## 8. HW 模式的 L1 预算

### 8.1 全载策略

```cpp
al1ElemPerBuf = blockWindow.curHi * blockWindow.orgWin * cinAligned;
// 双缓冲需 (fmap x2 + weight + bias/scale/relu 尾部) 全部塞进 L1 才开
enableBatchDoubleBuffer = (singleCoreBatch>1) && (l1Two.endBytes <= TOTAL_L1_SIZE);
```

### 8.2 流式策略的窗口高度预算

```cpp
// 最宽 chunk 跨的 Ho 行区间跨度（chunk 高度为 hoL0 行）
maxHiL1 = (hoL0 - 1) * strideH + dilationH*(kh-1) + 1;
if (maxHiL1 > hin) maxHiL1 = hin;          // 别把 pad 算进 A1
al1ElemPerBuf = maxHiL1 * blockWindow.orgWin * cinL1;
```

> 注意「chunk 高度」在 HW 下是 **Ho 行数**，不是 M 元素数。别把 `hoL0` 当成 M 元素数再除以 `wout`，否则 A1 预算被严重低估。

---

## 9. 尾核 / 尾块专项（易错点，必读）

HW 模式的 bug 绝大多数集中在「边界」：空核、缺行核、行尾块、列尾块、K/N 尾、窗口到底。下面按发生层次给判据与修法。

### 9.1 尾核：五类「空核」要正确短路

| 类型 | 判据 | 处理 |
|---|---|---|
| 超出总块数 | `blockIdx >= batchDim*nDim*hoDim*woDim` | `active=false` 直接返回 |
| batch 尾 | `batchStart >= batch` | batch 区间函数返回 false |
| N 空片 | `nIdx*singleCoreCo >= cout` | `actualCo=0`，入口返回 |
| H 空片 | `hoIdxStart >= hout` | `active=false` 返回 |
| W 空片 | `woIdxStart >= wout` | `active=false` 返回 |

> **必须短路**：这些核不参与计算。若只是 `actualHo=0` 却继续走 chunk 循环，`curHo=0 → curM=0` 会进 Mmad/fixpipe 非法；批量越界还会读到别的 batch 数据。所有「空」都要在**分核阶段**变成 `active=false` 或 `actualCo=0`。

### 9.2 尾核：部分覆盖核（缺行/缺列）

```cpp
actualHo = min(singleCoreHo, hout - hoIdxStart);   // hoIdxStart 已保证 < hout
actualWo = min(singleCoreWo, wout - woIdxStart);
actualM  = actualHo * actualWo;
```

这一步没做好，后面所有窗口/回写都会错。

### 9.3 行尾块 / 列尾块（chunk 级）

块内最后一个 H chunk 的 `curHo = actualHo - hoOff`、最后一个 W chunk 的 `curWo = actualWo - woOff`，由此派生 `curM`、`curMAlign`。**`curHo/curWo/curM` 用真实值参与计算；`curMAlign` 只用于 `srcStride`（L0C 内部行距）；行拆分多段时 `srcNdStride`/`srcNzMatrixStride` 用真实 `curM`。**

典型错误：把尾块 `curM` 当成 `hoL0*woL0`（满块），导致 Mmad m 越界、回写多写、GM 越界踩踏。

### 9.4 H/W 窗口到底的 clamp

`curHi = min(needHi, hin - hiLoadOff)`、左右 `padLeft/padRight` 扣减，是唯一正确的防越界方式。判据：

- 窗口 GM 偏移 `gmOff` 必须落在 `[0, batch*cin*hin*win)` 内；
- Load3D 的 padList 左/右/上取真实缺列/缺行，底部固定哨兵值（自动）；
- **不要**在搬运函数里再自行 clamp（clamp 已在窗口计算里做完，重复会二次错位）。

### 9.5 输出行拆分的尾块

仅一维卷积（`actualWo<wout`）触发。此时 `fpMSize=curWo`、`fpDnNum=curHo`、`fpDstDnStride=wout`；段间步长用真实 `curM`；`outOff` 已是绝对拍平坐标，不要再叠加块基址。

### 9.6 K 尾与 N 尾（每 chunk 内）

```cpp
// K 尾：最后一轮 k 是真实尾长，但 L0 装载按 GK0 对齐
kL0MaxIter = CeilDiv(kTotalCur, kL0Chunk);
if (kl0 == kL0MaxIter-1) {
    curKAL0 = kTotalCur % kL0Chunk; if (curKAL0==0) curKAL0 = kL0Chunk; // ★ 整除取满块
    curK    = AlignB(curKAL0, GK0);                                     // L0 搬运用对齐长度
}
mmadParams.k = curKAL0;   // Mmad 用真实尾长

// N 尾
for (nOff=0; nOff<actualCo; nOff+=nL0) {
    curN = min(nL0, actualCo - nOff);
    curMmadN = AlignB(curN, GN0);     // Mmad 用对齐，nSize 用真实 curN
}
```

> **K 尾坑**：`kTotalCur % kL0Chunk == 0` 时不能把 `curKAL0` 取 0（会最后一轮空算/少算），必须回退成 `kL0Chunk`——这是 K 循环最常见的 off-by-one。
> **K 对齐坑**：`curK`（L0 搬运长度）对 `GK0` 对齐补零，但 `mmadParams.k` 必须是真实 `curKAL0`，否则把对齐补位也送去计算（读到未初始化/越界 L0）。

### 9.7 同步：单步组循环下事件必须平衡

HW 的组循环只跑一次，但处理器的「进组 arm / 组内 wait+re-arm / 出组 drain」必须严格配对。误把「按组数循环 arm」写成「按次 arm」，或让 `hasBias / nL0<nBL1` 分支少一次 re-arm，会残留未匹配的 flag → 下一次 launch 串 flag / hang。

### 9.8 尾块错误速查表

| 现象 | 根因 | 修法 |
|---|---|---|
| 尾核结果全 0 或读脏 | 空片未短路（actualHo=0 仍算 / batch 越界） | §9.1 分核阶段置 active/actualCo |
| 最后几行/列输出错位 | actualHo/actualWo 未 clamp | §9.2 |
| 行尾块 Mmad/回写越界 fault | curM 用满块 / 段间步长用对齐 curMAlign | §9.3、§7.3 |
| 带 pad 的尾块越界踩内存 | curHi 用 needHi 未用 hin-hiLoadOff clamp | §9.4 |
| 多行输出整体平移/串行 | dstNzMatrixStride 用了 GK0 而非 GK0Fmap | §6.3 |
| K 尾少算一轮 | curKAL0 整除时取 0 | §9.6 |
| 多行 NCHW 回写错列 | srcNzMatrixStride 用了 curMAlign | §7.3 |
| 第二个 case 起 hang | 组循环事件 arm/wait 不配对 | §9.7 |

---

## 10. 快速落地清单

1. **Host tiling**：产出 `batchDim/nDim/hoDim/woDim`（标准二维卷积 `woDim=1`）、`singleCoreCo/Ho/Wo`、`hoL0/woL0`、`hoL1/woL1`、`stride/dilation/kh/kw/pad*/hin/win/hout/wout`；`blockDim = batchDim*nDim*hoDim*woDim`（groups=1）。
2. **分核**：严格 batch→N→Ho→Wo 解码；五类空核短路；`actualHo/actualWo/actualCo` clamp；`actualM=actualHo*actualWo`。
3. **块窗口**：算 `curHi/curWi/padTop/padBottom/padLeft/padRight/hiStart/wiStart/orgWin`；`orgWin = curWi`（HW 特有）。
4. **chunk 迭代**：W 先走后回卷；tail clamp `curHo/curWo/curM/curMAlign`；`CalcHiWindow/CalcWiWindow` 负责窗口到底 clamp。
5. **搬入**：全宽单 Nd/Dn，窄窗逐行 Nd/Dn；`dstNzMatrixStride = curWi*GK0Fmap`。
6. **计算**：K 尾 `curKAL0` 真实、`curK` 对齐、整除回退满块；N 尾 `curN` 真实、`curMmadN` 对齐。
7. **搬出**：行拆分仅一维卷积；`fpMSize/fpDnNum/fpDstDnStride` 正确；`srcStride` 用 `curMAlign`，行拆分多段时 `srcNdStride/srcNzMatrixStride` 用真实 `curM`。
8. **同步**：单步组循环事件平衡；双缓冲按 L1 预算开关。
9. **验证**：至少覆盖「hoDim 不整除 hout」「nDim 不整除 cout」「带 pad 的边界块」「K 整除」「单/双缓冲」五类用例。

---

## 11. 与 M 模式的取舍

| 维度 | M 模式 | HW 模式 |
|---|---|---|
| 切分轴 | 拍平 `hout*wout` 的 M | H（+一维卷积的 W） |
| `orgWin` | 整行 `win` | 块 W 窗口宽（标准二维卷积因 woDim=1 仍=win） |
| 组轴 | 支持 groups>1 / groupOpt enlarge | 仅 groups==1（单步） |
| chunk 起始位置 | `mIdxStart%wout + mOff` | 流式=0；全载=`hoOff*wout+woOff` |
| 行拆分回写 | 不涉及（全宽） | 一维卷积（actualWo<wout）才涉及 |
| L1 高度预算 | `CeilDiv(chunkM-1,wout)` | `hoL0-1` |

选择建议：输出 H/W 有明显空间局部性、M 拍平会在行尾产生冗余搬运的场景优先 HW；需要 groups>1 / 大 M 连续区间的场景用 M 模式。二者共享处理器与叶子算子，切换成本主要在 Host tiling 与空间方案。

---

## 12. 迁移到自有工程的提示

本节帮助把上述范式映射到不同工程，避免照搬单一实现：

1. **命名映射**：空间方案、分块上下文、窗口/分块结构都是职责化命名；先在本工程定义等价的「分核 + 窗口 + chunk」三件套，再套算法。
2. **维度语义**：HW 下 `hoL0/woL0` 是「输出行数/列数」，`orgWin` 是块输入 W 窗口宽——这两处与 M 模式不同，先钉死语义再写公式。
3. **data 布局**：NHWC 用 Nd2Nz、NCHW 用 Dn2Nz；行步长按 **fmap 的 c0（`GK0Fmap`）**，不是权重 `GK0`。混合精度工程尤其要复核此点。
4. **回写契约**：`srcStride`（L0C 行距）= 对齐值；`srcNd/NzStride`（段间步长）= 真实 `curM`。这是与具体框架无关的硬件契约。
5. **尾块优先**：先把「空核 → 缺行核 → 行/列尾块 → 窗口到底 → K/N 尾 → 事件平衡」逐条打通，再谈性能；HW 模式的问题几乎都在边界。
6. **验证口径**：用小 shape 覆盖「维度不整除、带 pad、K 整除、单/双缓冲」组合，与 golden 逐元素比对；性能收益再以 profiling 复核。
