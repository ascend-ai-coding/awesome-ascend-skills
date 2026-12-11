# Ascend C Kernel 侧编码规范

```
<适用>
语言: C++
侧别: Kernel
默认启用: true

领域: true
触发: 必须触发
</适用>
```


## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| KERNEL-1 | 推荐使用 DataCopyPad，不推荐使用 DataCopy | 数据搬运 | 中 | [适用: Kernel] |
| KERNEL-2 | AllocTensor/FreeTensor 必须配对使用 | 内存管理 | 高 | [适用: Kernel] |
| KERNEL-3 | repeatTime 限制（≤255） | API限制 | 中 | [适用: Kernel] |
| KERNEL-4 | CrossCoreSetFlag/CrossCoreWaitFlag 必须配对对称 | 核间同步 | 高 | [适用: Kernel] |
| KERNEL-5 | 禁止写死硬件参数 | 性能优化 | 高 | [适用: Kernel] |
| KERNEL-6 | ASCENDC_TPL_ARGS_DECL 禁止包含算子数据类型 | TilingKey注册 | 高 | [适用: Kernel] |
| KERNEL-7 | Kernel 代码禁止使用 TILING_KEY_IS 宏 | Kernel派发 | 高 | [适用: Kernel] |
| KERNEL-8 | Kernel 文件禁止 _apt 后缀 | 命名规范 | 高 | [适用: Kernel] |
| KERNEL-9 | 核内同步推荐使用 Lock/Unlock，SetFlag/WaitFlag 不推荐使用 | 核内同步 | 中 | [适用: Kernel] |
| KERNEL-10 | SetFlag/WaitFlag 必须配对对称 | 核内同步 | 高 | [适用: Kernel] |
| KERNEL-11 | 禁止使用 PipeBarrier<PIPE_ALL> | 核内同步 | 中 | [适用: Kernel] |
| KERNEL-12 | 禁止使用 __VEC_SCOPE__，VF 任务必须以具名 VF 函数（__simd_vf__/__simt_vf__）+ asc_vf_call 实现 | API黑名单 | 高 | [适用: Kernel] |
| KERNEL-13 | 向量级 VF 函数实现内部禁止使用 if 分支判断 | 性能优化 | 高 | [适用: Kernel] |
| KERNEL-14 | 静态 Tensor 编程必须在核函数入口调用 InitSocState | API使用 | 高 | [适用: Kernel] |
| KERNEL-15 | 纯 SIMT / 静态 Tensor 编程路径不推荐定义 TPipe | 性能优化 | 低 | [适用: Kernel] |

---

## KERNEL-1: 推荐使用 DataCopyPad，不推荐使用 DataCopy

**严重级别**：中

### 问题描述

数据搬运（GM ↔ UB）推荐统一使用 `DataCopyPad`，**不推荐继续使用 `DataCopy`**：新增搬运代码一律使用 `DataCopyPad`。

不推荐 `DataCopy` 的机理（其参数约束天然易错）：

1. **硬性 32 字节对齐要求**：`DataCopy` 要求数据量必须 32 字节对齐，非对齐直接导致数据错误（无运行时保护）；`DataCopyPad` 通过 `padParams` 自动处理对齐与尾块填充
2. **blockLen 单位为 32 字节块数**：`DataCopy` 配套 `DataCopyParams` 的 `blockLen` 单位是 DataBlock（32 字节），而 `DataCopyPad` 配套 `DataCopyExtParams` 的 `blockLen` 单位是字节——同一结构体在不同 API 中语义不同，是最常见的混淆来源

`DataCopy` 的对齐要求（非对齐即数据错误）：

| 数据类型 | 对齐元素数 | 最小对齐字节数 |
|---------|-----------|--------------|
| half (2 bytes) | 16 | 32 |
| float (4 bytes) | 8 | 32 |
| int32_t (4 bytes) | 8 | 32 |

### 错误示例

```cpp
// ⚠️ 不推荐：DataCopy 需自行保证 32 字节对齐，且 blockLen 单位为 32 字节块数
AscendC::DataCopy(xLocal, xGm, 4);              // 4 个 float = 16 字节，非对齐 → 数据错误
DataCopyParams dp;
dp.blockLen = totalCount * sizeof(float) / 32;  // 单位为 32 字节块数，极易误写为字节数
dp.blockCount = 1;
DataCopy(dst, src, dp);
```

### 正确示例

```cpp
// ✅ 推荐：统一使用 DataCopyPad，自动处理对齐，blockLen 单位为字节
AscendC::DataCopyExtParams copyParams;
copyParams.blockLen = cols * sizeof(float);     // 单位：字节，语义直观
copyParams.blockCount = dealRowCount;
AscendC::DataCopyPad(xLocal, xGm, copyParams);

// ✅ 搬入需要尾块 padding 时配套 padParams
AscendC::DataCopyPadExtParams<float> padParams {false, 0, 0, 0};
AscendC::DataCopyPad(xLocal, xGm, copyParams, padParams);
```

### 注意事项

1. 本条总体为建议性规范（严重级别中）：存量已正确对齐的 `DataCopy` 可保留，建议在重构或功能迭代时逐步迁移，不强制整改
2. 例外升级：数据量不保证 32 字节对齐的调用（如尾块/非整块搬运）属**正确性缺陷**，不适用存量豁免——须立即整改

### 专属检视方法

**文档核实（前置）**：`DataCopy`、`DataCopyPad`——确认 DataCopy 对齐限制与 blockLen 单位、DataCopyPad 参数与 pad 机制。

**步骤1 — 定位**：`grep -nE '\bDataCopy\s*\(' {file}`（词边界天然排除 `DataCopyPad`）。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的 `DataCopy` 调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 意见输出**（FAIL + confidence HIGH，措辞为建议性）：
- problem_desc：使用 `DataCopy` 搬运数据——需硬性保证 32 字节对齐且 `blockLen` 单位为 32 字节块数，易错；推荐改用 `DataCopyPad`（自动处理对齐，单位为字节）
- fix_suggestion：按推荐示例给出 `DataCopyPad` 改写；若为存量已对齐代码，注明可保留、建议迭代时迁移
- **措辞升级**：若该调用数据量不保证 32 字节对齐（如尾块/非整块搬运），属正确性缺陷——意见中标注「非对齐将导致数据错误，须立即整改」

---

## KERNEL-2: AllocTensor/FreeTensor 必须配对使用

**严重级别**：高

### 问题描述

使用队列管理内存时，AllocTensor 和 FreeTensor 必须配对调用，否则会导致内存泄漏。

### 错误示例

```cpp
// ❌ 错误1：AllocTensor 后忘记 FreeTensor
AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
// ... 使用 xLocal
// 忘记 FreeTensor
```

```cpp
// ❌ 错误2：提前 return 绕过 FreeTensor
AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
AscendC::DataCopyPad(xLocal, xGm, copyParams, padParams);
if (isTailBlock) {
    return;  // ❌ xLocal 未 Free，inQueueX 槽位泄漏，后续 AllocTensor 阻塞
}
AscendC::Adds<float>(yLocal, xLocal, 1.0f, count);
inQueueX.FreeTensor(xLocal);
```

### 正确示例

```cpp
// ✅ 正确1：AllocTensor/FreeTensor 配对
AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
// ... 使用 xLocal
inQueueX.FreeTensor(xLocal);
```

```cpp
// ✅ 正确2：所有退出路径先释放再退出
AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
AscendC::DataCopyPad(xLocal, xGm, copyParams, padParams);
if (isTailBlock) {
    inQueueX.FreeTensor(xLocal);  // 提前退出前先 Free
    return;
}
AscendC::Adds<float>(yLocal, xLocal, 1.0f, count);
inQueueX.FreeTensor(xLocal);
```

### 注意事项

1. 勿误报标准三段式流水线：Free 的是 **DeQue 返回的变量**（如 `xIn`），而非 Alloc 时的变量名（`xLocal`）——两者为同一 buffer 槽位，属合法配对
2. 勿误报直接使用范式：`AllocTensor → 使用 → FreeTensor`，不经过 EnQue/DeQue，亦属合法配对
3. 释放时还需核对异步读写的完成条件。队列语义已保证读写完成前不会复用该槽位时，不要求额外增加手工等待；不能仅因源码中没有显式同步就判错。

### 专属检视方法

**文档核实（前置）**：`AllocTensor`、`FreeTensor`——确认内存管理配对要求。

**步骤1 — 定位**：`grep -n "AllocTensor\|FreeTensor" {file}`，记录每个调用点的行号、队列对象（如 `inQueueX`）与变量名（Alloc 的返回变量 / Free 的入参变量）。

**步骤2 — 范围过滤**：PR 模式仅保留 diff 新增/修改的调用点所在的函数/循环体（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全量进入步骤 3。

**步骤3 — 按队列分组核对**：将调用点按队列对象分组，核对同一循环体/阶段内 `AllocTensor → EnQue` 与 `DeQue → FreeTensor` 是否成组出现（两类合法配对形态见「注意事项」，勿误报）。

**步骤4 — 路径完备性检查**（核心，逐 Alloc 点执行）：从每个 `AllocTensor` 调用点沿代码向下，至其所在函数/循环体的**全部出口**（函数末尾、`return`、`break`、`continue`）逐路径核对：
1. **无绕过**：任何路径不得跳过该 tensor 的配对调用——提前退出路径漏 Free 泄漏队列槽位（后续 AllocTensor 阻塞），漏 EnQue 则对侧 DeQue 永久等待
2. **无重复释放**：同一路径不得对同一 tensor Free 两次（如分支内已 Free、分支外又统一 Free）
3. **队列一致**：FreeTensor 的队列对象必须与该 tensor 的 AllocTensor/DeQue 队列同一，跨队列 Free 属错误
4. **使用完成**：按实际槽位追踪全部异步读写，确认释放或后续分配不会使尚未完成的访问所用存储被覆盖。不同变量或切片可能指向同一槽位；应结合队列语义或有效同步证明最后一次使用结束后才复用，不能只检查调用是否成对。

**步骤5 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：指明具体缺陷路径与变量（如「xLocal（L120 Alloc）在 if (edgeCase) return（L128）路径下未 FreeTensor，inQueueX 槽位泄漏，后续 AllocTensor 将阻塞」）
- fix_suggestion：在提前退出路径补齐配对调用，或参照标准三段式流水线重构（CopyIn 段 Alloc+EnQue，使用段 DeQue+Free）

---

## KERNEL-3: repeatTime 限制（≤255）

**严重级别**：中

### 问题描述

向量计算类 API 的 **tensor 高维切分形态**（`mask + repeatTime + repeatParams`）中，`repeatTime` 参数类型为 `uint8_t`，**由于硬件限制不能超过 255**——矢量计算单元每次迭代读取连续 8 个 DataBlock（256Bytes）计算，repeatTime 表示迭代次数。

> **依据**（asc-devkit 官方文档 `SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.md`）：「由于硬件限制，repeatTime不能超过255」。

受影响参数与排除边界：

| API/参数 | 类型 | 上限 | 是否受 255 限制 |
|---------|------|------|---------------|
| 向量计算类 API 高维切分形态（`Add/Sub/Mul/Div/Exp/Sqrt/Cast/Duplicate/Compare/GatherMask` 等）的 `repeatTime`/`repeatTimes` 参数 | `uint8_t` | 255 | ✅ 是 |
| `DataCopy/DataCopyPad` 的 `blockCount` | `uint16_t` | 4095（取值范围 [0, 4095]） | ❌ 否 |
| `DataCopy/DataCopyPad` 的 `blockLen` | `uint16_t` | 65535（单位 DataBlock 32B） | ❌ 否 |

### 错误示例

```cpp
// ❌ 错误：repeatTime 计算值超过 255，按 uint8_t 静默截断——实际迭代次数错误
uint32_t repeatTime = CeilDiv(totalCount, elementsPerRepeat);   // 如 totalCount=510、elementsPerRepeat=1 → 510
AscendC::Add<T>(dstLocal, src0Local, src1Local, mask, repeatTime, repeatParams);
//                            ^^^^^^^^^ uint8_t 形参：510 截断为 254，仅完成一半计算且无任何报错
```

### 正确示例

优先使用**连续计算形态**（count 入参，`int32_t`），无 255 限制、无需手工分批：

```cpp
// ✅ 正确1：连续计算形态，count 为参与计算的元素个数（int32_t）
AscendC::Add<T>(dstLocal, src0Local, src1Local, count);
AscendC::Exp<T>(dstLocal, srcLocal, count);
```

必须使用高维切分形态时，repeatTime > 255 需分批调用：

```cpp
// ✅ 正确2：分批调用，每批 repeatTime ≤ 255
constexpr uint32_t MAX_REPEAT = 255;
uint32_t repeatTime = ...;
uint32_t fullBatches = repeatTime / MAX_REPEAT;
uint32_t remainder = repeatTime % MAX_REPEAT;

for (uint32_t i = 0; i < fullBatches; i++) {
    // 调用 API，repeatTime = MAX_REPEAT
}
if (remainder > 0) {
    // 调用 API，repeatTime = remainder
}
```

### 注意事项

1. repeatTime 超 255 **不触发任何报错**——按 `uint8_t` 静默截断为低位（如 510 → 254），实际迭代次数少于预期、缺陷隐蔽；检视时须对 `CeilDiv(totalCount, elementsPerRepeat)` 等计算来源推算上界后判定
2. 勿误报不受限参数：`DataCopy/DataCopyPad` 的 `blockCount`/`blockLen`（`uint16_t`，取值 [0,4095]/[0,65535]）不适用本条（参数边界见问题描述受影响表）

### 专属检视方法

**文档核实（前置）**：向量计算类 API（高维切分形态）——确认 repeatTime 参数类型与上限、count 形态可用性。

**步骤1 — 定位**：`grep -nE 'repeatTime|RepeatParams' {file}`，定位高维切分形态调用（`mask, repeatTime, repeatParams` 签名）。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 判定**：
1. repeatTime 实参是否可能超过 255（如由 `CeilDiv(totalCount, elementsPerRepeat)` 等计算得出，超过将按 `uint8_t` 截断，实际计算量错误）
2. 同一计算是否可直接改用连续计算形态（count 入参）替代
3. 排除不受限参数（`blockCount`/`blockLen`）——见「注意事项」第 2 条，勿误报

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：repeatTime 超过 255（硬件限制），按 uint8_t 截断导致实际迭代次数错误
- fix_suggestion：给出分批调用示例；若可用连续计算形态则建议直接改写为 count 入参

---

## KERNEL-4: CrossCoreSetFlag/CrossCoreWaitFlag 必须配对对称

**严重级别**：高

### 问题描述

多核算子中，Cube 核和 Vec 核通过 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 进行跨核同步。若 CrossCoreSetFlag 和 CrossCoreWaitFlag 不一一对应，或存在某条代码路径跳过了 CrossCoreSetFlag，对应的 CrossCoreWaitFlag 将永久阻塞，导致死锁。

配对要求：

1. **每个 CrossCoreWaitFlag 必须有且仅有一个对称的 CrossCoreSetFlag**
2. **所有能到达 CrossCoreWaitFlag 的代码路径，都必须能触发对应的 CrossCoreSetFlag**
3. **提前 return、条件分支不能跳过 CrossCoreSetFlag**

> **官方约束**（8.5.0）：
> - `CrossCoreSetFlag` 内部已被 Matmul 高阶 API 使用，**禁止二者混用**，否则有 flagId 冲突风险
> - **同一 flagId 计数器最多设置 15 次**

### 错误示例

```cpp
// ❌ 错误1：提前 return 跳过了 SetFlag
void ComputeMm1(...) {
    if (edgeCase) {
        return;  // Vec1 的 CrossCoreWaitFlag(syncC1V1) 永久等待 → 死锁！
    }
    // ... 正常计算 ...
    CrossCoreSetFlag(syncC1V1);  // 只有正常路径才执行
}
```

使用双缓冲时，常见 `(loop - 1) % N` 的计算。当 `loop` 为 `uint32_t` 且等于 0 时，`loop - 1` 会下溢为 `UINT32_MAX`，导致错误的 buffer 索引：

```cpp
// ❌ 错误2：loop=0 时 uint32_t 下溢
uint32_t inIdx = (info.loop - 1) % preLoadNum;
```

### 正确示例

三段式核间同步配对形态（Cube/Vec 两侧）：

```
Cube 侧                          Vec 侧
─────────────────────────────────────────────────
ComputeMm1 末尾:
  CrossCoreSetFlag(syncC1V1)  →  ComputeVec1 开头:
                                   CrossCoreWaitFlag(syncC1V1)  ✅

ComputeVec1 末尾:
  CrossCoreSetFlag(syncV1C2)  →  ComputeMm2 开头:
  ←  CrossCoreWaitFlag(syncV1C2)                              ✅

ComputeMm2 末尾:
  CrossCoreSetFlag(syncC2V2)  →  ComputeVec2 开头:
                                   CrossCoreWaitFlag(syncC2V2)  ✅
```

```cpp
// ✅ 正确1：所有路径都 SetFlag
void ComputeMm1(...) {
    if (edgeCase) {
        CrossCoreSetFlag(syncC1V1);  // 提前退出前必须 Set
        return;
    }
    // ... 正常计算 ...
    CrossCoreSetFlag(syncC1V1);
}
```

```cpp
// ✅ 正确2：首次迭代单独处理
if (info.isFirstIteration) {
    // 使用默认初始值，不读上一轮
} else {
    uint32_t inIdx = (info.loop - 1) % preLoadNum;  // loop >= 1，安全
}
```

### 注意事项

1. 本条仅覆盖核间同步（`CrossCore*` API，Cube/Vec 跨核）；核内 `SetFlag`/`WaitFlag` 配对正确性归 KERNEL-10，核内同步 Lock/Unlock 迁移建议归 KERNEL-9

### 专属检视方法

**文档核实（前置）**：`CrossCoreSetFlag`、`CrossCoreWaitFlag`——确认同步配对规则和提前退出风险。

**步骤1 — 定位**：`grep -nE 'CrossCore(Set|Wait)Flag' {file}`，记录行号、flag 变量名与所在函数（核间同步通常分处 Cube/Vec 两侧文件或函数）。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 配对核对**：
1. 列出所有 `CrossCoreSetFlag` 和 `CrossCoreWaitFlag` 调用，按 flag 变量名配对
2. 对每个 `CrossCoreSetFlag`，向上追踪是否存在 `if/return/break` 绕过它的路径
3. 检查是否有 `(loop - k) % N` 形式的 buffer 索引，确认 `loop < k` 时有保护分支
4. 检查是否同时调用了 Matmul 高阶 API（如 `Matmul`、`MatmulSimple`）
5. 统计同一 flagId 的 `CrossCoreSetFlag` 调用次数，确认不超过 15 次

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：指明不配对的 flag 变量、绕过路径与行号及后果（对侧 CrossCoreWaitFlag 永久阻塞 → 死锁）
- fix_suggestion：在所有提前退出路径补齐 CrossCoreSetFlag；Matmul 混用/flagId 超限场景给出整改说明

---

## KERNEL-5: 禁止写死硬件参数

**严重级别**：高

### 问题描述

核数、UB/Cache 等硬件参数随芯片代际变化，Kernel 侧写死会导致代码不可移植、跨代际运行出错。**代际可变参数禁止写死**；架构不变量（如 DataBlock 32B）也应以具名常量或系统 API 引用，禁止裸数字参与对齐计算。

硬件参数分类与判定：

| 类别 | 典型标识符 | 判定 |
|------|-----------|------|
| 核数 | coreNum/core_num、aicNum/aic_num、aivNum/aiv_num、blockDim（核数语义） | 代际可变，禁止写死 |
| UB 大小 | ubSize/UB_SIZE、ubSizeBytes、localMemSize/local_mem_size | 代际可变，禁止写死 |
| Block 粒度 | blockSize/BLOCK_SIZE（DataBlock 32B）、对齐字节数 | 架构不变量——须具名常量或 `GetDataBlockSizeInBytes()`，禁止裸 32 |
| 片上缓存 | l0aSize/l0bSize/l0cSize、l1Size/l1_size、l2Size、cacheSize | 代际可变，禁止写死 |

> **合法来源**：① Kernel 系统变量 API——`GetBlockNum()`（核总数）、`GetBlockIdx()`、`GetDataBlockSizeInBytes()`（DataBlock 大小）、`GetRuntimeUBSize()`/`GetUBSizeInBytes()`（UB 大小，**仅 950 系列支持**，其余代际返回 0）、`GetArchVersion()`；② TilingData 字段下发（Host 侧经 GetPlatformInfo 计算传递，其获取与校验归 HOST-3/HOST-4）。

### 错误示例

```cpp
// ❌ 错误1：写死核数（代际可变）
uint32_t blockDim = 24;                     // Ascend910B 核数，其他代际错误

// ❌ 错误2：写死 UB 大小（代际可变）
constexpr uint32_t UB_SIZE = 192 * 1024;    // 910B UB 规格，950 系列不同

// ❌ 错误3：写死 Cache/L1 大小（代际可变）
constexpr uint32_t L1_SIZE = 512 * 1024;

// ❌ 错误4：裸 32 参与 Block 对齐计算（架构不变量也不得裸写）
uint32_t blockNum = totalBytes / 32;
```

### 正确示例

```cpp
// ✅ 核数：系统 API 动态获取
uint32_t blockDim = static_cast<uint32_t>(AscendC::GetBlockNum());

// ✅ Block 粒度：系统 API 或具名常量
constexpr uint32_t BLOCK_SIZE = AscendC::GetDataBlockSizeInBytes();  // DataBlock 32B

// ✅ UB 大小：950 系列用系统 API（官方示例形态，按 UB 容量计算 tile）
if (totalLength > AscendC::GetRuntimeUBSize() / sizeof(half) / 2) {
    tileLength = AscendC::GetRuntimeUBSize() / sizeof(half) / 2;
} else {
    tileLength = totalLength;
}
// 其余代际：由 Host 侧经 GetPlatformInfo 计算后写入 TilingData 字段下发（见 HOST-3/HOST-4）
uint32_t ubSize = tilingData.ubSize;
```

### 注意事项

1. 分工边界：本条仅在数值命中硬件规格时报出——Host 侧 platform 参数的获取与校验归 HOST-3/HOST-4；通用裸数字风格问题（数值与任何代际硬件规格无关）归 GEN-4.2

### 专属检视方法

**文档核实（前置）**：系统变量 API（`GetBlockNum`/`GetDataBlockSizeInBytes`/`GetRuntimeUBSize` 等）+ 目标代际硬件规格——确认代际核数/UB/L1/L2 值、GetRuntimeUBSize 等的代际支持范围。

**步骤1 — 候选定位（保召回）**：
- 名称信号：`grep -inE 'core[_]?num|aic[_]?num|aiv[_]?num|ub[_]?(size|len|bytes)|local.?mem|unified.?buf|block[_]?size|l0[abc]?[_]?size|l1[_]?size|l2[_]?size|cache[_]?size' {file}`
- 数值信号：`grep -nE '=\s*[0-9]+\s*\*\s*1024' {file}`（KB/MB 换算形态）；典型核数值（20/24/26/32/40/48/50 等）赋给核数语义变量
- Read 代码概要「常量清单」表（常量/值/行号/用途），与上述 grep 结果合并去重

**步骤2 — 代际值表比对（判别核心）**：从 API 预研报告/代码概要「芯片架构参数」表确认目标代际；缺失时用 `/npu-arch` skill 查询该代际核数、UB/L1/L2 大小、对齐要求。候选常量值（含 1024 换算）等于目标代际硬件值 → 强违规证据；等于其他代际规格值 → 同样违规（跨代际写死，不可移植）；与任何代际硬件规格无关 → 进入步骤 3 用途判定。

**步骤3 — 用途与来源判定（消误报）**：
- 违规：裸常量/宏直接用作 `pipe.InitBuffer` 大小、blockDim、循环切分边界、对齐计算，且数值命中硬件规格
- 豁免：值来自 `tilingData.*` 字段读取（概要「TilingData 值域溯源」表佐证）；来自系统 API 返回值；DataBlock 32B 的**具名**常量；`sizeof(T)` 参与的换算
- 边界排除——见「注意事项」第 1 条（勿跨条款误报）

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：指明参数类别（核数/UB/Block/Cache）、写死值与目标代际实际值的差异、不可移植影响
- fix_suggestion：三选一——改用系统 API（注明 GetRuntimeUBSize 等的代际支持范围）/ 经 TilingData 字段由 Host 下发 / 架构不变量改为具名 constexpr 并注释架构依据

---

## KERNEL-6: ASCENDC_TPL_ARGS_DECL 禁止包含算子数据类型

**严重级别**：高

### 问题描述

`ASCENDC_TPL_ARGS_DECL` 宏中直接使用 `ASCENDC_TPL_DTYPE_DECL` 或 `ASCENDC_TPL_DATATYPE_DECL` 声明算子数据类型（fp16、bf16、fp32 等），会使得数据类型的枚举值直接暴露为 TilingKey 枚举组合。这违反 TilingKey 不耦合算子语义类型的设计原则。正确做法是将 dtype 差异编码为整型 TilingKey（如 `schMode`），由 Host 侧 `ChooseTilingKey` 统一决策和派发。

### 错误示例

```
optim/apply_rms_prop/op_kernel/arch35/apply_rms_prop_tiling_key.h
activation/relu6/op_kernel/arch35/relu6_tiling_key.h
activation/gelu_v2/op_kernel/arch35/gelu_v2_struct.h
optim/apply_adamax/op_kernel/arch35/apply_adamax_tiling_key.h
loss/sigmoid_cross_entropy_with_logits/op_kernel/arch35/sigmoid_cross_entropy_with_logits_struct.h
```

```cpp
// ❌ 错误1: ASCENDC_TPL_DATATYPE_DECL 直接声明 fp16/fp32/bf16 作为 TilingKey（relu6_tiling_key.h）
ASCENDC_TPL_ARGS_DECL(Relu6,
    ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT16, C_DT_FLOAT, C_DT_INT32, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

// ❌ 错误2: ASCENDC_TPL_DTYPE_DECL 直接声明 fp16/bf16/fp32 作为 TilingKey（sigmoid_cross_entropy_with_logits_struct.h）
ASCENDC_TPL_ARGS_DECL(SigmoidCrossEntropyWithLogits,
    ASCENDC_TPL_DTYPE_DECL(dType, TPL_FP16, TPL_BF16, TPL_FP32)
);

// ❌ 错误3: ASCENDC_TPL_DATATYPE_DECL 绑定输入0的 dtype（apply_rms_prop_tiling_key.h）
ASCENDC_TPL_ARGS_DECL(ApplyRmsProp,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1)
);
```

### 正确示例

```
pooling/adaptive_avg_pool2d/op_kernel/arch35/adaptive_avg_pool2d_struct.h
pooling/max_pool_grad/op_kernel/arch35/max_pool_grad_struct.h
pooling/avg_pool_v2_grad/op_kernel/arch35/avg_pool_v2_grad_tiling_key.h
pooling/adaptive_pool3d_common/op_kernel/arch35/adaptive_pool3d_tiling_struct.h
```

```cpp
// ✅ 正确1: 全部用 ASCENDC_TPL_UINT_DECL 整型编码，无 dtype 声明
// （pooling/adaptive_avg_pool2d/op_kernel/arch35/adaptive_avg_pool2d_struct.h）
#define TPL_INT32_UINT32 0
#define TPL_INT64_UINT64 1
#define TPL_SMALL_KERNEL 0
#define TPL_BIG_KERNEL 1
#define TPL_SIMT_KERNEL 2
ASCENDC_TPL_ARGS_DECL(AdaptiveAvgPool2d,
    ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, 2, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL, TPL_BIG_KERNEL, TPL_SIMT_KERNEL),
    ASCENDC_TPL_UINT_DECL(DTYPE_MODE, 3, ASCENDC_TPL_UI_LIST, TPL_INT32_UINT32, TPL_INT64_UINT64),
    ASCENDC_TPL_UINT_DECL(NC_FACTOR, 1, ASCENDC_TPL_UI_LIST, TPL_NC_FACTOR_64, TPL_NC_FACTOR_128),
    ASCENDC_TPL_UINT_DECL(BIG_KERNEL_COPY_MODE, 1, ASCENDC_TPL_UI_LIST, TPL_BIG_KERNEL_NDDMA, TPL_BIG_KERNEL_COPYPAD),
);

// ✅ 正确2: 仅有 ASCENDC_TPL_UINT_DECL，无任何 dtype 声明（max_pool_grad_struct.h）
// op_kernel/arch35/max_pool_grad_struct.h ✅ 全部用 UINT
```

### 注意事项

1. 豁免：`ASCENDC_TPL_DTYPE_DECL` 用于**索引/中间类型**（如 `INDEX_DTYPE: TPL_INT32, TPL_INT64`）仍允许出现——本条仅拦截**算子运算数据类型**（fp16/bf16/fp32/int8 等）的声明

### 专属检视方法

```bash
# 1. 在 tiling_key 文件中查找 ASCENDC_TPL_DTYPE_DECL 或 ASCENDC_TPL_DATATYPE_DECL
grep -n "ASCENDC_TPL_DTYPE_DECL\|ASCENDC_TPL_DATATYPE_DECL" op_kernel/**/*tiling_key*.h op_kernel/**/*struct*.h 2>/dev/null

# 2. 对命中条目逐一判断是否属于算子运算数据类型（排除 INDEX_DTYPE 等索引类型）
# 3. 同时检查 ASCENDC_TPL_SEL 中是否有对应的 ASCENDC_TPL_DTYPE_SEL / ASCENDC_TPL_DATATYPE_SEL
```

**逐步检视**：
1. 在 `tiling_key.h` / `struct.h` 中找到所有 `ASCENDC_TPL_ARGS_DECL` 宏
2. 检查其参数列表中是否有 `ASCENDC_TPL_DTYPE_DECL(...)` 或 `ASCENDC_TPL_DATATYPE_DECL(...)`
3. 检查 `ASCENDC_TPL_SEL` 中是否使用 `ASCENDC_TPL_DTYPE_SEL` / `ASCENDC_TPL_DATATYPE_SEL`——选择器展开数据类型枚举组合同样违规
4. 对命中的条目判断：声明的类型值是否包含 fp16/bf16/fp32/int8 等**算子运算数据类型**——若是则为违规
5. 排除 `INDEX_DTYPE: TPL_INT32, TPL_INT64` 等索引/中间类型定义（豁免见「注意事项」第 1 条）

---

## KERNEL-7: Kernel 代码禁止使用 TILING_KEY_IS 宏

**严重级别**：高

### 问题描述

Kernel 入口函数（`op_kernel/*.cpp`）中使用 `TILING_KEY_IS(N)` 宏按硬编码的 TilingKey 数值分支选择不同实现路径，直接耦合了 Kernel 实现与具体 TilingKey 值。正确做法是通过模板参数（如 `uint32_t schMode`）利用 `if constexpr` 实现编译期分支派发，Kernel 逻辑不感知 TilingKey 具体数值。

### 错误示例

```
pooling/max_pool_with_argmax/op_kernel/max_pool_with_argmax.cpp
pooling/max_pool_v3/op_kernel/max_pool_v3_apt.cpp
pooling/avg_pool_v2/op_kernel/avg_pool_v2_apt.cpp
quant/dynamic_quant_v2/op_kernel/dynamic_quant_v2.cpp
quant/flat_quant/op_kernel/flat_quant.cpp
rnn/single_layer_lstm_grad/op_kernel/single_layer_lstm_grad.cpp
```

```cpp
// ❌ 错误1: 大量硬编码宏常量的 TILING_KEY_IS 分支（max_pool_with_argmax.cpp）
#define MAX_POOL_WITH_ARGMAX_TILING_KEY_NHWC_BIG_C 800001
#define MAX_POOL_WITH_ARGMAX_TILING_KEY_NHWC_BIG_C_PAD 800002
// ...
__global__ __aicore__ void max_pool_with_argmax(GM_ADDR x, GM_ADDR y, GM_ADDR argmax,
                                                GM_ADDR workspace, GM_ADDR tiling)
{
    if (TILING_KEY_IS(MAX_POOL_WITH_ARGMAX_TILING_KEY_NHWC_BIG_C)) {        // ❌
        // ...
    } else if (TILING_KEY_IS(MAX_POOL_WITH_ARGMAX_TILING_KEY_NHWC_BIG_C_PAD)) {  // ❌
        // ...
    } else if (TILING_KEY_IS(MAX_POOL_WITH_ARGMAX_TILING_KEY_NHWC_BIG_C_NANPROP)) {  // ❌
        // ...
    }
    // ... 更多 TILING_KEY_IS 分支
}

// ❌ 错误2: 在 Kernel 中使用 TILING_KEY_IS 按硬编码数值分支（quant/flat_quant.cpp）
__global__ __aicore__ void flat_quant(...)
{
    if (TILING_KEY_IS(1)) {                    // ❌
        // ...
    } else if (TILING_KEY_IS(2)) {             // ❌
        // ...
    } else if (TILING_KEY_IS(3)) {             // ❌
        // ...
    }
}

// ❌ 错误3: LSTM grad 中大量 TILING_KEY_IS 硬编码组合（rnn/single_layer_lstm_grad.cpp）
__global__ __aicore__ void single_layer_lstm_grad(...)
{
    if (TILING_KEY_IS(0)) {                    // ❌
    } else if (TILING_KEY_IS(1)) {             // ❌
    } else if (TILING_KEY_IS(10)) {            // ❌
    } // ... 更多分支
}
```

### 正确示例

```
pooling/max_pool_grad/op_kernel/max_pool_grad.cpp
conv/conv3d_transpose_v2/op_kernel/conv3d_transpose_v2.cpp
conv/quant_conv3d/op_kernel/quant_conv3d.cpp
pooling/max_pool3d_grad/op_kernel/max_pool3d_grad.cpp
conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2.cpp
```

```cpp
// ✅ 正确1: 使用模板参数 + if constexpr 编译期分支（max_pool_grad.cpp）
// Kernel 通过模板参数 KERNEL_MODE/FORMAT/INDICES_DTYPE 做编译期分支，无 TILING_KEY_IS
template <
    uint64_t KERNEL_MODE = TPL_SIMT_KERNEL, uint64_t FORMAT = TPL_NCHW_FORMAT,
    uint64_t INDICES_DTYPE = TPL_INT32, uint64_t IS_CHECK_RANGE = TPL_NO_CHECK_RANGE>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);

    if constexpr (KERNEL_MODE == TPL_SIMT_KERNEL) {            // ✅ 模板参数编译期分支
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        // ...
    }
}

// ✅ 正确2: 模板参数分支，无 TILING_KEY_IS（conv3d_transpose_v2.cpp）
__global__ __aicore__ void conv3d_transpose_v2(GM_ADDR x, GM_ADDR filter, GM_ADDR y, ...)
{
    // ...
    if constexpr (FORMAT_Y == FORMAT_NCDHW) {                 // ✅ 模板参数编译期分支
        // ...
    }
}

// ✅ 正确3: 模板参数直接传入，无 TILING_KEY_IS（quant_conv3d.cpp）
__global__ __aicore__ void quant_conv3d(GM_ADDR x, GM_ADDR filter, ...)
{
    // ...
    if constexpr (GroupType == CONV_GROUP_TYPE_NORMAL_CONV) {  // ✅
        // ...
    }
}
```

### 注意事项

1. 豁免：`op_host/` 目录（tiling 侧）允许使用 `TILING_KEY_IS`——本条仅拦截 Kernel 入口函数（`op_kernel/*.cpp`）中的使用

### 专属检视方法

```bash
# 1. 在 Kernel 源文件中查找 TILING_KEY_IS
grep -rn "TILING_KEY_IS(" op_kernel/*.cpp op_kernel/**/*.cpp 2>/dev/null

# 2. 确认命中文件为 Kernel 入口函数（包含 __global__ __aicore__ 的 .cpp）
# 3. 排除 op_host 目录下的文件（tiling 代码使用 TILING_KEY_IS 是合理的）
```

**逐步检视**：
1. 在 `op_kernel/` 目录下搜索 `TILING_KEY_IS(` 的所有出现
2. 排除 `op_host/` 目录下的文件——见「注意事项」第 1 条
3. 检查 Kernel 入口函数是否改用 `if constexpr (schMode == ...)` 基于模板参数编译期分支
4. 若 Kernel 仅做简单透传无分支，检查模板参数是否为 `uint32_t schMode` 或 `ASCENDC_TPL_KERNEL_TYPE`

---

## KERNEL-8: Kernel 文件禁止 _apt 后缀

**严重级别**：高

### 问题描述

`op_kernel/` 下的 Kernel 入口文件应使用标准命名 `xxx.cpp`，禁止添加 `_apt` 后缀（如 `xxx_apt.cpp`）。`_apt` 后缀源自 Adaptive Tiling Pattern 的旧写法，现已不推荐使用。Kernel 入口文件命名为 `{op_name}.cpp` 即可，无需额外后缀。

### 错误示例

```
pooling/avg_pool_v2/op_kernel/avg_pool_v2_apt.cpp
pooling/max_pool_v2/op_kernel/max_pool_v2_apt.cpp
pooling/max_pool_v3/op_kernel/max_pool_v3_apt.cpp
pooling/avg_pool/op_kernel/avg_pool_apt.cpp
pooling/avg_pool3_d/op_kernel/avg_pool3_d_apt.cpp
pooling/avg_pool_grad/op_kernel/avg_pool_grad_apt.cpp
pooling/adaptive_avg_pool2d/op_kernel/adaptive_avg_pool2d_apt.cpp
pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_apt.cpp
conv/deformable_offsets/op_kernel/deformable_offsets_apt.cpp
quant/dynamic_quant_v2/op_kernel/dynamic_quant_v2_apt.cpp
```

```cpp
// ❌ 错误1: 文件名带 _apt 后缀（avg_pool_v2_apt.cpp）
// 文件路径: pooling/avg_pool_v2/op_kernel/avg_pool_v2_apt.cpp

// ❌ 错误2: 文件名带 _apt 后缀（avg_pool_apt.cpp）
// 文件路径: pooling/avg_pool/op_kernel/avg_pool_apt.cpp

// ❌ 错误3: 文件名带 _apt 后缀（avg_pool3_d_apt.cpp）
// 文件路径: pooling/avg_pool3_d/op_kernel/avg_pool3_d_apt.cpp
// 注意: 同目录下 avg_pool3_d.cpp 是正例 ✅
```

### 正确示例

```
pooling/max_pool_grad/op_kernel/max_pool_grad.cpp
pooling/avg_pool3_d/op_kernel/avg_pool3_d.cpp
pooling/max_pool_with_argmax/op_kernel/max_pool_with_argmax.cpp
pooling/max_pool_grad_with_argmax/op_kernel/max_pool_grad_with_argmax.cpp
pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d.cpp
conv/quant_conv3d/op_kernel/quant_conv3d.cpp
```

```cpp
// ✅ 正确1: 标准命名，无需 _apt 后缀
// pooling/avg_pool3_d/op_kernel/avg_pool3_d.cpp ✅
// pooling/max_pool_grad/op_kernel/max_pool_grad.cpp ✅
// pooling/max_pool_with_argmax/op_kernel/max_pool_with_argmax.cpp ✅
```

### 注意事项

1. 排除：ops-transformer 仓暂不遵守此规则——该仓的 `*_apt.cpp` 文件不判违规

### 专属检视方法

```bash
# 1. 在 op_kernel 目录下搜索 _apt 后缀文件
find . -path '*/op_kernel/*_apt.cpp' ! -path '*/tests/*' 2>/dev/null

# 2. 排除 ops-transformer 仓的文件
```

**逐步检视**：
1. 在 `op_kernel/` 目录下搜索文件名含 `_apt.cpp` 的文件
2. 检查文件是否在 ops-transformer 仓中——见「注意事项」第 1 条
3. 对非 ops-transformer 的 `_apt.cpp` 文件标记为违规

---

## KERNEL-9: 核内同步推荐使用 Lock/Unlock，SetFlag/WaitFlag 不推荐使用

**严重级别**：中

### 问题描述

Ascend 950PR/950DT 起提供 Mutex 机制（`AscendC::Mutex::Lock` / `AscendC::Mutex::Unlock`，头文件 `basic_api/kernel_common.h`）实现核内多流水同步，**新代码推荐优先使用 Lock/Unlock**。`SetFlag/WaitFlag` 为 ISASI 类别接口（不能保证跨硬件版本兼容），**不推荐继续使用，但非禁止**——存量代码可保留，建议在重构或功能迭代时逐步迁移。

> **代际门控（重要）**：Lock/Unlock 仅 Ascend 950PR/950DT 支持（A3/A2/310B/310P/910 等均不支持）。仅当目标代际为 950 时本条报出迁移建议；其余代际 SetFlag/WaitFlag 为可用选择，本条 PASS 并注明「该代际不支持 Lock/Unlock，SetFlag/WaitFlag 可继续使用」。

**迁移价值**（SetFlag/WaitFlag 的典型陷阱）：

| 陷阱 | 来源 |
|------|------|
| 提前 return 路径漏 WaitFlag，event token 永久占用 | ops-transformer PR#4021 |
| 多事件共用同一 eventID，同步信号互相覆盖 | ops-transformer PR#8802 |
| SetFlag 与 WaitFlag 模板参数/事件 ID 不匹配引发 timeout | 官方约束 |
| 相同流水+相同 eventID 连续 SetFlag 属未定义行为，再执行 `PipeBarrier<PIPE_ALL>` 会卡死 | 官方约束 |

### 错误示例

```cpp
// ⚠️ 不推荐（仅 950 代际）：核内 MTE2→V 流水同步使用 SetFlag/WaitFlag
AscendC::DataCopy(xLocal, srcGm[tile * TILE_LEN], TILE_LEN);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);   // ⚠️ 建议迁移至 Lock/Unlock
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
AscendC::Add(zLocal, xLocal, yLocal, TILE_LEN);
```

### 正确示例

```cpp
// ✅ 950 代际：Mutex 三段流水同步（MTE2 搬入 → V 计算 → MTE3 搬出）
uint8_t mutexId = AscendC::AllocMutexID();   // TPipe-TQue 框架范式必须申请/释放
AscendC::Mutex::Lock<PIPE_MTE2>(mutexId);    // 搬入段
AscendC::DataCopy(xLocal, srcGm[tile * TILE_LEN], TILE_LEN);
AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId);

AscendC::Mutex::Lock<PIPE_V>(mutexId);       // 计算段（等待对应搬入完成）
AscendC::Add(zLocal, xLocal, yLocal, TILE_LEN);
AscendC::Mutex::Unlock<PIPE_V>(mutexId);

AscendC::Mutex::Lock<PIPE_MTE3>(mutexId);    // 搬出段
AscendC::DataCopy(dstGm[tile * TILE_LEN], zLocal, TILE_LEN);
AscendC::Mutex::Unlock<PIPE_MTE3>(mutexId);
AscendC::ReleaseMutexID(mutexId);
```

### 注意事项

1. Lock 与 Unlock 必须严格成对使用，pipe 与 id 完全一致，Unlock 必须在 Lock 之后，否则未定义行为
2. 相同 id 的 Lock/Unlock 不得嵌套使用（无论 pipe 是否相同）
3. 相同 id+pipe 的两对连续 Lock/Unlock **不能**实现单流水内指令间同步——单流水内同步使用 `PipeBarrier`
4. MutexID 管理：TPipe-TQue 框架范式必须通过 `AllocMutexID`/`ReleaseMutexID` 申请释放；静态 Tensor 范式可自行管理（建议使用 0-27，28-31 系统预留）。自行管理时**不得**与 `TPipe`/`TBufPool`/`TQue`/`TQueBind` 的 InitBuffer/AllocTensor/FreeTensor/EnQue/DeQue 等资源管理接口同时使用（MutexID 冲突导致未定义行为）

### 专属检视方法

**文档核实（前置）**：`SetFlag/WaitFlag`、`Mutex::Lock/Unlock`——确认目标代际 Lock/Unlock 支持情况与 Mutex 约束。

**步骤1 — 代际确认**：从 API 预研报告/代码概要「芯片架构参数」确认目标代际。非 950 代际 → 本条 PASS，注明「该代际不支持 Lock/Unlock，SetFlag/WaitFlag 可继续使用」。

**步骤2 — 定位**：`grep -nE '\b(SetFlag|WaitFlag)\s*<' {file}`（词边界天然排除 `CrossCoreSetFlag`/`CrossCoreWaitFlag`——核间同步归 KERNEL-4，本条不涉及）。

**步骤3 — 范围过滤**：PR 模式仅报 diff 新增/修改的 SetFlag/WaitFlag 调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤4 — 意见输出**（FAIL + confidence HIGH，措辞为建议性）：
- problem_desc：核内同步使用 SetFlag/WaitFlag（ISASI 类别，不保证跨硬件兼容）；目标代际为 950，已提供 Lock/Unlock，**不推荐继续使用，建议迁移（非强制，存量代码可保留）**
- fix_suggestion：按正确示例给出 Lock/Unlock 改写，并提示注意事项 1-4
- **去重**：若该调用点已由 KERNEL-10 报出 SetFlag/WaitFlag 配对缺陷，本条跳过（整改缺陷时顺带迁移），避免同一位置重复意见

---

## KERNEL-10: SetFlag/WaitFlag 必须配对对称

**严重级别**：高

### 问题描述

核内多流水同步（如 MTE2→V、V→MTE3）使用 `SetFlag`/`WaitFlag`（`HardEvent` 模板参数 + eventID）时，二者必须严格配对对称，否则死锁、timeout 或未定义行为。

**核心陷阱**：

| 陷阱 | 后果 | 来源 |
|------|------|------|
| 提前 return/break 路径漏 WaitFlag | event token 永久占用 | ops-transformer PR#4021 |
| 多事件共用同一 eventID | 同步信号互相覆盖 | ops-transformer PR#8802 |
| SetFlag 与 WaitFlag 模板参数（HardEvent）/eventID 不匹配 | timeout/死锁 | 官方约束 |
| 相同流水+相同 eventID 连续 SetFlag | 未定义行为（再执行 `PipeBarrier<PIPE_ALL>` 会卡死） | 官方约束 |

### 错误示例

```cpp
// ❌ 错误1：提前 return 跳过 WaitFlag，event token 永久占用
AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIdVToMte2);
if (edgeCase) {
    return;  // ❌ 未执行配对的 WaitFlag，event token 永久占用
}
AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIdVToMte2);

// ❌ 错误2：多个同步事件共用同一 eventID，信号互相覆盖
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);   // 事件 A：数据 A 就绪
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
// ... 另一同步事件 B 复用同一 EVENT_ID0：
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);   // ❌ 与事件 A 共用 ID，配对关系被破坏

// ❌ 错误3：SetFlag 与 WaitFlag 模板参数不匹配
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);  // ❌ HardEvent 不匹配 → timeout
```

### 正确示例

```cpp
// ✅ 正确：Set/Wait 模板参数与 eventID 一致、所有路径成对，用毕释放 eventID
event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
AscendC::DataCopy(xLocal, srcGm[tile * TILE_LEN], TILE_LEN);
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIdMte2ToV);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIdMte2ToV);
AscendC::Add(zLocal, xLocal, yLocal, TILE_LEN);
GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_V>(eventIdMte2ToV);
```

### 注意事项

1. 分工边界：本条管核内 `SetFlag`/`WaitFlag` 配对**正确性**（全代际）；核间 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 配对归 KERNEL-4；950 代际 Lock/Unlock 迁移建议归 KERNEL-9
2. eventID 生命周期（次要）：经 `AllocEventID` 申请的 eventID 须在同步完成后 `ReleaseEventID` 释放（对应步骤 3 检查 6）

### 专属检视方法

**文档核实（前置）**：`SetFlag/WaitFlag`——确认 HardEvent 模板参数与 eventID 配对约束、连续 SetFlag 限制。

**步骤1 — 定位**：`grep -nE '\b(SetFlag|WaitFlag)\s*<' {file}`（词边界天然排除 `CrossCoreSetFlag`/`CrossCoreWaitFlag`——核间同步归 KERNEL-4）。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的 SetFlag/WaitFlag 调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 配对核对**：
1. 按 `HardEvent` 模板参数 + eventID 将 Set/Wait 配对——模板参数或 eventID 不一致即 FAIL
2. 对每个 `WaitFlag` 向上追踪：是否存在绕过配对 `SetFlag` 的路径（if/return/break/continue）→ 死锁
3. 对每个 `SetFlag` 向下追踪：是否存在跳过配对 `WaitFlag` 的路径 → event token 永久占用
4. 检查多个同步事件是否共用同一 eventID → 信号互相覆盖
5. 检查相同流水+相同 eventID 是否连续 `SetFlag` 两次 → 未定义行为
6. （次要）`AllocEventID`/`ReleaseEventID` 是否配对释放

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：指明不配对的调用点、eventID、路径与行号及后果（死锁 / token 占用 / 信号覆盖 / UB）
- fix_suggestion：补齐配对调用、改用独立 eventID；950 代际可顺带提示迁移 Lock/Unlock（见 KERNEL-9）

---

## KERNEL-11: 禁止使用 PipeBarrier<PIPE_ALL>

**严重级别**：中

### 问题描述

`PipeBarrier<PIPE_ALL>()` 会阻塞**所有流水线**中所有先前提交的指令，粒度过粗、打断流水并行、影响执行效率。禁止使用；应按依赖关系选择细粒度同步或队列机制。

> **官方约束**（asc-devkit `SIMD-API/basic_api/sync_control/intra_core_sync/PipeBarrier_ISASI.md`）：「`PipeBarrier<PIPE_ALL>()`会等待所有流水线中所有先前提交的接口完成，这会对性能产生影响。若仅阻塞单条流水线即可解决问题，应避免随意调用`PipeBarrier<PIPE_ALL>()`。」

### 错误示例

```cpp
// ❌ 禁止：本段仅 V 流水内依赖，PIPE_ALL 会阻塞所有流水
AscendC::Adds<T>(xLocal, xLocal, 1.0f, count);
AscendC::PipeBarrier<PIPE_ALL>();   // 应改为 PipeBarrier<PIPE_V>()
AscendC::Mul<T>(yLocal, xLocal, val, count);

// ❌ 禁止：DataCopyPad 后接 Cast，只需 MTE2→V 同步
DataCopyPad(castLocal, gradOutputGM[...], gParams, {false, 0, 0, 0});
AscendC::PipeBarrier<PIPE_ALL>();   // 打断其它流水，影响执行效率
Cast(...);
```

### 正确示例

同步场景与替代方案：

| 同步场景 | 正确做法 |
|---------|---------|
| 单流水内指令依赖（如连续 Vector 计算） | `PipeBarrier<PIPE_V>()`；开启 cce-auto-sync 编译选项时由编译器自动插入、950 系列 PIPE_V 间由硬件保序（无需手动） |
| DataCopy 目的地址重叠（GM） | `PipeBarrier<PIPE_MTE3>()` 串行化搬出流水 |
| DataCopy 目的地址重叠（UB） | `PipeBarrier<PIPE_MTE2>()` 串行化搬入流水 |
| 跨流水依赖（MTE2→V、V→MTE3） | EnQue/DeQue 队列同步或 SetFlag/WaitFlag（KERNEL-10）；950 代际可用 Mutex Lock/Unlock（KERNEL-9） |

```cpp
// ✅ 正确：细粒度同步（单流水内依赖）
AscendC::Adds<T>(xLocal, xLocal, 1.0f, count);
AscendC::PipeBarrier<PIPE_V>();     // 仅阻塞 V 流水
AscendC::Mul<T>(yLocal, xLocal, val, count);

// ✅ 正确：队列同步（跨流水依赖）
AscendC::DataCopyPad(xLocal, xGm, copyParams, padParams);
inQueueX.EnQue(xLocal);             // 标记就绪
auto xIn = inQueueX.DeQue<T>();     // 阻塞等待 MTE2 完成
```

### 注意事项

1. 分工边界：本条管 PIPE_ALL 粒度禁止（其他以 PIPE_ALL 为模板参数的同步调用同此原则）；核内同步 Lock/Unlock 迁移建议归 KERNEL-9，SetFlag/WaitFlag 配对归 KERNEL-10，核间 CrossCore 同步归 KERNEL-4
2. 细粒度豁免：细粒度（如 `PIPE_V`）冗余 Barrier 属防御性编程，不告警

### 专属检视方法

**文档核实（前置）**：`PipeBarrier`（PIPE_ALL）——确认 PIPE_ALL 性能约束与各流水类型（PIPE_V/PIPE_MTE2/PIPE_MTE3）适用场景。

**步骤1 — 定位**：`grep -n 'PIPE_ALL' {file}`，命中即存在 PIPE_ALL 粒度同步（以 `PipeBarrier<PIPE_ALL>()` 为主要形态）。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 判定**：命中即 FAIL，无场景豁免；确需全流水阻塞的极端场景，要求作者注释说明依据并提请人工复核。同时识别该位置的依赖类型（单流水内/地址重叠串行化/跨流水），选择对应替代方案。

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：使用 `PipeBarrier<PIPE_ALL>()` 阻塞所有流水（官方文档明示性能影响，应避免），打断流水并行、影响执行效率
- fix_suggestion：按正确示例中的替代方案表改写——单流水内依赖用细粒度 PipeBarrier（PIPE_V/PIPE_MTE2/PIPE_MTE3），跨流水依赖用 EnQue/DeQue 队列同步或事件/互斥锁同步

---

## KERNEL-12: 禁止使用 __VEC_SCOPE__，VF 任务必须以具名 VF 函数（__simd_vf__/__simt_vf__）+ asc_vf_call 实现

**严重级别**：高

### 问题描述

`__VEC_SCOPE__` 是旧的内联作用域写法（在调用处直接内联 VF 计算体），**现行官方文档（asc-devkit）函数限定符体系中已不存在该机制**，属于待淘汰写法，禁止使用。

VF（Vector Function）任务的正确实现方式为**具名 VF 函数 + asc_vf_call 启动**：

| 环节 | 正确用法 |
|------|---------|
| 定义 | 具名 VF 函数 + 限定符：`__simd_vf__`（向量级并行）/ `__simt_vf__`（线程级并行），返回类型必须为 void |
| 启动 | `asc_vf_call<funcName>(dim3 threadNums, args...)`（头文件 `simt_api/common_functions.h`，threadNums 总数 ≤ 2048，建议 32 的倍数） |

**与 SIMT-5 的边界**：SIMT-5（ascendc-simt.md）管旧 C++ 风格调用 `Simt::VF_CALL` → `asc_vf_call` 的转换；本条管 `__VEC_SCOPE__` 内联块 → 具名 VF 函数化。两者独立判定，同现可双报。

### 错误示例

```cpp
// ❌ __VEC_SCOPE__ 内联作用域（旧写法，现行官方文档已无此机制）
void Process(...)
{
    __VEC_SCOPE__
    {
        // VF 计算体直接内联在调用处
        ...
    }
}
```

### 正确示例

```cpp
// ✅ 定义具名 VF 函数（向量级 __simd_vf__ / 线程级 __simt_vf__）
__simd_vf__ inline void XxxVF(__ubuf__ int32_t* buf, int32_t colFactor)
{
    // VF 计算体
}

// ✅ 通过 asc_vf_call 启动
asc_vf_call<XxxVF>(dim3{THREAD_NUM, 1, 1}, buf, colFactor);
```

官方完整示例（线程级，asc-devkit 混合编程）：

```cpp
__simt_vf__ inline void add_simt(__gm__ float* dst, __gm__ float* src0, __gm__ float* src1)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    dst[idx] = src0[idx] + src1[idx];
}

__global__ __vector__ void add_custom(__gm__ float* x, __gm__ float* y, __gm__ float* z)
{
    asc_vf_call<add_simt>(dim3{1024, 1, 1}, z, x, y);
}
```

### 注意事项

1. VF 函数约束（官方）：返回类型必须为 void；入参仅支持内置数据类型及其指针（指针必须指向 GM 或 UB，用 `__gm__`/`__ubuf__` 修饰）
2. `__launch_bounds__(N)` 可在 VF 入口函数上配置启动线程上限（N ∈ [1, 2048]），建议与启动时 dim3 线程数一致
3. 线程级 VF（`__simt_vf__`）内只能调用 `__simt_callee__`/`__callee__` 函数；向量级 VF（`__simd_vf__`）内只能调用 `__simd_callee__`/`__callee__` 函数

### 专属检视方法

**文档核实（前置）**：`__VEC_SCOPE__`、`__simd_vf__`/`__simt_vf__`、`asc_vf_call`——确认目标代际 VF 限定符与 asc_vf_call 签名约束。

**步骤1 — 定位**：`grep -n "__VEC_SCOPE__" {file}`，命中即存在旧写法。

**步骤2 — 范围过滤**：PR 模式仅报 diff 新增/修改的调用（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤3 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：使用 __VEC_SCOPE__ 内联旧写法实现 VF 任务，现行官方文档已淘汰该机制
- fix_suggestion：按正确示例将计算体提取为具名 VF 函数（__simd_vf__/__simt_vf__），并通过 asc_vf_call 启动；VF 函数约束见注意事项

---

## KERNEL-13: 向量级 VF 函数实现内部禁止使用 if 分支判断

**严重级别**：高

### 问题描述

**向量级** VF（Vector Function）函数实现内部（`__simd_vf__` 修饰的函数体，**含被内联进 VF 的 callee 子函数**）禁止使用运行时分支判断。机理：

- 分支判断引入 cmp（比较）指令，严重影响性能（ops-nn PR#4803）
- 含分支的循环体**无法生成硬件循环**，丧失编译器循环优化（ops-nn PR#2847）
- 部分场景直接不支持在 VF 内写 if 判断（ops-math PR#2868）

> **例外：`__simt_vf__`（线程级并行）VF 及其 callee 不受本条约束**。SIMT 按线程独立执行标量控制流（`int idx = threadIdx.x + blockIdx.x * blockDim.x;` 形态），线程块按固定规格（dim3）启动，实际数据边界必须由线程级分支守卫（如 `if (idx >= count) return;`）保护——线程级分支是 SIMT 编程模型的常规形态。本条机理（cmp 指令、硬件循环生成）仅针对向量级执行。

**禁止对象与豁免**：

| 分支形式 | 判定 |
|---------|------|
| `if (...)` / `if-else` | FAIL |
| `switch-case` | FAIL |
| 三目运算符 `?:`（同样生成 cmp/select 指令） | FAIL |
| `if constexpr`（编译期分支，不生成运行时 cmp，VF 模板类型分发的标准写法） | 豁免 |
| `#if` 等预处理指令（编译期） | 豁免 |
| `__simt_vf__` 修饰的 VF 函数及其 callee（线程级并行） | 豁免（本条仅约束向量级 `__simd_vf__`） |

### 错误示例

```cpp
// ❌ VF 函数体内使用运行时 if 分支
__simd_vf__ inline void XxxVF(__ubuf__ int32_t* buf, int32_t n)
{
    for (int32_t i = 0; i < n; i++) {
        if (buf[i] > 0) {          // ❌ 引入 cmp 指令、无法生成硬件循环
            buf[i] = buf[i] * 2;
        } else {
            buf[i] = 0;
        }
    }
}

// ❌ callee 子函数内的运行时分支同样禁止（会被内联进 VF 体）
__simd_callee__ inline int32_t ClampVal(int32_t v)
{
    return v > 0 ? v : 0;          // ❌ 三目同样是运行时分支
}
```

### 正确示例

```cpp
// ✅ 1. if constexpr 编译期类型分发（豁免）
template <typename T>
__simd_vf__ inline void XxxVF(__ubuf__ T* buf, int32_t n)
{
    if constexpr (AscendC::IsSameType<T, half>::value) {
        // half 路径（编译期展开，不生成运行时 cmp）
    } else {
        // float 路径
    }
}

// ✅ 2. 运行时分支移到 VF 外：调用方按条件选择不同 VF 入口
__simd_vf__ inline void XxxVFPos(__ubuf__ int32_t* buf, int32_t n) { /* 正数路径 */ }
__simd_vf__ inline void XxxVFOther(__ubuf__ int32_t* buf, int32_t n) { /* 其余路径 */ }
// 调用方（分支在 VF 外）：
if (cond) { asc_vf_call<XxxVFPos>(dim3{N, 1, 1}, buf, n); }
else      { asc_vf_call<XxxVFOther>(dim3{N, 1, 1}, buf, n); }

// ✅ 3. 数据级分支改为无分支计算（掩码/极值运算等，视算法而定）
```

### 注意事项

1. `if constexpr` 是 VF 模板函数类型分发的标准写法（编译期展开，不生成运行时 cmp），豁免——真实代码中广泛使用且未被检视批评
2. `__simd_vf__` 调用的 callee（`__simd_callee__`/`__callee__`）会被内联进 VF 体，其内部的运行时分支同样阻碍硬件循环生成，一并禁止；`__simt_vf__` 调用的 callee（`__simt_callee__`/`__callee__`）随 SIMT VF 一并豁免
3. 与 KERNEL-12 联动：旧 `__VEC_SCOPE__` 写法整体由 KERNEL-12 报；本条只管具名 VF 函数（及 callee）实现内部
4. 本条依据社区检视共识与代码生成机理（官方 API 文档未显式约束），检视时结合 `/ascendc-docs-search` 确认目标代际编译器行为

### 专属检视方法

**文档核实（前置）**：向量级 VF（`__simd_vf__`）体内分支（if/switch/?:）——确认目标代际 VF 分支与硬件循环生成约束（仅 `__simd_vf__`，`__simt_vf__` 豁免）。

**步骤1 — 定位 VF 实现范围**：`grep -n "__simd_vf__" {file}` 找**向量级** VF 函数起始行，按大括号配对确定函数体范围，并追踪其调用的 callee（`__simd_callee__`/`__callee__`）；`__simt_vf__`（线程级）及其 callee 不在本条范围（豁免）。

**步骤2 — 体内分支检索**：在函数体范围内检索 `if`、`switch`、`?:`；逐条排除豁免项：`if constexpr`（编译期）、`#if`（预处理）。

**步骤3 — 范围过滤**：PR 模式仅报 diff 新增/修改的行（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤4 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：VF 函数（或其 callee 子函数）实现内部使用运行时分支判断，引入 cmp 指令且无法生成硬件循环
- fix_suggestion：按正确示例三选一——if constexpr 编译期分发 / 分支外提到调用方 / 无分支计算改写

---

## KERNEL-14: 静态 Tensor 编程必须在核函数入口调用 InitSocState

**严重级别**：高

### 问题描述

静态 Tensor 编程方式（不使用 `TPipe`/`TQue`/`TQueBind`/`TBufPool`，直接构造指定地址与存储位置的 `LocalTensor` 进行编程）下，硬件初始化不再由 TPipe 承担：AI Core 全局状态寄存器（原子累加状态、Mask 工作模式、s322fp16 量化 scale、CTRL 寄存器、AIC/AIV 特有状态等）处于不确定状态。前序算子可能残留非预期配置（例如前序算子使用 Counter 模式但未重置为 Normal 模式），若不初始化，当前算子按默认 Normal 模式设置 Mask 会与预期不符，导致精度错误甚至未定义行为。

因此静态 Tensor 编程方式**必须在核函数（Kernel）入口处手动调用 `AscendC::InitSocState()`**（头文件 `basic_api/kernel_operator_common_intf.h`）初始化全局状态寄存器，且应在首次使用向量计算之前调用、只调用一次。

**启用判定只看是否为静态 Tensor 编程**：

- **静态 Tensor 编程**（未使用框架接口，直接构造 `LocalTensor`）→ 必须调用。
- **纯 SIMT 编程**：SIMT 是独立的编程模型，不属于静态 Tensor 编程，本条不涉及。
- **TPipe 框架编程**（使用 `TPipe`/`TQue`/`TQueBind`/`TBufPool`）→ 初始化由 TPipe 完成，无需手动调用，本条不涉及。

**判定必须按执行路径，而非文件级**：同一 Kernel 会依据 tilingKey、模板参数（template 实参）、`if constexpr` 或运行时分支走不同逻辑，静态 Tensor 编程可能只出现在**部分**模板/分支路径上。只有这些静态 Tensor 执行路径才需要调用 `InitSocState()`；其余走 TPipe 框架或纯 SIMT 的路径不要求。文件中出现 `TPipe` 不代表所有路径都是 TPipe，反之亦然。

### 错误示例

```cpp
// ❌ 静态 Tensor 编程，核函数入口未调用 InitSocState
//    （KernelAdd 直接构造 LocalTensor 指定地址，未使用 TPipe）
__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAdd op;
    op.Init(x, y, z);   // 首次使用向量计算前未初始化全局状态寄存器
    op.Process();       // 依赖 Mask/量化参数/原子操作配置，状态不确定 → 精度错误 / 未定义行为
}
```

```cpp
// ❌ 按模板参数/tilingKey 分派时应按路径判定：仅静态 Tensor 路径缺少调用
template <bool USE_STATIC>
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    if constexpr (USE_STATIC) {
        StaticImpl op;                  // 静态 Tensor 路径
        op.Init(x, y, z);
        op.Process();                   // ❌ 该路径未调用 InitSocState
    } else {
        TpipeImpl op;                   // TPipe 框架路径，由 TPipe 初始化
        op.Init(x, y, z);
        op.Process();
    }
}
```

### 正确示例

```cpp
// ✅ 静态 Tensor 编程：入口处手动调用 InitSocState
__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    // 静态 Tensor 编程方式需开发者手动初始化全局状态寄存器
    AscendC::InitSocState();
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}
```

```cpp
// ✅ 按路径判定：只为静态 Tensor 路径调用 InitSocState，TPipe 路径保持不调用
template <bool USE_STATIC>
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    if constexpr (USE_STATIC) {
        AscendC::InitSocState();        // ✅ 仅静态 Tensor 路径调用
        StaticImpl op;
        op.Init(x, y, z);
        op.Process();
    } else {
        TpipeImpl op;                   // TPipe 框架路径无需调用
        op.Init(x, y, z);
        op.Process();
    }
}
```

### 注意事项

1. 调用位置应在核函数入口、首次使用向量计算之前，建议紧随函数体左花括号；一次调用即可，无需多次。
2. 产品支持：`InitSocState` 在 Atlas 200I/500 A2 推理产品（310B）、Atlas 训练系列产品（910）等代际不支持；静态 Tensor 编程本身也有代际与 API 范围限制。目标代际不支持时本条不适用，需按该代际要求核实。
3. TPipe 框架编程模式（使用 `TPipe`/`TQue`/`TQueBind`/`TBufPool` 的 `InitBuffer`/`AllocTensor` 等接口）初始化由 TPipe 完成，开发者无需手动调用，本条不报。
4. 纯 SIMT 编程（SIMT 独立编程模型）不属于静态 Tensor 编程，本条不涉及，不报。
5. 只检视实际代码，排除注释中出现的 `InitSocState`；静态 Tensor 编程中禁止与 `TPipe`/`TQue`/`TBufPool` 等框架接口混用。

### 专属检视方法

**文档核实（前置）**：通过 `/ascendc-docs-search` 查阅 `basic_api/tool_interface/system_init/InitSocState.md` 与静态 Tensor 编程文档（static_tensor_programming.md），确认「入口处手动调用」约束、产品支持情况与编程范式边界。

**步骤1 — 划分执行路径（不按文件级）**：从核函数入口 `__global__ __aicore__ void xxx(...)` 出发，按 tilingKey 分派（`if (tilingKey == ...)` / `switch`）、模板实参实例化、`if constexpr` 及运行时分支，梳理实际执行路径——每种 tilingKey / 模板参数组合视为一条路径。定位每条路径实际调用的实现（含模板实例化后的代码）。

**步骤2 — 逐路径判定编程范式**：对每条执行路径，看其实际调用的实现代码：

- 使用 `TPipe`/`TQue`/`TQueBind`/`TBufPool` → 该路径为 TPipe 框架编程，本条不适用；
- 仅使用 SIMT 独立模型（`__simt_vf__`/SIMT-API）→ 该路径不涉及；
- 未使用框架接口、直接以 `LocalTensor` 构造指定地址 / `LocalTensor` 数组 / `__ubuf__` 指针计算 → 该路径为静态 Tensor 编程，必须调用。

**关键**：同一文件可能同时存在静态 Tensor 与 TPipe/纯 SIMT 路径（例如不同模板特化或 tilingKey 分支），只对静态 Tensor 路径要求调用；某路径命中 `TPipe` 不代表其他路径也走 TPipe。

**步骤3 — 逐路径核对调用**：对每条静态 Tensor 路径，核对其实际执行的入口/分支是否在首次使用向量计算之前调用了 `InitSocState`：

- 若入口统一调用 `AscendC::InitSocState()` 且所有静态 Tensor 路径均经过该点 → PASS；
- 若调用只写在部分 tilingKey / 模板分支内，需确认**每个**静态 Tensor 分支都已覆盖，遗漏任一路径即 FAIL；
- 缺失、仅出现在注释、或位于首次向量计算之后 → FAIL。

文件含多个核函数入口时逐个核对。

**步骤4 — 产品支持核对**：目标代际为 310B、910 等不支持 `InitSocState` 的产品时，本条不适用并注明。

**步骤5 — 范围过滤**：PR 模式仅报 diff 新增/修改的核函数入口（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤6 — 意见输出**（FAIL + confidence HIGH）：
- problem_desc：指明哪条静态 Tensor 路径（tilingKey / 模板实参 / 分支）在首次向量计算前未调用 `AscendC::InitSocState()`；全局状态寄存器不确定，可能导致 Mask / 量化参数 / 原子操作配置错误与精度问题
- fix_suggestion：在该静态 Tensor 路径的入口、首次使用向量计算前补上 `AscendC::InitSocState();`（一次即可）；多路径场景仅在静态 Tensor 分支内调用，勿波及 TPipe / 纯 SIMT 路径

---

## KERNEL-15: 纯 SIMT / 静态 Tensor 编程路径不推荐定义 TPipe

**严重级别**：低

### 问题描述

本条为**性能建议**（严重级别低，措辞为建议性）。在纯 SIMT 与静态 Tensor 编程的执行路径上，若仅为初始化/占位而构造 `TPipe`，会带来 TPipe 构造（约数百纳秒）的不必要头开销；静态 Tensor 编程本身还禁止与 `TPipe`/`TQue`/`TQueBind`/`TBufPool` 混用（否则可能未定义行为）。因此建议这些路径避免定义 `TPipe`。

处理方式按路径区分：

- **静态 Tensor 路径**：不应定义/构造 `TPipe`；需要初始化全局状态时改用 `AscendC::InitSocState()`（正确性要求见 KERNEL-14）。
- **纯 SIMT 路径**：一般不需要全局状态初始化；若仅为初始化而构造 `TPipe`，直接删除即可，无需改用 `InitSocState`。

**判定必须按执行路径，而非文件级**：同一 Kernel 依 tilingKey、模板参数、`if constexpr` 或运行时分支走不同逻辑，TPipe 框架路径可正常定义 TPipe，只有纯 SIMT / 静态 Tensor 路径按上述口径处理。

### 错误示例

```cpp
// ❌ 静态 Tensor 路径构造 TPipe 做初始化，引入额外头开销
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    AscendC::TPipe pipe;      // ❌ 该路径无需 TPipe，构造带来额外开销
    StaticImpl op;
    op.Init(x, y, z);
    op.Process();
}
```

```cpp
// ❌ 纯 SIMT 路径构造 TPipe，引入额外头开销
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    AscendC::TPipe pipe;      // ❌ 纯 SIMT 路径无需 TPipe，构造带来额外开销
    SimtImpl op;
    op.Init(x, y, z);
    op.Process();
}
```

```cpp
// ❌ 按路径判定：TPipe 定义在 if constexpr 之前，静态 Tensor 路径也承担构造开销
template <bool USE_STATIC>
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    AscendC::TPipe pipe;      // ❌ 定义在分支之前，USE_STATIC 静态 Tensor 路径也被迫构造 TPipe
    if constexpr (USE_STATIC) {
        StaticImpl op;        // 静态 Tensor 路径，无需 TPipe
        op.Init(x, y, z);
        op.Process();
    } else {
        TpipeImpl op;         // TPipe 框架路径，正常
        op.Init(x, y, z);
        op.Process();
    }
}
```

### 正确示例

```cpp
// ✅ 静态 Tensor 路径：不定义 TPipe，需要时用 InitSocState 完成状态初始化
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    AscendC::InitSocState();  // ✅ 避免 TPipe 构造开销
    StaticImpl op;
    op.Init(x, y, z);
    op.Process();
}
```

```cpp
// ✅ 纯 SIMT 路径：删除仅为初始化的 TPipe 即可，无需 InitSocState
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    SimtImpl op;              // ✅ 不构造 TPipe，也不调用 InitSocState
    op.Init(x, y, z);
    op.Process();
}
```

```cpp
// ✅ 按路径判定：TPipe 收进 TPipe 框架分支，静态 Tensor 分支改用 InitSocState
template <bool USE_STATIC>
__global__ __aicore__ void kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    if constexpr (USE_STATIC) {
        AscendC::InitSocState();  // ✅ 静态 Tensor 路径不构造 TPipe
        StaticImpl op;
        op.Init(x, y, z);
        op.Process();
    } else {
        AscendC::TPipe pipe;      // ✅ TPipe 仅在 TPipe 框架分支内定义
        TpipeImpl op;
        op.Init(x, y, z);
        op.Process();
    }
}
```

### 注意事项

1. 按执行路径判定：TPipe 框架路径正常使用 TPipe，本条不报；纯 SIMT / 静态 Tensor 路径定义 TPipe 均按建议级报出，无场景豁免。
2. 本条是性能建议（低严重级别），措辞为建议性，不影响功能正确性；静态 Tensor 与 TPipe 混用导致未定义行为时按正确性缺陷另行处理。
3. 纯 SIMT 路径一般无需全局状态初始化；若仅为初始化构造了 TPipe，删除即可，不要连带建议调用 `InitSocState`（与 KERNEL-14「纯 SIMT 不涉及」口径一致）。
4. 与 KERNEL-14 边界：KERNEL-14 管静态 Tensor 路径必须调用 `InitSocState`（正确性）；本条管纯 SIMT / 静态 Tensor 路径不应仅为初始化定义 TPipe（性能）。同一路径可并存。
5. 只检视实际代码，排除注释中的 `TPipe`。

### 专属检视方法

**文档核实（前置）**：通过 `/ascendc-docs-search` 查阅静态 Tensor 编程文档与 TPipe 框架编程原理，确认 TPipe 构造开销及静态 Tensor 禁用框架接口的约束。

**步骤1 — 划分执行路径（不按文件级）**：从核函数入口 `__global__ __aicore__ void xxx(...)` 出发，按 tilingKey 分派、模板实参、`if constexpr` 及运行时分支梳理实际执行路径，定位每条路径实际调用的实现。

**步骤2 — 逐路径判定编程范式**：区分每条路径为「TPipe 框架」「纯 SIMT」「静态 Tensor」：

```bash
grep -nE '\b(TPipe|TQue|TQueBind|TBufPool)\b' {file}
grep -n "LocalTensor" {file}
```

**步骤3 — 定位 TPipe 构造**：在纯 SIMT / 静态 Tensor 路径内检索 TPipe 的**对象构造**（如 `TPipe pipe;`、`TPipe pipe(...)`、`new TPipe`）。注意排除指针声明/参数（如 `TPipe* pipe`、`TPipe *pipe`、函数形参等），其不是构造、不产生构造开销，不计 FAIL。命中真实构造 → 记 FAIL（建议级）；TPipe 框架路径命中不计。

**步骤4 — 范围过滤**：PR 模式仅报 diff 新增/修改的 TPipe 构造行（存量未动代码按 methodology 范围外规则不进正文）；文件检视模式全报。

**步骤5 — 意见输出**（FAIL + confidence MEDIUM，措辞为建议性）：
- problem_desc：指明该纯 SIMT / 静态 Tensor 路径（tilingKey / 模板实参 / 分支）为初始化定义了 TPipe，引入不必要的头开销
- fix_suggestion：静态 Tensor 路径删除 TPipe 并改用 `AscendC::InitSocState()`；纯 SIMT 路径直接删除仅为初始化的 TPipe（无需 InitSocState）；TPipe 框架路径与 KERNEL-7 既有 SIMT 范式保持不变

---
