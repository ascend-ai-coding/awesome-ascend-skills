# 拦截、容量与规格超限类错误定位方法

> 适用于：算子被拦截/校验拒绝、tiling 失败、容量不足、规格超限等"未进入执行即失败"的问题。核心：区分**输入确实非法**、**校验过严**、**容量/规格不足**三类，避免把缺陷/限制误判为"用户使用错误"。

## 1. 三类判别

```text
拦截/失败报错
├─ 输入确实非法 → 用户使用问题（对照算子规格确认）
├─ 校验过严（合法输入被拒）→ 算子缺陷（放宽校验）
└─ 容量/规格不足 → 实现限制（降级/拦截+文档/扩容）
```

## 2. 校验过严（合法输入被误拦截）

**信号**：报错限制与文档/规格不一致；前代版本（V1）放行而 V2 拦截；输入参数属于常规用法。

**定位步骤**：

1. 定位校验条件代码（grep 报错文案）
2. **规格对账三处交叉验证**：op proto / def.cpp / IR 约束是否声明该限制；README/接口文档约束章节是否声明；前代/同族实现对该场景的处理（如 V1 是否放行）
3. 判定：规格未禁止 + 前代放行 → **校验过严缺陷**；规格明确禁止 → 输入非法
4. 修复：放宽条件 + 同步文档约束 + **确认下游 tiling/kernel 路径可跑通**（勿 infershape 放行而执行异常）+ 补边界 UT

## 3. 容量溢出拦截（如 tiling 失败 EZ1008）

**信号**：`Failed to execute tiling function`、容量检查失败（日志给出 X > Y 数字）、多 rank 同时失败、泛化 shape 大维度触发。

**定位步骤**：

1. 确认失败层级：EZ1008 等为 opbase 通用框架统一上报码，**无组件归属信息**，勿据错误码归属组件（错误码归属 ≠ 代码归属）
2. 取算子侧 tiling 日志行号（`set tiling data failed` 等）
3. **容量对账**：用 tiling 常量（`*_BYTES`、`UB_ALIGN`、`DOUBLE_BUFFER_NUM`）手工复算日志中的 X 组成，锁定溢出的具体缓冲区
4. 降级路径审查：chunk/分片 fallback 的容量检查是否沿用同一预算（常见：降级分支仍超限）
5. 修复提交对账：git log 找针对性修复，机制与假设对账；修复方向：降级（分片）、多 buffer 复用、减小常驻占用，或显式拦截并给出清晰报错

## 4. 规格超限（capability boundary）

**信号**：超大 shape/数据量、静默精度失败（无 ERROR）或确定性错误输出、同参数小 shape 通过、代码缺陷假设反复被证伪。

**定位步骤**：

1. **输入规模对账**：shape → 字节数（数据 / 通信量 × rankSize / 累加缓冲），对照硬件单元规格上限（如通信计算单元 256M、UB 容量等）
2. 规格来源核验：算子约束文档 / 接口文档 / 代码规格常量
3. **边界差分**：规格内小 shape → PASS？压线 → ？超规格 → FAIL？→ 确诊
4. 修复方向：host 侧拦截超规格输入并显式报错 + 文档声明支持范围；或拆分/降级实现

## 5. 量化参数校验矩阵（唯一真源，模式E）

> 通算融合算子（如 MC2 系列 matmul 类）的量化参数校验集中在 `op_tiling/*_tiling_base.cpp` 的 `Check*` 函数与 `op_api/*.cpp` 的 Scale 判空处。本表是量化校验的**唯一真源**，其他 skill 只链接本页、不重复维护。

### 5.1 数据类型映射（D_TYPE_MAP）

```cpp
// 各 matmul 算子 tiling_base.cpp 中定义
const std::map<ge::DataType, matmul_tiling::DataType> D_TYPE_MAP = {
    {ge::DT_BF16,           DT_BFLOAT16},
    {ge::DT_FLOAT16,        DT_FLOAT16},
    {ge::DT_FLOAT,          DT_FLOAT},
    {ge::DT_INT8,           DT_INT8},
    {ge::DT_INT32,          DT_INT32},
    {ge::DT_INT4,           DT_INT4},
    {ge::DT_FLOAT8_E4M3FN,  DT_FLOAT8_E4M3FN},
    {ge::DT_FLOAT8_E5M2,    DT_FLOAT8_E5M2},
    {ge::DT_HIFLOAT8,       DT_HIFLOAT8},
    {ge::DT_FLOAT4_E2M1,    DT_FLOAT4_E2M1}
};
```

**常见错误**：新增 dtype（如 HIFLOAT8、FLOAT4_E2M1）未加入映射表 → "unsupported dtype combination" 或 out_of_range。

### 5.2 各量化模式参数要求

#### A16W16（无量化）

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| x1 dtype | FP16 或 BF16 | - |
| x2 dtype | 同 x1 | x1 != x2 时报错 |
| antiquantScale | **nullptr** | 非 nullptr 时报错 "antiquantScale must be nullptr in A16W16" |
| antiquantOffset | **nullptr** | 非 nullptr 时报错 |
| commQuantScale | **nullptr** | 非 nullptr 时报错 |
| bias | 可选，FP16 或 FP32 | dtype 不匹配时报错 |

#### A8W8（整数量化）

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| x1 dtype | INT8 | 非 INT8 走错路径 |
| x2 dtype | INT8 | x1 != x2 时报错 |
| dequantScale (x2Scale) | **必传** | nullptr 时报错 "dequantScale is nullptr" |
| dequantScale shape | `[1]`/`[N]`/`[1,N]` | 不匹配时报错 |
| dequantScale dtype | arch22: BF16 或 FP32（非INT8时FP32） | 不匹配时报错 |
| bias dtype | **INT32** | 非 INT32 时报错 "bias type must be INT32 in quant mode" |
| antiquantScale | **nullptr** | 非 nullptr 时报错 |
| commQuantScale | **nullptr** (310P) | 950: 非 nullptr 时报错 |

#### A16W8（反量化/伪量化）

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| x1 dtype | FP16 或 BF16 | - |
| x2 dtype | 同 x1 | - |
| antiquantScale | **必传**，shape `[1]`/`[N]`/`[1,N]`，dim=1 或 2 | null 或 shape 错误时报错 |
| antiquantScale dtype | 通常与 x1 相同 | - |
| antiquantOffset | 可选，shape 必须与 antiquantScale 一致 | dim 不匹配 "antiquantOffset dim must equal antiquantScale dim" |
| antiGroupSize | 0 或 % 32 == 0 | "groupSize != 0 && groupSize % 32 != 0" |
| antiQuantType | 不能与 NZ format 组合 | "per-group with NZ format not supported" |

#### PerBlock / PerChannel

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| x1Scale (pertokenScale) | shape `[ceil(M,blockSize), ceil(K,blockSize)]` | 不匹配报错 |
| x2Scale (dequantScale) | shape `[ceil(dim0Ofx2,blockSize), ceil(dim1Ofx2,blockSize)]` | 不匹配报错 |
| blockSize | 由 quantMode/配置决定 | - |

#### PerTensor

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| dequantScale | shape `[1]`/`[N]`/`[1,N]` | 不匹配报错 |
| pertokenScale | shape `[M]`，dim=1 | dim != 1 或 shape 值不对时报错 |

#### MXFP8 / MXFP4（MX 量化）

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| x1Scale dtype | **FLOAT8_E8M0** | 不匹配报错 "x1Scale dtype must be FLOAT8_E8M0" |
| x2Scale dtype | **FLOAT8_E8M0** | 不匹配报错 |
| x1Scale shape | `[dimZeroValue, ceil(K,64), 2]`，**dim=3** | dim != 3 报错 "MX scale shape dim must be 3" |
| x2Scale shape | 同上 | - |
| Scale dim[2] | **= 2** | != 2 报错 "Scale dimension 3 (K) must be 2 for MX" |
| Scale dim[1] | `= ceil(K, 64)` | 不匹配报错 |
| MXFP4 groupSize | **[32, 32, 64]** | 不匹配报错 |
| MXFP8 groupSize | **[1, 1, 128]** | 不匹配报错 |
| K 对齐 | MXFP4: ceildiv(K,32) 必须为偶数 | 不满足报错 |
| K 对齐 | ceildiv(K,64) 必须与 Scale dim[1] 匹配 | 不匹配报错 |

#### KC 量化

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| dequantScale dtype | UINT64 或 FP32 (950) | 不匹配报错 |
| groupSize | 正常传入 | - |

#### 动态量化 Pertile

| 参数 | 要求 | 错误触发 |
|------|------|---------|
| pertokenScale (x1Scale) | **必传**，shape `[M]` | nullptr 报错 |
| dequantScale | **必传** | nullptr 报错 |
| commQuantScale | 可选 | - |

### 5.3 通信量化 Scale（commQuantScale）

| 模式 | 要求 | 错误触发 |
|------|------|---------|
| 通信量化开启时 | shape `[N]`，dim=1 或 2 | null/shape 错误报错 |
| 通信量化开启时 | dtype 与 output dtype 匹配 | 不匹配报错 |
| 通信量化开启时 | commQuantScale1 和 commQuantScale2 不能为 null | null 报错 |
| 通信量化开启时 | 两者 shape 必须匹配 | 不匹配报错 |

### 5.4 Bias 参数校验

| 量化模式 | Bias dtype 要求 | 错误触发 |
|---------|---------------|---------|
| A8W8 | **INT32** | "bias type must be INT32 in quant mode" |
| A16W16 | FP16 或 FP32 | dtype 不匹配报错 |
| A16W8 | FP16 或 FP32 | dtype 不匹配报错 |
| 量化950 | 依赖量化模式 | "bias type check failed in quant 950" |
| 无 bias | isBias=0 | - |

### 5.5 Workspace 计算相关

| 场景 | 计算因素 | 错误触发 |
|------|---------|---------|
| 通用 matmul workspace | libApiWorkSpaceSize | workspace 不足导致执行失败 |
| HCCL_BUFFSIZE | 通信缓冲区 | "HCCL_BUFFSIZE is too small" |
| ND→NZ 转换 | nd2NzWorkLen | ReduceScatter 场景需要 |
| cToFloat 转换 | cToFloatLen | 类型转换 workspace |
| Gather 输出 | gatherLen | AllGather 场景输出空间 |

### 5.7 高频量化问题 → 搜索模式（模式E）

| 问题 | 代码位置 | 搜索模式 |
|------|---------|---------|
| Scale shape 不匹配 | `op_tiling/*_tiling_base.cpp` Scale 校验函数 | `grep -rn "Scale.*shape\|Scale.*dim\|dequantScale.*shape" <op>/op_host/op_tiling/` |
| Scale dtype 不匹配 | `op_tiling/*_tiling_base.cpp` Scale dtype 校验 | `grep -rn "Scale.*dtype\|FLOAT8_E8M0\|dequantScale.*type" <op>/op_host/op_tiling/` |
| GroupSize 值错误 | `op_tiling/*_tiling_base.cpp` GroupSize 校验 | `grep -rn "groupSize.*invalid\|groupSize.*32\|MXFP.*group" <op>/op_host/op_tiling/` |
| MX Scale 维度错误 | `op_tiling/*_tiling_base.cpp` MX 校验 | `grep -rn "MX.*dim.*3\|ceil.*64.*2\|MXFP" <op>/op_host/op_tiling/` |
| Bias dtype 错误 | `op_tiling/*_tiling_base.cpp` Bias 检查 | `grep -rn "bias.*INT32\|bias.*type.*quant" <op>/op_host/op_tiling/` |
| commQuantScale | `op_tiling/*_tiling_base.cpp` 通信量化检查 | `grep -rn "commQuantScale\|comm_quant" <op>/op_host/op_tiling/` |
| antiquantScale/Offset | `op_tiling/*_tiling_base.cpp` 反量化检查 | `grep -rn "antiquantScale\|antiquantOffset\|antiGroupSize" <op>/op_host/op_tiling/` |
| API 层 Scale null | `op_api/*.cpp` Scale 空指针检查 | `grep -rn "dequantScale.*nullptr\|Scale.*null" <op>/op_api/` |

> 量化参数在**精度侧**的偏移/stride 语义（MXFP8 Scale 布局、offsetScale 公式、三层 stride 契约、插桩方法）见 ascendc-precision-debug/patterns/quant-scale-multipath-divergence.md；上下文非法（Mc2MoeContext）见 ascendc-crash-debug/references/fused-op-error-patterns.md 模式G。

## 6. Tiling 覆盖不足（模式F）

**信号**：常规 shape 通过、特定策略/缓存路径失败，或性能/覆盖路径未命中预期。

| 问题 | 代码位置 | 搜索模式 |
|------|---------|---------|
| Tiling 策略选择 | `op_tiling/*_tiling_base.cpp` tilingKey | `grep -rn "tilingKey\|TilingStrategy\|formulaic" <op>/op_host/op_tiling/` |
| L2 Cache 覆盖 | `op_tiling/*_tiling_base.cpp` enableL2Cache | `grep -rn "L2Cache\|L2Tile\|enableL2Cache" <op>/op_host/op_tiling/` |
| 性能 Tiling | `op_tiling/arch35/*.cpp` BaseM/N/K 选择 | `grep -rn "iterateOrder\|stepM\|stepN\|calcOrder" <op>/op_host/op_tiling/` |

## 7. 回归与验证

- 放宽校验后：原失败用例通过 + 边界用例（空输入/边界值）行为符合规格
- 容量/规格修复后：原 shape 通过 + 压线用例行为明确（通过或清晰拦截）
- 修改校验条件时补齐边界 UT：放行场景成功路径 + 新错误分支都要覆盖
