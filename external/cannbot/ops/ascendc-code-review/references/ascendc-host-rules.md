# Ascend C Host 侧规则

```
<适用>
语言: C++
侧别: Host
默认启用: true

领域: true
触发: 必须触发
</适用>
```


## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| HOST-1 | InferDataType 注册与实现必须放置在 op_graph 目录 | 工程布局 | 高 | [适用: Host] |
| HOST-2 | REG_OP 注册的算子必须实现 InferDataType | 算子注册 | 高 | [适用: Host] |
| HOST-3 | 获取的 platform 参数必须校验取值合法性 | 参数校验 | 高 | [适用: Host] |
| HOST-4 | platform 参数须在 Tiling 方法中直接获取，禁止 TilingParse 经 compileInfo 传递 | 参数获取 | 高 | [适用: Host] |
| HOST-5 | Host 侧全量输入 Tensor 须做空张量闭环校验，禁止未防护透传至 AI Core | 参数校验 | 高 | [适用: Host] |
| HOST-6 | Tiling 的容量与循环预算必须按 Kernel 实际计算 dtype 推导 | Tiling设计 | 高 | [适用: Host] |
| HOST-7 | L2_DFX_PHASE_1/2 宏的接口名与参数列表必须与函数签名一致 | 编码规范 | 中 | [适用: Host] |
| HOST-8 | 整型转 float32 等浮点类型前必须检查精度损失与取值范围 | 数值安全 | 高 | [适用: Host] |
| HOST-9 | Host Tiling 定长数组写入必须证明容量覆盖所有动态维度 | 内存安全 | 高 | [适用: Host] |
| HOST-10 | Host 侧全量输入 Tensor 须闭环处理非连续输入，禁止未连续化、未拒绝即透传至按连续布局处理的下游 | 参数校验 | 高 | [适用: Host] |

---

## HOST-1: InferDataType 注册与实现必须放置在 op_graph 目录

**严重级别**：高

### 问题描述

算子的 `InferDataType` 实现函数与注册语句必须位于 `op_graph/` 目录下，规范形态为 `op_graph/xxx_graph_infer.cpp` 中定义实现函数并用 `IMPL_OP(OpName).InferDataType(...)` 注册。

禁止放置在 `op_host/` 目录下。典型违规形态：`op_host/xxx_infershape.cpp` 中通过 `IMPL_OP_INFERSHAPE(OpName).InferShape(...).InferDataType(...)` 链式调用注册 InferDataType。

InferDataType 属于图推断（infer）职责，与 InferShape 的注册位置解耦：InferShape 放在 `op_host/xxx_infershape.cpp` 是合法的，但 InferDataType 不允许跟随 InferShape 留在 op_host。

**存量代码同等判定**：op_host 目录下已存在的 `IMPL_OP_INFERSHAPE(...)...InferDataType(...)` 链式写法（历史遗留）同样判 FAIL，不做 SUSPICIOUS 降级。

### 错误示例

```
pooling/adaptive_avg_pool2d/op_host/adaptive_avg_pool2d_infershape.cpp
pooling/max_pool_grad_with_argmax/op_host/max_pool_grad_with_argmax_infershape.cpp
pooling/max_pool_with_argmax/op_host/max_pool_with_argmax_infershape.cpp
pooling/adaptive_max_pool3d/op_host/adaptiva_max_pool3d_infershape.cpp
pooling/max_pool_grad_with_argmax_v3/op_host/max_pool_grad_with_argmax_v3_infershape.cpp
```

```cpp
// 反例: InferDataType 实现与注册放在 op_host 的 infershape 文件中（adaptive_avg_pool2d_infershape.cpp）
static ge::graphStatus InferDtype4AdaptiveAvgPool2d(gert::InferDataTypeContext* context)
{
    const auto input_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, input_dtype);
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(AdaptiveAvgPool2d)
    .InferShape(InferShape4AdaptiveAvgPool2d)
    .InferDataType(InferDtype4AdaptiveAvgPool2d);
//  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//  InferDataType 在 op_host 目录通过链式调用注册 ❌（存量代码同样判 FAIL）
```

### 正确示例

```
activation/celu_v2/op_graph/celu_v2_graph_infer.cpp
```

```cpp
// 正例: 独立 infer 文件，实现与注册均在 op_graph 目录（celu_v2_graph_infer.cpp）
static ge::graphStatus InferDataTypeCeluV2(gert::InferDataTypeContext* context)
{
    ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, sizeDtype);
    return GRAPH_SUCCESS;
}
IMPL_OP(CeluV2).InferDataType(InferDataTypeCeluV2);
// 实现函数 + IMPL_OP 注册都在 op_graph/xxx_graph_infer.cpp ✅
```

### 注意事项

1. 本条与 HOST-2 的分工：目录内完全无 InferDataType 实现 → 报 HOST-2；有实现但位置在 op_host → 报本条 HOST-1。二者互斥，不重复报
2. `op_api/` 目录的 aclnn 代码不涉及 InferDataType 注册，命中本条触发词但无注册语句时 PASS
3. 检视意见中须注明迁移范围：仅 InferDataType，防止误删 InferShape

### 专属检视方法

**步骤1 — 定位**：在被检视算子目录下 grep `InferDataType`，收集实现函数定义（函数名含 InferDataType / InferDtype 且签名为 `gert::InferDataTypeContext*`）与注册语句（`IMPL_OP(...).InferDataType(...)` 或 `IMPL_OP_INFERSHAPE(...)...InferDataType(...)`）所在的文件路径。

**步骤2 — 目录判定**：
- 实现与注册均在 `op_graph/*.cpp` → PASS
- 实现或注册任一位于 `op_host/*.cpp` → FAIL(HIGH)。链式写法 `IMPL_OP_INFERSHAPE(OpName).InferShape(...).InferDataType(...)` 出现在 op_host 即 FAIL，**存量代码不做降级**

**步骤3 — 修复建议输出**（迁移仅限 InferDataType，InferShape 不动）：
1. 新增 `op_graph/xxx_graph_infer.cpp`：将 InferDataType 实现函数迁移至此，并用 `IMPL_OP(OpName).InferDataType(fn)` 注册
2. `op_host/xxx_infershape.cpp`：仅删除链式调用中的 `.InferDataType(fn)` 一节，**InferShape 的实现与 `IMPL_OP_INFERSHAPE(OpName).InferShape(fn)` 注册原地保留**（InferShape 放 op_host 合法，不受本条约束）

---

## HOST-2: REG_OP 注册的算子必须实现 InferDataType

**严重级别**：高

### 问题描述

当算子通过 `REG_OP(OP_NAME)` 在 `op_graph/xxx_proto.h` 中注册后，必须实现 `InferDataType` 函数。
- **实现位置**：`op_graph/xxx_graph_infer.cpp`（独立 infer 文件，使用 `IMPL_OP(OpName).InferDataType(...)` 注册）。**位置约束见本文件 HOST-1：InferDataType 禁止放置在 op_host 目录，op_host 链式写法属 HOST-1 违规**

缺少 `InferDataType` 会导致框架无法正确推导输出 dtype，引发运行时 dtype 不匹配错误。

本条只适用于 `op_graph/*_proto.h` 中存在 `REG_OP(OP_NAME)` 的算子。`*_def.cpp` 中的 `class Xxx : public OpDef` 与 `OP_ADD(Xxx)` 属算子信息库（OpDef）定义，**不代表已完成 `REG_OP` 注册**：既不能据此触发本条，也不能据此豁免本条——同一算子常同时具备 `REG_OP` 和 `OpDef` 两套注册。仅当整个算子目录都没有 `REG_OP` 时（只提供 OpDef 信息库），本条不适用，不得判缺失 `InferDataType`。

### 错误示例

> 以下算子在 `op_graph/*_proto.h` 中有 `REG_OP`，但**整个算子目录下（含 `op_host/` 和 `op_graph/`）均无 `InferDataType` 实现**。

```
pooling/avg_pool_v2/op_host/avg_pool_v2_infershape.cpp      ← 仅 .InferShape()，无 .InferDataType()
pooling/avg_pool/op_host/avg_pool_infershape.cpp             ← 仅 .InferShape()，无 .InferDataType()
pooling/avg_pool3_d/op_host/avg_pool3_d_infershape.cpp       ← 仅 .InferShape()，无 .InferDataType()
pooling/avg_pool3_d_grad/op_host/avg_pool3_d_grad_infershape.cpp  ← 仅 .InferShape()，无 .InferDataType()
```

```cpp
// 反例1: 仅有 InferShape，整个算子目录无 InferDataType（avg_pool_v2_infershape.cpp）
// op_graph/avg_pool_v2_proto.h: REG_OP(AvgPoolV2) ✅ 已注册
// 检查 range: 整个 pooling/avg_pool_v2/ 目录 — 无任何 InferDataType ❌
IMPL_OP_INFERSHAPE(AvgPoolV2).InferShape(InferShapeForAvgPoolV2);
//                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//                            只有 InferShape，缺少 .InferDataType(...) ❌

// 反例2: 仅有 InferShape，缺失 InferDataType（avg_pool_infershape.cpp）
// op_graph/avg_pool_proto.h: REG_OP(AvgPool) ✅ 已注册
// 检查 range: 整个 pooling/avg_pool/ 目录 — 无任何 InferDataType ❌
IMPL_OP_INFERSHAPE(AvgPool).InferShape(InferShapeForAvgPool);
//                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//                         缺少 .InferDataType(...) ❌

// 反例3: 仅有 InferShape，缺失 InferDataType（avg_pool3_d_infershape.cpp）
// op_graph/avg_pool3_d_proto.h: REG_OP(AvgPool3D) ✅ 已注册
// 检查 range: 整个 pooling/avg_pool3_d/ 目录 — 无任何 InferDataType ❌
IMPL_OP_INFERSHAPE(AvgPool3D).InferShape(InferShapeForAvgPool3D);
//                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//                           缺少 .InferDataType(...) ❌
```

### 正确示例

**唯一合规位置**（`op_graph/xxx_graph_infer.cpp`）：

```
activation/celu_v2/op_graph/celu_v2_graph_infer.cpp
```

```cpp
// 正例1: 独立 infer 文件，IMPL_OP 模式（celu_v2_graph_infer.cpp）
static ge::graphStatus InferDataTypeCeluV2(gert::InferDataTypeContext* context)
{
    ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, sizeDtype);
    return GRAPH_SUCCESS;
}
IMPL_OP(CeluV2).InferDataType(InferDataTypeCeluV2);
//      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 有 InferDataType ✅
```

### 注意事项

1. 本条与 HOST-1 的分工：目录内完全无 InferDataType 实现 → 报本条 HOST-2；有实现但位置在 op_host → 报 HOST-1。二者互斥，不重复报
2. 检查范围为整个算子目录（含 `op_host/` 与 `op_graph/`），不只看 infershape.cpp——无任何 InferDataType 匹配即为违规
3. 历史上曾将 `op_host/xxx_infershape.cpp` 中的 `IMPL_OP_INFERSHAPE(...)...InferDataType(...)` 链式写法认可为兼容位置（如 pooling/adaptive_avg_pool2d 等 5 个文件），现已禁止，位置约束见本文件 HOST-1

### 专属检视方法

```bash
# 1. 查找所有 REG_OP 注册
grep -rn "REG_OP(" --include='*proto*.h' op_graph/ 2>/dev/null

# 2. 对每个已注册的算子，搜索整个算子目录下是否有 InferDataType
grep -rn "InferDataType" <op_dir>/ --include='*.cpp' --include='*.h' 2>/dev/null | grep -v test

# 3. 无任何匹配即为违规（需搜索算子目录下的所有文件，不只看 infershape.cpp）
```

**逐步检视**：
1. 在 `op_graph/*_proto.h` 中找到 `REG_OP(OpName)`
2. 在 `op_graph/xxx_graph_infer.cpp` 中检查是否定义了 `InferDataType` 函数并用 `IMPL_OP(OpName).InferDataType(...)` 注册
3. 在 `op_host/xxx_infershape.cpp` 中发现 `IMPL_OP_INFERSHAPE(OpName)` 链式调用 `.InferDataType(...)` 的，位置违规转判 HOST-1（见本文件），本条不重复报
4. 仅 `.InferShape(...)` 无 `.InferDataType(...)` 则判为违规

---

## HOST-3: 获取的 platform 参数必须校验取值合法性

**严重级别**：高

### 问题描述

Host 侧（tiling/InferShape 等）获取的 platform 参数——coreNum/aicNum/aivNum、ubSize、blockSize 等——来自运行时环境查询，存在非法取值场景（查询失败返回 0、非目标平台、框架异常）。未校验直接使用将导致除零（如 `totalLength / coreNum`）、切分异常、buffer 计算错误等运行时故障。

**标准拦截写法**（来自真实修复范例 ops-nn PR#3963）：

```cpp
OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be > 0, got %ld", coreNum), return ge::GRAPH_FAILED);
```

### 错误示例

```cpp
// 反例1: coreNum 未校验直接作除数（ops-math PR#93 同类）
auto coreNum = platformInfo.GetCoreNumAiv();
int64_t perCoreNum = totalLength / coreNum;        // ❌ coreNum 可能为 0，除零

// 反例2: 无符号类型使用错误判断条件（ops-math PR#347）
uint64_t ubSize = platformInfo.GetUBSize();
OP_CHECK_IF(ubSize <= 0, ...);                     // ❌ uint64_t 恒非负，<= 0 语义错误，应为 == 0

// 反例3: GetPlatformInfo 返回未判空（ops-math PR#319 同类）
auto platformInfo = context->GetPlatformInfo();    // ❌ 返回指针需判空
auto coreNum = platformInfo->GetCoreNumAiv();
```

### 正确示例

```cpp
// 正例: 判空 + 按类型语义校验（修复范例结构，ops-nn PR#3963）
auto platformInfo = context->GetPlatformInfo();
OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is nullptr"),
            return ge::GRAPH_FAILED);

auto coreNum = platformInfo->GetCoreNumAiv();      // int64_t（有符号）
OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be > 0, got %ld", coreNum),
            return ge::GRAPH_FAILED);

uint64_t ubSize = platformInfo->GetUBSize();       // uint64_t（无符号）
OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize must be > 0"),
            return ge::GRAPH_FAILED);
```

### 注意事项

1. **类型匹配是本条要点**：有符号（int64_t）用 `<= 0`；无符号（uint64_t/uint32_t）用 `== 0`——对无符号写 `<= 0` 本身即判违规（语义错误）
2. 编译期常量（constexpr）不适用本条
3. 校验位置：Host/tiling 侧 `OP_CHECK_IF` 拦截并返回 `ge::GRAPH_FAILED`；不放 kernel 侧 ASSERT（ops-transformer PR#4377：「不要在kernel侧ASSERT，可以在tiling侧加corenum为0情况的拦截」）
4. 与 methodology 变量溯源的衔接：概要/溯源表中「硬件配置 → 硬件保证，构造阶段已校验」仅适用于框架基类流程已含校验的场景；代码独立获取（直接调 `GetCoreNumAiv()` 等）须自行校验，否则报本条
5. **关联防御提示（不计 FAIL，从严建议）**：platform 值参与无符号减法时防下溢（如 `ubSize - reservedBytes` 前校验 `ubSize > reservedBytes`，ops-math PR#2663/#2422、ops-nn PR#5364）；派生核数建议 `std::min(needCoreNum, coreNum)` 上限钳制（ops-math PR#2652/#2365）——发现缺失时在意见中附带提示，不单独判违规

### 专属检视方法

**步骤1 — 定位获取点**：`grep -nE "GetPlatformInfo|GetCoreNumAic|GetCoreNumAiv|GetUbBlockSize|GetUBSize" {file}`，收集每个 platform 参数获取位置及其后的首次使用点。

**步骤2 — 逐获取点核验**：
- 获取点与首次使用之间是否存在对应校验（判空 / `<= 0` / `== 0`，按类型匹配）
- 校验条件与变量类型匹配：有符号 `<= 0`；无符号 `== 0`——对无符号写 `<= 0` 本身即违规

逐对象判定依据：

| 检查对象 | 要求 | 判断依据 |
|---------|------|---------|
| `GetPlatformInfo()` 返回值 | 指针判空 | 返回指针解引用前必须非空（ops-math PR#319、ops-nn PR#431） |
| coreNum / aicNum / aivNum（有符号类型） | `<= 0` 拦截并返回失败 | 0 或负值导致除零、空切分（ops-math PR#93/#337/#399、ops-nn PR#3104） |
| ubSize / blockSize（无符号类型） | `== 0` 拦截并返回失败 | **类型匹配**：无符号类型恒非负，`<= 0` 语义错误（ops-math PR#347） |

**步骤3 — 豁免排除**：
- 编译期常量（`constexpr`，如 `BLOCK_SIZE = 32`）无需判 0（ops-nn PR#380）
- 依赖的框架基类流程中已含同项校验（如 tiling_base 基类 `GetPlatformInfo()` 已校验 coreNum==0，ops-nn PR#3347）——Grep 基类源码确认后可作负向证据，不报

**步骤4 — 范围过滤与意见输出**：PR 模式仅报 diff 新增/修改的获取点（存量未动代码按 methodology 范围外规则不进正文）；FAIL + confidence HIGH，fix_suggestion 给出按类型匹配的标准拦截写法。

---

## HOST-4: platform 参数须在 Tiling 方法中直接获取，禁止 TilingParse 经 compileInfo 传递

**严重级别**：高

### 问题描述

获取 platform 参数（coreNum/aicNum/aivNum、ubSize、blockSize 等）必须**在 Tiling 方法中通过 `context->GetPlatformInfo()` 直接获取**，禁止在 TilingParse 方法中获取后经 compileInfo 传递给 Tiling 方法。

- TilingParse 在**编译期**执行，Tiling 在**执行期**执行；platform 参数是运行时环境属性，编译期经 compileInfo 固化后，编译/执行环境不一致时（如 UT 未 mock、异构部署）取到过期值——ops-transformer PR#3712 中「原本通过 platform 获取 aivcore，改为 compileInfo 传递后 UT 行为漂移」即此差异的实证
- 传递链路引入赋值时序脆弱性：ops-math PR#3086 / #3151 中 `compileInfo->ubSize` 在赋值前被错误消息引用，显示 0 而非实际值——compileInfo 传递 platform 参数引发的实际缺陷
- 传递链路引入类型隐患：ops-math PR#2276 / #2951 中 CompileInfo 结构体 coreNum/ubSize 字段的类型不一致与格式化错误
- platform 参数可随时从 context 查询，经 compileInfo 序列化传递徒增体积与链路负担

### 错误示例

```cpp
// ❌ TilingParse（编译期）获取 platform 参数，经 compileInfo 传递给 Tiling
struct XxxCompileInfo {
    uint32_t coreNum;      // ❌ platform 参数进入 CompileInfo 结构
    uint64_t ubSize;       // ❌
};

ge::graphStatus TilingParse(gert::TilingParseContext* context)
{
    auto platformInfo = context->GetPlatformInfo();      // ❌ 编译期获取
    compileInfo->coreNum = platformInfo.GetCoreNumAiv();
    compileInfo->ubSize = platformInfo.GetUBSize();
    ...
}

ge::graphStatus Tiling(gert::TilingContext* context)
{
    auto coreNum = compileInfo->coreNum;                 // ❌ 执行期读取固化值
    ...
}
```

### 正确示例

```cpp
// ✅ Tiling 方法中直接获取，并按 HOST-3 校验
ge::graphStatus Tiling(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is nullptr"),
                return ge::GRAPH_FAILED);

    auto coreNum = platformInfo->GetCoreNumAiv();        // ✅ 执行期直接获取
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum must be > 0, got %ld", coreNum),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = platformInfo->GetUBSize();
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize must be > 0"),
                return ge::GRAPH_FAILED);
    ...
}
```

### 注意事项

1. 与 TOPK-4（ascendc-topk.md）的边界：TOPK-4 管**算子属性**禁止 CompileInfo 传递（`GetAttrPointer` 等）；本条管 **platform 参数**的获取位置。对象不同，独立判定，同现可双报
2. 与 HOST-3 联动：Tiling 中直接获取后，须按 HOST-3 校验取值合法性（判空 + 类型匹配零值拦截）
3. compileInfo 本身是合法机制（传递编译期确定的配置信息）——本条只禁 platform 参数（运行时可从 context 查询的环境参数）走此通道
4. 本条为团队规范指令（规则 owner 明确提供），真实案例（时序缺陷/类型隐患/UT 语义漂移）作为该模式实际危害的佐证

### 专属检视方法

**步骤1 — 定位**：`grep -n "TilingParse" {file}` 定位 TilingParse 方法体；`grep -nE "coreNum|aicNum|aivNum|ubSize|blockSize" {file}` 收集 platform 参数的使用点。

**步骤2 — 传递路径判定（任一端命中即 FAIL）**：
- **写端**：TilingParse 方法体内调用 `GetPlatformInfo`/`GetCoreNumAic`/`GetCoreNumAiv` 等获取 platform 参数并写入 compileInfo → FAIL
- **读端**：Tiling 方法内从 compileInfo 读取 platform 参数字段（`compileInfo->coreNum` 等）使用 → FAIL
- **辅助线索（不计 FAIL）**：CompileInfo 结构体/序列化字段中含 platform 参数名（coreNum/ubSize/blockSize 等）时，深入检查读写两端——结构字段本身不报，避免历史遗留死字段误报

**步骤3 — 豁免排除**：compileInfo 中的合法编译期配置字段（tilingKey 派生的编译期常量、socVersion 静态信息等非运行时可查询的环境参数）不报。

**步骤4 — 范围过滤与意见输出**：PR 模式仅报 diff 新增/修改的传递路径（存量未动代码按 methodology 范围外规则不进正文）；FAIL + confidence HIGH，fix_suggestion 给出「Tiling 内直接获取 + HOST-3 校验」的完整改写。

---

## HOST-5: Host 侧全量输入 Tensor 须做空张量闭环校验，禁止未防护透传至 AI Core

**严重级别**：高

### 问题描述

多输入算子的 Host 侧代码（`op_api/` L2 入口与 L0 路由、`op_host/` `CheckSupport` 与 Tiling）必须对**全部输入 Tensor**（不仅限于主输入 `self`/`x`，还包含辅助输入 `source`/`updates`/`mask`/`indices`/`weight` 等）建立空张量（含 0 长度维度、元素总数为 0，底层设备指针可能为 `nullptr`）的闭环处理：要么在入口按算子契约与平台分支安全提前返回/拦截，要么核实下游路由、Tiling 与 Kernel 均完整支持该输入为 0 元素。

典型违规形态包括：

1. **L2 入口不对称判空与透传**：`op_api/aclnn_*.cpp` 仅对部分主输入调用 `IsEmpty()` 提前返回（如仅检查 `selfRef->IsEmpty() || mask->IsEmpty()`），却遗漏辅助输入（如 `source->IsEmpty()`）并将其原样透传（`sourceContiguous = source`）至不支持空 Tensor 的平台分支或 AI Core 路径。
2. **L0 / OpDef 路由未排除空 Tensor**：`op_api/` 中的 `CheckSupport*` / `IsAiCoreSupport` 或 `op_host/*_def.cpp` 中的 `CheckIfAICoreSupported` 仅核对部分维度（如末维相等），未排除空 Tensor，导致 0 元素辅助输入（如 `source=(0, 8)`）被误路由至未防护的 AI Core 实现。
3. **Tiling 未校验辅助输入真实元素数**：Tiling（如 `CheckOpInputShape`）未检查各输入自身的 `GetShapeSize() == 0` / 零长度维度，甚至仅依据主输入（如 `x`/`mask`）的 shape 推导辅助输入长度（如 `totalUpdatesNum = totalMaskLength * updatesLineNum`），掩盖辅助输入为空的事实，将非零长度与可能为 `nullptr` 的空 Tensor 设备指针一同下发给 Kernel。

**适用范围划界**：本条检查 Host 侧跨层（L2 入口、L0/OpDef 路由、Tiling）对全量输入 Tensor 的空张量（0 元素）闭环处理，并在该类缺陷上作为主报条款。不检查裸指针判空（见 `ascendc-red-line.md` RED-6）；Tiling 层的固定 rank、维度范围、广播关系、dtype 与派生溢出仍由 `ascendc-topk.md` TOPK-6 主报，仅 0 元素空张量闭环及「由主输入推算长度掩盖辅助输入为空」由本条主报；`ascendc-precision-rules.md` PREC-4（`默认启用: false`，按需精度检视启用）不替换本条主报，仅在精度/跨层场景补充动态维、optional、合法空张量的输出语义及 Kernel 消费端精度证据。

### 错误示例

```cpp
// 反例1: L2 入口仅对部分输入 IsEmpty() 提前返回，辅助输入 source 空 Tensor 原样透传至 910B AI Core
// （ops-nn index/masked_scatter/op_api/aclnn_masked_scatter.cpp，Issue #5149 修复前）
if (selfRef->IsEmpty() || mask->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
// ❌ 未对 !IsRegbase()（910B）分支拦截 source->IsEmpty()
const aclTensor* sourceContiguous = nullptr;
if (source->IsEmpty()) {
    sourceContiguous = source;          // ❌ 0 元素空 Tensor（如 (0, 8)）原样透传向下游
} else {
    sourceContiguous = l0op::Contiguous(source, uniqueExecutor.get());
    CHECK_RET(sourceContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
}
if (!Ops::NN::AclnnUtil::IsRegbase()) {
    opOut = l0op::MaskedScatter(selfRefContiguous, maskBool, sourceContiguous, uniqueExecutor.get());
}
```

```cpp
// 反例2: L0 路由与 910B Tiling 未校验 source/updates 是否为空 Tensor，且按主输入推算 totalUpdatesNum
// （ops-nn PR #3578: index/masked_scatter/op_api/masked_scatter.cpp & op_host/arch32/masked_scatter_tiling.cpp）
static bool CheckSupportV1(const aclTensor* self, const aclTensor* mask, const aclTensor* source)
{
    ...
    // ❌ 仅检查末维相等，未检查 source->IsEmpty()；source=(0, 8) 时仍返回 true 并路由进 MaskedScatterAiCore
    if (maskShape.GetDim(maskDimNum - 1) != selfShape.GetDim(selfDimNum - 1) &&
        !(maskShape.GetDim(maskDimNum - 1) == 1 &&
          selfShape.GetDim(selfDimNum - 1) == sourceShape.GetDim(sourceDimNum - 1))) {
        return false;
    }
    return true;
}

ge::graphStatus MaskedScatterV1Tiling::CheckOpInputShape(const gert::TilingContext* context)
{
    ...
    // ❌ 未检查 updatesShape.GetShapeSize() == 0，反由 x/mask 推算 totalUpdatesNum 传给 Kernel
    updatesLineNum = xShape.GetDim(xDimNum - 1);
    totalUpdatesNum = totalMaskLength * updatesLineNum;  // updates=(0, 8) 时仍得出 32
    return ge::GRAPH_SUCCESS;
}
```

### 正确示例

```cpp
// 正例1: L2 入口按平台分支补齐 source 空 Tensor 提前返回（ops-nn PR #9197）
if (selfRef->IsEmpty() || mask->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

if (!Ops::NN::AclnnUtil::IsRegbase() && source->IsEmpty()) {
    // ✅ 910B 分支显式拦截空 source，避免透传空设备指针进入未防护的 AI Core 实现
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
```

```cpp
// 正例2: L0 路由与 Tiling 均显式核验辅助输入是否为空 Tensor，并按真实元素数做边界闭环
static bool CheckSupportV1(const aclTensor* self, const aclTensor* mask, const aclTensor* source)
{
    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        return false;
    }
    if (self->IsEmpty() || mask->IsEmpty() || source->IsEmpty()) {
        return false;  // ✅ 未支持空 Tensor 的 AI Core 模板显式排除，不放行空输入
    }
    ...
}

ge::graphStatus MaskedScatterV1Tiling::CheckOpInputShape(const gert::TilingContext* context)
{
    ...
    // ✅ 校验 updates 自身元素数，禁止仅由 x/mask 掩盖空输入
    int64_t updatesElems = updatesShape.GetShapeSize();
    if (updatesElems == 0) {
        OP_LOGE(context->GetNodeName(), "updates tensor is empty and unsupported by MaskedScatterV1.");
        return ge::GRAPH_FAILED;
    }
    ...
}
```

### 注意事项

1. **禁止盲信上游存在 `IsEmpty()`**：检视 `op_api/` 路由、`op_host/*_def.cpp` 或 `*_tiling.cpp` 时，即使看到调用方 `aclnn_*.cpp` 中有 `IsEmpty()` 判断，也必须逐一核对条件覆盖了**哪些输入**以及**哪些平台分支**——常见漏检正是只拦了主输入却放行了辅助输入，或只覆盖了 aclnn 路径而未覆盖 GE 图模式入口
2. **区分合法空 Tensor、Kernel 侧额外防护与真正错误**：不能把「Host 透传了空 Tensor」一律判为错误。例如 `masked_scatter` 中 `mask_true` 位于 Device 侧，Host 执行前无法判定数据依赖合法性；若对应平台分支的 Tiling 下发了**真实元素数**（如 `updateEleNums = 0`）或显式空标志，且**已查阅源码核实**下游 Kernel/AICPU 存在完整 0 元素守卫（合法无消费分支绝不解引用/搬运空 GM，非法分支按契约报错），则 Host 透传属于**非错误（PASS）**。仅在**已核实下游未防护**或 **Host 自身已确定出错**（除零、`SetBlockDim(0)`、空指针解引用等）时判 `FAIL`；缺失下游 Kernel 源码证据时不得推定未防护，须降级为 `SUSPICIOUS`
3. **与 RED-6 / TOPK-6 / PREC-4 的归属边界**：`RED-6` 关注指针变量本身为 `nullptr` 的解引用；`TOPK-6` 主报 Host/Tiling 通用输入校验（固定 rank、维度范围、广播、dtype、派生数值溢出）；`PREC-4` 为 `默认启用: false` 的按需精度规则，仅补充动态维、optional、合法空张量输出语义及 Kernel 消费端精度证据；本条（`HOST-5`）为默认必检主规则，主报 Host 侧多输入 Tensor（尤其是辅助输入）的 0 元素空张量入口/路由/Tiling 闭环及防未防护透传至 AI Core，同一空张量透传缺陷在 `HOST-5`、`TOPK-6` 与 `PREC-4` 之间不重复计数

### 专属检视方法

**步骤1 — 枚举全量输入 Tensor**：列出被检算子在 `op_api/`（L2 入口、L0 分发）、`op_host/`（`OpDef::CheckSupport`、Tiling）接收的全部输入 Tensor（同时列出主输入与辅助输入，如 `self`/`x`、`mask`、`source`/`updates`、`indices`、`weight` 等）。

**步骤2 — 逐输入代入「单辅助输入为空」推演全链路**：对步骤1中的每个输入 Tensor，分别代入「其余输入非空、仅该输入为空 Tensor（如 shape 为 `(0, N)`，元素总数为 0、设备 GM 指针可能为 `nullptr`）」的场景，逐层核验：

1. **L2 入口（`aclnn_*.cpp`）**：检查 `IsEmpty()` 提前返回是否覆盖该输入；若存在「主输入提前返回、该输入仅跳过 `Contiguous` 后原样透传（如 `if (src->IsEmpty()) { srcContiguous = src; }`）」的不对称处理，继续追踪其进入的每一个平台分支（如 `IsRegbase()` 与 `!IsRegbase()`）。
2. **L0 / OpDef 路由（`op_api/*.cpp`、`*_def.cpp`）**：检查 `CheckSupport*`、`IsAiCoreSupport`、`CheckIfAICoreSupported` 是否将空 Tensor 放行至 AI Core 实现（如仅比较 `dimNum` 或末维长度而未判断 `IsEmpty()` / `GetShapeSize() == 0`）。
3. **Tiling 与下游 Kernel 跨层核验（`*_tiling.cpp` + 对应平台 Kernel）**：检查 Tiling 是否显式校验该输入自身元素数为 0，是否错误地仅用主输入 shape 推算该输入长度（如 `totalUpdatesNum = totalMaskLength * updatesLineNum`）；随后**必须追踪至目标平台的下游 Kernel 实现**（或回退的 AICPU 实现），确认 Kernel 是否收到真实元素数/空标志并跳过对空 GM 的绑定与搬运，禁止只看 Host 代码便推定下游未防护。

**步骤3 — 三档判定与非错误豁免边界**：

- **非错误豁免（`PASS`）**：满足以下任一且**已查阅源码证实**：
  - Host 已在对应平台分支安全提前返回（如 L2 `IsEmpty()` 返回 `workspaceSize = 0`），或 L0/OpDef 路由返回 `false` 回退至已核实支持空输入的 AICPU/通用实现；
  - **Kernel 侧有完整额外考虑**：Tiling 下发真实元素数（如 `updateEleNums = 0`）/ 显式空标志 / 独立 `TilingKey`（未以主输入伪造长度驱动空 GM 搬运），且 Kernel 源码证实 0 元素或合法无消费分支（如 `mask == 0` / `updatesNum == 0`）绝不解引用或搬运空 GM，无除零/越界，且运行时契约允许空地址入参；
  - 该输入属于可选输入（OPTIONAL）且代码已通过空状态分支跳过全部消费点。
- **明确错误（`FAIL` + `HIGH`）**：满足以下任一确定性证据：
  - **跨层实证下游未防护**：Host 放行 0 元素空 Tensor，且已核实对应平台下游 Kernel 未接收真实 0 元素长度/空标志，或以伪造非零长度绑定并无条件搬运空 GM、解引用空指针或在合法空场景出错；
  - **Host 自身已确定出错（不依赖 Kernel）**：空 Tensor 放行后在 Host 内部即触发除零（如 `usedCoreNum == 0`）、`SetBlockDim(0)`、空指针解引用，或违反已确认的框架/运行时非空设备地址约束。
- **跨层证据不足（`SUSPICIOUS`）**：仅见 Host 放行空 Tensor 或 Tiling 未显式判空，但**检视材料缺失对应平台下游 Kernel 源码或运行时契约**，无法核实 Kernel 是否有额外空张量守卫时，按 `core/methodology.md` 跨层证据原则**禁止推定未防护判 `FAIL/HIGH`**，应判 `SUSPICIOUS`（`MED`/`LOW`）并明确列出待核实的 Kernel 侧守卫条件。

**步骤4 — 范围过滤与意见输出**：PR 模式重点检视 diff 新增/修改的 Host 入口、平台路由、CheckSupport 与 Tiling（允许读取同算子 `op_api/aclnn_*.cpp` 等调用方与对应平台 `op_kernel/` 下游代码完成跨层核验）；确认 `FAIL` 时归类 `lv1 / shape/校验缺失`，在 `problem_desc` 中逐项写明每个输入 Tensor、平台分支与下游 Kernel 核验结论（证据不足判 `SUSPICIOUS` 时写明具体缺口），在 `fix_suggestion` 中给出明确防护方案（L2 按平台判空提前返回、L0/OpDef 路由拦截、Tiling 真实元素数校验或 Kernel 侧显式 0 元素守卫）。

---

## HOST-6: Tiling 的容量与循环预算必须按 Kernel 实际计算 dtype 推导

**严重级别**：高

### 问题描述

Host Tiling 在推导单次处理元素上限、循环次数、尾块长度或 UB 容量预算时，必须使用 Kernel 在该 TilingKey 分支**实际消费的计算/中间 dtype**（Cast 的源类型或模板参数 `T2`）的字节数，不得直接使用输出存储 dtype 的字节数。存在 dtype 转换的路径（如 BF16、INT8、UINT8 等输出在 Kernel 中先以 float/half 计算再 Cast 回输出）时，Kernel 的 `maxOutNum`/buffer 大小按中间 dtype 计算，而 Host 若按输出 dtype 计算会得到更大的 `maxOutNum`，导致 `outerLoopNum`/`outerLoopTail`/`innerLoop*` 等分块参数与 Kernel 实际循环边界不一致：轻则漏写输出，重则尾块 `loopTail` 超过 Kernel 的 `maxOutNum`，在 `Cast(outLocal, ubNeedCast, retR, loopTail)` 或 `ubNeedCast[maxOutNum - loopTail]` 处发生 UB 越界写/负下标访问并运行时报错（真实案例：ops-math LinSpace BF16 输出连续调用报错，ops-math PR #1704 / Issue #1004）。

本条检查 Host Tiling 与 Kernel 共同使用的容量/分块常量是否同源、同单位、同 dtype 基准，主报「Host 容量/循环预算未按 Kernel 实际计算 dtype 推导」这一类跨层契约缺陷。单侧 buffer 容量对齐、多缓冲与生命周期仍按 PREC-8（按需精度规则）核验；元素/字节单位混用按 PREC-1 核验；同一根因以本条为主报条款，不重复计数。

### 错误示例

```cpp
// ops-math math/lin_space/op_host/lin_space_tiling.cpp（PR #1704 修复前）
inline static int64_t CalcMaxOutNum(const ge::DataType outDataType, const gert::TilingContext* context)
{
    int32_t outTypeSize = ge::GetSizeByDataType(outDataType);   // ❌ 按输出存储 dtype 取字节数
    ...
    return OUT_SIZE / outTypeSize;
}
// 同一算子 op_kernel/lin_space_with_big_shape_and_cast.h：
template <typename T1, typename T2>   // T1=输出 dtype，T2=计算 dtype
class LinSpaceWithBigShapeAndCast : public LinSpaceBase<T2> {
    constexpr static int32_t maxOutNum = outSize / sizeof(T2);   // ❌ Kernel 实际按计算 dtype
    ...
    pipe.InitBuffer(castBuf, maxOutNum * sizeof(T2));
};
// BF16 输出：T1=bfloat16_t(2B)、T2=float(4B)
// Host 算得 maxOutNum=8192，Kernel maxOutNum=4096；outerLoopNum/loopTail 与 Kernel 不一致，
// 例如 numPerCore=8191 时 Host 给出 loopNum=1、loopTail=8191，Kernel 的
// Cast(outLocal, ubNeedCast, retR, loopTail) 向仅 4096 元素的 outLocal 写入 8191 个元素。
```

### 正确示例

```cpp
// PR #1704 修复：把输出 dtype 映射到 Kernel 实际计算 dtype 后再求字节数
inline static int64_t CalcMaxOutNum(const ge::DataType outDataType, const gert::TilingContext* context)
{
    ge::DataType calcDataType = outDataType;
    if (outDataType == ge::DT_BF16 || outDataType == ge::DT_INT32) {
        calcDataType = ge::DT_FLOAT;        // ✅ T2=float 的 Cast 路径
    } else if (outDataType == ge::DT_INT8 || outDataType == ge::DT_UINT8 ||
               outDataType == ge::DT_INT16) {
        calcDataType = ge::DT_FLOAT16;      // ✅ T2=half 的 Cast 路径
    }
    int32_t outTypeSize = ge::GetSizeByDataType(calcDataType);
    ...
    return OUT_SIZE / outTypeSize;
}
// 更优：把 maxOutNum/容量预算定义为 Host 与 Kernel 共享的单一来源（同一常量或生成配置），
// 按 TilingKey 的模板实参 T1/T2 逐 dtype 对账，避免两侧各写一份常量再次漂移。
```

### 注意事项

1. **按 TilingKey × dtype 全量对账**：列出每个 dtype 在 `op_kernel` 入口的 `TILING_KEY_IS` 分支、Kernel 模板实参（`T1` 输出类型、`T2` 计算/中间类型）及对应 `constexpr maxOutNum = outSize / sizeof(...)`、`InitBuffer` 尺寸；再对照 Host `CalcMaxOutNum`、`CeilDiv` 循环数推导实际使用的 `GetSizeByDataType(...)` 实参。只核对「没有 Cast 的 dtype」不算完成。
2. **代入边界值验证闭合**：至少代入 `numPerCore == Host maxOutNum`、`tailNum == Host maxOutNum`、`tailNum > Kernel maxOutNum` 等边界，验证 `outerLoopNum`/`outerLoopTail`/`outerTailLoopNum` 与 Kernel 循环的 `loopNum`/`loopTail` 是否一致；存在反向/尾核路径时同样代入其 `ub[maxOutNum - loopTail]` 等索引。
3. **区分计算 dtype 与输出 dtype**：`GetSizeByDataType(outDataType)` 只有在 Kernel 该路径直接用输出 dtype 计算（无更高位宽中间量）时才与预算一致；凡模板里出现 `T1`/`T2` 双类型或 Cast，必须按 `T2` 的字节数计算。
4. **与 PREC-1 / PREC-8 / RED-2 的边界**：PREC-1 为默认启用 false 的按需精度规则，关注 Host/Kernel 元素量、字节量与剩余量闭合；PREC-8 关注 buffer 峰值与生命周期；RED-2 关注数组下标越界。本条为默认必检的 Host 主规则，主报「Host Tiling 容量/循环预算未按 Kernel 实际计算 dtype 推导」这一根因，同一根因不重复计数。

### 专属检视方法

**步骤1 — 定位 Host 预算**：在 `op_host/*_tiling.cpp` 搜索 `maxOutNum`、`GetSizeByDataType`、`OUT_SIZE`、`CeilDiv`、`outerLoop`、`innerLoop`、`tail` 等，记录每个容量/循环参数由哪个 dtype 的字节数推导。

**步骤2 — 对齐 Kernel 实参**：在对应 `op_kernel/` 中找到该 dtype 的 TilingKey 分支与模板实例化（如 `LinSpaceWithBigShapeAndCast<bfloat16_t, float>`），记录其 `constexpr` 容量、`InitBuffer` 字节数和循环边界所用的类型。

**步骤3 — 逐 dtype 闭合**：按「TilingKey × dtype」列出 Host 预算值、Kernel 预算值与 `loopNum`/`loopTail` 推导，代入尾块边界值检查是否存在漏写或越界索引；能闭合出越界/漏写路径判 FAIL/HIGH，Kernel 源码缺失时判 SUSPICIOUS/MED 并列出缺口。

**步骤4 — 意见输出**：`problem_desc` 写明具体 dtype、TilingKey、Host/Kernel 两侧 `maxOutNum` 数值及受影响的循环/尾块路径；`fix_suggestion` 给出按计算 dtype 推导或共享单一常量的改法，并补充该 dtype 的边界用例（含连续调用）。

---

## HOST-7: L2_DFX_PHASE_1/2 宏的接口名与参数列表必须与函数签名一致

**严重级别**：中

### 问题描述

ACLNN 接口实现中的 DFX 打点宏必须与该函数的签名逐项一致：

- `L2_DFX_PHASE_1(接口名, DFX_IN(...), DFX_OUT(...))` 的接口名须与当前实现的接口对应（第一段接口 `aclnnXxxGetWorkspaceSize` 对应 `aclnnXxx`，第二段接口 `aclnnXxx` 对应 `aclnnXxx`）；
- `DFX_IN(...)` 须按函数签名中的顺序列出全部**输入**参数（张量参数及 dim、keepDim、dtype 等标量/属性参数），不得遗漏、多余、错名或调换顺序；
- `DFX_OUT(...)` 须列出函数签名中的**输出张量**参数；`workspaceSize`、`executor`、`stream` 等框架参数按同仓库既有约定不列入。

函数签名增删或重命名参数后，DFX 宏未同步更新是最常见的违规形态：DFX_IN 引用了不存在的形参名会编译失败；参数遗漏/顺序错位/张冠李戴会使 DFX 采集与实际签名不符，日志与执行器信息错位，影响问题定位。

### 错误示例

```cpp
aclnnStatus aclnnFooGetWorkspaceSize(
    const aclTensor* self, int64_t dim, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // ❌ 签名有 dim 但 DFX_IN 遗漏；out 被写进 DFX_IN；接口名与实现不符
    L2_DFX_PHASE_1(aclnnBar, DFX_IN(self, out), DFX_OUT());
    ...
}
aclnnStatus aclnnFoo(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnOther);  // ❌ 与函数名 aclnnFoo 不一致
    ...
}
```

### 正确示例

```cpp
aclnnStatus aclnnFooGetWorkspaceSize(
    const aclTensor* self, int64_t dim, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // ✅ 接口名对应；DFX_IN 按签名顺序列全输入（self、dim）；DFX_OUT 列输出张量 out
    L2_DFX_PHASE_1(aclnnFoo, DFX_IN(self, dim), DFX_OUT(out));
    ...
}
aclnnStatus aclnnFoo(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFoo);  // ✅ 与函数名一致
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
```

### 注意事项

1. **以当前函数签名为唯一基准**：逐个函数对照形参名与顺序，不凭记忆或从其他接口复制；重点检查近期修改过签名的接口（新增/删除/重命名参数）。
2. **只列签名中的业务参数**：`workspaceSize`/`executor`/`stream` 等框架参数不列入 DFX_IN/DFX_OUT，按同仓库同类接口的既有写法核对。
3. **接口名对应关系**：`L2_DFX_PHASE_1` 的接口名取对应算子 API 名（如 `aclnnCast`），`L2_DFX_PHASE_2` 与第二段函数名一致；不要出现从其他算子复制粘贴残留的接口名。
4. **与 LOG 规则边界**：本条只检查 DFX 宏的接口名/参数列表与函数签名一致；DFX 打印内容、错误码与日志语义按 ascendc-log.md 的 LOG 条款核验。

### 专属检视方法

**步骤1 — 读函数签名**：在 `op_api/aclnn_*.cpp` 中定位每个 `aclnn*GetWorkspaceSize` 与 `aclnn*` 实现，记录形参名、类型与顺序，区分输入参数、输出张量参数与框架参数。

**步骤2 — 比对 DFX 宏**：定位 `L2_DFX_PHASE_1(...)` 与 `L2_DFX_PHASE_2(...)` 行，逐项核对：接口名是否与当前函数对应；`DFX_IN(...)` 的参数名集合与顺序是否等于签名中的输入参数；`DFX_OUT(...)` 是否等于签名中的输出张量参数；有无遗漏、多余、错名。

**步骤3 — 判定**：DFX_IN/DFX_OUT 与签名不一致（引用不存在的形参、遗漏/多出输入、顺序错位、接口名不符）→ FAIL/MED；仅在源码不可得或签名无法确认时判 SUSPICIOUS。

**步骤4 — 意见输出**：`problem_desc` 写明函数名、签名参数列表、DFX 宏实际参数列表及差异项；`fix_suggestion` 给出与签名一致的正确宏写法并提醒同步检查同文件其他接口的 DFX 宏。

---

## HOST-8: 整型转 float32 等浮点类型前必须检查精度损失与取值范围

**严重级别**：高

### 问题描述

在 shape、维度、索引、偏移、分块数、元素个数等要求精确整数语义的计算中，将 int32/int64 整型值转换为浮点类型（尤其 float32，仅 24 位有效尾数，只能精确表示 |v| ≤ 2^24 的整数）之前，必须确认转换不会丢失所需精度或溢出：要么保持整数运算，要么在转换前校验值域/精度满足要求（如 float32 场景检查 |v| ≤ 2^24，或证明结果不受舍入影响）。未检查的转换会静默舍入低位，产生错误 shape/尺寸；后续把浮点结果转回整数时，超出目标类型可表示范围的值还会触发未定义行为。

本条主报「整型到浮点的转换缺少精度/范围检查，导致低位丢失」。与 TOPK-8 的边界：TOPK-8 主报「可整数计算却无依据转浮点」的选型违规（例如本应整数 `CeilDiv` 却用 float 除法+`ceil` 计算维度）；本条补充「确需转浮点时未检查可精确表示范围」的精度损失。同一处转换以 TOPK-8 为主报时不重复计数；若代码在合法的浮点运算中未检查整型输入范围，以本条报告。

### 错误示例

```cpp
// ❌ int64 差值直接转 float 再除、ceil：end - begin > 2^24 时低位被舍入
// ops-math StridedSliceV3 infershape（Issue #996，修复 PR #1646）
int64_t cur_out_size = static_cast<int64_t>(
    std::ceil((end_value - begin_value) / static_cast<float>(step_value)));
// end_value - begin_value = 33554433、step_value = 1 时，精确结果 33554433，
// float 舍入后得到 33554432，写回 out_shape->SetDim 导致大 shape 推导错误。
```

### 正确示例

```cpp
// ✅ 尺寸等精确整数语义保持整数运算
int64_t cur_out_size = Ops::Base::CeilDiv(end_value - begin_value, step_value);

// ✅ 确需转 float 时先校验可精确表示范围（|v| <= 2^24）或给出明确的精度/范围依据
if (value < -kFloatExactIntLimit || value > kFloatExactIntLimit) {
    OP_LOGE(context, "value %ld exceeds float32 exact integer range", value);
    return ge::GRAPH_FAILED;
}
float f = static_cast<float>(value);
```

### 注意事项

1. float32 的 24 位有效尾数（含隐含位）只能精确表示 |v| ≤ 2^24 = 16777216 的整数；2^24+1、2^24+3 等会舍入到相邻偶数。
2. 浮点转整数前还需保证值有限（非 NaN/Inf）且处于目标类型可表示范围，否则是未定义行为；参见 TOPK-8 注意事项。
3. 真实案例：ops-math Issue #996「StridedSliceV3 infershape 在大 shape 场景下推导结果错误」及修复 PR #1646（改为整数 `Ops::Base::CeilDiv` 并增加 `stepValue == 0` 校验）。
4. 本条与 TOPK-8 不重复计数：尺寸/索引/分块数本可整数计算却被转浮点的，以 TOPK-8 为主报；合法浮点计算中缺少整型输入范围/精度检查的，以本条为主报。

### 专属检视方法

**步骤1 — 找转换点**：搜索 `static_cast<float>`、`(float)`、`float(...)` 及隐式转换，记录被转换的整型变量（int32/int64）及其语义（shape/维度/索引/偏移/分块数/元素个数）。

**步骤2 — 代入边界值**：对 float32 转换，代入 |v| 刚超过 2^24 的整数（如 16777217、33554433）以及更大 int64 值，比较精确整数结果与经 float 运算后的结果；检查后续是否转回整数、是否写回 shape/尺寸/偏移。

**步骤3 — 判定**：转换前无值域/精度校验且存在可合法触发丢精度/溢出的路径 → FAIL/HIGH；需转浮点但已校验范围/精度或已证明结果一致 → PASS；缺少输入范围证据 → SUSPICIOUS/MED。

**步骤4 — 意见输出**：`problem_desc` 写明转换表达式、被转换的整型语义、代入的边界值与精确/实际结果；`fix_suggestion` 优先给出整数等价写法（如 `CeilDiv`），确需浮点时给出范围/精度校验代码。

---

## HOST-9: Host Tiling 定长数组写入必须证明容量覆盖所有动态维度

**严重级别**：高

### 问题描述

Host Tiling 中的固定数组、`std::array`、固定 `resize` 的 vector 以及 TilingData 定长数组，其写入下标和循环上界必须在首次写入前证明不超过容量。`shapeInfo_.dim`、`permSize`、`GetDimNum()` 及其派生值都可能受输入 shape 影响，不能直接作为定长数组的写入上界。

本条同时检查被调用函数继续写入同一数组的路径。对 `NDDMA_MAX_DIM_NUM` 等容量常量，必须比较简化后的有效维数，而不是只比较原始 rank。合法的高维输入存在独立模板或 TilingKey 路径时，不能通过把支持范围收窄为数组容量来替代路径保护。

### 错误示例

```cpp
constexpr int64_t NDDMA_MAX_DIM_NUM = 5;
int64_t expandedPerm_[NDDMA_MAX_DIM_NUM];

void Expand(int64_t dim)
{
    for (int64_t i = 0; i < dim; ++i) {
        expandedPerm_[i] = perm_[i];
    }
}
```

当 `dim` 为 6～8 时，合法输入会在 Host 侧写出数组边界。

### 正确示例

```cpp
if (shapeInfo_.dim <= NDDMA_MAX_DIM_NUM) {
    NDDMADimExpand();
    GetInUbShapeInfo();
    GetIntervalInfo();
}
```

保护条件必须覆盖所有依赖五维数组的后续计算。若高维路径使用其他字段，仍需沿 TilingKey 和 Kernel 消费路径确认这些字段足以闭合该路径。

### 注意事项

1. 先检查数组声明和容量，再检查每个写入点。后续的 rank 或 shape 校验不能修复已经发生的越界写入。
2. `RemoveAxis`、`MergeAxis` 或其他 shape 简化操作之后，应使用实际参与写入的有效维数进行比较。
3. 不能把合法 rank 6～8 输入直接改成失败路径。需要确认算子契约、TilingKey 和对应 Kernel 是否提供其他实现。
4. `RED-2` 负责实际数组访问越界，本条负责 Host Tiling 的定长数组与动态维度容量闭环。同一越界问题以 `RED-2` 为主结论时，本条作为 Host 专项依据，不重复计数。

### 专属检视方法

1. 列出当前类和 TilingData 中所有固定容量数组，记录数组名、容量常量、声明文件和用途。
2. 搜索这些数组的全部写入点，记录下标表达式、循环上界、调用函数和保护条件。
3. 沿调用链展开写入函数及其后续消费者，证明每条可达路径都满足 `index < capacity`。
4. 对 `shapeInfo_.dim`、`permSize`、`GetDimNum()` 及派生计数分别构造边界值，至少覆盖容量、容量加一和算子声明的最大合法值。
5. 对高维路径核对 BIG_DIM、SMALL_SHAPE 或其他模板分支，确认跳过的定长数组不会被后续路径读取。
6. 只有找到位于首次写入前、保护同一个实际变量的上游校验时，才能将该路径作为有效防御证据。

## HOST-10: Host 侧全量输入 Tensor 须闭环处理非连续输入，禁止未连续化、未拒绝即透传至按连续布局处理的下游

**严重级别**：高

### 问题描述

aclnn 接口收到的 `aclTensor` 可能是带 stride 的非连续视图（如转置 `transpose(0, 1)`、隔行切片 `[::2, :]`，或 storage shape 与 view shape 不一致的 Tensor），其逻辑 shape 与设备内存排布不满足行主序连续关系。Host 侧必须对**全部输入 Tensor**（不仅主输入 `self`/`x`，还包含 `seedTensor`/`offsetTensor`/`weight`/`bias`/`mask`/`indices` 等辅助输入与可选输入）逐一建立非连续输入闭环。本条按 aclnn 接口的实现方式分两类检查：

- **手写 `op_api/` 入口的算子**（L2 入口、L0 路由、`op_host/` Tiling）：每个输入满足以下任一形态——入口按算子契约显式拒绝非连续输入并返回错误；入口经 `l0op::Contiguous` 连续化且后续仅使用其返回值；Tiling 与下游 Kernel 已核实按 stride 或 storage shape 寻址；算子契约本身不支持非连续输入，且接口文档已明确标注该输入为不支持（须连续）。
- **自动生成 aclnn 接口的算子**（算子目录下无 `op_api/`）：非连续输入的处理方式由 `op_host/*_def.cpp` 中输入的连续性声明决定，须按框架默认行为判断，不能把「未声明」当作「透传」：

  | 原型声明情况 | 框架行为 | 对该输入的检查 |
  | --- | --- | --- |
  | 该输入声明 `.AutoContiguous()`；或同算子任一输入声明了 `.AutoContiguous()` 且该输入未声明 `.IgnoreContiguous()` | 框架在进入算子前把非连续输入自动转换为连续布局 | 视为支持非连续 Tensor，核对文档标注一致即可 |
  | 全算子无任何 `.AutoContiguous()`，且该输入未声明 `.IgnoreContiguous()` | 框架默认校验连续性，新版框架会拦截非连续输入并报错 | 不能直接按契约不支持处理：Tiling 与下游 Kernel 已核实按 stride 寻址的，说明算子本身具备支持非连续的能力，判 `PASS` 并建议在原型中补 `.IgnoreContiguous()` 声明；无法核实时按契约不支持处理，若接口文档标为支持，属于文档与实现不一致 |
  | 该输入声明 `.IgnoreContiguous()`（透传） | 框架跳过连续性校验，非连续视图按原 stride 进入 Tiling 与 Kernel | 必须核实 Tiling 与 Kernel 按 stride 寻址，否则存在读错数据的风险 |

  部分新版 opbase 提供按参数替代接口 `.NonContiguousBehavior(...)`（以目标 CANN 版本的 `op_def.h` 是否声明该接口为准），其枚举值按同样的三类处理：自动转连续、拦截、透传。

典型违规形态包括：

1. **L2 入口不对称连续化与透传**：`op_api/aclnn_*.cpp` 仅对主输入调用 `l0op::Contiguous(self, ...)`，辅助输入（如 `seedTensor`）既未连续化、也未做 `IsContiguous` 拒绝检查，便原样传给内部子算子，而下游 Tiling 按连续布局读取 storage shape 或按 origin shape 切分。
2. **连续化返回值未生效**：调用 `l0op::Contiguous(param, executor)` 后，后续传给 L0 接口的仍是原 `param`（返回值被丢弃或仅用于判空）。
3. **L0 / OpDef 路由只约束主输入**：`CheckSupport*` / `IsAiCoreSupport` 仅包含对主输入的 `!IsContiguous(self)` 判断，辅助输入的非连续视图被直接放行至按连续布局实现的 AI Core 分支。
4. **Tiling 按连续假设消费视图 Tensor**：Tiling 未结合 `context->GetInputStride(idx)` 与 `context->InputIsView(idx)` 判断连续性，直接把 origin shape 的维度乘积当作连续元素数，或直接用 `GetStorageShape()` 的维度参与切分，导致 TilingData 与 Kernel 实际寻址不一致（切分错误、校验误报或结果错误）。
5. **自动生成 aclnn 接口的算子原型声明与实现不符**：输入声明了 `.IgnoreContiguous()`（透传），但 Tiling 未结合视图标志与 stride 判断、下游 Kernel 按连续公式寻址，非连续视图被放行到按连续布局处理的实现；或全算子无任何 `.AutoContiguous()`（非连续输入会被框架拦截），接口文档却把该输入标为支持非连续 Tensor；或同一输入同时声明 `.AutoContiguous()` 与 `.IgnoreContiguous()`（框架在代码生成阶段报错）。

**适用范围划界**：本条检查 Host 侧对全量输入 Tensor 非连续视图的闭环处理——手写入口算子的入口拒绝、连续化、路由与 Tiling 闭环，以及自动生成 aclnn 接口算子的 `.AutoContiguous()` 声明完备性——并在该类缺陷上作为主报条款。输入的固定 rank、维度范围、广播关系、dtype 等通用校验仍由 `ascendc-topk.md` TOPK-6 主报；0 元素空张量的闭环处理由本文件 HOST-5 主报；「外部数据使用前须校验」的通用要求见 `cpp-general.md` GEN-1.1，同一非连续透传缺陷在上述条款之间不重复计数。接口文档「非连续Tensor」标注与原型声明不一致时按形态 5 判违规：文档标为支持而实现会拦截或拒绝非连续输入的，直接判 `FAIL`；文档标为不支持而框架实际会自动转连续的，在 `fix_suggestion` 中提示同步修正标注。声明 `.IgnoreContiguous()`（或等价的透传配置）的输入不受框架保护，须按手写入口的方式核实 Tiling 与 Kernel 按 stride 寻址，证据不足时按跨层证据原则降级。**调用路径范围**：入口拒绝、`l0op::Contiguous` 连续化与算子原型的连续性声明只在 aclnn 单算子调用路径（含 PyTorch 单算子直调）生效；GE 图模式下输入不经过 aclnn 入口，也不做自动连续化，非连续输入只能依靠 Tiling 与 Kernel 按 stride 寻址。图模式下同样执行步骤 2 的第 4 项跨层核验，不因原型已声明 `.AutoContiguous()` 而判定合规。本条只检查输入，输出侧的连续性声明不在检查范围内。

### 错误示例

```cpp
// 反例1: L2 入口仅连续化主输入，辅助输入 seedTensor 的非连续视图原样透传
// （ops-math random/stateless_sample_multinomial/op_api/aclnn_multinomial.cpp，PR !10177 分析）
auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_PARAM_NULLPTR);

auto offsetAddOut = AddOffsetTensor(offsetTensor, offset, uniqueExecutor.get());
CHECK_RET(offsetAddOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

if (IsArch35(curArch)) {
    ...
    // ❌ seedTensor 未调用 l0op::Contiguous，也无 IsContiguous 拒绝，非连续视图直接传给子算子
    auto exp1Random = l0op::StatelessExponential(expInput, seedTensor, offsetAddOut, 1.0f,
                                                 uniqueExecutor.get());
    ...
}
// 后果（PR !10177 描述）：seedTensor 非连续时 arch35 的 StatelessExponential Tiling 读取 storage shape
// 报 shape size 校验失败；offsetTensor 非连续时 l0op::Add 的 BroadcastTiling 校验失败。
```

```cpp
// 反例2: Tiling 未判断视图连续性，按连续布局读取（示意形态）
auto xShape = context->GetInputShape(0);   // storage shape 为 (8, 16) 的切片视图，origin shape 为 (4, 8)
int64_t elemNum = xShape->GetStorageShape().GetShapeSize();  // ❌ 把含间隔的存储长度当作连续元素数
...
// ❌ 全程未读取 context->GetInputStride(0) 与 context->InputIsView(0)
```

```cpp
// 反例3: 自动生成 aclnn 接口的算子，输入声明 IgnoreContiguous（透传），但下游按连续布局处理（示意形态）
this->Input("x")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT16, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
    .IgnoreContiguous();   // ❌ 声明透传，但下面的 Tiling 与 Kernel 都没有按 stride 寻址
// 对应 Tiling（op_host/demo_tiling.cpp）
int64_t elemNum = context->GetInputShape(0)->GetOriginShape().GetShapeSize();   // 未读取 GetInputStride(0) / InputIsView(0)
// 对应 Kernel（op_kernel/demo_simt_kernel.cpp）
int64_t offset = idx0 * dim1 + idx1;   // 按连续公式计算 GM 偏移
// 原理：声明 .IgnoreContiguous() 后框架不再校验连续性，非连续视图按原 stride 进入 Tiling 与 Kernel；
//       注意「未声明 .AutoContiguous()」不等于透传——同算子有输入声明 .AutoContiguous() 时，该输入也会被
//       框架自动转连续；全算子都没有 .AutoContiguous() 时，非连续输入会被框架拦截报错。
// 后果：Kernel 读取的是视图底层的整块存储而不是视图所指向的数据。例如 shape (4, 8)、stride (1, 32) 的
//       隔行切片视图，本应读取第 0、2、4、6 行，实际读成第 0、1 行，计算结果错误；若下游 Tiling
//       读取 storage shape 做 shape 校验，则在执行前报 shape 校验失败。入口不会返回参数错误。
```

### 正确示例

```cpp
// 正例1: L2 入口按算子契约显式拒绝非连续输入（示意形态）
// 算子仅支持连续输入时，在入口对非连续输入直接返回参数错误
if (!IsContiguous(self)) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input tensor self must be contiguous.");
    return ACLNN_ERR_PARAM_INVALID;
}
```

```cpp
// 正例2: 对每个输入分别连续化，后续仅使用返回值（示意形态）
auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
auto weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
// ✅ 后续仅使用连续化结果，不再使用原 x / weight
opOut = l0op::DemoAiCore(xContiguous, weightContiguous, uniqueExecutor.get());
```

```cpp
// 正例3: Tiling 结合视图标志与 stride 判断连续性，非连续视图不放行到按连续寻址的 Kernel
// （ops-math math/select/op_host/arch35/select_simt_tiling.cpp）
bool SelectSimtTiling::IsAligned(const gert::Shape& viewShape, int64_t dtypeSize, int64_t accessSize,
                                 bool isView, int64_t offset, const gert::Stride* stride)
{
    if (!isView) {
        return true;
    }
    ...
    // ✅ 按 storage shape 判断连续性（origin shape 可能与 storage shape 不同）
    bool isContiguous = false;
    OP_CHECK_IF((Ops::Base::IsTensorContiguous(viewShape, stride, isContiguous) != ge::GRAPH_SUCCESS),
                OP_LOGD(context_->GetNodeName(), "IsTensorContiguous check failed"), return false);
    if (!isContiguous) {
        return false;
    }
    ...
}
```

```cpp
// 正例4: 自动生成 aclnn 接口的算子，全量输入逐个声明 AutoContiguous，非连续输入由框架自动连续化
// （ops-nn optim/apply_adam_w_quant/op_host/apply_adam_w_quant_def.cpp，
//   var / grad / m / v / qmap_m / qmap_v / absmax_m / absmax_v / step 共 9 个输入均如此声明。
//   按框架联动约束，只要任一输入声明了 .AutoContiguous()，其余未声明 .IgnoreContiguous() 的输入也会被
//   自动转连续；逐个声明是为了让意图明确，未逐个声明不构成违规）
this->Input("var")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .AutoContiguous();
this->Input("grad")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .AutoContiguous();
...
```

```cpp
// 正例5: 输入声明 IgnoreContiguous（透传）时，Tiling 结合视图标志处理非连续输入
// （ops-nn activation/softplus_grad/op_host，gradients / features 两个输入均声明 .IgnoreContiguous()）
// 原型：softplus_grad_def.cpp
this->Input("gradients")
    .ParamType(REQUIRED)
    .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .IgnoreContiguous();
// Tiling：arch35/softplus_grad_tiling.cpp
// ✅ 按 InputIsView 区分视图 shape 与 storage shape；声明透传后仍须继续核实 Kernel 的寻址方式
const gert::Shape& inShape = context->InputIsView(i) ? inShapePtr->GetShape() : inShapePtr->GetStorageShape();
```

### 注意事项

1. **先确认算子的 aclnn 接口实现方式**：以算子目录下是否存在手写 `op_api/` 目录为准。存在时检查入口代码（注意事项 2 至 4）；不存在时检查 `op_host/*_def.cpp` 中输入的 `.AutoContiguous()` 声明（注意事项 5 至 7）。两类算子的检查不能互相替代。
2. **禁止盲信主输入已连续化**：检视 `op_api/` 入口时，即使看到 `l0op::Contiguous(self, ...)`，也必须逐一核对连续化覆盖了**哪些输入**以及**哪些分支**（平台分支、dtype 分支、`replacement` 等模式分支），常见漏检正是只处理了主输入却放行了辅助输入，或仅在部分分支做了连续化。
3. **区分「按契约不支持」与「缺陷」**：入口显式拒绝非连续输入（返回参数错误）且与接口文档标注一致时属于合规（`PASS`）。算子实现本身不支持非连续输入、接口文档也明确把该输入标注为不支持（如「×（须连续）」）时，同样属于按契约不支持，判 `PASS`：此时入口没有拒绝检查、下游按连续布局处理都不是缺陷，调用方按文档保证输入连续即可。只有文档未标注为不支持（或标为支持），而非连续视图被放行到**已核实按连续布局处理**的下游，或连续化返回值未被使用时才判 `FAIL`；缺失下游 Kernel 源码证据时不得推定下游按连续布局处理，须降级为 `SUSPICIOUS`。
4. **与连续布局等价的视图不报**：0 维标量、元素总数为 1 的 Tensor，以及仅因长度为 1 的维度造成 stride 差异的 Tensor，与连续布局等价，不作为本条问题。
5. **`.AutoContiguous()` 即支持非连续，且会联动到其他输入**：声明后由框架完成连续化，不需要 Kernel 按 stride 寻址，也不要求 Tiling 判断连续性；接口文档该输入的「非连续Tensor」列应标为支持（如「√（自动转连续）」）。按框架联动约束，同算子任一输入声明 `.AutoContiguous()` 后，其余未声明 `.IgnoreContiguous()` 的输入（含 `ParamType(OPTIONAL)` 的可选输入）也会被自动转连续，未逐个声明不构成违规。
6. **区分「未声明」与「透传」**：全算子没有任何 `.AutoContiguous()` 时，未声明的输入遇到非连续数据会被框架拦截报错，属于按契约不支持，不会静默读错；只有声明 `.IgnoreContiguous()`（或等价透传配置）的输入才会按原 stride 进入 Tiling 与 Kernel。
7. **自动生成 aclnn 接口算子的判定顺序**：先看原型声明，再看文档标注，最后才看下游源码。(a) 输入被自动转连续（见注意事项 5）且文档标为支持，或框架会拦截（见注意事项 6）且文档标为不支持，判 `PASS`。(b) 框架会拦截但文档标为支持非连续：用户按文档传入非连续数据会直接报错，文档与实现不一致，判 `FAIL`，不依赖下游源码；例外是已查阅源码核实 Tiling 与 Kernel 按 stride 寻址，此时算子具备支持能力，只缺原型声明，判 `PASS` 并在 `fix_suggestion` 中建议补 `.IgnoreContiguous()`。(c) 输入声明了透传：**已查阅源码证实**下游 Tiling 或 Kernel 按连续布局寻址时判 `FAIL`；缺失下游源码时判 `SUSPICIOUS` 并列出待核实项，不得推定。同一场景只按上述顺序取第一个命中的结论，不得同时给出 `FAIL` 与 `SUSPICIOUS`。
8. **与 TOPK-6 / HOST-5 / GEN-1.1 的归属边界**：`TOPK-6` 主报 Host/Tiling 通用输入校验（固定 rank、维度范围、广播、dtype）；`HOST-5` 主报 0 元素空张量闭环；`GEN-1.1` 为外部数据合法性校验的通用要求；本条（`HOST-10`）为默认必检主规则，主报 Host 侧多输入 Tensor（尤其是辅助输入）的非连续视图入口拒绝、连续化、算子原型 `.AutoContiguous()` 声明与下游 stride 闭环，同一缺陷不重复计数。

### 专属检视方法

**步骤1 — 确认接口实现方式并枚举全量输入 Tensor**：先查看算子目录是否存在 `op_api/`。手写入口的算子，列出 `op_api/`（L2 入口、L0 分发）与 `op_host/`（`OpDef::CheckSupport`、Tiling）接收的全部输入 Tensor；自动生成 aclnn 接口的算子，列出 `op_host/*_def.cpp` 中每个 `this->Input("...")` 及其 `ParamType`。两类都要同时列出主输入与辅助输入，如 `self`/`x`、`weight`/`bias`、`mask`、`indices`、`seedTensor`/`offsetTensor` 等。

**步骤2 — 逐输入代入「仅该输入为非连续视图」推演全链路**：对步骤1中的每个输入 Tensor，分别代入「其余输入连续、仅该输入为带 stride 的非连续视图（如转置视图 shape `(8, 4)`、stride `(1, 8)`，或 storage shape 与 view shape 不一致的切片视图）」的场景。自动生成 aclnn 接口的算子检查第 1 项，再对透传输入继续执行第 4 项；手写入口的算子检查第 2 至 4 项；GE 图模式下的算子执行第 4 项：

1. **算子原型声明（自动生成 aclnn 接口的算子，`op_host/*_def.cpp`）**：对每个输入确认其属于自动转连续、框架拦截、透传三类中的哪一类（判定方法见问题描述）。属于透传的输入（声明了 `.IgnoreContiguous()` 或等价的透传配置），以及全算子没有任何 `.AutoContiguous()` 时未声明的输入，只要检视材料包含下游源码，都转第 4 项核实是否按 stride 寻址；逐项比对接口文档「非连续Tensor」标注与所属类别是否一致；同一输入同时声明 `.AutoContiguous()` 与 `.IgnoreContiguous()` 时直接指出框架会在代码生成阶段报错。
2. **L2 入口（`aclnn_*.cpp`）**：检查是否对该输入调用 `IsContiguous` 并在非连续时返回错误；若调用 `l0op::Contiguous(param, ...)`，确认后续（含全部平台分支与模式分支）传入 L0 接口的都是其返回值而非原 `param`。
3. **L0 / OpDef 路由（`op_api/*.cpp`、`*_def.cpp`）**：检查 `CheckSupport*`、`IsAiCoreSupport`、`CheckIfAICoreSupported` 的非连续判断覆盖了哪些输入；判断返回 `false` 时沿调用方确认 fallback 分支对非连续输入的处理。
4. **Tiling 与下游 Kernel 跨层核验（`*_tiling.cpp` + 对应平台 Kernel）**：检查 Tiling 是否结合视图标志与 stride 判断连续性，接口须按输入的 `ParamType` 对应：REQUIRED 输入用 `InputIsView` / `GetInputStride`，OPTIONAL 输入用 `OptionalInputIsView` / `GetOptionalInputStride`，DYNAMIC 输入用 `DynamicInputIsView` / `GetDynamicInputStride`；storage shape 与 origin shape 的使用是否与视图状态一致；随后追踪至目标平台的下游 Kernel，确认其地址计算按 stride 寻址还是按 `idx0 * dim1 + idx1` 这类连续公式，禁止只看 Host 代码便推定下游不支持非连续输入。

**步骤3 — 三档判定与合规边界**（对同一输入只取第一个命中的结论）：

- **合规（`PASS`）**：满足以下任一且**已查阅源码或原型定义证实**：入口对该输入显式拒绝非连续并返回错误，且与接口文档标注一致；入口已连续化且后续仅使用返回值；接口文档明确把该输入标注为不支持非连续（如「×（须连续）」），即算子按契约只接受连续输入；自动生成 aclnn 接口的算子中，该输入会被框架自动转连续且文档标为支持，或会被框架拦截且文档标为不支持；该输入未做任何连续性声明，但 Tiling 与下游 Kernel 已核实按 stride 寻址（算子本身支持非连续输入，在 `fix_suggestion` 中建议补声明 `.IgnoreContiguous()`）；Tiling 与下游 Kernel 已核实按 stride / storage shape 寻址，非连续视图不会被路由到按连续布局处理的实现；该输入与连续布局等价（见注意事项 4）。
- **明确错误（`FAIL` + `HIGH`）**：满足以下任一确定性证据：入口未拒绝、未连续化（或连续化返回值未被使用）、或原型声明了透传，非连续视图因此进入下游，接口文档未把该输入标注为不支持非连续，且**已核实**对应平台下游 Tiling 或 Kernel 按连续布局处理（按连续公式寻址、按 storage shape 直接切分或因此校验失败）；Host 侧自身已确定出错，例如 Tiling 把 storage shape 的存储长度当作连续元素数写入 TilingData；自动生成 aclnn 接口的算子中，非连续输入会被框架拦截（或被入口拒绝），接口文档把该输入标为支持非连续 Tensor，且 Tiling 与下游 Kernel 未核实按 stride 寻址（已核实按 stride 寻址的，问题只是原型缺少声明，在 `fix_suggestion` 中建议补 `.IgnoreContiguous()`）；同一输入同时声明 `.AutoContiguous()` 与 `.IgnoreContiguous()`。
- **跨层证据不足（`SUSPICIOUS`）**：入口未拒绝、未连续化，或原型声明了透传，但**检视材料缺失对应平台下游 Kernel 源码**，无法核实其寻址方式时；或仅见 Tiling 未结合视图标志与 stride 判断连续性、按连续假设推导 TilingData，而缺少下游 Kernel 源码时，按 `core/methodology.md` 跨层证据原则**禁止推定下游不支持判 `FAIL/HIGH`**，应判 `SUSPICIOUS`（`MED`/`LOW`）并明确列出待核实的输入与 Kernel 侧寻址方式。

**步骤4 — 范围过滤与意见输出**：PR 模式重点检视 diff 新增/修改的算子原型、Host 入口、平台路由、CheckSupport 与 Tiling（允许读取同算子 `op_api/aclnn_*.cpp` 等调用方与对应平台 `op_kernel/` 下游代码完成跨层核验）；确认 `FAIL` 时归类 `lv1 / shape/校验缺失`，在 `problem_desc` 中逐项写明每个输入 Tensor、平台分支与下游核验结论（证据不足判 `SUSPICIOUS` 时写明具体缺口），在 `fix_suggestion` 中给出明确处理方案（自动生成 aclnn 接口的算子：需要支持非连续输入时在原型中声明 `.AutoContiguous()`，Tiling 与 Kernel 已按 stride 寻址的输入也可改为声明 `.IgnoreContiguous()`，声明了透传的输入须让 Tiling 与 Kernel 按 stride 寻址，否则改为 `.AutoContiguous()`；手写入口算子对每个输入调用 `l0op::Contiguous` 并使用返回值、入口增加非连续拒绝并返回 `ACLNN_ERR_PARAM_INVALID`、Tiling 结合 stride 判断连续性或 Kernel 侧按 stride 寻址），并提示同步接口文档中的「非连续Tensor」支持标注。
