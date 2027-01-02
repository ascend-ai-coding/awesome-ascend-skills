# Ascend C 输出正确性与数值精度规则

```
<适用>
语言: C++
侧别: All
默认启用: false

领域: true
触发: 必须触发
</适用>
```

## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| PREC-1 | Host 与 Kernel 的边界、余量和计算单位必须一致 | 精度保护 | 高 | [适用: All] |
| PREC-2 | shape、numel、stride 运算必须在溢出前使用足够位宽 | 精度保护 | 高 | [适用: All] |
| PREC-3 | dtype、format 和舍入模式必须在注册、分流与实现间一致 | 精度保护 | 高 | [适用: All] |
| PREC-4 | dynamic shape、optional、空 tensor 和辅助输入必须在消费前校验 | 精度保护 | 高 | [适用: All] |
| PREC-5 | TilingKey、模板、SoC 与 Kernel 入口必须形成可达实现链 | 精度保护 | 高 | [适用: All] |
| PREC-6 | 用户 workspace 必须同时覆盖算子空间与 LibApi workspace | 精度保护 | 高 | [适用: All] |
| PREC-7 | 归约、累加、量化和舍入不得改变输出数值语义 | 精度保护 | 高 | [适用: All] |
| PREC-8 | Buffer 容量必须覆盖对齐、多缓冲、队列深度和峰值生命周期 | 精度保护 | 高 | [适用: All] |

---

## PREC-1: Host 与 Kernel 的边界、余量和计算单位必须一致

**严重级别**：高

### 问题描述

检查 Host 侧 shape、offset、stride、tail、pad、blockDim 或 TilingData 计算，与 Kernel 侧实际读取、搬运和写出的元素量、字节量及剩余量是否一致。本条不重复 RED-2 的数组下标越界或 KERNEL-1 的 DataCopyPad 选型，而是检查两侧单位、尾块和完整输出范围能否闭合。

### 错误示例

```cpp
// Host 以元素数下发 tileElems，Kernel 却把同一字段当作字节数使用
uint32_t remaining = total - offset;           // total/offset 为元素单位
uint32_t copyBytes = tiling.tileElems;         // ❌ 未区分元素与字节
DataCopy(outputGm, outputLocal, copyBytes);

// ❌ 尾核仍处理完整 tile，未使用真实剩余量
for (uint32_t i = 0; i < tiling.tileElems; ++i) {
    outputGm.SetValue(offset + i, valueLocal.GetValue(i));
}
```

### 正确示例

```cpp
uint64_t remaining = total - offset;
uint32_t tileElems = min(tiling.tileElems, remaining);  // ✅ 使用尾块真实剩余量
uint32_t copyBytes = tileElems * sizeof(T);
DataCopyExtParams copyParams{};
copyParams.blockCount = 1;
copyParams.blockLen = copyBytes;
DataCopyPad(outputGm, outputLocal, copyParams);
```

### 注意事项

1. 同时核对元素数、字节数、DataBlock、stride 和块长单位，事后缩放不能修复已经发生的截断或溢出。
2. PR 模式只把本次新增或扩大的边界错误计入正文；存量上下文可作为判断依据，但不能改变问题归属。
3. 上游已有同变量、同路径的边界拒绝时可排除；仅校验总长度但未保护尾块调用时不能排除。
4. Host Tiling 按输出存储 dtype 而非 Kernel 实际计算 dtype 推导容量/循环预算（如 `maxOutNum`、`outerLoopNum`、`loopTail`）的跨层不一致，由默认必检的 `HOST-6` 主报，本条不重复计数。

### 专属检视方法

**步骤1 — 定位候选**：从 diff 新增或修改的 offset、tail、pad、stride、DataCopy、SetValue、GetValue 和 TilingData 字段出发，记录 Host 下发单位与 Kernel 消费单位。

**步骤2 — 闭合路径**：展开首块、尾块和空块，确认访问区间是否完整落在输出与输入容量内；核对 Host 校验是否覆盖同一字段和同一分支。

**步骤3 — 判定**：合法触发、单位错配和越界或漏写路径均可闭合时判 FAIL/HIGH；缺少真实剩余量或容量依据时判 SUSPICIOUS/MED，不得凭 API 名称直接报错。

---

## PREC-2: shape、numel、stride 运算必须在溢出前使用足够位宽

**严重级别**：高

### 问题描述

检查 shape 乘积、stride 累乘、元素到字节换算、索引偏移和有符号累加是否在实际运算类型中溢出、回绕或被窄化。仅在使用前将最终值强转为 `int64_t` 不能修复已经按 `uint32_t` 完成的乘法。

### 错误示例

```cpp
int64_t dim0 = 1 << 20;
int64_t dim1 = 1 << 20;
uint32_t numel = dim0 * dim1;  // ❌ 乘积先按较宽类型计算但结果窄化，后续容量判断失真
uint32_t byteSize = numel * sizeof(float);  // ❌ 再次按 uint32_t 乘法
```

### 正确示例

```cpp
uint64_t numel = static_cast<uint64_t>(dim0) * static_cast<uint64_t>(dim1);
if (numel > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
    return ge::GRAPH_FAILED;  // ✅ 在字节换算前拒绝溢出
}
uint64_t byteSize = numel * sizeof(float);
```

### 注意事项

1. 核对发生乘法、移位、加减和类型转换的准确表达式及最大数学上界。
2. 本条与 RED-3/RED-4 的分工：红线规则判断单点数值安全，本条额外检查 shape 到 TilingData、地址和字节容量的跨层闭环。
3. 上游已用足够位宽校验同一公式时可排除；只校验输入单维上限时不能证明乘积安全。

### 专属检视方法

**步骤1 — 写界**：为每个 shape、stride 和元素换算变量写出目标类型可表示的最大值及合法输入上界。

**步骤2 — 追转换**：沿赋值链确认溢出发生在转换前还是转换后，检查 Host 校验、TilingData 字段类型和 Kernel 反序列化类型。

**步骤3 — 判定**：能给出合法超大 shape 并闭合到错误容量或错误地址时判 FAIL/HIGH；缺少平台或输入上界时判 SUSPICIOUS/MED。

---

## PREC-3: dtype、format 和舍入模式必须在注册、分流与实现间一致

**严重级别**：高

### 问题描述

检查 op_api、def/proto、InferDataType、Tiling/TilingKey、Kernel 模板、binary 配置和测试对 dtype、format、layout 与 RoundMode 的支持矩阵是否一致。声明支持但无真实实现、实现存在但无法注册选择，均属于输出正确性风险。

### 错误示例

```cpp
// def/proto 与 InferDataType 声明支持 BF16
REG_OP(ExampleOp).Input(0, x, TensorType({DT_FLOAT16, DT_BFLOAT16}));
context->SetOutputDataType(0, context->GetInputDataType(0));

// ❌ Host 仅生成 FP16 TilingKey，BF16 无可达 Kernel 模板
uint64_t key = isFp16 ? KEY_FP16 : KEY_FP32;
```

### 正确示例

```cpp
// ✅ dtype 声明、TilingKey 选择与 Kernel 模板注册使用同一支持矩阵
const auto dtype = context->GetInputDesc(0)->GetDataType();
OP_CHECK_IF(!IsSupportedDtype(dtype), "unsupported dtype", return ge::GRAPH_FAILED);
const uint64_t key = BuildDtypeTilingKey(dtype);
```

### 注意事项

1. Cast、RoundMode、quant scale 和 layout 变换必须核对实际 API 参数，不能只检查类型声明。
2. 本条与 KERNEL-6/KERNEL-7 的分工：后两者检查模板声明和 Kernel 派发写法，本条检查 Host/Kernel/def 的支持链是否闭合。
3. 目标仓文档、def/proto 和实际实现不一致时，先确认期望支持矩阵；无法确认的差异判 SUSPICIOUS。
4. 单纯核对平台公开支持范围时按 TOPK-15 报告；本条只在声明的 dtype/format 与 TilingKey、注册和 Kernel 实现链不一致时补充。

### 专属检视方法

**步骤1 — 建矩阵**：列出声明支持、Host 放行、TilingKey 可分派、Kernel 实际实现和测试覆盖的 dtype/format/layout 组合。

**步骤2 — 查分流**：追踪条件判断、模板参数、binary 注册和退出路径，确认每个声明组合均有可达实现或明确拒绝。

**步骤3 — 查舍入**：涉及 Cast、Reduce、Matmul 或量化时，使用 `/ascendc-docs-search` 核对中间精度和舍入参数，禁止凭记忆判定。

---

## PREC-4: dynamic shape、optional、空 tensor 和辅助输入必须在消费前校验

**严重级别**：高

### 问题描述

检查动态维、optional 输入、空 tensor、bias、scale、mask、seed 等辅助输入是否在使用前完成 rank、shape、dtype、layout、空值和组合约束校验，并确认合法空数据走正确输出或退出分支。

### 错误示例

```cpp
auto scale = context->GetOptionalInputTensor(1);
auto scaleShape = scale->GetOriginShape();  // ❌ optional 未提供时直接解引用

uint64_t count = input->GetShapeSize();
for (uint64_t i = 0; i < count; ++i) { /* ❌ 未定义空 tensor 的合法输出语义 */ }
```

### 正确示例

```cpp
auto scale = context->GetOptionalInputTensor(1);
if (scale != nullptr) {
    OP_CHECK_IF(!ValidateScale(*scale), "invalid scale", return ge::GRAPH_FAILED);
}
if (input->GetShapeSize() == 0) {
    return HandleEmptyOutput();  // ✅ 空 tensor 走明确且可验证的分支
}
```

### 注意事项

1. 所有对称输入应使用相同 rank/shape 校验；只校验 input0 不能证明 optional 或辅助输入安全。
2. 空 tensor 合法时必须核对输出 shape、清零和 Kernel 退出路径，不能只依赖循环零次。
3. 固定 rank 的 Host/Tiling 输入 Shape 校验缺失由 TOPK-6 主报，Host 侧全量输入空张量（0 元素）入口/路由/Tiling 闭环及防未防护透传至 AI Core 由 HOST-5 主报，本条均不重复计数；本条（按需精度规则）仅补充动态维、optional、合法空张量的输出语义及 Kernel 消费端精度契约。纯错误消息或提示文案问题按对应文档/日志规则处理。

### 专属检视方法

**步骤1 — 枚举输入**：列出必选、optional、动态维和辅助输入，记录每项的合法空值及组合约束。

**步骤2 — 追消费点**：从 Host 校验进入 Kernel 入口，确认空数据、缺失 optional 和各属性分支均可达且不会读写未初始化资源。

**步骤3 — 判定**：能构造合法输入触发解引用、漏算或错误输出时判 FAIL/HIGH；合法空值语义不明确时判 SUSPICIOUS/MED。

---

## PREC-5: TilingKey、模板、SoC 与 Kernel 入口必须形成可达实现链

**严重级别**：高

### 问题描述

检查新增 dtype、format、SoC、算法模式或 TilingKey 是否同时具备 Host 选择条件、binary/注册配置、Kernel 模板声明和实际入口。只在 Kernel 增加模板而 Host 永远不选择，或 Host 生成未注册 Key，均会导致错误 binary 或输出路径。

### 错误示例

```cpp
// Host 生成新的 KEY_MX
uint64_t key = isMx ? KEY_MX : KEY_DEFAULT;

// ❌ ASCENDC_TPL 与 Kernel 入口只注册 KEY_DEFAULT
ASCENDC_TPL_UINT_DECL(MODE, 1, ASCENDC_TPL_UI_LIST, MODE_DEFAULT);
```

### 正确示例

```cpp
// ✅ Host、Declaration、binary 配置和 Kernel 分支使用同一 Key 集合
ASCENDC_TPL_UINT_DECL(MODE, 2, ASCENDC_TPL_UI_LIST, MODE_DEFAULT, MODE_MX);
if constexpr (MODE == MODE_MX) {
    RunMxPath();
} else {
    RunDefaultPath();
}
```

### 注意事项

1. 同时核对 `ASCENDC_TPL_ARGS_DECL`、binary 配置、Host 选择函数和 Kernel 编译期分支，不能只找到一个同名宏即判定安全。
2. 平台回退路径必须真实可编译、可选择，不能把未注册分支描述为 fallback。
3. 本条与 KERNEL-6/KERNEL-7 的分工：KERNEL 条款约束声明形态，本条约束跨 Host/Kernel 的可达链。

### 专属检视方法

**步骤1 — 建 Key 表**：从 Host 条件生成的全部 TilingKey 出发，逐项映射到模板声明、binary 配置和 Kernel 实现。

**步骤2 — 查不可达**：反向检查声明但不可选择、可选择但无实现、SoC/format 条件互斥错误和 fallback 覆盖问题。

**步骤3 — 判定**：能证明合法 SoC/dtype 会选择错误或缺失 binary 时判 FAIL/HIGH；注册链路缺少必要构建文件时判 SUSPICIOUS/MED。

---

## PREC-6: 用户 workspace 必须同时覆盖算子空间与 LibApi workspace

**严重级别**：高

### 问题描述

Kernel 调用 `GetUserWorkspace`、`SetSysWorkspace`、KFC、软同步或实际写入用户 workspace 时，Host Tiling 必须同时预留算子自身用户空间和框架 LibApi 预留。仅检查算子自身计算量或一次增量加法不足以证明容量安全。

### 错误示例

```cpp
size_t userSize = elementCount * sizeof(float);
workspaceSize[0] = userSize;  // ❌ 未包含 GetLibApiWorkSpaceSize()

auto workspace = GetUserWorkspace(workspaceGM);
Process(workspace);           // Kernel 实际消费用户 workspace
```

### 正确示例

```cpp
size_t userSize = elementCount * sizeof(float);
size_t libApiSize = platform_ascendc::PlatformAscendC(platformInfo)
                        .GetLibApiWorkSpaceSize();
workspaceSize[0] = userSize + libApiSize;  // ✅ 同时覆盖用户空间与框架预留

auto userWorkspace = GetUserWorkspace(workspaceGM);
Process(userWorkspace);
```

### 注意事项

1. Kernel 是否消费、写入区间如何计算仍需单独核对；容量相加正确但地址偏移错误仍可能越界。
2. 分支不可达、公共 Tiling wrapper 已统一加入 LibApi 预留、Kernel 仅透传且不消费时，可作为有效反证。
3. 单 stream、单核或小 shape 测试通过不能替代容量契约检查。

### 专属检视方法

**步骤1 — 触发**：在 diff 或文件范围检索 `GetUserWorkspace`、`SetSysWorkspace`、`GetLibApiWorkSpaceSize`、KFC 和软同步。

**步骤2 — 配对**：核对 Host workspace 总量、Kernel 用户指针获取、实际写入起止和相邻 tensor/workspace 区域。

**步骤3 — 判定**：可达 Kernel 消费路径缺少 LibApi 预留并能闭合越界或数据覆盖时判 FAIL/HIGH；wrapper 或消费关系无法确认时判 SUSPICIOUS/MED。

---

## PREC-7: 归约、累加、量化和舍入不得改变输出数值语义

**严重级别**：高

### 问题描述

检查归约顺序、分核累加、原子累加、矩阵乘累加、量化和 Cast 是否保持方案要求的中间精度与舍入方式。将 FP32 中间结果提前改为 FP16/BF16、改变加法树或引入未经确认的饱和/舍入，可能产生合法输入下的数值偏差。

### 错误示例

```cpp
half sum = 0;  // ❌ 大归约使用低精度累加器
for (uint32_t i = 0; i < count; ++i) {
    sum += inputLocal.GetValue(i);
}
outputLocal.SetValue(0, sum);
```

### 正确示例

```cpp
float sum = 0.0F;  // ✅ 使用方案要求的中间精度
for (uint32_t i = 0; i < count; ++i) {
    sum += static_cast<float>(inputLocal.GetValue(i));
}
outputLocal.SetValue(0, static_cast<half>(sum));  // 仅在输出边界转换
```

### 注意事项

1. 本条不是禁止所有低精度累加；只有目标方案、算子说明或 API 契约要求更高中间精度时才构成问题。
2. 使用 `/ascendc-docs-search` 核对 Reduce、Matmul、Cast、Quantize 相关 API 的累加和舍入语义，禁止凭经验推断。
3. 仅改变实现但输出在既定误差范围内时，不应报产品缺陷；需要 golden 或等价性依据。
4. 仅由中间 Tensor 提前 Cast 导致精度丢失时按 TOPK-17 报告；本条只在累加顺序、累加器位宽、跨核归约或量化语义发生变化时补充。

### 专属检视方法

**步骤1 — 定语义**：确认 dtype、累加器类型、输出类型、round mode、阈值和分核策略。

**步骤2 — 比运算树**：比较修改前后的累加顺序、中间位宽、饱和/舍入点和跨核归约方式。

**步骤3 — 判定**：能用合法输入和明确精度契约闭合偏差时判 FAIL/HIGH；缺少 golden、算子说明或目标阈值时判 SUSPICIOUS/MED。

---

## PREC-8: Buffer 容量必须覆盖对齐、多缓冲、队列深度和峰值生命周期

**严重级别**：高

### 问题描述

检查 UB、L1、L0A/L0B/L0C、workspace 和临时 Buffer 的容量计算是否包含对齐后的单块大小、多缓冲份数、队列深度、并发生命周期和完整读写范围。多个 Buffer 单独看均未超限，不代表生命周期峰值不超限。

本条是 RED-2、RED-3、RED-4 和 KERNEL-1 的跨层补充，不替代既有主规则。单次搬运或数组访问的实际起止范围超出目标 Tensor/数组容量时，主结论仍使用 RED-2；PREC-8 只补充对齐、多缓冲、队列深度和生命周期峰值的容量证据。

### 错误示例

```cpp
uint32_t tileBytes = tileElems * sizeof(float);  // ❌ 未按硬件对齐
pipe.InitBuffer(queue, 2, tileBytes);             // ❌ 未计入双缓冲后的实际占用
```

### 正确示例

```cpp
uint32_t alignedBytes = AlignUp(tileElems * sizeof(float), dataBlockBytes);
uint32_t queueBytes = alignedBytes * stageCount;  // ✅ 覆盖对齐与多缓冲
pipe.InitBuffer(queue, stageCount, queueBytes / stageCount);
```

### 注意事项

1. 按同一时刻存在的所有队列、临时 Buffer 和 workspace 核算峰值，不能把不同生命周期对象简单视为互斥。
2. 目标芯片、数据类型和 buffer 数量必须来自当前版本平台 API 或项目常量，禁止写死未经验证的硬件规格。
3. 仅证明静态字节和不超限时，还应核对地址偏移、队列深度和复用时点。
4. 本条检查通用 Buffer 容量与生命周期；MC2 专家映射或 workspace 分区的专用约束仍按对应 MC2 规则报告，不重复计问题。

### 专属检视方法

**步骤1 — 建容量表**：列出每类 Buffer 的元素数、字节数、对齐、份数、队列深度和生命周期。

**步骤2 — 求峰值**：按 Kernel 执行阶段计算同时存活的最大占用，并与目标硬件对应存储层级容量比较。

**步骤3 — 判定**：能闭合分配或地址写入超出真实容量时判 FAIL/HIGH；硬件规格、对齐或生命周期依据缺失时判 SUSPICIOUS/MED，不得写死内存数字。
