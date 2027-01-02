# Ascend C TOPK 问题清单

```
<适用>
语言: C++
侧别: All
默认启用: true

领域: true
触发: 必须触发
</适用>
```


## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| TOPK-1 | 必须按语义处理函数返回值 | 编码规范 | 高 | [适用: All] |
| TOPK-2 | 使用GetInputDesc获取Dtype，context获取Shape | API使用 | 高 | [适用: Host] |
| TOPK-3 | 生命周期内使用局部变量指针，避免野指针 | 内存安全 | 高 | [适用: All] |
| TOPK-4 | 属性从context获取，禁止CompileInfo传递 | API使用 | 高 | [适用: Host] |
| TOPK-5 | 必须考虑nan/inf/+0/-0等特殊值和边界值处理 | 数值安全 | 高 | [适用: All] |
| TOPK-6 | 融合规则/InferShape/Tiling外部输入校验 | 输入验证 | 高 | [适用: Host] |
| TOPK-7 | atomic累加需src(ub)与dst(gm)清零处理 | 内存安全 | 高 | [适用: Kernel] |
| TOPK-8 | 可整数计算时不允许无依据地转浮点数计算 | 数值安全 | 中 | [适用: All] |
| TOPK-9 | 宏定义中临时变量命名不能和外部变量冲突 | 编码规范 | 中 | [适用: All] |
| TOPK-10 | dlopen管理的so禁用thread_local | 并发安全 | 高 | [适用: Host] |
| TOPK-11 | 在使用SyncAll的场景，需要使用SetScheduleMode设置BATCH_MODE_SCHEDULE | 并发安全 | 高 | [适用: Host] |
| TOPK-12 | 调用全核同步API（SyncAll、CrossCoreWaitFlag）时禁止做BlockDim的限制 | 并发安全 | 高 | [适用: Kernel] |
| TOPK-13 | 原地与非原地模式都要读取原输入 | 实现合规 | 高 | [适用: All] |
| TOPK-14 | 跳过空任务后仍要处理后续任务 | Tiling设计 | 高 | [适用: All] |
| TOPK-15 | 平台能力、实现路由与文档规格保持一致 | Tiling设计 | 高 | [适用: Host] |
| TOPK-16 | 参数转换不能改变调用者的含义 | API使用 | 高 | [适用: Host] |
| TOPK-17 | 检查中间 Tensor 是否提前丢失精度 | 数值安全 | 高 | [适用: All] |

---

## TOPK-1: 必须按语义处理函数返回值

**严重级别**：高

### 问题描述

Host 和 Kernel 侧调用函数时，必须按照接口契约处理表示执行状态、有效性、实际处理数量或资源获取结果的返回值，避免操作失败后继续使用无效结果。处理方式不局限于显式 `if` 判断，也可以是向调用方传播错误、由统一错误处理机制消费状态，或按接口约定执行重试、回退和清理。

- 对状态码、布尔成功标记、可空指针、可失败的句柄等，必须在依赖该结果的操作前处理失败情形。
- 对返回实际读取、写入或处理数量的接口，必须处理不足预期的情况，不能只确认返回值非零。
- 允许包装函数直接返回状态，由调用方处理；仅赋值、强制转换为 `void` 或记录日志后继续执行依赖成功结果的操作，不构成有效处理。
- 返回 `void` 的接口不适用返回值检查；普通计算结果无需机械增加错误判断，但使用结果时仍须满足数值范围、索引和内存访问要求。Kernel 侧按实际接口契约处理，不为没有状态返回值的指令虚构检查。

### 错误示例

```cpp
// ❌ 错误：忽略返回状态，继续依赖该结果的后续操作
size_t readNum = ReadData(handle, buf, size);
Process(buf);  // 未处理 readNum：读取失败或不足预期时 buf 内容无效
```

不合规：接口返回失败或仅完成部分操作，调用方忽略该结果，继续读取未生成的数据或使用无效资源。

### 正确示例

```cpp
// ✅ 在依赖结果的操作前处理失败情形
size_t readNum = ReadData(handle, buf, size);
if (readNum != size) {
    return HandlePartialRead(readNum);  // 不足预期即处理，禁止继续使用 buf
}
Process(buf);
```

合规：资源获取失败后停止依赖该资源的操作并清理已获得的资源；包装函数将失败状态返回，由上层阻止后续执行。

### 注意事项

指针返回值的使用要求，参见 ascendc-red-line.md 条例6。

---

## TOPK-2: 使用GetInputDesc获取Dtype，context获取Shape

**严重级别**：高

### 问题描述

Host 侧应使用 `GetInputDesc` 返回的输入描述获取 Dtype，使用当前阶段 context 提供的对应 Shape 接口获取 Shape。不得通过 `GetInputTensor` 获取这些元数据；不能假设在融合规则、InferShape、Tiling 等不同阶段都存在可用的输入 Tensor 数据。

### 错误示例

```cpp
// ❌ 错误：为取元数据而调用 GetInputTensor，假定所有阶段都能取得有效 Tensor
auto inputTensor = context->GetInputTensor(0);
auto dtype = inputTensor.GetDesc().GetDataType();  // 融合/推导阶段 Tensor 可能不存在
```

不合规：为了取得 Dtype 或 Shape 而调用 `GetInputTensor`，并假定所有编译或推导阶段都能取得有效 Tensor。

### 正确示例

```cpp
// ✅ 元数据走描述接口：Dtype 从 GetInputDesc 获取，Shape 用当前阶段 context 接口获取
const auto inputDesc = context->GetInputDesc(0);
auto dtype = inputDesc.GetDataType();
const gert::Shape* inputShape = context->GetInputShape(0);  // 按当前阶段契约选择接口
```

合规：先从 `GetInputDesc` 获取并确认输入描述有效，再读取 Dtype；通过当前 context 的 Shape 接口取得符合当前计算语义的 Shape，并处理其有效性。

### 注意事项

- 按当前 context 的接口契约选择输入索引及获取方式，区分必选、可选和动态输入；在使用返回对象前处理缺失或无效结果。
- 获取 Shape 时确认当前计算需要的是逻辑 Shape 还是存储 Shape，不能混用。不同阶段使用对应 context 接口，不假设所有 context 的接口和返回类型一致。
- 接口支持张量视图时，结合逻辑 Shape、stride 和 storage offset 确定实际元素位置；存储容量不能代替有效维度。若先转为连续存储，须确认后续读取使用新描述，原地写回仍满足输入输出的别名约定。
- 获取元数据与读取 Tensor 内容分开处理；仅当业务确实需要输入值且当前阶段支持读取时，才使用相应的数据访问接口。

---

## TOPK-3: 生命周期内使用局部变量指针，避免野指针

**严重级别**：高

### 问题描述

在生命周期内使用局部变量指针时，必须确保指针指向的对象在作用域内有效。返回局部变量指针或在作用域外使用局部变量指针会导致野指针问题。

Kernel 侧说明：Ascend C 的 `LocalTensor` 由 `TQue`/`TBuf` 管理生命周期，通过 `AllocTensor`/`FreeTensor` 配对使用。如果在 `FreeTensor` 后继续使用，或在不同核函数间传递，可能导致野指针问题。

### 错误示例

```cpp
// ❌ Host 侧：返回局部变量指针
int64_t* GetLengthPointer(const std::vector<int64_t>& shape) {
    int64_t length = 1;
    for (auto dim : shape) {
        length *= dim;
    }
    return &length;  // 函数返回后变为野指针
}

// ❌ Kernel 侧：FreeTensor 后继续使用
AscendC::LocalTensor<float> xLocal = inputQueue.AllocTensor<float>();
inputQueue.FreeTensor(xLocal);
AscendC::Add(zLocal, xLocal, yLocal, tileLength_);  // 已释放，野指针
```

### 正确示例

```cpp
// ✅ Host 侧：返回值，而非指针
int64_t ComputeLength(const std::vector<int64_t>& shape) {
    int64_t length = 1;
    for (auto dim : shape) {
        length *= dim;
    }
    return length;
}

// ✅ Kernel 侧：TQue 管理生命周期，在 FreeTensor 前使用完毕
AscendC::LocalTensor<float> xLocal = inputQueue.AllocTensor<float>();
AscendC::DataCopy(xLocal, inputGM[0], tileLength_);
inputQueue.EnQue(xLocal);
AscendC::LocalTensor<float> yLocal = inputQueue.DeQue<float>();
AscendC::Add(zLocal, yLocal, xLocal, tileLength_);
inputQueue.FreeTensor(yLocal);  // 使用后释放
```

### 注意事项

未初始化导致的野指针检视策略，参见 ascendc-red-line.md 条例5；指针判空策略参见 ascendc-red-line.md 条例6。

---

## TOPK-4: 属性从context获取，禁止CompileInfo传递

**严重级别**：高

### 问题描述

Host侧代码获取属性必须从 context 获取，不允许使用 CompileInfo 传递算子属性值。CompileInfo 主要用于传递编译期确定的配置信息，而非运行时属性。

### 错误示例

```cpp
// ❌ 错误：通过 CompileInfo 传递属性
compileInfo->GetAttrValue(ATTR_INDEX);
```

### 正确示例

```cpp
// ✅ 属性从 context 获取
auto attrs = context->GetAttrs();
auto* attrValue = attrs->GetAttrPointer<int64_t>(ATTR_INDEX);
```

### 注意事项

本条约束属性的获取路径；属性取值合法性及与其他输入的组合约束，按本文件 TOPK-6 的外部输入校验要求检查。

---

## TOPK-5: 必须考虑nan/inf/+0/-0等特殊值和边界值处理

**严重级别**：高

### 问题描述

Host 和 Kernel 侧必须按照算子契约处理 `NaN`、正负无穷、正负零以及目标数据类型的边界值。处理结果应与算子规定的传播、忽略、饱和、舍入或报错语义一致，不得一律拒绝特殊值，也不能默认所有硬件指令与参考实现行为相同。

关注场景：

- 比较、排序及最值归约：明确 `NaN` 的传播或忽略规则；涉及相等元素或正负零时，遵守结果和索引的选择规则，不能用普通大小比较代替完整语义。
- 算术及数学函数：覆盖零分母、无穷参与运算，以及开方、对数等定义域和边界；区分契约允许产生的特殊结果与错误输入。
- 类型转换：检查有限值超出目标范围、`NaN`/无穷转整数及精度缩减时的行为，确保符合目标接口的转换、舍入和饱和约定。
- 精度与极值：关注最大有限值、最小正常值及非正规数；若算法依赖正负零的符号或非正规数，确认所用指令和数据类型满足该要求。

仅对会影响本算子结果的特殊值建立处理与验证要求；若契约明确排除了某类输入，应能找到对应的输入约束或上游保证。

### 错误示例

```cpp
// ❌ 错误：用普通大小比较处理 NaN，未按契约传播或忽略
float maxValue = x[0];
for (int32_t i = 1; i < n; i++) {
    if (x[i] > maxValue) {  // 与 NaN 的比较恒为 false，NaN 被静默丢弃
        maxValue = x[i];
    }
}
```

### 正确示例

```cpp
// ✅ 按算子契约显式处理特殊值（本例契约要求传播 NaN）
float maxValue = x[0];
for (int32_t i = 1; i < n; i++) {
    if (std::isnan(x[i])) {
        return std::numeric_limits<float>::quiet_NaN();  // 按契约传播，不静默丢弃
    }
    if (x[i] > maxValue) {
        maxValue = x[i];
    }
}
```

### 注意事项

除零要求参见 ascendc-red-line.md 条例1。

---

## TOPK-6: 融合规则/InferShape/Tiling外部输入校验

**严重级别**：高

### 问题描述

融合规则、InferShape 和 Tiling 必须在使用外部输入前，按当前阶段和算子契约验证输入及其组合约束；校验失败后不得继续执行依赖该输入的推导、计算或配置。

校验内容：

- 输入存在性与有效性：必选输入是否齐全、可选输入缺失是否被处理、输入索引是否有效，以及描述、Shape、属性等对象是否可用。
- Shape 与 Dtype：秩、维度范围、类型及格式是否受支持；多输入的广播、维度对应和类型组合是否满足要求。
- 阶段约束：未知秩、未知维度、零维 Tensor 和含零长度维度按当前阶段契约处理。不能将空 Shape 一律视为非法，也不能将推导阶段允许的未知维直接用于必须依赖具体尺寸的分配或 Tiling 计算。
- 属性与组合条件：轴、数量、步长、模式等是否在有效范围内；属性与 Shape、多个输入及所选实现分支之间是否一致。
- 派生数值：元素总数、字节数、偏移、分块数和工作区大小的计算是否存在除零、溢出、窄化或越界；通过单项输入检查不能替代对派生值的检查。

允许使用能够证明适用于当前路径的上游校验结果；若输入经过转换或分支处理，须确认原有保证仍然成立。融合条件不满足时应放弃该融合，推导或 Tiling 条件不满足时按接口约定返回失败或采取合法回退。

复合入口调用内部实现时，同样要满足该实现的前置条件；不能因为另一公开入口有检查，就认为当前路径也受保护。检查后的数据必须与实际传入后续实现的数据一致。

检视时要进入检查函数，找到与文档限制对应的条件和失败返回；只找到 `CheckShape`、`CheckDtype` 等函数名或调用语句，不能证明已经校验。

### 错误示例

```cpp
// ❌ 错误：未校验输入存在性与 Shape 有效性，直接用于推导
const gert::Shape* inputShape = context->GetInputShape(0);
int64_t dimValue = (*inputShape)[1];  // 未确认秩与维度有效，越界或未知维时结果无效
```

另一个容易漏检的情况是检查函数没有实际判断。下面是伪代码，函数名不代表 SDK API。接口要求 `input_tensor` 必须为四维 Tensor，输入已经完成非空检查；本例传入三维 Tensor：

```python
def CheckShape(input_tensor):
    return SUCCESS  # ❌ 未读取任何维度，无论输入是什么都返回成功。

if CheckShape(input_tensor) != SUCCESS:
    return PARAM_INVALID
执行算子(input_tensor)  # 三维 Tensor 仍进入计算。
```

入口确实调用了检查函数，但函数没有实现接口规定的限制。问题不能通过增加一次相同的函数调用解决。

### 正确示例

```cpp
// ✅ 先按当前阶段契约校验，再使用输入
const gert::Shape* inputShape = context->GetInputShape(0);
if (inputShape == nullptr || inputShape->GetDimNum() < 2) {
    return ge::GRAPH_FAILED;  // 校验失败，不继续依赖该输入
}
int64_t dimValue = (*inputShape)[1];
```

对上面的空检查函数，应补充实际判断，并保留入口的失败返回：

```python
# 伪代码；ndim 表示 Tensor 的维数。
def CheckShape(input_tensor):
    if input_tensor.ndim != 4:
        return PARAM_INVALID
    return SUCCESS

if CheckShape(input_tensor) != SUCCESS:
    return PARAM_INVALID  # ✅ 三维 Tensor 在这里返回，不执行算子。
执行算子(input_tensor)
```

### 注意事项

除零要求参见 ascendc-red-line.md 条例1；内存操作长度要求参见 cpp-secure.md SEC-2.1。

- 对新增或收紧的公开限制，双向核对接口说明与实际检查分支；说明中的支持范围应能对应到代码行为，不能用修改文档掩盖此前已承诺且仍须兼容的功能。
- 规范化、默认值填充或类型转换之后，重新确认校验仍覆盖实际使用的值；不要求受信任的内部函数机械重复已经成立的检查。
- 参数错误的返回行为和诊断分别按 TOPK-1 及 LOG 条款检查，避免对同一缺失校验重复报告。
- 对每条公开限制，依次核对入口调用、检查函数中的实际条件、失败返回及后续是否停止执行；其他路径已经完成的有效校验无需重复增加。
- 逐个追踪校验读取的形状与后续使用的形状。逻辑秩和维度约束应按接口契约验证，Tiling 的切分、步长和缓冲区大小应核对其实际使用的存储形状。若两者经格式转换、对齐或标量规整后不同，用一组逻辑形状与存储形状不同的合法输入代入。修改建议应分别说明两层各自检查什么，并保留独立且正确的逻辑接口校验。
- Host 侧全量输入 Tensor 非连续视图（带 stride）的入口拒绝、连续化与下游 stride 寻址闭环由 `ascendc-host-rules.md` HOST-10 主报，本条不重复计数。
- 同时检查失败路径，尤其是秩校验失败后构造诊断信息的代码。若秩为 1 并已进入拒绝分支，则诊断只能读取存在的维度，例如仅打印实际秩和期望秩，或在访问各维前另行确认其存在。若根因是诊断取用的维度索引不在实际秩范围内，归 `lv0 / 索引/计数`，并在后果中说明越界访问。

---

## TOPK-7: atomic累加需src(ub)与dst(gm)清零处理

**严重级别**：高

### 问题描述

atomic 累加指令需要 src（UB）与 dst（GM）做清零处理。未清零可能导致累加结果包含初始垃圾值，影响计算精度。

### 错误示例

```cpp
// ❌ 错误：src 与 dst 未清零即执行 atomic 累加
AscendC::AtomicAdd(dstGM[0], srcLocal, srcLength);  // 累加结果包含初始垃圾值
```

### 正确示例

```cpp
// ✅ 清零 src (UB)
AscendC::SetTensor<float>(srcLocal, 0, srcLength);
// ✅ 清零 dst (GM) 或确保初始值为0
AscendC::DataCopy(dstGM[0], srcLocal, dstLength);  // 先清零
// ✅ 再执行 atomic 累加
AscendC::AtomicAdd(dstGM[0], srcLocal, srcLength);
```

### 注意事项

atomic 与初始化、atomic 与普通访问并发执行的判定，参见 ascendc-red-line.md 条例7。

---

## TOPK-8: 可整数计算时不允许无依据地转浮点数计算

**严重级别**：中

### 问题描述

元素数量、索引、偏移、字节数、分块数等要求精确整数语义的计算，应使用能够容纳输入和中间结果的整数类型，并检查溢出。不得为简化取整、绕过整数溢出或未经验证的性能收益而转为浮点数计算后再转回整数。

### 错误示例

```cpp
// ❌ 错误：尺寸转 float 相乘再转回整数，未证明精度与范围
int64_t totalBytes = static_cast<int64_t>(
    static_cast<float>(elemNum) * static_cast<float>(elemBytes));
```

不合规：将尺寸转换为 `float` 后相乘再转为整数，未证明精度与范围；用浮点除法和取整计算分块数，未证明其在全部合法尺寸上与精确整数结果一致。

### 正确示例

```cpp
// ✅ 精确整数语义用整数类型计算，运算发生前提升操作数宽度
int64_t totalBytes = static_cast<int64_t>(elemNum) * elemBytes;
```

合规：使用经过范围验证的整数运算计算元素总数；按算子数学定义使用浮点数计算缩放比例。

### 注意事项

- 数学定义要求实数运算，如比例、归一化、插值或带指定舍入规则的实数计算；使用浮点数时仍须遵守算子精度与特殊值契约。
- 所调用接口明确要求浮点参数或结果；在接口边界转换，并验证可表示范围及所需精度，不将该需求扩散到无关的整数计算。
- 针对目标硬件的浮点优化已有可核验依据：证明覆盖的输入范围、所有中间结果、舍入误差及转回整数的行为满足要求，并提供性能收益依据。对索引、分配尺寸等精确结果，必须证明与规定的整数结果一致；近似相等不足以构成例外。
- 使用更宽整数类型时须在运算发生前完成必要的类型提升，不能在窄类型已经溢出后再赋给宽类型。浮点转整数前应保证值有限且处于目标类型可表示范围，并满足所需的取整方式。

---

## TOPK-9: 宏定义中临时变量命名不能和外部变量冲突

**严重级别**：中

### 问题描述

宏定义中临时变量命名不能和外部变量冲突。宏展开后，临时变量可能与作用域内其他变量同名，导致意外行为。

### 错误示例

```cpp
// ❌ 错误：临时变量 sum 可能与外部变量冲突
#define COMPUTE_SUM(a, b) ({ \
    int64_t sum = (a) + (b); \
    sum; \
})
```

### 正确示例

```cpp
// ✅ 临时变量使用可区分的命名前缀
#define COMPUTE_SUM(a, b) ({ \
    int64_t _macro_sum_result = (a) + (b); \
    _macro_sum_result; \
})
```

### 注意事项

- 临时变量命名应采用与外部变量可区分的前缀（如示例中的 `_macro_` 前缀），覆盖宏内全部临时变量。
- statement expression 形态（`({ ... })`）为 GCC 扩展；可移植性要求高的代码应改用 inline 函数。

---

## TOPK-10: dlopen管理的so禁用thread_local

**严重级别**：高

### 问题描述

项目禁止在由 `dlopen`、`dlclose` 管理的 so 中使用 `thread_local` 变量。检视应覆盖动态库构建和实例化后实际包含的声明，而非仅搜索当前源文件的全局变量。

适用范围：

- 命名空间或全局作用域的 `thread_local` 变量、函数内线程局部变量、类的 `static thread_local` 成员。
- 模板实例、宏展开、头文件定义及内联函数中引入的线程局部变量；根据实际构建配置判断是否进入目标 so。
- 本项目可控制并编入或链接到目标动态加载单元的实现代码。依赖库中发现相关声明时，应核实加载关系及责任边界，不能仅因存在依赖就认定目标 so 违规，也不能遗漏本项目可控制的封装和实例化代码。

### 错误示例

```cpp
// ❌ 错误：编入 dlopen/dlclose 管理的 so 的线程局部声明
thread_local MyContext tlsContext;        // 命名空间或全局作用域
static thread_local int32_t tlsCounter;   // 类的 static thread_local 成员同理
```

### 正确示例

```cpp
// ✅ 使用显式传入、所有权清晰的上下文或状态对象，明确其创建、使用及销毁责任
struct SessionContext {
    MyContext context;  // 由持有者创建、传递并销毁，生命周期不绑定线程
};

int32_t Process(const SessionContext* session, const Input& in) {
    return session->context.Compute(in);  // 状态随调用显式传入，不依赖线程局部存储
}
```

### 注意事项

- 线程局部对象的生命周期与线程关联，其析构函数、注册的清理回调以及对象持有的指针或资源可能依赖 so 中的代码和数据。动态库关闭、线程退出及后续回调之间若缺少可靠的生命周期协调，可能产生悬空访问或清理顺序问题。
- `dlclose` 成功不保证动态库立即卸载；是否实际卸载还受引用和运行时状态等影响。不得以“每次 `dlclose` 都会立即卸载”解释本规则，也不得以某次运行未卸载作为解除项目禁令的依据。
- 关闭动态库前，停止新的调用，等待已有调用及异步任务结束，并按约定清理相关状态、注销回调，确保后续线程退出或回调不会再进入待卸载代码。
- 不得简单将 `thread_local` 改成共享全局或静态变量；替代实现须同时满足隔离、并发安全及生命周期要求。
- 参考：[Linux dlclose 接口说明](https://www.man7.org/linux/man-pages/man3/dlclose.3.html)。项目禁令按本条执行，接口说明用于理解卸载语义。

### 专属检视方法

确认目标 so 包含上述 `thread_local` 声明或实例时判定 `FAIL`；构建归属或依赖责任不明确时判定 `SUSPICIOUS`，注明需要核实的构建与加载证据。

---

## TOPK-11: 在使用SyncAll的场景，需要使用SetScheduleMode设置BATCH_MODE_SCHEDULE

**严重级别**：高

### 问题描述

工程化算子中，若某次 Kernel 启动实际可能执行 `SyncAll`，对应 Host 侧 Tiling 成功路径必须通过 `SetScheduleMode` 设置 `BATCH_MODE_SCHEDULE`。该配置必须作用于同一次启动所使用的上下文；缺少或错误的调度配置可能在多流场景导致卡死。

### 错误示例

```cpp
// ❌ 错误：该 Kernel 会执行 SyncAll，Tiling 成功路径未设置调度模式即返回
ge::graphStatus Tiling(TilingContext* context) {
    // ... tiling 计算与 tilingData 设置
    return ge::GRAPH_SUCCESS;  // 多流场景缺少 BATCH_MODE_SCHEDULE，可能卡死
}
```

### 正确示例

```cpp
// ✅ 放在相关 Tiling 分支的成功返回之前；context 已确认有效。
// 此处是项目命名常量，值 1 表示 batchmode，不假设 SDK 提供同名符号。
constexpr uint32_t BATCH_MODE_SCHEDULE = 1U;
const auto ret = context->SetScheduleMode(BATCH_MODE_SCHEDULE);
if (ret != ge::GRAPH_SUCCESS) {
    return ret;
}
// 后续流程不得覆盖此设置；该 context 必须对应将执行 SyncAll 的 Kernel。
```

### 注意事项

- 本条的 `SetScheduleMode` 要求适用于工程化算子的 Host 侧 Tiling 流程。直调 Kernel 场景应按对应版本接口文档使用 `__schedmode__` 配置所需调度模式，不为直调路径虚构 `TilingContext` 或套用不存在的设置流程。
- 调度模式正确不能替代全核同步参与要求；同步参与核及提前退出问题另见第 12 条。
- 参考：[SetScheduleMode 接口说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/maintenref/basicdataapi/atlasopapi_07_00248.html)、[SyncAll 接口说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/ascendcopapi/atlasascendc_api_07_0204.html)。具体调用方式应与项目使用的 CANN 版本匹配。

### 专属检视方法

检视范围：

- 从实际 Kernel 入口追踪 tiling key、模板参数及运行时分支，确认哪些启动路径可能执行 `SyncAll`；同时检查辅助函数、公共封装、宏及模板实例中的调用。
- 将这些 Kernel 路径映射到对应 Host 侧 Tiling 分支及启动上下文，不能以其他算子、其他分支或其他上下文中存在一次配置作为证据。
- 覆盖所有能够成功返回并启动相关 Kernel 的路径，包括辅助函数返回后的分支、提前成功返回及公共收尾路径。
- 确认设置在启动前生效，且未被后续默认值设置、上下文替换或其他分支覆盖。
- 按当前接口约定处理设置操作的返回结果；接口提供失败状态时，失败路径不得继续按配置成功启动 Kernel。不得虚构接口返回类型或错误码。

判定要求：

- 已确认某个可执行 `SyncAll` 的启动路径未设置 `BATCH_MODE_SCHEDULE`、设置在错误上下文中、被覆盖，或设置失败后仍继续启动，判定 `FAIL`。
- 所有相关成功启动路径均已配置正确模式，且配置在启动时有效，判定 `PASS`。
- 无法确定入口、分支、封装行为或上下文对应关系时，判定 `SUSPICIOUS`，明确缺少的证据；不能仅凭源码中同时出现两个 API 判定通过。
- 经实际构建及分支条件证明不会执行 `SyncAll` 的路径，不因未设置该模式而触发本条。

---

## TOPK-12: 调用全核同步API（SyncAll、CrossCoreWaitFlag）时禁止做BlockDim的限制

**严重级别**：高

### 问题描述

全核同步不得被 `BlockDim`、有效核数、核索引或其他只让部分参与核进入的条件包围。实际启动核数大于处理数据的有效核数时，无数据核也必须按同步协议参与，不能在同步前直接返回。

### 错误示例

```cpp
// ❌ 错误：无数据核在 SyncAll 前提前返回，同步参与核不完整
if (AscendC::GetBlockIdx() < usedCoreNum) {
    // 完成本轮数据计算或搬运
} else {
    return;  // 无数据核退出，未参与下方全核同步
}
AscendC::SyncAll<false>();
```

### 正确示例

```cpp
// ✅ 数据分支与全核同步分开：usedCoreNum 为需要处理数据的核数；实际启动的参与核可能更多。
// 此处假定所有参与核均执行这一轮 SyncAll，Host 调度配置见第 11 条。
if (AscendC::GetBlockIdx() < usedCoreNum) {
    // 完成本轮数据计算或搬运，并满足相应流水同步要求。
}
AscendC::SyncAll<false>();
// 无数据核不得在上面的 SyncAll 前提前返回。
```

### 注意事项

Host 侧调度模式配置要求参见本文件第 11 条。

### 专属检视方法

- 检查入口、辅助函数、条件分支和循环，确保同步域内各参与核按协议完成对应的同步轮次；限制数据计算的分支不能跳过所需同步。
- 检查 `CrossCoreWaitFlag` 时，应结合对应的置位操作、同步模式、标志及参与核范围确认配对；不能只把 wait 移到分支外而遗漏发送端。
- 核范围限制应放在数据计算或搬运上。全核同步的参与范围按实际接口协议确定；不能把特定核间握手机械改成所有核执行相同调用。

---

## TOPK-13: 原地与非原地模式都要读取原输入

**严重级别**：高

### 问题描述

当接口规定 `inplace` 只决定结果写到哪里时，两种模式都必须使用调用者传入的 Tensor 数值。新建输出 Tensor 只能改变输出位置，不能把尚未写入数据的新 Tensor 当成原输入。

本条检查输入读取和输出写回是否符合接口约定。只有接口明确承诺两种模式计算相同时，才要求比较数值一致性。

### 错误示例

以下均为伪代码，不代表 SDK API。`算子计算(input, output)` 读取 `input` 的数值并将结果写入 `output`，支持两者为同一 Tensor。`inplace` 只控制输出是否复用原输入；`empty_like` 只分配同形状 Tensor，不复制数值，也不保证内容为零。

```python
# input_tensor 是调用者提供的非零 Tensor。
output_tensor = input_tensor if inplace else empty_like(input_tensor)
算子计算(input=output_tensor, output=output_tensor)  # ❌ 两个参数都传了输出 Tensor。
```

原地模式下，`output_tensor` 就是原输入，因此仍读到原输入数值。非原地模式下，原输入被新分配、尚未写入数据的 Tensor 替换；虽然没有修改原输入，计算也没有使用它。

### 正确示例

```python
# 伪代码；只改变输出位置，计算输入始终是原 Tensor。
output_tensor = input_tensor if inplace else empty_like(input_tensor)
算子计算(input=input_tensor, output=output_tensor)  # ✅ 分别传入输入和输出。
```

若另一个算子的底层接口只能原地读写同一 Tensor，非原地调用才需要先复制输入值，再将副本交给底层接口；只分配存储不能代替复制。

### 注意事项

- 未初始化 Tensor 的内容不可预期，不能把错误结果描述成固定的零或其他确定值。
- 同时检查数值和输入是否被修改；只确认非原地模式没有改动输入，不能证明输出正确。
- 是否返回某个输出，与内部计算是否需要它，应分别依据接口和计算过程判断。

### 专属检视方法

1. 查接口说明，确认原地选项改变的是写回位置，还是还允许改变计算方式。
2. 沿非原地分支查看原输入传到了哪里。遇到新分配的 Tensor，检查有没有复制原输入，以及它被当作输入还是输出传入下一层。
3. 使用同一份非零输入的两份副本，分别运行两种模式；按接口精度要求比较输出，并检查非原地调用后的输入保持不变。

---

## TOPK-14: 跳过空任务后仍要处理后续任务

**严重级别**：高

### 问题描述

当一个核连续处理多个任务时，跳过当前空任务不能导致后续非空任务也被跳过。检查任务分配、取下一个任务和主循环退出条件之间的关系。本条针对漏算；访问越界和并发覆盖另按相应内存规则检查。

### 错误示例

以下均为伪代码，不代表 SDK API。接口允许空任务，空任务没有待计算输出。任务总数为 6，由两个核按编号交替领取：核 0 负责 0、2、4，核 1 负责 1、3、5。`task_chunks` 是记录每个任务块数的整数 Tensor，本例取值为 `[1, 1, 0, 1, 2, 1]`。`state` 保存当前核的任务编号和是否继续计算的状态。

```python
state.next_task = core_id
state.active = False

def 取下一个任务(state):
    if state.next_task >= 6:
        state.active = False
        return
    state.current_task = state.next_task
    state.next_task += 2
    state.active = task_chunks[state.current_task] > 0  # ❌ 空任务使整个任务循环结束。

取下一个任务(state)
while state.active:
    计算当前任务(state.current_task)
    取下一个任务(state)
```

核 0 完成任务 0 后取到空任务 2，`state.active` 变为 `False`，主循环退出。任务 4 还有两个块，却再也没有被取出。

### 正确示例

```python
# 伪代码；主循环不变，只改取任务过程。
def 取下一个任务(state):
    while state.next_task < 6:
        state.current_task = state.next_task
        state.next_task += 2
        if task_chunks[state.current_task] == 0:
            continue  # ✅ 当前任务为空，继续找本核的后续任务。
        state.active = True
        return
    state.active = False  # 本核的全部任务都已经取完。
```

核 0 会跳过任务 2，继续领取任务 4；只有后续确实没有任务时才退出主循环。

### 注意事项

- 空任务是否受支持、空任务是否仍需写出初值，应先查接口说明。
- 一个核处理多个任务时，不能把“当前任务没有数据”当作“这个核以后都没有数据”。
- 取任务过程和主循环要一起检查；只看空任务分支的局部 `return`，不能判断它是否导致后续任务丢失。
- 任务起点、步长和归属均正确，仅把合法空任务误当成“后续任务已取完”时，主根因固定归 `lv0 / 空值/null`，不能按最终漏算症状归为 `索引/计数`；只有问题来自任务分区、核间归属或共享调度状态时才归 `lv3 / tiling/分核错误`。

### 专属检视方法

1. 写出各核取得任务编号的起点、步长和终点。
2. 从空任务分支继续追到取任务函数和主循环，确认后续任务是否仍有机会执行。
3. 选择“空任务后面还有非空任务”的合法输入，逐项核对后面的输出有没有被计算；涉及完整分核方案时，需要结合详设判断。
4. 按实际触发退出的条件确定根因。任务起点、步长、归属和编号推进正确，而零长度任务被当成结束标志时，归 `lv0 / 空值/null`。编号或计数本身算错时，才归索引/计数。

---

## TOPK-15: 平台能力、实现路由与文档规格保持一致

**严重级别**：高

### 问题描述

不同平台支持的 shape、dtype、format、layout、对齐要求和属性组合可能不同。应逐平台核对**硬件及 API 能力、算子文档、入参校验、实现选择和 Host 优化模板路由**：文档承诺支持的组合必须有可达实现，不支持的组合必须在执行前拦截。

A2（910B）和 A3（910C）都对应 **arch22（`NpuArch::DAV_2201`）**，A5 对应 **arch35（`NpuArch::DAV_3510`）**。arch35 具备 FP4、FP8 的原生计算能力，arch22 不具备相应原生计算能力。不能把 A5 的类型支持范围直接用于 A2/A3；A5 硬件支持某种类型，也不代表当前算子、当前 SDK/API 和所有模板都已支持该类型。

Host 侧通过平台接口 `GetCurNpuArch()` 获取当前设备的指令架构，按 arch22、arch35 等架构差异选择实现。不能用 `Ascend910B`、`Ascend910C` 等产品名称或名称前缀代替架构判断；选择了正确架构后，还要按该平台的算子规格检查输入。

### 错误示例

以下均为伪代码，不代表 SDK API。本例算子的文档和实现已确认以下 dtype 支持范围；FP4/FP8 在此是类型类别简称，不是真实 SDK 枚举，仅表示本例已支持的具体格式。两次调用的 shape 分别满足各自平台的限制，仅检查 dtype 差异。

| 平台 | 指令架构 | 本例算子文档支持的 dtype |
| --- | --- | --- |
| A2（910B）/A3（910C） | arch22 | FP16、BF16 |
| A5 | arch35 | FP16、BF16、FP4、FP8 |

```python
arch = 查询当前指令架构()
# ❌ 将两个平台支持类型的并集作为共同白名单。
if input_tensor.dtype not in {FP16, BF16, FP4, FP8}:
    return 参数错误
if arch == NpuArch.DAV_2201:
    执行arch22实现(input_tensor)
elif arch == NpuArch.DAV_3510:
    执行arch35实现(input_tensor)
else:
    return 不支持当前架构
```

在 A2/A3 传入 FP4 或 FP8 时，校验仍然通过，随后进入不支持该类型的 arch22 实现。架构分支虽然选对了，平台的输入规格却没有被落实。

shape 也需要按平台检查。例如文档规定某个形状仅在 arch35 支持，若所有平台统一使用 arch35 的形状检查条件，同样会使 arch22 接受不支持的输入；不能只替换 dtype 白名单而继续共用错误的 shape 条件。

另一类错误是按设备名称选择 Host 优化模板。假定已有 arch22 优化模板支持 A2/A3，下列条件仍会使名称不以 `Ascend910B` 开头的 A3 错过该模板：

```python
if 查询设备名称().startswith("Ascend910B") and 满足模板输入限制:
    执行arch22优化模板(input_tensor)  # ❌ 名称判断遗漏同架构设备。
else:
    执行已支持的回退实现(input_tensor)
```

即使把 `Ascend910C` 加入名称列表，也不能代替指令架构判断。

### 正确示例

本例使用前述支持表，先选择平台，再检查该平台的 dtype 和 shape 等条件，最后选择实现。`符合当前平台文档中的shape及组合限制` 表示检查该平台公开的秩、维度范围、对齐、layout 和属性组合；具体限制由目标算子的文档给出，不使用另一平台的条件代替。

```python
arch = 查询当前指令架构()  # 对应平台接口 GetCurNpuArch()。
if arch == NpuArch.DAV_2201:
    allowed_dtypes = {FP16, BF16}
elif arch == NpuArch.DAV_3510:
    allowed_dtypes = {FP16, BF16, FP4, FP8}
else:
    return 不支持当前架构或架构查询失败

if input_tensor.dtype not in allowed_dtypes:
    return 参数错误  # 报错说明当前架构和允许的 dtype。
if not 符合当前平台文档中的shape及组合限制(arch, input_tensor, attributes):
    return 参数错误  # 报错指出不符合的具体平台约束。

# 模板条件是该平台公开支持范围内的进一步选择条件。
if 满足当前架构优化模板条件(arch, input_tensor, attributes):
    执行当前架构优化模板(arch, input_tensor, attributes)
else:
    执行当前架构已支持的通用实现(arch, input_tensor, attributes)
```

本例假定通用实现覆盖该平台其余已公开支持的输入。优化模板条件不满足，不等于整个算子不支持该输入；如果通用实现也不支持，则不能在文档中承诺该组合可用。

### 注意事项

- 平台规格应以具体算子的已发布说明及对应版本的 API 支持范围为准。不能因为编译器识别某个 dtype，就认定当前平台能够执行该类型的算子。
- 同一平台也可能对不同 dtype 规定不同 shape、对齐和 layout 限制，应检查组合条件，不能仅分别检查各参数是否在某个白名单中。
- 文档写明不支持时，代码必须有对应拦截；代码新增或收紧限制时，应同步核对 README、aclnn、PyTorch API 及算子列表等公开说明，不能只改一侧，也不能只收紧文档来掩盖已有支持承诺未实现的问题。
- `__NPU_ARCH__` 是 Kernel 侧编译宏，不能代替 Host 的当前设备架构查询；也不能把所有非 arch22 设备都当成 arch35。
- 同属 arch22 不代表核数、内存容量等资源参数都相同；资源配置仍应查询实际平台。
- 不支持的 dtype 未拦截，归 `lv1 / dtype/format`；shape 限制未拦截，归 `lv1 / shape/校验缺失`。仅漏选已有优化、结果仍正确的情形按性能问题处理，不强行归入功能级别。

### 专属检视方法

1. 按平台列出文档中的 shape、dtype、format、layout、对齐和属性组合限制，核对对应硬件、SDK/API 及已有实现是否支持；硬件能力不能直接当成算子的公开支持范围。
2. 从每条文档限制查找实际校验和失败返回，再反向检查代码中的平台限制是否有同等语义的文档说明。报错应说明当前平台和该平台期望的值。
3. 沿 `NpuArch` 判断追踪实现、TilingKey、Host 优化模板和工作区分配，确认均使用当前平台的条件；A2/A3 均应按 arch22 选择实现，而不是按产品名称分开。
4. 对同一输入分别代入各平台条件：例如本例的 FP4/FP8 在 arch22 应被拒绝，在 arch35 满足文档约束时应进入已支持实现；对 shape 则检查各平台边界值、边界外值及与 dtype 的组合。
5. 在同一平台内选取同时命中多个模板条件的输入，按实际分支顺序记录第一个命中项。继续核对该 TilingKey 下生效的模板参数和配置值，例如量化模式、布局或是否启用辅助输入。若两个分支使用同一个合法 key，应确认下游读取的模式仍能区分两者。只有实际选中的实现与输入契约不符才判为功能缺陷。若合法回退仅改变性能，按性能问题记录。

---

## TOPK-16: 参数转换不能改变调用者的含义

**严重级别**：高

### 问题描述

参数经过 Python、C++ 和底层接口时，类型转换及默认值处理必须保留调用者的含义。重点区分省略参数、显式 `None`、零和空 Tensor；这些值不能仅因都被视为“空”就互相替换。

本条检查公开参数从入口到实际使用处的转换，不要求内部函数保持未承诺的兼容性。

### 错误示例

以下均为伪代码，不代表 SDK API。`null_block_id` 表示需要跳过的缓存块编号：省略参数时默认跳过编号 0；显式传 `None` 表示关闭过滤。底层用负数表示关闭过滤。本例的 `cache_ids` 是取值为 `[0, 1]` 的整数 Tensor，两个编号均对应有效数据；`处理缓存块` 表示完成该块的计算，不改变过滤条件。

```python
def 调用算子(cache_ids, null_block_id=0):
    skip_id = 0 if null_block_id is None else null_block_id  # ❌ None 也变成 0。
    for block_id in cache_ids:
        if skip_id >= 0 and block_id == skip_id:
            continue
        处理缓存块(block_id)
```

省略参数时，跳过块 0 符合默认行为。但显式传 `None` 时仍会跳过块 0，调用者要求关闭过滤的含义被转换丢失。

### 正确示例

```python
# 伪代码；省略参数仍取默认值 0，显式 None 转成底层约定的负数。
def 调用算子(cache_ids, null_block_id=0):
    skip_id = -1 if null_block_id is None else null_block_id
    for block_id in cache_ids:
        if skip_id >= 0 and block_id == skip_id:
            continue
        处理缓存块(block_id)
```

省略参数只处理块 1；显式传 `None` 则处理块 0 和块 1。

### 注意事项

- -1 是这个接口的约定，不能推广成所有参数表示“未提供”的固定值。
- 同样要核对跨层参数的实际类型。Tensor 描述符、整数列表和普通指针不能仅因内容都表示整数就互换，应以当前生成头文件和接口声明为准。
- 参数名称一致不代表含义一致，还需核对顺序、长度、默认值和返回值。

### 专属检视方法

1. 从接口说明分别列出省略参数、显式 `None`、零和普通有效值的含义。
2. 逐层记录这些输入实际被转换成什么值或类型，再追到使用该参数的判断分支。
3. 验证被误当作默认值的合法数据是否仍参与计算；例如本案例要使用编号 0 的有效缓存块，而不能只测试其他编号。

---

## TOPK-17: 检查中间 Tensor 是否提前丢失精度

**严重级别**：高

### 问题描述

检查每个中间值产生、保存、再次读取和参加计算时的数据类型。最终使用 FP32 指令，并不代表输入给这条指令的数据仍保留 FP32 精度。

本条检查与计算方案或既定精度要求不符的中间转换，不把所有低精度存储都判为错误，也不统一要求改成 FP32 或 FP64。

### 错误示例

以下均为伪代码，不代表 SDK API。`coefficient`、`value`、`previous_product` 都是 FP32 Tensor。本例计算方案要求系数保持 FP32 精度参与 `(value - previous_product) * coefficient`，仅在本阶段结果写回时转成 BF16；该结果还要参加后续矩阵乘。`cast` 表示按目标类型逐元素转换并舍入。

```python
coefficient_bf16 = cast(coefficient, BF16)  # ❌ 系数在乘法前提前舍入。
coefficient_fp32 = cast(coefficient_bf16, FP32)
stage_result = cast((value - previous_product) * coefficient_fp32, BF16)
后续矩阵乘(stage_result, other_tensor)
```

乘法虽然使用 FP32 类型，系数却已经经过 BF16 舍入。转回 FP32 只改变表示类型，不能恢复已丢失的数值，差异还可能传入后续计算。

### 正确示例

```python
# 伪代码；直接使用原 FP32 系数，本阶段结果仍按方案写回 BF16。
stage_result = cast((value - previous_product) * coefficient, BF16)
后续矩阵乘(stage_result, other_tensor)
```

### 注意事项

- 本例需检查乘法前的中间舍入；输入接口支持 BF16，不代表任意中间步骤都可以提前转成 BF16。
- 精度失败还可能来自索引、公式、同步或标杆错误，不能只凭误差存在就判定为舍入问题。
- 是否允许这次转换，需要结合当前计算方案、输入范围和精度标准判断，不能仅凭出现 BF16 就认定有缺陷。

### 专属检视方法

1. 沿一个实际参与计算的值，列出产生、存储、读取和计算时的数据类型。
2. 找出低精度转换的位置，核对后面是否还要继续计算，以及计算方案是否允许这次舍入。
3. 使用原失败输入比较修改前后结果，确认改善来自正确的数据类型和计算顺序；不能改输入范围或放宽阈值来掩盖失败。
4. 输出时注明 TOPK-17，并逐个说明发生转换的值在数据流中的角色，例如参与运算的系数、供下一阶段消费的中间 Tensor 或算子对外输出。若缺陷是提前舍入违反分阶段计算的精度约定，根因归为 `lv3 / 累加顺序/舍入`。本例的 `stage_result` 是后续矩阵乘使用的中间 Tensor，按方案写回 BF16 合法。单独能从标量取值范围确认的整数溢出或位宽不足，归 `lv0 / 数值溢出/位宽`。
