# Ascend C Matmul 编码规范

```
<适用>
语言: 不限
侧别: All
默认启用: true

领域: true
触发: Matmul, MatMul, matmul, matMul, mat_mul, MATMUL, MAT_MUL
关联适用: 检视输入的文件路径（PR 使用变更文件路径）明确位于 Matmul 算子目录，例如路径中的独立目录名为 matmul 或 mat_mul，忽略大小写；也可依据已有的调用、注册、构建证据确认归属。记录证据来源，按实际受影响的分支应用条款。
</适用>
```

## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| MATMUL-1 | Matmul 各入口的 shape 和 dtype 契约必须一致 | 类型安全 | 高 | [适用: All] |
| MATMUL-2 | Matmul 转置标志必须与源布局和搬运偏移一致 | 数据搬运 | 高 | [适用: Kernel] |
| MATMUL-3 | Matmul 写回须按回调单位和实际布局计算 | 数据搬运 | 高 | [适用: Kernel] |
| MATMUL-4 | Matmul 的 UB 和 workspace 预算须覆盖实际消费区间 | 内存安全 | 高 | [适用: All] |
| MATMUL-5 | Matmul 分核须覆盖所有有效 tile 和尾块 | Tiling设计 | 高 | [适用: All] |
| MATMUL-6 | Matmul 的规约与融合后处理须符合接口语义 | 精度保护 | 高 | [适用: All] |
| MATMUL-7 | Matmul 平台声明、TilingKey 与产物签名须一致 | 编译配置 | 高 | [适用: All] |
| MATMUL-8 | Matmul 流水须按缓冲区与槽位闭合同步依赖 | 核内同步 | 高 | [适用: Kernel] |
| MATMUL-9 | Matmul Tiling 改造须保留分支选择与失败回退语义 | Tiling设计 | 高 | [适用: Host] |
| MATMUL-10 | Matmul 精度回归须验证完整产物与失败传播 | 精度保护 | 中 | [适用: All] |

---

## MATMUL-1: Matmul 各入口的 shape 和 dtype 契约必须一致

**严重级别**：高

### 问题描述

适用于 Matmul 的 InferShape、InferDataType、aclnn、Tiling 和 Kernel 选择逻辑。对每条可达路径核对 rank、转置后的 K、batch 广播、dtype/format 和辅助张量形态。图模式和 eager 模式各自的入口约束须与其下游实现和公开接口一致。

### 错误示例

以下为伪代码。此路径的接口只承诺两个二维矩阵相乘，Tiling 已要求 `rank == 2`。

```python
def infer_matmul_shape(a, b):
    if a.rank < 2 or b.rank < 2:  # ❌ 也接受了三维输入。
        return INVALID_SHAPE
    if a.shape[-1] != b.shape[-2]:
        return INVALID_SHAPE
    return (a.shape[-2], b.shape[-1])
```

传入 `[2, 3, 4]` 与 `[2, 4, 5]` 时，推导返回 `[3, 5]`，Tiling 才拒绝这组输入。

### 正确示例

```python
# 伪代码。同一条二维路径的 InferShape 和 Tiling 共享此检查。
def check_matmul_shape(a, b):
    return a.rank == 2 and b.rank == 2 and a.shape[1] == b.shape[0]
```

二维输入 `[3, 4]` 与 `[4, 5]` 仍推导为 `[3, 5]`。如果另有支持 batch 的路径，按其接口规则校验各批次轴。通用校验前置见 [TOPK-6](ascendc-topk.md)。

### 注意事项

按各阶段契约解释动态维度占位值。区分 `M=0`、`N=0` 或 batch 为零产生的空输出，以及 `K=0` 仍须生成 M×N 个元素的路径。涉及 bias 或多个输出时，逐个核对它们的初始化与返回值。标准广播取相等维或非 `1` 的维，`0` 与 `1` 组合时结果为 `0`。接口有专门的空输入约定时，核对推导、入口和填充路径是否兑现该约定。

### 专属检视方法

1. 沿同一个入口与 SoC 核对逻辑 shape、存储 shape、format 和派发分支。NZ、低位打包等路径须按实际 format 选择折叠规则，核对 padding 后的 K/N、逻辑 K/N 和承载 dtype。在形状归一化使用 perm 之前校验列表长度、取值和输入 rank。动态路径同时检查未知维及其取定值后的契约。
2. 找到造成不同判定的最小输入，写出最先接受它的入口和下游拒绝或误读的位置。文档改动应对照参数表、示例、接口定义和入口实现，区分推荐值、实测值与强制约束。推荐迁移到其他接口时，核对目标接口支持的 SoC、逻辑 dtype、承载类型转换及输出布局。
3. 按入口首次偏离契约的位置确定主根因。若遗漏或用错 format 分流，导致输入进入另一种格式的形状推导路径，归 `lv1 / dtype/format`。若 format 分流正确，仅该分支缺少秩或维度约束，归 `lv1 / shape/校验缺失`。

---

## MATMUL-2: Matmul 转置标志必须与源布局和搬运偏移一致

**严重级别**：高

### 问题描述

适用于设置或消费 A/B 转置状态的 Matmul Kernel。沿 Tiling 参数、GM 偏移、预搬运与 `SetTensorA` / `SetTensorB` 追溯同一操作数，确认实际传入的缓冲布局、领先维和生效的转置状态彼此匹配。

### 错误示例

以下为伪代码。B 按行存储为 N×K，`N=3`、`K=2`，扁平数据为 `[11, 12, 21, 22, 31, 32]`。计算需要 K×N 的逻辑视图，此处绑定接口使用运行时的转置标志。

```python
bind_matmul_b(b, transpose=False)  # ❌ 把 N×K 的原始存储当作 K×N 读取。
```

逻辑 `B[0, 1]` 对应原存储下标 `1*2+0`，值应为 `21`。按连续 K×N 读则会取到 `12`。

### 正确示例

```python
# 伪代码。从原始 N×K 缓冲读取 B 的逻辑 tile。
offset = n_start * storage_k + k_start
bind_matmul_b(b[offset:], transpose=True)  # ✅ 偏移与运行时转置对应同一布局。
```

如果预搬运已经生成连续 K×N 缓冲，按该新缓冲的偏移和布局绑定即可。

### 注意事项

按目标 CANN 版本、SoC、实际重载和 CopyIn 实现核实模板与运行时参数各自的作用。只在确认两个读取路径对应相同原始缓冲时对比其转置标志。先确认 perm 的长度、取值和输入 rank，再按 perm 读取各轴，包括 shape 归一化的辅助函数。

### 专属检视方法

取 `K != N` 的小矩阵，分别推导至少两个 `B[k, n]` 的实际内存索引，并核对尾块起始地址。用该路径的布局说明或源码确认已有重排是否使表面不同的标志等价。

---

## MATMUL-3: Matmul 写回须按回调单位和实际布局计算

**严重级别**：高

### 问题描述

适用于 Matmul 自定义输出回调及其 Fixpipe 写回。核对 `DataCopyOutParams` 各字段的来源、单位和换算，以及当前 ND/NZ 布局下的尾块宽度与步长。回调读取用户自定义值时，核对同一实例、同一路径上的 `SetUserDefInfo` 与消费端约定。

### 错误示例

以下为伪代码。本回调的 `burstLen` 以 32 B 块计数，源数据每行是 16 个 `float`，即 64 B。`burstLen=16` 表示本次应写回 8 行。

```python
rows = burst_len  # ❌ 用块数填入要求行数的字段。
write_matmul_output(rows=rows)
```

### 正确示例

```python
# 伪代码。本路径保证字节数是有效行宽的整数倍。
rows = (burst_len * 32) // (16 * 4)
write_matmul_output(rows=rows)  # ✅ 8 行。
```

ND/NZ 的写回步长继续按所选 API 和布局核实。

### 注意事项

32 B 单位是上述回调路径的契约，按目标 CANN 版本、实际重载、源和目标地址空间重新核实每个 `stride` 与长度字段，分别记为元素、字节或数据块。`SetUserDefInfo` 可承载标量，也可承载调用方显式编码的地址，须沿赋值链确定其语义。

### 专属检视方法

对完整块和尾块各算一次实际写回的起始地址、长度与下一块的间距。NZ 步长依赖用户传入的 M 或领先维时，检查初始化顺序和减法下界，确认填充区与有效输出的边界。

---

## MATMUL-4: Matmul 的 UB 和 workspace 预算须覆盖实际消费区间

**严重级别**：高

### 问题描述

适用于 Matmul 中 Tiling 与 Kernel 共同决定的资源布局。UB 检查主缓冲、双缓冲、同步区和临时区的同时使用峰值及对齐。workspace 检查系统区边界、用户区偏移与查询大小是否覆盖各消费者的拷贝、清零和规约区间。

### 错误示例

以下为伪代码。本路径的可用 UB 是 192 KiB，主缓冲与新增的 2 KiB 同步区同时存活。

```python
main_bytes = tiling_choose_tile(ub_bytes=192 * KiB)
kernel_allocate(main_bytes, sync_bytes=2 * KiB)  # ❌ 主缓冲取满时共需 194 KiB。
```

### 正确示例

```python
# 伪代码。Host 和 Kernel 使用同一个同步区大小。
sync_bytes = 2 * KiB
main_bytes = tiling_choose_tile(ub_bytes=192 * KiB - sync_bytes)
kernel_allocate(main_bytes, sync_bytes=sync_bytes)  # ✅ 总预算在 192 KiB 以内。
```

原始 workspace 的用户区起点按实际系统区大小换算，例如复用 Tiling 从 `GetLibApiWorkSpaceSize()` 查得的结果。调用方提供的若已是用户区基址，从该基址直接计算用户区内部偏移。

### 注意事项

核对用户区基址是否已由框架转换，以及 `InitBuffer`、Reduce 或 Fixpipe 临时区的尺寸单位、对齐和有效期。高阶 API 需要的临时区以目标版本和实际重载为准。

### 专属检视方法

1. UB 按当前核和分支列出各 `InitBuffer` 的字节数、槽数与存活期，核对同时存活的峰值是否超过可用容量。对账时先确认 Host 的预留项是否已包含在 Kernel 求和中，避免重复扣减。
2. workspace 将查询大小、wrapper 的清零起点、Kernel 的用户区基址及各内部偏移还原到同一基址，核对每段 `[offset, offset + bytes)`。总空间长度校验只能证明长度关系。涉及固定平台容量的判断，给出目标分支的查询或配置依据，并说明上限是否可达。

---

## MATMUL-5: Matmul 分核须覆盖所有有效 tile 和尾块

**严重级别**：高

### 问题描述

适用于 Matmul 的 TilingKey 选路、启动核数、tile 遍历和尾块写回。由被接收的 M/N/K、batch 和实际参与核数推导工作区间，检查每个有效 tile 都被覆盖，只有算法显式允许的规约路径可以让多个核写同一输出区域。

### 错误示例

以下为单组路径的伪代码。Matmul 的输出有 130 列，每个 tile 最多 64 列。Host 按分核方案传入该次调用的全局任务总数 `total_tiles`，两个核按编号交替领取 tile。单组时 Host 传入 3。

```python
assigned_tiles = total_tiles if groups > 1 else 0  # ❌ 两个核都用零作为任务上界。
for tile in range(core_id, assigned_tiles, 2):
    write_tile(tile, width=min(64, 130 - tile * 64))
```

当 `groups=1` 时，两个核都没有领到任务，整个输出都未写回。

### 正确示例

```python
# 伪代码。total_tiles 已按单组路径计算，核编号和步长保持一致。
for tile in range(core_id, total_tiles, 2):
    write_tile(tile, width=min(64, 130 - tile * 64))
```

核 0 写 tile `0、2`，核 1 写 tile `1`。最后一个 tile 的有效宽度为 2。本例在分配前丢掉了 Host 要求的全局 tile 集合，归 `lv3 / tiling/分核错误`。如果任务总数和归属正确，但某个核把单个空任务当作结束信号，按 [TOPK-14](ascendc-topk.md) 追踪取任务和退出条件。

### 注意事项

区分启动核数与实际参与核数，按目标模式查证 AIC/AIV 的核编号映射。Split-K 的跨核部分和按 MATMUL-6 检查，避免把合法的规约写入当作普通输出重叠。

### 专属检视方法

1. 用 tile 阈值前后、有效 tile 数少于启动核数、最后一批不满核等可达输入推演索引。对单组、单核等特化，先确认调度计数在该分支初始化，再核对计算入口是否因零任务提前返回。比对 Host 分块和 Kernel 的读取、步进及终止条件，记录漏算或重复写的输出坐标。
2. 沿 shape → 乘积 → TilingData 字段 → Kernel 形参核对计数位宽和单位。乘法和向上取整的中间结果须可表示，收窄前须已有可追溯上界。若现有 shape 上限已约束乘积，给出上界推导。
3. 用同一触发输入推演修复后的分配。在修改建议中列出各核领取的任务和尾块的有效宽度，对照 Host 任务集合确认每项都恰好写回一次。

---

## MATMUL-6: Matmul 的规约与融合后处理须符合接口语义

**严重级别**：高

### 问题描述

适用于 Split-K、Stream-K 或带融合后处理的 Matmul。分段规约时核对 K 切片覆盖、部分和精度、初始化与消费顺序。融合后处理核对 bias、缩放、输出转换与激活的顺序，以及辅助张量沿 token、输出通道或 K 分组的索引。存在确定性要求时，核对合并顺序是否满足要求。

### 错误示例

以下为伪代码。一个输出元素的两个 K 段部分和分别为 3 和 4，接口要求合并之后加一次 bias 2。

```python
output = sum(partial + 2 for partial in [3, 4])  # ❌ 得到 11，多加了一次 bias。
```

### 正确示例

```python
# 伪代码。合并完所有部分和再加 bias。
output = sum([3, 4]) + 2  # ✅ 得到 9。
```

`Addbmm` 的 batch 规约同理，多个 batch 各自融合 `self` 会把 `beta * self` 计算多次。按 K 分组的量化缩放若参与定义每组部分和，应在对应分组阶段应用。

### 注意事项

涉及原子累加时，先确认初始化对所有消费者可见。是否需要固定合并次序，以及何时允许舍入、非确定性或提前缩放，以接口和参考算法为准。

### 专属检视方法

选一个输出位置，列出各段 K 范围和计算式。对照参考算法，比较单段与多段路径中 bias、scale、cast 和激活的次数、索引与顺序。若图模式和 eager 各自实现同一融合语义，比较两条路径的对应计算式。

---

## MATMUL-7: Matmul 平台声明、TilingKey 与产物签名须一致

**严重级别**：高

### 问题描述

适用于 Matmul 的 SoC 支持范围、`op_def` 注册、aclnn 门控、Host TilingKey 和构建产物配置。沿同一 SoC 的 dtype/format 组合核对声明、派发和实际产物，并确认所选代码的资源常量来自对应平台。Matmul 平台声明或入口与产物签名不一致时，以 `MATMUL-7` 为主条款，[PREC-5](ascendc-precision-rules.md) 用于补充通用的跨层可达性证据，同一问题报告一次。

### 错误示例

以下为伪代码。该构建按 `(SoC, dtype, format, tiling_key)` 精确选择二进制。ND 与 NZ 共用 TilingKey `7`，各自需要产物，构建规则没有默认生成或回退。

```python
declared_formats = {"ND", "NZ"}
compiled_signatures = {("SoC-A", "FP16", "ND", 7)}
launch("SoC-A", "FP16", "NZ", 7)  # ❌ 声明能接受 NZ，却没有对应二进制。
```

### 正确示例

```python
# 伪代码。只在 NZ 实现、编译和派发均已验证时添加对应签名。
declared_formats = {"ND", "NZ"}
compiled_signatures = {("SoC-A", "FP16", layout, 7) for layout in declared_formats}
```

如果 SoC-A 只提供 ND，入口、Tiling 和公开说明均应将它限制为 ND。平台支持与公开规格的通用检查见 [TOPK-15](ascendc-topk.md)。

### 注意事项

SoC 型号、运行期 `NpuArch` 枚举和编译宏 `__NPU_ARCH__` 属于不同标识体系。按目标分支的映射核实枚举、架构目录、核数、资源容量与对齐，配置可由公共构建规则生成时应追溯生成来源。

声明支持的组合已通过入口，Host 也选出了路径，但没有对应产物时，主根因归 `lv1 / 模板/分支缺失`。

### 专属检视方法

1. 选出受影响的 `SoC × dtype × format` 组合。对每个组合在结论中列出 `op_def` 是否注册、aclnn 平台与规格门控是否接受、Host 选出的 TilingKey 与 Kernel 变体，以及完整产物签名是否匹配。只检查图模式时记录对应图入口。某一层缺少材料时标为待核实。
2. 用 PR head 的签名表或可定位的公共生成规则证明产物覆盖。保留已匹配的对照组合，指出异常组合在哪一层中断。构建按 `(SoC, dtype, format, TilingKey)` 精确匹配时，`format` 是独立的签名字段，ND 和 NZ 即使共用 TilingKey 也须分别核对产物。
3. 平台扩展还需核对 Host 和 Kernel 的核配比与资源布局。新增跨算子调用时，确认单算子构建会加入依赖的实现和 Kernel。

---

## MATMUL-8: Matmul 流水须按缓冲区与槽位闭合同步依赖

**严重级别**：高

### 问题描述

适用于 Matmul 的 A/B 预取、双缓冲、跨轮输出和跨核部分和交接。为每块实际复用的缓冲核对写后读、读后写依赖，以及首轮就绪、末轮回收与提前退出路径。对同一事件必须明确方向、槽位和参与核。

### 错误示例

以下为伪代码。A 有两个 L1 槽位，B 只有一个。MTE1 读取 B 是异步操作，等待 A 槽释放时没有等待 B 的读取完成。

```text
提交 MTE1 从 B_slot0 读取 tile 0
等待 A_slot1 释放
提交 MTE2 将 tile 1 的 B 写入 B_slot0    # ❌ 可能覆盖 tile 0 尚未读完的 B
```

### 正确示例

```text
提交 MTE1 从 B_slot0 读取 tile 0
由 MTE1 在该读取完成后通知 B_slot0 可复用
MTE2 等待 B_slot0 的通知后写入 tile 1 的 B   # ✅ 保护了这块 B 的复用
```

为 B 分配独立槽位时，每个槽仍要在再次复用前完成读写交接。有效同步也可以来自已核实的队列或库调用。共享 Tensor 的通用同步检查见 [RED-7](ascendc-red-line.md)。

### 注意事项

以实际访问区间和管线语义判定同步，辅助函数里的事件或地址不重叠都可能排除风险。跨核软同步另核对计数器初始化、参加核数和等待条件。

### 专属检视方法

从触及的 tile 选择可达的连续两轮，逐项记下 A、B 和输出的地址槽、读写管线、同步方向与事件 ID。确认事件发生在实际读写之间，写出缺失的依赖边或可以证明其成立的源码位置。

---

## MATMUL-9: Matmul Tiling 改造须保留分支选择与失败回退语义

**严重级别**：高

### 问题描述

适用于调整 Matmul Tiling 选择条件、错误码、校验宏或返回值的改动。追踪调用者如何区分输入不支持、当前模板不匹配、真正失败和成功。改动若改变可达的模板或返回极性，须与算子的支持范围一致。

### 错误示例

以下为伪代码。注册表只在收到 `NOT_APPLICABLE` 时尝试通用模板，收到 `FAILED` 时直接终止。输入 `K=48` 合法，但快速模板只支持 32 的整数倍。

```python
def select_fast_matmul(k):
    if k % 32 != 0:
        return FAILED  # ❌ 把模板不匹配当成整个算子失败。
    return SUCCESS
```

### 正确示例

```python
# 伪代码。公共入口已检查过 K 的合法范围。
def select_fast_matmul(k):
    if k % 32 != 0:
        return NOT_APPLICABLE  # ✅ 注册表继续尝试通用模板。
    return SUCCESS
```

修正错误日志时还应核对原校验谓词、返回极性及附带写入。若需调整回退策略，同步改变调用者并覆盖需要回退的输入。

### 注意事项

不同 registry 对相同状态码的处理可能不同，须以被检分支的调用链为准。留意 `bool`、图状态码和整数之间的隐式转换。

### 专属检视方法

追踪返回值直到最终派发或失败。从模板阈值附近取一个应命中和一个应回退的输入，写出每级谓词、实际返回值以及调用方是否继续尝试。

---

## MATMUL-10: Matmul 精度回归须验证完整产物与失败传播

**严重级别**：中

### 问题描述

适用于 Matmul 的精度样例、UT/ST、golden 生成或对比脚本。验证期望用例和输出均参与对比，量化格式、累加和舍入口径与契约一致，并确认生成、执行或对比失败能到达最终判定。

### 错误示例

以下为伪代码。清单要求 `case_a`、`case_b` 两个输出，`compare` 允许 NumPy 式广播。

```python
passed = all(compare(g, y) for g, y in zip(golden_files, output_files))
# ❌ 两侧均为空时返回 True，少一侧文件时也只比较配成的项。
```

若 `case_a` 的 golden 为 `[3, 3]` 而输出只有 `[3]`，先广播再比较也可能误判为通过。

### 正确示例

```python
# 伪代码。文件读取失败也会使测试直接失败。
assert set(golden_by_case) == set(output_by_case) == {"case_a", "case_b"}
for case in ("case_a", "case_b"):
    golden = read_expected_shape(golden_by_case[case], expected_shape[case])
    actual = read_expected_shape(output_by_case[case], expected_shape[case])
    assert compare(golden, actual)
```

`read_expected_shape` 先按用例清单验证实际读取字节数和 shape，再返回供数值比较的张量。纯测试判定问题按测试性质记录，功能级别取值见 [问题级别与细粒度根因](problem-levels.md)。

### 注意事项

空 tensor 可以是合法的已产出结果。用例需显式声明空输出，并与未产出文件或零用例区分。新 golden 如改变参考计算，按目标 SoC、执行分支和实际 API 重载核对精度。例如 HF32 的尾数宽度与舍入模式均需查证，同一数值在不同重载中可能代表不同模式。

### 专属检视方法

核对每个新增生产分支是否有对应测试，并沿 case → golden → 实际输出 → 比较 → 断言检查覆盖。验证至少一个缺文件或比较失败的负例能让整条测试链失败。
