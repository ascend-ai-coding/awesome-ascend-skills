# 越界与容量量值对账（AIC/AIV 非法访问、UB 冲突类）

> 适用于：AIC/AIV Error、MTE 非法 GM 地址、UB 容量冲突、coredump/trap 类问题。核心方法：**把故障地址/容量数字与算子内部对齐粒度、缓冲区容量公式做定量对账**，直接缩小缺陷类别，而不是仅凭日志关键字猜测。

## 1. 越界量对账（page fault / MTE 类）

从设备页错误信息取 `fault_va` 与 `valid_range_start + valid_range_size`，计算：

```text
Δ = fault_va − valid_range 上界
```

| Δ 特征 | 缺陷类型 | 排查方向 |
|--------|---------|---------|
| ≈ 一个对齐粒度（如 16 行 × 行字节数、32B/32 元素对齐量） | 对齐 padding 多读 / 访问长度多算 | 检查尾块对齐 paddedTail 拷贝、DataCopy 长度是否含 padding |
| ≈ 一个 tile / slot / 分形块 | 切片参数错误 | 检查切分逻辑、slot 布局、分形对齐 |
| 随机大值 / 负偏移 | 地址计算或基址/指针错误 | 检查偏移公式、基址选择、多卡 peer 地址映射 |
| ≈ 0（恰好压线） | off-by-one | 检查循环边界、长度 ±1 |

> 多核同一 PC offset + 无 MTE 详细地址的 trap → 先做第 3 节"宏/配置对账"，而非地址对账。

### 1.1 对齐契约：尾块 padding 多读（典型场景）

- **机制**：尾块按 M 方向对齐（如 16 行）做 padding（`paddedTailM = align16(tailM)`），内核 GM→L1 拷贝时把 padding 行一并搬入；尾块位于 GM/peer buffer 边界时 padding 区域在 GM 中不存在（host 未分配）→ MTE 读越界：`errcode=95`、`subErrType=0x4`、多核同一 PC offset、`fault_va` 恰超 `valid_range` 上界且 Δ≈对齐粒度（如 `0x4000` = 16 行×行字节）。
- **对齐契约**：padding 是内核为实现对齐引入的"虚拟数据"，GM 中并不存在。契约成立只有两种方式：① host 为 padding 预留 GM 空间；② 内核拷贝时只取有效行、不碰 padding。**两侧任一假设不一致即缺陷**——审查时必须同时核对 host 分配尺寸与内核拷贝长度。
- **归因**：fault kernel 为融合二进制（如 `_mix_aic`）且内核源码不可见时，禁止把缺陷直接定到可见的 host tiling 代码并标记已验证；应标注"缺陷位于内核执行体"，并用 PC 反汇编（[aicore-errcode-pc.md](aicore-errcode-pc.md)）兜底。

## 2. 容量对账（元素级，UB buffer 类）

```text
需求 = 最坏批次实际搬运量（含不对齐批次额外行/列）
容量 = ROUND_UP32(InitBuffer 元素数 × sizeof(dtype)) / sizeof(dtype)
差值 > 0 → 越界元素数 = 差值，越界字节数 = 差值 × sizeof(dtype)
```

典型陷阱：

- **预留量按常量而非最大值**：double-buffer 预留写 `+2`（固定小量）而实际最坏需要 `+rankSize`/`+1 行 × 维度`；批次不对齐时需求跳变
- **ROUND_UP32 掩盖差值**：容量经 32B 对齐后"看起来够"，实际仍差 1~2 个元素
- **降级分支复用同一预算**：chunk/降级路径的容量检查沿用主路径常量

对账后必须回答：**越界字节落在哪个相邻缓冲区**（见下节），其污染表现往往比崩溃更隐蔽。

## 3. 越界落点与竞争（UB 布局类）

UB 由 TPipe 按分配顺序排布，小量越界通常**不会立即崩溃**，而是砸到相邻 TBuf：

- 越界写落点 = 前一个 buffer 末尾之后 = **下一个 TBuf 的首部**
- 若该 TBuf 保存控制类数据（stride/偏移表、标志位），表现为：数据被污染 → 后续原子累加目标地址错误 → **丢更新/精度固定丢失一小部分**
- 异步搬运（MTE2）与标量写同一区域时存在**竞争**：AllocTensor → CopyIn(异步) → 标量写 → DSB → 原子操作，落地顺序不定
- 判别：无崩溃、无非法地址，仅结果周期性/固定比例错误 → 查相邻 buffer 污染与竞争窗口

## 4. 宏/头文件副作用对账（编译配置类）

设备端 trap（`SC_ERR=0xffffffff`、多核同 PC、error code=286）且**无 MTE 详细越界地址**时，除地址计算外必须核查编译配置：

| 检查点 | 内容 |
|--------|------|
| `ASCENDC_DUMP` 默认值 | assert/printf/dump 等调试接口由该宏控制，**默认开启**；生产构建需显式 `-DASCENDC_DUMP=0`（CMake `ascendc_compile_definitions` / `add_ops_compile_options`） |
| UB 预留 | 调试接口预留 UB（如 SIMD VF 每 AIV 核 2KB，assert/printf/dump 共享）；编译选项 `--cce-disable-asc-reserved-ubuf` 可关闭 |
| 预算对账 | tiling/InitBuffer 若按物理 UB 100% 分配，叠加预留后实际可用不足 → UB 冲突 → trap |
| 头文件引用 | kernel 是否引用 `utils/debug/asc_assert.h`、printf/dump 相关头 |

```bash
grep -rn "asc_assert.h\|kernel_operator_assert\|printf\|asc_dump" <op>/op_kernel/
grep -rn "ASCENDC_DUMP" <op>/ CMakeLists.txt
grep -rn "UB_SIZE\|ubSize\|TOTAL_UB" <op>/op_host/op_tiling/
```

修复：显式 `-DASCENDC_DUMP=0`；或 tiling 扣减调试预留；或移除调试头/接口。

## 5. 判别实验

- **单线程/固定输入复跑**：排除时序竞争（竞争类只在高并发/多批次边界触发）
- **常量输入 vs 运行时输入路径对比**：动态 tiling/flowtable 仅运行时路径依赖
- **边界差分**：规格内 / 恰好压线 / 超规格三档
- **跨平台参数复算**：同代码某平台 PASS 另一平台 FAIL 时，先枚举平台参数（核数、UB 大小、对齐粒度）复算是否落入窄窗，而不是判"芯片固有 bug"

## 6. 修复方向

| 缺陷 | 修复 |
|------|------|
| 预留量不足 | 按最坏批次需求预留（如 +rankSize） |
| 容量公式 | 统一按最坏需求计算，校验 ROUND_UP32 后元素数 |
| 批次不对齐 | 强制对齐切片，或为不对齐批次单独计算需求 |
| 布局冲突 | 关键控制 buffer 与可能越界的搬运 buffer 不相邻；加哨兵 |
| 异步竞争 | 搬运完成（EnQue/Wait）后再做依赖它的标量写 |
| 宏冲突 | 生产 `-DASCENDC_DUMP=0` 或扣减预留 |
