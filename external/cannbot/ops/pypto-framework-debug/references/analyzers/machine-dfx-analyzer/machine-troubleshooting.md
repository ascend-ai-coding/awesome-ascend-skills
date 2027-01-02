# MACHINE 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
> **官方文档**：[`machine.html`](https://pypto.gitcode.com/trouble_shooting/machine.html)

---

## 〇、关键字索引

| 关键字 | 章节 |
|---|---|
| `actualRawMagic` / `Shape size mismatch` / `Data size mismatch` | encode 阶段 actualRawMagic 断言触发 |
| `aicore error` / `AIC ERROR` | AIC ERROR |
| `cce` / `.cce` 文件 | AIC ERROR |
| `core dump` / `aborted` / `segfault` / `segmentation fault` | Host侧捕获异常 |
| `F70006` / `HANDSHAKE_TIMEOUT` | F70006 |
| `launch aicpu failed` / `107003` | AIC ERROR |
| `memory overlap` / `内存重叠` / `内存踩踏` | 怀疑和MACHINE内存处理有关的精度问题 |
| `OOM` / `Out of memory` / `rtMalloc failed` / `workspace 过大` | Workspace 内存异常偏大 |
| `stitch_function` / `stitch` | AIC ERROR |
| `runtime_debug_mode` / `泳道图` / `profiling` / `dyn_topo` | 泳道图相关问题指导 |
| `依赖异常` / `依赖边` / `dependency` | 怀疑精度问题与运行时依赖异常有关 |
| `精度` / `precision`（属于 DFX 范围的） | 怀疑和MACHINE内存处理有关的精度问题 |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `F7XXXX` - `F8XXXX` | **MACHINE** | [`machine.html`](https://pypto.gitcode.com/trouble_shooting/machine.html) |

---

## 二、运行时症状 → 文档章节

| 症状 | 文档章节 |
|---|---|
| **aicore error** | [### AIC ERROR / The aicore execution is abnormal](https://pypto.gitcode.com/trouble_shooting/machine.html#aicore-error-the-aicore-execution-is-abnormal) |
| 精度问题（怀疑内存相关） | [### 怀疑和MACHINE内存处理有关的精度问题](https://pypto.gitcode.com/trouble_shooting/machine.html#id12) |
| 精度问题（怀疑运行时依赖异常） | [### 怀疑精度问题与运行时依赖异常有关](https://pypto.gitcode.com/trouble_shooting/machine.html#id13) |
| encode 阶段 actualRawMagic 断言 | [### encode 阶段 actualRawMagic 断言触发](https://pypto.gitcode.com/trouble_shooting/machine.html#encodeactualrawmagic) |
| Workspace 内存异常偏大 / OOM | [### Workspace 内存异常偏大](https://pypto.gitcode.com/trouble_shooting/machine.html#workspace) |
| `F70006` / HANDSHAKE_TIMEOUT | [### F70006 HANDSHAKE_TIMEOUT](https://pypto.gitcode.com/trouble_shooting/machine.html#f70006-handshake-timeout) |
| Host 侧 segfault / 堆栈崩溃 | [### Host侧捕获异常打印汇编堆栈信息](https://pypto.gitcode.com/trouble_shooting/machine.html#host) |
| AiCore Print 调试 | [### AiCore Print 使用方法](https://pypto.gitcode.com/trouble_shooting/machine.html#aicore-print) |
| 泳道图问题 | [### 泳道图相关问题指导](https://pypto.gitcode.com/trouble_shooting/machine.html#id27) |

---

## 三、修复速查表

| 错误信息 | 根因 | 修复 |
|---|---|---|
| AICore Error / `.cce` 文件路径 | Device 侧执行异常 | → `machine.md § AIC ERROR` |
| `Errcode: FFFFFF! launch aicpu failed: 107003` | NPU launch 失败 | → `machine.md`；检查 tile shapes 整除维度 + `torch.npu.set_device()` |
| 编译通过但结果全零/无错误信息 | 静默失败 | 拉取 slog：`ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1` |
| Workspace 内存异常偏大 / OOM | Workspace 分配过大 | → `machine.md § Workspace 内存异常偏大` |
| 精度问题（怀疑内存重叠） | 内存踩踏 | → `machine.md § 怀疑和MACHINE内存处理有关的精度问题` |
| 精度问题（怀疑依赖异常） | Stitch 依赖边丢失 | → `machine.md § 怀疑精度问题与运行时依赖异常有关` |
| Host 侧 segfault / core dump | 堆栈崩溃 | → `machine.md § Host侧捕获异常打印汇编堆栈信息` |
| `F70006` HANDSHAKE_TIMEOUT | 握手超时 | → `machine.md § F70006 HANDSHAKE_TIMEOUT` |
| 泳道图未生成 / 为空 | Profiling 配置问题 | → `machine.md § 泳道图相关问题指导` |
