# FUNCTION 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
>
> **错误码版本说明**：function 类错误码在 2026 年 4 月调整过编号，每类减 1。本文使用当前编号；使用旧版本 PyPTO 时，日志中的错误码比文中大 1（例如 INVALID_VAL 旧为 `F21004`，现为 `F21003`）。

---

## 〇、关键字索引

| 关键字 | 章节 |
|---|---|
| `-> None` | INVALID_VAL |
| `Cannot convert symbols to int` | DYNAMIC_SHAPE_COMPUTE |
| `DYNAMIC_SHAPE_COMPUTE` / `0x21008U` | DYNAMIC_SHAPE_COMPUTE |
| `OP_DEPENDENCY_CYCLE` / `0x21009U` / `F21009` / `cycle detected` / `拓扑排序失败` | OP_DEPENDENCY_CYCLE |
| `DYNAMIC` / `dynamic shape` / `动态 shape` | DYNAMIC_SHAPE_COMPUTE |
| `F21003` / `INVALID_VAL` / `0x21003U` | INVALID_VAL |
| `from __future__ import annotations` / `string annotations` | INVALID_VAL (JIT 签名) |
| `INT32_MAX` / `INT32_MAX overflow` | DYNAMIC_SHAPE_COMPUTE |
| `Invalid value type` | INVALID_VAL |
| `Non-tensor parameter` / `must not be a torch.Tensor` | INVALID_VAL (JIT 签名) |
| `Not concrete value` | INVALID_VAL |
| `symbolic` / `symbolic index` / `符号索引` / `符号值` | DYNAMIC_SHAPE_COMPUTE |
| `Tensor is not iterable` / `shape unpack` | INVALID_VAL (JIT 签名) |
| `Their size actually are` / `offsets mismatch` / `pypto.view` / `view 维度不匹配` | INVALID_VAL |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `F2XXXX` - `F3XXXX` | **FUNCTION** | [`function.html`](https://pypto.gitcode.com/trouble_shooting/function.html) |

---

## 二、运行时症状 → 文档章节

| 症状 | 文档章节 |
|---|---|
| **INVALID_VAL (0x21003U)** — 无效的值 | [### INVALID_VAL (0x21003U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21003-invalid-val) |
| **INVALID_TYPE (0x21002U)** — 错误的类型 | [### INVALID_TYPE (0x21002U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21002-invalid-type) |
| **DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED (0x21008U)** | [### DYNAMIC_SHAPE_COMPUTE_UNSUPPORTED (0x21008U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21008-dynamic-shape-compute-unsupported) |
| **INVALID_OPERATION (0x21001U)** | [### INVALID_OPERATION (0x21001U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21001-invalid-operation) |
| **UNKNOWN (0x3FFFFU)** — 未知错误 | [### 未知错误码](https://pypto.gitcode.com/trouble_shooting/function.html#f3ffff-unknown) |
| **OUT_OF_RANGE (0x21005U)** | [### OUT_OF_RANGE (0x21005U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21005-out-of-range) |
| **OP_DEPENDENCY_CYCLE (0x21009U)** — 依赖环 / 拓扑排序失败 | [### OP_DEPENDENCY_CYCLE (0x21009U)](https://pypto.gitcode.com/trouble_shooting/function.html#f21009-op-dependency-cycle) |
| EINTERNAL / INVALID_PTR / IS_EXIST / NOT_EXIST / BAD_FD / INVALID_FILE | 均见 `function.md` 对应章节 |

---

## 三、修复速查表

| 错误信息 | 根因 | 修复 |
|---|---|---|
| `Cannot convert symbols to int` | 直接对 tensor 做 `tensor[symbolic_idx]` 索引 | 改用 `pypto.view(tensor, shape, [idx, ...])` |
| `ValueError: Invalid value type` | `pypto.loop` bounds 使用了符号表达式 | 将 loop bounds 作为**具体 int 参数**传入 JIT |
| `Errcode: F21003! tile shape not set` | 第一个 op 之前未调用 `set_vec_tile_shapes` | 在 `@jit` 函数体**最顶部**调用；→ `function.md § INVALID_VAL` |
| `Their size actually are X and Y` (F21003) | `pypto.view` 的 shape 和 offsets 维度数不一致 | 确保 `len(shape) == len(offsets)`，必要时用 1 补齐 |
| `F21009` / `cycle detected` / 拓扑排序失败 | 算子依赖图存在环 | → `function.md § OP_DEPENDENCY_CYCLE`；用 `computation_graph_analyzer.py --detect-op-cycle` 定位环路径 |
