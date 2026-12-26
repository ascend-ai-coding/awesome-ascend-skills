---
name: external-cannbot-ops-ascendc-runtime-debug
description: Ascend C 算子运行时错误调试技能。用于处理算子运行时问题：(1) aclnn 返回错误码（161xxx/361xxx/561xxx，包括环境配置、Tiling、Kernel
  查找等错误），(2) 需要解析 plog 日志定位问题，(3) 通算融合算子（通信+计算融合，如 MC2 系列）外部约束冲突（aclgraph capture
  / EE1016 / 107030）、容量/规格超限、量化校验与多卡卡死定界。触发关键词：运行时错误、错误码、Tiling错误、Kernel查找失败、环境变量、plog、融合算子、通算融合、MC2、AllGatherMatmul、AlltoAllMatmul、MatmulAllReduce、MatmulReduceScatter、MoeDistribute、mega_moe、capture、EE1016、107030、DFX。
original-name: ascendc-runtime-debug
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-26'
synced-commit: 7f23fb638ccc59b2342048389c5f72f69c6bc769
license: UNKNOWN
---

# Ascend C 算子运行时错误调试

系统化调试 Ascend C 算子运行时错误，包括错误码处理、环境检查。

## 快速诊断

```
运行时错误
    │
    ├─ 返回码非0？
    │   ├─ 161xxx → 参数错误 → 见高频错误速查
    │   ├─ 361xxx → Runtime错误 → 见 references/debug_workflow.md
    │   ├─ 507035 → 向量核异常 → 见 references/debug_workflow.md#507035-向量核异常
    │   └─ 561xxx → 内部错误 → 见高频错误速查 / references/debug_workflow.md
    │
    ├─ capture / 外部约束冲突（EE1016 / 107030、synchronous memory copy failed、capture mode 拒绝同步操作）？
    │   └─ 缺陷归属执行不允许操作的一方（不是最先报错的 Runtime）→ references/external_constraint_conflict.md
    │
    ├─ 融合算子多卡卡死 / AIC·AIV Error 且现场有 DFX dump（tiling_data_*/workspace_seg*）？
    │   └─ 先按 ascendc-crash-debug 的 references/fused-op-dfx-dump.md 用 StateDump 定界「通信等待 → HCCL vs 算子计算侧」
    │
    ├─ 超大 shape 静默精度失败 / EZ1008 tiling 失败 / 合法输入被拦截？
    │   └─ 容量/规格对账 → references/interception_and_capacity.md
    │
    ├─ 量化参数校验失败（Scale shape/dtype、GroupSize、Bias dtype、unsupported dtype、commQuantScale）？
    │   └─ 按量化参数校验矩阵逐项核对 → references/interception_and_capacity.md §5
    │
    └─ 复杂场景 / 返回码为 0 但行为异常？→ 开启日志调试
        ├─ plog 日志默认位于 $HOME/ascend/log/debug/plog/（plog-pid_*.log）
        ├─ 实时查看：设置 ASCEND_SLOG_PRINT_TO_STDOUT=1 将日志打屏
        ├─ 解析日志：python3 scripts/parse_plog.py [plog_file]
        ├─ 返回码非 0 时先调用 aclGetRecentErrMsg() 获取错误详情
        └─ 环境类问题借助 ascendc-env-check 技能检查
```

## 高频错误速查

| 错误码 | 类型 | 排查方向 | 详细方案 |
|-------|------|---------|---------|
| 507035 | 向量核异常 | 检查 UB 端地址 32B 对齐（含 VEC 指令操作数）/ GM→UB padParams 违规 / UB 溢出；**注意 UB→GM 方向 DataCopyPad 只有 3 个参数（无 padParams；读 UB 硬件补 dummy，写 GM 自动丢弃）**，必读 debug_workflow.md#507035-向量核异常 | [debug_workflow.md](references/debug_workflow.md#507035-向量核异常) |
| 161xxx | 参数错误 | 检查 dtype/shape/nullptr | [debug_workflow.md](references/debug_workflow.md#161xxx---参数错误) |
| 561002 | Tiling错误 | **561002 = `ACLNN_ERR_INNER_TILING_ERROR`（Tiling 处理异常）**；检查 TilingKey/TilingFunc（全分支设 TilingKey、除零/数组越界、shape 元素数超限、参数组合支持范围）；UT 通过→环境/Kernel，UT 失败→修 Host 侧 Tiling | [debug_workflow.md](references/debug_workflow.md#561002---tiling错误) |
| 561003 | Kernel未找到 | **按序排查**：TilingKey/SEL → 算子安装 → vendor_name → soc → 环境变量 → 多版本 vendor 冲突 | [debug_workflow.md](references/debug_workflow.md#561003---kernel查找失败) |
| 运行时行为异常但返回码 0 | 怀疑 Kernel 内部逻辑 | 开启 `ASCEND_SLOG_PRINT_TO_STDOUT=1` 打屏 + `scripts/parse_plog.py` 解析；核内逻辑需 kernel printf/dump；**环境类问题借助 `ascendc-env-check` 技能检查** | [debug_workflow.md](references/debug_workflow.md#调试工具速查) |
| EZ1008 | tiling 失败（容量/规格） | 取算子 tiling 日志行号做容量对账；勿据错误码归属组件 | [interception_and_capacity.md](references/interception_and_capacity.md) |
| 量化参数校验失败 | tiling 参数校验拒绝 | 按 §5 校验矩阵逐项核对 Scale shape/dtype、GroupSize、Bias、commQuantScale、Workspace | [interception_and_capacity.md](references/interception_and_capacity.md#5-量化参数校验矩阵唯一真源模式e) |
| 拦截报错（合法输入被拒） | 校验过严 | 规格对账三处交叉验证（proto/README/前代同族） | [interception_and_capacity.md](references/interception_and_capacity.md) |
| 超大 shape 静默失败 | 规格超限（capability boundary） | 输入规模→字节数 对照硬件规格上限 | [interception_and_capacity.md](references/interception_and_capacity.md) |
| EE1016 / 107030 | capture 模式约束冲突（同步操作被拒） | 缺陷归属执行不允许操作的一方（融合算子资源分配中同步 rtMemcpy），不是最先报错的 Runtime | [external_constraint_conflict.md](references/external_constraint_conflict.md) |
| E89999 / E69999 / EZ9999 | 算子侧内部错误码（OPS 通用码） | E89999=Vector Tiling 校验失败、E69999=Cube 内部错误、EZ9999=空指针；结合融合算子关键词二次确认 | [error_codes.md](references/error_codes.md) |

更多错误码见 [error_codes.md](references/error_codes.md)

## 未知错误码处理

遇到速查表中未列出的错误码时，见 [debug_workflow.md](references/debug_workflow.md#未知错误码处理兜底方案)

## 调试工具速查

| 工具 | 用途 | 使用 |
|-----|------|------|
| `aclGetRecentErrMsg()` | 获取错误详情 | 返回码非0时调用 |
| 环境检查 | ascendc-env-check skill | 见 skill:ascendc-env-check |
| `parse_plog.py` | 日志解析 | `python3 scripts/parse_plog.py [plog_file]` |
| `ASCEND_SLOG_PRINT_TO_STDOUT=1` | 日志打屏 | 实时查看日志 |

详细调试方法见 [debug_workflow.md](references/debug_workflow.md#调试工具速查)

## 详细资源

- **[debug_workflow.md](references/debug_workflow.md)**：详细调试流程（错误码处理、环境检查）
- **[kernel_binary_debug.md](references/kernel_binary_debug.md)**：Kernel 二进制构建调试（编译缓存、SEL匹配、多版本冲突、opParaSize）
- **[error_codes.md](references/error_codes.md)**：完整错误码表（基本状态码、内部异常状态码）
- **[interception_and_capacity.md](references/interception_and_capacity.md)**：拦截/容量/规格超限类定位方法，含量化参数校验矩阵（唯一真源，§5）与 Tiling 覆盖不足（§6）
- **[external_constraint_conflict.md](references/external_constraint_conflict.md)**：外部约束冲突（aclgraph capture / EE1016 / 107030）与根因归属原则（缺陷方 vs 检测层）
- **[ascendc-env-check skill](skill:ascendc-env-check)**：环境变量配置指南
