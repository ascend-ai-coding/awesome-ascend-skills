---
name: external-cannbot-ops-tilelang-perf-optimization
description: Ascend950（A5）TileLang Standard 性能调优的分析入口。适用于需要定位算子性能瓶颈或制定 Standard 调优方案时。
original-name: tilelang-perf-optimization
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-05'
synced-commit: f16999bffa33160b623ab9fa7418b3624e5214ba
license: UNKNOWN
---

# TileLang 性能优化

## 平台路由

工作流已确定平台时使用调用方传入的 `Ascend910` 或 `Ascend950`，按下表选择入口，并复用调用方传入的完整硬件探测证据。独立调用且平台未知时，先按名称加载 `ascendc-env-check` Skill（仅使用其探测脚本），将该 Skill 的真实目录设为 `ASCENDC_ENV_CHECK_DIR`，运行 `python3 "$ASCENDC_ENV_CHECK_DIR/scripts/get_npu_arch.py" --json`；仅在退出码为 0 时将完整 JSON 作为 `evidence`，并使用其 `full_soc` 与 `npu_arch` 组合选择平台。Ascend910B1～B4（含 B2C、B4-1）/ Ascend910_93 系列且 NpuArch=2201 时选择 `Ascend910`；Ascend950PR / Ascend950DT 系列且 NpuArch=3510 时选择 `Ascend950`。不得从当前 Skill 目录拼接跨 Skill 相对路径，也不得用静态映射反推本机型号。脚本失败、Skill 缺失、证据冲突或平台不受支持时停止并报告。

| 平台 | 性能调优入口 |
|---|---|
| Ascend910 | `tilelang-op-orchestrator` 的 Ascend910 Flash 性能调优 |
| Ascend950 | [Standard 性能分析](Ascend950/instructions.md) |

## 执行

进入 Ascend950 正文前，按名称加载 `npu-arch` Skill 并传入 `Ascend950` 查询架构与硬件能力。正文中的技能引用、脚本和模板以 Ascend950 目录为准。
