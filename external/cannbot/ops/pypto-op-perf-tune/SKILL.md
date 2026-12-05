---
name: external-cannbot-ops-pypto-op-perf-tune
description: PyPTO 算子性能分析和自动调优技能。用于对生成及新开发的算子进行性能分析及自动调优，包括算子用例执行及精度校验、性能数据采集及分析、分步骤性能调优和生成性能分析报告。当用户需要分析
  PyPTO 算子性能、进行性能调优、生成性能报告时使用此技能。触发词：算子性能调优、性能分析、自动调优、性能优化、泳道图分析。
original-name: pypto-op-perf-tune
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-05'
synced-commit: f16999bffa33160b623ab9fa7418b3624e5214ba
license: UNKNOWN
---

# PyPTO 算子性能分析和自动调优

## 概述

`pypto-op-develop` 负责编码和基本验证。已有可运行实现后，按下方启动方式开展调优。

1. 确认算子目录、代表用例和量化目标。检查 NPU、设备号、PTO-ISA、PyPTO 和 torch_npu，通过 S1a 后上板校验精度。
2. 采集基线和泳道数据，分析瓶颈，再按 FRONTEND、SWIMLANE、INCORE 分阶段实测和回归。每轮改动及其结果登记在 Todo。
3. 生成算子目录下的 `<op>_tuning_report.md`，汇总同用例优化前后的耗时、精度、采纳与回退的改动、目标达成情况。恢复调试选项。

## ⛔ 启动方式（必读）

先加载 [tune-orchestrator](tune-orchestrator/SKILL.md)。沿用已确认的目标、设备、轮次和阶段记录，由编排器判断下一步。若用户只需方案，按已确认的信息列出待执行的验证、分析及调优步骤和最终报告。算子目录或设备暂不可用时，把依赖它们的步骤留待执行，实测记录在上板后填写。

最终调优报告以[阶段交接摘要](tune-orchestrator/references/phase-handoff.md#摘要模板)为骨架，整合性能分析报告和步骤 5.1 的最终状态看板。

### 启动步骤

```
1. 加载编排器子技能（全程常驻，不卸载）：
   → 加载 tune-orchestrator/SKILL.md

2. 编排器接管流程控制后，按编排器的状态机逐步推进。
   编排器会在需要时指示你加载领域子技能：
   - S3_ANALYZE 阶段     → 加载 perf-analyzer/SKILL.md
   - PHASE_FRONTEND 阶段 → 加载 tune-frontend/SKILL.md
   - PHASE_SWIMLANE 阶段 → 加载 tune-swimlane/SKILL.md
   - PHASE_INCORE 阶段   → 加载 tune-incore/SKILL.md
```

### 编排器与领域子技能的关系

```
┌─────────────────────────────────────────────────┐
│    tune-orchestrator（常驻，全程不卸载）           │
│    状态机 + 门控检查 + Todo 强制 + 迭代轮次控制    │
│         │                    │                │
│    ┌────▼────┐   摘要   ┌────▼─────┐          │
│    │tune-    │          │tune-      │          │
│    │frontend │ ──►      │swimlane   │ ──►      │
│    │(按需加载) │  交接    │(按需加载)  │          │
│    └─────────┘          └───────────┘          │
│                              │                  │
│                         ┌────▼────┐            │
│                         │tune-    │            │
│                         │incore   │            │
│                         │(按需加载) │            │
│                         └─────────┘            │
└─────────────────────────────────────────────────┘
```

### 状态映射：编排器状态 ↔ 主技能步骤

**第一级：主流程状态 ↔ 主技能步骤**

| 编排器状态 | 对应主技能步骤 | 具体内容 | 编排器完成条件 |
|-----------|--------------|---------|--------------|
| INIT | 步骤 0：确定调优目标 | 询问用户目标、计算目标值、设置终止条件 | 用户确认目标性能值 |
| S1_SETUP | 步骤 1：环境检查 + 精度校验 | 检查环境（S1a），环境通过后执行精度校验（S1b） | 环境检查清单全部 ✅ + 精度通过 |
| S2_COLLECT | 步骤 2：性能数据采集 | 零轮实测指定用例的基线。正轮次按 2.1–2.3 采集泳道数据 | 零轮有原始计时记录，正轮次有泳道数据 |
| S3_ANALYZE | 步骤 3：性能数据分析 | 加载 perf-analyzer、生成报告、建立基准（3.1-3.3） | 性能报告文件存在 |
| S4_TUNE | 步骤 4：分步骤调优 | 见下方第二级映射 | 3个PHASE全部完成 |
| S5_REPORT | 步骤 5：生成报告 | 输出最终看板、填充报告、保存（5.1） | 报告已保存 + debug_options已还原 |

**第二级：S4_TUNE 子阶段 ↔ 步骤 4 各子步骤**

| 编排器 PHASE | 对应步骤 4 子步骤 | 加载的子技能 | 优化内容 | 退出条件 |
|-------------|----------------|------------|---------|---------|
| PHASE_FRONTEND | 步骤 4.0 第1步 + 步骤 4.1 开箱部分 + 编排器 ITER 迭代循环 | tune-frontend | 代码写法、TileShape、BLOCK_SIZE、基础 runtime_options | 达标 或 连续5轮无提升 |
| PHASE_SWIMLANE | 步骤 4.0 第2步 + 步骤 4.1 决策树 + 编排器 ITER 迭代循环 | tune-swimlane | 核使用率分析、负载均衡、合图、Stitch、调度策略、TileShape 深度调优 | 达标 或 连续8轮无提升 |
| PHASE_INCORE | 步骤 4.0 第3步 + 步骤 4.1 决策树 + 编排器 ITER 迭代循环 | tune-incore | 指令级优化、核内流水、特殊Shape | 达标 或 达到理论上限 |

**第三级：迭代轮次子状态 ↔ 编排器 ITER 迭代循环中的各环节**

| 编排器迭代子状态 | 具体操作 | 对应主技能 |
|----------------|---------|---------|
| ITER_START | 根据子技能指南或决策树（步骤 4.1）选择一个优化点 | 步骤 4.1 |
| ITER_MODIFY | 每轮只改一个参数并保留可回退的版本，按[单变量迭代与精度回归](#单变量迭代与精度回归)填写本轮记录 | 步骤 4.0 |
| ITER_VERIFY | 在指定 NPU 验证代表用例的精度，将结果记入 Todo | 步骤 1.2、[单变量迭代与精度回归](#单变量迭代与精度回归) |
| ITER_MEASURE | 采集性能数据，对比基准性能，计算提升百分比 | 步骤 2-3 |
| ITER_RECORD | 更新 Todo 性能记录表 | 编排器 Todo |
| ITER_JUDGE | 判断是否达标 / 连续无提升次数是否达阈值 | 编排器退出条件 |
| ITER_ROLLBACK | 回退代码修改，按编排器的异常处理记录 | 编排器异常处理 |

**阶段交接 ↔ 编排器 PHASE_SUMMARY**

| 编排器强制动作 | 对应编排器章节 | 说明 |
|-------------|-------------|------|
| PHASE 退出时生成摘要 | [阶段交接摘要模板](tune-orchestrator/references/phase-handoff.md#摘要模板) | 按 7 节模板生成完整摘要 |
| 校验摘要并交接 | [阶段交接要求](tune-orchestrator/references/phase-handoff.md) | 核对实测、目标和剩余轮次后决定下一阶段 |

### 禁止事项

- ❌ 禁止不加载编排器直接开始调优
- ❌ 禁止在编排器未指示时自行加载领域子技能
- ❌ 禁止跳过编排器的自检流程
- ❌ 禁止跳过环境检查（S1_SETUP S1a）直接进入精度校验
- ❌ 禁止卸载编排器后继续调优
- ❌ 禁止复用旧性能数据进入 SWIMLANE/INCORE（每次进入须重新采集）
- ❌ 禁止跳过 S-20 检查（max_workspace_kb）进入调优
- ❌ 禁止 INCORE 收敛后跳过算法级优化直接生成报告（当性能未达标时须先尝试 A-D/A-G）

---

## 核心原则

**⚠️⚠️⚠️ 非常重要：所有的调优验证必须上板执行，拒绝理论猜测，凭空捏造！！！**

### 1. 性能调优前提（最高优先级）
**⚠️ 非常重要：性能调优必须建立在精度正确的基础上！**

**⛔ 禁止：没有精度验证通过的记录，绝对禁止进入任何调优步骤！**

**核心要求**：
1. ✅ **精度必须通过**：首先确保算子精度校验通过，才能进行性能调优
2. ✅ **每次验证精度**：每次调优修改后，必须重新验证精度（不要怕麻烦！）
3. ❌ **精度失败不修复**：
   - 首轮精度失败时暂停调优，用 `pypto-precision-compare` 对照基准，或用 `pypto-precision-debug` 定位差异。设备由工作流指定时在原卡复核，独立运行且设备允许调整时可以换卡重试。多次失败请用户核对实现和验证环境。
   - 调优修改导致失败：可以进行简单分析后，如果不能解决，则回退修改，记录失败原因，尝试其他优化方案
   - ⚠️ 精度问题是算子实现问题，不是调优能解决的，可以尝试，但不强制解决

### 2. 主动学习原则

**⚠️ 重要：拒绝盲目调优，主动查询，主动学习**

**配置与结构的分工：配置项求稳，代码结构求优。** 配置项（tile 数值、pass/runtime options、调度参数）逐项实测、退化即回退，不堆叠未验证的配置组合；结构级优化（数据布局、等价改写、高效算子替换）按设计层确定的方向执行，其收益优先级高于配置微调。

#### 受约束搜索

对 TileShape、unroll、stitch 等配置搜索，先查官方接口及硬件文档，从形状和布局相近的 production kernel 提取先验，按容量、对齐与用例范围筛选合法值。[配置项与约束](shared/optimization_catalog.md)

1. 依据问题规模和剩余预算筛选初始候选。已有合法的分档或变体阶梯时，从其中选择。候选较多时，优先比较最有依据的取值。
2. 每次只改一个参数，按 ITER_VERIFY 上板回归精度后再测时。编译失败、OOM、超时或精度失败的候选淘汰。需要细化时，在已验证且符合采纳条件的配置附近继续比较。
3. 达到性能目标、预算耗尽、候选耗尽或本阶段的连续无提升阈值时结束搜索。恢复本次已验证的最佳配置并登记结果。

**资料库**

1. [高性能编程实践](https://gitcode.com/cann/pypto-gym/tree/master/ops/pypto_tensor) -- pypto-gym 仓中的高性能编程案例集，可以参考其中的高性能写法进行优化；亦可先用 `pypto-docs-search` 的样例索引检索相近实现
2. [API 接口文档](https://raw.gitcode.com/cann/pypto/raw/master/docs/zh/api) -- 介绍了整个 pypto 仓库的所有接口及调优参数使用说明
3. [NPU 内存体系参考](shared/npu-memory-arch.md) -- AI Core Buffer 层级（L1/L0A/L0B/L0C/UB 容量）、L2/Memory 带宽。TileShape 设置、UB 容量规划、泳道搬运分析时查阅；表内为族系典型值

### 3. 阶段交接

每个阶段结束时生成 PHASE_SUMMARY，记录已采纳或回退的改动、用例实测值和目标达成情况。编排器按[阶段交接要求](tune-orchestrator/references/phase-handoff.md)校验摘要，登记下一阶段或进入报告。

---

## 步骤 0：确定性能调优目标

**⚠️ 重要：必须明确性能目标，否则无法判断何时停止调优！**

### 0.1 询问用户性能目标

**必须询问用户**：
```
请明确性能调优目标：
- 需要提升几倍性能？（例如：提升 5 倍）
- 或者需要达到多少执行时间？（例如：≤5000 us）
```

**如果用户未说明**，请主动询问，不要猜测！

### 0.2 计算具体目标值

根据用户输入计算具体目标：
```python
# 示例：用户要求提升 5 倍
原始执行时间 = 27469.66 us
目标执行时间 = 原始执行时间 / 5 = 5493.93 us

# 示例：用户要求执行时间≤5000 us
目标执行时间 = 5000 us
```

### 0.3 设置调优终止条件

**自动终止条件**：
1. ✅ 达到性能目标（AICore E2E Time ≤ 目标值）
2. ✅ 核心利用率 > 80% 且 气泡率 < 10%
3. ✅ 达到调优时间限制（默认 12 小时）

**手动终止条件**：
1. 用户明确要求停止（编排器 ITER_JUDGE 中检查）

---

## 步骤 1：环境检查 + 精度校验

### 1.0 环境检查（调优前置门控）

> ⚠️ **此步骤由编排器 S1_SETUP 的 S1a 子阶段驱动，开始调优前强制执行，不可跳过。**

**操作流程**：

1. 逐项检查以下清单：

```
调优环境检查清单（⛔ 全部 ✅ 才能进入精度校验）：
□ NPU 环境可用：npu-smi info 正常，torch_npu.npu.device_count() > 0
  - 使用 torch_npu.npu.device_count() 确认卡数（npu-smi info 可能截断）
□ TILE_FWK_DEVICE_ID 已设置为空闲 chip id
□ PTO-ISA 兼容性通过：
  - 检测命令：grep -rq "DivAlgorithm" "${PTO_TILE_LIB_CODE_PATH}/include/pto/"
□ PyPTO 可用：python3 -c "import pypto" 无报错
□ torch_npu 可用：python3 -c "import torch_npu; assert torch.npu.is_available()"
□ 算子文件存在且语法正确：python3 -c "import py_compile; py_compile.compile('<op_file>', doraise=True)"
```

**不通过时的处理**：

**⛔ 调优环节不做环境修复**（含编译安装）。任一项不通过即停止调优，上报失败项与环境状态（检测命令输出、PTO-ISA 来源、可用卡数），由用户确认处理。环境恢复后重新执行本清单，全部 ✅ 放行精度校验。

---

### 1.1 执行算子用例

```bash
python3 custom/operator_name/operator.py --run-mode npu
```

### 1.2 精度校验（⛔ 强制检查点)

**⛔ 禁止：必须完成本步骤并通过后，才能进入步骤2！**

**执行精度校验**：
```bash
python3 custom/operator_name/operator.py --run-mode npu
```
**⛔ 强制检查流程（每次调优修改后必须执行）**：
1. ✅ 必须运行测试用例
2. ✅ 命令必须正常退出（无 timeout、无 segfault）
3. ✅ 输出中必须包含 "passed" 或 "success"，不包含 "failed"/"error"/"timeout"
4. ✅ 必须记录精度验证结果（包含验证时间和命令）
5. ❌ 禁止：假设精度通过、跳过验证、使用之前的验证结果

**⛔ 强制记录验证结果（必须填写）**：
```markdown
### 精度验证记录
- 验证时间: YYYY-MM-DD HH:MM:SS
- 验证命令: python3 xxx.py --run-mode npu
- 验证结果: ✅ 通过 / ❌ 失败
- 关键输出: [粘贴 "test passed" 或报错信息]
```

**✅ 通过：继续执行步骤 2（性能数据采集）**

正轮次继续启用性能数据采集（修改 debug_options）

**❌ 失败：用户确认处理**


**失败处理流程**：

1. **首次失败**：
   - ⚠️ **不进行修复**，需要用户自行确认
   - 可以尝试换卡运行（更换 TILE_FWK_DEVICE_ID）
   - 检查环境配置是否正确

2. **换卡尝试**：
   ```bash
    # 查看可用 NPU 卡
   npu-smi info

   # 尝试其他卡
   export TILE_FWK_DEVICE_ID=1  # 或其他可用卡号
   python3 custom/operator_name/operator.py --run-mode npu
   ```

3. **多次失败或超时**：
   - 如果尝试多次（建议 3 次）仍然失败
   - 或运行超时（建议 5 分钟）
   - **停止调优**，让用户确认是否继续

**⚠️ 重要提示**：
- 精度问题是算子实现的问题，不是性能调优能解决的
- 性能调优建立在精度正确的基础上
- 如果精度无法通过，应该先修复算子实现

---

## 步骤 2：性能数据采集

零轮保留生产配置，记录指定用例、设备及原始计时输出，交给 S3 生成基线分析。正轮次按以下步骤采集调优所需的详细数据。

### 2.1 启用性能数据采集

在算子实现文件中，修改 `@pypto.frontend.jit` 装饰器，添加 `debug_options` 参数：

```python
@pypto.frontend.jit(
    debug_options={"runtime_debug_mode": 1}  # 启用性能数据采集
)
def kernel_function(...):
    # 算子实现
    pass
```

**`debug_options` 参数说明**：

| 参数 | 作用 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `runtime_debug_mode` | 启用运行时调试模式，生成泳道图、气泡分析等性能数据文件 | 不设置（不生成性能数据） | `1`（启用） |

**⚠️ 关键性能指标：AICore End-to-End Time**：启用 `runtime_debug_mode` 后，运行输出中包含 `-------- AICORE Prof Summary --------` 段，其中 **AICore End-to-End Time** 是核上 compute 时间（所有 AIC/AIV 核执行 span 的最大值），**这是性能调优的核心指标**。端到端 wall time 或 torch.npu.Event 测量的 device time 包含 host 下发开销（如 AICPU gather task），不能反映核上真实计算效率。调优主要以 AICore E2E Time 对比优化效果。

**⚠️ S2 阶段强制检查项：max_workspace_kb 推荐（对应 S-20）**：
首次运行算子时，检查 stdout 中是否包含 `Recommended: set max_workspace_kb near XXX KB` 提示。若有，必须提取推荐值并设置到 `runtime_options`，同时设置 `host_options={"compile_monitor_enable": 0}`。未设置 max_workspace_kb 可能导致编译器无法激活 memory-driven mode，影响后续所有调优效果。

**影响范围**：
- 会增加编译时间
- 会增加输出文件大小（泳道图 JSON 可能有数十 MB）
- 不影响算子计算精度

**使用示例**：
```python
# 调优前：添加 debug_options
@pypto.frontend.jit(
    debug_options={"runtime_debug_mode": 1}
)

# 调优结束后：移除 debug_options（还原为原始状态）
@pypto.frontend.jit(
    # debug_options 已移除
)
```

**⚠️ 重要提示**：性能调优任务结束时（S5_REPORT 阶段），必须将 `debug_options` 移除或置为空字典，避免影响正常使用性能。

**⚠️ 基准性能差异说明**：调优全程的性能数据在 `debug_options={"runtime_debug_mode": 1}` 下采集，用于横向对比优化效果。调优结束后移除 debug_options，还原为生产配置即可。

### 2.2 重新运行

如果只修改了算子 impl 代码，直接运行即可：
```bash
python3 custom/operator_name/operator.py --run-mode npu
```

### 2.3 性能数据文件位置

**⚠️ 关键：output 目录的位置取决于执行算子命令时的工作目录（即 `python3 xxx.py --run-mode npu` 时所在的目录）。**

输出目录格式为 `<执行命令时的工作目录>/output/output_<时间戳>/`，典型场景：

| 执行场景 | 执行命令 | output 目录位置 |
|---------|---------|----------------|
| 在算子目录下执行 | `cd custom/op && python3 op.py --run-mode npu` | `custom/op/output/output_*/` |
| 在项目根目录执行 | `python3 custom/op/op.py --run-mode npu` | `./output/output_*/` |

**查找最新输出目录**（需在正确的工作目录下执行）：
```bash
ls -lt output/ | head -n 2
```

输出目录下包含以下文件：
- `merged_swimlane.json` - 泳道图数据文件
- `machine_runtime_operator_trace.json` - 性能追踪文件
- `bubble_analysis.log` - 气泡分析报告

---

## 步骤 3：性能数据分析

**⚠️ 重要：这个过程中的优化建议用于后续分步骤性能分析及调优时使用，不要在这里立即开始优化！**

### 3.1 分析性能

使用 `perf-analyzer` 子技能，分析性能数据，生成性能报告和优化建议。
```bash
# 加载性能分析技能
Read perf-analyzer/SKILL.md
```

### 3.2 查看性能报告

性能报告保存在 `output/output_时间戳/performance_analysis_report.md`。

### 3.3 建立性能基准

**必须记录基准性能**：
```markdown
## 基准性能（未优化）
- AICore End-to-End Time: XXX us  ⚠️ 核心指标，调优优化目标
- 端到端执行时间(wall time): XXX us  （含 host 下发开销，仅供参考，不作判据）
- 核心利用率: XX%
- 气泡率: XX%
- 负载均衡度: XX%
```

**⚠️ 性能指标说明**：
- **AICore End-to-End Time**（核上 compute）：从 `AICORE Prof Summary` 输出获取，是调优的核心优化目标。反映核上真实计算效率，不受 host 下发开销影响。
- **端到端执行时间**（wall time）：包含 host 下发开销（AICPU task 调度、gather 等），可能远大于 AICore E2E Time。**禁止仅看 wall time 判断优化效果**——如果优化会降低 wall time 但增加 AICore E2E Time（核上等待增加），属于错误优化方向。
- **判断优化是否有效**：以 AICore E2E Time 下降为准。若 AICore E2E Time 上升但 wall time 下降，说明优化将开销从 host 转移到了核上，核上计算反而变慢，应回退。

> **⛔ 术语统一声明**：本 skill 全文中「执行时间」「算子实际执行时间」「AICore E2E Time」未特别注明者，均指同一指标——核上 compute 时间（各核 Core Total Work Time 的最大值，从 `AICORE Prof Summary` 或 perf-analyzer 报告获取）。**禁止用 wall time / 端到端执行时间作为调优判据**（wall time 含 host 下发开销，仅作参考）。

---

## 步骤 4：分步骤性能分析及调优

**⚠️ 重要：必须按顺序加载子技能获取详细调优指南！**

### 4.0 调优流程总览

**固定执行顺序**：

```
第1步：开箱性能调优
├─ 加载 tune-frontend 子技能
├─ 根据性能基准优化代码写法、TileShape、BLOCK_SIZE
├─ ⚠️ 不需要查看性能报告的详细分析，只需对比 AICore E2E Time 基准
├─ 建立性能基准
└─ 📋 编排器核验 PHASE_SUMMARY，按实测结果交接

第2步：深度性能调优
├─ 基于上一阶段交接摘要启动
├─ 加载 tune-swimlane 子技能
├─ 查看性能报告，分析泳道图
├─ 优化方向：核使用率分析(S-1~S-3)、Stitch调优(S-9)、合图调优(S-4~S-8)、
│   A5 Mix合图(S-14)、Mix双scope策略(S-21)、TileShape深度调优(S-11~S-13)、
│   ooo_sched_mode(S-15)、VF融合增强(S-16~S-18)、ready_on_host_tensors(S-19)、
│   max_workspace_kb(S-20)、调度策略(S-10)
├─ 基于性能报告指导优化方向
└─ 📋 编排器核验 PHASE_SUMMARY，按实测结果交接

⚠️ 回环说明：INCORE 阶段执行 I-10/I-11 或算法级 A-D1~A-D3 修复 CV 通路 DDR 断点后，
有剩余预算时，在下一轮 SWIMLANE 重试 S-14 Mix合图。这种"合图未完成→进入 INCORE 修复→回退
SWIMLANE 重试"的回环是预期行为，不是异常——外循环机制天然支持此场景。

第3步：核内性能调优
├─ 基于上一阶段交接摘要启动
├─ 加载 tune-incore 子技能
├─ 查看性能报告，分析核内瓶颈
├─ 指令级优化、核内流水优化
└─ 特殊 Shape 处理

第4步（可选）：算法级优化（在 INCORE 阶段内执行）
├─ INCORE 配置级调优收敛后仍未达标时触发（非独立 PHASE，嵌入 INCORE 内部）
├─ 不加载新子技能，按步骤 4.3 的检查清单逐项排查
├─ 每次只改一个算法点，改后按步骤 1.2 验证精度 + 重新测性能
├─ A-D1~A-D3 修复 CV 断点后有剩余预算时，在下一轮 SWIMLANE 重试 S-14（预期回环行为）
└─ 精度回归立即回退；无收益记录后尝试下一项
```

每个阶段结束时，用 [PHASE_SUMMARY](tune-orchestrator/references/phase-handoff.md) 校验本阶段实测结果，决定下一阶段。

**⚠️ 重要说明**：
- **开箱性能调优**：不需要查看性能报告**的详细分析**，但需对比 AICore E2E Time 基准（从运行 stdout 的 `AICORE Prof Summary` 段获取，或从 perf-analyzer 报告的"算子实际执行时间"获取）
- **深度性能调优**：需要查看性能报告，分析泳道图和性能瓶颈
- **核内性能调优**：需要查看性能报告，分析核内指令和流水线

进入和退出条件由编排器的「退出条件详细定义」章节统一管理。

### 4.1 性能问题诊断

**⚠️ 重要：开箱性能调优不需要查看性能报告！**

**开箱性能调优**：直接根据 AICore E2E Time 基准进行优化，不需要分析详细性能报告

**深度/核内性能调优**：根据性能分析报告，使用决策树选择优化方向。编号对应 [shared/optimization_catalog.md](shared/optimization_catalog.md)「二、按症状索引」。

**⚠️ 性能瓶颈定位（决策树前置，必做）**：选择优化方向前，先区分瓶颈来源——核上 compute 还是 host 下发开销：

```
对比 AICore E2E Time 与 端到端 wall time：
  ├─ AICore E2E Time ≈ wall time → 瓶颈在核上 compute
  │   → 按下方症状 A/B/C/D 决策树选择优化方向
  │   → 核心目标：降低 AICore E2E Time
  │
  └─ AICore E2E Time << wall time → 瓶颈在 host 下发开销（AICPU task 调度/gather 等）
      → 重点优化：减少 task 数量（增大 unroll/loop tile）、减少 gather 操作
      → ⚠️ 注意：减少 task 数量可能增加 AICore E2E Time（核上等待增加），须以 AICore E2E Time 不恶化为前提
      → 若 host 开销来自 paged KV cache gather，参考 I-7（Gather/Scatter 搬运方向优化）
```

```
症状A：气泡率 > 10%（对应目录症状A）
  ├─ ⭐⭐⭐ F-2 循环体计算量 → 增大切块或unroll
  ├─ ⭐⭐⭐ F-3 循环次数优化 → 增大tile size或切块
  ├─ ⭐⭐⭐ F-8 内层unroll → unroll_list=[64,16,4]
  ├─ ⭐⭐⭐ S-20 max_workspace_kb → 从NPU输出提取推荐值并设置
  ├─ ⭐⭐   F-6 合并独立loop → 合并无数据依赖的独立loop
  ├─ ⭐⭐⭐ F-21 操作链依赖深度外提 → 部分依赖操作链按依赖深度外提，详见 references/loop-hoisting.md
  ├─ ⭐⭐   S-9 Stitch调优 → stitch_function_max_num: 128
  ├─ ⭐⭐⭐ S-4/S-5 普通合图 → sg_set_scope 或 nbuffer
  ├─ ⭐⭐⭐ S-14 A5 Mix合图 → pypto.experimental.auto_mix_partition(1)（自动）和 sg_set_scope（手动）是同一功能的两种开关方式，优先尝试自动，⛔编译超时禁止放弃Mix合图（缩小scope/TileShape后重试，自动超时→切手动），⛔退化禁止直接回退到非Mix优化（走诊断决策树），当前方式充分调优后未达到预期目标性能或需要最优性能时再切换另一种（仅A5 npuarch=='DAV_3510'，⚠️ UB并发须<248KB，须追踪CV间数据流向验证所有CV间数据走CV通路）
  ├─ ⭐⭐⭐ S-21 Mix多scope策略 → Mix scope放出的V段用独立sg_set_scope做普通合图；多段无数据依赖的CV段分独立Mix scope
  ├─ ⭐⭐⭐ 主SKILL.md §4.3 A-D1~A-D3 → S-14失败后算法级减少DDR往返（合并gather/view复用/消除中间assemble）
  └─ ⭐     S-10 调度策略 → device_sched_mode调整

症状B：核心利用率 < 50%（对应目录症状B）
  ├─ ⭐⭐⭐ F-1 任务粒度检查 → 增大Matmul M/N轴
  ├─ ⭐⭐⭐ F-19 内层批量化 → matmul M轴批量化（Mode A：循环维度批量进M，自含unroll）/tile扩展+操作外提（Mode B：共享输入广播批量外提）——必做，渐进变换每步精度门控
  ├─ ⭐⭐⭐ F-9 Cube TileShape → 使用推荐配置
  ├─ ⭐⭐⭐ F-16 多Matmul差异化Cube TileShape → C1/C2按M/N/K独立配置
  ├─ ⭐⭐⭐ F-17 V段内多shape分段vec tile → shape变化时重设vec tile
  ├─ ⭐⭐⭐ S-1 核使用率分析 → analyze_core_usage.py
  ├─ ⭐⭐⭐ S-2 核填充 → 减小L0/L1增加任务数
  ├─ ⭐⭐⭐ S-20 max_workspace_kb → 从NPU输出提取推荐值并设置
  ├─ ⭐⭐   F-4 Reshape全局优化 → reshape(inplace=True)外提+合轴
  ├─ ⭐⭐   F-7 外层动态轴切块 → 切块增加任务数
  ├─ ⭐⭐   F-10 Vector TileShape → 设置vec_tile_shapes
  ├─ ⭐⭐   F-20 邻居感知TileShape → matmul后reduce增大n/并发matmul匹配核数/vec跟随cube/view/assemble/reshape整shape显式设置
  ├─ ⭐⭐   S-12 Vector TileShape深度调优 → 对齐上下游TileShape/泳道图驱动
  ├─ ⭐⭐⭐ 主SKILL.md §4.3 A-D1~A-D3 → 核利用率因DDR等待偏低时算法级减少DDR往返
  ├─ ⭐     S-10 调度策略 → device_sched_mode
  ├─ ⭐⭐   S-6/S-7 Cube合图 → L1Reuse或CubeNBuffer（核满后启用）
  └─ ⭐⭐⭐ S-14 A5 Mix合图 → pypto.experimental.auto_mix_partition(1)（自动）和 sg_set_scope（手动）是同一功能的两种开关方式，优先尝试自动，⛔编译超时禁止放弃Mix合图（缩小scope/TileShape后重试，自动超时→切手动），⛔退化禁止直接回退到非Mix优化（走诊断决策树），当前方式充分调优后仍无收益再切换另一种（仅A5 npuarch=='DAV_3510'，⚠️ UB并发须<248KB，须追踪CV间数据流向验证所有CV间数据走CV通路）

症状C：负载不均衡（AicoreTime差异 > 20%）（对应目录症状C）
  ├─ ⭐⭐⭐ S-3 负载均衡分析 → 按total(us)排序→调整瓶颈
  ├─ ⭐⭐   S-11 Cube TileShape深度调优 → 减小瓶颈子图L0/L1
  ├─ ⭐⭐   S-12 Vector TileShape深度调优 → 调整Vector TileShape均衡负载
  ├─ ⭐⭐   S-13 Matmul分核布局优化 → 优化分核布局提升L2命中率
  ├─ ⭐⭐⭐ S-4 手动合图 → sg_set_scope合并子图

症状D：单task耗时过长（对应目录症状D）
  ├─ ⭐⭐⭐ I-1 小Shape矩阵乘 → Vector预处理reshape
  ├─ ⭐⭐⭐ I-10 合并gather减少搬运次数 → 拼接source一次gather取多列段
  ├─ ⭐⭐⭐ I-11 view复用消除重复搬运 → view(已有tensor)替代独立gather
  ├─ ⭐⭐   I-2 L2 Cache策略 → NONE_CACHEABLE（融合算子批量设置权重）
  ├─ ⭐⭐   I-3 冗余计算消依赖 → 复制数据使分支独立
  ├─ ⭐⭐   I-4 尾轴长度优化 → concat/transpose增大尾轴
  ├─ ⭐⭐   I-9 valid_shape尾块零填充避免 → valid_shape标记有效数据范围
  ├─ ⭐⭐   I-6 操作数连续性检查 → reshape/transpose修复非连续输入
  ├─ ⭐⭐   I-7 Gather/Scatter搬运方向优化 → HBM→L1用cube_tile, L1→HBM用assemble
  ├─ ⭐⭐   I-8 submit_before_loop计算与搬运重叠 → submit_before_loop=True
  └─ ⭐     I-5 TileOperation实现检查 → 与Ascend C对比（兜底）
```

### 4.2 阶段摘要数据模板

编排器在 PHASE_SUMMARY 生成并核验[阶段交接摘要](tune-orchestrator/references/phase-handoff.md#摘要模板)，再按[阶段交接流程](tune-orchestrator/references/phase-handoff.md#阶段交接流程)决定下一步。

### 4.3 算法级优化（可选，配置级收敛后）

**进入条件**：步骤 4.0 第 1~3 步配置级调优已收敛，且性能仍未达标（步骤 0.3 的终止条件均未触发）。先收敛配置再改算法——配置未收敛时改算法，无法区分收益来自配置还是算法。

**⛔ 强制前置分析**：进入算法级优化前，必须先确认当前性能瓶颈是否为 **DDR 往返带宽瓶颈**。方法：
1. 查看 SWIMLANE 阶段的 perf 报告：AIC 等 AIV 产出时间 / AIV 等前驱时间是否占比高（>20% E2E）
2. 若是 DDR 瓶颈，优先执行下方「A-D1 ~ A-D3」（减少 DDR 往返的代码结构改造），这是配置调优无法解决的结构性问题
3. 若非 DDR 瓶颈（如纯 compute bound），执行下方「A-G1 ~ A-G7」

**检查清单**（系统性逐项检查，不要跳项）：

> **⚠️ 编号说明**：A-D1↔I-10（合并gather）、A-D2↔I-11（view复用）是同一优化的算法级与核内级两个视角编号。A-D3（消除中间assemble回GM）无对应的 I- 编号。在 INCORE 阶段已尝试 I-10/I-11 的，算法级 A-D1/A-D2 标记为"已尝试"即可，不重复执行。

#### A. 减少 DDR 往返（DDR 瓶颈时优先，⭐⭐⭐）

> **背景**：配置级调优（S-14 Mix合图等）只能在 CV 间数据已走 CV 通路的前提下消除搬运。若代码结构本身引入了多余的 DDR 往返（多次独立 gather、中间 assemble 回 GM），配置无法修复——必须改造代码结构。

- **[A-D1] gather 次数能否减少？** ⭐⭐⭐
  - **诊断方法**：`grep -nE "gather_in_ub|gather_in_l1"` 统计所有 gather 调用；检查是否有多个 gather 取同一 source tensor 的不同列段
  - **修改方式**：在算子入口将 source 拼接为 `[rows, col1+col2+...]`，一次 gather 取全部列段
  - **典型案例**：kn (512维) + kr (64维) 两次 gather → 拼接 key_2d=[kn,kr] (576维) 一次 gather
  - **对应 INCORE 优化点**：I-10（合并 gather 减少搬运次数）

- **[A-D2] 已 gather 的数据能否 view 复用？** ⭐⭐⭐
  - **诊断方法**：检查每次 gather 是否取了与已有数据重叠的内容；特别是 V2/C2 阶段是否独立 gather 了 V0 阶段已 gather 的数据的子段
  - **修改方式**：用 `pypto.view(已有tensor, [shape], [offset])` 切出所需数据，替代独立 gather
  - **典型案例**：vj 独立 gather kn 的部分段 → `view(kn, [s2_tile, dn])` 复用已 gather 的 kn
  - **对应 INCORE 优化点**：I-11（view 复用消除重复搬运）

- **[A-D3] CV 段内是否有中间 assemble 回 GM？** ⭐⭐
  - **诊断方法**：检查 Mix合图 scope 包裹范围内是否有显式 `pypto.assemble` 将中间结果写回 GM
  - **修改方式**：改为在 UB 内通过 `view`/`reshape` 传递，仅在 scope 结束后 assemble 最终结果
  - **典型案例**：C1 输出到 GM 再 gather 进 C2 → C1 结果在 UB 内 view 给 C2

#### B. 通用优化（⭐⭐）

- **[A-G1] 中间 tensor 数量能否减少？**
  - 检查是否有可合并的中间 tensor（如连续 cast 可合并为一次）

- **[A-G2] cast 次数能否减少？**
  - 检查是否有冗余 cast（如 BF16→FP32→BF16 的往返转换）

- **[A-G3] reuse 能否增加？**
  - 检查是否有数据被多次搬运到 UB/L1，可用 view 复用替代

- **[A-G4] loop 顺序能否改进？**
  - 检查 loop 嵌套顺序是否将重计算放到了外层（应移到内层）

- **[A-G5] memory-bound 阶段能否简化？**
  - 检查 gather/assemble 阶段是否有更高效的替代方式：
    - `pypto.concat`（分配新内存+搬运）→ `pypto.assemble`（直接写入目标位置，零额外内存分配）
    - 多次独立 `gather_in_ub` 取同一 source 不同列段 → 合并为一次 `gather_in_ub`（对应 A-D1/I-10）
    - 独立 `gather_in_ub` 取的数据与已有 tensor 存在内容重叠 → `pypto.view` 复用替代（对应 A-D2/I-11）

- **[A-G6] view / reshape / assemble 次数能否减少？**
  - 检查是否有冗余的 view→reshape 链

- **[A-G7] CV 通路是否被代码结构打断？**（A5 平台 + Mix合图场景）
  - 若 S-14 Mix合图配置后性能无收益或退化，须按 [merge-optimization.md §4.7](tune-swimlane/references/merge-optimization.md) 的「Mix合图失败诊断子流程」定位 CV 通路断点
  - 断点可能是：独立 gather 打断 CV 通路（→ A-D1/A-D2 修复）、中间 assemble 回 GM（→ A-D3 修复）、UB 超限（架构限制，无法修复）

**执行规则**：
1. 每次只改一个算法点，验证后再改下一个。禁止一次叠加多个算法改动。
2. 每次修改后按步骤 1.2 的强制检查流程验证精度，并按步骤 2~3 重新采集和对比性能。
3. 精度回归或性能回退：立即回退修改，将失败尝试记入调优记录（避免重试），再尝试下一项。
4. 算法级改动追加到已生成的调优报告（`{op_name}_tuning_report.md`）的「已采纳优化」/「已失败优化」表，阶段名填「算法」，并同步更新性能对比数据。
5. ⛔ A-D1~A-D3（减少 DDR 往返）改造后，须重新评估 S-14 Mix合图——代码结构改变后，原先不生效的 Mix合图可能变为生效（CV 通路断点已被修复）。

---

## 步骤 5：生成性能调优报告

### 5.1 报告模板

**⚠️ 重要：调优结束后，必须生成调优报告！**

**S5_REPORT TODO 管理**（编排器 S5_REPORT 状态强制执行）：

1. 更新 Todo 状态机进度：标记已完成的阶段，为跳过的阶段记录原因
2. 输出最终状态看板（见下方「最终调优状态」模板）
3. Todo 中记录最终性能结果（基准→最终执行时间、累计提升百分比）和迭代统计（总轮次、成功率、最佳优化）
4. 确认 debug_options 已还原的记录写入 Todo

**操作步骤**：

1. **输出最终状态看板**：
```markdown
## 📊 最终调优状态

### 目标达成
- 目标: 提升 1 倍 (XX → XX us)
- 实际: 提升XX% (XX → XX us)
- 达成率: XX%
- 状态: ✅达标 / ❌未达标

### 优化总结
- 总轮次: X轮
- 成功率: X%
- 耗时: XX分钟
- 最佳优化: [优化项] (+XX%)

### 性能趋势
基准 → 最终: XX us → XX us
```

2. **生成最终调优报告（填充下方整合模板）**：

   最终调优报告整合三个数据来源：
   - **perf-analyzer 性能数据**：从步骤 3 生成的 `performance_analysis_report.md` 中提取核心利用率、气泡率、负载均衡度等指标
   - **阶段交接摘要**：从三个 PHASE_SUMMARY 中提取已采纳/已失败的优化记录
   - **最终状态看板**：步骤 1 输出的目标达成状态

   ````markdown

   # [算子名称] 性能调优报告

   ## 1. 调优概述

   - 算子名称: [名称]
   - 算子文件: [impl文件路径]
   - 调优目标: 提升 X 倍 / ≤X us
   - 实际达成: 提升 XX% (XX us → XX us)
   - 调优时长: XX 分钟
   - 调优总轮次: X 轮

   ## 2. 性能对比

   | 指标 | 原始性能 | 最终性能 | 提升 |
   |------|---------|----------|------|
   | 执行时间 (us) | XX | XX | XX% |
   | 核心利用率 | XX% | XX% | +XX% |
   | 气泡率 | XX% | XX% | -XX% |
   | 负载均衡度 | XX% | XX% | +XX% |

   **性能倍数**: X.XX 倍

   ### 性能评级（perf-analyzer）

   | 指标 | 最终值 | 评级 |
   |------|-------|------|
   | 核心利用率 | XX% | ⭐⭐⭐XX |
   | 气泡率 | XX% | ⭐⭐⭐XX |
   | 负载均衡度 | XX% | ⭐⭐⭐XX |
   | 综合评级 | - | ⭐⭐⭐XX |

   ## 3. 目标达成

   - 目标: [原始目标描述]
   - 实际: [实际结果]
   - 达成率: XX%
   - 状态: ✅已达标 / ❌未达标

   ## 4. 已采纳优化（代码中已生效）

   | # | 阶段 | 优化项 | 修改内容 | 性能收益 | 代码位置 |
   |---|------|--------|---------|---------|---------|
   | 1 | 开箱 | [优化名称] | [具体修改] | +X% | [文件:行号] |
   | 2 | 深度 | [优化名称] | [具体修改] | +X% | [文件:行号] |
   | 3 | 核内 | [优化名称] | [具体修改] | +X% | [文件:行号] |
   | 4 | 算法 | [优化名称] | [具体修改] | +X% | [文件:行号] |

   ## 5. 已失败优化（避免重试）

   | # | 阶段 | 尝试项 | 失败原因 | 备注 |
   |---|------|--------|---------|------|
   | 1 | 开箱 | [优化名称] | [精度失败/OOM/性能回退] | [补充说明] |

   ## 6. 最佳配置（最终代码关键参数）

   ```python
   @pypto.frontend.jit(
       runtime_options={...},
       pass_options={...}
   )
   BLOCK_SIZE = [最终值]
   TileShape配置 = [最终值]
   ```

   ## 7. 调优记录

   | 轮次 | 阶段 | 编号 | 优化内容 | 执行时间(us) | 变化 | 最终状态 |
   |------|------|------|---------|-------------|------|---------|
   | 基准 | - | - | - | XX.XX | - | ✅ |
   | X-X | 开箱 | F-X | [优化内容] | XX.XX | -X% | ✅ |
   | X-X | 深度 | S-X | [优化内容] | XX.XX | +X% | ❌回退 |
   | ... | ... | ... | ... | ... | ... | ... |

   ## 8. 问题记录

   - [问题1描述]
   - [问题2描述]

   ## 9. 性能数据文件

   - 泳道图: {output_dir}/merged_swimlane.json
   - 气泡分析: {output_dir}/bubble_analysis.log
   - 性能追踪: {output_dir}/machine_runtime_operator_trace.json

   ---
   *报告生成时间: {timestamp}*

   ````

3. 保存调优报告到算子目录下（文件名：`{op_name}_tuning_report.md`）

4. **还原 debug_options**：将 `@pypto.frontend.jit` 中的 `debug_options` 移除或置为空，避免影响正常使用性能

## 常见错误

### 错误 1：跳过子技能直接调优

**错误表现**：
- 完成步骤3（性能数据分析）后，直接开始尝试优化
- 没有加载对应的子技能获取详细指南
- 凭经验或猜测进行调优

**正确做法**：
1. 根据性能分析报告判断调优方向（参考步骤 4.1 决策流程）
2. 读取对应子技能的 SKILL.md 文件
3. 按照子技能中的详细指南执行调优
4. 严格执行"修改一处 → 测试 → 验证"的迭代流程

### 单变量迭代与精度回归

TileShape、unroll、stitch 等参数各占一轮。若已一起改动，先恢复最近通过验证的版本，再选一项单独测试。这样才能用同一基准确定哪项带来收益。每轮都要交付一条可复核的 Todo 记录。向操作者说明单轮做法时，一并交接实机验证命令与时间、精度和性能的通过条件，以及失败时要恢复的版本。

| 本轮记录 | 采纳条件或处理 |
|----------|----------------|
| 改动项及该项的回退版本 | 只改一个参数，将其他配置、用例和设备固定 |
| 实机验证命令、时间、退出码、各用例的精度结果 | 在记录中写下运行时间和实际命令，例如在算子目录执行 `TILE_FWK_DEVICE_ID="$device_id" python3 "test_${op}.py"`。要求正常退出（退出码 0），输出有 `passed`、`success` 或该测试的精度通过标记，无 `failed`、`error`、`timeout` 失败记录 |
| 精度失败的处置 | 先做简单分析。无法解决就立即回退这一项，记下失败原因，跳过该候选的性能采集 |
| 性能基准、本次耗时、差值及采纳或回退结论 | 精度通过后采集同用例的 AICore E2E Time，与改动前基准比较并记录，再开始下一项 |

---

## 参考资料

### 子技能
- [tune-orchestrator](tune-orchestrator/SKILL.md) - ⛔ 流程编排控制器（最先加载，全程常驻）
- [perf-analyzer](perf-analyzer/SKILL.md) - 性能分析
- [tune-frontend](tune-frontend/SKILL.md) - 开箱性能调优
- [tune-swimlane](tune-swimlane/SKILL.md) - 深度性能调优
- [tune-incore](tune-incore/SKILL.md) - 核内性能调优

### 案例和文档
- [性能调优文档](https://raw.gitcode.com/cann/pypto/raw/master/docs/zh/tutorials/debug/performance.md)
- [Matmul 高性能编程](https://raw.gitcode.com/cann/pypto/raw/master/docs/zh/tutorials/debug/matmul_performance_guide.md)
- [性能优化案例](https://raw.gitcode.com/cann/pypto/raw/master/docs/zh/tutorials/debug/performance_case_quantindexerprolog.md)
- [性能调优报告模板](./perf-analyzer/templates/performance_report_template.md)
- 高性能编程实践（真实算子实现）：用 skill `pypto-docs-search` 搜索算子参考实现
- [API 接口文档](https://raw.gitcode.com/cann/pypto/raw/master/docs/zh/api/)
