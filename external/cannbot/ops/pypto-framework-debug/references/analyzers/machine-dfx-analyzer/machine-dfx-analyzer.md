# PyPTO MACHINE 组件深度定位

> 本skill是 machine 组件的深度定位入口。步骤 2 已查询过已知问题（精确命中即短路）（命中即短路），本skill处理部分命中/未命中场景：先用组件经验文件补全候选，再按问题查找表定位官方文档章节，最后用源码与日志交叉验证。

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `log_path` | 是 | 日志目录路径（故障信息目录） |
| `pypto_repo` | 是 | PyPTO 仓根目录 |
| `error_code` | 否 | 首报错错误码（如 `F70006`） |
| `symptom` | 否 | 报错打屏/plog 中的症状文本 |
| `experience_candidates` | 否 | 入口流程步骤 2 部分命中的候选条目，作为分析起点 |
| `output_dir` | 否 | 分析输出目录，默认 `<log_path>/machine_diagnosis` |

> 以上信息由入口流程步骤 4 提供，本文档不重复读取日志。

## 适用判定

| 条件 | 判定 |
|------|------|
| 错误码 `F7XXXX`-`F8FFFF` | 进入本skill |
| 症状含 `rtMalloc failed` / `workspace 过大` / `OOM` / `memory overlap` / `HANDSHAKE_TIMEOUT` / `泳道图` / `依赖异常` | 进入本skill |
| 症状为 `aicore error` / `.cce` 文件 / core dump | 先按下方分支处理，不直接深度定位 |

专项子skill：

| 症状 | 子skill | 说明 |
|------|---------|------|
| `workspace 过大` / `rtMalloc failed` / `NPU out of memory` / `Memory not enough` | [pypto-machine-workspace](../../procedures/pypto-machine-workspace/pypto-machine-workspace.md) | 逐层拆解 workspace 内存预算，定位超大组件/Tensor |
| `memory overlap` / 内存复用导致精度异常 | [pypto-memory-overlap-detector](../../procedures/pypto-memory-overlap-detector/pypto-memory-overlap-detector.md) | 检测 workspace 内存重叠与管理异常 |

分支处理：

| 症状 | 去向 |
|------|------|
| `aicore error` / `AIC ERROR` / `.cce` 文件 | 转 `aicore-dfx-analyzer`（依赖上板，无 NPU 环境时跳过并说明） |
| `Segmentation fault` / `Aborted` / host 侧堆栈 | 转 `host-stacktrace-dfx-analyzer` |
| 怀疑内存重叠/依赖异常的精度问题 | 保留本skill定位，必要时转 cannbot-skills 已有的 `pypto-precision-compare`、`pypto-precision-debug` 继续定位 |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 匹配组件经验"] --> H{"精确命中?"}
    H -->|是| S4["步骤4: 源码交叉验证"]
    H -->|否| S2["步骤2: 查问题查找表"]
    S2 --> S3["步骤3: 定位官方文档章节"]
    S3 --> S4
    S4 --> S5["步骤5: 输出结构化结论"]
```

### 步骤1: 匹配组件经验

调用 [pypto-op-knowledge](../../../../pypto-op-knowledge/SKILL.md)，查询其中 machine 分类的经验，按错误码 + 二级关键词匹配（如 `F7B007` + `set_device`）。精确命中时直接给出根因与修复方向，进入步骤4验证；部分命中时把候选条目带入步骤2。

### 步骤2-3: 查问题查找表

读取本目录下 `machine-troubleshooting.md`：

1. 命中「〇、关键字索引」→ 定位到对应章节
2. 命中「一、错误码路由」→ 确认归属 MACHINE 并记录官方文档 URL
3. 命中「三、修复速查表」→ 直接输出根因+修复方向，仍须步骤4验证

官方文档：[`machine.html`](https://pypto.gitcode.com/trouble_shooting/machine.html)

### 步骤4: 源码交叉验证

| 核查项 | 位置/方法 |
|--------|-----------|
| 机器码生成/编译阶段 | `<pypto_repo>/framework/src/machine/`（compile/host/device/runtime） |
| AICore 编译产物 | `<pypto_repo>/framework/src/machine/compile/` |
| Device 侧机器码 | `<pypto_repo>/framework/src/machine/device/` |
| 日志证据 | plog 中 `The extend info`、`rtMalloc`、`workspace`、`HANDSHAKE_TIMEOUT` 等关键行 |
| 内存重叠 | extra_info / 编译产物中的 workspace 偏移信息 |

证据不足时不得给出确定性根因，`confidence` 降为 `low` 并在 `evidence` 中标注缺失项。

### 步骤5: 输出结构化结论

```text
MACHINE_DIAGNOSIS: {"matched": true/false, "issue_type": "cann_bug/user_usage/unknown", "confidence": "high/medium/low", "root_cause_summary": "...", "evidence": "...", "doc_section": "machine.md#..."}
```

判定规则（与 入口流程步骤 5 一致）：

- 修复方向为改用户代码/环境/配置（如漏设 device、tile shapes 非法、workspace 配置过大）→ `matched=false` + `issue_type=user_usage`
- 修复方向为改 machine 侧编译器/运行时源码 → `matched=true` + `issue_type=cann_bug`
- 根因确认在其他组件 → `matched=true` + `issue_type=cann_bug`，并在 `evidence` 中标注建议转对应组件分析器
- 无法确定归属 → `matched=false` + `issue_type=unknown`
