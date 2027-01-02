# PyPTO SIMULATION 组件深度定位

> 本skill是 simulation（仿真模式、代价模型/编译策略选型）组件的深度定位入口。步骤 2 已查询过已知问题（精确命中即短路）（命中即短路），本skill处理部分命中/未命中场景。当前无 `simulation-experience.md`，经验补充依赖问题查找表与源码验证。

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `log_path` | 是 | 日志目录路径（故障信息目录） |
| `pypto_repo` | 是 | PyPTO 仓根目录 |
| `error_code` | 否 | 首报错错误码（`F9XXXX`） |
| `symptom` | 否 | 报错打屏文本（如 `SIM mode`、`simulation`） |
| `experience_candidates` | 否 | 入口流程步骤 2 部分命中的候选条目 |
| `output_dir` | 否 | 分析输出目录，默认 `<log_path>/simulation_diagnosis` |

> 以上信息由入口流程步骤 4 提供，本文档不重复读取日志。

## 适用判定

| 条件 | 判定 |
|------|------|
| 错误码 `F9XXXX` | 进入本skill |
| 症状含 `SIM` / `simulation` / `SIM mode` / `sim 模式` | 进入本skill |
| 症状为真实上板执行异常 | 不进入本skill，转 `machine-dfx-analyzer` / `aicore-dfx-analyzer` |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 查问题查找表"] --> S2["步骤2: 定位官方文档章节"]
    S2 --> S3["步骤3: 源码交叉验证"]
    S3 --> S4["步骤4: 输出结构化结论"]
```

### 步骤1-2: 查问题查找表

读取本目录下 `simulation-troubleshooting.md`：

1. 命中「〇、关键字索引」→ 定位到 `simulation.md` 排查建议章节
2. 命中「一、错误码路由」→ 确认归属 SIMULATION（`F9XXXX`）
3. 命中「二、修复速查表」→ 直接输出根因+修复方向，仍须步骤3验证

官方文档：[`simulation.html`](https://pypto.gitcode.com/trouble_shooting/simulation.html)

### 步骤3: 源码交叉验证

| 核查项 | 位置/方法 |
|--------|-----------|
| 代价模型/策略选型 | `<pypto_repo>/framework/src/cost_model/` |
| 仿真模式开关 | 环境变量、编译配置中 SIM 相关开关 |
| 平台解析 | `<pypto_repo>/framework/src/platform/`（平台/SoC 版本相关） |
| 日志证据 | plog 中 SIM 相关 WARN/ERROR 行 |

证据不足时不得给出确定性根因，`confidence` 降为 `low` 并标注缺失项。

### 步骤4: 输出结构化结论

```text
SIMULATION_DIAGNOSIS: {"matched": true/false, "issue_type": "cann_bug/user_usage/unknown", "confidence": "high/medium/low", "root_cause_summary": "...", "evidence": "...", "doc_section": "simulation.md#..."}
```

判定规则（与 入口流程步骤 5 一致）：

- 修复方向为改用户配置/仿真模式使用方式 → `matched=false` + `issue_type=user_usage`
- 修复方向为改 simulation/代价模型源码 → `matched=true` + `issue_type=cann_bug`
- 根因确认在其他组件 → `matched=true` + `issue_type=cann_bug`，并在 `evidence` 中标注建议转对应组件分析器
- 无法确定归属 → `matched=false` + `issue_type=unknown`
