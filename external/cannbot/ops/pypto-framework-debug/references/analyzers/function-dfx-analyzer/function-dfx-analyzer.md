# PyPTO FUNCTION 组件深度定位

> 本skill是 function 组件（编译器前端入口、参数校验、function 定义、IR 构建）的深度定位入口。步骤 2 已查询过已知问题（精确命中即短路）（命中即短路），本skill处理部分命中/未命中场景。

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `log_path` | 是 | 日志目录路径（故障信息目录） |
| `pypto_repo` | 是 | PyPTO 仓根目录 |
| `error_code` | 否 | 首报错错误码（如 `F21003`、`F21009`） |
| `symptom` | 否 | 报错打屏文本（如 `Tensor is not iterable`、`Cannot convert symbols to int`） |
| `experience_candidates` | 否 | 入口流程步骤 2 部分命中的候选条目 |
| `output_dir` | 否 | 分析输出目录，默认 `<log_path>/function_diagnosis` |

> 以上信息由入口流程步骤 4 提供，本文档不重复读取日志。

## 适用判定

| 条件 | 判定 |
|------|------|
| 错误码 `F2XXXX`-`F3FFFF` | 进入本skill |
| 症状含 `INVALID_VAL` / `DYNAMIC_SHAPE_COMPUTE` / `OP_DEPENDENCY_CYCLE` / `-> None` / `symbolic` / `拓扑排序失败` | 进入本skill |
| 症状为 Python 原生异常且 traceback 指向测试框架（非 `framework/src/`） | 不进入本skill，判定为非 PyPTO 问题 |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 匹配组件经验"] --> H{"精确命中?"}
    H -->|是| S3["步骤3: 前端源码交叉验证"]
    H -->|否| S2["步骤2: 查问题查找表"]
    S2 --> S3
    S3 --> S4["步骤4: 输出结构化结论"]
```

### 步骤1: 匹配组件经验

调用 [pypto-op-knowledge](../../../../pypto-op-knowledge/SKILL.md)，查询其中 function 分类的经验，按错误码 + 二级关键词匹配（含无错误码的算法模式条目）。精确命中时直接给出根因与修复方向，进入步骤3验证；部分命中时把候选条目带入步骤2。

### 步骤2: 查问题查找表

读取本目录下 `function-troubleshooting.md`：

1. 命中「〇、关键字索引」→ 定位到对应章节（INVALID_VAL / DYNAMIC_SHAPE_COMPUTE / OP_DEPENDENCY_CYCLE 等）
2. 命中错误码路由 → 确认归属 FUNCTION（`F2XXXX`-`F3FFFF`）
3. 命中修复速查条目 → 直接输出根因+修复方向，仍须步骤3验证

官方文档：[`function.html`](https://pypto.gitcode.com/trouble_shooting/function.html)

### 步骤3: 前端源码交叉验证

| 核查项 | 位置/方法 |
|--------|-----------|
| 前端入口/参数校验/JIT 签名 | `<pypto_repo>/framework/src/interface/` |
| Python 层（frontend/op/ir/converter） | `<pypto_repo>/python/pypto/` |
| 符号值/动态 shape 推导 | 报错中 `symbolic`/`sym_*`/`INT32_MAX` 对应代码路径 |
| 依赖环 | `OP_DEPENDENCY_CYCLE`（`0x21009U`/`F21009`）对应的拓扑排序实现 |
| 日志证据 | plog 中前端阶段 ERROR 行与首报错调用栈 |

证据不足时不得给出确定性根因，`confidence` 降为 `low` 并标注缺失项。

### 步骤4: 输出结构化结论

```text
FUNCTION_DIAGNOSIS: {"matched": true/false, "issue_type": "cann_bug/user_usage/unknown", "confidence": "high/medium/low", "root_cause_summary": "...", "evidence": "...", "doc_section": "function.md#..."}
```

判定规则（与 入口流程步骤 5 一致）：

- 修复方向为改用户写法（如 JIT 签名写法、动态 shape 用法、非 tensor 参数）→ `matched=false` + `issue_type=user_usage`
- 修复方向为改前端源码（校验逻辑缺陷、符号推导错误、依赖排序缺陷）→ `matched=true` + `issue_type=cann_bug`
- 根因确认在其他组件 → `matched=true` + `issue_type=cann_bug`，并在 `evidence` 中标注建议转对应组件分析器
- 无法确定归属 → `matched=false` + `issue_type=unknown`
