# PyPTO CODEGEN 组件深度定位

> 本skill是 codegen 组件的深度定位入口。步骤 2 已查询过已知问题（精确命中即短路）（命中即短路），本skill处理部分命中/未命中场景：先用组件经验文件补全候选，再按问题查找表定位官方文档章节，最后用生成代码与源码交叉验证。

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `log_path` | 是 | 日志目录路径（故障信息目录） |
| `pypto_repo` | 是 | PyPTO 仓根目录 |
| `error_code` | 否 | 首报错错误码（如 `F63001`、`F62014`） |
| `symptom` | 否 | 报错打屏中的编译报错文本（如 `use of undeclared identifier 'sym_*'`） |
| `experience_candidates` | 否 | 入口流程步骤 2 部分命中的候选条目 |
| `output_dir` | 否 | 分析输出目录，默认 `<log_path>/codegen_diagnosis` |

> 以上信息由入口流程步骤 4 提供，本文档不重复读取日志。

## 适用判定

| 条件 | 判定 |
|------|------|
| 错误码 `F6XXXX` | 进入本skill |
| 症状含 `COMPILE_CODE_FAILED` / `SYMBOL_NOT_FOUND` / `maybe need a type` / `does not support the given target feature` / `undeclared` | 进入本skill |
| 症状为 aicore 运行期异常（非编译期） | 不进入本skill，转 `machine-dfx-analyzer` 或 `aicore-dfx-analyzer` |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 匹配组件经验"] --> H{"精确命中?"}
    H -->|是| S3["步骤3: 生成代码交叉验证"]
    H -->|否| S2["步骤2: 查问题查找表"]
    S2 --> S3
    S3 --> S4["步骤4: 输出结构化结论"]
```

### 步骤1: 匹配组件经验

调用 [pypto-op-knowledge](../../../../pypto-op-knowledge/SKILL.md)，查询其中 codegen 分类的经验，按错误码 + 二级关键词匹配。已知典型问题包括嵌套 loop 导致 workspace 累积失败（`MAX_LOOP_DEPTH=3`）等；精确命中时直接给出根因与修复方向，进入步骤3验证；部分命中时把候选条目带入步骤2。

### 步骤2: 查问题查找表

读取本目录下 `codegen-troubleshooting.md`：

1. 命中「〇、关键字索引」→ 定位到对应错误码章节（如 `F63001` 场景 1-4）
2. 命中「一、错误码路由」→ 确认归属 CODEGEN
3. 命中修复速查条目 → 直接输出根因+修复方向，仍须步骤3验证

官方文档：[`codegen.html`](https://pypto.gitcode.com/trouble_shooting/codegen.html)

### 步骤3: 生成代码交叉验证

| 核查项 | 位置/方法 |
|--------|-----------|
| 代码生成实现 | `<pypto_repo>/framework/src/codegen/`（codegen_cce/codegen_op/stmt_mgr 等） |
| 生成的 kernel/C++ 代码 | 编译产物或 plog 打印的 kernel code；`undeclared identifier` 行号 |
| 符号/类型信息 | 报错中的 `sym_*` 变量是否在 IR/前端阶段未定义 |
| 日志证据 | plog 中 codegen 阶段 ERROR 行、`COMPILE_CODE_FAILED` 详情 |

证据不足时不得给出确定性根因，`confidence` 降为 `low` 并标注缺失项。

### 步骤4: 输出结构化结论

```text
CODEGEN_DIAGNOSIS: {"matched": true/false, "issue_type": "cann_bug/user_usage/unknown", "confidence": "high/medium/low", "root_cause_summary": "...", "evidence": "...", "doc_section": "codegen.md#..."}
```

判定规则（与 入口流程步骤 5 一致）：

- 修复方向为改用户算子写法（如非法 tile 配置、不支持的写法）→ `matched=false` + `issue_type=user_usage`
- 修复方向为改 codegen 源码（代码生成逻辑缺陷、类型推导错误、符号遗漏）→ `matched=true` + `issue_type=cann_bug`
- 根因确认在其他组件 → `matched=true` + `issue_type=cann_bug`，并在 `evidence` 中标注建议转对应组件分析器
- 无法确定归属 → `matched=false` + `issue_type=unknown`
