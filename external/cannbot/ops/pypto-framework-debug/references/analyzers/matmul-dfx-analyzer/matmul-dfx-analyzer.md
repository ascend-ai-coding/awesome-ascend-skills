# PyPTO MATMUL 算子深度定位

> 本skill是 matmul 类算子（OPERATION 子类）的深度定位入口。步骤 2 已查询过已知问题（精确命中即短路）（命中即短路），本skill处理部分命中/未命中场景。

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `log_path` | 是 | 日志目录路径（故障信息目录） |
| `pypto_repo` | 是 | PyPTO 仓根目录 |
| `error_code` | 否 | 首报错错误码（如 `FC4000`） |
| `symptom` | 否 | 报错打屏文本（如 `set_cube_tile_shapes`、`transposeA`） |
| `experience_candidates` | 否 | 入口流程步骤 2 部分命中的候选条目 |
| `output_dir` | 否 | 分析输出目录，默认 `<log_path>/matmul_diagnosis` |

> 以上信息由入口流程步骤 4 提供，本文档不重复读取日志。

## 适用判定

| 条件 | 判定 |
|------|------|
| 错误码 `FC3XXX`-`FC5XXX` | 进入本skill |
| 症状含 `cube tile` / `set_cube_tile_shapes` / `transposeA` / `transposeB` / `alignment` / `16 element` / `32 element` | 进入本skill |
| 症状为 vector 类算子（`FC0XXX`-`FC2XXX`） | 不进入本skill，转 `vector-dfx-analyzer` |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 匹配组件经验"] --> H{"精确命中?"}
    H -->|是| S3["步骤3: 算子源码交叉验证"]
    H -->|否| S2["步骤2: 查问题查找表"]
    S2 --> S3
    S3 --> S4["步骤4: 输出结构化结论"]
```

### 步骤1: 匹配组件经验

调用 [pypto-op-knowledge](../../../../pypto-op-knowledge/SKILL.md)，查询其中 matmul 分类的经验，按错误码 + 二级关键词匹配。精确命中时直接给出根因与修复方向，进入步骤3验证；部分命中时把候选条目带入步骤2。

### 步骤2: 查问题查找表

读取本目录下 `matmul-troubleshooting.md`：

1. 命中「〇、关键字索引」→ 定位到对应错误码章节（`FC3000`-`FC3002`、`FC4000`-`FC4002`、`FC5000`-`FC5002`）
2. 命中「一、错误码路由」→ 确认归属 MATMUL
3. 命中修复速查条目 → 直接输出根因+修复方向，仍须步骤3验证

官方文档：[`matmul.html`](https://pypto.gitcode.com/trouble_shooting/matmul.html)

### 步骤3: 算子源码交叉验证

| 核查项 | 位置/方法 |
|--------|-----------|
| matmul 算子实现 | `<pypto_repo>/framework/src/operator/` |
| tile 配置 | `set_cube_tile_shapes` 调用参数与对齐约束（16/32 element） |
| 转置参数 | `transposeA`/`transposeB` 与输入 shape/dtype 是否匹配 |
| 日志证据 | plog 中 ERROR 行与报错参数值 |

证据不足时不得给出确定性根因，`confidence` 降为 `low` 并标注缺失项。

### 步骤4: 输出结构化结论

```text
MATMUL_DIAGNOSIS: {"matched": true/false, "issue_type": "cann_bug/user_usage/unknown", "confidence": "high/medium/low", "root_cause_summary": "...", "evidence": "...", "doc_section": "matmul.md#..."}
```

判定规则（与 入口流程步骤 5 一致）：

- 修复方向为改用户算子写法（tile 配置非法、转置参数错误、shape 不满足对齐）→ `matched=false` + `issue_type=user_usage`
- 修复方向为改 matmul 算子源码（约束校验缺陷、tile 推导错误）→ `matched=true` + `issue_type=cann_bug`
- 根因确认在其他组件 → `matched=true` + `issue_type=cann_bug`，并在 `evidence` 中标注建议转对应组件分析器
- 无法确定归属 → `matched=false` + `issue_type=unknown`
