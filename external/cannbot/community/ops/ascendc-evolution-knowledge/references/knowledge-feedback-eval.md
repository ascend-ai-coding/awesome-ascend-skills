# lingxi evo 知识卡片召回与评估闭环

> 本文件沉淀 2026-11-06 对 lingxi evo 知识卡片召回/采用闭环的实现、实测与后续方案。
> 私仓分支（均未向主仓提 PR）：
> - `sijiaali/cannbot-skills : feat/knowledge-feedback-eval`
> - `sijiaali/cannbot : feat/knowledge-feedback-eval`（插件 orchestrator）
> - `sijiaali/cannbot-knowledge : feat/knowledge-feedback-eval`（gold 用例 + 缺卡清单）

## 1. 背景与目标

原有链路：进化 agent 通过 `ascendc-evolution-knowledge/scripts/query.py` 读
`ascendc-evolution-strategies/references/INDEX.json` 做结构化筛选，或直接 Glob/Grep/Read
知识卡；`knowledge_trace.py` 事后扫描 transcript。

问题：

- 查询结果只有 X/failure 卡进入精确过滤，P/D/A/R 策略卡结构性不可见；
- P 卡在 INDEX.json 中的 `description` 为空（生成器只读 preconditions strategy_meta）；
- 没有 query 事件、没有 gold 召回、没有“读卡→采用→轮次结果”的归因；
- agent 可能查了但不读卡（live 试点实测 `card_reads=0`）。

目标：把“知识卡片召回”从单次词法筛选升级为可度量、可回放的闭环：

```text
query 事件 → baseline/expanded 结果 → 卡片阅读/采用 → 变体结果 → gold recall/采用率 → 索引/检索改进
```

## 2. 四层架构与论文映射

| 层 | 已落地/建议 | 论文/资料 |
|---|---|---|
| **索引侧** | P 卡 description/context 补全；`--recall-expand` 字段加权；bottleneck 表结构种子；建议加 body/playbook 摘要、英文 aliases | Anthropic Contextual Retrieval (2024)；Evaluating Conversational Agents over Unstructured Knowledge (arXiv:2603.04370) |
| **检索侧** | `--recall-expand` 词法 top-k 合并；`--sig`/`CANNBOT_STRATEGY_SIG` 签名硬先验；建议 HyDE/多跳/意图 rerank | HyDE (Gao et al., 2023)；Chain-of-Retrieval (NeurIPS 2025)；DeepEra (arXiv:2601.16478)；Agentic RAG Survey (arXiv:2501.09136) |
| **结构侧** | 从 `strategy-index.md` Bottleneck→Primary/Secondary 表生成结构种子；P 卡 `synergizes_with/requires/conflicts_with` 可做 1-hop 扩展；建议 LightRAG 双层/全局记忆 | Graph RAG Survey (ACM TOIS 2026)；LightRAG (EMNLP Findings 2025)；Graph-based Agent Memory (arXiv:2602.05665)；MemGraphRAG (KDD 2026) |
| **评估闭环** | query/card_use/outcome 事件、gold recall、baseline vs expanded 回放、transcript 读卡识别；建议 MRR/HitRate@k、hard negative、outcome 归因 | Evaluating Conversational Agents (2603.04370)；DeepEra (2601.16478)；MMOA-RAG (2025，后置) |

参考实现：`/home/l00956942/share/a5_ops_slim/docs/rsi/knowledge-feedback-system.md`
（本地反馈库 + 查询时展示统计 + 显式评价 + 有界存储；本方案在此基础上补“使用→结果”归因）。

## 3. 已实现改动

### 3.1 事件与查询

- `ascendc-evolution-strategies/scripts/knowledge_events.py`
  - JSONL 事件：`query` / `card_use` / `outcome`；
  - 环境变量：`CANNBOT_KNOWLEDGE_EVENT_LOG`、`CANNBOT_SESSION_ID`、`CANNBOT_EVO_ROUND`、
    `CANNBOT_EVO_VARIANT`、`CANNBOT_AGENT_ROLE`；
  - 未设置事件日志时零副作用。
- `ascendc-evolution-knowledge/scripts/query.py`
  - `--recall-expand`：精确过滤结果 + 全 INDEX 字段加权 top-k，按相关性合并；
  - `--sig P54,P56,P5,P52`：签名 ID 强制进入 top-k，并自动启用 expand；
  - `CANNBOT_STRATEGY_SIG`：launcher/orchestrator 自动传签名，agent 无需记忆；
  - 解析 `strategy-index.md` Bottleneck-Driven 表（Primary/Secondary/Anti），把查询工程词
    （launch/im2col/double buffer/ring/cast…）映射为结构种子；
  - query 事件记录 `baseline_ids`/`expanded_ids`/`bottleneck_labels`/`seed_ids`。
- `ascendc-evolution-strategies/scripts/query_strategies.py`：同样记录 query 事件。

### 3.2 索引 enrichment

- `ascendc-evolution-strategies/scripts/generate_index_json.py`
  - 从 cannbot-knowledge 卡片 frontmatter 补 P 卡 `description/tags/aliases/context`
    （此前 INDEX.json 的 P 卡 description 为空）；
  - `context` = title + description + op_families + bottleneck labels + tags。
- `INDEX.json` 已从最新知识根（含 X181–X187）重新生成。

### 3.3 评估

- `ascendc-evolution-strategies/scripts/knowledge_eval.py`
  - `report`：query 事件 + transcript 读卡 → baseline/expanded 召回；
  - `--gold P5,P52,P54,P56`：按任务签名计算 gold recall；
  - `record-use` / `record-outcome`：显式记录阅读/采用与轮次结果；
  - 支持 `--replay`：用同一 query args 重跑 `--recall-expand` 做 A/B。
- `ascendc-evolution-strategies/scripts/knowledge_sig.py`
  - 从 prompt 提取 `strategy_combination=`/`策略组合:`/`sig=[...]`；
  - `eval "$(python3 scripts/knowledge_sig.py env --prompt prompt.txt)"` 自动设置
    `CANNBOT_STRATEGY_SIG`。

### 3.4 启动器

- `cannbot/plugins-community/ascendc-ops-perf-evolution/scripts/launch_evo_session.sh`：
  从 prompt 自动提取 `CANNBOT_STRATEGY_SIG`，设置 `CANNBOT_KNOWLEDGE_EVENT_LOG` 与
  session/round/variant/device，后台启动 `claude -p ... --output-format stream-json`；
  已有 launcher 用 `eval "$(knowledge_sig.py env --prompt ...)"` + 一行 event log 接入。

### 3.5 任务 prompt 强制采用

- `ascendc-evolution-strategies/references/prompts/lingxi-partial-prompt.md` 新增
  `[KNOWLEDGE RETRIEVAL / ADOPTION — MANDATORY]`：
  1. 非 open_exploration 模式：`CANNBOT_KNOWLEDGE_EVENT_LOG="{output_dir}/knowledge_events.jsonl"`
     下运行 `query.py --sig "{strategy_combination}" --recall-expand`；
  2. 读取 top-3 `path` 卡片对应章节；
  3. 在 `implementation_note.txt` 引用至少一条 card/Playbook 要点；无命中写 `knowledge: no-hit`。
  `open_exploration` 模式跳过本节（不读策略卡）。

## 4. 使用方式

```bash
# 1) launcher/orchestrator：从 prompt 自动提取签名
eval "$(python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_sig.py \
    env --prompt prompt.txt)"

# 2) agent 查询（组合非空时显式 --sig；环境变量方式适合 launcher 预先设置）
export CANNBOT_KNOWLEDGE_EVENT_LOG=$EVO_DIR/knowledge_events.jsonl
python3 .claude/skills/ascendc-evolution-knowledge/scripts/query.py \
    --query "launch overhead host serialization small case" \
    --sig "P5,P52,P54,P56" --recall-expand --limit 20
# 或：CANNBOT_STRATEGY_SIG="P5,P52,P54,P56" python3 .../query.py --query "..." --recall-expand --limit 20

# 3) 会话/轮次结束：按 gold 策略集计算召回
python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_eval.py report \
    --event-log $EVO_DIR/knowledge_events.jsonl --gold P5,P52,P54,P56 \
    --transcript $EVO_DIR/run.log --replay --out $EVO_DIR/knowledge_recall_report.md

# 4) 多算子回归（gold 用例在 knowledge 仓 evals/lingxi_recall_cases.yaml）
python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_eval.py suite \
    --cases evals/lingxi_recall_cases.yaml --out /tmp/lingxi_recall_suite.md
```

## 5. 多算子实测（真实任务签名）

Gold = 真实 evo 实现说明/prompt 中的策略；baseline = 当前 X/failure 精确 top-20。

| 算子 | Gold | Baseline | 纯文本 expand | Bottleneck 结构 expand | 签名（环境变量） |
|---|---|---|---|---|---|
| 48_GqaSparseFwd | P1,P67,P2,P5,P10 | 0/5 | 0/5 | 4/5 | 5/5 |
| 53_BatchDecodeMlaPaged | D5,P127,P143（X122 缺） | 0/3 | 2/3 | 1/3 | 3/3 |
| 105_FusedInferAttentionScoreTorch | P18,P14,P122,P125,X127（X259/X260 是实验编号，不属于签名） | 1/5 | 1/5 | 1/5 | 5/5 |
| 79_CoTAttention | P5,P52,P54,P56 | 0/4 | 1/4 | 2/4 | 4/4 |
| 88_MobileViTAttention | P10,P2,P54,P67,P84 | 0/5 | 0/5 | 1/5 | 5/5 |
| **合计** | **22** | **1/22 = 4.5%** | **4/22 = 18.2%** | **9/22 = 40.9%** | **22/22 = 100%** |

结论：

1. 任务签名是最强先验；launcher 自动传 `CANNBOT_STRATEGY_SIG` 是 40.9% → 100% 的关键。
2. 无签名时 bottleneck 结构扩展是有效兜底（4.5% → 40.9%），但无法推断任务特有签名。
3. 纯文本扩展单独只有 18.2%，P 卡正文/描述的关键词覆盖仍不足。

## 6. Live 试点

- 工作区：`/home/l00956942/share/evo_eval_79_20261106_0756`
- 算子：`79_CoTAttention`，设备 1，baseline **1.6451x**
- 状态：运行中（host launch/scratch 池优化阶段）；`card_reads=0`，尚无 `evaluation_results.json`
- 事件日志：`output/79_CoTAttention_eval_20261106_0756/knowledge_events.jsonl`
- 召回报告：同目录 `knowledge_recall_report.md` / `.json`
- 多算子表：同目录 `knowledge_recall_multi_op.md`

重要：检索召回 ≠ 性能收益。试点目前没有读卡，不能把 baseline 1.6451x 归因于知识；
后续需 `knowledge_eval.py report` 的 `card_reads` 与 outcome 均非空才谈归因。

## 7. 后续路线

| 优先级 | 事项 | 说明 |
|---|---|---|
| P0 | launcher 自动 `CANNBOT_STRATEGY_SIG` | 已提供 `knowledge_sig.py`；orchestrator 在启动 partial 前 eval 即可 |
| P1 | 采用闭环 | prompt 已加“读 top-3 + 引用 Playbook”；补 `record-use`、round 收尾 `record-outcome`、card_reads→adopt→win |
| P2 | 内容缺口 | X122/X134 是 53 签名里的悬挂 ID（源卡未落盘，需从原始 session 恢复或从签名移除）；X181–X187 在 PR #203，合并/同步后重建 INDEX；X259/X260 是 105 实验编号，不导入。详见 knowledge 仓 `evals/missing_cards.md` |
| P2 | 索引增强 | body/playbook 摘要、英文 aliases、跨语言术语表；Contextual Retrieval 的 context 头 |
| P3 | 结构/检索增强 | scenario-routing S1–S6 策略链图扩展、LightRAG 双层、意图 rerank、HyDE/多跳 |
| P4 | 评估增强 | MRR/HitRate@5/10/20、hard negative、分片（错误码/长症状/多跳/跨卡）；反馈展示 A/B；MMOA-RAG 后置 |

## 8. 风险与边界

- 100% 召回依赖任务签名；不要把它宣传成“自由文本检索 100%”。
- 结构扩展会放大候选集，必须配 rerank，否则 top-1 精度下降。
- 反馈/事件必须绑定卡 SHA、INDEX 版本、平台与会话；卡改动后旧统计应为 UNKNOWN 而非 0。
- 负票/失败证据保留；不自动用统计重排，先展示 + 受控 A/B。
- 共享账号/并发会话不能当独立用户；有界热库只做展示，离线评估用 append-only 日志。

## 9. 参考

- 本地反馈系统架构：`/home/l00956942/share/a5_ops_slim/docs/rsi/knowledge-feedback-system.md`
- Agentic RAG Survey: arXiv:2501.09136
- Graph RAG Survey: ACM TOIS 2026
- Contextual Retrieval: Anthropic, 2024
- HyDE: Gao et al., 2023
- Chain-of-Retrieval: NeurIPS 2025
- DeepEra: arXiv:2601.16478
- Evaluating Conversational Agents over Unstructured Knowledge: arXiv:2603.04370
- Graph-based Agent Memory: arXiv:2602.05665
- LightRAG: EMNLP Findings 2025
- MemGraphRAG: KDD 2026
- MMOA-RAG: 2025

## 10. 变更文件

- `community/ops/ascendc-evolution-knowledge/scripts/query.py`
- `community/ops/ascendc-evolution-knowledge/SKILL.md`
- `community/ops/ascendc-evolution-strategies/scripts/knowledge_events.py`
- `community/ops/ascendc-evolution-strategies/scripts/knowledge_eval.py`
- `community/ops/ascendc-evolution-strategies/scripts/knowledge_sig.py`
- `community/ops/ascendc-evolution-strategies/scripts/query_strategies.py`
- `community/ops/ascendc-evolution-strategies/scripts/generate_index_json.py`
- `community/ops/ascendc-evolution-strategies/references/INDEX.json`
- `community/ops/ascendc-evolution-strategies/references/prompts/lingxi-partial-prompt.md`
- `community/ops/ascendc-evolution-knowledge/references/knowledge-feedback-eval.md`（本文件）
- 插件仓：`plugins-community/ascendc-ops-perf-evolution/AGENTS.md`、`agents/lingxi-evo.md`、
  `quickstart.md`、`scripts/launch_evo_session.sh`
- 知识仓：`evals/lingxi_recall_cases.yaml`、`evals/missing_cards.md`

分支提交（截至本文件）：`d14f30d6`、`344680de`、`1fc6cb77`、`8b90eb58`，
以及包含本文件/签名脚本/prompt 约束的当前提交。
