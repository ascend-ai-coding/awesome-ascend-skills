# 指标口径与 Excel 报告规范

## SLO 选点

1. 每个场景按 `sweep` 并发逐点压测，记录全部原始数据。
2. 过滤哨兵值（`99999`）与 `qps <= 0` 的无效行。
3. 在 `TPOT avg <= 20 ms` 的行中取 `max_cc` 最大者；并列时取 `qps` 更高者。
4. 若没有行满足 SLO，取并发最小的一行，并在“是否满足SLO”列标记 `否`。
5. 该行的 `cc` 作为“系统并发数”，`max_cc` 作为“最大并发数”。

## Excel 汇总表字段

| 列 | 来源 / 公式 | 单位 |
|----|-------------|------|
| 部署形态与卡数 | 元数据，如“单机 TP=2 / 2 卡” | - |
| 上下文长度 | 场景 `context`，如 `128k/1k` | - |
| 平均输入 | CSV `input_len`（每请求平均，已含 chat template） | tokens |
| 平均输出 | CSV `output_len`（每请求平均） | tokens |
| 配置prefix cache命中率 | 场景 `repeat_rate`（未开启为 0） | % |
| 总请求数 | `total_req` | 个 |
| 最大并发数 | `max_cc` | 个 |
| 系统并发数 | `cc`（SLO 选点行） | 个 |
| 请求频率 | `rr`（0 表示闭环） | req/s |
| TTFT平均 | `TTFT avg` | ms |
| TTFT P90 | `TTFT P90` | ms |
| TPOT平均 | `TPOT avg` | ms |
| TPOT P90 | `TPOT SLO_P90` | ms |
| E2E时间 | `E2E_time` | s |
| 输入吞吐 | `input_token_throughput` | tok/s |
| 单卡输入吞吐 | `input_token_throughput / npu_num` | tok/s |
| 单卡E2E输出吞吐 | `single_e2e_tp` = (输入+输出)总 token / 总耗时 / 卡数；纯输出用 `output_tp / 卡数` | tok/s |
| QPS | `qps` | req/s |
| 实测prefix命中率 | `/metrics` 差分 | % |
| 是否满足SLO | `TPOT avg <= 20` | 是/否 |

补充列：镜像版本、备注（如预热次数、是否开启 MTP）。

## prefix 命中率口径

`repeat_rate=0.9` 表示**每条请求有 90% 的 token 是公共前缀**，不是期望的缓存命中率。

vLLM 的 `prefix_cache_hits_total / prefix_cache_queries_total` 是 **token 级**统计。冷启动时第一条请求必须完整 prefill，因此 N 条请求的命中率上限是：

```
理论命中率 = repeat_rate × (N - 1) / N
```

| 总请求数 N | 90% 前缀下的理论上限 |
|---:|---:|
| 8 | 78.75% |
| 16 | 84.38% |
| 32 | 87.19% |
| 64 | 88.59% |
| 128 | 89.30% |

实测 64k prefix90（N=8）为 77.89%、128k prefix90 为 78.97%，已接近上限；差距来自 block 对齐（vLLM 按 block 缓存）、chat template 附加 token 和后缀不共享。这不是缓存失效。

把 `data_num` 提到 32、并发固定在 cc=2 复测：64k prefix90 为 **84.28%**、128k prefix90 为 **85.45%**（上限 87.19%），比 N=8 提高约 6.4 个百分点，趋势与公式一致；剩余 1.7–2.9 个百分点仍是 block 对齐和模板 token。

另外，`aisbench_test.py` 在 `dataset_type=prefix_cache` 时**每次运行都会重新生成前缀和数据集**，所以 runner 的预热请求与正式压测的 prefix 不是同一段文本，预热无法提高命中率——报告里的数值应标注为“冷启动命中率”。

想让数值接近 90%，按需求选择：

1. 增大 `data_num`（N=32 约 87%，N=64 约 89%），代价是压测时间变长；
2. 固定数据集（`--dataset_path`）先跑一遍预热，再对同一数据集跑第二遍，只统计第二遍的 `/metrics` 差分，得到“稳态命中率”；
3. 报告同时给出“冷启动”和“稳态”两列，避免把 78% 误判为 cache 没生效。

## 数值规范

- 延迟、吞吐、QPS：保留 2 位小数。
- 命中率：百分比保留 1 位小数。
- 平均输入/输出：保留整数。
- 所有时间单位在表头中标注，不允许混用秒和毫秒。

## Excel 结构

Sheet 1 `性能测试汇总`：

```
A1: vLLM-Ascend 推理性能测试报告
A2: 测试时间 | B2: 2026-12-07 ...
A3: 镜像版本 | B3: quay.io/ascend/vllm-ascend:v0.26.0rc1
A4: 模型 | B4: Qwen3.8-27B-w8a8
A5: 部署形态 | B5: 单机 TP=2 / 2 卡
A6: NPU | B6: 910B3 64GB
A7: SLO | B7: TPOT 平均 <= 20 ms
A8: 空行
第 9 行起：字段表头 + 每个场景一行
表尾：口径说明
```

Sheet 2 `原始扫描数据`：每个场景的每个并发点一行，附带 `scenario_id`、`status`、`tpot_ok`，用于追溯拐点。

## 元数据要求

报告必须能回答“在什么环境、用什么镜像、几卡、什么模型跑的”：

- 测试日期与主机名
- 镜像完整 tag
- 模型路径与量化方式
- 卡数、TP/DP、`max-model-len`、`max-num-seqs`
- 是否开启 prefix cache / MTP
- SLO 阈值
