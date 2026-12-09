---
name: vllm-ascend-perf-report
description: vLLM-Ascend 推理性能压测与 Excel 报告技能。基于 ais_bench（aisbench_auto_tools_prefix）在昇腾 NPU 上执行标准场景矩阵（16k/1k、64k/1k、64k/1k 90% prefix cache、128k/1k prefix cache）并发扫描，以 TPOT 平均 ≤20ms 为 SLO 选取系统并发数，并输出包含部署形态、卡数、TTFT/TPOT、吞吐、QPS 与 prefix 命中率的 Excel 性能报告。当用户需要 vLLM-Ascend 性能基线、TPOT SLO 压测、prefix cache 性能对比或 Excel 性能报告时触发。
keywords:
    - vllm-ascend 性能
    - 推理性能测试
    - 性能压测
    - Excel 性能报告
    - TPOT
    - TTFT
    - prefix cache
    - 命中率
    - aisbench
    - Qwen3.8-27B
    - 26RR3
    - 0.26.0
version: 1.0.0
created_at: 2026-12-07
updated_at: 2026-12-08
entry_point: ais_bench
related_skills:
    - ais-bench
    - vllm-ascend-server
    - vllm-bench-serve
---

# vLLM-Ascend 推理性能测试与 Excel 报告

在昇腾 NPU 上对 vLLM-Ascend 服务做标准场景的性能压测，按 TPOT SLO 选出系统并发数，最终产出一份可直接交付的 Excel 性能报告。

## 与 ais-bench 的边界

| 能力 | 归属 |
|------|------|
| ais_bench 安装、CLI、数据集格式 | `ais-bench`（工具层） |
| 单次压测、并发扫描原始数据 | `aisbench_auto_tools_prefix` |
| 标准场景矩阵、TPOT≤20ms 寻优、Excel 报告、每步验收 | 本 skill |

本 skill 不重复实现压测引擎，只编排 `aisbench_auto_tools_prefix`，并补齐“场景 → SLO 选点 → Excel”的最后一公里。

## 适用场景

- vLLM-Ascend 版本性能基线（如 0.26.0 / 26RR3）
- `16k/1k`、`64k/1k`、`128k/1k` 等上下文规格的 TPOT SLO 压测
- prefix cache 开启前后的性能与命中率对比
- 需要交付 Excel 性能报告的场景

## 前置条件

| 项 | 要求 | 验证方式 |
|----|------|----------|
| NPU | Atlas 800I A2 (910B3, 64GB × 8)；官方 Qwen3.8-27B-w8a8 示例用 0/1 两卡 TP=2 | `npu-smi info` |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.26.0rc1`（26RR3 / 0.26.0 系列，已验证） | `docker images` |
| 模型 | `Qwen3.8-27B-w8a8`（含 tokenizer） | `ls <model>/tokenizer.json` |
| ais_bench | 持久 venv `<venv>/bin/python3 -c "import ais_bench"` | 容器重启后仍可用 |
| 压测工具 | `aisbench_auto_tools_prefix` | `ls <tool>/aisbench_test.py` |
| 磁盘 | `/home` 至少 50 GB | `df -h /home` |

> 0.26.0 目前公网只有 `v0.26.0rc1` / `v0.26.0rc2`，没有 `v0.26.0` 正式 tag。本 skill 的实测基线是 `v0.26.0rc1`（rc2 拉取不稳定）；如使用其他 tag，请在 `--image` 与报告元数据中如实填写。
>
> 部署口径：官方 A2 示例是 **TP=2 + MTP 投机解码 + FULL_DECODE_ONLY 图模式 + cpu_binding**，本 skill 默认原样对齐（见 [`references/serve.md`](references/serve.md)）。TP=8 不是官方配置，仅作为“加卡压 TPOT”的对照实验；MTP 会改变吞吐/时延口径，报告中必须注明。

## 一键生成基线报告

环境准备好后，一条命令完成“验收 → 部署 → 配置 → 压测 → Excel”：

```bash
cd skills/inference/vllm-ascend-perf-report
python3 scripts/run_suite.py \
  --config assets/scenarios.json \
  --out-dir results
```

执行链路固定为 `verify_env.sh` → `deploy_vllm.sh` → `setup_aisbench.py` → `run_perf_matrix.py` → `generate_excel_report.py`，任何一步失败都会立即停止并返回非 0。

完成后直接得到与版本基线同格式的报告：

- `results/vllm_ascend_perf_report.xlsx`：19 项汇总指标 + SLO 选点 + 每场景并发扫描原始数据
- `results/summary.json`：场景级选点结果
- `results/raw.jsonl`：每个并发点的原始数据

常用参数：

| 参数 | 作用 |
|------|------|
| `--skip-deploy` | 服务已启动，跳过重建容器 |
| `--skip-verify` | 跳过环境验收（不建议首次使用） |
| `--scenario ctx_64k_1k` | 只跑指定场景，可重复 |
| `--concurrency 2` | 覆盖 sweep，只测指定并发点 |
| `--data-num 32` | 覆盖每个并发点的请求数 |
| `--report-out <path>` | 指定 Excel 输出路径 |
| `--rebuild` | 不重跑压测，从已有 `raw.jsonl` 重算汇总并生成 Excel |
| `--dry-run` | 只打印将执行的命令，不做任何变更 |

> 首次使用仍需先准备镜像、模型、`aisbench_auto_tools_prefix`，并按下面第 2 步创建持久 venv；一键脚本不会替你下载模型或安装依赖。

## 分步执行（调试/自定义）

```bash
cd skills/inference/vllm-ascend-perf-report

# 1. 启动服务（官方 A2 配置：0/1 两卡 TP=2，含 MTP/图模式/cpu_binding）
bash scripts/deploy_vllm.sh \
  --image quay.io/ascend/vllm-ascend:v0.26.0rc1 \
  --model /home/weights/Qwen3.8-27B-w8a8 \
  --port 8000

# 2. 一次性创建持久 venv（放在 /home 下，容器重建不丢失）
docker exec vllm-perf-test bash --noprofile --norc -c "
  python3 -m venv --system-site-packages /home/weights/venv_aisbench &&
  /home/weights/venv_aisbench/bin/pip install -r /home/weights/benchmark/requirements/runtime.txt -i https://pypi.tuna.tsinghua.edu.cn/simple &&
  /home/weights/venv_aisbench/bin/pip install \"pyarrow==15.0.2\" -i https://pypi.tuna.tsinghua.edu.cn/simple &&
  /home/weights/venv_aisbench/bin/pip install -e /home/weights/benchmark --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple"

# 3. 环境与依赖验收（全部 PASS 再继续）
bash scripts/verify_env.sh \
  --image quay.io/ascend/vllm-ascend:v0.26.0rc1 \
  --model /home/weights/Qwen3.8-27B-w8a8 \
  --tool-dir /home/weights/aisbench_auto_tools_prefix \
  --python-bin /home/weights/venv_aisbench/bin/python3

# 4. 写入 ais_bench 配置（容器内执行压测）
python3 scripts/setup_aisbench.py \
  --container vllm-perf-test \
  --benchmark-dir /home/weights/benchmark \
  --tool-dir /home/weights/aisbench_auto_tools_prefix \
  --model-path /home/weights/Qwen3.8-27B-w8a8 \
  --served-name qwen3.8 --port 8000

# 5. 跑场景矩阵（结果写入 results/）
python3 scripts/run_perf_matrix.py \
  --config assets/scenarios.json \
  --container vllm-perf-test \
  --tool-dir /home/weights/aisbench_auto_tools_prefix \
  --npu-num 2 --port 8000

# 6. 生成 Excel
python3 scripts/generate_excel_report.py \
  --summary results/summary.json \
  --raw results/raw.jsonl \
  --out results/vllm_ascend_perf_report.xlsx

# 可选：只跑指定场景/并发点，用于复测命中率等（--concurrency 覆盖 sweep）
python3 scripts/run_perf_matrix.py \
  --config assets/scenarios.json \
  --scenario ctx_64k_1k_prefix90 --data-num 32 --concurrency 2 \
  --out-dir results_hitrate_n32

# 可选：不重跑压测，仅从 raw.jsonl + 日志重算汇总（改字段口径/换 SLO 时用）
python3 scripts/run_perf_matrix.py \
  --config assets/scenarios.json --out-dir results --rebuild
```

每一步都有独立验证输出，任何一步失败不要继续跑下一步。

## 场景矩阵

默认矩阵见 [`assets/scenarios.json`](assets/scenarios.json)：

| 场景 | 输入/输出 | prefix cache | 总请求数 | 并发扫描 |
|------|-----------|--------------|----------|----------|
| `ctx_16k_1k` | 16384 / 1024 | 否 | 16 | 1, 2, 4, 8, 16, 32 |
| `ctx_64k_1k` | 65536 / 1024 | 否 | 8 | 1, 2, 4, 8 |
| `ctx_64k_1k_prefix90` | 65536 / 1024 | 90% | 8 | 1, 2, 4, 8 |
| `ctx_128k_1k_prefix90` | 131072 / 1024 | 90% | 8 | 1, 2, 4 |

并发上限由服务的 KV cache 容量决定。官方 A2 配置（TP=2 + `max-model-len 262144`）实测 KV 约 **879,450 token**，启动日志 `Maximum concurrency for 262,144 tokens per request: 3.35x`；128k 请求约 6.7 并发。换卡数、上下文长度或 MTP 开关后，必须先用启动日志中的 `Maximum concurrency` 重新确认。

### 实测基线（Atlas 800I A2 × 2 卡，TP=2，官方配置 + MTP，v0.26.0rc1）

| 场景 | 选点并发 | 平均输入 | TTFT avg | TPOT avg | TPOT P90 | 实测命中率 | SLO |
|------|---------|---------|----------|----------|----------|-----------|-----|
| 16k/1k | 2 | 16436 | 3.9 s | 16.1 ms | 17.7 ms | 0% | 是 |
| 64k/1k | 1 | 65588 | 14.9 s | 12.4 ms | 13.3 ms | 0% | 是 |
| 64k/1k prefix90 | 2 | 65588 | 3.4 s | 15.4 ms | 17.8 ms | 77.89% | 是 |
| 128k/1k prefix90 | 2 | 131124 | 8.1 s | 18.0 ms | 22.6 ms | 78.97% | 是 |

- SLO 按 TPOT 平均 ≤20 ms；128k 场景 TPOT P90 为 22.6 ms，尾部超过 20 ms，报告中需同时看 P90。
- 实测命中率 77.89%/78.97% 不是 cache 失效：`repeat_rate=0.9` 是“公共前缀占单条输入的比例”，token 级命中率上限为 `0.9 × (N-1)/N`，N=8 时正好 78.75%。把 `data_num` 提到 32 复测，64k/128k 分别为 84.28%/85.45%（上限 87.19%），验证了该公式。另外 `aisbench_test.py` 每次运行会重新生成前缀数据集，预热无法复用同一段 prefix，所以这是**冷启动命中率**。
- 16k 在 cc=4 时 TPOT 22.3 ms、cc=8 时 31.8 ms，明显劣化；64k 非 prefix 在 cc=2 时 26.1 ms。长输入场景的并发甜点很低。

## 指标口径与 SLO

- **SLO**：TPOT 平均 ≤ 20 ms。每个场景取满足 SLO 的最大并发作为“系统并发数”。
- **系统并发数**：SLO 选点对应的实际并发（CSV `cc`）。
- **最大并发数**：本次压测配置的并发上限（CSV `max_cc`）。
- **平均输入/输出**：取 CSV 的 `input_len` / `output_len`（已是每请求平均值，含 chat template），不是配置值。
- **单卡输入吞吐** = 输入吞吐 / 卡数；**单卡 E2E 输出吞吐** 取 CSV `single_E2E_throughput`，口径是（输入+输出）总 token / 总耗时 / 卡数；纯输出吞吐用 `output_tp / 卡数`。
- **prefix 命中率**：同时记录“配置命中率”和压测前后 `/metrics` 差分计算出的“实测命中率”。
- **数据集隔离**：服务开启了 prefix caching，若各并发点复用同一份数据集，后续轮次会命中上一轮的 prompt。runner 默认在每个并发点前删除普通场景的缓存数据集并重新生成；如需复用，加 `--keep-dataset`。

完整字段定义见 [`references/report-spec.md`](references/report-spec.md)。

## Excel 报告字段

汇总表固定包含：

部署形态与卡数、上下文长度、平均输入、平均输出、配置 prefix cache 命中率、总请求数、最大并发数、系统并发数、请求频率、TTFT 平均、TTFT P90、TPOT 平均、TPOT P90、E2E 时间、输入吞吐、单卡输入吞吐、单卡 E2E 输出吞吐、QPS。

另附：实测 prefix 命中率、是否满足 SLO、镜像版本、备注。原始并发扫描数据放在第二个 sheet。

## 每步可验证点

| 步骤 | 验证命令 | 期望 |
|------|----------|------|
| 服务启动 | `curl -s localhost:8000/v1/models` | 返回 `qwen3.8`，`max_model_len=262144` |
| ais_bench | `docker exec <c> python3 -c "import ais_bench"` | 无报错 |
| 单场景冒烟 | `--scenario ctx_16k_1k` | `results/raw.jsonl` 新增一行且 `qps > 0` |
| 全矩阵 | `cat results/summary.json` | 4 个场景均有 `selected` 记录 |
| Excel | `python3 -c "import openpyxl;openpyxl.load_workbook('...xlsx')"` | 两个 sheet，字段齐全 |
| 一键链路 | `python3 scripts/run_suite.py --dry-run` | 依次打印 5 步命令，无副作用 |

## 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| 128k 场景 OOM / KV 不足 | 并发超过 KV 容量 | 按启动日志的 `Maximum concurrency` 降并发；或降低 `max-num-seqs`、关闭 MTP 释放显存；`max-model-len` 需保持 ≥131072 |
| 首轮请求极慢 | 图编译 + 首次 prefill | 先跑一轮 `--data-num 4` 预热，再正式采集 |
| prefix 命中率明显低于配置 | 命中率是 token 级且首条必 miss；工具每次重建前缀数据集，预热不生效 | 先按 `0.9 × (N-1)/N` 判断是否已达上限（N=8 为 78.75%）；需要更高值就增大 `data_num` 或固定数据集测稳态；同时确认 `dp` 与部署一致 |
| CSV 出现 99999 | aisbench 日志解析失败 | 检查 `aisbench.log`，确认输出含 TTFT/TPOT/Throughput 行 |
| `ModuleNotFoundError: ais_bench` | 容器未安装 | 在容器内 `pip install -e <benchmark>` |
| 非 prefix 场景实测命中率偏高 | 复用了上一轮数据集，且服务开着 prefix caching | runner 默认每个并发点重建数据集，不要加 `--keep-dataset` |
| TPOT 始终高于 20 ms | 模型/硬件限制，或并发过高 | 看“原始扫描数据”里的 TPOT-并发曲线，降低并发；先确认 MTP/图模式是否真的生效 |
| MTP 或图模式启动报错 | 当前版本/硬件不支持该选项 | 用 `--no-mtp` / `--no-graph` 降级重试，并在报告中注明 |
| 启动等待很久 | 图编译 + 首次捕获 32 个 decode 图 | 约 226s 属正常，等待 `Application startup complete` |

## 文件结构

```
vllm-ascend-perf-report/
├── SKILL.md
├── assets/scenarios.json          # 场景矩阵与部署参数
├── references/
│   ├── serve.md                   # 0.26.0 部署与验证
│   ├── aisbench.md                # 数据集生成与压测参数
│   └── report-spec.md             # 指标与 Excel 字段口径
└── scripts/
    ├── run_suite.py               # 一键入口：verify→deploy→setup→matrix→Excel
    ├── verify_env.sh              # 依赖验收
    ├── deploy_vllm.sh             # 启动/等待/健康检查
    ├── setup_aisbench.py          # 写 config.py、建数据集目录
    ├── run_perf_matrix.py         # 并发扫描 + SLO 选点 + 命中率
    └── generate_excel_report.py   # 生成 Excel
```
