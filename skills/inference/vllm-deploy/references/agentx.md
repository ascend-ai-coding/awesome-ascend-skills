# 用 AgentX 压测昇腾 950DT-POD 上的 Step5 W4A8 双机 PD 服务

AgentX 将 Weka 多轮请求发到代理的 `/v1/chat/completions`，同时从 Prefill 和 Decode 两端采集指标。用客户端数据衡量端到端延迟，用后端数据判断耗时集中在哪个阶段。先按[部署手册](../assets/step5-1p1d-deploy/README.md)验收服务和 KV 交接。

## 1. 在压测客户端容器预检

客户端需能访问 PD 代理和 P、D 两个 `/metrics`，并能加载与服务一致的 tokenizer。代理地址写到端口，健康端点默认为 `/healthcheck`。离线运行时，将 `HF_HOME` 指向包含数据集的缓存，并设置 `HF_HUB_OFFLINE=1` 和 `HF_DATASETS_OFFLINE=1`。

在压测客户端的 `vllm-deploy` 根目录执行下列命令。将示例中的变量替换为本次环境，`MODEL` 要与 `served_model_name` 一致。代理默认只在本机监听，可在代理容器内运行客户端。使用独立客户端时，先确认代理的监听地址和访问范围。脚本使用 Bash、Python、AgentX、Transformers 和 curl，会执行 tokenizer 自定义代码，请选用可信模型目录。

```bash
export AGENTX_PY=/path/to/agentx-venv/bin/python
export SERVER_URL=http://proxy-host:9000
export MODEL=step5
export TOKENIZER=/path/to/model
export P_METRICS_URL=http://prefill-host:19289/metrics
export D_METRICS_URL=http://decode-host:19390/metrics
# 离线时按实际缓存位置设置这一行
# export HF_HOME=/path/to/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

"$AGENTX_PY" -m agentx_cli --version
"$AGENTX_PY" -m agentx_cli profile --help
bash scripts/agentx-profile.sh --check
```

`--check` 验证代理、模型列表、tokenizer 和两端指标。`--print-command` 只渲染命令。开跑前确认一次短流式请求已经返回预期的 usage，PD 工作流的 `verify` 可另外检查推理链路。

## 2. 复现短基线和调整负载

以下是可调整的短测参数。先预览实际发压命令，核对数据集、会话数、正式窗口和两端采集地址。短测使用 `--unsafe-override` 启用短采样和自定义场景参数。

```bash
export CONCURRENCY=80 WARMUP_PER_LANE=1 DURATION=60 RANDOM_SEED=42
bash scripts/agentx-profile.sh --print-command
```

确认负载适合当前环境后，在同一终端启动回放。

```bash
bash scripts/agentx-profile.sh run
```

做 A/B 对比时，每轮只调整一个目标变量。例如比较不同会话数时，只改 `CONCURRENCY`，固定数据集版本、随机种子、预热方式、缓存状态、服务配置和算子版本。每轮保留独立输出目录。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DATASET` | `semianalysisai/cc-traces-weka-062126` | Weka 多轮 trace |
| `CONCURRENCY` | `80` | 会话回放 lane 数 |
| `WARMUP_PER_LANE` | `1` | 每 lane 额外的预热请求数。AgentX 还会发初始化请求 |
| `MAX_CONTEXT_LENGTH` | `131072` | 筛选 trace 的上下文上限。显式设为空时省略此参数 |
| `RANDOM_SEED` | `42` | 固定抽样与回放 |
| `DURATION` | `60` | 正式发压窗口秒数，从正式阶段开始时计时 |
| `WARMUP_GRACE` | `300` | 预热收尾等待上限秒数 |
| `GRACE` | `240` | 停止发新请求后，等待在途请求返回的上限秒数 |
| `BURST_PHASE_STARTS` | `0` | 设为 `1` 时传 `--burst-phase-starts`，将正式阶段可发出的首轮请求集中到窗口起点 |
| `IGNORE_TRACE_DELAYS` | `0` | 设为 `1` 时传 `--ignore-trace-delays`，压缩记录的等待间隔，保留会话依赖 |
| `OUT_DIR` | 当前目录下带时间戳的 `agentx-results/` 子目录 | 独立保存本轮命令、日志和产物 |

**80 个 lane 是 80 个会话回放位。** 等待下一轮或子任务的 lane 可能没有 HTTP 请求在途。要比较固定在途负载，使用 AIPerf 普通单轮闭环模式，例如配置 `--concurrency 80 --benchmark-duration 60 --benchmark-grace-period 240`。如果要在负载稳定后取满 60 秒，延长运行窗口，从逐请求时间戳选稳定段。使用 burst 或忽略间隔时，把该选择写进 A/B 条件。 [Weka 回放时序](https://docs.nvidia.com/aiperf/latest/tutorials/datasets-inputs/replay-weka-agentic-coding-traces) · [AIPerf 负载参数](https://docs.nvidia.com/aiperf/latest/benchmark-modes/load-generator-options-reference) · [命令行选项](https://docs.nvidia.com/aiperf/dev/reference/command-line-options)

## 3. 验收这一轮

- 读 `agentx.log` 确认进入正式阶段。预热初始化和额外预热可能分批执行，预热耗时和正式窗口分开记。若预热中止，记录首条错误和 P/D 健康状态。调长收尾上限后重跑，记录是否沿用之前的缓存。
- 用 `aiperf_artifacts/` 中的逐请求起止时间算 HTTP 在途峰值、均值和达到目标在途数的时长。区分窗口内发出的请求、窗口内完成的请求，以及在收尾阶段完成的请求。记录正式成功、失败、取消和完整会话数。
- Prefill TPS 用 P 的 `vllm:prompt_tokens_by_source_total` 中 `local_compute` 在正式窗口的增量除以窗口时长。逻辑输入吞吐和缓存复用另记。Decode 服务端 ITL 用 D 的 `vllm:inter_token_latency_seconds_bucket` 的窗口增量跨本地 DP 实例汇总，再算 P50/P95。AgentX 客户端 TTFT/ITL 也保留，标明各自口径。
- `--server-metrics` 用于采两端 Prometheus 指标。要看算子级 trace，在支持的 P/D 后端分别调用 `POST /start_profile` 和 `POST /stop_profile`，并把采集时段记入该轮记录。跑纯性能基线时使用相同的 profiling 条件。
- 在本地保存 `command.sh`、`agentx.log`、`run_status.txt`、逐请求记录、P/D 指标样本、服务实际 `command.json` 和算子哈希。不要把这些文件提交到公开仓库。
