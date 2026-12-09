---
name: request-batch-tracing
description: 采集和分析昇腾 NPU 推理的请求批次轨迹。用于追踪变长请求在 Prefill、Decode 或混合批次中实际计算的 token 范围，定位欠填充、请求长尾和 DP 轮次失衡，并从 JSONL 生成离线 HTML 报告。接入时按目标框架适配执行边界。
keywords:
  - 昇腾推理
  - 请求打点
  - 批次追踪
  - chunked prefill
  - DP 轮次
  - 变长请求
---

# 推理请求与批次追踪

从请求 ID 追到参与的 batch、实际 token 范围、CPU 执行窗口及可选的 NPU 事件和 DP 同步轮次。适用于已有推理服务或执行循环的调度观测。工具仅依赖 Python 标准库。端到端吞吐与并发探索使用在线压测，算子耗时和设备轨道使用设备 Profiling。

## 快速开始

从本 Skill 目录运行。以下用两段合成 Prefill 生成 JSONL、`report.html` 和 `analysis.json`，无需模型、CANN 或昇腾设备。

```bash
demo_dir=$(mktemp -d)
PYTHONPATH=scripts python -B - "$demo_dir/trace" <<'PY'
import sys

from runtime import Trace

trace = Trace(sys.argv[1], run_id="demo", host_id="demo-host")
try:
    for start in (0, 4):
        rows = [{
            "request_id": "demo-1",
            "prompt_tokens": 8,
            "token_start": start,
            "scheduled_tokens": 4,
        }]
        with trace.batch(rows, phase="formal"):
            pass
finally:
    trace.close()
PY
python -B scripts/report.py \
  --input "$demo_dir/trace" --run-id demo --phase formal \
  --dp-size 1 --budget 4 --expected-requests 1 --strict-prefill \
  --output "$demo_dir/report"
```

浏览器打开输出路径下的 `report.html`。预期校验通过，显示 1 个请求、2 个 batch、8 个调度 token。该示例只产生 CPU 区间。可以直接查看[轻量交互示例](assets/reading_example.html)或[七页教学示例](assets/full_report.html)。两者均使用合成数据，七页示例还含单独构造的队列、KV 和客户端性能数据。

## 接入已有推理框架

1. 确认实际导入的源码、执行边界、请求身份、TP/DP 和逻辑 token 预算。复用已满足条件的 trace。源码接入和服务操作按用户授权执行，保持原来的模型、路由、调度、缓存和并行配置。
2. 使用 [runtime.py](scripts/runtime.py) 或实现相同元数据协议。每个请求保存 `request_id`、`prompt_tokens`、本次 `token_start` 和实际 `scheduled_tokens`。在执行前快照当前调度结果，用 `Trace.batch` 包住唯一的原执行调用。统一传入 `run_id` 与 `phase`，排除预热。日志只需请求元数据，省略请求正文、token ID 数组和生成文本。
3. 每个逻辑 DP 只由一个 TP 代表卡记录，通常为 TP rank 0。多 DP 当轮对比复用原有同步轮号和各 rank 一致的 counts，空 rank 也写同步事件。没有完整的同轮证据时，仅比较累计分配。各主机分别使用自己的时间轴。
4. 设备间隔取现有事件回调提供的真实耗时，注明计时边界，避免为了记录额外同步。在真实 proxy、scheduler 或 worker 事件点写可选生命周期，等已有设备回调结束后关闭记录器。

普通循环、vLLM V1 接入示意、DP 空 rank、可选设备/生命周期以及旧日志字段见[框架适配](references/adapters.md)。

## 离线报告与验收

从 Skill 目录读取一个或多个日志位置。目录只扫描顶层输入，输出目录须为新目录。

```bash
python -B scripts/report.py \
  --input /path/to/trace --run-id run-001 --phase formal \
  --dp-size 4 --budget 8192 --output /path/to/new-report
```

| 参数 | 使用条件 |
| --- | --- |
| `--dp-size`、`--budget` | 填实际拓扑和逻辑 token 预算。省略时分别只报告观测 lane、不计算填充率。 |
| `--expected-requests`、`--strict-prefill` | 仅在取得完整请求窗口或完整 Prefill 时分别启用。普通 Decode、混合或局部窗口使用默认校验。 |
| `--require-device` | 要求每个批次都有设备间隔。默认允许缺设备事件并告警。 |
| `--request-prefix` | 进一步过滤请求。目标请求与其他请求共用一个批次时拒绝切分整批耗时。 |
| `--legacy-host`、`--request-prefix` | 兼容旧项目日志时同时填写。用真实同机身份和正式请求前缀限定范围。 |

先看 `analysis.json` 的 `validation`、覆盖和告警，再用 HTML 的 **批次 → 请求 → DP** 核对具体 ID、token 范围和已验证轮次。区分 CPU 调用区间、NPU 事件 elapsed 和客户端 TTFT。填充率与 DP token 均衡描述调度分配。分析长尾、KV 等待或收益时注明已有证据与缺项。字段说明及两套案例操作见[字段和报告阅读指南](references/usage-and-report.md)。

## 本地检查

```bash
python -B scripts/test_report.py -v
```

测试使用合成数据，覆盖阶段过滤、TP 代表卡、DP 空 rank、混合 token 范围和旧日志导入。环境有 Node.js 时同时检查生成 HTML 的脚本语法。
