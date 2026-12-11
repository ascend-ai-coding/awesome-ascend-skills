---
name: msprof-collection
description: 使用 CANN 自带的 msprof 命令行工具采集昇腾 NPU Profiling 数据，适用于无法修改源代码的场景：vLLM 推理服务进程、第三方推理程序、C/C++ 应用、已固化的启动脚本。当用户提到 msprof 采集、不改代码采性能、给服务进程采 Profiling、命令行采集性能数据时使用。触发关键词：msprof、命令行采集、Profiling 采集、性能数据、不改代码。
---

# msprof 命令行 Profiling 采集

## 适用场景与边界

本 skill 负责用 msprof 命令行方式采集 Profiling 数据，**不需要修改任何源代码**。

**什么时候用本 skill：**

- 目标进程是 vLLM / ais-bench 等推理服务，改代码不方便
- 只拿到一个启动脚本或可执行文件，没有 Python 源码
- C/C++ 应用或第三方黑盒程序需要采集性能数据
- 想快速采集一段时间的整机性能数据用于初步判断

**什么时候不用本 skill（改用其他 skill）：**

- 需要精确控制采集步数（如只采第 3~5 步）或采集指定代码段 → 用 `pytorch-profiling-collection`（torch_npu.profiler 支持 schedule 精确控制）
- MindSpeed-LLM / MindSpeed-MM 训练任务 → 用 `mindspeed-llm-train-profiler` / `mindspeed-mm-train-profiler`
- 已有 Profiling 数据需要分析 → 用 `profiling-analysis`

## 前置确认

开始前向用户确认以下信息，未提供时按默认值执行：

| 信息 | 默认值 | 说明 |
|------|--------|------|
| 启动命令 | 必填，无默认 | 能复现目标任务的完整启动命令（含参数） |
| 输出目录 | `./msprof_data` | Profiling 数据输出路径 |
| 采集时长 | 用户手动停止 | 服务类进程按 Ctrl+C 结束采集；短任务等进程自然退出 |

**启动命令未提供时**：停止并询问，没有真实启动命令无法采集。

## Quick Start

### 1. 环境自检

```bash
# 确认 msprof 在 PATH 中（随 CANN toolkit 安装）
msprof --help
```

若提示找不到命令，先 source CANN 环境变量后重试：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
msprof --help
```

### 2. 命令行包裹采集

用 msprof 包裹原有启动命令，仅替换启动方式，不修改命令本身：

```bash
# 通用格式
msprof --application="<原始启动命令>" --output=<输出目录>

# 示例：采集一个 Python 推理脚本
msprof --application="python3 infer.py --batch-size 8" --output=./msprof_data

# 示例：采集 vLLM 服务进程
msprof --application="python3 -m vllm.entrypoints.openai.api_server --model /path/to/model --port 8000" --output=./msprof_data
```

服务类进程启动后正常打流量压测，采集到足够请求后停止服务进程结束采集。

### 3. 输出产物

采集结束后，输出目录下会生成 `PROF_<时间戳>_<设备号>` 形式的数据目录，其中解析后的性能数据位于 `ASCEND_PROFILER_OUTPUT` 子目录，常见的可用文件包括：

- `step_trace_time.csv`：按 step 汇总的计算 / 通信 / 空闲耗时
- `kernel_details.csv`：kernel 级耗时明细
- `op_summary*.csv` / `op_statistic.csv`：算子级耗时汇总

> 注意：不同 CANN 版本的 msprof 参数与产物目录结构存在差异，采集前务必用 `msprof --help` 确认当前版本支持的参数；若产物结构与上述不一致，以实际产物为准。

### 4. 衔接性能分析

拿到 `ASCEND_PROFILER_OUTPUT` 目录后，将路径交给用户并引导使用 `profiling-analysis` 技能做瓶颈分析（hostbound / computing / communication 判定）。

## 注意事项

- **采集时长不宜过长**：全量 Profiling 数据量大，长任务建议先短采集确认数据形态，再按需延长
- **多卡 / 多进程训练**：torchrun / 多机场景下各进程各自落盘，msprof 包裹方式控制粒度粗，优先改用 `pytorch-profiling-collection` 或 MindSpeed 专用 skill
- **容器内执行**：确保容器已挂载 NPU 设备与 `/usr/local/Ascend/driver`，且容器内 CANN 版本与宿主机驱动配套
- **不要同时多实例采集同一张卡**：同一设备上的并发采集会相互干扰，产生不完整数据
