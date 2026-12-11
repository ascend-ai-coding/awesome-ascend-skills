# Profiling

面向 Profiling 采集与性能分析的开发入口目录。

当前 `skills/profiling/` 已承载真实 skill 目录；请按下面链接进入对应 skill 开发：

- [`profiling-analysis/`](profiling-analysis/)：hostbound / computing / communication / roofline 分析
- [`fusion-operator-identification-and-replacement/`](fusion-operator-identification-and-replacement/)：从整网 torch_npu.profiler 数据定位小算子链，经确认后验证已有接口或自定义融合算子的精度、性能与接入方案。从整网耗时寻找融合机会时选 profiling；已明确目标算子，需要开发内核或做单算子 benchmark 时选 [ops](../ops/README.md)。
- [`request-batch-tracing/`](request-batch-tracing/SKILL.md)：追踪推理请求的批次、token 范围和 DP 同步轮，离线分析欠填充与长尾。
- [`mindspeed-llm-train-profiler/`](mindspeed-llm-train-profiler/)：MindSpeed-LLM 训练 Profiling 采集
- [`mindspeed-mm-train-profiler/`](mindspeed-mm-train-profiler/)：MindSpeed-MM 多模态训练 Profiling 采集
- [`pytorch-profiling-collection/`](pytorch-profiling-collection/)：基于 torch_npu.profiler 的通用训练/推理脚本 Profiling 采集（非 MindSpeed 场景）
- [`msprof-collection/`](msprof-collection/)：msprof 命令行 Profiling 采集，不改源代码（vLLM 服务、第三方程序、C/C++ 应用）
- [`../ops/npu-op-benchmark/`](../ops/npu-op-benchmark/)：算子基准测试
- [`training-mfu-calculator/`](training-mfu-calculator/)：训练侧 FLOPs / MFU 分析

推荐场景：

- 采集性能数据
- 分析训练或推理瓶颈
- 定位 hostbound / communication / computing 问题

对应 bundle：`ascend-profiling`
