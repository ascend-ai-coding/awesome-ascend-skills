# Base

面向基础环境、服务器连接、设备管理与容器运维的开发入口目录。

当前 `skills/base/` 已承载真实 skill 目录；请按下面链接进入对应 skill 开发：

- [`npu-smi/`](npu-smi/)：设备查询、健康状态、温度/功耗、固件与虚拟化
- [`ascend-env-doctor/`](ascend-env-doctor/)：驱动/固件/CANN/torch_npu 版本体检与配套一致性判断
- [`ascend-docker/`](ascend-docker/)：容器环境与设备映射
- [`torch_npu/`](torch_npu/)：PyTorch 昇腾扩展、环境检查与迁移指引
- [`remote-server-guide/`](remote-server-guide/)：远程服务器 SSH、容器连接、文件传输与故障排查
- [`npu-docker-launcher/`](npu-docker-launcher/)：昇腾 NPU 服务器 Docker 容器一键启动
- [`ascend-dmi/`](ascend-dmi/)：NPU 硬件状态、带宽、算力、功耗、诊断与复位
- [`ascend-dma-diagnose/`](ascend-dma-diagnose/)：单卡/多卡主机搬运带宽、PCIe/CPU I/O 拓扑、异常对照与证据报告
- [`ascend-avi-vnpu/`](ascend-avi-vnpu/)：AVI 模式与 vNPU 实例管理
- [`remote-npu-test/`](remote-npu-test/)：连接远程服务器在指定docker镜像中进行端到端脚本验证

### 硬件测试与环境技能怎么选

| 目标 | 入口 |
| --- | --- |
| 厂商工具的健康、算力、功耗、压力或常规带宽检查 | [`ascend-dmi/`](ascend-dmi/) |
| 对照 Host↔NPU 的内存类型、方向、单卡/并发和 torch/ACL，解释搬运差异并复现 | [`ascend-dma-diagnose/`](ascend-dma-diagnose/)；它是硬件路径诊断的独立 leaf，先按其前置指引准备已有环境 |
| SSH、容器、框架部署与配套检查 | [`remote-server-guide/`](remote-server-guide/)、[`ascend-docker/`](ascend-docker/)、[`torch_npu/`](torch_npu/) |
| 分析已有 Profiler 文件的整网瓶颈 | [`profiling-analysis`](../profiling/profiling-analysis/) |
| 集合通信或跨机网络基准 | [`hccl-test`](../training/hccl-test/)；DMA 的多机模式仅测各机本地搬运 |

推荐场景：

- 新同学基础环境搭建
- 服务器连接、容器开发环境准备
- 设备可用性、硬件性能与虚拟化状态检查

对应 bundle：`ascend-base`
