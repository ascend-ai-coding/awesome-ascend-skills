---
name: tcpstore-debug
description: 诊断 PyTorch 分布式训练中的 TCPStore 连接失败与半开连接，覆盖 Connection reset by peer、store->get、DistNetworkError、训练初始化后长时间空闲及 Kubernetes Service/IPVS 会话超时；通过日志时间线、跨 rank ping-pong 探针和网络路径检查定位根因并给出修复验证建议。
---

# TCPStore Connection Debug

区分协调面 TCPStore 与数据面 HCCL。日志出现 HCCL 建链报错时，不要直接认定 HCCL 是根因；先检查报错是否由 `store->get()`、`Connection reset by peer` 或 `DistNetworkError` 触发。

## Quick Start

先收集错误日志、初始化时间线和网络路径，再在可中断的诊断任务中启用双向探针。不要直接修改生产集群的 kube-proxy、IPVS 或防火墙配置。

将 `scripts/tcpstore_probe.py` 复制到训练工程的可导入目录，在已有进程组完成初始化、模型和数据初始化结束后、第一个训练集合通信前插入：

```python
import os

from tcpstore_probe import tcpstore_ping_pong

# 仅在诊断任务中开启；tag 在同一次任务的每次调用中保持唯一。
if os.environ.get("TCPSTORE_PROBE", "0") == "1":
    tcpstore_ping_pong("before_train")
```

先用双进程 Gloo 任务验证脚本本身：

```bash
torchrun --nnodes=1 --nproc_per_node=2 --node_rank=0 \
    --max_restarts=0 --rdzv_backend=static \
    --master_addr=127.0.0.1 --master_port=29551 \
    scripts/tcpstore_probe.py --backend gloo --tag smoke_test
```

端口冲突时更换 `--master_port`。容器主机名无法解析时，优先使用上述静态 rendezvous 和回环地址，不要依赖 `--standalone` 的自动地址选择。

真实训练中的长空闲问题必须通过在训练流程内插入探针复现；上述 smoke test 只验证探针逻辑，不会复现 IPVS 空闲超时。

## 1. 收集最小证据

至少收集以下信息，不要只保留最后一个 Traceback：

- rank 0、master 节点、跨节点 peer 和若干普通 rank 的首次错误及时间戳。
- `RANK`、`WORLD_SIZE`、`LOCAL_WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT`。
- PyTorch、torch_npu、CANN、训练框架和 Kubernetes 版本。
- TCPStore 地址是 Pod IP、节点 IP、Service DNS/VIP 还是其他代理地址。
- kube-proxy 模式、CNI、Service 类型，以及是否存在 sidecar、负载均衡或额外 NAT。
- 最后一次 TCPStore 流量、WORLD 组初始化完成、模型初始化完成和首次训练通信的时间。

公开报告前移除内部任务名、IP、域名、账号、路径和集群拓扑等敏感信息。

## 2. 按错误形态选择排查方向

| 现象 | 优先排查 |
|---|---|
| 启动立即出现 `Connection refused` | 服务进程、监听地址、端口、Service/Endpoint |
| 连接或 `get()` 一直超时 | 网络可达性、防火墙、服务端阻塞、Store 操作超时 |
| 初始化成功后空闲一段时间，再在复用时出现 RST | 半开连接、IPVS/conntrack/代理的空闲会话回收 |
| 只有单个节点或 rank 失败 | 单节点网络、进程、资源或硬件 |
| 大量 rank 同时访问 Store 失败 | 共享服务端、共享网络路径或同时跨越会话超时 |

区分两类超时：TCPStore 的 `get()`／`wait()` 操作超时是等待响应的上限，IPVS 的 `tcpTimeout` 是空闲会话保留时间。二者不能相互替代。

## 3. 还原时间线

将日志统一到同一时间基准，输出以下事件：

```text
最后一次 TCPStore 流量
    → WORLD 组 HCCL 建链与模型初始化
    → TCPStore 无流量空闲窗口
    → 第一个 train_step / TP 组建立
    → 复用连接并收到 RST
```

计算实际空闲时长，并与网络路径各环节的空闲会话配置比较。`ESTABLISHED` 只能说明本机 socket 的缓存状态，不能证明中间会话仍然有效。

## 4. 用双向往返验证连接活性

不要仅以 `set()` 返回作为活性证据。让 rank 0 与跨节点 peer 完成一次带随机 token 的 `set/get` 往返：

1. 默认选择 `LOCAL_WORLD_SIZE` 对应的 rank 作为跨节点 peer；双进程任务默认选择 rank 1。
2. rank 0 写入随机 ping token，并等待相同 token 的 pong。
3. peer 读取 ping，再写回 pong。
4. 检查返回 token，避免旧 key 造成误判。
5. 保留 `TCPSTORE_PROBE_*` 日志和原始异常，不要吞掉异常后继续训练。

脚本默认使用 PyTorch 私有接口 `_get_default_store()` 获取当前 Store；优先由训练框架显式传入 `store`，或在目标 PyTorch 版本上确认该接口可用。进程组及 Store 必须有明确的操作超时。

默认的前后 `barrier()` 用于对齐 rank，但会使其他 rank 在失败时等待到进程组超时。只在可中断的诊断任务中开启；不需要同步时使用 `sync=False` 或 CLI 的 `--no-sync`。HCCL 进程组上的 barrier 使用已有 HCCL 通道，barrier 失败本身不能单独证明 TCPStore 已断开。

## 5. 沿真实网络路径检查

按实际流量路径逐层确认，不要仅检查 TCPStore 客户端：

1. 检查 TCPStore 服务端是否存活、端口是否监听、地址是否正确。
2. 检查 Service、EndpointSlice、DNS 和直连地址是否指向预期服务端。
3. 确认 kube-proxy 是否使用 IPVS，以及流量是否确实经过 Service VIP。
4. 查询当前环境的 IPVS TCP 空闲会话配置；不要将其他案例的 900 秒当作所有环境的固定默认值。
5. 检查 conntrack、sidecar、负载均衡、防火墙和 NAT 的超时及日志。
6. 对比“最后 Store 流量 → 首次复用”的时长与各层配置，寻找能解释集中 RST 的边界。

Kubernetes 官方配置将 `ipvs.tcpTimeout` 定义为空闲 IPVS TCP 会话超时；值为 0 表示保留系统当前值，因此必须查询节点实际状态，不能只看 kube-proxy 配置字段。

## 6. 给出修复建议并闭环

根因确认后，再选择变更：

- 若实测 IPVS 空闲超时小于初始化空闲窗口，评估调大 **TCP** 会话超时，并覆盖最大初始化耗时及合理余量。
- 不要把其他案例的 2400 秒直接作为通用推荐值，也不要把 UDP 超时修改写成 TCPStore 修复的必要条件。
- 若评估 TCP keepalive 或周期探活，先验证报文经过相同网络路径且能刷新对应会话；不要把它作为未经验证的保证。
- 修改生产配置前说明影响范围、回滚方式并取得用户确认；本 Skill 不自动执行集群网络变更。
- 修改后重跑相同任务，确认探针成功、首个训练集合通信成功且训练能持续运行。

## 7. 输出诊断报告

使用以下结构，明确区分事实、推断和未验证项：

```markdown
## 故障结论
- 根因：
- 置信度：

## 时间线
| 时间/相对时间 | 事件 | 证据 |
|---|---|---|

## 证据链
- 已确认事实：
- 支持根因的对应关系：
- 已排除方向：

## 修复与验证
- 建议变更：
- 影响与回滚：
- 验证结果：

## 未确认事项
- 仍需补充的日志或配置：
```

## 能力边界

- HCCL 集合通信带宽与功能基准：使用 `hccl-test`。
- 指定 shape、dtype 的 torch.distributed 算子性能：使用 `torch-npu-comm-test`。
- NPU 健康、功耗和硬件诊断：使用 `npu-smi` 或 `ascend-dmi`。
- Profiling 采集与性能瓶颈分析：使用 `profiling-analysis`。
- 与 TCPStore 无关的训练参数、数据或精度问题：不要套用本流程。

## 参考资料

- 遇到“初始化长空闲后全集群 RST”时，阅读 [IPVS 空闲超时案例](references/ipvs-idle-timeout.md)。
- 使用或修改探针时，查看 [探针脚本](scripts/tcpstore_probe.py)。
- [PyTorch torch.distributed 与 TCPStore](https://pytorch.org/docs/stable/distributed.html)
- [Kubernetes kube-proxy IPVS 配置](https://kubernetes.io/docs/reference/config-api/kube-proxy-config.v1alpha1/)
