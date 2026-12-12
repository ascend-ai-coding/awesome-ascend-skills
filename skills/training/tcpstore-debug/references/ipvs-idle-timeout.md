# 万卡级训练 TCPStore 空闲超时案例

## 案例摘要

一个万卡级昇腾 NPU 预训练任务在首个训练步失败。大量 rank 同时报告 `store->get()` / `Connection reset by peer`，表面表现为 HCCL 建链失败。最终确认：训练流量经过 Kubernetes Service VIP，kube-proxy 使用 IPVS；WORLD 组初始化期间 TCPStore 长连接约 17 分钟无流量，超过案例环境的 900 秒空闲会话时间，连接复用时收到 RST。

本文已移除内部任务名、地址、原始日志截图和精确集群拓扑。900 秒与 2400 秒仅描述本案例环境，不是通用默认值。

## 问题现象

- 首个训练步之前，任务已经完成 WORLD 组初始化和模型构建。
- 大量 Pod 在同一秒出现相同错误，关键调用栈包含：

```text
setting up HCCL communicator and retrieving hcclUniqueId
via c10d key-value store
store->get(...) got error: Connection reset by peer
```

- master 节点 rank 0 在首个训练步的 TP 通信准备阶段收到 `DistNetworkError: Connection reset by peer`。
- 随后 torchrun 终止其他进程，任务退出。

## 时间线

| 相对时间 | 事件 |
|---|---|
| T0 | 最后一次 TCPStore 流量，完成 WORLD 组 uniqueId 获取 |
| T0 ～ T0+16.5 分钟 | WORLD 组 HCCL 大组建链，TCPStore 连接无流量 |
| T0+15 分钟 | 案例环境的 IPVS 900 秒空闲边界到达 |
| T0+17.2 分钟 | 首个训练步开始建立 TP 组，所有 rank 复用 TCPStore 连接并收到 RST |

HCCL 建链流量不会自动刷新 TCPStore 的 TCP 会话。本机 socket 仍可能显示 `ESTABLISHED`，但中间网络会话已经被回收。

## 定位过程

### 1. 从集中 RST 和空闲窗口提出假设

所有 rank 在相同时刻复用 TCPStore 连接失败，且此前存在约 17 分钟空闲窗口。该特征符合半开连接：中间设备回收会话时没有通知两端，直到下一次发送数据才暴露。

### 2. 在训练流量前插入双向探针

在模型和数据初始化完成后、首个训练集合通信前，让 rank 0 与一个跨节点 rank 执行 ping-pong：

1. rank 0 写入 ping。
2. peer 通过 `get()` 读取 ping。
3. peer 写回 pong。
4. rank 0 通过 `get()` 等待 pong。

探针在同一位置收到 `Connection reset by peer`，证明训练集合通信开始前 TCPStore 路径已经失效。可复用实现见 [tcpstore_probe.py](../scripts/tcpstore_probe.py)。

### 3. 对比网络路径各环节

案例排查了 TCPStore 操作超时、conntrack、sidecar 和 IPVS：

- TCPStore 客户端的操作超时与故障时间形态不一致。
- conntrack 的配置时间远大于本次空闲窗口。
- 案例路径中没有 mesh sidecar。
- kube-proxy 使用 IPVS，案例环境的 TCP 空闲会话时间为 900 秒，小于约 17.2 分钟的无流量窗口。

### 4. 修改后验证

案例将 IPVS TCP 会话超时调整为 2400 秒，覆盖实测初始化窗口并保留余量。调整后任务正常拉起，形成“时间相关性 → 探针复现 → 路径配置匹配 → 修改后恢复”的闭环证据。

TCPStore 使用 TCP；UDP 超时不是该问题的必要修复项。其他环境必须根据实测最大初始化时间和平台变更规范重新评估取值。

## 根因链条

```text
万卡级 WORLD 组初始化耗时较长
    → TCPStore 长连接长时间无流量
    → IPVS 空闲会话被回收，但本机 socket 未及时感知
    → 首个训练步复用半开连接
    → 网络返回 RST
    → store->get() 失败并表现为 HCCL 建链错误
```

小规模集群初始化时间较短，未跨过该空闲边界，因此相同配置可能长期不暴露问题。

## 复用限制

- 该案例不能证明所有 `Connection reset by peer` 都是 IPVS 导致；仍需检查服务端、网络路径和其他代理。
- 900 秒不是 Kubernetes 所有环境的固定值。kube-proxy 的 `tcpTimeout` 为 0 时会保留系统当前值。
- 2400 秒不是通用推荐值，也不应直接用于生产变更。
- 探针中的 barrier 会引入同步等待，应只在可中断的诊断任务中使用。
- 修复后至少要验证探针、首次训练通信和持续训练，不能只验证 TCP 端口可连接。
