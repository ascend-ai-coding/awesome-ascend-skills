# 排障

VERL 多机训练常见问题与解决方案。

## 1. HCCL 端口冲突（最常见）

**现象**：
```
RuntimeError: hcclCommInitRootInfoConfig ... error code is 19
Failed to enable listening for the NPU network adapter socket.
Reason: The IP address xxx and port 65536 have already been bound.
```

**原因**：多卡多机时 HCCL 默认用端口 65536，多个进程同时绑定冲突。

**解决方案**：

在 `docker run` 时通过 `-e` 传入端口配置（不是在脚本里 export，Ray worker 不继承 shell 环境变量）：

```bash
docker run ... \
  -e HCCL_HOST_SOCKET_PORT_RANGE=60000-60100 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=61000-61100 \
  -e HCCL_IF_BASE_PORT=5000 \
  ...
```

> **注意**：
> - `HCCL_NPU_SOCKET_PORT_RANGE` 在 CANN 9.0.0 上可能不生效，需要 CANN 9.2.1+
> - `HCCL_IF_BASE_PORT` 在部分 CANN 版本上也不生效
> - 如果都不生效，需要升级 CANN 到 9.2.1+
> - verl 代码里 `runtime_env.yaml` 和 `constants_ppo.py` 中 `HCCL_NPU_SOCKET_PORT_RANGE: "auto"` 可能需要改为具体端口范围

## 2. Ray 集群问题

### 子节点无法连接主节点

```bash
# 检查网络
ping <主节点IP>
# 检查端口
telnet <主节点IP> 6766
# 检查网卡名
ip route get <主节点IP> | head -1
```

### 防火墙端口要求

Ray 集群需要以下端口在节点间互通，防火墙需放行：

| 端口 | 用途 | 说明 |
|------|------|------|
| 6766 | Ray GCS | 主节点固定 |
| 8260 | Ray Dashboard | 主节点固定 |
| 10000-19999 | Ray worker 通信 | 可通过 `RAY_MIN_WORKER_PORT` / `RAY_MAX_WORKER_PORT` 配置 |
| 60000-60100 | HCCL host 通信 | 可通过 `HCCL_HOST_SOCKET_PORT_RANGE` 配置 |
| 61000-61100 | HCCL NPU 通信 | 可通过 `HCCL_NPU_SOCKET_PORT_RANGE` 配置 |

```bash
# 放行端口示例（openEuler/firewalld）
firewall-cmd --add-port=6766/tcp --permanent
firewall-cmd --add-port=8260/tcp --permanent
firewall-cmd --add-port=10000-19999/tcp --permanent
firewall-cmd --add-port=60000-60100/tcp --permanent
firewall-cmd --add-port=61000-61100/tcp --permanent
firewall-cmd --reload
```

### 主节点等待子节点超时

- 确认 `NNODES` 设置正确
- 确认子节点容器已启动
- 确认子节点 NPU 可用：`npu-smi info`

### Ray 进程残留

```bash
# 仅在容器内执行
ray stop --force
pkill -9 -f ray
rm -rf /tmp/ray
```

> **禁止**在裸机上执行 `pkill` 或 `ray stop`，可能影响其他用户。

## 3. 版本不一致

所有节点必须完全一致：

```bash
python3 -c "import torch; print(torch.__version__)"
python3 -c "import torch_npu; print(torch_npu.__version__)"
python3 -c "import vllm; print(vllm.__version__)"
python3 -c "import verl; print('verl ok')"
```

如不一致，重新通过 `docker commit/save/load` 同步镜像。

## 4. 路径不一致

所有节点的模型/数据/checkpoint/verl 代码路径必须相同。

```bash
# 在所有节点验证
ls <MODEL_PATH>/config.json
ls <TRAIN_FILE>
ls <TEST_FILE>
```

## 5. vLLM rollout 卡住

**现象**：训练日志停在 `Training Progress: 0%` 后无输出，vLLM 初始化后不 generate。

**解决方案**：
- 设置 `enforce_eager=True`（关图模式）
- 降低 `gpu_memory_utilization=0.3`
- 检查 vLLM 版本与 torch_npu 版本是否兼容

## 6. OOM

```bash
# 按顺序降低
actor.ppo_micro_batch_size_per_gpu=1
rollout.gpu_memory_utilization=0.3
actor.veomni.param_offload=True
actor.veomni.optimizer_offload=True
data.max_response_length=1024
data.max_prompt_length=512
```

## 7. 容器内无 ifconfig/ping

`ray_start_multinode.sh` 已兼容无 `ifconfig` 的容器环境，使用 `hostname -I` 获取 IP。
