# Ray 多机集群拉起

在所有节点上分别执行 `scripts/ray_start_multinode.sh`，自动判断主/子节点角色。

## 1. 前置确认

- 所有节点容器已启动，环境一致
- 模型/数据/脚本路径一致
- 网络互通：`ping <主节点IP>`
- 通信网卡名称一致（如 `enp189s0f0`）

## 2. 执行

**先在主节点执行**，再在子节点执行：

```bash
# 主节点
cd /path/to/verl
NNODES=2 NPUS_PER_NODE=8 \
MASTER_ADDR="<主节点IP>" \
SOCKET_IFNAME="<网卡名>" \
TRAIN_SH="/home/<user>/run_multinode.sh" \
bash /home/<user>/ray_start_multinode.sh

# 子节点（MASTER_ADDR 与主节点相同）
cd /path/to/verl
NNODES=2 NPUS_PER_NODE=8 \
MASTER_ADDR="<主节点IP>" \
SOCKET_IFNAME="<网卡名>" \
bash /home/<user>/ray_start_multinode.sh
```

## 3. 脚本逻辑

1. 清理残留 Ray 进程（仅在容器内）
2. 设置多机环境变量
3. 获取当前节点 IP，判断主/子节点
4. **主节点**：`ray start --head` → 轮询 `ray status` 等所有节点加入 → 自动执行训练脚本
5. **子节点**：循环 `ray start --address` 连接主节点 → 成功后等待

## 4. 参数说明

| 参数 | 说明 | 示例 |
|------|------|------|
| `NNODES` | 节点数量 | `2` |
| `NPUS_PER_NODE` | 每节点 NPU 数 | `8` |
| `MASTER_ADDR` | 主节点 IP | `178.110.22.6` |
| `SOCKET_IFNAME` | 通信网卡名 | `enp189s0f0` |
| `TRAIN_SH` | 训练脚本路径 | `/home/user/run_multinode.sh` |

## 5. 监控

```bash
# Ray Dashboard
http://<主节点IP>:8260

# 命令行
ray status

# 训练日志
tail -f /home/<user>/multinode_train.log
```

## 6. 常见问题

- **子节点连不上主节点**：检查防火墙、端口 6766、网卡名
- **主节点等待超时**：确认子节点已执行脚本、NPU 可用
- **容器内无 ifconfig**：脚本已兼容 `hostname -I` 获取 IP
