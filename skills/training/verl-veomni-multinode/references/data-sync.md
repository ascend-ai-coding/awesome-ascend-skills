# 数据与权重同步

节点间无共享存储时，需要手动同步数据集和权重。

## 1. 确认路径

主节点上的关键路径（所有节点必须保持一致）：

| 路径 | 说明 |
|------|------|
| `/home/<user>/<模型名>/` | 模型权重目录 |
| `/home/<user>/gsm8k/train.parquet` | 训练数据 |
| `/home/<user>/gsm8k/test.parquet` | 测试数据 |
| `/home/<user>/checkpoint/` | checkpoint 输出目录 |

## 2. 同步权重

```bash
# scp 同步模型权重
scp -r /home/<user>/<模型名> root@<子节点IP>:/home/<user>/

# 或 rsync（支持断点续传，适合大文件）
rsync -avP --delete /home/<user>/<模型名>/ root@<子节点IP>:/home/<user>/<模型名>/
```

## 3. 同步数据集

```bash
# 数据集通常较小，直接 scp
scp -r /home/<user>/gsm8k root@<子节点IP>:/home/<user>/
```

## 4. 同步训练脚本

```bash
scp /home/<user>/run_multinode.sh root@<子节点IP>:/home/<user>/
scp /home/<user>/ray_start_multinode.sh root@<子节点IP>:/home/<user>/
```

## 5. 验证

在所有节点的容器内执行：

```bash
# 验证权重
ls /home/<user>/<模型名>/config.json
ls /home/<user>/<模型名>/*.safetensors | wc -l

# 验证数据
ls /home/<user>/gsm8k/train.parquet
ls /home/<user>/gsm8k/test.parquet

# 验证网络连通性
ping -c 3 <主节点IP>
```

## 6. 如果有共享存储（NFS）

如果节点间有 NFS 共享存储，跳过以上同步步骤，确保所有节点挂载相同路径即可。

> **注意**：权重文件较大（Qwen3-30B-A3B 约 60GB），传输需要时间。建议用 `rsync -P` 支持断点续传。
