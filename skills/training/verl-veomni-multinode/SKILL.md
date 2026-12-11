---
name: verl-veomni-multinode
description: VERL 多机 RL 训练环境同步与集群拉起。在已有可跑通的单机环境基础上，将容器镜像同步到其他节点，同步数据集和权重，生成多机训练脚本并拉起 Ray 集群训练。触发词：verl 多机、多节点、multinode、multi-node、ray cluster、ray start、nnodes、多机训练、环境同步、镜像同步、多机RL。
keywords:
    - verl
    - multinode
    - multi-node
    - ray cluster
    - ray start
    - 多机训练
    - 多节点
    - 环境同步
    - 镜像同步
    - grpo
    - ppo
    - ascend
    - npu
---

# VERL 多机 RL 训练环境同步与集群拉起

**前提条件**：已在单机上跑通 VERL 训练（单机冒烟验证通过）。本 skill 不负责环境搭建，只负责将已有环境同步到多机并拉起训练。

## 适用场景

- 单机已跑通，需要扩展到多机
- 节点间无共享存储（NFS），需要手动同步镜像/数据/权重
- 或节点间有共享存储，只需拉起 Ray 集群

## 强约束

- **单机必须已验证跑通**：至少完成 1 个 training step
- **所有节点 NPU 数量一致**：如都是 8 卡 910B3
- **容器镜像必须一致**：通过 docker commit/save/load 同步
- **路径必须一致**：模型/数据/checkpoint/verl 代码路径在所有节点相同
- **HCCL 端口配置**：多机训练前确认 HCCL 端口环境变量已设置（参考 [references/troubleshooting.md](references/troubleshooting.md)）
- **裸机环境不修改**：所有操作只在容器内进行

## 执行步骤

### Step 0: 确认单机环境

agent 先确认以下信息：

> 1. 单机跑通的容器名是什么？
> 2. 训练用哪个脚本？
> 3. 模型权重路径？数据集路径？
> 4. 有多少台机器？每台 IP？
> 5. 节点间有无共享存储（NFS）？

### Step 1: 容器镜像同步

将主节点跑通的容器打包同步到其他节点。参考 [references/image-sync.md](references/image-sync.md)

### Step 2: 数据与权重同步

如果没有共享存储，需要同步数据集和权重到所有节点。参考 [references/data-sync.md](references/data-sync.md)

### Step 3: Ray 多机集群拉起

在所有节点上执行 `scripts/ray_start_multinode.sh`，自动判断主/子节点角色。参考 [references/ray-cluster-start.md](references/ray-cluster-start.md)

### Step 4: 训练脚本

使用 `scripts/run_multinode.sh` 模板，或用户提供自己的训练脚本。参考 [references/training-config.md](references/training-config.md)

### Step 5: 冒烟验证

```bash
# 跑 1 step 验证多机链路
bash scripts/run_multinode.sh trainer.total_training_steps=1 trainer.val_before_train=False
```

### Step 6: 排障

参考 [references/troubleshooting.md](references/troubleshooting.md)
