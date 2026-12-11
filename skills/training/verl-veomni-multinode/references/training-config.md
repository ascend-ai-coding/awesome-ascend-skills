# 训练脚本配置

多机训练脚本模板 `scripts/run_multinode.sh` 基于单机脚本改造，关键改动是 `trainer.nnodes` 和并行策略。

## 1. 脚本模板

脚本为通用模板，支持用户覆盖参数。核心参数：

| 参数 | 说明 | 多机推荐值 |
|------|------|-----------|
| `NNODES` | 训练节点数 | `2` |
| `NPUS_PER_NODE` | 每节点 NPU 数 | A2=8 |
| `MODEL_PATH` | 模型权重路径 | 所有节点一致 |
| `TRAIN_FILE` | 训练数据路径 | 所有节点一致 |
| `MODEL_TYPE` | 模型类型 | `moe` 或 `dense` |
| `EP` | Expert Parallel（仅 MoE） | 节点数 × 单节点EP |
| `enforce_eager` | 是否关图模式 | `True`（vLLM-Ascend 推荐） |

## 2. 与单机脚本的差异

| 配置项 | 单机 | 多机 |
|--------|------|------|
| `trainer.nnodes` | `1` | `${NNODES:-2}` |
| `trainer.n_gpus_per_node` | `8` | `${NPUS_PER_NODE:-8}` |
| HCCL 端口环境变量 | 可选 | **必须**（`-e` 传入容器） |
| `SOCKET_IFNAME` | 不需要 | **必须** |

## 3. 使用方式

直接运行模板脚本：
```bash
bash /home/<user>/run_multinode.sh
```

或覆盖参数：
```bash
bash /home/<user>/run_multinode.sh \
    trainer.total_training_steps=1 \
    trainer.val_before_train=False
```

## 4. 冒烟验证

多机首次运行前，必须冒烟：
```bash
bash /home/<user>/run_multinode.sh \
    trainer.total_training_steps=1 \
    trainer.val_before_train=False
```

观察日志关键里程碑：
1. Ray 集群资源分配成功（所有节点 NPU 都注册）
2. Actor/Ref/Rollout worker 初始化完成
3. 权重加载完成
4. vLLM rollout 初始化完成
5. 首个 training step 完成
