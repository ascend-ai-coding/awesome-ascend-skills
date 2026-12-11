# 容器镜像同步

将主节点跑通的容器打包，传输到其他节点并加载。

## 1. 主节点：commit + save

```bash
# 将运行中的容器保存为新镜像
docker commit <容器名> verl-custom:latest

# 导出镜像（约 16GB，确保磁盘空间充足）
docker save verl-custom:latest -o /home/<user>/verl-custom.tar
```

## 2. 传输到子节点

```bash
# scp 传输
scp /home/<user>/verl-custom.tar root@<子节点IP>:/home/<user>/

# 或用 rsync（支持断点续传）
rsync -P /home/<user>/verl-custom.tar root@<子节点IP>:/home/<user>/
```

## 3. 子节点：load + 启动

```bash
# 加载镜像
docker load -i /home/<user>/verl-custom.tar

# 启动容器（参数与主节点一致，包括 -e 环境变量）
docker run -itd \
  --network host \
  --shm-size=10g \
  --privileged \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci4 \
  --device=/dev/davinci5 \
  --device=/dev/davinci6 \
  --device=/dev/davinci7 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /home:/home \
  -e HCCL_HOST_SOCKET_PORT_RANGE=60000-60100 \
  -e HCCL_NPU_SOCKET_PORT_RANGE=61000-61100 \
  -e HCCL_IF_BASE_PORT=5000 \
  --name verl-worker \
  verl-custom:latest bash
```

> **注意**：
> - HCCL 端口环境变量必须在 `docker run` 时通过 `-e` 传入，确保 Ray worker 进程继承
> - 权重/数据路径必须与主节点一致
> - NPU 设备数量必须与主节点一致

## 4. 验证环境一致性

在所有节点的容器内执行：

```bash
python3 -c "import torch; print(torch.__version__)"
python3 -c "import torch_npu; print(torch_npu.__version__)"
python3 -c "import vllm; print(vllm.__version__)"
python3 -c "import verl; print('verl ok')"
npu-smi info | head -10
```

所有节点版本必须完全一致。
