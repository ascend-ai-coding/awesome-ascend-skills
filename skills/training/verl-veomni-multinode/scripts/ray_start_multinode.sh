#!/bin/bash
# Ray 多机集群拉起脚本
# 在所有节点上分别执行，自动判断主/子节点角色
#
# 用法:
#   NNODES=2 NPUS_PER_NODE=8 \
#   MASTER_ADDR="192.168.1.100" \
#   SOCKET_IFNAME="eth0" \
#   TRAIN_SH="/home/user/run_multinode.sh" \
#   bash ray_start_multinode.sh

set -o pipefail

# ====== 用户配置 ======
NNODES="${NNODES:-2}"
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:?请设置 MASTER_ADDR 为主节点 IP}"
SOCKET_IFNAME="${SOCKET_IFNAME:?请设置 SOCKET_IFNAME 为当前节点通信网卡}"
TRAIN_SH="${TRAIN_SH:-/home/$USER/run_multinode.sh}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
RAY_MIN_WORKER_PORT="${RAY_MIN_WORKER_PORT:-10000}"
RAY_MAX_WORKER_PORT="${RAY_MAX_WORKER_PORT:-19999}"
# ====== 配置结束 ======

# 清理上次残留的 Ray 进程（仅在容器内）
pkill -9 -f "verl.trainer" 2>/dev/null || true
pkill -9 -f vllm 2>/dev/null || true
ray stop --force 2>/dev/null || true
RAY_TMP="${RAY_TMPDIR:-/tmp/ray}"
rm -rf "${RAY_TMP}"
sleep 2

# 多机环境变量
export RAY_DEDUP_LOGS=0
export HYDRA_FULL_ERROR=1
export TASK_QUEUE_ENABLE=1
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60100
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61100
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

if [ "$NPUS_PER_NODE" -eq 16 ]; then
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
else
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
fi

export HCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"

ulimit -n 32768

# 获取当前节点 IP（优先从 SOCKET_IFNAME 获取，兼容无 ifconfig 的容器环境）
CURRENT_IP=$(ip -o -4 addr show dev "$SOCKET_IFNAME" 2>/dev/null | awk '{print $4}' | cut -d/ -f1)

if [ -z "$CURRENT_IP" ]; then
    CURRENT_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
fi

if [ -z "$CURRENT_IP" ]; then
    CURRENT_IP=$(python3 -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('$MASTER_ADDR',80)); print(s.getsockname()[0]); s.close()" 2>/dev/null)
fi

if [ -z "$CURRENT_IP" ]; then
    echo "错误：无法获取网卡 $SOCKET_IFNAME 的 IP 地址"
    exit 1
fi

echo "========================================"
echo " 节点信息"
echo "========================================"
echo " 当前 IP:        $CURRENT_IP"
echo " 主节点 IP:      $MASTER_ADDR"
echo " 节点数:         $NNODES"
echo " 每节点 NPU 数:  $NPUS_PER_NODE"
echo " 通信网卡:       $SOCKET_IFNAME"
echo " 训练脚本:       $TRAIN_SH"
echo "========================================"

if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
    # ====== 主节点 ======
    echo "[主节点] 启动 Ray Head 服务..."

    ray start --head \
        --port 6766 \
        --dashboard-host="$MASTER_ADDR" \
        --node-ip-address="$CURRENT_IP" \
        --dashboard-port=8260 \
        --min-worker-port="$RAY_MIN_WORKER_PORT" \
        --max-worker-port="$RAY_MAX_WORKER_PORT" \
        --resources='{"NPU": '"$NPUS_PER_NODE"'}'

    echo "[主节点] 等待所有 $NNODES 个节点加入 Ray 集群..."
    echo "[主节点] 超时时间: ${STARTUP_TIMEOUT}s"

    elapsed=0
    while true; do
        ray_status_output=$(ray status --address="$MASTER_ADDR:6766" 2>&1)
        npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
        npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')

        if [ -n "$npu_count_int" ] && [ "$npu_count_int" -gt 0 ]; then
            device_count=$((npu_count_int / NPUS_PER_NODE))
        else
            device_count=0
        fi

        if [ "$device_count" -eq "$NNODES" ]; then
            echo "[主节点] Ray 集群就绪：$device_count 个节点，$npu_count_int NPU 资源"
            ray status --address="$MASTER_ADDR:6766"
            echo "[主节点] 启动训练脚本: $TRAIN_SH"
            bash "$TRAIN_SH"
            break
        else
            echo "[主节点] 等待节点加入... 当前: $device_count/$NNODES 节点 ($npu_count_int NPU), 已等待 ${elapsed}s/${STARTUP_TIMEOUT}s"
            if [ "$elapsed" -ge "$STARTUP_TIMEOUT" ]; then
                echo "[主节点] 超时！等待 $STARTUP_TIMEOUT 秒后仍未有 $NNODES 个节点加入"
                echo "[主节点] 当前集群状态："
                ray status --address="$MASTER_ADDR:6766" 2>&1 || true
                echo "[主节点] 已加入 $device_count/$NNODES 节点，缺少 $((NNODES - device_count)) 个节点"
                exit 1
            fi
            sleep 5
            elapsed=$((elapsed + 5))
        fi
    done
else
    # ====== 子节点 ======
    echo "[子节点] 尝试连接主节点 $MASTER_ADDR:6766 ..."

    elapsed=0
    while true; do
        ray start \
            --address="$MASTER_ADDR:6766" \
            --resources='{"NPU": '"$NPUS_PER_NODE"'}' \
            --node-ip-address="$CURRENT_IP"

        ray status --address="$MASTER_ADDR:6766" 2>/dev/null
        if [ $? -eq 0 ]; then
            echo "[子节点] 成功连接 Ray 集群！"
            break
        else
            if [ "$elapsed" -ge "$STARTUP_TIMEOUT" ]; then
                echo "[子节点] 超时！等待 $STARTUP_TIMEOUT 秒后仍无法连接主节点 $MASTER_ADDR:6766"
                exit 1
            fi
            echo "[子节点] 连接失败，5 秒后重试... (已等待 ${elapsed}s/${STARTUP_TIMEOUT}s)"
            sleep 5
            elapsed=$((elapsed + 5))
        fi
    done
fi

echo "保持节点存活..."
sleep 600
