#!/usr/bin/env bash
set -euo pipefail

IMAGE="quay.io/ascend/vllm-ascend:v0.26.0rc1"
MODEL="/home/weights/Qwen3.8-27B-w8a8"
DEVICES="0,1"
TP="2"
DP="1"
PORT="8000"
CONTAINER="vllm-perf-test"
SERVED_NAME="qwen3.8"
MAX_MODEL_LEN="262144"
MAX_NUM_SEQS="32"
MAX_BATCHED_TOKENS="16384"
GPU_MEM="0.85"
TIMEOUT="1200"
LOG="/home/weights/vllm_perf_test.log"
DRY_RUN="0"
MTP="1"
GRAPH="1"

usage() {
  cat <<EOF
Usage: bash deploy_vllm.sh [options]
  --image <tag>           镜像 (default: $IMAGE)
  --model <path>          模型目录 (default: $MODEL)
  --devices <0,1>         使用的卡 (default: $DEVICES)
  --tp <n>                tensor parallel (default: $TP，官方 A2 为 2)
  --dp <n>                data parallel (default: $DP)
  --port <port>           服务端口 (default: $PORT)
  --container <name>      容器名 (default: $CONTAINER)
  --served-name <name>    served model name (default: $SERVED_NAME)
  --max-model-len <n>     最大上下文 (default: $MAX_MODEL_LEN)
  --max-num-seqs <n>      最大并发 (default: $MAX_NUM_SEQS)
  --gpu-mem <ratio>       显存占比 (default: $GPU_MEM)
  --log <path>            容器日志 (default: $LOG)
  --timeout <s>           等待就绪超时 (default: $TIMEOUT)
  --no-mtp                关闭官方 MTP 投机解码
  --no-graph              关闭 FULL_DECODE_ONLY 图模式
  --dry-run               只打印 docker 命令
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --devices) DEVICES="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --dp) DP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --served-name) SERVED_NAME="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --gpu-mem) GPU_MEM="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --no-mtp) MTP="0"; shift ;;
    --no-graph) GRAPH="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
  esac
done

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "FAIL 镜像不存在: $IMAGE"
  echo "尝试: docker pull $IMAGE"
  exit 1
fi

DEV_ARGS=()
IFS=',' read -ra DEV_LIST <<< "$DEVICES"
for d in "${DEV_LIST[@]}"; do
  DEV_ARGS+=(--device "/dev/davinci${d}")
done

EXTRA_OPTS=""
if [[ "$MTP" == "1" ]]; then
  EXTRA_OPTS+=" --speculative-config '{\"method\": \"qwen3_5_mtp\", \"num_speculative_tokens\": 3}'"
fi
if [[ "$GRAPH" == "1" ]]; then
  EXTRA_OPTS+=" --compilation-config '{\"cudagraph_capture_sizes\": [1,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100,104,108,112,116,120,124,128],\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}'"
fi

SERVE_CMD="vllm serve ${MODEL} \
--host 0.0.0.0 --port ${PORT} \
--served-model-name ${SERVED_NAME} \
--quantization ascend \
--tensor-parallel-size ${TP} \
--data-parallel-size ${DP} \
--max-num-seqs ${MAX_NUM_SEQS} \
--max-model-len ${MAX_MODEL_LEN} \
--max-num-batched-tokens ${MAX_BATCHED_TOKENS} \
--trust-remote-code \
--allowed-local-media-path / \
--dtype bfloat16 \
--reasoning-parser qwen3 \
--mm-processor-cache-gb 0 \
--mm-encoder-tp-mode data \
--mm-processor-cache-type shm \
--enable-prefix-caching \
--gpu-memory-utilization ${GPU_MEM} \
--additional-config '{\"enable_cpu_binding\":true}' \
${EXTRA_OPTS} \
2>&1 | tee ${LOG}"

DOCKER_CMD=(docker run -d --name "$CONTAINER"
  --privileged --network host --shm-size 8g
  -v /usr/local/dcmi:/usr/local/dcmi
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info
  -v /etc/ascend_install.info:/etc/ascend_install.info
  -v /home:/home
  "${DEV_ARGS[@]}"
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
  -e "ASCEND_RT_VISIBLE_DEVICES=${DEVICES}" -e OMP_NUM_THREADS=1 \
  -e HCCL_BUFFSIZE=512 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  "$IMAGE"
  bash --noprofile --norc -c "$SERVE_CMD")

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${DOCKER_CMD[@]}"; echo
  exit 0
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
echo "启动容器 $CONTAINER（$DEVICES 卡，TP=$TP）..."
"${DOCKER_CMD[@]}" >/dev/null

echo "等待服务就绪（最长 ${TIMEOUT}s）..."
for ((i=0; i<TIMEOUT; i+=10)); do
  sleep 10
  if curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "PASS 服务已就绪: http://127.0.0.1:${PORT}/v1/models"
    curl -s "http://127.0.0.1:${PORT}/v1/models"; echo
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "FAIL 容器已退出"
    docker logs --tail 80 "$CONTAINER" 2>&1 || true
    exit 1
  fi
done

echo "FAIL ${TIMEOUT}s 内未就绪"
tail -80 "$LOG" 2>/dev/null || docker logs --tail 80 "$CONTAINER" 2>&1 || true
exit 1
