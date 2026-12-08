#!/usr/bin/env bash
set -u

IMAGE="quay.io/ascend/vllm-ascend:v0.26.0rc1"
MODEL="/home/weights/Qwen3.8-27B-w8a8"
TOOL_DIR="/home/weights/aisbench_auto_tools_prefix"
CONTAINER="vllm-perf-test"
PORT="8000"
PYTHON_BIN="/home/weights/venv_aisbench/bin/python3"

usage() {
  cat <<EOF
Usage: bash verify_env.sh [options]
  --image <tag>          vLLM-Ascend 镜像 (default: $IMAGE)
  --model <path>         模型权重目录 (default: $MODEL)
  --tool-dir <path>      aisbench_auto_tools_prefix 目录 (default: $TOOL_DIR)
  --container <name>     容器名，留空则跳过容器内检查 (default: $CONTAINER)
  --port <port>          服务端口 (default: $PORT)
  --python-bin <path>    aisbench venv Python (default: $PYTHON_BIN)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tool-dir) TOOL_DIR="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
  esac
done

FAIL=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; FAIL=1; }

echo "== 1. NPU =="
if command -v npu-smi >/dev/null 2>&1 && npu-smi info >/dev/null 2>&1; then
  pass "npu-smi 可用"
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ / 65536' | tr '\n' ' '; echo
else
  fail "npu-smi 不可用"
fi

echo "== 2. 镜像 =="
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  pass "镜像存在: $IMAGE"
else
  fail "镜像不存在: $IMAGE（先 docker pull）"
fi

echo "== 3. 模型 =="
if [[ -f "$MODEL/config.json" && -f "$MODEL/tokenizer.json" ]]; then
  pass "模型文件完整: $MODEL"
else
  fail "模型文件缺失: $MODEL/config.json 或 tokenizer.json"
fi

echo "== 4. 压测工具 =="
for f in aisbench_test.py config.py GSM8K.jsonl; do
  if [[ -f "$TOOL_DIR/$f" ]]; then pass "存在 $TOOL_DIR/$f"; else fail "缺失 $TOOL_DIR/$f"; fi
done

echo "== 5. 磁盘 =="
AVAIL=$(df -Pk /home | awk 'NR==2 {print int($4/1024/1024)}')
if [[ "${AVAIL:-0}" -ge 50 ]]; then pass "/home 可用 ${AVAIL}G"; else fail "/home 可用仅 ${AVAIL}G (<50G)"; fi

echo "== 6. 容器内依赖 =="
if [[ -n "$CONTAINER" ]] && docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  if docker exec "$CONTAINER" "$PYTHON_BIN" -c 'import ais_bench' >/dev/null 2>&1; then
    pass "容器内 ais_bench 可用 ($PYTHON_BIN)"
  else
    fail "容器内缺少 ais_bench venv: 先创建 $PYTHON_BIN 并 pip install -e <benchmark>"
  fi
  if docker exec "$CONTAINER" "$PYTHON_BIN" -c 'import openpyxl' >/dev/null 2>&1; then
    pass "容器内 openpyxl 可用"
  else
    fail "容器内缺少 openpyxl"
  fi
else
  echo "SKIP  容器 $CONTAINER 未运行，跳过容器内依赖检查"
fi

echo "== 7. 服务健康 =="
if curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  pass "服务已就绪: http://127.0.0.1:$PORT/v1/models"
else
  echo "SKIP  服务未启动（部署后重跑本检查）"
fi

echo
if [[ "$FAIL" -eq 0 ]]; then
  echo "验证结果: PASS"
  exit 0
else
  echo "验证结果: FAIL"
  exit 1
fi
