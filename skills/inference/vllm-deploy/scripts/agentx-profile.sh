#!/usr/bin/env bash
# Run in a benchmark container with AgentX installed.
set -euo pipefail

usage() {
    printf 'Usage: bash %s [--check | --print-command | run]\n' "$0"
    printf 'Set SERVER_URL, MODEL, TOKENIZER, P_METRICS_URL and D_METRICS_URL. See references/agentx.md.\n'
}

action="${1:---check}"
case "$action" in
    -h|--help) usage; exit 0 ;;
    --check|--print-command|run) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

: "${SERVER_URL:?Set SERVER_URL to the proxy base URL}"
: "${MODEL:?Set MODEL to the served model name}"
: "${TOKENIZER:?Set TOKENIZER to the model tokenizer directory in this container}"
: "${P_METRICS_URL:?Set P_METRICS_URL to the Prefill /metrics endpoint}"
: "${D_METRICS_URL:?Set D_METRICS_URL to the Decode /metrics endpoint}"

agentx_py="${AGENTX_PY:-python3}"
server_url="${SERVER_URL%/}"
health_path="${HEALTH_PATH:-/healthcheck}"
context_length="${MAX_CONTEXT_LENGTH-131072}"
out="${OUT_DIR:-$PWD/agentx-results/$(date -u +%Y%m%d-%H%M%S)-$$}"

cmd=("$agentx_py" -u -m agentx_cli profile
    --url "$server_url" --endpoint /v1/chat/completions --model "$MODEL"
    --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code
    --hf-weka-dataset "${DATASET:-semianalysisai/cc-traces-weka-062126}"
    --random-seed "${RANDOM_SEED:-42}"
    --concurrency "${CONCURRENCY:-80}"
    --warmup-requests-per-lane "${WARMUP_PER_LANE:-1}"
    --agentic-warmup-grace-period "${WARMUP_GRACE:-300}"
    --benchmark-duration "${DURATION:-60}"
    --benchmark-grace-period "${GRACE:-240}"
    --unsafe-override
    --server-metrics "$P_METRICS_URL" "$D_METRICS_URL"
    --output-artifact-dir "$out/aiperf_artifacts")
if [[ -n "$context_length" ]]; then
    cmd+=(--max-context-length "$context_length")
fi
if [[ "${BURST_PHASE_STARTS:-0}" == 1 ]]; then
    cmd+=(--burst-phase-starts)
fi
if [[ "${IGNORE_TRACE_DELAYS:-0}" == 1 ]]; then
    cmd+=(--ignore-trace-delays)
fi

print_command() {
    printf '%q ' "${cmd[@]}"
    printf '\n'
}

if [[ "$action" == --print-command ]]; then
    print_command
    exit 0
fi

"$agentx_py" -m agentx_cli --version
curl -fsS --max-time 10 "$server_url$health_path" >/dev/null
curl -fsS --max-time 10 "$server_url/v1/models" |
    "$agentx_py" -c '
import json, sys
if sys.argv[1] not in {model["id"] for model in json.load(sys.stdin)["data"]}:
    raise SystemExit(f"Model {sys.argv[1]!r} was not listed by the proxy")
' "$MODEL"
"$agentx_py" - "$TOKENIZER" <<'PY'
import ssl
import sys
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True, local_files_only=True)
if not tokenizer.encode("Step5 AgentX preflight"):
    raise SystemExit("Tokenizer returned an empty encoding")
print(f"Tokenizer OK. SSL: {ssl.OPENSSL_VERSION}")
PY
for url in "$P_METRICS_URL" "$D_METRICS_URL"; do
    curl -fsS --max-time 10 "$url" >/dev/null
done
printf 'Proxy, model, tokenizer and P/D metrics OK.\n'
if [[ "$action" == --check ]]; then
    exit 0
fi

mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
print_command > "$out/command.sh"
printf 'START_UTC=%s\n' "$(date -u +%FT%TZ)" > "$out/run_status.txt"
printf 'Output: %s\n' "$out"
if "${cmd[@]}" > "$out/agentx.log" 2>&1; then
    result=0
else
    result=$?
fi
printf 'END_UTC=%s\nEXIT_CODE=%s\n' "$(date -u +%FT%TZ)" "$result" >> "$out/run_status.txt"
exit "$result"
