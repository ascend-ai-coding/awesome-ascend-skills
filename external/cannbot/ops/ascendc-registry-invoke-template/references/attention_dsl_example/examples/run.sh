#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# Build and run the aclnn two-phase sample of the CANNBot-DSL AttentionDsl operator.
#
#   ATTENTION_DSL_VENDOR=<.../vendors/attention_dsl> bash examples/run.sh
#
# Requires a built+installed operator package (bash build.sh --install) or an
# explicit ATTENTION_DSL_VENDOR pointing at a staged/installed vendor directory.
set -euo pipefail

BASE_PATH="$(cd "$(dirname "$0")/.." && pwd)"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first (ASCEND_HOME_PATH is unset)}"
VENDOR="${ATTENTION_DSL_VENDOR:-${BASE_PATH}/build/install/vendors/attention_dsl}"
[[ -f "${VENDOR}/op_api/lib/libcust_opapi.so" ]] || {
    echo "[ERROR] operator package not found at ${VENDOR}; run: bash build.sh --install" >&2
    exit 1
}

export ASCEND_CUSTOM_OPP_PATH="${VENDOR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
BIN_DIR="${BASE_PATH}/build/examples"
mkdir -p "${BIN_DIR}"

echo "[INFO] compile examples/test_aclnn_attention_dsl.cpp"
g++ -std=c++17 -O2 -o "${BIN_DIR}/test_aclnn_attention_dsl" "${BASE_PATH}/examples/test_aclnn_attention_dsl.cpp" \
    -I "${BASE_PATH}/op_api" \
    -I "${ASCEND_HOME_PATH}/include" \
    -L "${VENDOR}/op_api/lib" -lcust_opapi \
    -L "${ASCEND_HOME_PATH}/lib64" -lascendcl -lnnopbase \
    -Wl,-rpath,"${VENDOR}/op_api/lib:${ASCEND_HOME_PATH}/lib64"

echo "[INFO] run examples/test_aclnn_attention_dsl"
"${BIN_DIR}/test_aclnn_attention_dsl"
