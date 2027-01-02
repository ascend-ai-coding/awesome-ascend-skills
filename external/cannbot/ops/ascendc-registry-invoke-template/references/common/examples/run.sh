#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Build and run the aclnn two-phase sample of the CANNBot-DSL generated operator.
#
#   <OP>_VENDOR=<.../vendors/<op>> bash examples/run.sh
set -euo pipefail

vendor_var="${VENDOR_NAME^^}_VENDOR"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first (ASCEND_HOME_PATH is unset)}"
VENDOR="${!vendor_var:-${BASE_PATH}/build/stage/vendors/${VENDOR_NAME}}"
[[ -f "${VENDOR}/op_api/lib/libcust_opapi.so" ]] || {
    echo "[ERROR] operator package not found at ${VENDOR}; run: bash build.sh --install" >&2
    exit 1
}

export ASCEND_CUSTOM_OPP_PATH="${VENDOR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
BIN_DIR="${BASE_PATH}/build/examples"
mkdir -p "${BIN_DIR}"

CANN_ROOT="${ASCEND_HOME_PATH}/x86_64-linux"
[ -d "${CANN_ROOT}/include" ] || CANN_ROOT="${ASCEND_HOME_PATH}"

echo "[INFO] compile examples/test_aclnn_${VENDOR_NAME}.cpp"
flags=()
if [[ "${1:-}" == "--check-invalid" ]]; then flags+=(-DCHECK_INVALID_INPUTS); fi
g++ "${flags[@]}" -std=c++17 -O2 -o "${BIN_DIR}/test_aclnn_${VENDOR_NAME}" "${BASE_PATH}/examples/test_aclnn_${VENDOR_NAME}.cpp" \
    -I "${COMMON_DIR}/examples" \
    -I "${VENDOR}/op_api/include/aclnnop" \
    -I "${CANN_ROOT}/include" \
    -L "${VENDOR}/op_api/lib" -lcust_opapi \
    -L "${CANN_ROOT}/lib64" -lascendcl -lnnopbase \
    -Wl,-rpath,"${VENDOR}/op_api/lib:${CANN_ROOT}/lib64"

echo "[INFO] run examples/test_aclnn_${VENDOR_NAME}"
"${BIN_DIR}/test_aclnn_${VENDOR_NAME}"
