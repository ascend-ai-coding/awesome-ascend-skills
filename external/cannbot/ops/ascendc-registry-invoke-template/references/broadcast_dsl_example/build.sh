#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# CANNBot-DSL 算子工程构建脚本
#
# 与 AscendC 分支的 build.sh 保持同样的命令形状，但构建链路不同：
#   1. op_dsl/broadcast_dsl.py 经 cannbotdsl.aot.build 发布 provider.so（设备二进制 + Host ABI）
#   2. op_api/ 的 ACLNN Host 层编译成 libcust_opapi.so
#   3. 组装 vendors/broadcast_dsl/ 目录，可选打包成 .run
set -euo pipefail

BASE_PATH="$(cd "$(dirname "$0")" && pwd)"
BUILD_PATH="${BASE_PATH}/build"
STAGE_PATH="${BUILD_PATH}/stage"
VENDOR_NAME="broadcast_dsl"
SUPPORT_SOCS=("ascend950")
SOC_VERSION="ascend950"
TARGET="dav-3510"
THREAD_NUM="$(nproc 2>/dev/null || echo 8)"
# Interpreter that can import cannbotdsl. Override when `python3` on PATH is a
# different interpreter (e.g. a CANN-bundled Python): PYTHON=/path/python3 bash build.sh
PYTHON_BIN="${PYTHON:-python3}"
if [ "${THREAD_NUM}" -gt 8 ]; then THREAD_NUM=8; fi
DO_PACKAGE=false
DO_INSTALL=false
DO_EXAMPLE=false

# Remove a directory tree without a recursive force delete (flagged as dangerous).
safe_remove() {
    local target="${1}"
    [[ -n "${target}" && -e "${target}" ]] || return 0
    find "${target}" -mindepth 1 -delete
    rmdir "${target}"
}

usage() {
    cat <<'USAGE'
Build script for the CANNBot-DSL broadcast_dsl operator project

Usage: bash build.sh [OPTIONS]

Options:
  -h, --help              Print this help message
  --list-socs             List supported SoC versions
  --soc=soc_version       Target SoC (only ascend950 / dav-3510 is supported by this template)
  -j[n]                   Compile thread nums, default is min(nproc, 8)
  --make_clean            Clean build artifacts
  --package               Build a self-extracting .run package under build/output/
  --install               Install the package under build/install/ (implies --package)
  --example               Build and run the ACLNN example (implies --install)
  -a, --all               --package --install --example

Environment:
  ASCEND_HOME_PATH        CANN install root (source the CANN set_env.sh first)
  PYTHON                  Python interpreter that imports cannbotdsl (default: python3)
  BROADCAST_DSL_BLOCKS          Override the AOT launch block count (default 28)
  BROADCAST_DSL_DEBUG=1         Trace the ACLNN launch path in the installed library

Examples:
  bash build.sh --soc=ascend950 -j8
  bash build.sh -a                     # package + install + run the aclnn example
  bash build.sh --make_clean
USAGE
}

die() { echo "[ERROR] $*" >&2; exit 1; }

for arg in "$@"; do
    case "${arg}" in
        -h|--help) usage; exit 0 ;;
        --list-socs) printf '%s\n' "${SUPPORT_SOCS[@]}"; exit 0 ;;
        --soc=*) SOC_VERSION="${arg#*=}" ;;
        --make_clean) safe_remove "${BUILD_PATH}"; echo "[INFO] cleaned ${BUILD_PATH}"; exit 0 ;;
        -j*) THREAD_NUM="${arg#-j}" ;;
        --package) DO_PACKAGE=true ;;
        --install) DO_PACKAGE=true; DO_INSTALL=true ;;
        --example) DO_PACKAGE=true; DO_INSTALL=true; DO_EXAMPLE=true ;;
        -a|--all) DO_PACKAGE=true; DO_INSTALL=true; DO_EXAMPLE=true ;;
        *) die "unknown option: ${arg} (see --help)" ;;
    esac
done

[[ "${SOC_VERSION}" == "ascend950" ]] || die "this DSL template supports ascend950 / dav-3510 only (got ${SOC_VERSION})"
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh first (ASCEND_HOME_PATH is unset)}"
command -v "${PYTHON_BIN}" >/dev/null || die "python interpreter not found: ${PYTHON_BIN}"
"${PYTHON_BIN}" -c "import cannbotdsl" 2>/dev/null || die \
    "cannbot-dsl is not installed for ${PYTHON_BIN}: pip install cannbot-dsl==0.8.5 (or pass PYTHON=<interpreter>)"

echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
"${PYTHON_BIN}" -c "import cannbotdsl, sys; print('[INFO] cannbot-dsl', cannbotdsl.__version__, 'at', sys.executable)"

# ---------------------------------------------------------------- 1. provider
echo "[INFO] [1/4] publish CANNBot-DSL provider"
"${PYTHON_BIN}" "${BASE_PATH}/op_dsl/publish_provider.py" --work "${BUILD_PATH}" --target "${TARGET}"
PROVIDER="$("${PYTHON_BIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['provider'])" "${BUILD_PATH}/provider.json")"
[[ -f "${PROVIDER}" ]] || die "provider not found: ${PROVIDER}"

# ---------------------------------------------------------------- 2. aclnn lib
echo "[INFO] [2/4] build ACLNN host layer (libcust_opapi.so)"
cmake -S "${BASE_PATH}" -B "${BUILD_PATH}/cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCANN_HOME="${ASCEND_HOME_PATH}" \
    -DDSL_WORK_DIR="${BUILD_PATH}" >/dev/null
cmake --build "${BUILD_PATH}/cmake" -j "${THREAD_NUM}"
LIB="${BUILD_PATH}/lib/libcust_opapi.so"
[[ -f "${LIB}" ]] || die "libcust_opapi.so was not produced"
ACLNN_API="aclnnBroadcastDsl"
nm -D --defined-only "${LIB}" | grep -q "${ACLNN_API}GetWorkspaceSize" || die "${LIB} does not export ${ACLNN_API}GetWorkspaceSize"
nm -D --defined-only "${LIB}" | grep -q " ${ACLNN_API}$" || die "${LIB} does not export ${ACLNN_API}"

# ---------------------------------------------------------------- 3. stage
echo "[INFO] [3/4] stage vendor tree"
VENDOR="${STAGE_PATH}/vendors/${VENDOR_NAME}"
safe_remove "${STAGE_PATH}"
mkdir -p "${VENDOR}/op_api/include/aclnnop" "${VENDOR}/op_api/lib" "${VENDOR}/bin" "${VENDOR}/scripts"
cp "${BASE_PATH}/op_api/aclnn_broadcast_dsl.h" "${VENDOR}/op_api/include/aclnnop/aclnn_broadcast_dsl.h"
cp "${LIB}" "${VENDOR}/op_api/lib/libcust_opapi.so"
cp "${PROVIDER}" "${VENDOR}/op_api/lib/broadcast_dsl_provider.so"
cp "${BASE_PATH}/package/set_env.bash" "${VENDOR}/bin/set_env.bash"
cp "${BASE_PATH}/package/uninstall.sh" "${VENDOR}/scripts/uninstall.sh"
chmod +x "${VENDOR}/bin/set_env.bash" "${VENDOR}/scripts/uninstall.sh"
cat > "${VENDOR}/version.info" <<VERSION
custom_opp_compiler_version=${CANN_VERSION:-9.3.0}
vendor=${VENDOR_NAME}
operator=BroadcastDsl
host_abi_version=9
VERSION
cp "${BUILD_PATH}/provider.json" "${VENDOR}/scripts/provider.json"
echo "[INFO] staged: ${VENDOR}"

# ---------------------------------------------------------------- 4. package
if [[ "${DO_PACKAGE}" == "true" ]]; then
    echo "[INFO] [4/4] package .run"
    bash "${BASE_PATH}/package/pack_run.sh" "${STAGE_PATH}" "${BUILD_PATH}/output"
    if [[ "${DO_INSTALL}" == "true" ]]; then
        safe_remove "${BUILD_PATH}/install"
        bash "${BUILD_PATH}/output/cann-ops-${VENDOR_NAME}-custom_linux-$(uname -m).run" \
            --install-path="${BUILD_PATH}/install" --quiet
    fi
else
    echo "[INFO] [4/4] package skipped (pass --package)"
fi

if [[ "${DO_EXAMPLE}" == "true" ]]; then
    echo "[INFO] run ACLNN example"
    BROADCAST_DSL_VENDOR="${BUILD_PATH}/install/vendors/${VENDOR_NAME}" bash "${BASE_PATH}/examples/run.sh"
fi

echo "[INFO] build complete: ${BUILD_PATH}"
