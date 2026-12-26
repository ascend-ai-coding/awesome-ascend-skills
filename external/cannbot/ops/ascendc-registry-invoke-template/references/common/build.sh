#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# CANNBot-DSL operator project build script (OpKit publication).
#
#   1. common/publish_opkit.py  -> opkit.build: ACLNN Host sources + device .o
#   2. CMake                    -> libcust_opapi.so from the generated package
#   3. common/stage_vendor.py   -> vendors/<operator>/ (op_api + op_impl kernel index)
#   4. optional .run packaging / installation / aclnn example
set -euo pipefail


BUILD_PATH="${BASE_PATH}/build"
STAGE_PATH="${BUILD_PATH}/stage"
SUPPORT_SOCS=("ascend950")
SOC_VERSION="ascend950"
TARGET="dav-3510"
THREAD_NUM="$(nproc 2>/dev/null || echo 8)"
if [ "${THREAD_NUM}" -gt 8 ]; then THREAD_NUM=8; fi
PYTHON_BIN="${PYTHON:-python3}"
DO_PACKAGE=false
DO_INSTALL=false
DO_EXAMPLE=false

safe_remove() {
    local target="${1}"
    [[ -n "${target}" && -e "${target}" ]] || return 0
    find "${target}" -mindepth 1 -delete
    rmdir "${target}"
}

usage() {
    cat <<USAGE
Build script for the CANNBot-DSL ${OPERATOR} operator project (OpKit)

Usage: bash build.sh [OPTIONS]

Options:
  -h, --help              Print this help message
  --list-socs             List supported SoC versions
  --soc=soc_version       Target SoC (only ascend950 / dav-3510 is supported)
  -j[n]                   Compile thread nums, default is min(nproc, 8)
  --make_clean            Clean build artifacts
  --package               Build a self-extracting .run package under build/output/
  --install               Install the package under build/install/ (implies --package)
  --example               Build and run the ACLNN example (implies --install)
  -a, --all               --package --install --example

Environment:
  ASCEND_HOME_PATH        CANN install root (source the CANN set_env.sh first)
  PYTHON                  Python interpreter that imports cannbotdsl + opkit
  NLOHMANN_JSON_INCLUDE_DIR  Directory containing nlohmann/json.hpp (auto-detected)
  CANNBOT_OPKIT_OPT       opkit-opt executable override
  ${VENDOR_NAME^^}_BLOCKS          Cap runtime vector blocks (positive, default 28)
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
"${PYTHON_BIN}" -c "import cannbotdsl, opkit" 2>/dev/null || die \
    "cannbot-dsl/opkit are not installed for ${PYTHON_BIN}: source the matching CANN set_env.sh and pass PYTHON=<interpreter> with the bundled OpKit"

# CANN_ROOT must expose include/ and lib64/ for the OpKit runtime.
CANN_ROOT="${ASCEND_HOME_PATH}/x86_64-linux"
[ -d "${CANN_ROOT}/include" ] || CANN_ROOT="${ASCEND_HOME_PATH}"
OPBASE_INCLUDE_DIR="${CANN_ROOT}/include/aclnn"
OPBASE_LIBRARY="${CANN_ROOT}/lib64/libnnopbase.so"
[ -f "${OPBASE_INCLUDE_DIR}/opdev/direct_invoke_task.h" ] || \
    die "opdev/direct_invoke_task.h not found under ${OPBASE_INCLUDE_DIR} (DirectInvoke opbase required)"
[ -f "${OPBASE_LIBRARY}" ] || die "libnnopbase.so not found at ${OPBASE_LIBRARY}"

JSON_INCLUDE_DIR="${NLOHMANN_JSON_INCLUDE_DIR:-}"
if [ -z "${JSON_INCLUDE_DIR}" ]; then
    for candidate in \
        "${ASCEND_HOME_PATH}/python/site-packages/pypto/lib/framework/3rd/include" \
        "${ASCEND_HOME_PATH}/include"; do
        if [ -f "${candidate}/nlohmann/json.hpp" ]; then
            JSON_INCLUDE_DIR="${candidate}"
            break
        fi
    done
fi
[ -n "${JSON_INCLUDE_DIR}" ] || die "nlohmann/json.hpp not found; set NLOHMANN_JSON_INCLUDE_DIR"

echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
"${PYTHON_BIN}" -c "import cannbotdsl, opkit, sys; print('[INFO] cannbot-dsl', cannbotdsl.__version__, '/ opkit', opkit.__version__, 'at', sys.executable)"

# ---------------------------------------------------------------- 1. package
echo "[INFO] [1/4] publish OpKit package"
"${PYTHON_BIN}" "${COMMON_DIR}/publish_opkit.py" \
    --source "${BASE_PATH}/op_dsl/${VENDOR_NAME}.py" --operator "${OPERATOR}" \
    --work "${BUILD_PATH}" --target "${TARGET}"

# ---------------------------------------------------------------- 2. aclnn lib
echo "[INFO] [2/4] build libcust_opapi.so from the generated ACLNN sources"
cmake -S "${COMMON_DIR}" -DDSL_OPERATOR="${OPERATOR}" -DDSL_MODULE="${VENDOR_NAME}" -B "${BUILD_PATH}/cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DDSL_WORK_DIR="${BUILD_PATH}" \
    -DCANN_ROOT="${CANN_ROOT}" \
    -DOPBASE_INCLUDE_DIR="${OPBASE_INCLUDE_DIR}" \
    -DOPBASE_LIBRARY="${OPBASE_LIBRARY}" \
    -DNLOHMANN_JSON_INCLUDE_DIR="${JSON_INCLUDE_DIR}" >/dev/null
cmake --build "${BUILD_PATH}/cmake" -j "${THREAD_NUM}"
LIB="${BUILD_PATH}/lib/libcust_opapi.so"
[[ -f "${LIB}" ]] || die "libcust_opapi.so was not produced"
ACLNN_API="aclnn${OPERATOR}"
nm -D --defined-only "${LIB}" | grep -q "${ACLNN_API}GetWorkspaceSize" || die "${LIB} does not export ${ACLNN_API}GetWorkspaceSize"
nm -D --defined-only "${LIB}" | grep -q " ${ACLNN_API}$" || die "${LIB} does not export ${ACLNN_API}"

# ---------------------------------------------------------------- 3. stage
echo "[INFO] [3/4] stage vendor tree"
VENDOR="${STAGE_PATH}/vendors/${VENDOR_NAME}"
safe_remove "${STAGE_PATH}"
mkdir -p "${VENDOR}/bin" "${VENDOR}/scripts"
"${PYTHON_BIN}" "${COMMON_DIR}/stage_vendor.py" \
    --package "${BUILD_PATH}/opkit" --vendor "${VENDOR}" --lib "${LIB}" --soc "${SOC_VERSION}"
cp "${COMMON_DIR}/package/set_env.bash" "${VENDOR}/bin/set_env.bash"
sed "s/@VENDOR@/${VENDOR_NAME}/g" "${COMMON_DIR}/package/uninstall.sh" > "${VENDOR}/scripts/uninstall.sh"
chmod +x "${VENDOR}/bin/set_env.bash" "${VENDOR}/scripts/uninstall.sh"
cat > "${VENDOR}/version.info" <<VERSION
custom_opp_compiler_version=${CANN_VERSION:-9.3.0}
vendor=${VENDOR_NAME}
operator=${OPERATOR}
device_abi_version=1
VERSION
echo "[INFO] staged: ${VENDOR}"

# ---------------------------------------------------------------- 4. package
if [[ "${DO_PACKAGE}" == "true" ]]; then
    echo "[INFO] [4/4] package .run"
    bash "${COMMON_DIR}/package/pack_run.sh" "${STAGE_PATH}" "${BUILD_PATH}/output" "${VENDOR_NAME}"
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
    env "${VENDOR_NAME^^}_VENDOR=${BUILD_PATH}/install/vendors/${VENDOR_NAME}" bash "${BASE_PATH}/examples/run.sh"
fi

echo "[INFO] build complete: ${BUILD_PATH}"
