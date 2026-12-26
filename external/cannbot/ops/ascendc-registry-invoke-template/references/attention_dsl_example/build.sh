#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
BASE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_DIR="${BASE_PATH}/common"
if [[ ! -d "${COMMON_DIR}" ]]; then
    COMMON_DIR="${BASE_PATH}/../common"
fi
VENDOR_NAME="attention_dsl"
OPERATOR="AttentionDsl"

case "${1:-}" in
    --run-st) shift; source "${COMMON_DIR}/tests/st/run.sh" ;;
    --run-ttk) shift; source "${COMMON_DIR}/tests/ttk/run.sh" ;;
    --run-example) shift; source "${COMMON_DIR}/examples/run.sh" ;;
    *) source "${COMMON_DIR}/build.sh" ;;
esac
