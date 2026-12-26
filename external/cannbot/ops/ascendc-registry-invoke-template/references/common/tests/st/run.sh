#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# ST（系统测试）：构建算子包 -> 安装 -> 运行 aclnn 示例 -> 校验 PASS。
#
set -euo pipefail

echo "[ST] build + install the operator package"
bash "${BASE_PATH}/build.sh" --install

echo "[ST] run the aclnn example against the installed package"
log="${BASE_PATH}/build/st.log"
env "${VENDOR_NAME^^}_VENDOR=${BASE_PATH}/build/install/vendors/${VENDOR_NAME}" \
    bash "${BASE_PATH}/examples/run.sh" --check-invalid | tee "${log}"

grep -q "RESULT: PASS" "${log}" || {
    echo "[ST] FAIL: aclnn example did not report PASS" >&2
    exit 1
}
echo "[ST] PASS"
