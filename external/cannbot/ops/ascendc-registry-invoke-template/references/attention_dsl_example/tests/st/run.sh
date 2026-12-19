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
# DSL 工程的 Host 侧没有可单独 UT 的 tiling/infershape 单元（设备逻辑在
# op_dsl/attention_dsl.py，由 cannbot-dsl 编译），因此以端到端 ST 作为验收。
set -euo pipefail

BASE_PATH="$(cd "$(dirname "$0")/../.." && pwd)"
echo "[ST] build + install the operator package"
bash "${BASE_PATH}/build.sh" --install

echo "[ST] run the aclnn example against the installed package"
ATTENTION_DSL_VENDOR="${BASE_PATH}/build/install/vendors/attention_dsl" bash "${BASE_PATH}/examples/run.sh" | tee /tmp/attention_dsl_st.log

grep -q "RESULT: PASS" /tmp/attention_dsl_st.log || {
    echo "[ST] FAIL: aclnn example did not report PASS" >&2
    exit 1
}
echo "[ST] PASS"
