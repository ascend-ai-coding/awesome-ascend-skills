#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OP_PKG:?set OP_PKG to the installed vendor dir (…/vendors/broadcast_dsl)}"
: "${TTK_REPO:?set TTK_REPO to the ops-test-kit checkout (git clone https://gitcode.com/cann/ops-test-kit.git)}"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "source the CANN env script first (e.g. source /usr/local/Ascend/ascend-toolkit/set_env.sh)" >&2
    exit 1
fi
if [[ ! -d "${TTK_REPO}/ttk" ]]; then
    echo "ops-test-kit checkout not found: ${TTK_REPO} (set TTK_REPO)" >&2
    exit 1
fi

export PYTHONPATH="${TTK_REPO}:${PYTHONPATH:-}"
export ASCEND_CUSTOM_OPP_PATH="${OP_PKG}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"

cd "${TTK_REPO}"
python3 -m ttk aclnn -i "${HERE}/cases.csv" --plugin "${HERE}/golden.py" "$@"
