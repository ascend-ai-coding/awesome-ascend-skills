#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

# Remove a directory tree without a recursive force delete (flagged as dangerous).
safe_remove() {
    local target="${1}"
    [[ -n "${target}" && -e "${target}" ]] || return 0
    find "${target}" -mindepth 1 -delete
    rmdir "${target}"
}

vendor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[attention_dsl] uninstall target: ${vendor_dir}"
case "${vendor_dir}" in
  */vendors/attention_dsl) ;;
  *)
    echo "[attention_dsl] refusing: not an attention_dsl vendor directory" >&2
    exit 1
    ;;
esac
if [[ ! -d "${vendor_dir}" ]]; then
  echo "[attention_dsl] nothing to remove"
  exit 0
fi
safe_remove "${vendor_dir}"
echo "[attention_dsl] removed ${vendor_dir}"
