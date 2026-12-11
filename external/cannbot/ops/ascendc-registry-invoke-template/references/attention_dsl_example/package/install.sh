#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

VENDOR_NAME="attention_dsl"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT=""
QUIET=0

# Remove a directory tree without a recursive force delete (flagged as dangerous).
safe_remove() {
    local target="${1}"
    [[ -n "${target}" && -e "${target}" ]] || return 0
    find "${target}" -mindepth 1 -delete
    rmdir "${target}"
}

usage() {
  cat <<'USAGE'
AttentionDsl operator package (CANNBot-DSL kernel, ACLNN API)

  bash cann-ops-attention_dsl-custom_linux-<arch>.run [--install-path=<dir>] [--quiet]

  --install-path=<dir>  install into <dir>/vendors/attention_dsl
  --quiet               reduce output
  --help                show this help

Without --install-path the package installs into
${ASCEND_OPP_PATH}/vendors/attention_dsl, so source the CANN env script first.
After installing, activate with:

  source <install-root>/vendors/attention_dsl/bin/set_env.bash
USAGE
}

log() { [[ "${QUIET}" == "1" ]] || echo "[${VENDOR_NAME}] $*"; }

for arg in "$@"; do
  case "${arg}" in
    --install-path=*) INSTALL_ROOT="${arg#*=}" ;;
    --quiet) QUIET=1 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "[${VENDOR_NAME}] unknown argument: ${arg}" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -d "${HERE}/vendors/${VENDOR_NAME}" ]] || {
  echo "[${VENDOR_NAME}] payload missing: ${HERE}/vendors/${VENDOR_NAME}" >&2
  exit 1
}
if [[ -z "${INSTALL_ROOT}" ]]; then
  [[ -n "${ASCEND_OPP_PATH:-}" ]] || {
    echo "[${VENDOR_NAME}] ASCEND_OPP_PATH is unset; source the CANN env script or pass --install-path" >&2
    exit 1
  }
  INSTALL_ROOT="${ASCEND_OPP_PATH}"
fi
install -d "${INSTALL_ROOT}/vendors"
DEST="${INSTALL_ROOT}/vendors/${VENDOR_NAME}"

log "installing to ${DEST}"
safe_remove "${DEST}"
cp -R "${HERE}/vendors/${VENDOR_NAME}" "${INSTALL_ROOT}/vendors/"
chmod +x "${DEST}/bin/set_env.bash" "${DEST}/scripts/uninstall.sh" 2>/dev/null || true
log "installed: $(find "${DEST}" -type f | wc -l) files"
log "activate with: source ${DEST}/bin/set_env.bash"
