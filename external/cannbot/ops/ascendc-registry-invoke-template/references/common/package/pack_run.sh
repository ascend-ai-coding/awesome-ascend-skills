#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail

BASE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${1:?usage: pack_run.sh <stage_dir> <output_dir>}"
OUT="${2:?usage: pack_run.sh <stage_dir> <output_dir>}"
STAGE="$(realpath "${STAGE}")"
OUT="$(realpath -m "${OUT}")"
ARCH="$(uname -m)"
VENDOR_NAME="${3:?missing vendor name}"
PKG_NAME="cann-ops-${VENDOR_NAME}-custom_linux-${ARCH}"
TARGET="${OUT}/${PKG_NAME}.run"
mkdir -p "${OUT}"

sed "s/@VENDOR@/${VENDOR_NAME}/g" "${BASE_PATH}/package/install.sh" > "${STAGE}/install.sh"
chmod +x "${STAGE}/install.sh"

TMP="$(mktemp -d)"
trap 'find "${TMP}" -mindepth 1 -delete; rmdir "${TMP}"' EXIT
tar --sort=name --mtime="@0" --owner=0 --group=0 --numeric-owner -cf - -C "${STAGE}" . \
  | gzip -n -9 > "${TMP}/payload.tar.gz"

{
  cat <<'STUB'
#!/bin/bash
# Self-extracting operator package: (CANNBot-DSL kernel, ACLNN API).
set -euo pipefail
MARKER="__DSL_ARCHIVE_BELOW__"
for arg in "$@"; do
  case "${arg}" in
    --help|-h) echo "usage: $0 [--install-path=<dir>] [--quiet]"; exit 0 ;;
  esac
done
ARCHIVE_LINE="$(awk -v m="${MARKER}" '$0 == m { print NR + 1; exit 0 }' "$0")"
TMPDIR="$(mktemp -d /tmp/dsl_pkg.XXXXXX)"
trap 'find "${TMPDIR}" -mindepth 1 -delete; rmdir "${TMPDIR}"' EXIT
tail -n +"${ARCHIVE_LINE}" "$0" | tar xzf - -C "${TMPDIR}"
bash "${TMPDIR}/install.sh" "$@"
exit 0
STUB
  echo "__DSL_ARCHIVE_BELOW__"
  cat "${TMP}/payload.tar.gz"
} > "${TARGET}"
chmod +x "${TARGET}"
echo "package: ${TARGET} ($(stat -c%s "${TARGET}") bytes)"
