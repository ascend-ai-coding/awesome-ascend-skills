#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# Package a committed Python worker and the pinned runtime in a new job directory.
set -euo pipefail
umask 077
skill=$(cd "$(dirname "$0")/.." && pwd)
repo=${1:?operator checkout}
dst=${2:?new directory outside checkout}
rev=${3:?operator revision}
shift 3
(( $# )) || { echo "provide the operator sources and dependencies to archive" >&2; exit 2; }
commit=$(git -C "$repo" rev-parse --verify --end-of-options "$rev^{commit}")
mkdir "$dst"
git -C "$repo" archive "$commit" -- "$@" | tar -xf - -C "$dst"
mkdir "$dst/pipe_runtime"
cp -R "$skill/assets" "$skill/scripts" "$dst/pipe_runtime/"
printf '%s\n' "$commit" > "$dst/source.commit"
