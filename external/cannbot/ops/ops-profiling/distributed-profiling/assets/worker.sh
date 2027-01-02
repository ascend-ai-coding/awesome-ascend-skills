#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set -eu
[[ "${LD_PRELOAD:-}" == *libmsopprof_injection.so* ]] || { echo "missing profiler preload"; exit 85; }
if [[ -n "${PIPE_EXPECT_INJECTION:-}" ]]; then
    found=0
    while read -r addr perms offset dev inode lib; do
        [[ "${lib##*/}" == libmsopprof_injection.so ]] || continue
        [[ "$lib" -ef "$PIPE_EXPECT_INJECTION" ]] || { echo "unexpected injection library: $lib"; exit 86; }
        if [[ $found == 0 ]]; then echo "pipe injection: $lib" >&2; fi
        found=1
    done < /proc/self/maps
    [[ "$found" == 1 ]] || { echo "injection not mapped by launcher"; exit 86; }
fi
# The same executable can serve different virtual environments.
python_bin=$(type -P python3) || { echo "missing python3" >&2; exit 86; }
expected=${PIPE_EXPECT_PYTHON:?missing control interpreter}
if [[ "$python_bin" != /* || ! "$python_bin" -ef "$expected" || ! "${python_bin%/*}" -ef "${expected%/*}" ]]; then
    echo "unexpected Python interpreter: $python_bin" >&2
    exit 86
fi
export LD_PRELOAD="$PWD/probe.so:$LD_PRELOAD"
if [[ -n "${PIPE_BIU_MASK:-}" ]]; then
    [[ -r "$PWD/channels.so" ]] || { echo "missing BIU selector"; exit 85; }
    export LD_PRELOAD="$PWD/channels.so:$LD_PRELOAD"
fi
# Keep interpreter flags separate from worker arguments.
case "${1:-}" in
    -m)
        module=${2:?missing worker module}
        [[ "$module" =~ ^[[:alnum:]_]+(\.[[:alnum:]_]+)*$ ]] || exit 2
        ;;
    /*)
        [[ -f "$1" ]] || exit 2
        set -- -- "$@"
        ;;
    *)
        echo "expected an absolute worker script or -m module" >&2
        exit 2
        ;;
esac

# Some launchers stop only the wrapper PID. Keep the worker under supervision
# even when the stop request arrives between spawning it and recording $!.
worker_pid=
stopping=0
stop_worker() {
    stopping=1
    if [[ -n "$worker_pid" ]]; then
        trap '' TERM INT HUP
        kill -TERM "$worker_pid" 2>/dev/null || true
        # Reap the child and preserve the exit status from its signal handler.
        wait "$worker_pid" || exit "$?"
        exit 0
    fi
}
trap stop_worker TERM INT HUP
"$python_bin" -u "$@" <&0 &
worker_pid=$!
if (( stopping )); then stop_worker; fi

wait "$worker_pid"
