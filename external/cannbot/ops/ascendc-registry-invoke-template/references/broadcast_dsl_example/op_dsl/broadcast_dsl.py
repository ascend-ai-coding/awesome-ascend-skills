# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""broadcast_dsl: CANNBot-DSL kernel + OpKit ACLNN entry.

The device kernel is written in CANNBot-DSL.  The `@opkit.aclnn` entry below is
the single source of the ACLNN contract: OpKit lowers its asserts, output
allocation and `Owner().run(...)` call into the generated ACLNN Host sources
(`op_api/`, `op_host/`) and publishes the device binary that the generated Host
code launches.  Calling the entry from Python still executes it (JIT path; import torch_npu first).

Verified environment: Ascend 950PR/950DT (dav-3510), CANN 9.3.0,
cannbot-dsl 0.8.3+/opkit 0.8.3+.
"""

from __future__ import annotations

import os

import torch

# NOTE: this module deliberately does not import torch_npu.  OpKit collects the
# sources with symbolic `torch` declarations and never executes the entry body,
# so a real torch_npu import here would break publication.  Import torch_npu in
# the caller before using the entry from Python (JIT verification path).

import cannbotdsl as cbd
from cannbotdsl import aot, dtypes, simt, vf
from cannbotdsl import (
    Buffer,
    MemLoc,
    get_block_idx,
    get_block_num,
    get_platform_info,
    make_layout,
    mem_copy,
)
import opkit

TILE = 8192
THREADS = 256
# The build setting is a cap. Platform capacity is resolved per invocation.
BroadcastDslBlockLimit = int(os.environ.get("BROADCAST_DSL_BLOCKS", "28"))
if BroadcastDslBlockLimit < 1:
    raise ValueError("BROADCAST_DSL_BLOCKS must be positive")
BROADCAST_DSL_MAX_ROWS = 1024
BROADCAST_DSL_MAX_COLS = 16384


@cbd.kernel
def _broadcast_dsl_kernel(x, bias, y):
    block = get_block_idx()
    blocks = get_block_num()
    rows = x.shape[0]
    cols = x.shape[1]
    tile_count = (cols + TILE - 1) // TILE
    x_ub = Buffer(MemLoc.UB, x.dtype, make_layout((1, TILE)))
    b_ub = Buffer(MemLoc.UB, bias.dtype, make_layout((TILE,)))
    y_ub = Buffer(MemLoc.UB, y.dtype, make_layout((1, TILE)))
    for row in cbd.range(block, rows, blocks):
        for tile in cbd.range(tile_count):
            col = tile * TILE
            valid = min(TILE, cols - col)
            x_tile = cbd.tile_slice(x, (1, TILE), (row, tile))
            b_tile = cbd.tile_slice(bias, (TILE,), (tile,))
            mem_copy(x_ub[0:1, 0:valid], x_tile)
            mem_copy(b_ub[0:valid], b_tile)
            with vf(mode="simt", thread=THREADS):
                thread = simt.thread_idx()[0]
                count = dtypes.int32(valid)
                for index in range(thread, count, THREADS):
                    y_ub[0, index] = x_ub[0, index] + b_ub[index]
            mem_copy(cbd.tile_slice(y, (1, TILE), (row, tile)), y_ub[0:1, 0:valid])


class BroadcastDsl:
    """Stateless owner; OpKit resolves `BroadcastDsl().run(...)` to this @host method."""

    @cbd.host
    def run(self, x, bias, y, block_num: int):
        _broadcast_dsl_kernel[block_num](x, bias, y)


def build_program():
    rows = cbd.Dim("M", min=1, max=BROADCAST_DSL_MAX_ROWS)
    cols = cbd.Dim("N", min=1, max=BROADCAST_DSL_MAX_COLS)
    spec = cbd.TensorSpec((rows, cols), dtypes.float32)
    return cbd.compile(
        BroadcastDsl().run,
        spec,
        cbd.TensorSpec((cols,), dtypes.float32),
        spec,
        dtypes.int64,
    )


@aot.export("BroadcastDsl")
def _publish_broadcast_dsl():
    program = build_program()
    program.close()


@opkit.aclnn("BroadcastDsl")
def broadcast_dsl(x: torch.Tensor, bias: torch.Tensor):
    assert x.dtype == torch.float32 and bias.dtype == torch.float32
    assert x.ndim == 2 and bias.ndim == 1
    assert x.is_contiguous() and bias.is_contiguous()
    assert x.shape[0] >= 1 and x.shape[0] <= BROADCAST_DSL_MAX_ROWS
    assert x.shape[1] >= 1 and x.shape[1] <= BROADCAST_DSL_MAX_COLS
    assert bias.shape[0] == x.shape[1]
    y = torch.empty_like(x)
    # A named view makes OpKit compare the caller's output stride and storage
    # offset as well as shape and dtype. A bare allocation can elide those checks.
    y = y.view(y.shape)
    block_num = min(get_platform_info().vector_core_num, BroadcastDslBlockLimit)
    assert block_num > 0
    BroadcastDsl().run(x, bias, y, block_num)
    return y
