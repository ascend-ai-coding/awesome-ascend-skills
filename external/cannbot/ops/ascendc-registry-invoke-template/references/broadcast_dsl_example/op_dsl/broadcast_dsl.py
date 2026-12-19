# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""broadcast_dsl: y[m, n] = x[m, n] + bias[n] for float32 tensors.

Broadcast pattern: the row-sized ``bias`` tile is loaded once per column tile and
reused across all rows owned by the block, so the second operand is read from GM
once per tile instead of once per row.
"""

__all__ = ["broadcast_dsl", "build_program", "BroadcastDslBlocks"]

import os

import torch
import torch_npu  # noqa: F401

import cannbotdsl as cbd
from cannbotdsl import aot, dtypes, simt, vf
from cannbotdsl import (
    Buffer,
    MemLoc,
    make_layout,
    mem_copy,
    get_block_idx,
    get_block_num,
)

TILE = 8192
THREADS = 256
BroadcastDslBlocks = int(os.environ.get("BROADCAST_DSL_BLOCKS", "28"))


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


@cbd.host
def _launch(x, bias, y):
    _broadcast_dsl_kernel[BroadcastDslBlocks](x, bias, y)


def build_program():
    rows = cbd.Dim("M", min=1, max=1024)
    cols = cbd.Dim("N", min=1, max=16384)
    spec = cbd.TensorSpec((rows, cols), dtypes.float32)
    return cbd.compile(_launch, spec, cbd.TensorSpec((cols,), dtypes.float32), spec)


def broadcast_dsl(x, bias):
    """Add a (N,) bias to every row of a (M, N) float32 NPU tensor (JIT entry)."""
    y = torch.empty_like(x)
    _launch(x, bias, y)
    return y


@aot.export("BroadcastDsl")
def _publish_broadcast_dsl():
    program = build_program()
    program.close()
