# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""reduce_dsl: y[m] = sum_n x[m, n] for a 2D float32 tensor (row-wise reduce).

Reduction pattern: the block keeps a 64-lane vector accumulator in UB, adds every
tile zero-padded with ``reg.vselect`` and accumulated with a full-lane ``reg.vadd``, then reduces once per row with
``reg.vreduce_sum`` (binary-tree sum in a vector register). The row result is
written back with ``mem_copy`` so no scalar UB readback is on the data path.

Constraint: N >= 64 (one vector register) so the first tile is always full.
"""

__all__ = ["reduce_dsl", "build_program", "ReduceDslBlocks"]

import os

import torch
import torch_npu  # noqa: F401  # registers the Ascend NPU backend for torch

import cannbotdsl as cbd
from cannbotdsl import aot, dtypes, reg, vf
from cannbotdsl import (
    Buffer,
    MemLoc,
    make_layout,
    mem_copy,
    get_block_idx,
    get_block_num,
)

# 64 float32 elements fit one 256-byte vector register.
TILE = 64
# Fixed AOT launch shape; 28 is valid on the 28-AIV 950PR and the 32-AIV 950DT part.
ReduceDslBlocks = int(os.environ.get("REDUCE_DSL_BLOCKS", "28"))


@cbd.kernel
def _reduce_dsl_kernel(x, y):
    block = get_block_idx()
    blocks = get_block_num()
    rows = x.shape[0]
    cols = x.shape[1]
    tile_count = (cols + TILE - 1) // TILE
    x_ub = Buffer(MemLoc.UB, x.dtype, make_layout((1, TILE)))
    acc_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
    res_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1,)))
    for row in cbd.range(block, rows, blocks):
        # first tile: zero-pad the lanes beyond `cols` (N < TILE is not expected,
        # but the tail tile of a row is handled the same way inside the loop)
        mem_copy(x_ub, cbd.tile_slice(x, (1, TILE), (row, 0)))
        with vf(mode="simd"):
            mask, _ = reg.update_mask(min(TILE, cols), elem_bits=32)
            first = reg.vselect(
                reg.vload(x_ub, 0), reg.vdups(0.0, dtypes.float32), cond_mask=mask
            )
            reg.vstore(acc_ub, 0, first, mask=reg.full_mask())
        for tile in cbd.range(1, tile_count):
            x_tile = cbd.tile_slice(x, (1, TILE), (row, tile))
            valid = x_tile.shape[1]
            mem_copy(x_ub[0:1, 0:valid], x_tile)
            # `vadd` zeroes the lanes its mask excludes, so the tail tile is
            # zero-padded with `vselect` before a full-lane accumulate.
            with vf(mode="simd"):
                mask, _ = reg.update_mask(valid, elem_bits=32)
                part = reg.vselect(
                    reg.vload(x_ub, 0), reg.vdups(0.0, dtypes.float32), cond_mask=mask
                )
                merged = reg.vadd(reg.vload(acc_ub, 0), part, mask=reg.full_mask())
                reg.vstore(acc_ub, 0, merged, mask=reg.full_mask())
        with vf(mode="simd"):
            total = reg.vreduce_sum(reg.vload(acc_ub, 0), mask=reg.full_mask())
            reg.vstore_first(res_ub, 0, total)
        mem_copy(cbd.tile_slice(y, (1,), (row,)), res_ub)


@cbd.host
def _launch(x, y):
    _reduce_dsl_kernel[ReduceDslBlocks](x, y)


def build_program():
    rows = cbd.Dim("M", min=1, max=1024)
    cols = cbd.Dim("N", min=64, max=8192)
    return cbd.compile(
        _launch,
        cbd.TensorSpec((rows, cols), dtypes.float32),
        cbd.TensorSpec((rows,), dtypes.float32),
    )


def reduce_dsl(x):
    """Row-wise sum of a 2D float32 NPU tensor (JIT entry used for verification)."""
    y = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _launch(x, y)
    return y


@aot.export("ReduceDsl")
def _publish_reduce_dsl():
    program = build_program()
    program.close()
