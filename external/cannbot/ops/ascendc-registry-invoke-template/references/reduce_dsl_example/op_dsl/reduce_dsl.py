# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""reduce_dsl: CANNBot-DSL kernel + OpKit ACLNN entry.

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

from cannbotdsl import reg

TILE = 64
# The build setting is a cap. Platform capacity is resolved per invocation.
ReduceDslBlockLimit = int(os.environ.get("REDUCE_DSL_BLOCKS", "28"))
if ReduceDslBlockLimit < 1:
    raise ValueError("REDUCE_DSL_BLOCKS must be positive")
REDUCE_DSL_MAX_ROWS = 1024
REDUCE_DSL_MIN_COLS = 64
REDUCE_DSL_MAX_COLS = 8192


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
        mem_copy(x_ub, cbd.tile_slice(x, (1, TILE), (row, 0)))
        with vf(mode="simd"):
            mask, _ = reg.update_mask(min(TILE, cols), elem_bits=32)
            first = reg.vselect(
                reg.vload(x_ub, 0), reg.vdups(0.0, dtypes.float32), cond_mask=mask
            )
            reg.vstore(acc_ub, 0, first, mask=reg.create_mask())
        for tile in cbd.range(1, tile_count):
            x_tile = cbd.tile_slice(x, (1, TILE), (row, tile))
            valid = x_tile.shape[1]
            mem_copy(x_ub[0:1, 0:valid], x_tile)
            with vf(mode="simd"):
                mask, _ = reg.update_mask(valid, elem_bits=32)
                part = reg.vselect(
                    reg.vload(x_ub, 0), reg.vdups(0.0, dtypes.float32), cond_mask=mask
                )
                merged = reg.vadd(reg.vload(acc_ub, 0), part, mask=reg.create_mask())
                reg.vstore(acc_ub, 0, merged, mask=reg.create_mask())
        with vf(mode="simd"):
            total = reg.vreduce_sum(reg.vload(acc_ub, 0), mask=reg.create_mask())
            reg.vstore_first(res_ub, 0, total)
        mem_copy(cbd.tile_slice(y, (1,), (row,)), res_ub)


class ReduceDsl:
    """Stateless owner; OpKit resolves `ReduceDsl().run(...)` to this @host method."""

    @cbd.host
    def run(self, x, y, block_num: int):
        _reduce_dsl_kernel[block_num](x, y)


def build_program():
    rows = cbd.Dim("M", min=1, max=REDUCE_DSL_MAX_ROWS)
    cols = cbd.Dim("N", min=REDUCE_DSL_MIN_COLS, max=REDUCE_DSL_MAX_COLS)
    return cbd.compile(
        ReduceDsl().run,
        cbd.TensorSpec((rows, cols), dtypes.float32),
        cbd.TensorSpec((rows,), dtypes.float32),
        dtypes.int64,
    )


@aot.export("ReduceDsl")
def _publish_reduce_dsl():
    program = build_program()
    program.close()


@opkit.aclnn("ReduceDsl")
def reduce_dsl(x: torch.Tensor):
    assert x.dtype == torch.float32
    assert x.ndim == 2
    assert x.is_contiguous()
    assert x.shape[0] >= 1 and x.shape[0] <= REDUCE_DSL_MAX_ROWS
    assert x.shape[1] >= REDUCE_DSL_MIN_COLS and x.shape[1] <= REDUCE_DSL_MAX_COLS
    y = torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)
    # A named view makes OpKit compare the caller's output stride and storage
    # offset as well as shape and dtype. A bare allocation can elide those checks.
    y = y.view(y.shape)
    block_num = min(get_platform_info().vector_core_num, ReduceDslBlockLimit)
    assert block_num > 0
    ReduceDsl().run(x, y, block_num)
    return y
