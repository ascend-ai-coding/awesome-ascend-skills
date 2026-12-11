# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""add_dsl: y = x1 + x2 for equal-shaped, contiguous float32 ND tensors.

The device kernel is written in CANNBot-DSL (SIMT elementwise). This file is the
only place that contains device logic: the ACLNN host layer in `op_api/` calls
the AOT-published provider built from this source.

Verified environment: Ascend 950PR/950DT (dav-3510), CANN 9.3.0, cannbot-dsl 0.8.5.
"""

__all__ = ["add_dsl", "build_program", "AddDslBlocks", "AddDslMaxElements"]

import os

import torch
import torch_npu  # noqa: F401  # registers the Ascend NPU backend for torch

import cannbotdsl as cbd
from cannbotdsl import aot, dtypes, simt, vf
from cannbotdsl import (
    MemLoc,
    Buffer,
    make_layout,
    mem_copy,
    get_block_idx,
    get_block_num,
)

# 64 float32 elements fit one 256-byte vector register.
TILE = 8192
THREADS = 256
# Launch shape is fixed when the program is compiled. 28 is the Ascend 950PR AIV
# count and is also accepted by the 32-AIV 950DT part; override for a custom part.
AddDslBlocks = int(os.environ.get("ADD_DSL_BLOCKS", "28"))
# Declared dynamic element-count range of the compiled program.
AddDslMaxElements = 16 * 1024 * 1024


@cbd.kernel
def _add_dsl_kernel(x1, x2, y):
    block = get_block_idx()
    blocks = get_block_num()
    element_count = x1.shape[0]
    tile_count = (element_count + TILE - 1) // TILE
    x1_ub = Buffer(MemLoc.UB, x1.dtype, make_layout((TILE,)))
    x2_ub = Buffer(MemLoc.UB, x2.dtype, make_layout((TILE,)))
    y_ub = Buffer(MemLoc.UB, y.dtype, make_layout((TILE,)))
    for tile in cbd.range(block, tile_count, blocks):
        x1_tile = cbd.tile_slice(x1, (TILE,), (tile,))
        x2_tile = cbd.tile_slice(x2, (TILE,), (tile,))
        y_tile = cbd.tile_slice(y, (TILE,), (tile,))
        valid = x1_tile.shape[0]
        mem_copy(x1_ub[0:valid], x1_tile)
        mem_copy(x2_ub[0:valid], x2_tile)
        with vf(mode="simt", thread=THREADS):
            thread = simt.thread_idx()[0]
            count = dtypes.int32(valid)
            for index in range(thread, count, THREADS):
                y_ub[index] = x1_ub[index] + x2_ub[index]
        mem_copy(y_tile, y_ub[0:valid])


@cbd.host
def _launch(x1, x2, y):
    _add_dsl_kernel[AddDslBlocks](x1, x2, y)


def _spec(element_dtype):
    length = cbd.Dim("N", min=1, max=AddDslMaxElements)
    return cbd.TensorSpec((length,), element_dtype)


def build_program(element_dtype=dtypes.float32):
    """Compile the dynamic-N program for one dtype (JIT path / AOT build entry)."""
    spec = _spec(element_dtype)
    return cbd.compile(_launch, spec, spec, spec)


def add_dsl(x1, x2):
    """Add two equal-shaped float32 NPU tensors (JIT entry used for verification)."""
    out = torch.empty_like(x1)
    _launch(x1.view(-1), x2.view(-1), out.view(-1))
    return out


@aot.export("AddDsl")
def _publish_add_dsl():
    program = build_program(dtypes.float32)
    program.close()
