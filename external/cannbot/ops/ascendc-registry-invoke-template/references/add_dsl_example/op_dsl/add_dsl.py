# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""add_dsl: CANNBot-DSL kernel + OpKit ACLNN entry.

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
AddDslBlockLimit = int(os.environ.get("ADD_DSL_BLOCKS", "28"))
if AddDslBlockLimit < 1:
    raise ValueError("ADD_DSL_BLOCKS must be positive")
# Declared dynamic element-count upper bound of the compiled program (16Mi).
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


class AddDsl:
    """Stateless owner; OpKit resolves `AddDsl().run(...)` to this @host method."""

    @cbd.host
    def run(self, x1, x2, y, block_num: int):
        _add_dsl_kernel[block_num](x1, x2, y)


def build_program():
    length = cbd.Dim("N", min=1, max=AddDslMaxElements)
    spec = cbd.TensorSpec((length,), dtypes.float32)
    return cbd.compile(AddDsl().run, spec, spec, spec, dtypes.int64)


@aot.export("AddDsl")
def _publish_add_dsl():
    program = build_program()
    program.close()


@opkit.aclnn("AddDsl")
def add_dsl(x1: torch.Tensor, x2: torch.Tensor):
    assert x1.dtype == torch.float32 and x2.dtype == torch.float32
    assert x1.shape == x2.shape
    assert x1.is_contiguous() and x2.is_contiguous()
    assert x1.numel() >= 1 and x1.numel() <= AddDslMaxElements
    out = torch.empty_like(x1)
    # A named view makes OpKit compare the caller's output stride and storage
    # offset as well as shape and dtype. A bare allocation can elide those checks.
    out = out.view(out.shape)
    block_num = min(get_platform_info().vector_core_num, AddDslBlockLimit)
    assert block_num > 0
    AddDsl().run(x1.flatten(), x2.flatten(), out.flatten(), block_num)
    return out
