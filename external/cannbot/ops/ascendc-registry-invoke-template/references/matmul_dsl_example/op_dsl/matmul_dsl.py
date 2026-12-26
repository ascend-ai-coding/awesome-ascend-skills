# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""matmul_dsl: CANNBot-DSL kernel + OpKit ACLNN entry.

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

SIZE = 64
THREADS = 64
# The build setting is a cap. Platform capacity is resolved per invocation.
MatmulDslBlockLimit = int(os.environ.get("MATMUL_DSL_BLOCKS", "28"))
if MatmulDslBlockLimit < 1:
    raise ValueError("MATMUL_DSL_BLOCKS must be positive")


@cbd.kernel
def _matmul_dsl_kernel(a, b, c):
    block = get_block_idx()
    blocks = get_block_num()
    b_ub = Buffer(MemLoc.UB, b.dtype, make_layout((SIZE, SIZE)))
    a_ub = Buffer(MemLoc.UB, a.dtype, make_layout((1, SIZE)))
    c_ub = Buffer(MemLoc.UB, c.dtype, make_layout((1, SIZE)))
    mem_copy(b_ub, b)
    for row in cbd.range(block, SIZE, blocks):
        mem_copy(a_ub, cbd.tile_slice(a, (1, SIZE), (row, 0)))
        with vf(mode="simt", thread=THREADS):
            thread = simt.thread_idx()[0]
            for col in range(thread, SIZE, THREADS):
                acc = 0.0
                for k in range(SIZE):
                    acc = acc + a_ub[0, k] * b_ub[k, col]
                c_ub[0, col] = acc
        mem_copy(cbd.tile_slice(c, (1, SIZE), (row, 0)), c_ub)


class MatmulDsl:
    """Stateless owner; OpKit resolves `MatmulDsl().run(...)` to this @host method."""

    @cbd.host
    def run(self, a, b, c, block_num: int):
        _matmul_dsl_kernel[block_num](a, b, c)


def build_program():
    spec = cbd.TensorSpec((SIZE, SIZE), dtypes.float32)
    return cbd.compile(MatmulDsl().run, spec, spec, spec, dtypes.int64)


@aot.export("MatmulDsl")
def _publish_matmul_dsl():
    program = build_program()
    program.close()


@opkit.aclnn("MatmulDsl")
def matmul_dsl(a: torch.Tensor, b: torch.Tensor):
    assert a.dtype == torch.float32 and b.dtype == torch.float32
    assert a.ndim == 2 and b.ndim == 2
    assert a.is_contiguous() and b.is_contiguous()
    assert a.shape[0] == SIZE and a.shape[1] == SIZE
    assert b.shape[0] == SIZE and b.shape[1] == SIZE
    c = torch.empty_like(a)
    # A named view makes OpKit compare the caller's output stride and storage
    # offset as well as shape and dtype. A bare allocation can elide those checks.
    c = c.view(c.shape)
    block_num = min(get_platform_info().vector_core_num, MatmulDslBlockLimit)
    assert block_num > 0
    MatmulDsl().run(a, b, c, block_num)
    return c
