# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""matmul_dsl: fixed-shape C[64, 64] = A[64, 64] @ B[64, 64], float32.

Reference implementation of the matmul *type* in SIMT: every block owns output
rows, keeps the whole B matrix in UB, and each thread computes one output column
as a row-vector dot product. Production matmul kernels should use the Cube unit
(see cannbot-dsl samples/matmul/matmul and the ``cbd.matmul`` API).
"""

__all__ = ["matmul_dsl", "build_program", "MatmulDslBlocks"]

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

SIZE = 64
THREADS = 64
MatmulDslBlocks = int(os.environ.get("MATMUL_DSL_BLOCKS", "28"))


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


@cbd.host
def _launch(a, b, c):
    _matmul_dsl_kernel[MatmulDslBlocks](a, b, c)


def build_program():
    spec = cbd.TensorSpec((SIZE, SIZE), dtypes.float32)
    return cbd.compile(_launch, spec, spec, spec)


def matmul_dsl(a, b):
    """C = A @ B for 64x64 float32 NPU tensors (JIT entry)."""
    c = torch.empty((SIZE, SIZE), dtype=torch.float32, device=a.device)
    _launch(a, b, c)
    return c


@aot.export("MatmulDsl")
def _publish_matmul_dsl():
    program = build_program()
    program.close()
