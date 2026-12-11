# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""attention_dsl: fixed-shape single-head attention O = softmax(Q K^T / sqrt(D)) V.

Reference implementation of the attention *type*: score = Q K^T (SIMT dot
products), row-wise max/sum softmax in a single-thread pass, then O = P V.
D = 64, sequence length 64, float32. Production attention (FlashAttention, MLA,
KDA) is in cannbot-dsl samples/attention and uses Cube matmul + online softmax;
this example shows the three-stage structure and the ACLNN wiring.
"""

__all__ = ["attention_dsl", "build_program", "AttentionDslBlocks"]

import math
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

S = 64
D = 64
SCALE = 1.0 / math.sqrt(D)
AttentionDslBlocks = int(os.environ.get("ATTENTION_DSL_BLOCKS", "28"))


@cbd.kernel
def _attention_dsl_kernel(q, k, v, out):
    block = get_block_idx()
    blocks = get_block_num()
    q_ub = Buffer(MemLoc.UB, q.dtype, make_layout((1, D)))
    k_ub = Buffer(MemLoc.UB, k.dtype, make_layout((S, D)))
    v_ub = Buffer(MemLoc.UB, v.dtype, make_layout((S, D)))
    s_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, S)))
    out_ub = Buffer(MemLoc.UB, out.dtype, make_layout((1, D)))
    mem_copy(k_ub, k)
    mem_copy(v_ub, v)
    for row in cbd.range(block, S, blocks):
        mem_copy(q_ub, cbd.tile_slice(q, (1, D), (row, 0)))
        # 1) score[j] = dot(Q[row], K[j]) * scale
        with vf(mode="simt", thread=S):
            thread = simt.thread_idx()[0]
            for col in range(thread, S, S):
                acc = 0.0
                for d in range(D):
                    acc = acc + q_ub[0, d] * k_ub[col, d]
                s_ub[0, col] = acc * SCALE
        # 2) row-wise softmax (single thread: 64 elements is small)
        with vf(mode="simt", thread=1):
            maximum = -1e30
            for col in range(S):
                maximum = max(maximum, s_ub[0, col])
            total = 0.0
            for col in range(S):
                expv = cbd.simt.exp(s_ub[0, col] - maximum)
                s_ub[0, col] = expv
                total = total + expv
            for col in range(S):
                s_ub[0, col] = s_ub[0, col] / total
        # 3) O[row, d] = sum_j P[j] * V[j, d]
        with vf(mode="simt", thread=D):
            thread = simt.thread_idx()[0]
            for col in range(thread, D, D):
                acc = 0.0
                for j in range(S):
                    acc = acc + s_ub[0, j] * v_ub[j, col]
                out_ub[0, col] = acc
        mem_copy(cbd.tile_slice(out, (1, D), (row, 0)), out_ub)


@cbd.host
def _launch(q, k, v, out):
    _attention_dsl_kernel[AttentionDslBlocks](q, k, v, out)


def build_program():
    spec = cbd.TensorSpec((S, D), dtypes.float32)
    return cbd.compile(_launch, spec, spec, spec, spec)


def attention_dsl(q, k, v):
    """Single-head attention for 64x64 float32 NPU tensors (JIT entry)."""
    out = torch.empty((S, D), dtype=torch.float32, device=q.device)
    _launch(q, k, v, out)
    return out


@aot.export("AttentionDsl")
def _publish_attention_dsl():
    program = build_program()
    program.close()
