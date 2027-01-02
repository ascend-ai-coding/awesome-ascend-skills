# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""attention_dsl: CANNBot-DSL kernel + OpKit ACLNN entry.

The device kernel is written in CANNBot-DSL.  The `@opkit.aclnn` entry below is
the single source of the ACLNN contract: OpKit lowers its asserts, output
allocation and `Owner().run(...)` call into the generated ACLNN Host sources
(`op_api/`, `op_host/`) and publishes the device binary that the generated Host
code launches.  Calling the entry from Python still executes it (JIT path; import torch_npu first).

Verified environment: Ascend 950PR/950DT (dav-3510), CANN 9.3.0,
cannbot-dsl 0.8.3+/opkit 0.8.3+.
"""

from __future__ import annotations

import math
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

S = 64
D = 64
SCALE = 1.0 / math.sqrt(D)
# The build setting is a cap. Platform capacity is resolved per invocation.
AttentionDslBlockLimit = int(os.environ.get("ATTENTION_DSL_BLOCKS", "28"))
if AttentionDslBlockLimit < 1:
    raise ValueError("ATTENTION_DSL_BLOCKS must be positive")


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
        with vf(mode="simt", thread=S):
            thread = simt.thread_idx()[0]
            for col in range(thread, S, S):
                acc = 0.0
                for d in range(D):
                    acc = acc + q_ub[0, d] * k_ub[col, d]
                s_ub[0, col] = acc * SCALE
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
        with vf(mode="simt", thread=D):
            thread = simt.thread_idx()[0]
            for col in range(thread, D, D):
                acc = 0.0
                for j in range(S):
                    acc = acc + s_ub[0, j] * v_ub[j, col]
                out_ub[0, col] = acc
        mem_copy(cbd.tile_slice(out, (1, D), (row, 0)), out_ub)


class AttentionDsl:
    """Stateless owner; OpKit resolves `AttentionDsl().run(...)` to this @host method."""

    @cbd.host
    def run(self, q, k, v, out, block_num: int):
        _attention_dsl_kernel[block_num](q, k, v, out)


def build_program():
    spec = cbd.TensorSpec((S, D), dtypes.float32)
    return cbd.compile(AttentionDsl().run, spec, spec, spec, spec, dtypes.int64)


@aot.export("AttentionDsl")
def _publish_attention_dsl():
    program = build_program()
    program.close()


@opkit.aclnn("AttentionDsl")
def attention_dsl(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    assert (
        q.dtype == torch.float32
        and k.dtype == torch.float32
        and v.dtype == torch.float32
    )
    assert q.ndim == 2 and k.ndim == 2 and v.ndim == 2
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert q.shape[0] == S and q.shape[1] == D
    assert k.shape[0] == S and k.shape[1] == D
    assert v.shape[0] == S and v.shape[1] == D
    out = torch.empty_like(q)
    # A named view makes OpKit compare the caller's output stride and storage
    # offset as well as shape and dtype. A bare allocation can elide those checks.
    out = out.view(out.shape)
    block_num = min(get_platform_info().vector_core_num, AttentionDslBlockLimit)
    assert block_num > 0
    AttentionDsl().run(q, k, v, out, block_num)
    return out
