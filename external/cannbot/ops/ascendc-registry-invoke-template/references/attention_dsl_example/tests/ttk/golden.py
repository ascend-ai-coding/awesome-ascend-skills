# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Golden specification for the ACLNN AttentionDsl test cases.

``aclnnAttentionDsl`` has no same-name torch mapping, so ops-test-kit loads this custom
spec. The class name follows the toolkit's naming convention: it capitalizes the
API name ``aclnnAttentionDsl`` and appends ``TestSpec``, so no ``__spec__`` table is
needed. ``golden`` is a static method and TTK calls it positionally in
C-parameter order (there is no ``self``).

Golden: fixed single-head attention (softmax(q k^T / sqrt(d)) v).
"""


class AclnnattentiondslTestSpec:
    """Golden for aclnnAttentionDsl: softmax(q k^T / sqrt(d)) v."""

    @staticmethod
    def golden(q, k, v, out=None, **kwargs):
        scale = q.shape[-1] ** 0.5
        return [(q @ k.transpose(-1, -2) / scale).softmax(dim=-1) @ v]
