# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Golden specification for the ACLNN ReduceDsl test cases.

``aclnnReduceDsl`` has no same-name torch mapping, so ops-test-kit loads this custom
spec. The class name follows the toolkit's naming convention: it capitalizes the
API name ``aclnnReduceDsl`` and appends ``TestSpec``, so no ``__spec__`` table is
needed. ``golden`` is a static method and TTK calls it positionally in
C-parameter order (there is no ``self``).

Golden: row-wise sum over the last axis (row-wise sum).
"""


class AclnnreducedslTestSpec:
    """Golden for aclnnReduceDsl: row-wise sum."""

    @staticmethod
    def golden(x, out=None, **kwargs):
        return [x.sum(dim=-1).to(x.dtype)]
