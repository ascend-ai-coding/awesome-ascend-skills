# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Golden specification for the ACLNN AddDsl test cases.

``aclnnAddDsl`` has no same-name torch mapping, so ops-test-kit loads this custom
spec. The class name follows the toolkit's naming convention: it capitalizes the
API name ``aclnnAddDsl`` and appends ``TestSpec``, so no ``__spec__`` table is
needed. ``golden`` is a static method and TTK calls it positionally in
C-parameter order (there is no ``self``).

Golden: elementwise add (x1 + x2).
"""


class AclnnadddslTestSpec:
    """Golden for aclnnAddDsl: x1 + x2."""

    @staticmethod
    def golden(x1, x2, out=None, **kwargs):
        return [x1 + x2]
