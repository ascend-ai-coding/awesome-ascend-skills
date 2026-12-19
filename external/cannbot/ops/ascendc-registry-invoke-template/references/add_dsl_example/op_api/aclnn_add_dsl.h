/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * Public ACLNN entry for the CANNBot-DSL AddDsl operator.
 *
 * y[i] = x1[i] + x2[i] for three same-shaped, contiguous float32 ND tensors.
 * The device kernel is generated from op_dsl/add_dsl.py; this header only
 * declares the standard aclnn two-phase interface.
 */

#ifndef ACLNN_ADD_DSL_H_
#define ACLNN_ADD_DSL_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnAddDslGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                                               const aclTensor* out,
                                                                               uint64_t* workspaceSize,
                                                                               aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnAddDsl(void* workspace, uint64_t workspaceSize,
                                                               aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_ADD_DSL_H_
