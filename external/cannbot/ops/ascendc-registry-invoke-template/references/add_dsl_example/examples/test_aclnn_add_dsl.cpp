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
 * aclnn two-phase invocation sample for the CANNBot-DSL AddDsl operator.
 *
 * The host side is identical to any other custom operator: build aclTensors,
 * call aclnnAddDslGetWorkspaceSize, allocate the workspace, call aclnnAddDsl,
 * synchronize the stream, then read the output back and compare with a CPU
 * golden.  The kernel behind the API was generated from op_dsl/add_dsl.py.
 */

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "aclnn_sample.h"
#ifdef CHECK_INVALID_INPUTS
#include "aclnn/opdev/op_errno.h"
#endif
#include "aclnn_add_dsl.h"

#define CHECK_RET(cond, expr) \
    do { \
        if (!(cond)) { \
            expr; \
            return -1; \
        } \
    } while (0)

namespace {
constexpr int64_t kElements = 1024;
constexpr float kTolerance = 1e-6F;

#ifdef CHECK_INVALID_INPUTS
bool RejectsAdd(dsl_sample::AclnnSample& context, const char* name, int64_t count, int64_t secondCount,
                aclDataType dtype, int64_t stride)
{
    const int64_t storage = count * stride;
    void* first = nullptr;
    void* second = nullptr;
    void* result = nullptr;
    if (!context.Allocate(&first, storage * sizeof(float))) {
        return false;
    }
    aclTensor* a = aclCreateTensor(&count, 1, dtype, &stride, 0, ACL_FORMAT_ND, &storage, 1, first);
    aclTensor* b = context.MakeTensor(std::vector<float>(secondCount), {secondCount}, &second);
    aclTensor* out = context.MakeTensor(std::vector<float>(count), {count}, &result);
    uint64_t bytes = 0;
    aclOpExecutor* exec = nullptr;
    bool rejected = a && b && out && aclnnAddDslGetWorkspaceSize(a, b, out, &bytes, &exec) == ACLNN_ERR_PARAM_INVALID;
    if (a != nullptr) {
        aclDestroyTensor(a);
    }
    printf("[ST] %s: %s\n", name, rejected ? "rejected" : "failed");
    return rejected;
}
#endif
} // namespace

int main()
{
    const std::vector<int64_t> shape{kElements};
    std::vector<float> x1Host(kElements);
    std::vector<float> x2Host(kElements);
    std::vector<float> golden(kElements);
    for (int64_t i = 0; i < kElements; ++i) {
        x1Host[i] = static_cast<float>(i) * 0.5F - 10.0F;
        x2Host[i] = static_cast<float>(kElements - i) * 0.25F + 1.0F;
        golden[i] = x1Host[i] + x2Host[i];
    }

    dsl_sample::AclnnSample context;
    CHECK_RET(context.Init(), printf("Init failed\n"));

    void* x1Device = nullptr;
    void* x2Device = nullptr;
    void* outDevice = nullptr;
    std::vector<float> zeros(kElements, 0.0F);
    aclTensor* x1 = context.MakeTensor(x1Host, shape, &x1Device);
    aclTensor* x2 = context.MakeTensor(x2Host, shape, &x2Device);
    aclTensor* out = context.MakeTensor(zeros, shape, &outDevice);
    CHECK_RET(x1 != nullptr && x2 != nullptr && out != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnAddDslGetWorkspaceSize(x1, x2, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnAddDslGetWorkspaceSize failed: %d\n", ret));

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(context.Allocate(&workspace, workspaceSize), printf("workspace alloc failed\n"));
    }
    ret = aclnnAddDsl(workspace, workspaceSize, executor, context.Stream());
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnAddDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(context.Stream()) == ACL_SUCCESS, printf("stream sync failed\n"));

    std::vector<float> result(kElements, 0.0F);
    CHECK_RET(dsl_sample::ReadBack(outDevice, result), printf("copy out failed\n"));

    int failed = 0;
    for (int64_t i = 0; i < kElements; ++i) {
        if (!std::isfinite(result[i]) || std::fabs(result[i] - golden[i]) > kTolerance) {
            if (failed < 5) {
                printf("mismatch at %ld: got %f, want %f\n", i, result[i], golden[i]);
            }
            ++failed;
        }
    }
    printf("AddDsl aclnn example: %ld elements, %d mismatches, first=%f last=%f\n", kElements, failed, result.front(),
           result.back());

#ifdef CHECK_INVALID_INPUTS
    failed += !RejectsAdd(context, "over 16Mi", 16777217, 16777217, ACL_FLOAT, 1);
    failed += !RejectsAdd(context, "shape mismatch", 64, 63, ACL_FLOAT, 1);
    failed += !RejectsAdd(context, "wrong dtype", 64, 64, ACL_INT32, 1);
    failed += !RejectsAdd(context, "non-contiguous", 64, 64, ACL_FLOAT, 2);
#endif
    if (failed != 0) {
        printf("RESULT: FAIL\n");
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
