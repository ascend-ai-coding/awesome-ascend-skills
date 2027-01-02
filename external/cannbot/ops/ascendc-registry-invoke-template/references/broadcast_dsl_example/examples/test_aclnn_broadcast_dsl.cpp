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
 * aclnn two-phase invocation sample for the CANNBot-DSL BroadcastDsl operator.
 * Host side is the same for every custom operator: build aclTensors, call
 * aclnnBroadcastDslGetWorkspaceSize, call aclnnBroadcastDsl, synchronize, read back and
 * compare with a CPU golden.
 */

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "aclnn_sample.h"
#ifdef CHECK_INVALID_INPUTS
#include "aclnn/opdev/op_errno.h"
#endif
#include "aclnn_broadcast_dsl.h"

#define CHECK_RET(cond, expr) \
    do { \
        if (!(cond)) { \
            expr; \
            return -1; \
        } \
    } while (0)

namespace {
constexpr float kTolerance = 1e-3F;

int Result(int failed, const char* name)
{
    printf("%s: %d mismatches\n", name, failed);
    if (failed != 0) {
        printf("RESULT: FAIL\n");
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
#ifdef CHECK_INVALID_INPUTS
bool RejectsInvalidShape(void* device, aclTensor* x, aclTensor* y)
{
    const std::vector<int64_t> shape{127};
    aclTensor* invalid = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                         shape.size(), device);
    if (invalid == nullptr) {
        return false;
    }
    uint64_t bytes = 0;
    aclOpExecutor* exec = nullptr;
    const auto status = aclnnBroadcastDslGetWorkspaceSize(x, invalid, y, &bytes, &exec);
    aclDestroyTensor(invalid);
    printf("[ST] invalid shape returned %d\n", status);
    return status == ACLNN_ERR_PARAM_INVALID;
}
#endif
} // namespace

int main()
{
    const std::vector<int64_t> xShape{64, 128};
    const std::vector<int64_t> bShape{128};
    std::vector<float> xHost(64 * 128);
    std::vector<float> bHost(128);
    for (size_t i = 0; i < xHost.size(); ++i) {
        xHost[i] = static_cast<float>(i % 89) * 0.01F - 0.4F;
    }
    for (int64_t i = 0; i < 128; ++i) {
        bHost[static_cast<size_t>(i)] = static_cast<float>(i) * 0.02F - 1.0F;
    }
    std::vector<float> yHost(64 * 128, 0.0F);

    dsl_sample::AclnnSample context;
    CHECK_RET(context.Init(), printf("Init failed\n"));
    void* xDevice = nullptr;
    void* bDevice = nullptr;
    void* yDevice = nullptr;
    aclTensor* x = context.MakeTensor(xHost, xShape, &xDevice);
    aclTensor* bias = context.MakeTensor(bHost, bShape, &bDevice);
    aclTensor* y = context.MakeTensor(yHost, xShape, &yDevice);
    CHECK_RET(x != nullptr && bias != nullptr && y != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnBroadcastDslGetWorkspaceSize(x, bias, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize failed: %d\n", ret));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(context.Allocate(&workspace, workspaceSize), printf("workspace alloc failed\n"));
    }
    ret = aclnnBroadcastDsl(workspace, workspaceSize, executor, context.Stream());
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnBroadcastDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(context.Stream()) == ACL_SUCCESS, printf("sync failed\n"));
    std::vector<float> out(yHost.size());
    CHECK_RET(dsl_sample::ReadBack(yDevice, out), printf("copy out failed\n"));

    int failed = 0;
    for (int64_t r = 0; r < xShape[0]; ++r) {
        for (int64_t c = 0; c < xShape[1]; ++c) {
            const size_t idx = static_cast<size_t>(r * xShape[1] + c);
            if (!std::isfinite(out[idx]) ||
                std::fabs(out[idx] - (xHost[idx] + bHost[static_cast<size_t>(c)])) > kTolerance) {
                if (failed < 5) {
                    printf("(%ld,%ld): got %f want %f\n", r, c, out[idx], xHost[idx] + bHost[static_cast<size_t>(c)]);
                }
                ++failed;
            }
        }
    }
    printf("broadcast_dsl: 64 x 128, first=%f last=%f\n", out.front(), out.back());

#ifdef CHECK_INVALID_INPUTS
    failed += !RejectsInvalidShape(bDevice, x, y);
#endif
    return Result(failed, "broadcast_dsl");
}
