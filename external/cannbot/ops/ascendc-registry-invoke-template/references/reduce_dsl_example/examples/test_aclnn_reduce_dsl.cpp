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
 * aclnn two-phase invocation sample for the CANNBot-DSL ReduceDsl operator.
 * Host side is the same for every custom operator: build aclTensors, call
 * aclnnReduceDslGetWorkspaceSize, call aclnnReduceDsl, synchronize, read back and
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
#include "aclnn_reduce_dsl.h"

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
bool RejectsInvalidShape(void* device, aclTensor* y)
{
    const std::vector<int64_t> shape{64, 63};
    aclTensor* invalid = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                         shape.size(), device);
    if (invalid == nullptr) {
        return false;
    }
    uint64_t bytes = 0;
    aclOpExecutor* exec = nullptr;
    const auto status = aclnnReduceDslGetWorkspaceSize(invalid, y, &bytes, &exec);
    aclDestroyTensor(invalid);
    printf("[ST] invalid shape returned %d\n", status);
    return status == ACLNN_ERR_PARAM_INVALID;
}
#endif
} // namespace

int main()
{
    const std::vector<int64_t> xShape{64, 128};
    const std::vector<int64_t> yShape{64};
    const int64_t rows = xShape[0];
    const int64_t cols = xShape[1];
    std::vector<float> xHost(static_cast<size_t>(rows * cols));
    for (int64_t i = 0; i < rows * cols; ++i) {
        xHost[static_cast<size_t>(i)] = static_cast<float>(i % 97) * 0.01F - 0.5F;
    }
    std::vector<float> yHost(static_cast<size_t>(rows), 0.0F);

    dsl_sample::AclnnSample context;
    CHECK_RET(context.Init(), printf("Init failed\n"));
    void* xDevice = nullptr;
    void* yDevice = nullptr;
    aclTensor* x = context.MakeTensor(xHost, xShape, &xDevice);
    aclTensor* y = context.MakeTensor(yHost, yShape, &yDevice);
    CHECK_RET(x != nullptr && y != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnReduceDslGetWorkspaceSize(x, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize failed: %d\n", ret));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(context.Allocate(&workspace, workspaceSize), printf("workspace alloc failed\n"));
    }
    ret = aclnnReduceDsl(workspace, workspaceSize, executor, context.Stream());
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnReduceDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(context.Stream()) == ACL_SUCCESS, printf("sync failed\n"));
    std::vector<float> out(yHost.size());
    CHECK_RET(dsl_sample::ReadBack(yDevice, out), printf("copy out failed\n"));

    int failed = 0;
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            sum += xHost[static_cast<size_t>(r * cols + c)];
        }
        if (!std::isfinite(out[static_cast<size_t>(r)]) ||
            std::fabs(out[static_cast<size_t>(r)] - static_cast<float>(sum)) > kTolerance) {
            if (failed < 5) {
                printf("row %ld: got %f want %f\n", r, out[static_cast<size_t>(r)], static_cast<float>(sum));
            }
            ++failed;
        }
    }
    printf("reduce_dsl: %ld rows x %ld cols, first=%f last=%f\n", rows, cols, out.front(), out.back());

#ifdef CHECK_INVALID_INPUTS
    failed += !RejectsInvalidShape(xDevice, y);
#endif
    return Result(failed, "reduce_dsl");
}
