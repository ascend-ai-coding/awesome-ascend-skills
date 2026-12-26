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
 * aclnn two-phase invocation sample for the CANNBot-DSL MatmulDsl operator.
 * Host side is the same for every custom operator: build aclTensors, call
 * aclnnMatmulDslGetWorkspaceSize, call aclnnMatmulDsl, synchronize, read back and
 * compare with a CPU golden.
 */

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "aclnn_sample.h"
#include "aclnn_matmul_dsl.h"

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
} // namespace

int main()
{
    const std::vector<int64_t> shape{64, 64};
    const int64_t n = 64;
    std::vector<float> aHost(static_cast<size_t>(n * n));
    std::vector<float> bHost(static_cast<size_t>(n * n));
    for (int64_t i = 0; i < n * n; ++i) {
        aHost[static_cast<size_t>(i)] = static_cast<float>((i * 7) % 23) * 0.1F - 1.0F;
        bHost[static_cast<size_t>(i)] = static_cast<float>((i * 5) % 19) * 0.1F - 0.8F;
    }
    std::vector<float> cHost(static_cast<size_t>(n * n), 0.0F);

    dsl_sample::AclnnSample context;
    CHECK_RET(context.Init(), printf("Init failed\n"));
    void* aDevice = nullptr;
    void* bDevice = nullptr;
    void* cDevice = nullptr;
    aclTensor* a = context.MakeTensor(aHost, shape, &aDevice);
    aclTensor* b = context.MakeTensor(bHost, shape, &bDevice);
    aclTensor* c = context.MakeTensor(cHost, shape, &cDevice);
    CHECK_RET(a != nullptr && b != nullptr && c != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnMatmulDslGetWorkspaceSize(a, b, c, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize failed: %d\n", ret));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(context.Allocate(&workspace, workspaceSize), printf("workspace alloc failed\n"));
    }
    ret = aclnnMatmulDsl(workspace, workspaceSize, executor, context.Stream());
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnMatmulDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(context.Stream()) == ACL_SUCCESS, printf("sync failed\n"));
    std::vector<float> out(cHost.size());
    CHECK_RET(dsl_sample::ReadBack(cDevice, out), printf("copy out failed\n"));

    int failed = 0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double ref = 0.0;
            for (int64_t k = 0; k < n; ++k) {
                ref += static_cast<double>(aHost[static_cast<size_t>(i * n + k)]) *
                       static_cast<double>(bHost[static_cast<size_t>(k * n + j)]);
            }
            if (!std::isfinite(out[static_cast<size_t>(i * n + j)]) ||
                std::fabs(out[static_cast<size_t>(i * n + j)] - static_cast<float>(ref)) > kTolerance) {
                if (failed < 5) {
                    printf("(%ld,%ld): got %f want %f\n", i, j, out[static_cast<size_t>(i * n + j)],
                           static_cast<float>(ref));
                }
                ++failed;
            }
        }
    }
    printf("matmul_dsl: 64x64x64, first=%f last=%f\n", out.front(), out.back());

    return Result(failed, "matmul_dsl");
}
