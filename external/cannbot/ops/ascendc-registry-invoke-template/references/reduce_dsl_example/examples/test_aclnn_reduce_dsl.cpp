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

#include "acl/acl.h"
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

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, printf("aclInit failed\n"));
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, printf("aclrtSetDevice failed\n"));
    CHECK_RET(aclrtCreateStream(stream) == ACL_SUCCESS, printf("aclrtCreateStream failed\n"));
    return 0;
}

aclTensor* MakeTensor(const std::vector<float>& host, const std::vector<int64_t>& shape, void** device)
{
    const int64_t bytes = ShapeSize(shape) * static_cast<int64_t>(sizeof(float));
    if (aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        printf("aclrtMalloc failed\n");
        return nullptr;
    }
    if (aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        printf("aclrtMemcpy failed\n");
        return nullptr;
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(),
                           *device);
}

void ReadBack(const std::vector<int64_t>& shape, void* device, std::vector<float>& host)
{
    const int64_t bytes = ShapeSize(shape) * static_cast<int64_t>(sizeof(float));
    host.resize(static_cast<size_t>(ShapeSize(shape)));
    (void)aclrtMemcpy(host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
}

void DestroyTensor(aclTensor* tensor, void* device)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (device != nullptr) {
        aclrtFree(device);
    }
}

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
    const std::vector<int64_t> xShape{64, 128};
    const std::vector<int64_t> yShape{64};
    const int64_t rows = xShape[0];
    const int64_t cols = xShape[1];
    std::vector<float> xHost(static_cast<size_t>(rows * cols));
    for (int64_t i = 0; i < rows * cols; ++i) {
        xHost[static_cast<size_t>(i)] = static_cast<float>(i % 97) * 0.01F - 0.5F;
    }
    std::vector<float> yHost(static_cast<size_t>(rows), 0.0F);

    aclrtStream stream = nullptr;
    CHECK_RET(Init(0, &stream) == 0, printf("Init failed\n"));
    void* xDevice = nullptr;
    void* yDevice = nullptr;
    aclTensor* x = MakeTensor(xHost, xShape, &xDevice);
    aclTensor* y = MakeTensor(yHost, yShape, &yDevice);
    CHECK_RET(x != nullptr && y != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnReduceDslGetWorkspaceSize(x, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize failed: %d\n", ret));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  printf("workspace alloc failed\n"));
    }
    ret = aclnnReduceDsl(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnReduceDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync failed\n"));
    std::vector<float> out;
    ReadBack(yShape, yDevice, out);

    int failed = 0;
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            sum += xHost[static_cast<size_t>(r * cols + c)];
        }
        if (std::fabs(out[static_cast<size_t>(r)] - static_cast<float>(sum)) > kTolerance) {
            if (failed < 5) {
                printf("row %ld: got %f want %f\n", r, out[static_cast<size_t>(r)], static_cast<float>(sum));
            }
            ++failed;
        }
    }
    printf("reduce_dsl: %ld rows x %ld cols, first=%f last=%f\n", rows, cols, out.front(), out.back());

    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    DestroyTensor(x, xDevice);
    DestroyTensor(y, yDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return Result(failed, "reduce_dsl");
}
