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

#include "acl/acl.h"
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

aclTensor* CreateTensor(const std::vector<float>& host, const std::vector<int64_t>& shape, void** device,
                        aclDataType dtype)
{
    const int64_t size = ShapeSize(shape) * static_cast<int64_t>(sizeof(float));
    if (aclrtMalloc(device, size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        printf("aclrtMalloc failed\n");
        return nullptr;
    }
    if (aclrtMemcpy(*device, size, host.data(), size, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        printf("aclrtMemcpy failed\n");
        return nullptr;
    }
    return aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(),
                           *device);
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

    aclrtStream stream = nullptr;
    CHECK_RET(Init(0, &stream) == 0, printf("Init failed\n"));

    void* x1Device = nullptr;
    void* x2Device = nullptr;
    void* outDevice = nullptr;
    std::vector<float> zeros(kElements, 0.0F);
    aclTensor* x1 = CreateTensor(x1Host, shape, &x1Device, ACL_FLOAT);
    aclTensor* x2 = CreateTensor(x2Host, shape, &x2Device, ACL_FLOAT);
    aclTensor* out = CreateTensor(zeros, shape, &outDevice, ACL_FLOAT);
    CHECK_RET(x1 != nullptr && x2 != nullptr && out != nullptr, printf("CreateTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnAddDslGetWorkspaceSize(x1, x2, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnAddDslGetWorkspaceSize failed: %d\n", ret));

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  printf("workspace alloc failed\n"));
    }
    ret = aclnnAddDsl(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnAddDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("stream sync failed\n"));

    std::vector<float> result(kElements, 0.0F);
    CHECK_RET(aclrtMemcpy(result.data(), result.size() * sizeof(float), outDevice, result.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              printf("copy out failed\n"));

    int failed = 0;
    for (int64_t i = 0; i < kElements; ++i) {
        if (std::fabs(result[i] - golden[i]) > kTolerance) {
            if (failed < 5) {
                printf("mismatch at %ld: got %f, want %f\n", i, result[i], golden[i]);
            }
            ++failed;
        }
    }
    printf("AddDsl aclnn example: %ld elements, %d mismatches, first=%f last=%f\n", kElements, failed, result.front(),
           result.back());

    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    DestroyTensor(x1, x1Device);
    DestroyTensor(x2, x2Device);
    DestroyTensor(out, outDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    if (failed != 0) {
        printf("RESULT: FAIL\n");
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
