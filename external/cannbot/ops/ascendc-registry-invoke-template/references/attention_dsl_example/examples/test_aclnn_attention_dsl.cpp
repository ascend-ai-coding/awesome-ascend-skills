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
 * aclnn two-phase invocation sample for the CANNBot-DSL AttentionDsl operator.
 * Host side is the same for every custom operator: build aclTensors, call
 * aclnnAttentionDslGetWorkspaceSize, call aclnnAttentionDsl, synchronize, read back and
 * compare with a CPU golden.
 */

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn_attention_dsl.h"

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
    const std::vector<int64_t> shape{64, 64};
    const int64_t s = 64;
    const int64_t d = 64;
    std::vector<float> qHost(static_cast<size_t>(s * d));
    std::vector<float> kHost(static_cast<size_t>(s * d));
    std::vector<float> vHost(static_cast<size_t>(s * d));
    for (int64_t i = 0; i < s * d; ++i) {
        qHost[static_cast<size_t>(i)] = static_cast<float>((i * 3) % 17) * 0.05F - 0.4F;
        kHost[static_cast<size_t>(i)] = static_cast<float>((i * 5) % 13) * 0.05F - 0.3F;
        vHost[static_cast<size_t>(i)] = static_cast<float>((i * 7) % 11) * 0.05F - 0.25F;
    }
    std::vector<float> outHost(static_cast<size_t>(s * d), 0.0F);

    aclrtStream stream = nullptr;
    CHECK_RET(Init(0, &stream) == 0, printf("Init failed\n"));
    void* qDevice = nullptr;
    void* kDevice = nullptr;
    void* vDevice = nullptr;
    void* outDevice = nullptr;
    aclTensor* q = MakeTensor(qHost, shape, &qDevice);
    aclTensor* k = MakeTensor(kHost, shape, &kDevice);
    aclTensor* v = MakeTensor(vHost, shape, &vDevice);
    aclTensor* outTensor = MakeTensor(outHost, shape, &outDevice);
    CHECK_RET(q != nullptr && k != nullptr && v != nullptr && outTensor != nullptr, printf("MakeTensor failed\n"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnAttentionDslGetWorkspaceSize(q, k, v, outTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, printf("GetWorkspaceSize failed: %d\n", ret));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  printf("workspace alloc failed\n"));
    }
    ret = aclnnAttentionDsl(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, printf("aclnnAttentionDsl failed: %d\n", ret));
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, printf("sync failed\n"));
    std::vector<float> out;
    ReadBack(shape, outDevice, out);

    // CPU golden: softmax(Q K^T / sqrt(D)) V
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    int failed = 0;
    for (int64_t i = 0; i < s; ++i) {
        std::vector<double> score(static_cast<size_t>(s), 0.0);
        double maximum = -1e30;
        for (int64_t j = 0; j < s; ++j) {
            double acc = 0.0;
            for (int64_t t = 0; t < d; ++t) {
                acc += static_cast<double>(qHost[static_cast<size_t>(i * d + t)]) *
                       static_cast<double>(kHost[static_cast<size_t>(j * d + t)]);
            }
            score[static_cast<size_t>(j)] = acc * scale;
            maximum = std::max(maximum, score[static_cast<size_t>(j)]);
        }
        double total = 0.0;
        for (int64_t j = 0; j < s; ++j) {
            score[static_cast<size_t>(j)] = std::exp(score[static_cast<size_t>(j)] - maximum);
            total += score[static_cast<size_t>(j)];
        }
        for (int64_t t = 0; t < d; ++t) {
            double acc = 0.0;
            for (int64_t j = 0; j < s; ++j) {
                acc +=
                    score[static_cast<size_t>(j)] / total * static_cast<double>(vHost[static_cast<size_t>(j * d + t)]);
            }
            if (std::fabs(out[static_cast<size_t>(i * d + t)] - static_cast<float>(acc)) > kTolerance) {
                if (failed < 5) {
                    printf("(%ld,%ld): got %f want %f\n", i, t, out[static_cast<size_t>(i * d + t)],
                           static_cast<float>(acc));
                }
                ++failed;
            }
        }
    }
    printf("attention_dsl: 64x64, first=%f last=%f\n", out.front(), out.back());

    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    DestroyTensor(q, qDevice);
    DestroyTensor(k, kDevice);
    DestroyTensor(v, vDevice);
    DestroyTensor(outTensor, outDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return Result(failed, "attention_dsl");
}
