/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CANNBOT_DSL_ACLNN_SAMPLE_H
#define CANNBOT_DSL_ACLNN_SAMPLE_H

#include <cstddef>
#include <cstdint>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

namespace dsl_sample {
// The example owns the ACL session, stream, tensor descriptors and allocations.
// Keep all of them alive until the two-phase call and readback are complete.
class AclnnSample {
public:
    AclnnSample() = default;
    AclnnSample(const AclnnSample&) = delete;
    AclnnSample& operator=(const AclnnSample&) = delete;

    ~AclnnSample()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        for (auto* tensor : tensors_) {
            aclDestroyTensor(tensor);
        }
        for (auto* allocation : allocations_) {
            aclrtFree(allocation);
        }
        if (deviceSet_) {
            aclrtResetDevice(0);
        }
        if (initialized_) {
            aclFinalize();
        }
    }

    bool Init()
    {
        initialized_ = aclInit(nullptr) == ACL_SUCCESS;
        deviceSet_ = initialized_ && aclrtSetDevice(0) == ACL_SUCCESS;
        return deviceSet_ && aclrtCreateStream(&stream_) == ACL_SUCCESS;
    }

    aclrtStream Stream() const
    {
        return stream_;
    }

    bool Allocate(void** device, size_t bytes)
    {
        void* ptr = nullptr;
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return false;
        }
        allocations_.push_back(ptr);
        *device = ptr;
        return true;
    }

    aclTensor* MakeTensor(const std::vector<float>& host, const std::vector<int64_t>& shape, void** device)
    {
        size_t elements = 1;
        for (int64_t dim : shape) {
            if (dim <= 0 || static_cast<size_t>(dim) > host.size() / elements) {
                return nullptr;
            }
            elements *= static_cast<size_t>(dim);
        }
        const size_t bytes = host.size() * sizeof(float);
        if (elements != host.size() || !Allocate(device, bytes) ||
            aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return nullptr;
        }
        auto* tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                       shape.size(), *device);
        if (tensor != nullptr) {
            tensors_.push_back(tensor);
        }
        return tensor;
    }

private:
    aclrtStream stream_ = nullptr;
    bool initialized_ = false;
    bool deviceSet_ = false;
    std::vector<aclTensor*> tensors_;
    std::vector<void*> allocations_;
};

inline bool ReadBack(void* device, std::vector<float>& host)
{
    const size_t bytes = host.size() * sizeof(float);
    return aclrtMemcpy(host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}
} // namespace dsl_sample
#endif
