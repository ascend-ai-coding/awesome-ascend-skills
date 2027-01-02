// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

// CANN 9.3.0 / msopcom adabe692. Only loaded for selected PipeTimeline channels.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

namespace {
template <class T>
T next(const char* name)
{
    auto fn = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    if (!fn) {
        dprintf(2, "BIU selector cannot resolve %s\n", name);
        _exit(85);
    }
    return fn;
}

unsigned mask()
{
    const char* raw = getenv("PIPE_BIU_MASK");
    char* end = nullptr;
    if (!raw)
        _exit(85);
    unsigned long value = strtoul(raw, &end, 10);
    if (*end || !value || value >= (1u << 18))
        _exit(85);
    return static_cast<unsigned>(value);
}

template <class F>
int dispatch(unsigned dev, unsigned ch, const char* phase, F invoke)
{
    if (ch < 11 || ch > 28)
        return invoke();
    static const unsigned selected = mask();
    if (!(selected & (1u << (ch - 11)))) {
        // The caller iterates all 18 entries for both operations. Do not
        // forward either operation to the HAL for an unselected channel.
        return 0;
    }
    int rc = invoke();
    int saved = errno;
    dprintf(2, "PIPE_BIU %s dev=%u ch=%u rc=%d\n", phase, dev, ch, rc);
    errno = saved;
    return rc;
}
} // namespace

// Layout from the pinned AscendHalOrigin.h and packed InstrProfileConfigTV2.
struct prof_start_para {
    unsigned type;
    unsigned period;
    unsigned realtime;
    void* data;
    unsigned size;
};
static_assert(sizeof(void*) == 8);

extern "C" int prof_drv_start_origin(unsigned dev, unsigned ch, prof_start_para* params)
{
    static auto fn = next<decltype(&prof_drv_start_origin)>("prof_drv_start_origin");
    if (ch < 11 || ch > 28)
        return fn(dev, ch, params);
    return dispatch(dev, ch, "start", [&] {
        unsigned bytes = params ? params->size : 0;
        int loss = bytes == 17 && params->data ? static_cast<const unsigned char*>(params->data)[16] : -1;
        int saved = errno;
        dprintf(2, "PIPE_BIU config dev=%u ch=%u bytes=%u loss=%d\n", dev, ch, bytes, loss);
        errno = saved;
        return fn(dev, ch, params);
    });
}
extern "C" int prof_stop_origin(unsigned dev, unsigned ch)
{
    static auto fn = next<decltype(&prof_stop_origin)>("prof_stop_origin");
    return dispatch(dev, ch, "stop", [&] { return fn(dev, ch); });
}
