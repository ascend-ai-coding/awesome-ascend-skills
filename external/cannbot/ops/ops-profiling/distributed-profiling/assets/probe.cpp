// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

#include <atomic>
#include <cstdint>
#include <cerrno>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <time.h>
#include <unistd.h>
using Launch = std::function<bool()>;
using Replay = bool (*)(void*, void*, const Launch&);
#include <fcntl.h>
#include <sys/mman.h>
#include <chrono>
static unsigned* progress;
static size_t peers;
static void init_barrier(int rank)
{
    const char* path = std::getenv("PIPE_CAPTURE_PROGRESS");
    auto fail = [&](const char* op, int error, int code) {
        dprintf(2, "P12_PROGRESS rank=%d op=%s errno=%d path=%s\n", rank, op, error, path ? path : "<unset>");
        _exit(code);
    };
    if (!path || path[0] != '/')
        fail("path", EINVAL, 88);
    const char* cards = std::getenv("PIPE_CAPTURE_CARDS");
    char* end = nullptr;
    peers = cards ? std::strtoul(cards, &end, 10) : 0;
    if (!peers || *end || peers > static_cast<size_t>(INT32_MAX))
        fail("cards", EINVAL, 88);
    if (rank < 0 || static_cast<size_t>(rank) >= peers)
        _exit(92);
    // Four barrier phases, each with one cache line per rank.
    const size_t bytes = 4 * peers * 64;
    int fd = open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0)
        fail("open", errno, 88);
    struct stat st {};
    if (fstat(fd, &st) < 0)
        fail("stat", errno, 88);
    if (!S_ISREG(st.st_mode) || st.st_size != static_cast<off_t>(bytes))
        fail("size", EINVAL, 88);
    progress = static_cast<unsigned*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    if (progress == MAP_FAILED)
        fail("mmap", errno, 89);
    close(fd);
}
static int host_wait(unsigned n, int rank, size_t phase = 0)
{
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    const size_t offset = phase * peers * 16;
    __atomic_store_n(progress + offset + 16 * static_cast<size_t>(rank), n, __ATOMIC_RELEASE);
    for (size_t peer = 0; peer < peers; peer++) {
        while (__atomic_load_n(progress + offset + 16 * peer, __ATOMIC_ACQUIRE) < n) {
            if (std::chrono::steady_clock::now() >= until)
                return 1;
            usleep(50);
        }
    }
    return 0;
}
static std::atomic<void*> comm{nullptr};
static std::atomic<unsigned> count{0};
static int rank_id;
static void mark(unsigned n, const char* stage, int rc)
{
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    dprintf(2, "P12B rank=%d replay=%u stage=%s rc=%d ns=%lld\n", rank_id, n, stage, rc,
            1000000000LL * t.tv_sec + t.tv_nsec);
}
#ifdef PIPE_DEVICE_GATE
#include <acl/acl_rt.h>
static aclrtNotify gate;
static aclrtStream control;
static void check_gate(const char* stage, int rc)
{
    mark(1, stage, rc);
    if (rc)
        _exit(91);
}

// A separate cache line per rank. No logging between rendezvous and signal.
static void release_gate(unsigned epoch)
{
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    unsigned* submitted = progress + 3 * peers * 16;
    __atomic_store_n(submitted + 16 * static_cast<size_t>(rank_id), epoch, __ATOMIC_RELEASE);
    for (size_t peer = 0; peer < peers; peer++) {
        while (__atomic_load_n(submitted + 16 * peer, __ATOMIC_ACQUIRE) < epoch) {
            if (std::chrono::steady_clock::now() >= until)
                check_gate("gate_timeout", 1);
        }
    }
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    int rc = aclrtRecordNotify(gate, control);
    check_gate("gate_signal", rc);
    dprintf(2, "P12B rank=%d replay=1 stage=gate_release rc=0 ns=%lld\n", rank_id, 1000000000LL * t.tv_sec + t.tv_nsec);
}
#endif

extern "C" void p12_arm(void* handle, int rank)
{
    rank_id = rank;
    init_barrier(rank);
#ifdef PIPE_DEVICE_GATE
    check_gate("create_control", aclrtCreateStream(&control));
    check_gate("create_gate", aclrtCreateNotify(&gate, ACL_NOTIFY_DEFAULT));
#endif
    comm.store(handle);
    mark(0, "armed", 0);
}
extern "C" unsigned p12_disarm()
{
    comm.store(nullptr);
#ifdef PIPE_DEVICE_GATE
    check_gate("destroy_gate", aclrtDestroyNotify(gate));
    check_gate("destroy_control", aclrtDestroyStream(control));
#endif
    return count.load();
}
extern "C" bool wrap(void*, void*, const Launch&) asm("_ZN19DataCollectInDevice10ReplayOnceEPvRKSt8functionIFbvEE");
extern "C" bool wrap(void* self, void* stream, const Launch& launch)
{
    static auto orig =
        reinterpret_cast<Replay>(dlsym(RTLD_NEXT, "_ZN19DataCollectInDevice10ReplayOnceEPvRKSt8functionIFbvEE"));
    if (!orig) {
        mark(0, "missing_symbol", -1);
        _exit(86);
    }
    void* group = comm.load();
    if (!group)
        return orig(self, stream, launch);
    auto n = ++count;
    mark(n, "enter", 0);
    Launch with_barrier = [&]() {
        mark(n, "barrier_begin", 0);
        int rc = host_wait(n, rank_id, 1);
        mark(n, "host_ready", rc);
        if (rc)
            _exit(87);
        bool ok = launch();
        mark(n, "launch_return", ok ? 0 : 1);
        return ok;
    };
    bool ok = orig(self, stream, with_barrier);
    mark(n, "replay_return", ok ? 0 : 1);
    return ok;
}

extern "C" bool instr(void*, void*,
                      const Launch&) asm("_ZN19DataCollectInDevice24KernelLaunchForInstrProfEPvRKSt8functionIFbvEE");
extern "C" bool instr(void* self, void* stream, const Launch& launch)
{
    static auto orig = reinterpret_cast<Replay>(
        dlsym(RTLD_NEXT, "_ZN19DataCollectInDevice24KernelLaunchForInstrProfEPvRKSt8functionIFbvEE"));
    if (!orig)
        _exit(83);
    if (!comm.load())
        return orig(self, stream, launch);
    static unsigned epoch = 0;
    Launch aligned = [&]() {
        unsigned i = ++epoch;
        if (i >= 16)
            _exit(82);
        mark(i, "instr_begin", 0);
        int rc = host_wait(i, rank_id);
        mark(i, "instr_ready", rc);
        if (rc)
            _exit(84);
#ifdef PIPE_DEVICE_GATE
        if (i != 1 || stream == control)
            _exit(93);
        check_gate("gate_wait", aclrtWaitAndResetNotify(gate, stream, 5000));
#endif
        bool launched = launch();
        mark(i, "instr_submitted", launched ? 0 : 1);
#ifdef PIPE_DEVICE_GATE
        if (!launched)
            _exit(94);
        release_gate(i);
#endif
        return launched;
    };
    return orig(self, stream, aligned);
}
extern "C" bool restore(void*) asm("_ZN13MemoryContext7RestoreEv");
extern "C" bool restore(void* self)
{
    static auto orig = reinterpret_cast<bool (*)(void*)>(dlsym(RTLD_NEXT, "_ZN13MemoryContext7RestoreEv"));
    if (!orig)
        _exit(81);
    if (comm.load())
        mark(count.load(), "restore_begin", 0);
    bool ok = orig(self);
    if (comm.load())
        mark(count.load(), "restore_end", ok ? 0 : 1);
    // Isolate the final restore observed in this pinned 9.3.0 PipeTimeline run.
    if (comm.load() && count.load() == 12) {
        int rc = host_wait(1, rank_id, 2);
        mark(count.load(), "final_ready", rc);
        if (rc)
            _exit(90);
    }
    return ok;
}
extern "C" int observe_sync(void*, int) asm("_Z43aclrtSynchronizeStreamWithTimeoutImplOriginPvi");
extern "C" int observe_sync(void* stream, int timeout)
{
    static auto orig =
        reinterpret_cast<int (*)(void*, int)>(dlsym(RTLD_NEXT, "_Z43aclrtSynchronizeStreamWithTimeoutImplOriginPvi"));
    if (!orig)
        _exit(89);
    if (comm.load())
        mark(count.load(), "sync_ms", timeout);
    int rc = orig(stream, timeout);
    if (comm.load())
        mark(count.load(), "sync_result", rc);
    return rc;
}
