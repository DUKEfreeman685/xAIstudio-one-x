// SPDX-License-Identifier: MIT
// Which CPU core hands passes to the GPU, and a way to keep that thread on one.
// On the One X an app gets six cores: two in one cluster (0 and 1 here) and four in
// the other. Replies whose thread ran on the first two, or moved between cores, took
// up to twice the CPU time per pass; on one core of the second cluster none did
// (80 stories, 8 settings: median 147 instead of 140 pieces/s).
#pragma once

#include "xllama/local_knob.h"

#include <cstdio>
#include <string>
#include <vector>

#if defined(_WIN32) && defined(XLLAMA_UWP)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#endif

namespace xllama {

struct PassCores {
    static inline int count[16] = {}; // passes handed over from each core
    static inline int moves = 0;      // times the core changed between passes
    static inline int last = -1;
    static void note() {
#if defined(_WIN32) && defined(XLLAMA_UWP)
        const int c = static_cast<int>(GetCurrentProcessorNumber()) & 15;
        ++count[c];
        moves += last >= 0 && last != c;
        last = c;
#endif
    }
};

// For one reply, on the calling thread; both read for every reply.
// d3d12-core.txt = -2: any core of the largest cluster (default), n: only the n-th
// core this app may use, -1 = any. With one cluster, or fewer cores than n, the
// thread is left alone.
// d3d12-core-prio.txt = 0..2: thread priority normal (default), above, highest.
class PassCoreScope {
  public:
    PassCoreScope() {
#if defined(_WIN32) && defined(XLLAMA_UWP)
        for (int& c : PassCores::count)
            c = 0;
        PassCores::moves = 0;
        PassCores::last = -1;
        want_ = read_local_int("d3d12-core.txt", -2);
        prio_ = read_local_int("d3d12-core-prio.txt", 0);
        ULONG bytes = 0;
        GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
        std::vector<unsigned char> info(bytes);
        std::vector<ULONG> ids, use;
        std::vector<int> cache; // cluster of each id
        if (bytes && GetSystemCpuSetInformation(
                         reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(info.data()), bytes, &bytes,
                         GetCurrentProcess(), 0)) {
            for (ULONG at = 0; at < bytes;) {
                const auto* s = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&info[at]);
                if (!s->Size)
                    break;
                if (s->Type == CpuSetInformation) {
                    char line[80];
                    std::snprintf(line, sizeof(line), " %d(cache %d%s%s)",
                                  s->CpuSet.LogicalProcessorIndex, s->CpuSet.LastLevelCacheIndex,
                                  s->CpuSet.Parked ? " parked" : "",
                                  s->CpuSet.Allocated && !s->CpuSet.AllocatedToTargetProcess
                                      ? " other" : "");
                    sets_ += line;
                    if (!s->CpuSet.Allocated || s->CpuSet.AllocatedToTargetProcess) {
                        ids.push_back(s->CpuSet.Id);
                        cache.push_back(s->CpuSet.LastLevelCacheIndex);
                    }
                }
                at += s->Size;
            }
        }
        if (want_ >= 0 && want_ < static_cast<int>(ids.size()))
            use.push_back(ids[want_]);
        if (want_ == -2) {
            for (int c : cache) {
                std::vector<ULONG> same;
                for (size_t i = 0; i < ids.size(); ++i)
                    if (cache[i] == c)
                        same.push_back(ids[i]);
                if (same.size() > use.size())
                    use = same;
            }
            if (use.size() == ids.size())
                use.clear();
        }
        if (!use.empty() && SetThreadSelectedCpuSets(GetCurrentThread(), use.data(),
                                                     static_cast<ULONG>(use.size())))
            pinned_ = static_cast<int>(use.size());
        if (prio_ > 0)
            SetThreadPriority(GetCurrentThread(), prio_ > 1 ? THREAD_PRIORITY_HIGHEST
                                                            : THREAD_PRIORITY_ABOVE_NORMAL);
#endif
    }
    ~PassCoreScope() {
#if defined(_WIN32) && defined(XLLAMA_UWP)
        if (pinned_)
            SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0);
        if (prio_ > 0)
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
#endif
    }
    PassCoreScope(const PassCoreScope&) = delete;
    PassCoreScope& operator=(const PassCoreScope&) = delete;

    std::string line() const {
        std::string s = "[xllama] pass cores: want=" + std::to_string(want_) +
                        " pinned=" + std::to_string(pinned_) + " prio=" + std::to_string(prio_) +
                        " moves=" + std::to_string(PassCores::moves) + " passes";
        for (int i = 0; i < 16; ++i)
            if (PassCores::count[i])
                s += " c" + std::to_string(i) + "=" + std::to_string(PassCores::count[i]);
        return s + " | sets" + sets_ + "\n";
    }

  private:
    int want_ = -1, prio_ = 0;
    int pinned_ = 0; // how many cores the thread may use, 0 = not limited
    std::string sets_;
};

} // namespace xllama
