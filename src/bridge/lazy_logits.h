// SPDX-License-Identifier: MIT
// Read a pass's logits where the GPU left them (the mapped readback ring)
// instead of copying every row into llama.cpp's buffer first: 512 KB per pass
// for two rows, of which the second is needed only when a guess was right.
//
// While enabled on the decoding thread, the d3d12 backend notes such a copy
// instead of making it. view() maps a pointer into llama.cpp's buffer to the
// noted source; fill() makes the copy for readers that need the buffer itself.
// The source is valid until the next submission, as the copy's source was.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xllama {

struct LazyLogits {
    static constexpr std::size_t kMinBytes = 64 * 1024;
    bool on = false;
    std::uint8_t* dst = nullptr;
    const std::uint8_t* src = nullptr;
    std::size_t size = 0;

    static LazyLogits& get() {
        static thread_local LazyLogits state;
        return state;
    }
    // The backend's side: true = noted, no copy needed now.
    bool note(void* to, const std::uint8_t* from, std::size_t bytes) {
        if (!on || bytes < kMinBytes)
            return false;
        fill(); // a second large read in one pass keeps the first correct
        dst = static_cast<std::uint8_t*>(to);
        src = from;
        size = bytes;
        return true;
    }
    void forget() {
        dst = nullptr;
        src = nullptr;
        size = 0;
    }
    void fill() {
        if (dst)
            std::memcpy(dst, src, size);
        forget();
    }
    const float* view(const float* p) const {
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        const auto b = reinterpret_cast<std::uintptr_t>(dst);
        if (!dst || a < b || a >= b + size)
            return p;
        return reinterpret_cast<const float*>(src + (a - b));
    }
};

// Enables it for one reply; the last pass's rows are in the buffer afterwards.
struct LazyLogitsScope {
    explicit LazyLogitsScope(bool on) {
        LazyLogits::get().on = on;
    }
    ~LazyLogitsScope() {
        LazyLogits::get().fill();
        LazyLogits::get().on = false;
    }
    LazyLogitsScope(const LazyLogitsScope&) = delete;
    LazyLogitsScope& operator=(const LazyLogitsScope&) = delete;
};

} // namespace xllama
