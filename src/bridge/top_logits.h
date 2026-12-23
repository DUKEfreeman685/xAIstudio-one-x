// SPDX-License-Identifier: MIT
// The highest logits of a row, without building llama.cpp's whole-vocabulary
// candidate array (65k-150k entries, each looked up by the penalties stage).
#pragma once

#include "xllama/sampling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#if defined(__AVX__)
    #include <immintrin.h>
#endif

namespace xllama {

// How many of the highest raw logits are certain to contain every candidate the
// chain can pick; 0 = no such bound. Penalties only lower the logits of at most
// kPenaltyLastN recent tokens, so those plus top_k cover the penalized top_k.
inline int sampler_keep(const SamplingConfig& sc) {
    if (sc.is_greedy())
        return 1;
    if (sc.top_k <= 0)
        return 0;
    if (sc.repetition_penalty <= 0.0f)
        return sc.top_k;
    return sc.repetition_penalty >= 1.0f ? sc.top_k + sampling_defaults::kPenaltyLastN : 0;
}

// Indices of the `keep` highest values, ascending by index; the lowest index
// wins a tie for one value, as an argmax scan does. NaN is never returned.
inline void top_logits(const float* v, int n, int keep, std::vector<std::int32_t>& out) {
    out.clear();
    if (n <= 0 || keep <= 0)
        return;
    const std::size_t want = static_cast<std::size_t>(keep), cap = want * 4 + 64;
    float floor = -std::numeric_limits<float>::infinity();
    const auto better = [v](std::int32_t a, std::int32_t b) {
        return v[a] > v[b] || (v[a] == v[b] && a < b);
    };
    const auto trim = [&] {
        if (out.size() <= want)
            return;
        std::nth_element(out.begin(), out.begin() + (want - 1), out.end(), better);
        out.resize(want);
        floor = v[out[want - 1]];
    };
    const auto offer = [&](int i) {
        if (v[i] > floor) {
            out.push_back(i);
            if (keep == 1) {
                out.front() = i;
                out.resize(1);
                floor = v[i];
            } else if (out.size() >= cap) {
                trim();
            }
        }
    };
    int i = 0;
#if defined(__AVX__)
    for (; i + 16 <= n; i += 16) {
        const __m256 f = _mm256_set1_ps(floor);
        const int m =
            _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), f, _CMP_GT_OQ)) |
            (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i + 8), f, _CMP_GT_OQ)) << 8);
        if (m)
            for (int j = 0; j < 16; ++j)
                if (m & (1 << j))
                    offer(i + j);
    }
#endif
    for (; i < n; ++i)
        offer(i);
    trim();
    std::sort(out.begin(), out.end());
}

} // namespace xllama
