#include "onex_common.hlsli"
// Matrix [K, n] x float columns. ROWS weight rows and COLS columns per group;
// 64 threads, each owning 16 consecutive weights of a 256-weight chunk.
#ifndef ROWS
#define ROWS 4
#endif
#ifndef COLS
#define COLS 1
#endif
#define P_n c0
#define P_nchunk c2
#define P_wrow c3
#define P_xstride c4
#define P_ystride c5
#define P_ncols c6
groupshared float red[ROWS * COLS * 64];

void reduce_store(float acc[ROWS * COLS], uint tid, uint row0, uint col0) {
    [unroll] for (uint i = 0; i < ROWS * COLS; ++i) red[i * 64u + tid] = acc[i];
    GroupMemoryBarrierWithGroupSync();
    // Each output is summed by 8 threads, then by one: two short LDS passes.
    const uint o = tid >> 3, part = tid & 7u;
    [unroll] for (uint p = 0; p < (ROWS * COLS + 7u) / 8u; ++p) {
        const uint e = p * 8u + o;
        if (e < ROWS * COLS) {
            const uint b = e * 64u + part * 8u;
            red[b] = red[b] + red[b + 1u] + red[b + 2u] + red[b + 3u] + red[b + 4u] + red[b + 5u] + red[b + 6u] + red[b + 7u];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < ROWS * COLS) {
        const uint r = row0 + tid % ROWS, c = col0 + tid / ROWS, b = tid * 64u;
        const float s = red[b] + red[b + 8u] + red[b + 16u] + red[b + 24u] + red[b + 32u] + red[b + 40u] + red[b + 48u] + red[b + 56u];
        if (r < P_n && c < P_ncols) Y[c * P_ystride + r] = s;
    }
}
