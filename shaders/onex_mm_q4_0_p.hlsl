// Q4_0 float matmul, small steps: T threads split a row into pieces of STEP (4|8) weights, so a
// thread holds few registers and more waves fit on a SIMD. ROWS x COLS outputs per group.
#include "onex_common.hlsli"
#ifndef T
#define T 64
#endif
#ifndef STEP
#define STEP 8
#endif
#ifndef ROWS
#define ROWS 8
#endif
#ifndef COLS
#define COLS 4
#endif
#define O (ROWS * COLS)
#define SEG (T / 16)
#define P_n c0
#define P_k c1
#define P_wrow c3
#define P_xstride c4
#define P_ystride c5
#define P_ncols c6
groupshared float red[O * T];
[numthreads(T, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * ROWS, col0 = gid.y * COLS; uint i, c, r;
    float acc[O];
    [unroll] for (i = 0; i < O; ++i) acc[i] = 0.0;
#ifdef NIB
    // Both nibbles of the bytes read: weights k..k+3 and k+16..k+19 share one load and one scale, which
    // halves the weight reads per product (measured on the console: 0.31 instead of 0.44 ms).
    for (uint piece = tid; piece * 8u < P_k; piece += T) {
        const uint b = piece / 4u, at = (piece % 4u) * 4u, k = b * 32u + at;
        uint w[ROWS]; float d[ROWS]; float4 x[COLS];
        [unroll] for (r = 0; r < ROWS; ++r) {
#if PACK == 3 || PACK == 4
            const uint base = min(row0+r,P_n-1u)*P_wrow;
            d[r] = f16tof32(ld16(base+b*2u));
            const uint q = base + P_k/16u + piece*PACK;
#if PACK == 3
            const uint2 raw = W.Load2(q & ~3u);
            const uint shift = (q&3u)*8u;
            w[r] = shift == 0u ? raw.x : ((raw.x >> shift) | (raw.y << (32u-shift)));
#else
            w[r] = W.Load(q);
#endif
#else
            const uint bb = min(row0 + r, P_n - 1u) * P_wrow + b * 18u, q = bb + 2u + at;
            const uint2 v = W.Load2(q & ~3u);
            d[r] = f16tof32(ld16(bb)); w[r] = (q & 2u) != 0u ? (v.x >> 16) | (v.y << 16) : v.x;
#endif
        }
        [unroll] for (uint h = 0; h < 2u; ++h) {
            [unroll] for (c = 0; c < COLS; ++c)
                x[c] = asfloat(X.Load4(min(col0 + c, P_ncols - 1u) * P_xstride + (k + h * 16u) * 4u));
            [unroll] for (r = 0; r < ROWS; ++r) {
#if PACK == 3
                const uint codes = w[r] >> (12u*h);
                const float4 u = (float4((uint4(codes,codes>>3,codes>>6,codes>>9) & 7u)) - 4.0) * d[r];
#else
                const float4 u = bytes4((w[r] >> (h * 4u)) & 0x0F0F0F0Fu) * d[r] - 8.0 * d[r];
#endif
                [unroll] for (c = 0; c < COLS; ++c) {
                    const uint o = c * ROWS + r;
                    acc[o] = mad(u.x, x[c].x, acc[o]); acc[o] = mad(u.y, x[c].y, acc[o]);
                    acc[o] = mad(u.z, x[c].z, acc[o]); acc[o] = mad(u.w, x[c].w, acc[o]);
                }
            }
        }
    }
#else
    for (uint piece = tid; piece * STEP < P_k; piece += T) {
        const uint b = piece / (32u / STEP), part = piece % (32u / STEP), at = (part * STEP) & 15u, sh = part * STEP >= 16u ? 4u : 0u;
        float4 xa[COLS]; float sx[COLS];
#if STEP == 8
        float4 xb[COLS];
#endif
        [unroll] for (c = 0; c < COLS; ++c) {
            const uint xo = min(col0 + c, P_ncols - 1u) * P_xstride + piece * STEP * 4u;
            xa[c] = asfloat(X.Load4(xo)); sx[c] = -8.0 * dot(xa[c], 1.0);
#if STEP == 8
            xb[c] = asfloat(X.Load4(xo + 16u)); sx[c] -= 8.0 * dot(xb[c], 1.0);
#endif
        }
        [unroll] for (r = 0; r < ROWS; ++r) {
            const uint bb = min(row0 + r, P_n - 1u) * P_wrow + b * 18u, q = bb + 2u + at;
            const bool odd = (q & 2u) != 0u;
            const float d = f16tof32(ld16(bb));
#if STEP == 8
            const uint3 v = W.Load3(q & ~3u);
            const float4 wb = bytes4(((odd ? (v.y >> 16) | (v.z << 16) : v.y) >> sh) & 0x0F0F0F0Fu);
#else
            const uint2 v = W.Load2(q & ~3u);
#endif
            const float4 wa = bytes4(((odd ? (v.x >> 16) | (v.y << 16) : v.x) >> sh) & 0x0F0F0F0Fu);
            [unroll] for (c = 0; c < COLS; ++c)
#if STEP == 8
                acc[c * ROWS + r] += d * (dot(wa, xa[c]) + dot(wb, xb[c]) + sx[c]);
#else
                acc[c * ROWS + r] += d * (dot(wa, xa[c]) + sx[c]);
#endif
        }
    }
#endif
    [unroll] for (i = 0; i < O; ++i) red[i * T + tid] = acc[i];
    GroupMemoryBarrierWithGroupSync();
    // Pass 1: every 16 threads' share of an output into its first slot; pass 2: those.
    [unroll] for (uint t = 0; t < (O * SEG + T - 1) / T; ++t) {
        const uint s = (t * T + tid) * 16u;
        if (s < O * T) {
            float v = 0.0; [unroll] for (i = 0; i < 16u; ++i) v += red[s + i];
            red[s] = v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < O) {
        const uint row = row0 + tid % ROWS, col = col0 + tid / ROWS; float v = 0.0;
        [unroll] for (i = 0; i < SEG; ++i) v += red[tid * T + i * 16u];
        if (row < P_n && col < P_ncols) Y[col * P_ystride + row] = v;
    }
}
