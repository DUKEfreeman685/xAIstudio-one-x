// Q6_K float matmul for 2 to 8 columns (the output layer while guesses are checked).
// A thread takes one dword of low bits per row and step: 8 weights, 2 scale groups. The earlier
// kernel held 16 weights x 8 rows x 4 columns per thread and ran out of registers: 3.6 ms for
// 40960 x 2048 x 8 columns against 1.5 ms here. HALVES copies of ROWS rows run in one group, so
// the group covers as many rows as the kernel it replaces.
// block_q6_K = { uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; } = 210 B
#include "onex_common.hlsli"
#ifndef HALVES
#define HALVES 2
#endif
#define T 64
#define O (ROWS * COLS)
#define SEG (T / 16)
groupshared float red[O * T * HALVES];
uint ld32(uint a) {
    const uint2 v = W.Load2(a & ~3u);
    return (a & 2u) != 0u ? (v.x >> 16) | (v.y << 16) : v.x;
}
float sb(uint w, uint i) { return (float)(asint(w << (24u - 8u * i)) >> 24); }
[numthreads(T * HALVES, 1, 1)]
void CSMain(uint id : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tid = id % T, hf = id / T, base = hf * O * T;
    const uint row0 = (gid.x * HALVES + hf) * ROWS, col0 = gid.y * COLS;
    uint i, c, r;
    float acc[O];
    [unroll] for (i = 0; i < O; ++i) acc[i] = 0.0;
    for (uint piece = tid; piece * 8u < c1; piece += T) {
        const uint blk = piece >> 5, v = (piece >> 4) & 1u, u = (piece >> 3) & 1u, l0 = (piece & 7u) * 4u;
        const uint is = (l0 >> 4) + u * 2u, e = (blk * 256u + 128u * v + 32u * u + l0) * 4u;
        float4 xa[COLS], xb[COLS]; float2 sx[COLS];
        [unroll] for (c = 0; c < COLS; ++c) {
            const uint xo = min(col0 + c, c6 - 1u) * c4 + e;
            xa[c] = asfloat(X.Load4(xo)); xb[c] = asfloat(X.Load4(xo + 256u));
            sx[c] = -32.0 * float2(dot(xa[c], 1.0), dot(xb[c], 1.0));
        }
        [unroll] for (r = 0; r < ROWS; ++r) {
            const uint bb = min(row0 + r, c0 - 1u) * c3 + blk * 210u;
            const uint l = ld32(bb + 64u * v + 32u * u + l0), h = ld32(bb + 128u + 32u * v + l0) >> (2u * u);
            const uint s0 = ld32(bb + 192u + 8u * v), s1 = ld32(bb + 196u + 8u * v);
            const float2 k = f16tof32(ld16(bb + 208u)) * float2(sb(s0, is), sb(s1, is));
            const float4 wa = bytes4((l & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4));
            const float4 wb = bytes4(((l >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4));
            [unroll] for (c = 0; c < COLS; ++c)
                acc[c * ROWS + r] += dot(k, float2(dot(wa, xa[c]), dot(wb, xb[c])) + sx[c]);
        }
    }
    [unroll] for (i = 0; i < O; ++i) red[base + i * T + tid] = acc[i];
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint t = 0; t < (O * SEG + T - 1) / T; ++t) {
        const uint s = (t * T + tid) * 16u;
        if (s < O * T) {
            float z = 0.0; [unroll] for (i = 0; i < 16u; ++i) z += red[base + s + i];
            red[base + s] = z;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < O) {
        const uint row = row0 + tid % ROWS, col = col0 + tid / ROWS; float z = 0.0;
        [unroll] for (i = 0; i < SEG; ++i) z += red[base + tid * T + i * 16u];
        if (row < c0 && col < c6) Y[col * c5 + row] = z;
    }
}
