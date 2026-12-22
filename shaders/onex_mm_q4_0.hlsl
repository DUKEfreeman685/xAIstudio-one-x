// block_q4_0 = { half d; uint8 qs[16]; } = 18 B; low nibbles are elements 0..15,
// high nibbles 16..31; value = (nibble - 8) * d. A thread owns half a block:
// 8 low-nibble weights (elements 8h..8h+7) and 8 high-nibble ones (16+8h..).
#include "onex_mm.hlsli"
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * ROWS, col0 = gid.y * COLS, it = tid & 15u, b = it >> 1, h = it & 1u;
    float acc[ROWS * COLS];
    [unroll] for (uint i = 0; i < ROWS * COLS; ++i) acc[i] = 0.0;
    for (uint blk = tid >> 4; blk < P_nchunk; blk += 4u) {
        const uint e = ((blk * 8u + b) * 32u + 8u * h) * 4u;
        float4 xa[COLS], xb[COLS], xc[COLS], xd[COLS]; float sx[COLS];
        [unroll] for (uint c = 0; c < COLS; ++c) {
            const uint xo = min(col0 + c, P_ncols - 1u) * P_xstride + e;
            xa[c] = asfloat(X.Load4(xo)); xb[c] = asfloat(X.Load4(xo + 16u));
            xc[c] = asfloat(X.Load4(xo + 64u)); xd[c] = asfloat(X.Load4(xo + 80u));
            sx[c] = -8.0 * dot(xa[c] + xb[c] + xc[c] + xd[c], 1.0);
        }
        [unroll] for (uint r = 0; r < ROWS; ++r) {
            const uint bb = min(row0 + r, P_n - 1u) * P_wrow + (blk * 8u + b) * 18u;
            const uint q = bb + 2u + 8u * h;           // 2-byte aligned: 3 dwords cover it
            const uint3 v = W.Load3(q & ~3u);
            const bool odd = (q & 2u) != 0u;
            const uint q0 = odd ? (v.x >> 16) | (v.y << 16) : v.x;
            const uint q1 = odd ? (v.y >> 16) | (v.z << 16) : v.y;
            const float d = f16tof32(ld16(bb));
            const float4 wa = bytes4(q0 & 0x0F0F0F0Fu), wb = bytes4(q1 & 0x0F0F0F0Fu);
            const float4 wc = bytes4((q0 >> 4) & 0x0F0F0F0Fu), wd = bytes4((q1 >> 4) & 0x0F0F0F0Fu);
            [unroll] for (uint c = 0; c < COLS; ++c)
                acc[c * ROWS + r] += d * (dot(wa, xa[c]) + dot(wb, xb[c]) + dot(wc, xc[c]) + dot(wd, xd[c]) + sx[c]);
        }
    }
    reduce_store(acc, tid, row0, col0);
}
