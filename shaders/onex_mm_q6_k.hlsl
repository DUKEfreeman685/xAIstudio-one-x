// block_q6_K = { uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; } = 210 B,
// laid out as in ggml_d3d12_mmv_q6_k.hlsl; value = d * scale * (q6 - 32).
#include "onex_mm.hlsli"
uint ld32(uint a) {
    const uint2 v = W.Load2(a & ~3u);
    return (a & 2u) != 0u ? (v.x >> 16) | (v.y << 16) : v.x;
}
float sb(uint w, uint i) { return (float)(asint(w << (24u - 8u * i)) >> 24); }
float4 q6(uint ql, uint qh, uint a, uint b) { return bytes4(((ql >> a) & 0x0F0F0F0Fu) | (((qh >> b) & 0x03030303u) << 4)); }
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * ROWS, col0 = gid.y * COLS, it = tid & 15u, v = it >> 3, l0 = 4u * (it & 7u), is = l0 >> 4;
    float acc[ROWS * COLS];
    [unroll] for (uint i = 0; i < ROWS * COLS; ++i) acc[i] = 0.0;
    for (uint blk = tid >> 4; blk < P_nchunk; blk += 4u) {
        const uint e = (blk * 256u + 128u * v + l0) * 4u;
        float4 xa[COLS], xb[COLS], xc[COLS], xd[COLS], sx[COLS];
        [unroll] for (uint c = 0; c < COLS; ++c) {
            const uint xo = min(col0 + c, P_ncols - 1u) * P_xstride + e;
            xa[c] = asfloat(X.Load4(xo)); xb[c] = asfloat(X.Load4(xo + 128u));
            xc[c] = asfloat(X.Load4(xo + 256u)); xd[c] = asfloat(X.Load4(xo + 384u));
            sx[c] = -32.0 * float4(dot(xa[c], 1.0), dot(xb[c], 1.0), dot(xc[c], 1.0), dot(xd[c], 1.0));
        }
        [unroll] for (uint r = 0; r < ROWS; ++r) {
            const uint bb = min(row0 + r, P_n - 1u) * P_wrow + blk * 210u;
            const uint la = ld32(bb + 64u * v + l0), lb = ld32(bb + 64u * v + 32u + l0), qh = ld32(bb + 128u + 32u * v + l0);
            const uint s0 = ld32(bb + 192u + 8u * v), s1 = ld32(bb + 196u + 8u * v);
            const float4 sc = f16tof32(ld16(bb + 208u)) * float4(sb(s0, is), sb(s0, is + 2u), sb(s1, is), sb(s1, is + 2u));
            const float4 wa = q6(la, qh, 0u, 0u), wb = q6(lb, qh, 0u, 2u), wc = q6(la, qh, 4u, 4u), wd = q6(lb, qh, 4u, 6u);
            [unroll] for (uint c = 0; c < COLS; ++c)
                acc[c * ROWS + r] += dot(sc, float4(dot(wa, xa[c]), dot(wb, xb[c]), dot(wc, xc[c]), dot(wd, xd[c])) + sx[c]);
        }
    }
    reduce_store(acc, tid, row0, col0);
}
