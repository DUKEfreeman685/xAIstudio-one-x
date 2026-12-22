// Diagnostic, never shipped in a graph: reads the same weight bytes as a Q4_0 matmul and
// does nothing else, to measure the memory ceiling. Bound like onex_mm_q4_0 (4 rows per group).
#include "onex_common.hlsli"
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint base = gid.x * 4u * c3, end = min(base + 4u * c3, c0 * c3); uint4 a = 0;
    for (uint o = (base & ~15u) + tid * 16u; o < end; o += 1024u) a ^= W.Load4(o);
    if (tid < 4u && gid.x * 4u + tid < c0) Y[gid.x * 4u + tid] = (float)((a.x ^ a.y ^ a.z ^ a.w) & 255u) * 1e-3;
    else if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) Y[gid.x * 4u] = 0.0;
}
