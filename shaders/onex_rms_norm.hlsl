// y = x / sqrt(mean(x^2) + eps), one group per row. c0 = ne0, c1/c2 = row strides, c3 = eps bits.
#include "onex_common.hlsli"
groupshared float sums[64];
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.x;
    float s = 0.0; uint i;
    for (i = tid; i < c0; i += 64u) { const float x = asfloat(X.Load((row * c1 + i) * 4u)); s += x * x; }
    sums[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) sums[tid] += sums[tid + st];
        GroupMemoryBarrierWithGroupSync();
    }
    const float k = rsqrt(sums[0] / (float)c0 + asfloat(c3));
    for (i = tid; i < c0; i += 64u) Y[row * c2 + i] = k * asfloat(X.Load((row * c1 + i) * 4u));
}
