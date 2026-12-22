// y = x / sqrt(mean(x^2) + eps), one group per row. c0 = ne0, c1/c2 = row strides, c3 = eps bits.
// 256 threads reading four values each: a 2048-wide row is two loads per thread.
#include "onex_common.hlsli"
groupshared float sums[256];
[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint xr = gid.x * c1, yr = gid.x * c2; uint i, j; float s = 0.0;
    for (i = tid * 4u; i < c0; i += 1024u) {
        const float4 x = asfloat(X.Load4((xr + i) * 4u));
        const float4 m = float4(uint4(i, i + 1u, i + 2u, i + 3u) < c0 ? 1.0 : 0.0);
        s += dot(x * m, x * m);
    }
    sums[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) { s = 0.0; [unroll] for (j = 0; j < 16u; ++j) s += sums[tid * 16u + j]; sums[tid * 16u] = s; }
    GroupMemoryBarrierWithGroupSync();
    s = 0.0; [unroll] for (j = 0; j < 16u; ++j) s += sums[j * 16u];
    const float k = rsqrt(s / (float)c0 + asfloat(c3));
    for (i = tid * 4u; i < c0; i += 1024u) {
        const float4 x = k * asfloat(X.Load4((xr + i) * 4u));
        Y[yr + i] = x.x;
        if (i + 1u < c0) Y[yr + i + 1u] = x.y;
        if (i + 2u < c0) Y[yr + i + 2u] = x.z;
        if (i + 3u < c0) Y[yr + i + 3u] = x.w;
    }
}
