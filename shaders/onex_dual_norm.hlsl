// One group per row. Preserve the reduction order of onex_rms_fused.
// c3/c4 are final/initial epsilon bits. All strides in float elements.
#include "onex_common.hlsli"
RWByteAddressBuffer S : register(u3);
RWByteAddressBuffer G : register(u4);
RWByteAddressBuffer P : register(u5);
groupshared float sums[256];

float scaleRow(uint tid, float s, uint eps) {
    sums[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) {
        s = 0.0;
        [unroll] for (uint j = 0; j < 16u; ++j) s += sums[tid * 16u + j];
        sums[tid * 16u] = s;
    }
    GroupMemoryBarrierWithGroupSync();
    s = 0.0;
    [unroll] for (uint k = 0; k < 16u; ++k) s += sums[k * 16u];
    return rsqrt(s / (float)c0 + asfloat(eps));
}

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint xr = gid.x * c1, yr = gid.x * c2;
    const uint br = gid.x * c5, sr = gid.x * c6;
    float4 first = 0.0, second = 0.0;
    uint i;
    float s = 0.0;
    for (i = tid * 4u; i < c0; i += 1024u) {
        float4 x = asfloat(X.Load4((xr + i) * 4u));
        if (i < 1024u) first = x;
        else if (i < 2048u) second = x;
        s += dot(x, x);
    }
    float a = scaleRow(tid, s, c4);
    // Finish reading the first reduction before reusing shared memory.
    GroupMemoryBarrierWithGroupSync();
    s = 0.0;
    for (i = tid * 4u; i < c0; i += 1024u) {
        float4 x = i < 1024u ? first : second;
        [branch] if (i >= 2048u) x = asfloat(X.Load4((xr + i) * 4u));
        precise float4 weighted = (a * x) * asfloat(P.Load4(i * 4u));
        precise float4 v = weighted + asfloat(Z.Load4((br + i) * 4u));
        S.Store4((sr + i) * 4u, asuint(v));
        if (i < 1024u) first = v;
        else if (i < 2048u) second = v;
        s += dot(v, v);
    }
    float b = scaleRow(tid, s, c3);
    for (i = tid * 4u; i < c0; i += 1024u) {
        float4 v = i < 1024u ? first : second;
        [branch] if (i >= 2048u) v = asfloat(S.Load4((sr + i) * 4u));
        float4 y = b * v * asfloat(G.Load4(i * 4u));
        Y[yr + i] = y.x; Y[yr + i + 1u] = y.y; Y[yr + i + 2u] = y.z; Y[yr + i + 3u] = y.w;
    }
}
