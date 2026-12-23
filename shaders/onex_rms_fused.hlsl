// RMS norm times one row of weights in one dispatch, optionally after an ADD whose sum is kept:
// [s = a + b;] y = s / sqrt(mean(s^2) + eps) * w. Rows a multiple of 4 wide. c0 = ne0, c1/c2 = input
// and output row strides, c3 = eps bits, c5 = b stride, c6 = sum stride (dwords).
#include "onex_common.hlsli"
RWByteAddressBuffer S : register(u3);
RWByteAddressBuffer G : register(u4); // the weights: small ones live with the activations
groupshared float sums[256];
[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint xr = gid.x * c1, yr = gid.x * c2; uint i, j; float s = 0.0;
#ifdef ADD
    const uint br = gid.x * c5, sr = gid.x * c6;
#endif
    // Keep the first 2048 elements in thread-local registers across the reduction.
    // Wider rows use the original second load for the remaining elements.
    float4 first = 0.0, second = 0.0;
    for (i = tid * 4u; i < c0; i += 1024u) {
#ifdef ADD
        const float4 x = asfloat(X.Load4((xr + i) * 4u)) + asfloat(Z.Load4((br + i) * 4u));
        S.Store4((sr + i) * 4u, asuint(x));
#else
        const float4 x = asfloat(X.Load4((xr + i) * 4u));
#endif
        if (i < 1024u) first = x;
        else if (i < 2048u) second = x;
        s += dot(x, x);
    }
    sums[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) { s = 0.0; [unroll] for (j = 0; j < 16u; ++j) s += sums[tid * 16u + j]; sums[tid * 16u] = s; }
    GroupMemoryBarrierWithGroupSync();
    s = 0.0; [unroll] for (j = 0; j < 16u; ++j) s += sums[j * 16u];
    const float k = rsqrt(s / (float)c0 + asfloat(c3));
    for (i = tid * 4u; i < c0; i += 1024u) {
        float4 v = (i < 1024u) ? first : second;
        [branch] if (i >= 2048u) {
#ifdef ADD
            v = asfloat(S.Load4((sr + i) * 4u));
#else
            v = asfloat(X.Load4((xr + i) * 4u));
#endif
        }
        const float4 y = k * v * asfloat(G.Load4(i * 4u));
        Y[yr + i] = y.x; Y[yr + i + 1u] = y.y; Y[yr + i + 2u] = y.z; Y[yr + i + 3u] = y.w;
    }
}
