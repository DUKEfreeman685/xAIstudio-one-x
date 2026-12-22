// FLASH_ATTN_EXT for HD-wide heads (64 or 128), f32 q, f16 k/v, optional f16 mask: online softmax
// (ggml_compute_forward_flash_attn_ext_f16), 64 threads sharing the kv cells. One group per (head, token).
#ifndef HD
#define HD 64
#endif
cbuffer Params : register(b0) {
    uint n_kv; uint heads; uint q_tok; uint q_head;      // strides in bytes
    uint k_cell; uint k_head; uint v_cell; uint v_head;
    uint gqa_k; uint gqa_v; uint m_row; uint has_mask; float scale; uint y_tok; uint y_head; uint pad;
};
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer Q : register(u1);
RWByteAddressBuffer K : register(u2);
RWByteAddressBuffer V : register(u3);
RWByteAddressBuffer M : register(u4);
groupshared float4 gq[HD / 4];
groupshared float acc[64 * 64]; // 64 elements at a time: 128 at once would pass the 32 KB limit
groupshared float gm[64];
groupshared float gs[64];
float4 lo4(uint4 v) { return f16tof32(v & 0xffffu); }
float4 hi4(uint4 v) { return f16tof32(v >> 16); }
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint h = gid.x, tok = gid.y; uint i;
    if (tid < HD / 4) gq[tid] = asfloat(Q.Load4(tok * q_tok + h * q_head + tid * 16u));
    GroupMemoryBarrierWithGroupSync();
    const uint kb = (h / gqa_k) * k_head, vb = (h / gqa_v) * v_head, mb = tok * m_row;
    float mx = -1e30, s = 0.0; float4 a[HD / 4];
    [unroll] for (i = 0; i < HD / 4; ++i) a[i] = 0.0;
    for (uint c = tid; c < n_kv; c += 64u) {
        float bias = 0.0;
        if (has_mask != 0u) {
            const uint mo = mb + c * 2u, w = M.Load(mo & ~3u);
            bias = f16tof32((mo & 2u) != 0u ? w >> 16 : w & 0xffffu);
        }
        if (bias > -60000.0) {
            float d = 0.0; uint j;
            // two f16 per dword: lanes of v are elements 0,2,4,6 (low) and 1,3,5,7 (high)
            [unroll] for (j = 0; j < HD / 8; ++j) {
                const uint4 v = K.Load4(kb + c * k_cell + j * 16u); const float4 q0 = gq[j * 2u], q1 = gq[j * 2u + 1u];
                d += dot(lo4(v), float4(q0.xz, q1.xz)) + dot(hi4(v), float4(q0.yw, q1.yw));
            }
            d = d * scale + bias;
            const bool up = d > mx;
            const float ms = up ? exp(mx - d) : 1.0, vs = up ? 1.0 : exp(d - mx);
            mx = up ? d : mx; s = s * ms + vs;
            [unroll] for (j = 0; j < HD / 8; ++j) {
                const uint4 v = V.Load4(vb + c * v_cell + j * 16u);
                a[j * 2u] = a[j * 2u] * ms + vs * lo4(v); a[j * 2u + 1u] = a[j * 2u + 1u] * ms + vs * hi4(v);
            }
        }
    }
    gm[tid] = mx;
    GroupMemoryBarrierWithGroupSync();
    float top = -1e30;
    for (i = 0; i < 64u; ++i) top = max(top, gm[i]);
    const float w = s > 0.0 ? exp(mx - top) : 0.0;
    gs[tid] = s * w;
    [unroll] for (uint part = 0; part < HD / 64; ++part) {
        if (part != 0u) GroupMemoryBarrierWithGroupSync();
        [unroll] for (i = 0; i < 8u; ++i) {
            const float4 e = a[part * 16u + i * 2u] * w, o = a[part * 16u + i * 2u + 1u] * w; const uint b = tid * 64u + i * 8u;
            acc[b] = e.x; acc[b + 2u] = e.y; acc[b + 4u] = e.z; acc[b + 6u] = e.w;
            acc[b + 1u] = o.x; acc[b + 3u] = o.y; acc[b + 5u] = o.z; acc[b + 7u] = o.w;
        }
        GroupMemoryBarrierWithGroupSync();
        float t = 0.0, r = 0.0;
        for (i = 0; i < 64u; ++i) { t += gs[i]; r += acc[i * 64u + tid]; }
        Y[tok * y_tok + h * y_head + part * 64u + tid] = t > 0.0 ? r / t : 0.0;
    }
}
