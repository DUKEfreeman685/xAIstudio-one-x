// FLASH_ATTN_EXT for 128-wide heads with Q8_0 k/v, for prompts (many tokens at once).
// onex_fattn.hlsl needs two groups per head and token because of registers, and both read every key.
// Here one group does the whole head: per chunk of 64 cells each lane scores one cell (keys are read once),
// then each lane sums 8 of the 128 columns over 16 of those cells. 512 tokens x 4096 cells: 26 ms, was 50 ms
// (96 ms with f16 k/v). For one token onex_fattn.hlsl is faster: it runs twice as many groups.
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
groupshared float4 gq[32];
groupshared float score[128];  // two chunks, used in turns: one barrier per chunk is enough
groupshared int gmax;          // running maximum, as an integer that sorts like the float
groupshared float acc[512];
groupshared float gs[64];
int key(float x) { const int i = asint(x); return i ^ ((i >> 31) & 0x7fffffff); }
float unkey(int i) { return asfloat(i ^ ((i >> 31) & 0x7fffffff)); }
// 8 signed bytes into even/odd lanes
float4 even8(uint2 b) { return (float4)(int4(b.x << 24, b.x << 8, b.y << 24, b.y << 8) >> 24); }
float4 odd8(uint2 b) { return (float4)(int4(b.x << 16, b.x, b.y << 16, b.y) >> 24); }
// 64 elements = two Q8_0 blocks = exactly 17 dwords
float dot64(uint at, uint q) {
    uint4 w0 = K.Load4(at), w1 = K.Load4(at + 16u); const uint w2 = K.Load(at + 32u);
    const uint4 w3 = K.Load4(at + 36u), w4 = K.Load4(at + 52u);
    const float d0 = f16tof32(w0.x & 65535u), d1 = f16tof32(w2 >> 16);
    w0 = (w0 >> 16) | (uint4(w0.yzw, w1.x) << 16); w1 = (w1 >> 16) | (uint4(w1.yzw, w2) << 16);
    float d = 0.0;
    [unroll] for (uint j = 0; j < 8u; ++j) {
        const uint4 four = j < 2 ? w0 : j < 4 ? w1 : j < 6 ? w3 : w4; const uint2 b = (j & 1u) ? four.zw : four.xy;
        const float4 q0 = gq[q + j * 2u], q1 = gq[q + j * 2u + 1u];
        d += (j < 4 ? d0 : d1) * (dot(even8(b), float4(q0.xz, q1.xz)) + dot(odd8(b), float4(q0.yw, q1.yw)));
    }
    return d;
}
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint h = gid.x, tok = gid.y; uint i;
    if (tid < 32u) gq[tid] = asfloat(Q.Load4(tok * q_tok + h * q_head + tid * 16u));
    if (tid == 0u) gmax = key(-1e30);
    GroupMemoryBarrierWithGroupSync();
    const uint col = tid / 4u, quarter = tid % 4u, mb = tok * m_row, kb = (h / gqa_k) * k_head;
    const uint vb = (h / gqa_v) * v_head + (col / 4u) * 34u, vo = 2u + (col % 4u) * 8u;
    const uint chunks = (n_kv + 63u) / 64u;
    float mx = -1e30, s = 0.0; float4 e = 0.0, o = 0.0;
    [loop] for (uint n = 0; n < chunks; ++n) {
        const uint c = n * 64u + tid, slot = (n & 1u) * 64u; float x = -1e30;
        if (c < n_kv) {
            float bias = 0.0;
            if (has_mask != 0u) {
                const uint mo = mb + c * 2u, w = M.Load(mo & ~3u);
                bias = f16tof32((mo & 2u) != 0u ? w >> 16 : w & 0xffffu);
            }
            if (bias > -60000.0) {
                x = (dot64(kb + c * k_cell, 0u) + dot64(kb + c * k_cell + 68u, 16u)) * scale + bias;
                InterlockedMax(gmax, key(x));
            }
        }
        score[slot + tid] = x;
        GroupMemoryBarrierWithGroupSync();
        // gmax may already hold a score of the next chunk: every lane rescales by its own mx at the end
        const float top = max(unkey(gmax), mx), ms = exp(mx - top);
        mx = top; e *= ms; o *= ms; s *= ms;
        [loop] for (i = 0; i < 16u; ++i) {
            const uint r = quarter * 16u + i; const float y = score[slot + r];
            if (y > -1e29) {
                const float g = exp(y - top); s += g;
                const uint at = vb + (n * 64u + r) * v_cell, ad = at + vo, sw = V.Load(at & ~3u);
                uint2 b = V.Load2(ad & ~3u);
                if ((ad & 2u) != 0u) b = (b >> 16) | (uint2(b.y, V.Load(ad + 6u)) << 16);
                const float gd = g * f16tof32((at & 2u) != 0u ? sw >> 16 : sw & 0xffffu);
                e += gd * even8(b); o += gd * odd8(b);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const float w = exp(mx - unkey(gmax)); const uint a = tid * 8u;
    gs[tid] = s * w; e *= w; o *= w;
    acc[a] = e.x; acc[a + 2u] = e.y; acc[a + 4u] = e.z; acc[a + 6u] = e.w;
    acc[a + 1u] = o.x; acc[a + 3u] = o.y; acc[a + 5u] = o.z; acc[a + 7u] = o.w;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint part = 0; part < 2u; ++part) {
        const uint cc = part * 64u + tid, g4 = (cc / 8u) * 4u; float t = 0.0, r = 0.0;
        [unroll] for (i = 0; i < 4u; ++i) { t += gs[g4 + i]; r += acc[(g4 + i) * 8u + cc % 8u]; }
        Y[tok * y_tok + h * y_head + cc] = t > 0.0 ? r / t : 0.0;
    }
}
