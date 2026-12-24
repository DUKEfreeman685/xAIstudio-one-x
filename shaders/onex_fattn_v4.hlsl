#define HD 64
#define KV8 1
// FLASH_ATTN_EXT for HD-wide heads (64 or 128), f32 q, f16 k/v, optional f16 mask: online softmax
// (ggml_compute_forward_flash_attn_ext_f16), 64 threads sharing the kv cells. One group per (head, token,
// 64-wide part of the head): with 128 values to sum per thread the registers leave room for few waves on
// the GPU, 3-5 times slower than two groups that each read all of k and sum half of v.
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
// The 128-wide kernel writes one row per lane, then reads columns.
// Pad rows so adjacent writers hit adjacent LDS banks instead of one bank.
#if HD == 128
#define ACC_STRIDE 65
#else
#define ACC_STRIDE 64
#endif
// LDS-reduction: store the 64-wide rescaled partial outputs as packed f16 (2 per uint),
// halving acc from 64*64*4B=16KB to 64*32*4B=8KB so more threadgroups fit per CU.
#define ACC16_STRIDE (ACC_STRIDE / 2)
groupshared uint acc[64 * ACC16_STRIDE];
uint pk(float lo, float hi) { return f32tof16(lo) | (f32tof16(hi) << 16); }
groupshared float gm[64];
groupshared float gs[64];
float4 lo4(uint4 v) { return f16tof32(v & 0xffffu); }
float4 hi4(uint4 v) { return f16tof32(v >> 16); }
#ifndef KV8
#define VALUE_PART_BYTES 128u
#else
#define VALUE_PART_BYTES 68u
// Unpack 8 signed bytes into even/odd lanes, matching the half kernel.
float4 even8(uint2 b) {
    return (float4)(int4(b.x << 24,b.x << 8,b.y << 24,b.y << 8) >> 24);
}
float4 odd8(uint2 b) {
    return (float4)(int4(b.x << 16,b.x,b.y << 16,b.y) >> 24);
}
// HD64. Read exactly the 17 dwords of two Q8_0 blocks.
#define HEAD(B,addr) uint addr0 = (addr); uint4 w0=B.Load4(addr0), w1=B.Load4(addr0+16u); \
    uint w2=B.Load(addr0+32u); uint4 w3=B.Load4(addr0+36u), w4=B.Load4(addr0+52u); \
    float d0=f16tof32(w0.x&65535u),d1=f16tof32(w2>>16); \
    w0=(w0>>16)|(uint4(w0.yzw,w1.x)<<16); w1=(w1>>16)|(uint4(w1.yzw,w2)<<16)
#define READ_PAIR(j) uint4 four = j<2 ? w0 : j<4 ? w1 : j<6 ? w3 : w4; \
    uint2 pair = (j&1u) ? four.zw : four.xy; float ds = j<4 ? d0 : d1
#endif
[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint h = gid.x, tok = gid.y; uint i;
    if (tid < HD / 4) gq[tid] = asfloat(Q.Load4(tok * q_tok + h * q_head + tid * 16u));
    GroupMemoryBarrierWithGroupSync();
    const uint kb = (h / gqa_k) * k_head, vb = (h / gqa_v) * v_head + gid.z * VALUE_PART_BYTES, mb = tok * m_row;
    float mx = -1e30, s = 0.0; float4 a[16];
    [unroll] for (i = 0; i < 16u; ++i) a[i] = 0.0;
    for (uint c = tid; c < n_kv; c += 64u) {
        float bias = 0.0;
        if (has_mask != 0u) {
            const uint mo = mb + c * 2u, w = M.Load(mo & ~3u);
            bias = f16tof32((mo & 2u) != 0u ? w >> 16 : w & 0xffffu);
        }
        if (bias > -60000.0) {
            float d = 0.0; uint j;
            {
            HEAD(K,kb + c * k_cell);
            // two f16 per dword: lanes of v are elements 0,2,4,6 (low) and 1,3,5,7 (high)
            [unroll] for (j = 0; j < HD / 8; ++j) {
#ifdef KV8
                READ_PAIR(j);
                const float4 q0 = gq[j * 2u], q1 = gq[j * 2u + 1u];
                d += ds * (dot(even8(pair), float4(q0.xz,q1.xz)) + dot(odd8(pair), float4(q0.yw,q1.yw)));
#else
                const uint4 v = K.Load4(kb + c * k_cell + j * 16u); const float4 q0 = gq[j * 2u], q1 = gq[j * 2u + 1u];
                d += dot(lo4(v), float4(q0.xz, q1.xz)) + dot(hi4(v), float4(q0.yw, q1.yw));
#endif
            }
            }
            d = d * scale + bias;
            const bool up = d > mx;
            const float ms = up ? exp(mx - d) : 1.0, vs = up ? 1.0 : exp(d - mx);
            mx = up ? d : mx; s = s * ms + vs;
            // Two Q4_0 blocks with sixteen packed bytes per scale.
            uint baseV=vb+c*v_cell;
            uint4 first=V.Load4(baseV), last=V.Load4(baseV+20);
            uint mid=V.Load(baseV+16);
            float dA=f16tof32(first.x&65535u), dB=f16tof32(mid>>16);
            first=(first>>16)|(uint4(first.yzw,mid)<<16);
            [unroll] for(j=0;j<8;j++) {
                uint4 bytes=j<4 ? first : last;
                uint ix=(j&1u)*2u, shift=(j&2u)*2u;
                uint2 packed=uint2(bytes[ix],bytes[ix+1])>>shift;
                float4 ev=(float4)(uint4(packed.x,packed.x>>16,packed.y,packed.y>>16)&15u)-8.0;
                float4 od=(float4)(uint4(packed.x>>8,packed.x>>24,packed.y>>8,packed.y>>24)&15u)-8.0;
                float mult=vs*(j<4?dA:dB);
                a[j*2u]=a[j*2u]*ms+mult*ev;
                a[j*2u+1u]=a[j*2u+1u]*ms+mult*od;
            }
        }
    }
    gm[tid] = mx;
    GroupMemoryBarrierWithGroupSync();
    float top = -1e30;
    for (i = 0; i < 64u; ++i) top = max(top, gm[i]);
    const float w = s > 0.0 ? exp(mx - top) : 0.0;
    gs[tid] = s * w;
    [unroll] for (i = 0; i < 8u; ++i) {
        const float4 e = a[i * 2u] * w, o = a[i * 2u + 1u] * w; const uint b = tid * ACC16_STRIDE + i * 4u;
        // columns (i*8 + {0,1})=(e.x,o.x), {2,3}=(e.y,o.y), {4,5}=(e.z,o.z), {6,7}=(e.w,o.w)
        acc[b] = pk(e.x, o.x); acc[b + 1u] = pk(e.y, o.y); acc[b + 2u] = pk(e.z, o.z); acc[b + 3u] = pk(e.w, o.w);
    }
    GroupMemoryBarrierWithGroupSync();
    float t = 0.0, r = 0.0; const uint col = tid >> 1u, hi = tid & 1u;
    for (i = 0; i < 64u; ++i) { t += gs[i]; const uint u = acc[i * ACC16_STRIDE + col]; r += f16tof32(hi ? (u >> 16) : (u & 0xffffu)); }
    Y[tok * y_tok + h * y_head + gid.z * 64u + tid] = t > 0.0 ? r / t : 0.0;
}
