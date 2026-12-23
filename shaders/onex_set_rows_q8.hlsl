// One thread owns two 34-byte ggml Q8_0 blocks, so all stores are aligned.
// The first scale precedes 32 signed bytes, followed by the second scale and bytes.
cbuffer Params : register(b0) { uint width; uint xs; uint ys; uint zs; };
RWByteAddressBuffer Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Z : register(u2);
uint pack4(float4 f, float inv) {
    int4 q = (int4)round(clamp(f * inv, -127.0, 127.0));
    uint4 b = (uint4)q & 255u;
    return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}
[numthreads(8,1,1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x * 64 >= width) return;
    uint src = id.y * xs + id.x * 256;
    uint dst = Z.Load(id.y * zs) * ys + id.x * 68;
    uint carry = 0;
    [unroll] for (uint k = 0; k < 2; ++k) {
        float4 f[8], peak = 0;
        [unroll] for (uint i = 0; i < 8; ++i) {
            f[i] = asfloat(X.Load4(src + k*128 + i*16));
            peak = max(peak, abs(f[i]));
        }
        float m = max(max(peak.x,peak.y), max(peak.z,peak.w));
        float inv = m > 0 ? 127.0 / m : 0;
        uint scale = f32tof16(m / 127.0) & 65535u;
        if (k == 0) carry = scale;
        else Y.Store(dst+32, carry | (scale<<16));
        [unroll] for (uint j = 0; j < 8; ++j) {
            uint b = pack4(f[j], inv);
            if (k == 0) {
                Y.Store(dst+j*4, carry | (b<<16));
                carry = b>>16;
            } else Y.Store(dst+36+j*4,b);
        }
    }
}
