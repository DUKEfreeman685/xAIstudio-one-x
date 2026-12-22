// Memory-path probe (d3d12-pathprobe.txt), not part of any graph: read 128 MB once through a
// descriptor. MODE 0: 4096x2048 RGBA32UI texture, 1: typed buffer, 2: raw buffer.
#ifndef MODE
#define MODE 0
#endif
#if MODE == 0
Texture2D<uint4> T : register(t0);
uint4 get(uint2 p) { return T.Load(int3(p, 0)); }
#elif MODE == 1
Buffer<uint4> T : register(t0);
uint4 get(uint2 p) { return T[p.y * 4096u + p.x]; }
#else
ByteAddressBuffer T : register(t0);
uint4 get(uint2 p) { return T.Load4((p.y * 4096u + p.x) * 16u); }
#endif
RWByteAddressBuffer Y : register(u0);
#if MODE == 0
[numthreads(8, 8, 1)]
#else
[numthreads(64, 1, 1)]
#endif
void CSMain(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint4 a = 0;
#if MODE == 0 // 32 x 64 groups, each a 128 x 32 texel patch
    const uint2 o = gid.xy * uint2(128, 32) + tid.xy;
    [loop] for (uint y = 0; y < 32u; y += 8u)
        [loop] for (uint x = 0; x < 128u; x += 32u)
            [unroll] for (uint i = 0; i < 32u; i += 8u) a ^= get(o + uint2(x + i, y));
#else
    const uint o = (gid.y * 32u + gid.x) * 4096u + tid.x;
    [loop] for (uint x = 0; x < 4096u; x += 256u)
        [unroll] for (uint i = 0; i < 256u; i += 64u) { const uint t = o + x + i; a ^= get(uint2(t & 4095u, t >> 12)); }
#endif
    const uint v = a.x ^ a.y ^ a.z ^ a.w;
    if (v == 0x12345678u) Y.Store(0, v);
}
