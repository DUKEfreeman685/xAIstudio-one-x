// SET_ROWS: float rows of X into f16 rows Z[i] of Y (the KV cache). c0 = values per row (even),
// c1 = X row stride, c2 = Y row stride (bytes), c3 = index stride (4: i32, 8: i64). Round to nearest, as the CPU's F16C does.
cbuffer Params : register(b0) { uint c0; uint c1; uint c2; uint c3; uint c4; uint c5; uint c6; uint c7; };
RWByteAddressBuffer Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Z : register(u2);
uint half_near(float x) {
    const uint h = f32tof16(x) & 0xffffu;
    const uint up = h + 1u, dn = h - 1u; const float a = abs(x);
    const float e0 = abs(abs(f16tof32(h)) - a), e1 = abs(abs(f16tof32(up)) - a);
    const float e2 = (h & 0x7fffu) != 0u ? abs(abs(f16tof32(dn)) - a) : 1e30;
    uint r = h; float e = e0;
    if ((up & 0x7c00u) != 0x7c00u && (e1 < e || (e1 == e && (r & 1u) != 0u))) { r = up; e = e1; }
    if (e2 < e || (e2 == e && (r & 1u) != 0u)) r = dn;
    return r;
}
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x * 2u >= c0) return;
    const uint2 v = X.Load2(id.y * c1 + id.x * 8u);
    Y.Store(Z.Load(id.y * c3) * c2 + id.x * 4u, half_near(asfloat(v.x)) | (half_near(asfloat(v.y)) << 16));
}
