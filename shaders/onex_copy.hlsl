// Strided 32-bit copy: c0 x rows values; element i of row r: X[r*c2 + i*c1] -> Y[r*c4 + i*c3] (dwords).
// With c5 = 1 the source row is Z[r] (GET_ROWS on a float tensor).
cbuffer Params : register(b0) { uint c0; uint c1; uint c2; uint c3; uint c4; uint c5; uint c6; uint c7; };
RWByteAddressBuffer Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Z : register(u2);
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x >= c0) return;
    const uint r = c5 != 0u ? Z.Load(id.y * 4u) : id.y;
    Y.Store((id.y * c4 + id.x * c3) * 4u, X.Load((r * c2 + id.x * c1) * 4u));
}
