#ifndef ONEX_COMMON
#define ONEX_COMMON
// Xbox One X (cs_5_1) kernels. Activations stay float32: Scorpio has no int8 dot
// product, and emulating one costs far more than a native float multiply-add.
// Root signature: b0 constants, t0 weights, u0 output, u1 first input, u2 second input.
cbuffer Params : register(b0) {
    uint c0; uint c1; uint c2; uint c3; uint c4; uint c5; uint c6; uint c7;
};
ByteAddressBuffer W : register(t0);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Z : register(u2);

uint ld16(uint a) {
    const uint v = W.Load(a & ~3u);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}
// Four bytes 0..255 as floats: the (v >> 8k) & 255 form maps to cvt_f32_ubyteK.
float4 bytes4(uint v) {
    return float4((float)(v & 255u), (float)((v >> 8) & 255u), (float)((v >> 16) & 255u), (float)(v >> 24));
}
#endif
