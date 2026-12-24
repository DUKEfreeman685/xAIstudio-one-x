// Pre-pass of onex_prompt_mm: for each column and block of 32 inputs, -8 times their sum
// (Q4_0 stores weight + 8). One lane per block; every row of the matmul shares the result.
#include "onex_common.hlsli"
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { // c0 inputs per column, c1 bytes between columns, c2 columns
    if (id.x * 32u >= c0 || id.y >= c2) return;
    float v = 0.0;
    [unroll] for (uint i = 0; i < 8u; ++i) v += dot(asfloat(X.Load4(id.y * c1 + id.x * 128u + i * 16u)), 1.0);
    Y[id.y * (c0 / 32u) + id.x] = -8.0 * v;
}
