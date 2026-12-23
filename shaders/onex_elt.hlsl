// Row-wise ADD (0), MUL (1), SWIGLU (2: silu(a) * b), SCALE (3: a * c5 + c6), FILL (4: c6), SIGMOID (5),
// GATE (6: a * b, one b per row). b is a second host tensor
// (u2) or, with B_WEIGHT, one row of weights (t0). b stride 0 broadcasts a row.
#include "onex_common.hlsli"
#define P_ne0 c0
#define P_astride c1
#define P_ystride c2
#define P_op c3
#define P_bstride c4
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x >= P_ne0) return;
    if (P_op == 4u) { Y[id.y * P_ystride + id.x] = asfloat(c6); return; }
    const float a = asfloat(X.Load((id.y * P_astride + id.x) * 4u));
    if (P_op == 3u) { Y[id.y * P_ystride + id.x] = a * asfloat(c5) + asfloat(c6); return; }
    if (P_op == 5u) { Y[id.y * P_ystride + id.x] = 1.0 / (1.0 + exp(-a)); return; }
    const uint bo = (id.y * P_bstride + (P_op == 6u ? 0u : id.x)) * 4u;
#ifdef B_WEIGHT
    const float b = asfloat(W.Load(bo));
#else
    const float b = asfloat(Z.Load(bo));
#endif
    Y[id.y * P_ystride + id.x] = P_op == 0u ? a + b : (P_op == 1u || P_op == 6u ? a * b : a * b / (1.0 + exp(-a)));
}
