// SSM_CONV, one sequence: y[t][i] = sum_k w[i][k] * x[i][t + k]. c0 = d_inner, c1 = d_conv, c2 = x row, c3 = y row (floats).
#include "onex_common.hlsli"
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (id.x >= c0) return;
    float s = 0.0;
    for (uint k = 0; k < c1; ++k)
        s += asfloat(X.Load((id.x * c2 + id.y + k) * 4u)) * asfloat(W.Load((id.x * c1 + k) * 4u));
    Y[id.y * c3 + id.x] = s;
}
