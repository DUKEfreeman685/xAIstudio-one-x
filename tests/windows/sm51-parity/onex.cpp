// SPDX-License-Identifier: MIT
// Checks every One X kernel (float32 activations, cs_5_1) against scalar CPU math on WARP.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <random>
#include <vector>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
#include "sm51/onex_mm_q4_0_r4c1.h"
#include "sm51/onex_mm_q4_0_r8c1.h"
#include "sm51/onex_mm_q4_0_r16c1.h"
#include "sm51/onex_mm_q4_0_r4c4.h"
#include "sm51/onex_mm_q4_0_r8c4.h"
#include "sm51/onex_mm_q6_k_r4c1.h"
#include "sm51/onex_mm_q6_k_r8c1.h"
#include "sm51/onex_mm_q6_k_r16c1.h"
#include "sm51/onex_mm_q6_k_r4c4.h"
#include "sm51/onex_mm_q6_k_r8c4.h"
#include "sm51/onex_mm_q4_0_r4c8.h"
#include "sm51/onex_mm_q4_0_r8c8.h"
#include "sm51/onex_mm_q4_0_r4c16.h"
#include "sm51/onex_mm_q4_0_r2c2.h"
#include "sm51/onex_mm_q4_0_r4c2.h"
#include "sm51/onex_mm_q4_0_r8c2.h"
#include "sm51/onex_mm_q6_k_r4c2.h"
#include "sm51/onex_elt_h.h"
#include "sm51/onex_elt_w.h"
#include "sm51/onex_rms_norm.h"
#include "sm51/onex_rms_mul.h"
#include "sm51/onex_add_rms_mul.h"
#include "sm51/onex_fattn.h"
#include "sm51/onex_fattn_128.h"
#include "sm51/onex_set_rows_f16.h"
#include "sm51/onex_copy.h"
#include "sm51/onex_ssm_conv.h"

#define CHECK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { std::printf("%s failed 0x%08lx\n", #x, (unsigned long)h_); std::exit(1); } } while (0)
static ComPtr<ID3D12Device> dev;
static ComPtr<ID3D12Resource> buffer(const void* data, size_t bytes) {
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_CUSTOM; hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK; hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = (bytes + 271) & ~size_t(255); rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> r; CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)));
    void* p; CHECK(r->Map(0, nullptr, &p)); std::memset(p, 0, rd.Width); if (data) std::memcpy(p, data, bytes); r->Unmap(0, nullptr); return r;
}

static UINT groups_z = 1;
static std::vector<float> run(const void* code, size_t size, const uint32_t* k, ID3D12Resource* w, ID3D12Resource* x, ID3D12Resource* z, size_t ny, UINT gx, UINT gy, ID3D12Resource* u3 = nullptr, ID3D12Resource* u4 = nullptr, UINT nk = 8) {
    D3D12_ROOT_PARAMETER p[7] = {}; p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 16;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; for (int i = 2; i < 7; ++i) { p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[i].Descriptor.ShaderRegister = i - 2; }
    D3D12_ROOT_SIGNATURE_DESC sd = {7, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE}; ComPtr<ID3DBlob> sig, e; CHECK(D3D12SerializeRootSignature(&sd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &e));
    ComPtr<ID3D12RootSignature> rs; CHECK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {}; pd.pRootSignature = rs.Get(); pd.CS = {code, size}; ComPtr<ID3D12PipelineState> pso; CHECK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));
    D3D12_COMMAND_QUEUE_DESC qd = {}; ComPtr<ID3D12CommandQueue> q; CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> al; CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al))); ComPtr<ID3D12GraphicsCommandList> cl; CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), pso.Get(), IID_PPV_ARGS(&cl)));
    auto y = buffer(nullptr, ny * 4); cl->SetComputeRootSignature(rs.Get()); cl->SetComputeRoot32BitConstants(0, nk, k, 0); cl->SetComputeRootUnorderedAccessView(5, (u3 ? u3 : x)->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(6, (u4 ? u4 : x)->GetGPUVirtualAddress());
    cl->SetComputeRootShaderResourceView(1, w->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(2, y->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(3, x->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(4, z->GetGPUVirtualAddress());
    cl->Dispatch(gx, gy, groups_z); CHECK(cl->Close()); ID3D12CommandList* ls[] = {cl.Get()}; q->ExecuteCommandLists(1, ls);
    ComPtr<ID3D12Fence> f; CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f))); CHECK(q->Signal(f.Get(), 1)); CHECK(f->SetEventOnCompletion(1, nullptr)); CHECK(dev->GetDeviceRemovedReason());
    std::vector<float> o(ny); void* m; CHECK(y->Map(0, nullptr, &m)); std::memcpy(o.data(), m, ny * 4); y->Unmap(0, nullptr); return o;
}
static double half(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return double(h & 0x8000 ? -1 : 1) * std::ldexp(1.0 + (h & 1023) / 1024.0, ((h >> 10) & 31) - 15); }
static double halfx(uint16_t h) { const int e = (h >> 10) & 31; const double s = h & 0x8000 ? -1 : 1; return e == 31 ? s * INFINITY : e ? s * std::ldexp(1.0 + (h & 1023) / 1024.0, e - 15) : s * std::ldexp((h & 1023) / 1024.0, -14); }
static uint16_t tohalf(double v) { // nearest, ties to even, by search over the magnitude
    const double a = std::fabs(v); unsigned lo = 0, hi = 0x7bff; while (lo < hi) { const unsigned m = (lo + hi + 1) / 2; if (halfx(uint16_t(m)) <= a) lo = m; else hi = m - 1; }
    if (lo < 0x7bff) { const double d0 = a - halfx(uint16_t(lo)), d1 = halfx(uint16_t(lo + 1)) - a; if (d1 < d0 || (d1 == d0 && (lo & 1))) ++lo; } return uint16_t(lo | (std::signbit(v) ? 0x8000 : 0)); }
static double q40(const uint8_t* row, unsigned i) { const uint8_t* b = row + i / 32 * 18; const unsigned j = i % 32; const int n = j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4; return half(b) * (n - 8); }
static double q6k(const uint8_t* row, unsigned i) {
    const uint8_t* b = row + i / 256 * 210; const unsigned j = i % 256, v = j / 128, k = j % 128, t = k / 32, l = k % 32;
    const uint8_t ql = b[64 * v + l + ((t & 1) ? 32 : 0)], qh = b[128 + 32 * v + l]; const int q = (t < 2 ? ql & 15 : ql >> 4) | (((qh >> (2 * t)) & 3) << 4);
    return half(b + 208) * double(int8_t(b[192 + 8 * v + l / 16 + 2 * t])) * (q - 32);
}
static int bad = 0;
static void judge(const char* name, unsigned c, const std::vector<double>& ref, const std::vector<float>& got, double tol) {
    double peak = 0, diff = 0; bool fin = true; for (size_t i = 0; i < ref.size(); ++i) { fin = fin && std::isfinite(got[i]); peak = std::fmax(peak, std::fabs(ref[i])); diff = std::fmax(diff, std::fabs(ref[i] - got[i])); }
    const bool ok = fin && peak > 0 && diff <= peak * tol; bad += !ok; std::printf("%s %-16s case=%u peak=%.5g max_diff=%.3g\n", ok ? "PASS" : "FAIL", name, c, peak, diff);
}
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ComPtr<IDXGIFactory4> fac; ComPtr<IDXGIAdapter1> ad; CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&fac))); CHECK(fac->EnumWarpAdapter(IID_PPV_ARGS(&ad))); CHECK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
    std::mt19937 rng(11); std::normal_distribution<float> N(0.f, 1.f);
    struct M { const char* name; const void* code; size_t size; bool q6; unsigned rows, cols; };
    const M ms[] = {
        {"mm_q4_0_r4c1", kOnex_mm_q4_0_r4c1, kOnex_mm_q4_0_r4c1Size, false, 4, 1},
        {"mm_q4_0_r8c1", kOnex_mm_q4_0_r8c1, kOnex_mm_q4_0_r8c1Size, false, 8, 1},
        {"mm_q4_0_r16c1", kOnex_mm_q4_0_r16c1, kOnex_mm_q4_0_r16c1Size, false, 16, 1},
        {"mm_q4_0_r4c4", kOnex_mm_q4_0_r4c4, kOnex_mm_q4_0_r4c4Size, false, 4, 4},
        {"mm_q4_0_r8c4", kOnex_mm_q4_0_r8c4, kOnex_mm_q4_0_r8c4Size, false, 8, 4},
        {"mm_q4_0_r4c8", kOnex_mm_q4_0_r4c8, kOnex_mm_q4_0_r4c8Size, false, 4, 8},
        {"mm_q4_0_r8c8", kOnex_mm_q4_0_r8c8, kOnex_mm_q4_0_r8c8Size, false, 8, 8},
        {"mm_q4_0_r4c16", kOnex_mm_q4_0_r4c16, kOnex_mm_q4_0_r4c16Size, false, 4, 16},
        {"mm_q4_0_r2c2", kOnex_mm_q4_0_r2c2, kOnex_mm_q4_0_r2c2Size, false, 2, 2},
        {"mm_q4_0_r4c2", kOnex_mm_q4_0_r4c2, kOnex_mm_q4_0_r4c2Size, false, 4, 2},
        {"mm_q4_0_r8c2", kOnex_mm_q4_0_r8c2, kOnex_mm_q4_0_r8c2Size, false, 8, 2},
        {"mm_q6_k_r4c2", kOnex_mm_q6_k_r4c2, kOnex_mm_q6_k_r4c2Size, true, 4, 2},
        {"mm_q6_k_r4c1", kOnex_mm_q6_k_r4c1, kOnex_mm_q6_k_r4c1Size, true, 4, 1},
        {"mm_q6_k_r8c1", kOnex_mm_q6_k_r8c1, kOnex_mm_q6_k_r8c1Size, true, 8, 1},
        {"mm_q6_k_r16c1", kOnex_mm_q6_k_r16c1, kOnex_mm_q6_k_r16c1Size, true, 16, 1},
        {"mm_q6_k_r4c4", kOnex_mm_q6_k_r4c4, kOnex_mm_q6_k_r4c4Size, true, 4, 4},
        {"mm_q6_k_r8c4", kOnex_mm_q6_k_r8c4, kOnex_mm_q6_k_r8c4Size, true, 8, 4},
    };
    for (const M& m : ms) for (unsigned chunks : {1u, 4u, 9u}) {
        const unsigned n = 37, cols = m.cols == 1 ? 1 : m.cols + 2, K = chunks * 256, block = m.q6 ? 210 : 18, wrow = (m.q6 ? 210 : 144) * chunks, xf = K + 3, ys = n + 5;
        std::vector<uint8_t> w(size_t(wrow) * n); for (auto& v : w) v = uint8_t(rng());
        for (size_t b = 0; b < w.size(); b += block) { const uint16_t h = uint16_t(0x2000 | (rng() & 0x8fff)); std::memcpy(&w[b + (m.q6 ? 208 : 0)], &h, 2); }
        std::vector<float> x(size_t(xf) * cols); for (auto& v : x) v = N(rng);
        const uint32_t k[8] = {n, K, chunks, wrow, xf * 4, ys, cols, 0};
        auto wb = buffer(w.data(), w.size()), xb = buffer(x.data(), x.size() * 4);
        auto y = run(m.code, m.size, k, wb.Get(), xb.Get(), xb.Get(), size_t(ys) * cols, (n + m.rows - 1) / m.rows, (cols + m.cols - 1) / m.cols);
        std::vector<double> ref; std::vector<float> got; bool pad = true;
        for (unsigned c = 0; c < cols; ++c) for (unsigned r = 0; r < ys; ++r) {
            if (r >= n) { pad = pad && y[c * ys + r] == 0.f; continue; }
            double s = 0; const uint8_t* row = &w[size_t(r) * wrow]; for (unsigned i = 0; i < K; ++i) s += (m.q6 ? q6k(row, i) : q40(row, i)) * x[size_t(c) * xf + i];
            ref.push_back(s); got.push_back(y[c * ys + r]);
        }
        if (!pad) { ++bad; std::printf("FAIL %s wrote outside its rows\n", m.name); }
        judge(m.name, chunks, ref, got, 5e-6);
    }
    for (unsigned ne0 : {64u, 200u, 2048u, 8192u}) {
        const unsigned rows = 5, as = ne0 + 7, bs = ne0 + 2, ys = ne0 + 4; std::vector<float> a(size_t(as) * rows), b(size_t(bs) * rows); for (auto& v : a) v = 4 * N(rng); for (auto& v : b) v = N(rng);
        auto A = buffer(a.data(), a.size() * 4), B = buffer(b.data(), b.size() * 4);
        for (unsigned op = 0; op < 3; ++op) for (unsigned mode = 0; mode < 3; ++mode) { // same shape, one host row, one weight row
            const uint32_t k[8] = {ne0, as, ys, op, mode ? 0u : bs, 0, 0, 0};
            auto y = mode == 2 ? run(kOnex_elt_w, kOnex_elt_wSize, k, B.Get(), A.Get(), A.Get(), size_t(ys) * rows, (ne0 + 63) / 64, rows) : run(kOnex_elt_h, kOnex_elt_hSize, k, A.Get(), A.Get(), B.Get(), size_t(ys) * rows, (ne0 + 63) / 64, rows);
            std::vector<double> ref; std::vector<float> got;
            for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < ne0; ++i) { const double p = a[r * as + i], q = b[(mode ? 0 : r * bs) + i]; ref.push_back(op == 0 ? p + q : op == 1 ? p * q : p * q / (1 + std::exp(-p))); got.push_back(y[r * ys + i]); }
            char nm[32]; std::snprintf(nm, sizeof nm, "elt op%u mode%u", op, mode); judge(nm, ne0, ref, got, 2e-6);
        }
        for (unsigned op = 5; op < 7; ++op) { // sigmoid, and a gate with one value per row
            const uint32_t k[8] = {ne0, as, ys, op, bs, 0, 0, 0};
            auto y = run(kOnex_elt_h, kOnex_elt_hSize, k, A.Get(), A.Get(), B.Get(), size_t(ys) * rows, (ne0 + 63) / 64, rows);
            std::vector<double> ref; std::vector<float> got;
            for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < ne0; ++i) { const double p = a[r * as + i]; ref.push_back(op == 5 ? 1 / (1 + std::exp(-p)) : p * b[r * bs]); got.push_back(y[r * ys + i]); }
            char nm[32]; std::snprintf(nm, sizeof nm, "elt op%u", op); judge(nm, ne0, ref, got, 2e-6);
        }
        const float eps = 1e-5f; uint32_t k[8] = {ne0, as, ys}; std::memcpy(&k[3], &eps, 4);
        auto y = run(kOnex_rms_norm, kOnex_rms_normSize, k, A.Get(), A.Get(), A.Get(), size_t(ys) * rows, rows, 1); std::vector<double> ref; std::vector<float> got;
        for (unsigned r = 0; r < rows; ++r) { double s = 0; for (unsigned i = 0; i < ne0; ++i) s += double(a[r * as + i]) * a[r * as + i]; for (unsigned i = 0; i < ne0; ++i) { ref.push_back(a[r * as + i] / std::sqrt(s / ne0 + eps)); got.push_back(y[r * ys + i]); } }
        judge("rms_norm", ne0, ref, got, 2e-6);
        if (ne0 % 4 == 0) for (unsigned add : {0u, 1u}) { // norm * weights, alone and after a kept sum
            std::vector<float> zero(size_t(ys) * rows); auto S = buffer(zero.data(), zero.size() * 4); k[5] = bs; k[6] = ys;
            y = add ? run(kOnex_add_rms_mul, kOnex_add_rms_mulSize, k, B.Get(), A.Get(), B.Get(), size_t(ys) * rows, rows, 1, S.Get(), B.Get()) : run(kOnex_rms_mul, kOnex_rms_mulSize, k, A.Get(), A.Get(), A.Get(), size_t(ys) * rows, rows, 1, nullptr, B.Get());
            void* m; CHECK(S->Map(0, nullptr, &m)); std::memcpy(zero.data(), m, zero.size() * 4); S->Unmap(0, nullptr); ref.clear(); got.clear(); std::vector<double> sr; std::vector<float> sg;
            for (unsigned r = 0; r < rows; ++r) { std::vector<double> v(ne0); double s = 0; for (unsigned i = 0; i < ne0; ++i) { v[i] = double(a[r * as + i]) + (add ? double(b[r * bs + i]) : 0.0); s += v[i] * v[i]; }
                for (unsigned i = 0; i < ne0; ++i) { ref.push_back(v[i] / std::sqrt(s / ne0 + eps) * b[i]); got.push_back(y[r * ys + i]); if (add) { sr.push_back(v[i]); sg.push_back(zero[r * ys + i]); } } }
            judge(add ? "add_rms_mul" : "rms_mul", ne0, ref, got, 3e-6); if (add) judge("add_rms_mul sum", ne0, sr, sg, 2e-6);
        }
    }
    // attention: 8 query heads on 4 kv heads, permuted strides as in the KV cache, masked and unmasked
    for (unsigned D : {64u, 128u}) for (unsigned n_kv : {1u, 70u, 256u, 1024u}) for (unsigned masked : {0u, 1u}) {
        const unsigned H = 8, KH = 4, T = 3; std::vector<float> q(H * T * D); for (auto& v : q) v = N(rng);
        std::vector<uint16_t> kc(size_t(n_kv) * KH * D), vc(kc.size()), mk(size_t(n_kv) * T);
        for (auto& v : kc) v = tohalf(N(rng)); for (auto& v : vc) v = tohalf(N(rng)); for (unsigned t = 0; t < T; ++t) for (unsigned c = 0; c < n_kv; ++c) mk[t * n_kv + c] = c && (rng() % 3 == 0 || c > n_kv - n_kv / 4 + t) ? 0xfc00 : 0;
        const float scale = 0.125f; uint32_t k[16] = {n_kv, H, H * D * 4, D * 4, KH * D * 2, D * 2, KH * D * 2, D * 2, H / KH, H / KH, n_kv * 2, masked, 0, H * D, D, 0}; std::memcpy(&k[12], &scale, 4);
        auto Q = buffer(q.data(), q.size() * 4), Kb = buffer(kc.data(), kc.size() * 2), V = buffer(vc.data(), vc.size() * 2), Mb = buffer(mk.data(), mk.size() * 2);
        groups_z = D / 64; // one group per 64 elements of a head
        auto y = run(D == 64 ? (const void*)kOnex_fattn : kOnex_fattn_128, D == 64 ? kOnex_fattnSize : kOnex_fattn_128Size, k, Q.Get(), Q.Get(), Kb.Get(), q.size(), H, T, V.Get(), Mb.Get(), 16); std::vector<double> ref;
        for (unsigned t = 0; t < T; ++t) for (unsigned h = 0; h < H; ++h) {
            std::vector<double> s(n_kv); double top = -INFINITY, sum = 0; for (unsigned c = 0; c < n_kv; ++c) { double d = 0; for (unsigned i = 0; i < D; ++i) d += double(q[(t * H + h) * D + i]) * halfx(kc[(size_t(c) * KH + h / 2) * D + i]); s[c] = masked && mk[t * n_kv + c] ? -INFINITY : d * scale; top = std::fmax(top, s[c]); }
            for (auto& v : s) { v = std::exp(v - top); sum += v; } for (unsigned i = 0; i < D; ++i) { double o = 0; for (unsigned c = 0; c < n_kv; ++c) o += s[c] / sum * halfx(vc[(size_t(c) * KH + h / 2) * D + i]); ref.push_back(o); } }
        groups_z = 1;
        judge(D == 64 ? (masked ? "fattn masked" : "fattn") : (masked ? "fattn128 masked" : "fattn128"), n_kv, ref, y, 1e-5);
    }
    for (unsigned idx : {4u, 8u}) { // float rows into scattered f16 rows, bit exact; the other rows stay untouched
        const unsigned ne = 1024, rows = 5, dst = 9, xs = ne + 6; std::vector<float> x(size_t(xs) * rows); for (size_t i = 0; i < x.size(); ++i) x[i] = N(rng) * std::ldexp(1.f, int(rng() % 26) - 20); x[1] = 0; x[2] = 1.f + 1.f / 2048; x[3] = 1.f + 3.f / 2048;
        const unsigned to[rows] = {7, 0, 3, 8, 4}; std::vector<uint32_t> ids(rows * 2); for (unsigned i = 0; i < rows; ++i) ids[i * idx / 4] = to[i];
        const uint32_t k[8] = {ne, xs * 4, ne * 2, idx}; auto X = buffer(x.data(), x.size() * 4), I = buffer(ids.data(), ids.size() * 4); auto y = run(kOnex_set_rows_f16, kOnex_set_rows_f16Size, k, X.Get(), X.Get(), I.Get(), size_t(ne) * dst / 2, (ne / 2 + 63) / 64, rows);
        std::vector<uint16_t> g(size_t(ne) * dst), want(g.size()); std::memcpy(g.data(), y.data(), g.size() * 2); for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < ne; ++i) want[size_t(to[r]) * ne + i] = tohalf(x[size_t(r) * xs + i]);
        size_t wrong = 0; for (size_t i = 0; i < g.size(); ++i) if (g[i] != want[i] && ((g[i] | want[i]) & 0x7fff) != 0) { if (!wrong++) std::printf("  first %04x want %04x\n", g[i], want[i]); } bad += wrong != 0; std::printf("%s set_rows_f16 index=%u wrong=%zu\n", wrong ? "FAIL" : "PASS", idx, wrong);
    }
    for (unsigned ids : {0u, 1u}) { // transposed copy, and row gather
        const unsigned n = 200, rows = 6; std::vector<float> x(n * rows); for (auto& v : x) v = N(rng); const uint32_t id[rows] = {5, 0, 3, 3, 1, 2}; const uint32_t kt[8] = {n, 1, n, rows, 1, 0}, kg[8] = {n, 1, n, 1, n, 1};
        auto X = buffer(x.data(), x.size() * 4), I = buffer(id, sizeof id); auto y = run(kOnex_copy, kOnex_copySize, ids ? kg : kt, X.Get(), X.Get(), I.Get(), x.size(), (n + 63) / 64, rows); size_t wrong = 0;
        for (unsigned r = 0; r < rows; ++r) for (unsigned i = 0; i < n; ++i) wrong += ids ? y[r * n + i] != x[id[r] * n + i] : y[i * rows + r] != x[r * n + i]; bad += wrong != 0; std::printf("%s copy ids=%u wrong=%zu\n", wrong ? "FAIL" : "PASS", ids, wrong);
    }
    { const unsigned d = 200, kc = 3, T = 7, xr = kc - 1 + T; std::vector<float> x(d * xr), w(d * kc); for (auto& v : x) v = N(rng); for (auto& v : w) v = N(rng); const uint32_t k[8] = {d, kc, xr, d};
        auto X = buffer(x.data(), x.size() * 4), W = buffer(w.data(), w.size() * 4); auto y = run(kOnex_ssm_conv, kOnex_ssm_convSize, k, W.Get(), X.Get(), X.Get(), d * T, (d + 63) / 64, T); std::vector<double> ref; for (unsigned t = 0; t < T; ++t) for (unsigned i = 0; i < d; ++i) { double s = 0; for (unsigned j = 0; j < kc; ++j) s += double(x[i * xr + t + j]) * w[i * kc + j]; ref.push_back(s); } judge("ssm_conv", T, ref, y, 2e-6);
        const float sc[2] = {0.5f, 2.f}; uint32_t ks[8] = {xr, xr, xr, 3}; std::memcpy(&ks[5], sc, 8); y = run(kOnex_elt_h, kOnex_elt_hSize, ks, X.Get(), X.Get(), X.Get(), x.size(), 1, d); ref.clear(); for (float v : x) ref.push_back(double(v) * .5 + 2); judge("scale", xr, ref, y, 2e-6); ks[3] = 4; y = run(kOnex_elt_h, kOnex_elt_hSize, ks, X.Get(), X.Get(), X.Get(), x.size(), 1, d); ref.assign(x.size(), 2.0); judge("fill", xr, ref, y, 0); }
    std::printf("onex: %d failures\n", bad); return bad != 0;
}
