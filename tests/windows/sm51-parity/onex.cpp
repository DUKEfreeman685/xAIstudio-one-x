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
#include "sm51/onex_elt_h.h"
#include "sm51/onex_elt_w.h"
#include "sm51/onex_rms_norm.h"

#define CHECK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { std::printf("%s failed 0x%08lx\n", #x, (unsigned long)h_); std::exit(1); } } while (0)
static ComPtr<ID3D12Device> dev;
static ComPtr<ID3D12Resource> buffer(const void* data, size_t bytes) {
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_CUSTOM; hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK; hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = (bytes + 271) & ~size_t(255); rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> r; CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)));
    void* p; CHECK(r->Map(0, nullptr, &p)); std::memset(p, 0, rd.Width); if (data) std::memcpy(p, data, bytes); r->Unmap(0, nullptr); return r;
}

static std::vector<float> run(const void* code, size_t size, const uint32_t (&k)[8], ID3D12Resource* w, ID3D12Resource* x, ID3D12Resource* z, size_t ny, UINT gx, UINT gy) {
    D3D12_ROOT_PARAMETER p[5] = {}; p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 8;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; for (int i = 2; i < 5; ++i) { p[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[i].Descriptor.ShaderRegister = i - 2; }
    D3D12_ROOT_SIGNATURE_DESC sd = {5, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE}; ComPtr<ID3DBlob> sig, e; CHECK(D3D12SerializeRootSignature(&sd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &e));
    ComPtr<ID3D12RootSignature> rs; CHECK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {}; pd.pRootSignature = rs.Get(); pd.CS = {code, size}; ComPtr<ID3D12PipelineState> pso; CHECK(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));
    D3D12_COMMAND_QUEUE_DESC qd = {}; ComPtr<ID3D12CommandQueue> q; CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> al; CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al))); ComPtr<ID3D12GraphicsCommandList> cl; CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), pso.Get(), IID_PPV_ARGS(&cl)));
    auto y = buffer(nullptr, ny * 4); cl->SetComputeRootSignature(rs.Get()); cl->SetComputeRoot32BitConstants(0, 8, k, 0);
    cl->SetComputeRootShaderResourceView(1, w->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(2, y->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(3, x->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(4, z->GetGPUVirtualAddress());
    cl->Dispatch(gx, gy, 1); CHECK(cl->Close()); ID3D12CommandList* ls[] = {cl.Get()}; q->ExecuteCommandLists(1, ls);
    ComPtr<ID3D12Fence> f; CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f))); CHECK(q->Signal(f.Get(), 1)); CHECK(f->SetEventOnCompletion(1, nullptr)); CHECK(dev->GetDeviceRemovedReason());
    std::vector<float> o(ny); void* m; CHECK(y->Map(0, nullptr, &m)); std::memcpy(o.data(), m, ny * 4); y->Unmap(0, nullptr); return o;
}
static double half(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return double(h & 0x8000 ? -1 : 1) * std::ldexp(1.0 + (h & 1023) / 1024.0, ((h >> 10) & 31) - 15); }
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
        {"mm_q6_k_r4c1", kOnex_mm_q6_k_r4c1, kOnex_mm_q6_k_r4c1Size, true, 4, 1},
        {"mm_q6_k_r8c1", kOnex_mm_q6_k_r8c1, kOnex_mm_q6_k_r8c1Size, true, 8, 1},
        {"mm_q6_k_r16c1", kOnex_mm_q6_k_r16c1, kOnex_mm_q6_k_r16c1Size, true, 16, 1},
        {"mm_q6_k_r4c4", kOnex_mm_q6_k_r4c4, kOnex_mm_q6_k_r4c4Size, true, 4, 4},
        {"mm_q6_k_r8c4", kOnex_mm_q6_k_r8c4, kOnex_mm_q6_k_r8c4Size, true, 8, 4},
    };
    for (const M& m : ms) for (unsigned chunks : {1u, 4u, 9u}) {
        const unsigned n = 37, cols = m.cols == 1 ? 1 : 6, K = chunks * 256, block = m.q6 ? 210 : 18, wrow = (m.q6 ? 210 : 144) * chunks, xf = K + 3, ys = n + 5;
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
        const float eps = 1e-5f; uint32_t k[8] = {ne0, as, ys}; std::memcpy(&k[3], &eps, 4);
        auto y = run(kOnex_rms_norm, kOnex_rms_normSize, k, A.Get(), A.Get(), A.Get(), size_t(ys) * rows, rows, 1); std::vector<double> ref; std::vector<float> got;
        for (unsigned r = 0; r < rows; ++r) { double s = 0; for (unsigned i = 0; i < ne0; ++i) s += double(a[r * as + i]) * a[r * as + i]; for (unsigned i = 0; i < ne0; ++i) { ref.push_back(a[r * as + i] / std::sqrt(s / ne0 + eps)); got.push_back(y[r * ys + i]); } }
        judge("rms_norm", ne0, ref, got, 2e-6);
    }
    std::printf("onex: %d failures\n", bad); return bad != 0;
}
