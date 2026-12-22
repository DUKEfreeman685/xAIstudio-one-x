// SPDX-License-Identifier: MIT
// Runs every original cs_6_4 kernel and its cs_5_1 rebuild on the same data (WARP) and compares results.
#include <cmath>
#include <cstddef>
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
namespace dxil {
#include "generated/ggml_d3d12_mmv_q4_0_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_0_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_k_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_k_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q6_k_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q6_k_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q5_k_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q5_k_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_k_c4_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q4_k_c4_t128_dxil.h"
#include "generated/ggml_d3d12_mmv_q6_k_c4_t64_dxil.h"
#include "generated/ggml_d3d12_mmv_q6_k_c4_t128_dxil.h"
#include "generated/ggml_d3d12_get_rows_q6_k_dxil.h"
}
namespace dxbc {
#include "sm51/ggml_d3d12_mmv_q4_0_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_0_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_k_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_k_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q6_k_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q6_k_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q5_k_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q5_k_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_0_c4_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_0_c4_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_k_c4_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q4_k_c4_t128_dxil.h"
#include "sm51/ggml_d3d12_mmv_q6_k_c4_t64_dxil.h"
#include "sm51/ggml_d3d12_mmv_q6_k_c4_t128_dxil.h"
#include "sm51/ggml_d3d12_get_rows_q6_k_dxil.h"
}

struct Case { const char* name; const void* a; size_t an; const void* b; size_t bn; unsigned block, per_chunk; std::vector<unsigned> f16; bool q8_0; unsigned cols_per_group; bool get_rows; };
#define CHECK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { std::printf("%s failed 0x%08lx\n", #x, (unsigned long)h_); std::exit(1); } } while (0)
static ComPtr<ID3D12Device> dev;
static ComPtr<ID3D12Resource> buffer(const void* data, size_t bytes) {
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_CUSTOM; hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK; hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = (bytes + 271) & ~size_t(255); rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> r; CHECK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)));
    void* p; CHECK(r->Map(0, nullptr, &p)); std::memset(p, 0, rd.Width); if (data) std::memcpy(p, data, bytes); r->Unmap(0, nullptr); return r;
}
static std::vector<float> run(const char* side, const void* code, size_t size, const uint32_t (&k)[8], ID3D12Resource* w, ID3D12Resource* x, size_t ny, UINT gx, UINT gy) {
    D3D12_ROOT_PARAMETER p[4] = {}; p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p[0].Constants.Num32BitValues = 8;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; p[2].ParameterType = p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p[3].Descriptor.ShaderRegister = 1;
    D3D12_ROOT_SIGNATURE_DESC sd = {4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE}; ComPtr<ID3DBlob> sig, e; CHECK(D3D12SerializeRootSignature(&sd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &e));
    ComPtr<ID3D12RootSignature> rs; CHECK(dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&rs)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {}; pd.pRootSignature = rs.Get(); pd.CS = {code, size}; ComPtr<ID3D12PipelineState> pso; { HRESULT h_ = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)); if (FAILED(h_)) { std::printf("  pipeline %s 0x%08lx\n", side, (unsigned long)h_); return {}; } }
    D3D12_COMMAND_QUEUE_DESC qd = {}; ComPtr<ID3D12CommandQueue> q; CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> al; CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al))); ComPtr<ID3D12GraphicsCommandList> cl; CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), pso.Get(), IID_PPV_ARGS(&cl)));
    auto y = buffer(nullptr, ny * 4); cl->SetComputeRootSignature(rs.Get()); cl->SetComputeRoot32BitConstants(0, 8, k, 0);
    cl->SetComputeRootShaderResourceView(1, w->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(2, y->GetGPUVirtualAddress()); cl->SetComputeRootUnorderedAccessView(3, x->GetGPUVirtualAddress());
    cl->Dispatch(gx, gy, 1); CHECK(cl->Close()); ID3D12CommandList* ls[] = {cl.Get()}; q->ExecuteCommandLists(1, ls);
    ComPtr<ID3D12Fence> f; CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f))); CHECK(q->Signal(f.Get(), 1)); CHECK(f->SetEventOnCompletion(1, nullptr)); CHECK(dev->GetDeviceRemovedReason());
    std::vector<float> o(ny); void* m; CHECK(y->Map(0, nullptr, &m)); std::memcpy(o.data(), m, ny * 4); y->Unmap(0, nullptr); return o;
}
int main() {
    ComPtr<IDXGIFactory4> fac; ComPtr<IDXGIAdapter1> ad; CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&fac))); CHECK(fac->EnumWarpAdapter(IID_PPV_ARGS(&ad))); CHECK(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (unsigned m : {0x66u, 0x65u, 0x64u, 0x62u, 0x60u, 0x51u}) { D3D12_FEATURE_DATA_SHADER_MODEL sm = {D3D_SHADER_MODEL(m)}; if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm))) { std::printf("INFO WARP shader model %x (asked %x)\n", unsigned(sm.HighestShaderModel), m); break; } }
    const Case cases[] = {
    {"mmv_q4_0 t64", dxil::kGgmlD3d12MmvQ40T64Dxil, dxil::kGgmlD3d12MmvQ40T64DxilSize, dxbc::kGgmlD3d12MmvQ40T64Dxil, dxbc::kGgmlD3d12MmvQ40T64DxilSize, 18, 8, {0}, true, 1, false},
    {"mmv_q4_0 t128", dxil::kGgmlD3d12MmvQ40T128Dxil, dxil::kGgmlD3d12MmvQ40T128DxilSize, dxbc::kGgmlD3d12MmvQ40T128Dxil, dxbc::kGgmlD3d12MmvQ40T128DxilSize, 18, 8, {0}, true, 1, false},
    {"mmv_q4_k t64", dxil::kGgmlD3d12MmvQ4KT64Dxil, dxil::kGgmlD3d12MmvQ4KT64DxilSize, dxbc::kGgmlD3d12MmvQ4KT64Dxil, dxbc::kGgmlD3d12MmvQ4KT64DxilSize, 144, 1, {0, 2}, false, 1, false},
    {"mmv_q4_k t128", dxil::kGgmlD3d12MmvQ4KT128Dxil, dxil::kGgmlD3d12MmvQ4KT128DxilSize, dxbc::kGgmlD3d12MmvQ4KT128Dxil, dxbc::kGgmlD3d12MmvQ4KT128DxilSize, 144, 1, {0, 2}, false, 1, false},
    {"mmv_q6_k t64", dxil::kGgmlD3d12MmvQ6KT64Dxil, dxil::kGgmlD3d12MmvQ6KT64DxilSize, dxbc::kGgmlD3d12MmvQ6KT64Dxil, dxbc::kGgmlD3d12MmvQ6KT64DxilSize, 210, 1, {208}, false, 1, false},
    {"mmv_q6_k t128", dxil::kGgmlD3d12MmvQ6KT128Dxil, dxil::kGgmlD3d12MmvQ6KT128DxilSize, dxbc::kGgmlD3d12MmvQ6KT128Dxil, dxbc::kGgmlD3d12MmvQ6KT128DxilSize, 210, 1, {208}, false, 1, false},
    {"mmv_q5_k t64", dxil::kGgmlD3d12MmvQ5KT64Dxil, dxil::kGgmlD3d12MmvQ5KT64DxilSize, dxbc::kGgmlD3d12MmvQ5KT64Dxil, dxbc::kGgmlD3d12MmvQ5KT64DxilSize, 176, 1, {0, 2}, false, 1, false},
    {"mmv_q5_k t128", dxil::kGgmlD3d12MmvQ5KT128Dxil, dxil::kGgmlD3d12MmvQ5KT128DxilSize, dxbc::kGgmlD3d12MmvQ5KT128Dxil, dxbc::kGgmlD3d12MmvQ5KT128DxilSize, 176, 1, {0, 2}, false, 1, false},
    {"mmv_iq4_xs t64", dxil::kGgmlD3d12MmvIq4XsT64Dxil, dxil::kGgmlD3d12MmvIq4XsT64DxilSize, dxbc::kGgmlD3d12MmvIq4XsT64Dxil, dxbc::kGgmlD3d12MmvIq4XsT64DxilSize, 136, 1, {0}, false, 1, false},
    {"mmv_iq4_xs t128", dxil::kGgmlD3d12MmvIq4XsT128Dxil, dxil::kGgmlD3d12MmvIq4XsT128DxilSize, dxbc::kGgmlD3d12MmvIq4XsT128Dxil, dxbc::kGgmlD3d12MmvIq4XsT128DxilSize, 136, 1, {0}, false, 1, false},
    {"mmv_iq3_xxs t64", dxil::kGgmlD3d12MmvIq3XxsT64Dxil, dxil::kGgmlD3d12MmvIq3XxsT64DxilSize, dxbc::kGgmlD3d12MmvIq3XxsT64Dxil, dxbc::kGgmlD3d12MmvIq3XxsT64DxilSize, 98, 1, {0}, false, 1, false},
    {"mmv_iq3_xxs t128", dxil::kGgmlD3d12MmvIq3XxsT128Dxil, dxil::kGgmlD3d12MmvIq3XxsT128DxilSize, dxbc::kGgmlD3d12MmvIq3XxsT128Dxil, dxbc::kGgmlD3d12MmvIq3XxsT128DxilSize, 98, 1, {0}, false, 1, false},
    {"mmv_q4_0_c4 t64", dxil::kGgmlD3d12MmvQ40C4T64Dxil, dxil::kGgmlD3d12MmvQ40C4T64DxilSize, dxbc::kGgmlD3d12MmvQ40C4T64Dxil, dxbc::kGgmlD3d12MmvQ40C4T64DxilSize, 18, 8, {0}, true, 4, false},
    {"mmv_q4_0_c4 t128", dxil::kGgmlD3d12MmvQ40C4T128Dxil, dxil::kGgmlD3d12MmvQ40C4T128DxilSize, dxbc::kGgmlD3d12MmvQ40C4T128Dxil, dxbc::kGgmlD3d12MmvQ40C4T128DxilSize, 18, 8, {0}, true, 4, false},
    {"mmv_q4_k_c4 t64", dxil::kGgmlD3d12MmvQ4KC4T64Dxil, dxil::kGgmlD3d12MmvQ4KC4T64DxilSize, dxbc::kGgmlD3d12MmvQ4KC4T64Dxil, dxbc::kGgmlD3d12MmvQ4KC4T64DxilSize, 144, 1, {0, 2}, false, 4, false},
    {"mmv_q4_k_c4 t128", dxil::kGgmlD3d12MmvQ4KC4T128Dxil, dxil::kGgmlD3d12MmvQ4KC4T128DxilSize, dxbc::kGgmlD3d12MmvQ4KC4T128Dxil, dxbc::kGgmlD3d12MmvQ4KC4T128DxilSize, 144, 1, {0, 2}, false, 4, false},
    {"mmv_q6_k_c4 t64", dxil::kGgmlD3d12MmvQ6KC4T64Dxil, dxil::kGgmlD3d12MmvQ6KC4T64DxilSize, dxbc::kGgmlD3d12MmvQ6KC4T64Dxil, dxbc::kGgmlD3d12MmvQ6KC4T64DxilSize, 210, 1, {208}, false, 4, false},
    {"mmv_q6_k_c4 t128", dxil::kGgmlD3d12MmvQ6KC4T128Dxil, dxil::kGgmlD3d12MmvQ6KC4T128DxilSize, dxbc::kGgmlD3d12MmvQ6KC4T128Dxil, dxbc::kGgmlD3d12MmvQ6KC4T128DxilSize, 210, 1, {208}, false, 4, false},
    {"get_rows t0", dxil::kGgmlD3d12GetRowsQ6KDxil, dxil::kGgmlD3d12GetRowsQ6KDxilSize, dxbc::kGgmlD3d12GetRowsQ6KDxil, dxbc::kGgmlD3d12GetRowsQ6KDxilSize, 210, 1, {208}, false, 1, true},
    };
    std::mt19937 rng(7); int bad = 0;
    for (const Case& c : cases) for (unsigned chunks : {4u, 9u}) {
        const unsigned rows = 10, cols = 6, wrow = c.block * c.per_chunk * chunks, xs = c.get_rows ? 4 : (c.q8_0 ? 272 : 292) * chunks;
        std::vector<uint8_t> w(size_t(wrow) * rows), x(size_t(xs) * cols);
        for (auto& v : w) v = uint8_t(rng()); for (auto& v : x) v = uint8_t(rng());
        for (size_t b = 0; b < w.size(); b += c.block) for (unsigned o : c.f16) { uint16_t h = uint16_t(0x2000 | (rng() & 0x8fff)); std::memcpy(&w[b + o], &h, 2); }
        if (c.get_rows) for (unsigned i = 0; i < cols; ++i) { int32_t id = int32_t(rng() % rows); std::memcpy(&x[i * 4], &id, 4); }
        else if (c.q8_0) for (size_t b = 0; b < x.size(); b += 34) { uint16_t h = uint16_t(0x2000 | (rng() & 0x0fff)); std::memcpy(&x[b], &h, 2); }
        else for (size_t b = 0; b < x.size(); b += 292) { float d = 0.001f + (rng() % 1000) * 1e-5f; std::memcpy(&x[b], &d, 4); }
        const uint32_t ys = c.get_rows ? chunks * 256 : rows; const uint32_t k[8] = {rows, chunks * 256, chunks, wrow, xs, ys, cols, 0};
        auto wb = buffer(w.data(), w.size()), xb = buffer(x.data(), x.size());
        const UINT gx = c.get_rows ? chunks : (rows + 3) / 4, gy = (cols + c.cols_per_group - 1) / c.cols_per_group;
        auto a = run("original cs_6_4", c.a, c.an, k, wb.Get(), xb.Get(), size_t(ys) * cols, gx, gy), b = run("rebuilt cs_5_1", c.b, c.bn, k, wb.Get(), xb.Get(), size_t(ys) * cols, gx, gy);
        if (a.empty() || b.empty()) { ++bad; std::printf("FAIL %s: no pipeline\n", c.name); continue; }
        if (std::strncmp(c.name, "mmv_q4_k t", 10) == 0) { // processor reference: ggml_vec_dot_q4_K_q8_K, scalar
            auto half = [](uint16_t h) { return double(h & 0x8000 ? -1 : 1) * std::ldexp(1.0 + (h & 1023) / 1024.0, ((h >> 10) & 31) - 15); };
            double ea = 0, eb = 0;
            for (unsigned col = 0; col < cols; ++col) for (unsigned r = 0; r < rows; ++r) {
                double sum = 0;
                for (unsigned ch = 0; ch < chunks; ++ch) {
                    const uint8_t* B = &w[size_t(r) * wrow + ch * 144]; const uint8_t* A = &x[size_t(col) * xs + ch * 292]; const int8_t* q = reinterpret_cast<const int8_t*>(A + 4);
                    uint16_t h0, h1; std::memcpy(&h0, B, 2); std::memcpy(&h1, B + 2, 2); float dy; std::memcpy(&dy, A, 4); int64_t p1 = 0, p2 = 0;
                    for (unsigned j = 0; j < 8; ++j) {
                        const uint8_t* S = B + 4; unsigned sc, mn;
                        if (j < 4) { sc = S[j] & 63; mn = S[j + 4] & 63; } else { sc = (S[j + 4] & 15) | ((S[j - 4] >> 6) << 4); mn = (S[j + 4] >> 4) | ((S[j] >> 6) << 4); }
                        for (unsigned i = 0; i < 32; ++i) { const uint8_t v = B[16 + (j / 2) * 32 + i]; const int n = (j & 1) ? v >> 4 : v & 15; p1 += int64_t(sc) * n * q[j * 32 + i]; p2 += int64_t(mn) * q[j * 32 + i]; }
                    }
                    sum += half(h0) * dy * double(p1) - half(h1) * dy * double(p2);
                }
                ea = std::fmax(ea, std::fabs(sum - a[col * ys + r])); eb = std::fmax(eb, std::fabs(sum - b[col * ys + r]));
            }
            std::printf("REF %s chunks=%u error: original=%.3g rebuilt=%.3g\n", c.name, chunks, ea, eb);
        }
        double peak = 0, diff = 0; size_t nonzero = 0; bool finite = true;
        for (size_t i = 0; i < a.size(); ++i) { finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]); peak = std::fmax(peak, std::fabs(a[i])); diff = std::fmax(diff, std::fabs(double(a[i]) - b[i])); nonzero += a[i] != 0; }
        const bool ok = finite && nonzero > a.size() / 2 && diff <= peak * 2e-6; bad += !ok;
        std::printf("%s %-20s chunks=%u peak=%.6g max_diff=%.3g nonzero=%zu/%zu\n", ok ? "PASS" : "FAIL", c.name, chunks, peak, diff, nonzero, a.size());
    }
    std::printf("%d failures\n", bad); return bad != 0;
}
