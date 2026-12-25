// SPDX-License-Identifier: MIT
#include "xllama/gpu_program.h"
#if defined(XLLAMA_UWP) && defined(_WIN32)
#include "d3d12_compute.h"
#include "xllama/d3d12_dyn.h"
#include "xllama/local_knob.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/utf8_utils.h"
#include <d3dcompiler.h>
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
namespace xllama::gpuprog {
namespace {
using Microsoft::WRL::ComPtr;
constexpr int kConstants = 28;
constexpr UINT64 kMaxQueries = 4096;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
void check(HRESULT hr, const char* what) {
    if (FAILED(hr))
        throw std::runtime_error(d3d12c::hr_message(what, hr));
}
std::string path_of(const std::string& name) {
    if (name.empty() || name.find("..") != std::string::npos ||
        name.find_first_of("/\\:") != std::string::npos)
        throw std::runtime_error("bad file name");
    return resolve_local_path("gpu\\" + name);
}
struct File {
    FILE* f = nullptr;
    explicit File(const std::string& name) : f(_wfopen(utf8_to_wstring(path_of(name)).c_str(), L"rb")) {
        if (!f)
            throw std::runtime_error("LocalState\\gpu\\" + name + " is missing");
    }
    ~File() {
        fclose(f);
    }
    UINT64 size() {
        _fseeki64(f, 0, SEEK_END);
        const auto n = _ftelli64(f);
        _fseeki64(f, 0, SEEK_SET);
        return static_cast<UINT64>(n);
    }
};
std::string read_all(const std::string& name) {
    File in(name);
    std::string s(static_cast<size_t>(in.size()), '\0');
    if (!s.empty() && fread(s.data(), 1, s.size(), in.f) != s.size())
        throw std::runtime_error("cannot read " + name);
    return s;
}
struct Step {
    ID3D12PipelineState* pso = nullptr;
    std::string name;
    UINT x = 1, y = 1, z = 1;
    std::array<int, kConstants> value{};
    std::array<signed char, kConstants> source{}; // 0 fixed, 1 loop, 2+n request number
    int count = 0;
    int loop = -1; // index into Program::loops
};
struct Program {
    ID3D12Resource* weights = nullptr;
    ID3D12Resource* scratch = nullptr;
    bool views = false; // weights also as t1 texture, t2 typed and t3 structured buffer
    UINT64 in_at = 0, in_bytes = 0, out_at = 0, out_bytes = 0;
    std::vector<Step> steps;
    std::vector<int> loops; // repeat counts; negative = request number -n-1
};
struct Engine {
    d3d12c::CommandContext c;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12Resource> upload, readback, stamps;
    ComPtr<ID3D12QueryHeap> queries;
    UINT64 upload_bytes = 0, readback_bytes = 0, fence_value = 0;
    ComPtr<ID3D12Fence> fence;
    bool recording = false;
    HANDLE event = nullptr;
    pD3DCompile compile = nullptr;
    std::map<std::string, ComPtr<ID3D12PipelineState>> psos;
    std::map<std::string, ComPtr<ID3D12Resource>> weights;
    std::map<std::string, std::pair<UINT64, ComPtr<ID3D12Resource>>> scratches;
    std::map<std::string, std::unique_ptr<Program>> programs;
    ComPtr<ID3D12Resource> texture;
    ComPtr<ID3D12DescriptorHeap> heap;
    std::string texture_of;

    ComPtr<ID3D12Resource> buffer(UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state) {
        std::string err;
        auto b = d3d12c::create_buffer(
            c.device.Get(), (bytes + 65535) & ~65535ull, heap,
            heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                            : D3D12_RESOURCE_FLAG_NONE,
            state, "gpu program", &err);
        if (!b)
            throw std::runtime_error(err);
        return b;
    }
    Engine() {
        std::string err;
        c.device = d3d12c::create_device(&err);
        if (!c.device || !c.init_queue(&err) || !c.init_list(&err))
            throw std::runtime_error(err);
        // gpu-compute-queue.txt = 1: measure on an async compute queue instead.
        if (read_local_int("gpu-compute-queue.txt", 0) == 1) {
            check(c.cl->Close(), "Close");
            D3D12_COMMAND_QUEUE_DESC qd = {};
            qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            c.cl.Reset();
            c.alloc.Reset();
            c.queue.Reset();
            check(c.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&c.queue)), "compute queue");
            check(c.device->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&c.alloc)),
                  "compute allocator");
            check(c.device->CreateCommandList(0, qd.Type, c.alloc.Get(), nullptr,
                                              IID_PPV_ARGS(&c.cl)),
                  "compute list");
            log_output("[xllama] gpu program: compute queue\n");
        }
        check(c.cl->Close(), "Close");
        check(c.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        D3D12_ROOT_PARAMETER p[4] = {};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[0].Constants.Num32BitValues = kConstants;
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_DESCRIPTOR_RANGE range = {};
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = 3;
        range.BaseShaderRegister = 1;
        p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[3].DescriptorTable = {1, &range};
        D3D12_ROOT_SIGNATURE_DESC desc = {};
        desc.NumParameters = 4;
        desc.pParameters = p;
        ComPtr<ID3DBlob> sig, bad;
        auto serialize = d3d12_dyn::SerializeRootSignature();
        if (!serialize)
            throw std::runtime_error("no D3D12SerializeRootSignature");
        check(serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &bad), "serialize root");
        check(c.device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                            IID_PPV_ARGS(&root)),
              "CreateRootSignature");
        D3D12_QUERY_HEAP_DESC q = {};
        q.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        q.Count = static_cast<UINT>(kMaxQueries);
        check(c.device->CreateQueryHeap(&q, IID_PPV_ARGS(&queries)), "CreateQueryHeap");
        stamps = buffer(kMaxQueries * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        HMODULE dll = LoadPackagedLibrary(L"d3dcompiler_47.dll", 0);
        if (!dll)
            throw std::runtime_error("d3dcompiler_47.dll not loaded: " +
                                     std::to_string(GetLastError()));
        compile = reinterpret_cast<pD3DCompile>(GetProcAddress(dll, "D3DCompile"));
        if (!compile)
            throw std::runtime_error("no D3DCompile");
    }
    ~Engine() {
        if (event)
            CloseHandle(event);
    }
    void begin() {
        recording = true;
        check(c.alloc->Reset(), "Reset allocator");
        check(c.cl->Reset(c.alloc.Get(), nullptr), "Reset list");
    }
    void finish() {
        check(c.cl->Close(), "Close");
        ID3D12CommandList* l[] = {c.cl.Get()};
        c.queue->ExecuteCommandLists(1, l);
        check(c.queue->Signal(fence.Get(), ++fence_value), "Signal");
        // The start of a short program is spun for: an event wake-up costs more.
        const auto t = Clock::now();
        while (fence->GetCompletedValue() < fence_value && ms(t) < 2.0)
            YieldProcessor();
        while (fence->GetCompletedValue() < fence_value) {
            check(fence->SetEventOnCompletion(fence_value, event), "SetEventOnCompletion");
            WaitForSingleObject(event, 100);
            if (FAILED(c.device->GetDeviceRemovedReason()))
                throw std::runtime_error(
                    d3d12c::hr_message("GPU stopped", c.device->GetDeviceRemovedReason()));
            if (ms(t) > 20000)
                throw std::runtime_error("GPU program did not finish");
        }
        recording = false;
    }
    void barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER v = {};
        v.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        v.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        c.cl->ResourceBarrier(1, &v);
    }
    ID3D12Resource* load_weights(const std::string& name) {
        auto& slot = weights[name];
        if (slot)
            return slot.Get();
        File in(name);
        const UINT64 bytes = in.size();
        auto gpu = buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        constexpr UINT64 kPart = 16ull << 20;
        auto up = buffer(kPart, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr;
        check(up->Map(0, nullptr, &p), "Map");
        for (UINT64 at = 0; at < bytes; at += kPart) {
            const UINT64 n = (std::min)(kPart, bytes - at);
            if (fread(p, 1, static_cast<size_t>(n), in.f) != n)
                throw std::runtime_error("cannot read " + name);
            begin();
            c.cl->CopyBufferRegion(gpu.Get(), at, up.Get(), 0, n);
            finish();
        }
        slot = gpu;
        return slot.Get();
    }
    // The first 64 MB of the weights as a 4096 x 1024 texture in the GPU's own
    // tiled layout, and as typed and structured buffers.
    void make_views(const std::string& name, ID3D12Resource* from) {
        if (texture_of == name)
            return;
        if (!texture_of.empty())
            throw std::runtime_error("texture views hold other weights: reset first");
        constexpr UINT kW = 4096, kH = 1024, kTexel = 16;
        if (from->GetDesc().Width < UINT64(kW) * kH * kTexel)
            throw std::runtime_error("weights smaller than 64 MB");
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d = {};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = kW;
        d.Height = kH;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = DXGI_FORMAT_R32G32B32A32_UINT;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        check(c.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&texture)),
              "weights texture");
        begin();
        D3D12_TEXTURE_COPY_LOCATION to = {}, src = {};
        to.pResource = texture.Get();
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = from;
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint.Footprint = {d.Format, kW, kH, 1, kW * kTexel};
        c.cl->CopyTextureRegion(&to, 0, 0, 0, &src, nullptr);
        barrier(texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        finish();
        D3D12_DESCRIPTOR_HEAP_DESC h = {};
        h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        h.NumDescriptors = 3;
        h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        check(c.device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap)), "descriptor heap");
        auto at = heap->GetCPUDescriptorHandleForHeapStart();
        const UINT step =
            c.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        c.device->CreateShaderResourceView(texture.Get(), nullptr, at);
        D3D12_SHADER_RESOURCE_VIEW_DESC v = {};
        v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Format = d.Format;
        v.Buffer.NumElements = kW * kH;
        at.ptr += step;
        c.device->CreateShaderResourceView(from, &v, at);
        v.Format = DXGI_FORMAT_UNKNOWN;
        v.Buffer.StructureByteStride = kTexel;
        at.ptr += step;
        c.device->CreateShaderResourceView(from, &v, at);
        texture_of = name;
    }
    ID3D12PipelineState* pso(const std::string& key) {
        auto& slot = psos[key];
        if (slot)
            return slot.Get();
        const size_t a = key.find(':'), b = key.find(':', a + 1);
        if (a == std::string::npos)
            throw std::runtime_error("bad kernel " + key);
        const std::string file = key.substr(0, a);
        const std::string entry = key.substr(a + 1, b == std::string::npos ? b : b - a - 1);
        std::vector<std::string> parts;
        if (b != std::string::npos) {
            std::stringstream s(key.substr(b + 1));
            for (std::string d; std::getline(s, d, ',');)
                if (!d.empty())
                    parts.push_back(d);
        }
        for (auto& d : parts) // "A=1" -> "A\0" "1"
            if (const size_t q = d.find('='); q != std::string::npos)
                d[q] = '\0';
            else
                d += std::string("\0" "1", 2);
        std::vector<D3D_SHADER_MACRO> macros;
        for (auto& d : parts)
            macros.push_back({d.c_str(), d.c_str() + strlen(d.c_str()) + 1});
        macros.push_back({nullptr, nullptr});
        const std::string source = read_all(file);
        // Compiling takes over a minute for all kernels: keep the result, named
        // by what went in (FNV-1a of the source and the key).
        std::uint64_t hash = 14695981039346656037ull;
        for (const std::string* part : {&source, &key})
            for (unsigned char ch : *part)
                hash = (hash ^ ch) * 1099511628211ull;
        char cached[40];
        snprintf(cached, sizeof cached, "k%016llx.cso", static_cast<unsigned long long>(hash));
        std::string bytes;
        try {
            bytes = read_all(cached);
        } catch (const std::exception&) {
        }
        if (bytes.size() > 32 && bytes.compare(0, 4, "DXBC") == 0) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
            d.pRootSignature = root.Get();
            d.CS = {bytes.data(), bytes.size()};
            if (SUCCEEDED(c.device->CreateComputePipelineState(&d, IID_PPV_ARGS(&slot))))
                return slot.Get();
        }
        ComPtr<ID3DBlob> code, message;
        const HRESULT hr = compile(source.data(), source.size(), file.c_str(), macros.data(), nullptr,
                                   entry.c_str(), "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code,
                                   &message);
        if (FAILED(hr))
            throw std::runtime_error(
                "kernel " + key + ": " +
                (message ? std::string(static_cast<const char*>(message->GetBufferPointer()))
                         : d3d12c::hr_message("D3DCompile", hr)));
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = root.Get();
        d.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        check(c.device->CreateComputePipelineState(&d, IID_PPV_ARGS(&slot)), key.c_str());
        if (FILE* f = _wfopen(utf8_to_wstring(path_of(cached)).c_str(), L"wb")) {
            const bool ok = fwrite(code->GetBufferPointer(), 1, code->GetBufferSize(), f) ==
                            code->GetBufferSize();
            fclose(f);
            if (!ok)
                _wremove(utf8_to_wstring(path_of(cached)).c_str());
        }
        return slot.Get();
    }
    Program& program(const std::string& name) {
        auto& slot = programs[name];
        if (slot)
            return *slot;
        auto p = std::make_unique<Program>();
        std::stringstream text(read_all(name + ".txt"));
        int loop = -1;
        for (std::string line; std::getline(text, line);) {
            std::stringstream s(line);
            std::string w;
            if (!(s >> w) || w[0] == '#')
                continue;
            if (w == "weights") {
                s >> w;
                p->weights = load_weights(w);
                if (std::string more; s >> more && more == "views") {
                    make_views(w, p->weights);
                    p->views = true;
                }
            } else if (w == "scratch") {
                UINT64 n = 0;
                s >> w >> n;
                auto& m = scratches[w];
                if (m.first < n) {
                    if (m.second)
                        throw std::runtime_error("scratch " + w + " grew: reset first");
                    m = {n, buffer(n, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)};
                }
                p->scratch = m.second.Get();
            } else if (w == "input") {
                s >> p->in_at >> p->in_bytes;
            } else if (w == "output") {
                s >> p->out_at >> p->out_bytes;
            } else if (w == "loop") {
                s >> w;
                p->loops.push_back(w[0] == '$' ? -std::stoi(w.substr(1)) - 1 : std::stoi(w));
                loop = static_cast<int>(p->loops.size()) - 1;
            } else if (w == "end") {
                loop = -1;
            } else if (w == "op") {
                Step t;
                s >> t.name >> t.x >> t.y >> t.z;
                t.pso = pso(t.name);
                t.loop = loop;
                while (t.count < kConstants && s >> w) {
                    if (w == "@")
                        t.source[t.count] = 1;
                    else if (w[0] == '$')
                        t.source[t.count] = static_cast<signed char>(2 + std::stoi(w.substr(1)));
                    else
                        t.value[t.count] = w.find('.') != std::string::npos
                                               ? [&] { float f = std::stof(w); int i; memcpy(&i, &f, 4); return i; }()
                                               : static_cast<int>(std::stoll(w));
                    ++t.count;
                }
                p->steps.push_back(std::move(t));
            } else {
                throw std::runtime_error("unknown line: " + line);
            }
        }
        if (!p->scratch || !p->weights)
            throw std::runtime_error("program needs weights and scratch");
        slot = std::move(p);
        return *slot;
    }
    // Times |passes| copies of a program: handed over one by one, each waited for,
    // against all handed over at once with a single wait at the end.
    Result queued(const std::string& name, const std::vector<int>& params, int passes) {
        Program& p = program(name);
        passes = std::clamp(passes, 1, 32);
        std::vector<ComPtr<ID3D12CommandAllocator>> allocs(passes);
        std::vector<ComPtr<ID3D12GraphicsCommandList>> lists(passes);
        D3D12_RESOURCE_BARRIER uav = {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav.UAV.pResource = p.scratch;
        const auto number = [&](int i) { return i < static_cast<int>(params.size()) ? params[i] : 0; };
        for (int k = 0; k < passes; ++k) {
            check(c.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                   IID_PPV_ARGS(&allocs[k])), "queued allocator");
            check(c.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocs[k].Get(),
                                              nullptr, IID_PPV_ARGS(&lists[k])), "queued list");
            auto* cl = lists[k].Get();
            D3D12_RESOURCE_BARRIER b = {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {p.scratch, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            cl->ResourceBarrier(1, &b);
            cl->SetComputeRootSignature(root.Get());
            cl->SetComputeRootShaderResourceView(1, p.weights->GetGPUVirtualAddress());
            cl->SetComputeRootUnorderedAccessView(2, p.scratch->GetGPUVirtualAddress());
            cl->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * k);
            for (const Step& t : p.steps) {
                if (t.loop >= 0)
                    throw std::runtime_error("queued programs cannot loop");
                cl->SetPipelineState(t.pso);
                std::array<int, kConstants> v = t.value;
                for (int i = 0; i < t.count; ++i)
                    if (t.source[i])
                        v[i] = t.source[i] == 1 ? k : number(t.source[i] - 2);
                if (t.count)
                    cl->SetComputeRoot32BitConstants(0, t.count, v.data(), 0);
                cl->Dispatch(t.x, t.y, t.z);
                cl->ResourceBarrier(1, &uav);
            }
            cl->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * k + 1);
            cl->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * k, 2, stamps.Get(),
                                 UINT64(16) * k);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            cl->ResourceBarrier(1, &b);
            check(cl->Close(), "Close queued");
        }
        const auto wait = [&] {
            check(c.queue->Signal(fence.Get(), ++fence_value), "Signal");
            const auto from = Clock::now();
            while (fence->GetCompletedValue() < fence_value) {
                if (ms(from) > 2000.0) {
                    // Never free lists the GPU may still run.
                    static auto* const kept = new std::vector<ComPtr<IUnknown>>;
                    kept->insert(kept->end(), allocs.begin(), allocs.end());
                    kept->insert(kept->end(), lists.begin(), lists.end());
                    throw std::runtime_error("queued passes did not finish in 2 s");
                }
                YieldProcessor();
            }
        };
        const auto gpu = [&](double& busy, double& gaps) {
            UINT64 hz = 1;
            c.queue->GetTimestampFrequency(&hz);
            void* q = nullptr;
            check(stamps->Map(0, nullptr, &q), "Map stamps");
            const auto* s = static_cast<const UINT64*>(q);
            busy = gaps = 0;
            for (int k = 0; k < passes; ++k) {
                busy += 1e3 * double(s[2 * k + 1] - s[2 * k]) / double(hz);
                if (k)
                    gaps += 1e3 * double(s[2 * k] - s[2 * k - 1]) / double(hz);
            }
            stamps->Unmap(0, nullptr);
        };
        double busy[2], gaps[2], wall[2];
        const auto t0 = Clock::now();
        for (int k = 0; k < passes; ++k) {
            ID3D12CommandList* l[] = {lists[k].Get()};
            c.queue->ExecuteCommandLists(1, l);
            wait();
        }
        wall[0] = ms(t0);
        gpu(busy[0], gaps[0]);
        const auto t1 = Clock::now();
        for (int k = 0; k < passes; ++k) {
            ID3D12CommandList* l[] = {lists[k].Get()};
            c.queue->ExecuteCommandLists(1, l);
        }
        wait();
        wall[1] = ms(t1);
        gpu(busy[1], gaps[1]);
        char b[320];
        snprintf(b, sizeof b,
                 "{\"passes\":%d,\"single_ms\":%.3f,\"single_gpu_ms\":%.3f,\"single_gaps_ms\":%.3f,"
                 "\"queued_ms\":%.3f,\"queued_gpu_ms\":%.3f,\"queued_gaps_ms\":%.3f}",
                 passes, wall[0], busy[0], gaps[0], wall[1], busy[1], gaps[1]);
        Result r;
        r.info = b;
        return r;
    }
    Result run(const std::string& name, const std::string& input, const std::vector<int>& params,
               bool profile) {
        const auto t0 = Clock::now();
        Result r;
        Program& p = program(name);
        const double load = ms(t0);
        if (input.size() > p.in_bytes)
            throw std::runtime_error("input larger than the program takes");
        if (upload_bytes < input.size()) {
            upload_bytes = input.size() + 65536;
            upload = buffer(upload_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        }
        if (readback_bytes < p.out_bytes) {
            readback_bytes = p.out_bytes;
            readback = buffer(readback_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        begin();
        if (!input.empty()) {
            void* q = nullptr;
            check(upload->Map(0, nullptr, &q), "Map upload");
            memcpy(q, input.data(), input.size());
            upload->Unmap(0, nullptr);
            barrier(p.scratch, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            c.cl->CopyBufferRegion(p.scratch, p.in_at, upload.Get(), 0, (input.size() + 3) & ~3ull);
            barrier(p.scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        } else {
            barrier(p.scratch, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        if (p.views) {
            ID3D12DescriptorHeap* h[] = {heap.Get()};
            c.cl->SetDescriptorHeaps(1, h);
        }
        c.cl->SetComputeRootSignature(root.Get());
        if (p.views)
            c.cl->SetComputeRootDescriptorTable(3, heap->GetGPUDescriptorHandleForHeapStart());
        c.cl->SetComputeRootShaderResourceView(1, p.weights->GetGPUVirtualAddress());
        c.cl->SetComputeRootUnorderedAccessView(2, p.scratch->GetGPUVirtualAddress());
        UINT stamp = 0;
        std::vector<const Step*> timed;
        const auto mark = [&] {
            if (stamp < kMaxQueries)
                c.cl->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, stamp++);
        };
        mark();
        ID3D12PipelineState* bound = nullptr;
        D3D12_RESOURCE_BARRIER uav = {};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uav.UAV.pResource = p.scratch;
        const auto number = [&](int i) { return i < static_cast<int>(params.size()) ? params[i] : 0; };
        const auto one = [&](const Step& t, int round) {
            if (t.pso != bound)
                c.cl->SetPipelineState(bound = t.pso);
            std::array<int, kConstants> v = t.value;
            for (int i = 0; i < t.count; ++i)
                if (t.source[i])
                    v[i] = t.source[i] == 1 ? round : number(t.source[i] - 2);
            if (t.count)
                c.cl->SetComputeRoot32BitConstants(0, t.count, v.data(), 0);
            c.cl->Dispatch(t.x, t.y, t.z);
            c.cl->ResourceBarrier(1, &uav);
            if (profile && stamp + 1 < kMaxQueries) {
                mark();
                timed.push_back(&t);
            }
        };
        for (size_t i = 0; i < p.steps.size();) {
            const int l = p.steps[i].loop;
            if (l < 0) {
                one(p.steps[i++], 0);
                continue;
            }
            size_t e = i;
            while (e < p.steps.size() && p.steps[e].loop == l)
                ++e;
            const int n = p.loops[l] < 0 ? (std::min)(number(-p.loops[l] - 1), 448) : p.loops[l];
            for (int k = 0; k < n; ++k)
                for (size_t j = i; j < e; ++j)
                    one(p.steps[j], k);
            i = e;
        }
        mark();
        barrier(p.scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (p.out_bytes)
            c.cl->CopyBufferRegion(readback.Get(), 0, p.scratch, p.out_at, p.out_bytes);
        c.cl->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, stamp, stamps.Get(), 0);
        barrier(p.scratch, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        const auto t1 = Clock::now();
        finish();
        const double wait = ms(t1);
        void* q = nullptr;
        if (p.out_bytes) {
            check(readback->Map(0, nullptr, &q), "Map readback");
            r.output.assign(static_cast<const char*>(q), static_cast<size_t>(p.out_bytes));
            readback->Unmap(0, nullptr);
        }
        UINT64 hz = 1;
        c.queue->GetTimestampFrequency(&hz);
        check(stamps->Map(0, nullptr, &q), "Map stamps");
        const auto* s = static_cast<const UINT64*>(q);
        char b[256];
        snprintf(b, sizeof b, "{\"load_ms\":%.2f,\"gpu_ms\":%.3f,\"wait_ms\":%.3f,\"total_ms\":%.3f", load,
                 1e3 * double(s[stamp - 1] - s[0]) / double(hz), wait, ms(t0));
        r.info = b;
        if (profile) {
            std::map<std::string, std::pair<int, double>> sum;
            for (size_t i = 0; i < timed.size(); ++i) {
                auto& e = sum[timed[i]->name + " " + std::to_string(timed[i]->x) + "x" +
                              std::to_string(timed[i]->y) + "x" + std::to_string(timed[i]->z)];
                ++e.first;
                e.second += 1e3 * double(s[i + 1] - s[i]) / double(hz);
            }
            r.info += ",\"steps\":{";
            bool first = true;
            for (const auto& [k, v] : sum) {
                snprintf(b, sizeof b, "%s\"%s\":[%d,%.3f]", first ? "" : ",", k.c_str(), v.first, v.second);
                r.info += b;
                first = false;
            }
            r.info += "}";
        }
        r.info += "}";
        stamps->Unmap(0, nullptr);
        return r;
    }
};
std::mutex g_mu;
std::unique_ptr<Engine> g_engine;
std::unique_ptr<Ort::Env> g_env;
std::unique_ptr<Ort::Session> g_voice;
std::string g_voice_key;
} // namespace

Result run(const std::string& name, const std::string& input, const std::vector<int>& params,
           int profile) {
    std::lock_guard<std::mutex> lock(g_mu);
    try {
        if (!g_engine)
            g_engine = std::make_unique<Engine>();
        return profile >= 100 ? g_engine->queued(name, params, profile - 100)
                              : g_engine->run(name, input, params, profile != 0);
    } catch (const std::exception& e) {
        // An open list or a removed device cannot be reused; a bad program can be retried.
        if (g_engine &&
            (g_engine->recording || FAILED(g_engine->c.device->GetDeviceRemovedReason())))
            g_engine.reset();
        Result r;
        r.error = e.what();
        log_output("[xllama] gpu program " + name + ": " + r.error + "\n");
        return r;
    }
}
void reset() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_engine.reset();
    g_voice.reset();
    g_voice_key.clear();
}
Result encode_voice(const std::string& file, const std::vector<long long>& ids, float noise,
                    float length, float noise_w, int threads) {
    std::lock_guard<std::mutex> lock(g_mu);
    Result r;
    try {
        const auto t0 = Clock::now();
        const std::string key = file + std::to_string(threads);
        if (!g_env)
            g_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "voice");
        if (!g_voice || g_voice_key != key) {
            Ort::SessionOptions so;
            so.SetIntraOpNumThreads(threads);
            so.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
            g_voice = std::make_unique<Ort::Session>(*g_env, utf8_to_wstring(path_of(file)).c_str(), so);
            g_voice_key = key;
        }
        const double load = ms(t0);
        std::vector<int64_t> id(ids.begin(), ids.end());
        int64_t n = static_cast<int64_t>(id.size());
        float scales[3] = {noise, length, noise_w};
        const int64_t s0[] = {1, n}, s1[] = {1}, s2[] = {3};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<int64_t>(mem, id.data(), id.size(), s0, 2));
        in.push_back(Ort::Value::CreateTensor<int64_t>(mem, &n, 1, s1, 1));
        in.push_back(Ort::Value::CreateTensor<float>(mem, scales, 3, s2, 1));
        const char* names[] = {"input", "input_lengths", "scales"};
        Ort::AllocatorWithDefaultOptions alloc;
        auto out_name = g_voice->GetOutputNameAllocated(0, alloc);
        const char* outs[] = {out_name.get()};
        auto out = g_voice->Run(Ort::RunOptions{nullptr}, names, in.data(), 3, outs, 1);
        const size_t count = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
        r.output.assign(reinterpret_cast<const char*>(out[0].GetTensorData<float>()), count * 4);
        r.info = "{\"load_ms\":" + std::to_string(load) + ",\"total_ms\":" + std::to_string(ms(t0)) + "}";
    } catch (const std::exception& e) {
        r.error = e.what();
        g_voice.reset();
    }
    return r;
}
} // namespace xllama::gpuprog
#endif
