// mgeHost64 — pipeline prefetch (psoprefetch.h has the why). Default MSVC ABI: no Forge headers, plain
// D3D12 types only, so the containers stay on the CRT allocator.
#define _CRT_SECURE_NO_WARNINGS   // fopen / getenv, as in the rest of the host
#include "psoprefetch.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "support/log.h"

// The Forge fork's PSO create hooks (Direct3D12Hooks.c).
extern "C" HRESULT (*gHookCreateGraphicsPso)(ID3D12Device*, const D3D12_GRAPHICS_PIPELINE_STATE_DESC*, ID3D12PipelineState**);
extern "C" HRESULT (*gHookCreateComputePso)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, ID3D12PipelineState**);

namespace PsoPrefetch {
namespace {

const char kRecipe[] = "mgeHost64-psorecipe.bin";
const char kMagic[8] = { 'M', 'G', 'E', 'P', 'S', 'O', '0', '1' };
const char kShaderDir[] = "DIRECT3D12";   // Forge: RD_SHADER_BINARIES ("") / getShaderPlatformName()
constexpr uint32_t kMaxMissed = 3;        // sessions an unused entry survives
constexpr int kMaxStages = 5;             // VS PS DS HS GS (compute: CS only)
// Canonical record header: kind, root signature, stage count, 0, then one u64 content hash per stage.
constexpr size_t kHashOfs = 4;

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t blobHash(const void* p, size_t n) {
    if (!p || !n) { return 0; }
    const uint64_t h = fnv(p, n) ^ ((uint64_t)n * 0x9E3779B97F4A7C15ull);
    return h ? h : 1;
}

enum State { kQueued, kBuilding, kReady, kFailed, kSettled };

struct Entry {
    std::vector<uint8_t> rec;          // canonical desc; the stage hashes are the CURRENT shader files'
    uint64_t key = 0;
    std::string names[kMaxStages];     // shader file per stage ("" = none / not yet known)
    int state = kSettled;
    ID3D12PipelineState* pso = nullptr;
    uint32_t missed = 0;
    bool fromRecipe = false, used = false;
};

std::mutex g_mx;
std::condition_variable g_cv;
std::deque<Entry> g_entries;                                // stable addresses
std::unordered_multimap<uint64_t, Entry*> g_byKey;
std::unordered_map<uint64_t, std::vector<uint8_t>> g_blobs; // recipe shaders, by content hash
std::unordered_map<uint64_t, std::string> g_blobName;       // content hash -> shader file
std::vector<Entry*> g_queue, g_useOrder;
size_t g_next = 0;
bool g_stop = false, g_started = false;
std::vector<std::thread> g_workers;
ID3D12Device* g_dev = nullptr;
ID3D12RootSignature* g_rs[2] = {};
std::atomic<unsigned> g_done{0};
unsigned g_total = 0;
unsigned g_hits = 0, g_waits = 0, g_selfBuilt = 0, g_misses = 0, g_failed = 0;
volatile unsigned* g_progress = nullptr;
double g_t0 = 0.0;

double nowMs() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
}

// ---- canonical encoding -------------------------------------------------------------------------
struct W {
    std::vector<uint8_t>& v;
    void raw(const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; v.insert(v.end(), b, b + n); }
    template <class T> void put(const T& x) { raw(&x, sizeof(T)); }
    void str(const char* s) { const uint16_t n = (uint16_t)(s ? std::strlen(s) : 0); put(n); raw(s, n); }
};
struct R {
    const uint8_t* p; const uint8_t* e;
    bool raw(void* d, size_t n) { if ((size_t)(e - p) < n) { return false; } std::memcpy(d, p, n); p += n; return true; }
    template <class T> bool get(T& x) { return raw(&x, sizeof(T)); }
    bool str(std::string& s) {
        uint16_t n; if (!get(n) || (size_t)(e - p) < n) { return false; }
        s.assign((const char*)p, n); p += n; return true;
    }
};

// Member-wise into zeroed structs: the UINT8 masks leave padding the hash must not see.
D3D12_BLEND_DESC canonBlend(const D3D12_BLEND_DESC& s) {
    D3D12_BLEND_DESC d; std::memset(&d, 0, sizeof d);
    d.AlphaToCoverageEnable = s.AlphaToCoverageEnable; d.IndependentBlendEnable = s.IndependentBlendEnable;
    for (int i = 0; i < 8; ++i) {
        const auto& a = s.RenderTarget[i]; auto& b = d.RenderTarget[i];
        b.BlendEnable = a.BlendEnable; b.LogicOpEnable = a.LogicOpEnable; b.SrcBlend = a.SrcBlend; b.DestBlend = a.DestBlend;
        b.BlendOp = a.BlendOp; b.SrcBlendAlpha = a.SrcBlendAlpha; b.DestBlendAlpha = a.DestBlendAlpha;
        b.BlendOpAlpha = a.BlendOpAlpha; b.LogicOp = a.LogicOp; b.RenderTargetWriteMask = a.RenderTargetWriteMask;
    }
    return d;
}
D3D12_DEPTH_STENCIL_DESC canonDepth(const D3D12_DEPTH_STENCIL_DESC& s) {
    D3D12_DEPTH_STENCIL_DESC d; std::memset(&d, 0, sizeof d);
    d.DepthEnable = s.DepthEnable; d.DepthWriteMask = s.DepthWriteMask; d.DepthFunc = s.DepthFunc;
    d.StencilEnable = s.StencilEnable; d.StencilReadMask = s.StencilReadMask; d.StencilWriteMask = s.StencilWriteMask;
    d.FrontFace = s.FrontFace; d.BackFace = s.BackFace;   // four 4-byte enums each: no padding
    return d;
}

int rsIndex(ID3D12RootSignature* rs) { return rs == g_rs[0] ? 0 : rs == g_rs[1] ? 1 : -1; }

void header(W& w, uint8_t kind, int rs, int n, const D3D12_SHADER_BYTECODE* const* st) {
    w.put(kind); w.put((uint8_t)rs); w.put((uint8_t)n); w.put((uint8_t)0);
    for (int i = 0; i < n; ++i) { w.put(blobHash(st[i]->pShaderBytecode, st[i]->BytecodeLength)); }
}

bool encodeGfx(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* d, std::vector<uint8_t>& rec) {
    const int rs = rsIndex(d->pRootSignature);
    if (rs < 0 || d->StreamOutput.NumEntries || d->CachedPSO.CachedBlobSizeInBytes) { return false; }
    const D3D12_SHADER_BYTECODE* st[kMaxStages] = { &d->VS, &d->PS, &d->DS, &d->HS, &d->GS };
    W w{ rec };
    header(w, 0, rs, kMaxStages, st);
    w.put((uint32_t)d->Flags);
    w.put(canonBlend(d->BlendState));
    w.put(d->SampleMask);
    w.put(d->RasterizerState);
    w.put(canonDepth(d->DepthStencilState));
    w.put(d->IBStripCutValue); w.put(d->PrimitiveTopologyType);
    const UINT nrt = std::min<UINT>(d->NumRenderTargets, 8);
    w.put(nrt);
    for (UINT i = 0; i < nrt; ++i) { w.put(d->RTVFormats[i]); }
    w.put(d->DSVFormat); w.put(d->SampleDesc); w.put(d->NodeMask);
    w.put(d->InputLayout.NumElements);
    for (UINT i = 0; i < d->InputLayout.NumElements; ++i) {
        const D3D12_INPUT_ELEMENT_DESC& e = d->InputLayout.pInputElementDescs[i];
        w.str(e.SemanticName);
        w.put(e.SemanticIndex); w.put(e.Format); w.put(e.InputSlot); w.put(e.AlignedByteOffset);
        w.put(e.InputSlotClass); w.put(e.InstanceDataStepRate);
    }
    return true;
}
bool encodeCompute(const D3D12_COMPUTE_PIPELINE_STATE_DESC* d, std::vector<uint8_t>& rec) {
    const int rs = rsIndex(d->pRootSignature);
    if (rs < 0 || d->CachedPSO.CachedBlobSizeInBytes) { return false; }
    const D3D12_SHADER_BYTECODE* st[1] = { &d->CS };
    W w{ rec };
    header(w, 1, rs, 1, st);
    w.put((uint32_t)d->Flags); w.put(d->NodeMask);
    return true;
}

// A desc rebuilt from a record; owns the strings and the element array it points into.
struct Decoded {
    uint8_t kind = 0;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC g{};
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    std::vector<D3D12_INPUT_ELEMENT_DESC> elems;
    std::deque<std::string> names;
};
// Under g_mx (reads g_blobs; the blob storage it points at never moves).
bool decode(const Entry& en, Decoded& out) {
    R r{ en.rec.data(), en.rec.data() + en.rec.size() };
    uint8_t kind, rs, n, pad;
    if (!r.get(kind) || !r.get(rs) || !r.get(n) || !r.get(pad) || rs > 1 || n > kMaxStages) { return false; }
    D3D12_SHADER_BYTECODE bc[kMaxStages] = {};
    for (int i = 0; i < n; ++i) {
        uint64_t h; if (!r.get(h)) { return false; }
        if (!h) { continue; }
        auto it = g_blobs.find(h);
        if (it == g_blobs.end()) { return false; }
        bc[i].pShaderBytecode = it->second.data(); bc[i].BytecodeLength = it->second.size();
    }
    out.kind = kind;
    if (kind == 1) {
        auto& c = out.c;
        uint32_t fl;
        if (n != 1 || !r.get(fl) || !r.get(c.NodeMask)) { return false; }
        c.Flags = (D3D12_PIPELINE_STATE_FLAGS)fl; c.pRootSignature = g_rs[rs]; c.CS = bc[0];
        return r.p == r.e;
    }
    if (kind != 0 || n != kMaxStages) { return false; }
    auto& g = out.g;
    uint32_t fl; UINT nrt;
    if (!r.get(fl) || !r.get(g.BlendState) || !r.get(g.SampleMask) || !r.get(g.RasterizerState) ||
        !r.get(g.DepthStencilState) || !r.get(g.IBStripCutValue) || !r.get(g.PrimitiveTopologyType) || !r.get(nrt) || nrt > 8) {
        return false;
    }
    g.NumRenderTargets = nrt;
    for (UINT i = 0; i < nrt; ++i) { if (!r.get(g.RTVFormats[i])) { return false; } }
    UINT ne;
    if (!r.get(g.DSVFormat) || !r.get(g.SampleDesc) || !r.get(g.NodeMask) || !r.get(ne) || ne > 64) { return false; }
    out.elems.resize(ne);
    for (UINT i = 0; i < ne; ++i) {
        auto& e = out.elems[i];
        out.names.emplace_back();
        if (!r.str(out.names.back()) || !r.get(e.SemanticIndex) || !r.get(e.Format) || !r.get(e.InputSlot) ||
            !r.get(e.AlignedByteOffset) || !r.get(e.InputSlotClass) || !r.get(e.InstanceDataStepRate)) {
            return false;
        }
        e.SemanticName = out.names.back().c_str();
    }
    g.Flags = (D3D12_PIPELINE_STATE_FLAGS)fl;
    g.pRootSignature = g_rs[rs];
    g.VS = bc[0]; g.PS = bc[1]; g.DS = bc[2]; g.HS = bc[3]; g.GS = bc[4];
    g.InputLayout.NumElements = ne;
    g.InputLayout.pInputElementDescs = ne ? out.elems.data() : nullptr;
    return r.p == r.e;
}

// ---- shader files -------------------------------------------------------------------------------
// The DXIL container Forge hands D3D12 for a D3D12 FSL binary: its one derivative, a "DXBC" container
// whose u32 at +24 is its total size. Raw (non-FSL) binaries are the container themselves.
bool loadShaderFile(const std::string& name, std::vector<uint8_t>& out) {
    const std::string path = std::string(kShaderDir) + "\\" + name;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { return false; }
    std::vector<uint8_t> all;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz > 0 && sz < (64l << 20)) { all.resize((size_t)sz); if (std::fread(all.data(), 1, all.size(), f) != all.size()) { all.clear(); } }
    std::fclose(f);
    for (size_t i = 0; i + 28 <= all.size(); ++i) {
        if (std::memcmp(&all[i], "DXBC", 4) != 0) { continue; }
        uint32_t len; std::memcpy(&len, &all[i + 24], 4);
        if (len >= 32 && i + len <= all.size()) { out.assign(all.begin() + i, all.begin() + i + len); return true; }
    }
    return false;
}

// Every shader file's content hash -> its name: for pipelines first seen this session.
void indexShaderDir() {
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((std::string(kShaderDir) + "\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) { return; }
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { continue; }
        const std::string n = fd.cFileName;
        if (n.size() > 5 && (n.compare(n.size() - 5, 5, ".dxil") == 0)) { continue; }
        std::vector<uint8_t> b;
        if (loadShaderFile(n, b)) { g_blobName.emplace(blobHash(b.data(), b.size()), n); }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

// ---- the recipe ---------------------------------------------------------------------------------
Entry* findLocked(uint64_t key, const std::vector<uint8_t>& rec) {
    auto range = g_byKey.equal_range(key);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second->rec == rec) { return it->second; }
    }
    return nullptr;
}

void loadRecipe() {
    FILE* f = std::fopen(kRecipe, "rb");
    if (!f) { LOG::logline(">> [psoprefetch] no recipe yet (%s): this session records one", kRecipe); return; }
    std::vector<uint8_t> all;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz > 0) { all.resize((size_t)sz); if (std::fread(all.data(), 1, all.size(), f) != all.size()) { all.clear(); } }
    std::fclose(f);
    R r{ all.data(), all.data() + all.size() };
    char magic[8]; uint32_t count = 0;
    if (!r.raw(magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !r.get(count)) {
        LOG::logline(">> [psoprefetch] %s unreadable: ignored", kRecipe); return;
    }
    std::unordered_map<std::string, uint64_t> fileHash;   // each shader file read once
    unsigned stale = 0;
    for (uint32_t i = 0; i < count; ++i) {
        Entry e;
        uint32_t len;
        if (!r.get(e.missed) || !r.get(len) || (size_t)(r.e - r.p) < len) { break; }
        e.rec.assign(r.p, r.p + len); r.p += len;
        if (e.rec.size() < kHashOfs) { break; }
        const int n = e.rec[2];
        if (n > kMaxStages || e.rec.size() < kHashOfs + 8u * n) { break; }
        bool readOk = true;
        for (int s = 0; s < n && readOk; ++s) { readOk = r.str(e.names[s]); }
        if (!readOk) { break; }
        bool ok = true;
        for (int s = 0; s < n; ++s) {
            uint64_t h = 0;
            if (!e.names[s].empty()) {
                auto it = fileHash.find(e.names[s]);
                if (it == fileHash.end()) {
                    std::vector<uint8_t> b;
                    if (loadShaderFile(e.names[s], b)) {
                        h = blobHash(b.data(), b.size());
                        g_blobName.emplace(h, e.names[s]);
                        g_blobs.emplace(h, std::move(b));
                    }
                    it = fileHash.emplace(e.names[s], h).first;
                }
                h = it->second;
                if (!h) { ok = false; }   // the file is gone
            }
            std::memcpy(&e.rec[kHashOfs + 8u * s], &h, 8);
        }
        if (!ok) { ++stale; continue; }
        e.key = fnv(e.rec.data(), e.rec.size());
        if (findLocked(e.key, e.rec)) { continue; }
        e.fromRecipe = true;
        e.state = kQueued;
        g_entries.push_back(std::move(e));
        Entry* p = &g_entries.back();
        g_byKey.emplace(p->key, p);
        g_queue.push_back(p);
    }
    g_total = (unsigned)g_queue.size();
    LOG::logline(">> [psoprefetch] recipe: %u pipelines, %u shader files (%u entries dropped: shader file gone)", g_total,
                 (unsigned)g_blobs.size(), stale);
}

void publishProgress() {
    if (g_progress) {
        const unsigned d = g_done.load();
        if (d > *g_progress) { *g_progress = d; }
    }
}

void worker() {
    for (;;) {
        std::unique_lock<std::mutex> lk(g_mx);
        Entry* e = nullptr;
        while (!g_stop && g_next < g_queue.size()) {
            Entry* c = g_queue[g_next++];
            if (c->state == kQueued) { e = c; break; }
        }
        if (!e) { return; }
        e->state = kBuilding;
        Decoded d;
        const bool ok = decode(*e, d);
        lk.unlock();
        ID3D12PipelineState* p = nullptr;
        HRESULT hr = E_FAIL;
        if (ok) {
            hr = d.kind == 1 ? g_dev->CreateComputePipelineState(&d.c, IID_PPV_ARGS(&p))
                             : g_dev->CreateGraphicsPipelineState(&d.g, IID_PPV_ARGS(&p));
        }
        lk.lock();
        if (SUCCEEDED(hr) && p) { e->pso = p; e->state = kReady; }
        else { e->state = kFailed; ++g_failed; }
        const unsigned n = ++g_done;
        g_cv.notify_all();
        lk.unlock();
        publishProgress();
        if (n == g_total) {
            LOG::logline(">> [psoprefetch] all %u built in %.1f s (%u failed)", n, (nowMs() - g_t0) / 1000.0, g_failed);
        }
    }
}

// The host asked for this desc: hand it the worker's pipeline, or build it here.
template <class Create>
HRESULT obtain(std::vector<uint8_t>& rec, const D3D12_SHADER_BYTECODE* const* st, int n, Create create, ID3D12PipelineState** pp) {
    const uint64_t key = fnv(rec.data(), rec.size());
    std::unique_lock<std::mutex> lk(g_mx);
    Entry* e = findLocked(key, rec);
    if (e && e->fromRecipe) {
        // The record carries content hashes; a collision would hand over the wrong shaders, so compare the bytes.
        for (int i = 0; i < n && e; ++i) {
            uint64_t h; std::memcpy(&h, &rec[kHashOfs + 8u * i], 8);
            if (!h) { continue; }
            auto it = g_blobs.find(h);
            if (it == g_blobs.end() || it->second.size() != st[i]->BytecodeLength ||
                std::memcmp(it->second.data(), st[i]->pShaderBytecode, it->second.size()) != 0) {
                e = nullptr;
            }
        }
    }
    if (!e) {
        Entry ne;
        ne.rec = std::move(rec); ne.key = key; ne.used = true;
        g_entries.push_back(std::move(ne));
        e = &g_entries.back();
        g_byKey.emplace(key, e);
        g_useOrder.push_back(e);
        ++g_misses;
        lk.unlock();
        return create();
    }
    if (!e->used) { e->used = true; g_useOrder.push_back(e); }
    if (e->state == kQueued) {   // no worker has reached it: build it here rather than wait behind the queue
        e->state = kBuilding;
        lk.unlock();
        const HRESULT hr = create();
        lk.lock();
        e->state = kSettled; ++g_selfBuilt;
        const unsigned d = ++g_done;
        g_cv.notify_all();
        lk.unlock();
        publishProgress();
        (void)d;
        return hr;
    }
    if (e->state == kBuilding) {
        ++g_waits;
        g_cv.wait(lk, [e] { return e->state != kBuilding; });
    }
    if (e->state == kReady) {
        *pp = e->pso; e->pso = nullptr; e->state = kSettled; ++g_hits;
        return S_OK;
    }
    lk.unlock();   // failed, or already handed out once: an ordinary build
    return create();
}

HRESULT hookGfx(ID3D12Device* dev, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* d, ID3D12PipelineState** pp) {
    std::vector<uint8_t> rec;
    auto create = [&] { return dev->CreateGraphicsPipelineState(d, IID_PPV_ARGS(pp)); };
    if (!encodeGfx(d, rec)) { return create(); }
    const D3D12_SHADER_BYTECODE* st[kMaxStages] = { &d->VS, &d->PS, &d->DS, &d->HS, &d->GS };
    return obtain(rec, st, kMaxStages, create, pp);
}
HRESULT hookCompute(ID3D12Device* dev, const D3D12_COMPUTE_PIPELINE_STATE_DESC* d, ID3D12PipelineState** pp) {
    std::vector<uint8_t> rec;
    auto create = [&] { return dev->CreateComputePipelineState(d, IID_PPV_ARGS(pp)); };
    if (!encodeCompute(d, rec)) { return create(); }
    const D3D12_SHADER_BYTECODE* st[1] = { &d->CS };
    return obtain(rec, st, 1, create, pp);
}

bool writeRecipeFile() {
    // Names for the stages of pipelines first seen this session.
    bool needIndex = false;
    for (Entry* e : g_useOrder) {
        const int n = std::min<int>(e->rec[2], kMaxStages);
        for (int s = 0; s < n; ++s) {
            uint64_t h; std::memcpy(&h, &e->rec[kHashOfs + 8u * s], 8);
            if (h && !g_blobName.count(h)) { needIndex = true; }
        }
    }
    if (needIndex) { indexShaderDir(); }
    // Used this session, in the order asked for; then the recipe's unused ones, aged — but only after a
    // session that got through the startup build (one quit at the main menu says nothing about them).
    const bool age = g_useOrder.size() * 2 >= g_total;
    std::vector<std::pair<Entry*, uint32_t>> out;
    for (Entry* e : g_useOrder) { out.emplace_back(e, 0u); }
    for (Entry* e : g_queue) {
        if (e->used) { continue; }
        const uint32_t m = e->missed + (age ? 1u : 0u);
        if (m < kMaxMissed) { out.emplace_back(e, m); }
    }
    std::vector<uint8_t> buf;
    W w{ buf };
    w.raw(kMagic, 8);
    w.put((uint32_t)0);   // count, patched below
    uint32_t count = 0, unnamed = 0;
    for (auto& [e, missed] : out) {
        const int n = std::min<int>(e->rec[2], kMaxStages);
        std::string names[kMaxStages];
        bool ok = true;
        for (int s = 0; s < n; ++s) {
            uint64_t h; std::memcpy(&h, &e->rec[kHashOfs + 8u * s], 8);
            if (!h) { continue; }
            auto it = g_blobName.find(h);
            if (it == g_blobName.end()) { ok = false; break; }   // not from a shader file (hot reload)
            names[s] = it->second;
        }
        if (!ok) { ++unnamed; continue; }
        w.put(missed); w.put((uint32_t)e->rec.size()); w.raw(e->rec.data(), e->rec.size());
        for (int s = 0; s < n; ++s) { w.str(names[s].c_str()); }
        ++count;
    }
    std::memcpy(&buf[8], &count, 4);
    const std::string tmp = std::string(kRecipe) + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { return false; }
    const bool wrote = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!wrote || !MoveFileExA(tmp.c_str(), kRecipe, MOVEFILE_REPLACE_EXISTING)) { return false; }
    LOG::logline(">> [psoprefetch] recipe written: %u pipelines (%u used this session, %u not from a shader file)", count,
                 (unsigned)g_useOrder.size(), unnamed);
    return true;
}

}   // namespace

void start(ID3D12Device* device, ID3D12RootSignature* graphicsRs, ID3D12RootSignature* computeRs) {
    if (g_started || !device) { return; }
    g_started = true;
    g_t0 = nowMs();
    g_dev = device; g_rs[0] = graphicsRs; g_rs[1] = computeRs;
    {
        std::lock_guard<std::mutex> lk(g_mx);
        loadRecipe();
    }
    gHookCreateGraphicsPso = hookGfx;
    gHookCreateComputePso = hookCompute;
    // MGE_PSO_THREADS: worker count (0 = record only). Default one per core: the main thread mostly waits.
    unsigned n = std::thread::hardware_concurrency();
    if (const char* s = std::getenv("MGE_PSO_THREADS")) { n = (unsigned)std::atoi(s); }
    n = std::min(n, 8u);
    if (!g_total) { n = 0; }
    for (unsigned i = 0; i < n; ++i) { g_workers.emplace_back(worker); }
    LOG::logline(">> [psoprefetch] %u workers on %u recipe pipelines (load %.0f ms)", n, g_total, nowMs() - g_t0);
}

void stop(bool writeRecipe) {
    if (!g_started) { return; }
    {
        std::lock_guard<std::mutex> lk(g_mx);
        g_stop = true;
    }
    for (auto& t : g_workers) { t.join(); }
    g_workers.clear();
    gHookCreateGraphicsPso = nullptr;
    gHookCreateComputePso = nullptr;
    std::lock_guard<std::mutex> lk(g_mx);
    unsigned unclaimed = 0;
    for (Entry& e : g_entries) {
        if (e.pso) { e.pso->Release(); e.pso = nullptr; ++unclaimed; }
    }
    LOG::logline(">> [psoprefetch] session: %u handed over (%u after a wait), %u built on the main thread before a worker "
                 "reached them, %u not in the recipe, %u failed, %u built but never asked for",
                 g_hits, g_waits, g_selfBuilt, g_misses, g_failed, unclaimed);
    if (writeRecipe && !g_useOrder.empty() && !writeRecipeFile()) {
        LOG::logline(">> [psoprefetch] recipe write FAILED");
    }
    g_started = false;
}

unsigned done() { return g_done.load(); }
unsigned total() { return g_total; }
void setProgressSink(volatile unsigned* p) { g_progress = p; publishProgress(); }

}   // namespace PsoPrefetch
