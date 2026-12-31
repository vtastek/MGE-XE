// D3D11 PRESENT FROM MORROWIND'S PROCESS — see d3d11present.h.
#include "../support/xespaths.h"
#include "d3d11present.h"

#include "support/log.h"
#include "support/pngsave.h"

#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <dxgi1_3.h>
#include <dxgi1_6.h>

#include "framepace.h"
#include "renderprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace D3D11Present {
namespace {
    using PFN_CreateDevice  = HRESULT(WINAPI*)(IDXGIAdapter*, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL*,
                                                UINT, UINT, ID3D11Device**, D3D_FEATURE_LEVEL*, ID3D11DeviceContext**);
    using PFN_CreateFactory = HRESULT(WINAPI*)(UINT, REFIID, void**);

    // The swapchain is B8G8R8A8: MW's back buffer (X8R8G8B8) and the host's slots (B8G8R8A8_UNORM, 87) are both it.
    constexpr DXGI_FORMAT kFmt = DXGI_FORMAT_B8G8R8A8_UNORM;

    // The context has one user at a time: main, or the keep-alive thread for main, and the loading screen's thread beside them.
    std::recursive_mutex& s_ctxMx = *new std::recursive_mutex;
    using Lock = std::lock_guard<std::recursive_mutex>;

    int   s_enabled = -1;
    bool  s_devFailed = false, s_devReady = false;
    HWND  s_hwnd = nullptr;
    UINT  s_bbW = 0, s_bbH = 0;

    ID3D11Device5*        s_dev = nullptr;
    ID3D11DeviceContext4* s_ctx = nullptr;
    IDXGIFactory6*        s_factory = nullptr;
    IDXGISwapChain1*      s_swap = nullptr;
    UINT                  s_presentFlags = 0;
    bool                  s_tearing = false;
    ID3D11Fence*          s_copyFence = nullptr;   // ours: one signal per copy out of a host slot
    HANDLE                s_copyEvent = nullptr;
    std::uint64_t         s_copyValue = 0;
    struct CopyRec { std::uint64_t hostFence = 0, value = 0; };
    CopyRec               s_rec[2];   // [0] = newest copy, [1] = the one before

    // The host's side: opened lazily, dropped when the host goes.
    HANDLE           s_rtHandle[2] = {}, s_fenceHandle = nullptr;
    UINT             s_rw = 0, s_rh = 0;
    bool             s_hostOpen = false, s_hostFailed = false;
    ID3D11Texture2D* s_rt[2] = {};
    ID3D11Fence*     s_hostFence = nullptr;
    HANDLE           s_keptHandle = nullptr;
    ID3D11Texture2D* s_kept = nullptr;
    ID3D11Texture2D* s_keptStage = nullptr;
    UINT             s_keptStageW = 0, s_keptStageH = 0;
    UINT             s_slotW = 0, s_slotH = 0;   // the slot textures' size (>= the render rect)

    // SCALING (render rect != back buffer: render scale, SSAA, DLSS output size): one fullscreen triangle into the back
    // buffer sampling the slot bilinearly (the composite blit's StretchRect filter). Shaders compiled once with the
    // system d3dcompiler_47.dll; if that fails the presenter keeps the 1:1 copy and says so.
    bool                      s_scaleTried = false, s_scaleReady = false;
    ID3D11VertexShader*       s_vs = nullptr;
    ID3D11PixelShader*        s_ps = nullptr;
    ID3D11PixelShader*        s_psOver = nullptr;   // keeps the alpha: drawn over with s_over
    ID3D11PixelShader*        s_psFade = nullptr;
    ID3D11PixelShader*        s_psFlat = nullptr;   // one colour (times its alpha) from s_cb: the frame graph's shade
    ID3D11BlendState*         s_over = nullptr;     // colour is already times alpha
    ID3D11SamplerState*       s_linear = nullptr;
    ID3D11Buffer*             s_cb = nullptr;
    ID3D11RenderTargetView*   s_bbRtv = nullptr;   // flip model: buffer 0 is always the current back buffer
    ID3D11ShaderResourceView* s_slotSrv[2] = {};
    UINT                      s_loggedRw = 0, s_loggedRh = 0, s_loggedBw = 0, s_loggedBh = 0;

    template <class T> void rel(T*& p) { if (p) { p->Release(); p = nullptr; } }

    void logFail(const char* what, HRESULT hr) {
        LOG::logline("!! [d3d11present] %s failed (0x%08X)", what, (unsigned)hr);
        LOG::flush();
    }

    bool buildDevice() {
        HMODULE d3d11 = LoadLibraryA("d3d11.dll");
        HMODULE dxgi  = LoadLibraryA("dxgi.dll");
        auto createDevice  = d3d11 ? (PFN_CreateDevice)GetProcAddress(d3d11, "D3D11CreateDevice") : nullptr;
        auto createFactory = dxgi ? (PFN_CreateFactory)GetProcAddress(dxgi, "CreateDXGIFactory2") : nullptr;
        if (!createDevice || !createFactory) { logFail("loading d3d11/dxgi", E_FAIL); return false; }
        HRESULT hr = createFactory(0, __uuidof(IDXGIFactory6), (void**)&s_factory);
        if (FAILED(hr) || !s_factory) { logFail("CreateDXGIFactory2 (IDXGIFactory6)", hr); return false; }
        // The shared slots live on the host's GPU: on a hybrid laptop the discrete one (also DXVK's here).
        IDXGIAdapter1* ad = nullptr;
        hr = s_factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, __uuidof(IDXGIAdapter1), (void**)&ad);
        if (FAILED(hr) || !ad) { logFail("EnumAdapterByGpuPreference", hr); return false; }
        DXGI_ADAPTER_DESC1 adesc = {};
        ad->GetDesc1(&adesc);
        ID3D11Device* dev = nullptr;
        ID3D11DeviceContext* ctx = nullptr;
        const D3D_FEATURE_LEVEL fl[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
        hr = createDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, fl, 2,
                          D3D11_SDK_VERSION, &dev, nullptr, &ctx);
        rel(ad);
        if (FAILED(hr) || !dev) { logFail("D3D11CreateDevice", hr); return false; }
        hr = dev->QueryInterface(__uuidof(ID3D11Device5), (void**)&s_dev);
        const HRESULT hr2 = ctx->QueryInterface(__uuidof(ID3D11DeviceContext4), (void**)&s_ctx);
        rel(dev); rel(ctx);
        if (FAILED(hr) || FAILED(hr2)) { logFail("ID3D11Device5 / ID3D11DeviceContext4", FAILED(hr) ? hr : hr2); return false; }
        hr = s_dev->CreateFence(0, D3D11_FENCE_FLAG_NONE, __uuidof(ID3D11Fence), (void**)&s_copyFence);
        if (FAILED(hr) || !s_copyFence) { logFail("CreateFence (copy fence)", hr); return false; }
        s_copyEvent = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        BOOL tearing = FALSE;
        s_factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing));
        s_tearing = tearing != FALSE;
        char name[128] = {};
        WideCharToMultiByte(CP_UTF8, 0, adesc.Description, -1, name, sizeof(name) - 1, nullptr, nullptr);
        LOG::logline(">> [d3d11present] device on %s, tearing %s", name, s_tearing ? "yes" : "no");
        return true;
    }

    bool buildScaler();

    // The window's swapchain, at the back buffer's size. Built once; resized in place if MW's size changes.
    bool ensureSwapchain(HWND hwnd, UINT w, UINT h) {
        if (s_devFailed) { return false; }
        if (!s_devReady) {
            if (!buildDevice()) { s_devFailed = true; return false; }
            s_devReady = true;
        }
        if (!hwnd || !w || !h) { return false; }
        if (s_swap && hwnd == s_hwnd && w == s_bbW && h == s_bbH) { return true; }
        if (s_swap && hwnd == s_hwnd) {
            s_ctx->ClearState();
            rel(s_bbRtv);   // ResizeBuffers needs every back-buffer reference gone
            s_ctx->Flush();
            const HRESULT hr = s_swap->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, s_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
            if (SUCCEEDED(hr)) {
                LOG::logline(">> [d3d11present] swapchain resized %ux%u -> %ux%u at %.1f ms since launch", s_bbW, s_bbH, w, h,
                             LOG::sinceLaunchMs());
                s_bbW = w; s_bbH = h;
                return true;
            }
            logFail("ResizeBuffers", hr);
            rel(s_swap);
        }
        rel(s_bbRtv);
        rel(s_swap);
        DXGI_SWAP_CHAIN_DESC1 sd = {};
        sd.Width = w; sd.Height = h;
        sd.Format = kFmt;
        sd.SampleDesc.Count = 1;
        sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sd.BufferCount = 2;
        sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
        sd.Flags = s_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
        const HRESULT hr = s_factory->CreateSwapChainForHwnd(s_dev, hwnd, &sd, nullptr, nullptr, &s_swap);
        if (FAILED(hr) || !s_swap) {
            logFail("CreateSwapChainForHwnd (Morrowind's window)", hr);
            s_devFailed = true;   // nothing else can present into this window: say so once, stop trying
            return false;
        }
        s_factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        s_presentFlags = s_tearing ? DXGI_PRESENT_ALLOW_TEARING : 0;
        s_hwnd = hwnd; s_bbW = w; s_bbH = h;
        LOG::logline(">> [d3d11present] swapchain on Morrowind's window %p: %ux%u B8G8R8A8, flip-discard, tearing %s",
                     (void*)hwnd, w, h, s_tearing ? "yes" : "no");
        LOG::flush();
        buildScaler();   // now, not in the middle of the first loading screen: compiling takes longer than a picture
        return true;
    }

    // uv = pixel / backbuffer * (render rect / slot); clamped half a texel inside the rect so the bilinear tap never
    // reads the slot beyond the rendered rect.
    const char kScaleHlsl[] =
        "cbuffer C : register(b0) { float2 uvScale; float2 uvMax; float2 uvMin; float front; float k; };\n"
        "Texture2D<float4> T : register(t0); SamplerState S : register(s0);\n"
        "void vs(uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD0) {\n"
        "  uv = float2((id << 1) & 2, id & 2); pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); }\n"
        "float4 ps(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  return float4(T.SampleLevel(S, clamp(uv * uvScale, uvMin, uvMax), 0).rgb, 1); }\n"
        "float4 psOver(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  return T.SampleLevel(S, clamp(uv * uvScale, uvMin, uvMax), 0); }\n"
        // The loading picture (T) going: the world under it (W) comes through in large patches, its dark a little before its
        // bright, as in the main menu's vistas (loadscreen.hlsl).
        "Texture2D<float4> W : register(t1);\n"
        "float hash(float2 p) { p = frac(p * 0.3183099 + float2(0.71, 0.113)) * 17; return frac(p.x * p.y * (p.x + p.y)); }\n"
        "float noise(float2 x) { float2 i = floor(x), f = frac(x); f = f * f * (3 - 2 * f);\n"
        "  return lerp(lerp(hash(i), hash(i + float2(1, 0)), f.x), lerp(hash(i + float2(0, 1)), hash(i + 1), f.x), f.y); }\n"
        "float fbm(float2 p) { return 0.57 * noise(p) + 0.29 * noise(p * 2.03 + 7.1) + 0.14 * noise(p * 4.1 + 3.7); }\n"
        "float4 psFade(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  float luma = 0;\n"
        "  [unroll] for (int i = 0; i < 4; ++i) { luma += dot(W.SampleLevel(S, clamp((uv + float2(i & 1 ? 0.004 : -0.004, i & 2 ? 0.006 : -0.006)) * uvScale, uvMin, uvMax), 0).rgb, float3(0.075, 0.1475, 0.0275)); }\n"
        "  float s = 0.45 * luma / (luma + 0.25) + (fbm(pos.xy / (190 * k)) - 0.5) * 1.7 + (fbm(pos.xy / (28 * k) + 40) - 0.5) * 0.15;\n"
        "  float a = 1 - smoothstep(s - 0.16, s + 0.16, front);\n"
        "  return float4(T.SampleLevel(S, uv, 0).rgb * a, a); }\n"
        // The fly-by's last picture (T) from another place: what lies under the horizon is on level ground, the rest is far away.
        "cbuffer K : register(b1) { float4 nR, nU, nF, oR, oU, oF, shift; };\n"
        "float4 psKept(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  float2 n = uv * float2(2, -2) + float2(-1, 1);\n"
        "  float3 d = nF.xyz + nR.xyz * n.x + nU.xyz * n.y;\n"
        "  float3 p = d + shift.xyz * max(0, -d.z) * shift.w;\n"
        "  float3 q = float3(dot(p, oR.xyz), dot(p, oU.xyz), max(0.01, dot(p, oF.xyz)));\n"
        // Over the world (nF.w < 1) it ends where it has nothing more; alone its last pixels go on.
        "  float2 s = q.xy / q.z * float2(0.5, -0.5) + 0.5, e = saturate(min(s, 1 - s) * 25 + 0.5);\n"
        "  float a = nF.w * (nF.w < 1 ? e.x * e.y : 1);\n"
        "  return float4(T.SampleLevel(S, s, 0).rgb * a, a); }\n"
        "float4 psFlat(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target { return float4(uvScale, uvMax); }\n"
        "float4 psWords(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target { return T.SampleLevel(S, uv, 0) * uvScale.x; }\n"
        // Lightning: brighter around one place, little further off. K = how much, width over height, the place.
        "float4 psGlow(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  float2 d = (uv - uvMax) * float2(uvScale.y, 1); return float4((uvScale.x * (0.15 + 0.85 * exp(-3.5 * dot(d, d)))).xxx, 0); }\n"
        // Rain over the whole picture: three depths of falling streaks. K = how much, seconds, width over height, how light it is.
        "float4 psRain(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
        "  float a = 0;\n"
        "  [unroll] for (int i = 0; i < 3; ++i) {\n"
        "    float s = 1 + i * 0.8, x = (uv.x * uvMax.x + uv.y * (0.10 + 0.03 * i)) * 70 * s, c = floor(x), h = hash(float2(c, i * 7.0));\n"
        "    float y = uv.y * (1.6 + i * 0.7) - uvScale.y * (3.6 + h) + h * 19, r = floor(y), g = hash(float2(c + 3.1, r + i));\n"
        "    float along = frac(y), across = abs(frac(x) - 0.5);\n"
        "    a += (g < 0.35 ? 1 : 0) * smoothstep(0.10, 0, across) * smoothstep(0, 0.25, along) * smoothstep(0.32, 0.27, along) / s; }\n"
        "  a *= uvScale.x; return float4(float3(0.75, 0.82, 0.9) * uvMax.y * a, a * 0.5); }\n";

    using PFN_D3DCompile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR,
                                            UINT, UINT, ID3DBlob**, ID3DBlob**);

    ID3D11PixelShader* s_psKept = nullptr;
    ID3D11PixelShader* s_psRain = nullptr;
    ID3D11PixelShader* s_psGlow = nullptr;
    ID3D11PixelShader* s_psWords = nullptr;
    ID3D11BlendState*  s_brighter = nullptr;   // what is there x (1 + the shader's)
    ID3D11Buffer*      s_keptCb = nullptr;
    bool buildScaler() {
        if (s_scaleTried) { return s_scaleReady; }
        s_scaleTried = true;
        HMODULE dc = LoadLibraryA("d3dcompiler_47.dll");
        auto compile = dc ? (PFN_D3DCompile)GetProcAddress(dc, "D3DCompile") : nullptr;
        if (!compile) { logFail("loading d3dcompiler_47.dll (scaling off: render rect copied 1:1)", E_FAIL); return false; }
        ID3DBlob* code[9] = {};
        const char* entry[9] = { "vs", "ps", "psOver", "psFade", "psFlat", "psKept", "psRain", "psGlow", "psWords" };
        const char* target[9] = { "vs_5_0", "ps_5_0", "ps_5_0", "ps_5_0", "ps_5_0", "ps_5_0", "ps_5_0", "ps_5_0", "ps_5_0" };
        for (int i = 0; i < 9; ++i) {
            ID3DBlob* err = nullptr;
            const HRESULT hr = compile(kScaleHlsl, sizeof(kScaleHlsl) - 1, "d3d11present_scale", nullptr, nullptr,
                                       entry[i], target[i], D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code[i], &err);
            if (FAILED(hr) || !code[i]) {
                LOG::logline("!! [d3d11present] D3DCompile %s failed (0x%08X): %s", entry[i], (unsigned)hr,
                             err ? (const char*)err->GetBufferPointer() : "");
                rel(err); for (ID3DBlob*& c : code) { rel(c); }
                return false;
            }
            rel(err);
        }
        HRESULT hr = s_dev->CreateVertexShader(code[0]->GetBufferPointer(), code[0]->GetBufferSize(), nullptr, &s_vs);
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[1]->GetBufferPointer(), code[1]->GetBufferSize(), nullptr, &s_ps); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[2]->GetBufferPointer(), code[2]->GetBufferSize(), nullptr, &s_psOver); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[3]->GetBufferPointer(), code[3]->GetBufferSize(), nullptr, &s_psFade); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[4]->GetBufferPointer(), code[4]->GetBufferSize(), nullptr, &s_psFlat); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[5]->GetBufferPointer(), code[5]->GetBufferSize(), nullptr, &s_psKept); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[6]->GetBufferPointer(), code[6]->GetBufferSize(), nullptr, &s_psRain); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[7]->GetBufferPointer(), code[7]->GetBufferSize(), nullptr, &s_psGlow); }
        if (SUCCEEDED(hr)) { hr = s_dev->CreatePixelShader(code[8]->GetBufferPointer(), code[8]->GetBufferSize(), nullptr, &s_psWords); }
        for (ID3DBlob*& c : code) { rel(c); }
        D3D11_BLEND_DESC od = {};
        od.RenderTarget[0] = { TRUE, D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD,
                               D3D11_BLEND_ONE, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_OP_ADD, D3D11_COLOR_WRITE_ENABLE_ALL };
        if (SUCCEEDED(hr)) { hr = s_dev->CreateBlendState(&od, &s_over); }
        od.RenderTarget[0].SrcBlend = D3D11_BLEND_DEST_COLOR; od.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
        if (SUCCEEDED(hr)) { hr = s_dev->CreateBlendState(&od, &s_brighter); }
        if (FAILED(hr)) { logFail("CreateVertexShader / CreatePixelShader (scaling)", hr); return false; }
        D3D11_SAMPLER_DESC sd = {};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        hr = s_dev->CreateSamplerState(&sd, &s_linear);
        if (FAILED(hr)) { logFail("CreateSamplerState (scaling)", hr); return false; }
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = 32; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        hr = s_dev->CreateBuffer(&bd, nullptr, &s_cb);
        if (FAILED(hr)) { logFail("CreateBuffer (scaling constants)", hr); return false; }
        bd.ByteWidth = 112;
        hr = s_dev->CreateBuffer(&bd, nullptr, &s_keptCb);
        if (FAILED(hr)) { logFail("CreateBuffer (the kept picture's constants)", hr); return false; }
        s_scaleReady = true;
        LOG::logline(">> [d3d11present] scaler ready (fullscreen triangle, bilinear clamp)");
        return true;
    }

    // The slot's render rect stretched over the whole back buffer. False = not possible (caller copies 1:1).
    // `over`: that texture instead of a slot, blended over what is there. `fade`: `over` is a loading picture on its way out, this far.
    bool drawScaled(ID3D11Texture2D* bb, std::uint32_t slot, ID3D11ShaderResourceView* over = nullptr, const float* fade = nullptr) {
        if (!buildScaler() || !s_slotW || !s_slotH) { return false; }
        if ((!over || fade) && !s_slotSrv[slot]) {
            const HRESULT hr = s_dev->CreateShaderResourceView(s_rt[slot], nullptr, &s_slotSrv[slot]);
            if (FAILED(hr) || !s_slotSrv[slot]) { logFail("CreateShaderResourceView (host slot)", hr); s_scaleReady = false; return false; }
        }
        if (!s_bbRtv) {
            const HRESULT hr = s_dev->CreateRenderTargetView(bb, nullptr, &s_bbRtv);
            if (FAILED(hr) || !s_bbRtv) { logFail("CreateRenderTargetView (back buffer)", hr); s_scaleReady = false; return false; }
        }
        const float rw = (float)s_rw, rh = (float)s_rh, tw = (float)s_slotW, th = (float)s_slotH;
        const float c[8] = { rw / tw, rh / th, (rw - 0.5f) / tw, (rh - 0.5f) / th, 0.5f / tw, 0.5f / th, fade ? *fade : 0.f, (float)s_bbH / 1080.f };
        s_ctx->UpdateSubresource(s_cb, 0, nullptr, c, 0, 0);
        const D3D11_VIEWPORT vp = { 0.f, 0.f, (float)s_bbW, (float)s_bbH, 0.f, 1.f };
        s_ctx->IASetInputLayout(nullptr);
        s_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        s_ctx->VSSetShader(s_vs, nullptr, 0);
        s_ctx->PSSetShader(fade ? s_psFade : over ? s_psOver : s_ps, nullptr, 0);
        s_ctx->OMSetBlendState(over ? s_over : nullptr, nullptr, 0xFFFFFFFFu);
        s_ctx->PSSetConstantBuffers(0, 1, &s_cb);
        s_ctx->PSSetSamplers(0, 1, &s_linear);
        ID3D11ShaderResourceView* const read[2] = { over ? over : s_slotSrv[slot], fade ? s_slotSrv[slot] : nullptr };
        s_ctx->PSSetShaderResources(0, 2, read);
        s_ctx->RSSetViewports(1, &vp);
        s_ctx->OMSetRenderTargets(1, &s_bbRtv, nullptr);
        s_ctx->Draw(3, 0);
        s_ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
        ID3D11ShaderResourceView* const none[2] = {};
        s_ctx->PSSetShaderResources(0, 2, none);
        return true;
    }

    bool openHost() {
        if (s_hostOpen) { return true; }
        if (s_hostFailed || !s_rtHandle[0] || !s_rtHandle[1] || !s_fenceHandle) { return false; }
        for (int i = 0; i < 2; ++i) {
            const HRESULT hr = s_dev->OpenSharedResource1(s_rtHandle[i], __uuidof(ID3D11Texture2D), (void**)&s_rt[i]);
            if (FAILED(hr) || !s_rt[i]) { logFail("OpenSharedResource1 (host slot)", hr); s_hostFailed = true; return false; }
        }
        const HRESULT hr = s_dev->OpenSharedFence(s_fenceHandle, __uuidof(ID3D11Fence), (void**)&s_hostFence);
        if (FAILED(hr) || !s_hostFence) { logFail("OpenSharedFence (host frame fence)", hr); s_hostFailed = true; return false; }
        D3D11_TEXTURE2D_DESC td = {};
        s_rt[0]->GetDesc(&td);
        s_slotW = td.Width; s_slotH = td.Height;
        LOG::logline(">> [d3d11present] host slots open: %ux%u fmt %u, render %ux%u", td.Width, td.Height, (unsigned)td.Format, s_rw, s_rh);
        s_hostOpen = true;
        return true;
    }

    // ─── The frame graph (d3d11present.h) ───
    constexpr int kBars = 400;      // presents kept
    struct Bar { float ms = 0.f; Kind kind = Kind::World; float mw = 0.f; };   // mw: MW's main-thread work since its previous own frame, without the limiter's wait (0 = not MW's)
    Bar           s_bars[kBars];
    int           s_barAt = 0, s_barN = 0;
    LARGE_INTEGER s_lastPresentQpc = {}, s_lastMwQpc = {};
    Kind          s_nextKind = Kind::World;

    void noteBar() {
        static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        if (s_lastPresentQpc.QuadPart) {
            auto since = [&](const LARGE_INTEGER& t) { return t.QuadPart ? (float)(1000.0 * (double)(now.QuadPart - t.QuadPart) / (double)freq.QuadPart) : 0.f; };
            const bool mw = s_nextKind != Kind::KeepAlive;
            s_bars[s_barAt] = { since(s_lastPresentQpc), s_nextKind, mw ? std::max(0.f, since(s_lastMwQpc) - (float)framePaceTakeWaited()) : 0.f };
            if (mw) { s_lastMwQpc = now; }
            // The pictures' evenness over 300 of them, for the log.
            static float s_ms[300]; static int s_n = 0; static float s_mwMax = 0.f;
            s_ms[s_n++] = s_bars[s_barAt].ms;
            s_mwMax = std::max(s_mwMax, s_bars[s_barAt].mw);
            if (s_n == 300) {
                std::sort(s_ms, s_ms + 300);
                LOG::logline(">> [pictures] 300: p1 %.1f p10 %.1f p50 %.1f p90 %.1f p99 %.1f | MAX MW work %.1f FORGE %.1f ms",
                             s_ms[3], s_ms[30], s_ms[150], s_ms[270], s_ms[297], s_mwMax, s_ms[299]);
                s_n = 0; s_mwMax = 0.f;
            }
            // The pictures around a stop: four before its first keep-alive one (K) to four after its last.
            static int s_stop = 0, s_after = 0;
            if (!mw) { ++s_stop; s_after = 0; }
            else if (s_stop && ++s_after == 4) {
                char line[256]; int at = 0;
                for (int i = std::min({ s_stop + 7, s_barN, 24 }); i >= 0; --i) {
                    const Bar& b = s_bars[(s_barAt - i + kBars) % kBars];
                    at += std::snprintf(line + at, sizeof(line) - at, " %s%.1f", b.kind == Kind::KeepAlive ? "K" : "", b.ms);
                }
                LOG::logline(">> [pictures] around a stop:%s ms", line);
                s_stop = 0;
            }
            s_barAt = (s_barAt + 1) % kBars;
            s_barN = std::min(s_barN + 1, kBars);
        }
        s_lastPresentQpc = now;
        s_nextKind = Kind::World;
    }

    // One rectangle of the back buffer darkened: black at this alpha over what is there.
    void drawShade(int x, int y, int w, int h, float alpha) {
        if (!buildScaler()) { return; }   // no shaders: the graph goes without its shade
        const float c[8] = { 0.f, 0.f, 0.f, alpha };
        s_ctx->UpdateSubresource(s_cb, 0, nullptr, c, 0, 0);
        const D3D11_VIEWPORT vp = { (float)x, (float)y, (float)w, (float)h, 0.f, 1.f };
        s_ctx->IASetInputLayout(nullptr);
        s_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        s_ctx->VSSetShader(s_vs, nullptr, 0);
        s_ctx->PSSetShader(s_psFlat, nullptr, 0);
        s_ctx->PSSetConstantBuffers(0, 1, &s_cb);
        s_ctx->OMSetBlendState(s_over, nullptr, 0xFFFFFFFFu);
        s_ctx->RSSetViewports(1, &vp);
        s_ctx->OMSetRenderTargets(1, &s_bbRtv, nullptr);
        s_ctx->Draw(3, 0);
        s_ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    }

    // A light shade, then solid rectangles through ClearView.
    void drawFrameGraph() {
        if (!frameGraph() || s_barN < 2) { return; }
        if (!s_bbRtv) {
            ID3D11Texture2D* bb = nullptr;
            if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return; }
            const HRESULT hr = s_dev->CreateRenderTargetView(bb, nullptr, &s_bbRtv);
            bb->Release();
            if (FAILED(hr) || !s_bbRtv) { logFail("CreateRenderTargetView (frame graph)", hr); frameGraph() = false; return; }
        }
        const int u = std::max(1, (int)(s_bbH / 720u));   // one graph pixel
        const int barW = u, H = 90 * u, x0 = 12 * u, y0 = 12 * u, W = kBars * barW;
        const float pxPerMs = (float)H / 50.f;            // full height = 50 ms; a taller bar is cut there
        const int textH = 5 * 2 * u, base = y0 + H;
        static std::vector<D3D11_RECT> r[6];              // (unused), World, KeepAlive, Other, slow, lines + text
        for (auto& v : r) { v.clear(); }
        auto add = [&](int k, int x, int y, int w, int h) { r[k].push_back(D3D11_RECT{ x, y, x + w, y + h }); };

        float sorted[kBars], worst = 0.f, worstMw = 0.f, sum = 0.f;
        for (int i = 0; i < s_barN; ++i) { sorted[i] = s_bars[i].ms; worst = std::max(worst, s_bars[i].ms); worstMw = std::max(worstMw, s_bars[i].mw); }
        std::nth_element(sorted, sorted + s_barN / 2, sorted + s_barN);
        const float median = sorted[s_barN / 2];
        int avgN = 0;                                     // fps over the last half second
        for (int i = 1; i <= s_barN && sum < 500.f; ++i, ++avgN) { sum += s_bars[(s_barAt - i + kBars) % kBars].ms; }

        drawShade(x0 - 4 * u, y0 - 4 * u, W + 8 * u, H + textH + 12 * u, 0.3f);
        for (int i = 1; i <= s_barN; ++i) {
            const Bar& b = s_bars[(s_barAt - i + kBars) % kBars];
            const int h = std::max(1, std::min(H, (int)(b.ms * pxPerMs + 0.5f)));
            add(b.ms > 1.5f * median ? 4 : 1 + (int)b.kind, x0 + W - i * barW, base - h, barW, h);
            // A slow keep-alive / loading picture keeps its own colour as a foot, so both facts show.
            if (b.ms > 1.5f * median && b.kind != Kind::World) { add(1 + (int)b.kind, x0 + W - i * barW, base, barW, 3 * u); }
        }
        for (const float ms : { 16.67f, 33.33f }) { add(5, x0, base - (int)(ms * pxPerMs), W, std::max(1, u / 2)); }

        // 3x5 pixel glyphs, rows top to bottom, bit 2 = left.
        auto glyph = [](char c) -> unsigned {
            static const unsigned d[10] = { 075557, 026227, 071747, 071717, 055711, 074717, 074757, 071122, 075757, 075717 };
            if (c >= '0' && c <= '9') { return d[c - '0']; }
            switch (c) {
                case '.': return 000002; case 'F': return 074744; case 'P': return 075744; case 'S': return 074717;
                case 'M': return 057755; case 'A': return 075755; case 'X': return 055255; case 'W': return 055775;
                case 'K': return 055655; case 'O': return 075557; case 'R': return 075765; case 'G': return 074557; case 'E': return 074647; default: return 0;
            }
        };
        char text[64];
        std::snprintf(text, sizeof(text), "%.0f FPS  %.1f MS  MAX MW WORK %.1f  FORGE %.1f", sum > 0.f ? 1000.f * avgN / sum : 0.f, median, worstMw, worst);
        int tx = x0;
        const int px = 2 * u, ty = base + 5 * u;
        for (const char* c = text; *c; ++c, tx += 4 * px) {
            const unsigned g = glyph(*c);
            for (int row = 0; row < 5; ++row) {
                for (int col = 0; col < 3; ++col) {
                    if (g >> ((4 - row) * 3 + (2 - col)) & 1u) { add(5, tx + col * px, ty + row * px, px, px); }
                }
            }
        }
        static const float kCol[6][4] = { {}, { 0.55f, 0.60f, 0.55f, 1.f }, { 0.25f, 0.60f, 1.f, 1.f },
                                          { 0.95f, 0.80f, 0.25f, 1.f }, { 1.f, 0.20f, 0.15f, 1.f }, { 0.90f, 0.90f, 0.90f, 1.f } };
        for (int k = 0; k < 6; ++k) {
            if (!r[k].empty()) { s_ctx->ClearView(s_bbRtv, kCol[k], r[k].data(), (UINT)r[k].size()); }
        }
    }

    struct Traced { char what = 0; Eye from; float hostMs = 0.f; double at = 0.0; std::uint64_t copy = 0; };
    Traced s_traceNext;
    double traceNow() {
        LARGE_INTEGER t, f;
        QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
        return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
    }
    // A thread waits for the card, picture by picture, and writes.
    struct Trace {
        std::mutex mx;
        std::condition_variable more;
        std::deque<Traced> list;
        void add(const Traced& t) {
            { std::lock_guard<std::mutex> l(mx); list.push_back(t); }
            more.notify_one();
        }
        void run() {
            FILE* f = std::fopen(XES_DIR "pictures.csv", "w");
            HANDLE done = CreateEventA(nullptr, FALSE, FALSE, nullptr);
            if (!f || !done) { return; }
            std::fprintf(f, "presented,done,what,host,x,y,z,fx,fy,fz\n");
            for (;;) {
                Traced t;
                { std::unique_lock<std::mutex> l(mx); more.wait(l, [&] { return !list.empty(); }); t = list.front(); list.pop_front(); }
                if (s_copyFence->GetCompletedValue() < t.copy) { s_copyFence->SetEventOnCompletion(t.copy, done); WaitForSingleObject(done, 1000); }
                std::fprintf(f, "%.2f,%.2f,%c,%.1f,%.1f,%.1f,%.1f,%.5f,%.5f,%.5f\n", t.at, traceNow(), t.what, t.hostMs, t.from.at[0], t.from.at[1], t.from.at[2],
                             t.from.fwd[0], t.from.fwd[1], t.from.fwd[2]);
                std::fflush(f);
            }
        }
    };
    bool tracing() { static const bool on = GetEnvironmentVariableA("MGE_PICTURE_TRACE", nullptr, 0) > 0; return on; }

    bool s_graphDrawn = false;   // already in this back buffer (a saved picture shows it too)
    void present() {
        noteBar();
        if (!s_graphDrawn) { drawFrameGraph(); }
        s_graphDrawn = false;
        if (s_traceNext.what && s_copyFence) {
            static Trace* const trace = [] { Trace* t = new Trace; std::thread([t] { t->run(); }).detach(); return t; }();
            s_ctx->Signal(s_copyFence, s_traceNext.copy = ++s_copyValue);
            s_traceNext.at = traceNow();
            trace->add(s_traceNext);
            s_traceNext.what = 0;
        }
        const HRESULT hr = s_swap->Present(0, s_presentFlags);
        static std::uint32_t s_bad = 0;
        if (FAILED(hr) && s_bad++ < 8) { LOG::logline("!! [d3d11present] Present 0x%08X", (unsigned)hr); }
    }

    void waitCopyValue(std::uint64_t v) {
        if (v == 0 || !s_copyFence || s_copyFence->GetCompletedValue() >= v) { return; }
        s_copyFence->SetEventOnCompletion(v, s_copyEvent);
        WaitForSingleObject(s_copyEvent, 1000);
    }
}

bool& frameGraph() {
    static bool s_on = [] {
        char v[256] = {};
        GetEnvironmentVariableA("DXVK_HUD", v, sizeof(v));
        const bool on = std::strstr(v, "frametimes") || std::strstr(v, "full") || std::strcmp(v, "1") == 0;
        if (on) { LOG::logline(">> [d3d11present] frame graph ON (DXVK_HUD=%s)", v); }
        return on;
    }();
    return s_on;
}

void nextKind(Kind k) { s_nextKind = k; }

bool enabled() {
    if (s_enabled < 0) {
        char v[4] = {};
        const bool on = GetEnvironmentVariableA("MGE_D3D11_PRESENT", v, sizeof(v)) > 0 && v[0] == '1';
        v[0] = 0;
        const bool ui = GetEnvironmentVariableA("MGE_HOST_UI", v, sizeof(v)) > 0 && v[0] == '1';
        s_enabled = (on && ui) ? 1 : 0;
        if (on && !ui) { LOG::logline("!! [d3d11present] MGE_D3D11_PRESENT=1 needs MGE_HOST_UI=1 (the host draws the UI) — off"); }
        if (s_enabled) { LOG::logline(">> [d3d11present] armed: Morrowind's process is the window's only presenter (D3D11)"); }
    }
    return s_enabled == 1;
}

void configureHost(HANDLE rt0, HANDLE rt1, HANDLE hostFence, UINT renderW, UINT renderH) {
    if (rt0 != s_rtHandle[0] || rt1 != s_rtHandle[1] || hostFence != s_fenceHandle) {
        releaseHost();
        s_rtHandle[0] = rt0; s_rtHandle[1] = rt1; s_fenceHandle = hostFence;
        s_hostFailed = false;
    }
    s_rw = renderW; s_rh = renderH;
}

static void saveBmp(ID3D11Texture2D* bb, const char* name) {
    D3D11_TEXTURE2D_DESC td = {};
    bb->GetDesc(&td);
    td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.MiscFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Texture2D* st = nullptr;
    if (FAILED(s_dev->CreateTexture2D(&td, nullptr, &st))) { return; }
    s_ctx->CopyResource(st, bb);
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (SUCCEEDED(s_ctx->Map(st, 0, D3D11_MAP_READ, 0, &m))) {
        const std::size_t n = std::strlen(name);
        if (n > 4 && !_stricmp(name + n - 4, ".png")) {
            LOG::logline(">> [screenshot] %s %s", name, pngSaveBGRA(name, m.pData, td.Width, td.Height, m.RowPitch, RenderProcess::pictureFacts()) ? "saved" : "!! could not be written");
        } else if (FILE* f = std::fopen(name, "wb")) {
            BITMAPFILEHEADER fh = {}; BITMAPINFOHEADER ih = {};
            fh.bfType = 0x4D42; fh.bfOffBits = sizeof fh + sizeof ih; fh.bfSize = fh.bfOffBits + td.Width * td.Height * 4;
            ih.biSize = sizeof ih; ih.biWidth = (LONG)td.Width; ih.biHeight = -(LONG)td.Height; ih.biPlanes = 1; ih.biBitCount = 32;
            std::fwrite(&fh, sizeof fh, 1, f); std::fwrite(&ih, sizeof ih, 1, f);
            for (UINT y = 0; y < td.Height; ++y) { std::fwrite((const char*)m.pData + (size_t)y * m.RowPitch, 4, td.Width, f); }
            std::fclose(f);
        }
        s_ctx->Unmap(st, 0);
    }
    st->Release();
}
static char s_savePath[260] = {};
void saveNextPicture(const char* bmpPath) { std::snprintf(s_savePath, sizeof s_savePath, "%s", bmpPath); }

// Where the newest world picture's time went (the [present-gap] line).
static float s_split[3] = {};   // lock, copy, Present
const float* presentSplit() { return s_split; }
static double splitNow() {
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
    return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
}

static void drawLoadFade(ID3D11Texture2D* bb, std::uint32_t slot);
static float s_grade[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f };   // brightness, rain, seconds, lightning, its place
void grade(float brightness, float rain, float seconds, float flash, float x, float y) {
    Lock l(s_ctxMx);
    const float g[6] = { brightness, rain, seconds, flash, x, y };
    std::memcpy(s_grade, g, sizeof g);
}
static ID3D11ShaderResourceView* s_wordsSrv = nullptr;
static float s_wordsLevel = 0.0f, s_wordsW = 0.0f, s_wordsH = 0.0f;
void words(float level) {
    Lock l(s_ctxMx);
    s_wordsLevel = level;
}
void setWords(const char* utf8) {
    Lock l(s_ctxMx);
    s_wordsLevel = 0.0f;
    rel(s_wordsSrv);
    wchar_t say[128] = {};
    if (!utf8 || !*utf8 || !s_dev || !s_bbH || MultiByteToWideChar(CP_UTF8, 0, utf8, -1, say, 127) < 2) { return; }
    static const int s_font = AddFontResourceExA("Data Files\\Fonts\\mgexes\\loadingScreens\\AshCards.ttf", FR_PRIVATE, nullptr);
    const int letter = std::max(16, (int)s_bbH / 40), pad = letter / 2;
    HDC dc = CreateCompatibleDC(nullptr);
    HFONT font = CreateFontA(-letter, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                             DEFAULT_PITCH, s_font > 0 ? "Ash Cards" : "Georgia");
    HGDIOBJ oldFont = SelectObject(dc, font);
    SIZE z = {};
    GetTextExtentPoint32W(dc, say, (int)wcslen(say), &z);
    const int w = z.cx + 2 * pad, h = z.cy + 2 * pad;
    BITMAPINFO bi = {};
    bi.bmiHeader = { sizeof(BITMAPINFOHEADER), w, -h, 1, 32, BI_RGB };
    std::uint32_t* px = nullptr;
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, (void**)&px, nullptr, 0);
    if (bmp) {
        HGDIOBJ oldBmp = SelectObject(dc, bmp);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(255, 255, 255));
        TextOutW(dc, pad, pad, say, (int)wcslen(say));
        GdiFlush();
        // Paper-coloured, with a soft dark edge: it has to be read over a bright sky and over a film. Colour is already times alpha.
        std::vector<std::uint32_t> out((std::size_t)w * h);
        const int r = std::max(1, letter / 10);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float edge = 0.0f;
                for (int j = -r; j <= r; ++j) {
                    for (int i = -r; i <= r; ++i) {
                        const int u = std::clamp(x + i, 0, w - 1), v = std::clamp(y + j, 0, h - 1);
                        edge += (float)(px[v * w + u] & 255u);
                    }
                }
                edge = std::min(1.0f, 1.6f * edge / (255.0f * (float)((2 * r + 1) * (2 * r + 1)))) * 0.6f;
                const float a = (float)(px[y * w + x] & 255u) / 255.0f * 0.85f;
                const auto c = [&](float of) { return (std::uint32_t)(of * a + 0.5f); };
                out[(std::size_t)y * w + x] = (std::uint32_t)((a + edge * (1.0f - a)) * 255.0f + 0.5f) << 24 | c(226.0f) << 16 | c(212.0f) << 8 | c(184.0f);
            }
        }
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = (UINT)w; td.Height = (UINT)h; td.MipLevels = td.ArraySize = 1; td.Format = kFmt; td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_IMMUTABLE; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA d = { out.data(), (UINT)w * 4u, 0 };
        ID3D11Texture2D* tex = nullptr;
        HRESULT hr = s_dev->CreateTexture2D(&td, &d, &tex);
        if (SUCCEEDED(hr)) { hr = s_dev->CreateShaderResourceView(tex, nullptr, &s_wordsSrv); }
        if (FAILED(hr)) { logFail("the words' texture", hr); }
        rel(tex);
        s_wordsW = (float)w; s_wordsH = (float)h;
        SelectObject(dc, oldBmp);
        DeleteObject(bmp);
    }
    SelectObject(dc, oldFont);
    DeleteObject(font);
    DeleteDC(dc);
}
static void drawWords(ID3D11Texture2D* bb) {
    if (s_wordsLevel <= 0.0f || !s_wordsSrv || !buildScaler()) { return; }
    if (!s_bbRtv && (FAILED(s_dev->CreateRenderTargetView(bb, nullptr, &s_bbRtv)) || !s_bbRtv)) { return; }
    const float edge = (float)s_bbH / 40.0f;
    const D3D11_VIEWPORT vp = { std::floor((float)s_bbW - s_wordsW - edge), std::floor((float)s_bbH - s_wordsH - edge), s_wordsW, s_wordsH, 0.f, 1.f };
    const float k[8] = { std::min(1.0f, s_wordsLevel) };
    s_ctx->UpdateSubresource(s_cb, 0, nullptr, k, 0, 0);
    s_ctx->IASetInputLayout(nullptr);
    s_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    s_ctx->VSSetShader(s_vs, nullptr, 0);
    s_ctx->PSSetShader(s_psWords, nullptr, 0);
    s_ctx->PSSetConstantBuffers(0, 1, &s_cb);
    s_ctx->PSSetShaderResources(0, 1, &s_wordsSrv);
    s_ctx->PSSetSamplers(0, 1, &s_linear);
    s_ctx->RSSetViewports(1, &vp);
    s_ctx->OMSetRenderTargets(1, &s_bbRtv, nullptr);
    s_ctx->OMSetBlendState(s_over, nullptr, 0xFFFFFFFFu);
    s_ctx->Draw(3, 0);
    s_ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    ID3D11ShaderResourceView* none = nullptr;
    s_ctx->PSSetShaderResources(0, 1, &none);
    ID3D11RenderTargetView* noRt = nullptr;
    s_ctx->OMSetRenderTargets(1, &noRt, nullptr);
}
static void drawGrade(ID3D11Texture2D* bb) {
    if ((s_grade[0] == 1.0f && s_grade[1] <= 0.0f && s_grade[3] <= 0.0f) || !buildScaler()) { return; }
    if (!s_bbRtv && (FAILED(s_dev->CreateRenderTargetView(bb, nullptr, &s_bbRtv)) || !s_bbRtv)) { return; }
    const D3D11_VIEWPORT vp = { 0.f, 0.f, (float)s_bbW, (float)s_bbH, 0.f, 1.f };
    s_ctx->IASetInputLayout(nullptr);
    s_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    s_ctx->VSSetShader(s_vs, nullptr, 0);
    s_ctx->PSSetConstantBuffers(0, 1, &s_cb);
    s_ctx->RSSetViewports(1, &vp);
    s_ctx->OMSetRenderTargets(1, &s_bbRtv, nullptr);
    const auto layer = [](ID3D11PixelShader* ps, ID3D11BlendState* how, float a, float b, float c, float d) {
        const float k[8] = { a, b, c, d };
        s_ctx->UpdateSubresource(s_cb, 0, nullptr, k, 0, 0);
        s_ctx->PSSetShader(ps, nullptr, 0);
        s_ctx->OMSetBlendState(how, nullptr, 0xFFFFFFFFu);
        s_ctx->Draw(3, 0);
    };
    if (s_grade[3] > 0.0f) { layer(s_psGlow, s_brighter, std::min(1.0f, s_grade[3]), (float)s_bbW / (float)std::max(1u, s_bbH), s_grade[4], s_grade[5]); }   // (twice as bright at most)
    if (s_grade[1] > 0.0f) { layer(s_psRain, s_over, s_grade[1], s_grade[2], (float)s_bbW / (float)std::max(1u, s_bbH), 0.30f + 0.20f * s_grade[3]); }
    if (s_grade[0] < 1.0f) { layer(s_psFlat, s_over, 0.0f, 0.0f, 0.0f, 1.0f - s_grade[0]); }
    s_ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}
static bool s_keepNext = false, s_keepOnly = false;
static bool fadeCopy(ID3D11Texture2D* from);

bool presentHostFrame(HWND window, UINT backW, UINT backH, std::uint64_t hostFenceValue, std::uint32_t slot) {
    const double t0 = splitNow();
    Lock l(s_ctxMx);
    const double t1 = splitNow();
    if (!window) { window = s_hwnd; }   // a UI-only frame before the first world kick: the window the own frames used
    if (!ensureSwapchain(window, backW, backH) || !openHost()) { return false; }
    ID3D11Texture2D* src = s_rt[slot & 1u];
    if (hostFenceValue) { s_ctx->Wait(s_hostFence, hostFenceValue); }   // GPU-side: the CPU never blocks here
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return false; }
    const bool scale = s_rw != s_bbW || s_rh != s_bbH;
    const bool scaled = scale && drawScaled(bb, slot & 1u);
    if (!scaled) {
        D3D11_BOX box = { 0, 0, 0, std::min(s_rw, s_bbW), std::min(s_rh, s_bbH), 1 };
        s_ctx->CopySubresourceRegion(bb, 0, 0, 0, 0, src, 0, &box);
    }
    drawLoadFade(bb, slot & 1u);
    drawGrade(bb);
    drawWords(bb);
    if (s_keepNext) {
        s_keepNext = false;
        fadeCopy(bb);
        if (s_keepOnly) {
            s_keepOnly = false;
            bb->Release();
            ++s_copyValue;
            s_ctx->Signal(s_copyFence, s_copyValue);
            s_ctx->Flush();
            s_rec[1] = s_rec[0];
            s_rec[0] = { hostFenceValue, s_copyValue };
            return true;
        }
    }
    if (s_savePath[0]) { drawFrameGraph(); s_graphDrawn = true; saveBmp(bb, s_savePath); s_savePath[0] = 0; }
    bb->Release();
    if (s_rw != s_loggedRw || s_rh != s_loggedRh || s_bbW != s_loggedBw || s_bbH != s_loggedBh) {
        s_loggedRw = s_rw; s_loggedRh = s_rh; s_loggedBw = s_bbW; s_loggedBh = s_bbH;
        LOG::logline(">> [d3d11present] render %ux%u -> back buffer %ux%u: %s", s_rw, s_rh, s_bbW, s_bbH,
                     scaled ? "scaled draw (bilinear)" : scale ? "copied 1:1 (scaler unavailable: cropped)" : "copy 1:1");
    }
    ++s_copyValue;
    s_ctx->Signal(s_copyFence, s_copyValue);
    s_rec[1] = s_rec[0];
    s_rec[0] = { hostFenceValue, s_copyValue };
    const double t2 = splitNow();
    present();
    s_split[0] = (float)(t1 - t0); s_split[1] = (float)(t2 - t1); s_split[2] = (float)(splitNow() - t2);
    return true;
}

bool presentPixels(HWND window, const void* bgrx, UINT pitch, UINT w, UINT h) {
    Lock l(s_ctxMx);
    if (!bgrx || !ensureSwapchain(window, w, h)) { return false; }
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return false; }
    s_ctx->UpdateSubresource(bb, 0, nullptr, bgrx, pitch, 0);
    bb->Release();
    present();
    static std::uint32_t s_n = 0;
    if (s_n++ % 300 == 0) { LOG::logline(">> [d3d11present] Morrowind's own frame #%u (no host frame): %ux%u", s_n, w, h); }
    return true;
}

void waitSlotReuse(std::uint64_t f1) {
    if (!s_copyFence) { return; }
    std::unique_lock<std::recursive_mutex> l(s_ctxMx);
    const CopyRec r = (f1 != 0 && s_rec[0].hostFence == f1) ? s_rec[1] : s_rec[0];
    if (r.value == 0 || s_copyFence->GetCompletedValue() >= r.value) { return; }
    // How the window is shown: a change of it, or of the window in front, is the suspect for the ~82 ms holds here (3 caught 12-23).
    static int s_mode = -2;
    static HWND s_front = nullptr;
    const auto mode = [] {
        IDXGISwapChainMedia* m = nullptr;
        DXGI_FRAME_STATISTICS_MEDIA st = {};
        int v = -1;
        if (s_swap && SUCCEEDED(s_swap->QueryInterface(__uuidof(IDXGISwapChainMedia), (void**)&m)) && m) {
            if (SUCCEEDED(m->GetFrameStatisticsMedia(&st))) { v = (int)st.CompositionMode; }
            m->Release();
        }
        return v;
    };
    const double t0 = splitNow();
    const bool drawn0 = s_hostFence && s_hostFence->GetCompletedValue() >= r.hostFence;
    double drawn = drawn0 ? 0.0 : -1.0;
    static thread_local const HANDLE done = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    s_copyFence->SetEventOnCompletion(r.value, done);
    for (int i = 0; i < 250; ++i) {
        l.unlock();   // (the fly-by's pictures go to the window meanwhile)
        const DWORD got = WaitForSingleObject(done, 4);
        l.lock();
        if (got != WAIT_TIMEOUT || !s_copyFence || s_copyFence->GetCompletedValue() >= r.value) { break; }
        if (drawn < 0.0 && s_hostFence && s_hostFence->GetCompletedValue() >= r.hostFence) { drawn = splitNow() - t0; }
    }
    const double ms = splitNow() - t0;
    if (ms > 30.0) {
        const int now = mode();
        const HWND front = GetForegroundWindow();
        LOG::logline("!! [slot-wait] %.1f ms for the window's copy of an earlier picture; that picture was drawn %s%.1f ms into the wait"
                     " | shown as %d, at the last such wait %d (0 composed, 1 overlay, 2 none, -1 unknown) | window in front: %s%s",
                     ms, drawn0 ? "before it, " : drawn < 0.0 ? "only at its end, " : "", std::max(0.0, drawn), now, s_mode,
                     front == s_hwnd ? "ours" : "another", front != s_front ? " (changed since)" : "");
        s_mode = now; s_front = front;
    }
}

namespace {
    ID3D11Texture2D* s_loadTex[5] = {};
    unsigned         s_loadSerial = 0;
    ID3D11Texture2D* s_loadUi = nullptr;           // Morrowind's interface, a copy of slot 0
    ID3D11ShaderResourceView* s_loadUiSrv = nullptr;
    bool             s_loadUiOn = false;
    std::uint64_t    s_loadCopy[5] = {};   // the copy fence's value for each one's newest copy
    int              s_loadLast = -1;               // the one on screen
    ID3D11Texture2D* s_fadeTex = nullptr;           // ours: the last one, while the world comes through it
    ID3D11ShaderResourceView* s_fadeSrv = nullptr;
    double           s_fadeAt = -1.0, s_fadeThen = 0.0;   // ms into the fade; < 0 = none
    double           s_loadFadeMs = 1200.0;         // worldfade in mgexes\\loadscreens\\pen.txt
}

static bool fadeCopy(ID3D11Texture2D* from) {
    D3D11_TEXTURE2D_DESC td = {}, have = {};
    from->GetDesc(&td);
    if (s_fadeTex) { s_fadeTex->GetDesc(&have); }
    if (have.Width != td.Width || have.Height != td.Height) {
        rel(s_fadeSrv); rel(s_fadeTex);
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE; td.MiscFlags = 0; td.Usage = D3D11_USAGE_DEFAULT; td.CPUAccessFlags = 0;
        HRESULT hr = s_dev->CreateTexture2D(&td, nullptr, &s_fadeTex);
        if (SUCCEEDED(hr)) { hr = s_dev->CreateShaderResourceView(s_fadeTex, nullptr, &s_fadeSrv); }
        if (FAILED(hr)) { logFail("the texture of the last loading picture", hr); rel(s_fadeTex); return false; }
    }
    s_ctx->CopyResource(s_fadeTex, from);
    return true;
}
static bool s_keptFade = false;   // the fade is the fly-by's, not a loading picture's
static void fadeStart() {
    s_loadFadeMs = 1200.0;
    if (FILE* f = std::fopen(XES_DIR "loadscreens\\pen.txt", "r")) {
        char key[32];
        float v;
        while (std::fscanf(f, "%31s %f", key, &v) == 2) { if (!std::strcmp(key, "worldfade")) { s_loadFadeMs = 1000.0 * std::clamp(v, 0.05f, 10.0f); } }
        std::fclose(f);
    }
    s_fadeAt = 0.0;
    s_fadeThen = splitNow();
    s_keptFade = false;
}
void fadeLoadPicture() {
    Lock l(s_ctxMx);
    s_fadeAt = -1.0;
    if (s_loadLast < 0 || !s_loadTex[s_loadLast] || !fadeCopy(s_loadTex[s_loadLast])) { return; }
    s_ctx->Signal(s_copyFence, s_loadCopy[s_loadLast] = ++s_copyValue);
    fadeStart();
}
static Eye s_keptFrom = {}, s_keptNow = {};
static float s_keptGround = 0.0f;
void keepNextPicture(const Eye& from, float groundZ, bool only) {
    Lock l(s_ctxMx);
    s_fadeAt = -1.0;
    s_keepNext = true; s_keepOnly = only;
    s_keptFrom = s_keptNow = from; s_keptGround = groundZ;
}
void keptEye(const Eye& now) { Lock l(s_ctxMx); s_keptNow = now; }
static ID3D11Texture2D* s_storedTex[kStored] = {};
static ID3D11ShaderResourceView* s_storedSrv[kStored] = {};
static void swapStored(int k) { std::swap(s_fadeTex, s_storedTex[k]); std::swap(s_fadeSrv, s_storedSrv[k]); }
bool storePicture(int k, HWND window, UINT backW, UINT backH, std::uint64_t fence, std::uint32_t slot) {
    Lock l(s_ctxMx);
    s_fadeAt = -1.0;
    swapStored(k);
    s_keepNext = s_keepOnly = true;
    const bool ok = presentHostFrame(window, backW, backH, fence, slot);
    s_keepNext = s_keepOnly = false;
    swapStored(k);
    return ok && s_storedTex[k];
}
bool presentStored(int k, HWND window, UINT backW, UINT backH, const Eye& from, float groundZ) {
    Lock l(s_ctxMx);
    if (!window) { window = s_hwnd; }
    if (!s_storedTex[k] || !ensureSwapchain(window, backW, backH)) { return false; }
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return false; }
    s_ctx->CopyResource(bb, s_storedTex[k]);
    swapStored(k);   // (what is on the screen is always s_fadeTex)
    s_keptFrom = s_keptNow = from; s_keptGround = groundZ;
    if (s_savePath[0]) { saveBmp(bb, s_savePath); s_savePath[0] = 0; }
    bb->Release();
    s_nextKind = Kind::Other;
    present();
    return true;
}
bool pictureDone(std::uint64_t v) { Lock l(s_ctxMx); return !openHost() || s_hostFence->GetCompletedValue() >= v; }
void tracePicture(char what, const Eye& from, float hostMs) { if (tracing()) { Lock l(s_ctxMx); s_traceNext.what = what; s_traceNext.from = from; s_traceNext.hostMs = hostMs; } }
void fadeKeptPicture(double seconds) {
    Lock l(s_ctxMx);
    if (s_fadeTex && s_fadeSrv && !s_keepNext) { fadeStart(); s_loadFadeMs = 1000.0 * std::clamp(seconds, 0.05, 10.0); s_keptFade = true; }
    s_keepNext = s_keepOnly = false;
}
static bool drawKept(ID3D11Texture2D* bb, float alpha) {
    if (!s_fadeSrv || !buildScaler()) { return false; }
    if (!s_bbRtv && (FAILED(s_dev->CreateRenderTargetView(bb, nullptr, &s_bbRtv)) || !s_bbRtv)) { return false; }
    const Eye &n = s_keptNow, &o = s_keptFrom;
    const float over = n.at[2] - s_keptGround;
    float c[7][4] = {};
    for (int i = 0; i < 3; ++i) {
        c[0][i] = n.right[i] / n.scaleX; c[1][i] = n.up[i] / n.scaleY; c[2][i] = n.fwd[i];
        c[3][i] = o.right[i] * o.scaleX; c[4][i] = o.up[i] * o.scaleY; c[5][i] = o.fwd[i];
        c[6][i] = n.at[i] - o.at[i];
    }
    c[2][3] = alpha;
    c[6][3] = over > 50.0f ? 1.0f / over : 0.0f;
    s_ctx->UpdateSubresource(s_keptCb, 0, nullptr, c, 0, 0);
    const D3D11_VIEWPORT vp = { 0.f, 0.f, (float)s_bbW, (float)s_bbH, 0.f, 1.f };
    s_ctx->IASetInputLayout(nullptr);
    s_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    s_ctx->VSSetShader(s_vs, nullptr, 0);
    s_ctx->PSSetShader(s_psKept, nullptr, 0);
    s_ctx->OMSetBlendState(s_over, nullptr, 0xFFFFFFFFu);
    s_ctx->PSSetConstantBuffers(1, 1, &s_keptCb);
    s_ctx->PSSetSamplers(0, 1, &s_linear);
    s_ctx->PSSetShaderResources(0, 1, &s_fadeSrv);
    s_ctx->RSSetViewports(1, &vp);
    s_ctx->OMSetRenderTargets(1, &s_bbRtv, nullptr);
    s_ctx->Draw(3, 0);
    s_ctx->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    ID3D11ShaderResourceView* const none = nullptr;
    s_ctx->PSSetShaderResources(0, 1, &none);
    return true;
}
bool presentKept(HWND window, UINT backW, UINT backH, const Eye& now) {
    Lock l(s_ctxMx);
    if (!window) { window = s_hwnd; }
    if (!ensureSwapchain(window, backW, backH)) { return false; }
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return false; }
    s_keptNow = now;
    const bool ok = drawKept(bb, 1.0f);
    if (ok && s_savePath[0]) { saveBmp(bb, s_savePath); s_savePath[0] = 0; }
    bb->Release();
    if (ok) { s_nextKind = Kind::Other; present(); }
    return ok;
}

// MGE_LOADSCREEN_DUMP=<n>: every nth loading picture as mgexes\\loadscreens\\shot<k>.bmp, 24 at most (tests: works minimized or covered).
// MGE_LOADSCREEN_DUMP_FROM=<k>: only from the kth on (sixty a second; the first change while the player is away is near 750).
static void dumpLoadPicture(ID3D11Texture2D* bb) {
    static const int every = [] { char v[8] = {}; return GetEnvironmentVariableA("MGE_LOADSCREEN_DUMP", v, sizeof v) ? std::atoi(v) : 0; }();
    static const int from = [] { char v[8] = {}; return GetEnvironmentVariableA("MGE_LOADSCREEN_DUMP_FROM", v, sizeof v) ? std::atoi(v) : 0; }();
    static int s_n = 0, s_shot = 0;
    if (every <= 0 || s_n++ < from || s_n % every || s_shot >= 24) { return; }
    char name[64];
    std::snprintf(name, sizeof name, XES_DIR "loadscreens\\shot%02d.bmp", s_shot++);
    saveBmp(bb, name);
}

// Over a world picture. A slow one (the first after a load are) does not eat the fade: it goes on by 50 ms at most.
static void drawLoadFade(ID3D11Texture2D* bb, std::uint32_t slot) {
    if (s_fadeAt < 0.0 || !s_fadeSrv) { return; }
    const double now = splitNow();
    s_fadeAt += std::min(50.0, now - s_fadeThen);
    s_fadeThen = now;
    const float x = (float)std::min(1.0, s_fadeAt / s_loadFadeMs), front = -0.32f + 1.32f * x;
    if (x >= 1.0f || !(s_keptFade ? drawKept(bb, 1.0f - x * x * (3.0f - 2.0f * x)) : drawScaled(bb, slot, s_fadeSrv, &front))) {
        s_fadeAt = -1.0;
        s_keptFade = false;
        rel(s_fadeSrv); rel(s_fadeTex);
        LOG::logline(">> [loadscreen] faded into the world");
        return;
    }
    static const bool dump = GetEnvironmentVariableA("MGE_LOADSCREEN_DUMP", nullptr, 0) > 0;
    static int s_shot = 0;
    static double s_next = 0.0;
    if (s_fadeAt < 60.0) { s_next = 0.0; }
    if (dump && s_shot < 24 && s_fadeAt >= s_next) {
        s_next = s_fadeAt + 100.0;
        char name[64];
        std::snprintf(name, sizeof name, XES_DIR "loadscreens\\fade%02d.bmp", s_shot++);
        saveBmp(bb, name);
    }
}

bool presentLoadPicture(HWND window, UINT backW, UINT backH, const HANDLE tex[5], unsigned serial, unsigned slot) {
    Lock l(s_ctxMx);
    s_fadeAt = -1.0;
    if (!window) { window = s_hwnd; }
    if (!ensureSwapchain(window, backW, backH)) { return false; }
    if (serial != s_loadSerial) {
        for (int i = 0; i < 5; ++i) {
            rel(s_loadTex[i]);
            const HRESULT hr = s_dev->OpenSharedResource1(tex[i], __uuidof(ID3D11Texture2D), (void**)&s_loadTex[i]);
            if (FAILED(hr) || !s_loadTex[i]) { logFail("OpenSharedResource1 (loading picture)", hr); return false; }
        }
        for (int i = 0; i < 5; ++i) { CloseHandle(tex[i]); }
        s_loadSerial = serial;
    }
    ID3D11Texture2D* bb = nullptr;
    if (FAILED(s_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&bb)) || !bb) { return false; }
    s_loadLast = (int)slot;
    s_ctx->CopyResource(bb, s_loadTex[slot]);   // same size and format; the host's GPU work on it is done
    if (s_loadUiOn) { drawScaled(bb, 0, s_loadUiSrv); }
    dumpLoadPicture(bb);
    bb->Release();
    s_ctx->Signal(s_copyFence, s_loadCopy[slot] = ++s_copyValue);
    nextKind(Kind::Other);
    present();
    return true;
}

void setLoadOverlay(bool on) {
    Lock l(s_ctxMx);
    s_loadUiOn = false;
    if (!on || !openHost()) { return; }
    D3D11_TEXTURE2D_DESC td = {}, have = {};
    s_rt[0]->GetDesc(&td);
    if (s_loadUi) { s_loadUi->GetDesc(&have); }
    if (have.Width != td.Width || have.Height != td.Height) {
        rel(s_loadUiSrv); rel(s_loadUi);
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE; td.MiscFlags = 0; td.Usage = D3D11_USAGE_DEFAULT; td.CPUAccessFlags = 0;
        HRESULT hr = s_dev->CreateTexture2D(&td, nullptr, &s_loadUi);
        if (SUCCEEDED(hr)) { hr = s_dev->CreateShaderResourceView(s_loadUi, nullptr, &s_loadUiSrv); }
        if (FAILED(hr)) { logFail("the loading screen's interface texture", hr); rel(s_loadUi); return; }
    }
    s_ctx->CopyResource(s_loadUi, s_rt[0]);
    s_ctx->Signal(s_copyFence, ++s_copyValue);   // waitAllCopies: the host draws into slot 0 again
    s_loadUiOn = true;
}

void waitLoadPictureCopy(unsigned slot) {
    std::uint64_t v;
    { Lock l(s_ctxMx); v = s_loadCopy[slot]; if (!v || !s_copyFence || s_copyFence->GetCompletedValue() >= v) { return; } s_ctx->Flush(); }
    for (int i = 0; i < 200 && s_copyFence->GetCompletedValue() < v; ++i) { Sleep(1); }   // (the event is main's)
}

void waitAllCopies() {
    if (!s_copyFence) { return; }
    Lock l(s_ctxMx);
    s_ctx->Flush();
    waitCopyValue(s_copyValue);
}

void configureKept(HANDLE kept) {
    if (kept != s_keptHandle) { rel(s_kept); s_keptHandle = kept; }
}

bool readSlot(std::uint32_t slot, std::uint64_t hostFence, UINT w, UINT h, void* dst, UINT dstPitch) {
    Lock l(s_ctxMx);
    const bool kept = slot == 2u;
    if (!s_devReady || slot > 2u || (kept && !s_keptHandle) || !dst || !w || !h || !openHost()) {
        static std::uint32_t s_said = 0;
        if (s_said++ < 4) {
            LOG::logline("!! [d3d11present] slot %u unreadable: device %d, kept handle %p, %ux%u, host slots %d",
                         slot, (int)s_devReady, (void*)s_keptHandle, w, h, (int)s_hostOpen);
        }
        return false;
    }
    if (kept && !s_kept) {
        const HRESULT hr = s_dev->OpenSharedResource1(s_keptHandle, __uuidof(ID3D11Texture2D), (void**)&s_kept);
        if (FAILED(hr) || !s_kept) { logFail("OpenSharedResource1 (kept frame)", hr); return false; }
    }
    if (!s_keptStage || s_keptStageW != w || s_keptStageH != h) {
        rel(s_keptStage);
        D3D11_TEXTURE2D_DESC td = {};
        td.Width = w; td.Height = h; td.MipLevels = 1; td.ArraySize = 1; td.Format = kFmt;
        td.SampleDesc.Count = 1; td.Usage = D3D11_USAGE_STAGING; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        const HRESULT hr = s_dev->CreateTexture2D(&td, nullptr, &s_keptStage);
        if (FAILED(hr) || !s_keptStage) { logFail("CreateTexture2D (kept staging)", hr); return false; }
        s_keptStageW = w; s_keptStageH = h;
    }
    if (hostFence) { s_ctx->Wait(s_hostFence, hostFence); }
    D3D11_BOX box = { 0, 0, 0, w, h, 1 };
    s_ctx->CopySubresourceRegion(s_keptStage, 0, 0, 0, 0, kept ? s_kept : s_rt[slot], 0, &box);
    D3D11_MAPPED_SUBRESOURCE m = {};
    if (FAILED(s_ctx->Map(s_keptStage, 0, D3D11_MAP_READ, 0, &m))) { return false; }   // waits for the copy
    for (UINT y = 0; y < h; ++y) {
        std::memcpy((std::uint8_t*)dst + (size_t)y * dstPitch, (const std::uint8_t*)m.pData + (size_t)y * m.RowPitch, (size_t)w * 4u);
    }
    s_ctx->Unmap(s_keptStage, 0);
    return true;
}

void releaseHost() {
    Lock l(s_ctxMx);
    if (s_ctx) { waitAllCopies(); }
    rel(s_kept);   // the HANDLE stays: configureHost calls this on a slot change; the seam clears it (configureKept)
    rel(s_slotSrv[0]); rel(s_slotSrv[1]);
    rel(s_hostFence); rel(s_rt[0]); rel(s_rt[1]);
    s_slotW = s_slotH = 0;
    s_rtHandle[0] = s_rtHandle[1] = s_fenceHandle = nullptr;
    s_hostOpen = false;
    s_rec[0] = s_rec[1] = CopyRec{};
}

void shutdown() {
    Lock l(s_ctxMx);
    releaseHost();
    for (int i = 0; i < 5; ++i) { rel(s_loadTex[i]); s_loadCopy[i] = 0; }
    s_loadSerial = 0; s_loadLast = -1; s_fadeAt = -1.0;
    for (int k = 0; k < kStored; ++k) { rel(s_storedSrv[k]); rel(s_storedTex[k]); }
    rel(s_fadeSrv); rel(s_fadeTex); rel(s_psFade); rel(s_psKept); rel(s_psRain); rel(s_psGlow); rel(s_psWords); rel(s_wordsSrv); rel(s_brighter); rel(s_keptCb);
    rel(s_keptStage);
    if (s_ctx) { s_ctx->ClearState(); s_ctx->Flush(); }
    rel(s_bbRtv); rel(s_vs); rel(s_ps); rel(s_psOver); rel(s_psFlat); rel(s_over); rel(s_loadUiSrv); rel(s_loadUi); s_loadUiOn = false; rel(s_linear); rel(s_cb);
    s_scaleTried = s_scaleReady = false;
    rel(s_swap); rel(s_copyFence); rel(s_ctx); rel(s_dev); rel(s_factory);
    if (s_copyEvent) { CloseHandle(s_copyEvent); s_copyEvent = nullptr; }
    s_devReady = false;
}
}
