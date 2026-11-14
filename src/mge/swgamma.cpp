#include "swgamma.h"
#include "ffeshader.h"
#include "proxydx/d3d9header.h"
#include "support/log.h"

#include <cstring>

extern float g_displayGamma[4];   // proxydx/d3d8device.cpp: per-channel power, w = on

namespace {
    // UI variants: colour mode x alpha mode, each 0 = texture * diffuse, 1 = texture, 2 = diffuse.
    IDirect3DPixelShader9* s_ui[9] = {};
    IDirect3DPixelShader9* s_full = nullptr;
    IDirect3DPixelShader9* s_prevPS = nullptr;
    IDirect3DTexture9*     s_copy = nullptr;
    UINT                   s_copyW = 0, s_copyH = 0;
    D3DFORMAT              s_copyFmt = D3DFMT_UNKNOWN;
    bool                   s_compiled = false, s_failed = false, s_bound = false;
    bool                   s_loggedUnsupported = false;

    const char* kUiSrc =
        "sampler2D s0 : register(s0);\n"
        "float4 g : register(c0);\n"
        "float4 main(float4 d : COLOR0, float2 t : TEXCOORD0) : COLOR {\n"
        "#if CM != 2 || AM != 2\n"
        "    float4 x = tex2D(s0, t);\n"
        "#else\n"
        "    float4 x = float4(1, 1, 1, 1);\n"
        "#endif\n"
        "#if CM == 0\n"
        "    float3 c = x.rgb * d.rgb;\n"
        "#elif CM == 1\n"
        "    float3 c = x.rgb;\n"
        "#else\n"
        "    float3 c = d.rgb;\n"
        "#endif\n"
        "#if AM == 0\n"
        "    float a = x.a * d.a;\n"
        "#elif AM == 1\n"
        "    float a = x.a;\n"
        "#else\n"
        "    float a = d.a;\n"
        "#endif\n"
        "    return float4(pow(max(c, 0.0), g.rgb), a);\n"
        "}\n";

    const char* kFullSrc =
        "sampler2D s0 : register(s0);\n"
        "float4 g : register(c0);\n"
        "float4 main(float2 t : TEXCOORD0) : COLOR {\n"
        "    float4 x = tex2D(s0, t);\n"
        "    return float4(pow(max(x.rgb, 0.0), g.rgb), x.a);\n"
        "}\n";

    IDirect3DPixelShader9* compile(IDirect3DDevice9* dev, const char* src, const D3DXMACRO* defs) {
        ID3DXBuffer* code = nullptr;
        ID3DXBuffer* errs = nullptr;
        HRESULT hr = D3DXCompileShader(src, (UINT)std::strlen(src), defs, nullptr, "main", "ps_2_0", 0,
                                       &code, &errs, nullptr);
        IDirect3DPixelShader9* ps = nullptr;
        if (SUCCEEDED(hr) && code) {
            hr = dev->CreatePixelShader((const DWORD*)code->GetBufferPointer(), &ps);
        }
        if (!ps) {
            LOG::logline("!! [gamma] pixel shader compile FAILED 0x%08X: %s", hr,
                         errs ? (const char*)errs->GetBufferPointer() : "(no message)");
        }
        if (code) { code->Release(); }
        if (errs) { errs->Release(); }
        return ps;
    }

    bool ensureShaders(IDirect3DDevice9* dev) {
        if (s_compiled) { return !s_failed; }
        s_compiled = true;
        static const char* kDigits[3] = { "0", "1", "2" };
        for (int cm = 0; cm < 3; ++cm) {
            for (int am = 0; am < 3; ++am) {
                const D3DXMACRO defs[] = { { "CM", kDigits[cm] }, { "AM", kDigits[am] }, { nullptr, nullptr } };
                s_ui[cm * 3 + am] = compile(dev, kUiSrc, defs);
                if (!s_ui[cm * 3 + am]) { s_failed = true; }
            }
        }
        s_full = compile(dev, kFullSrc, nullptr);
        if (!s_full) { s_failed = true; }
        if (s_failed) {
            LOG::logline("!! [gamma] software gamma DISABLED (shader compile failed) — the slider will do nothing");
        }
        return !s_failed;
    }

    // Which input an op/arg pair selects: 0 = texture * diffuse, 1 = texture, 2 = diffuse, -1 = not
    // something the shader reproduces. At stage 0, CURRENT is the diffuse colour.
    int argSource(BYTE arg) {
        if (arg == D3DTA_TEXTURE) { return 1; }
        if (arg == D3DTA_DIFFUSE || arg == D3DTA_CURRENT) { return 2; }
        return -1;
    }
    int opMode(BYTE op, BYTE a1, BYTE a2) {
        const int s1 = argSource(a1), s2 = argSource(a2);
        switch (op) {
        case D3DTOP_SELECTARG1: return s1;
        case D3DTOP_SELECTARG2: return s2;
        case D3DTOP_MODULATE:
            if (s1 < 0 || s2 < 0) { return -1; }
            if (s1 != s2) { return 0; }
            return -1;   // texture*texture or diffuse*diffuse: not a UI setup
        default: return -1;
        }
    }
}

namespace SwGamma {
    bool active() { return g_displayGamma[3] > 0.5f; }

    bool uiDrawBegin(IDirect3DDevice9* dev, const FragmentState& frs, IDirect3DBaseTexture9* tex) {
        if (!active() || s_bound) { return false; }
        const FragmentState::Stage& st = frs.stage[0];
        const int cm = opMode(st.colorOp, st.colorArg1, st.colorArg2);
        const int am = opMode(st.alphaOp, st.alphaArg1, st.alphaArg2);
        const bool stage1Off = frs.stage[1].colorOp == D3DTOP_DISABLE;
        const bool needsTex = (cm == 0 || cm == 1 || am == 0 || am == 1);
        if (cm < 0 || am < 0 || !stage1Off || (needsTex && !tex)) {
            if (!s_loggedUnsupported) {
                s_loggedUnsupported = true;
                LOG::logline(">> [gamma] a UI draw kept fixed-function (no gamma): stage0 colour op %u (%u,%u) alpha op %u (%u,%u), "
                             "stage1 op %u, texture %s — logged once",
                             st.colorOp, st.colorArg1, st.colorArg2, st.alphaOp, st.alphaArg1, st.alphaArg2,
                             frs.stage[1].colorOp, tex ? "bound" : "none");
            }
            return false;
        }
        if (!ensureShaders(dev)) { return false; }
        s_prevPS = nullptr;
        dev->GetPixelShader(&s_prevPS);
        dev->SetPixelShader(s_ui[cm * 3 + am]);
        dev->SetPixelShaderConstantF(0, g_displayGamma, 1);
        s_bound = true;
        return true;
    }

    void uiDrawEnd(IDirect3DDevice9* dev) {
        if (!s_bound) { return; }
        dev->SetPixelShader(s_prevPS);
        if (s_prevPS) { s_prevPS->Release(); s_prevPS = nullptr; }
        s_bound = false;
    }

    void presentPass(IDirect3DDevice9* dev) {
        if (!active() || !ensureShaders(dev)) { return; }
        IDirect3DSurface9* bb = nullptr;
        if (FAILED(dev->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) || !bb) { return; }
        D3DSURFACE_DESC bd = {};
        bb->GetDesc(&bd);
        if (!s_copy || s_copyW != bd.Width || s_copyH != bd.Height || s_copyFmt != bd.Format) {
            if (s_copy) { s_copy->Release(); s_copy = nullptr; }
            if (FAILED(dev->CreateTexture(bd.Width, bd.Height, 1, D3DUSAGE_RENDERTARGET, bd.Format,
                                          D3DPOOL_DEFAULT, &s_copy, nullptr)) || !s_copy) {
                static bool logged = false;
                if (!logged) { logged = true; LOG::logline("!! [gamma] Present pass: copy texture %ux%u fmt %u FAILED", bd.Width, bd.Height, bd.Format); }
                bb->Release();
                return;
            }
            s_copyW = bd.Width; s_copyH = bd.Height; s_copyFmt = bd.Format;
        }
        IDirect3DSurface9* cs = nullptr;
        s_copy->GetSurfaceLevel(0, &cs);
        const HRESULT hr = cs ? dev->StretchRect(bb, nullptr, cs, nullptr, D3DTEXF_NONE) : E_FAIL;
        if (cs) { cs->Release(); }
        if (FAILED(hr)) { bb->Release(); return; }

        IDirect3DStateBlock9* sb = nullptr;
        dev->CreateStateBlock(D3DSBT_ALL, &sb);
        // ⚠ A state block does not capture render targets or the depth surface, so neither is changed
        // beyond RT0 = the backbuffer, which is what it already is at Present. Z is off, so the bound
        // depth surface is never read.
        dev->SetRenderTarget(0, bb);
        dev->SetVertexShader(nullptr);
        dev->SetPixelShader(s_full);
        dev->SetPixelShaderConstantF(0, g_displayGamma, 1);
        dev->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1);
        dev->SetTexture(0, s_copy);
        dev->SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT);
        dev->SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT);
        dev->SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
        dev->SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
        dev->SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
        dev->SetSamplerState(0, D3DSAMP_SRGBTEXTURE, FALSE);
        dev->SetRenderState(D3DRS_SRGBWRITEENABLE, FALSE);
        dev->SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE);
        dev->SetRenderState(D3DRS_ALPHATESTENABLE, FALSE);
        dev->SetRenderState(D3DRS_ZENABLE, FALSE);
        dev->SetRenderState(D3DRS_ZWRITEENABLE, FALSE);
        dev->SetRenderState(D3DRS_STENCILENABLE, FALSE);
        dev->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
        dev->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        dev->SetRenderState(D3DRS_FOGENABLE, FALSE);
        dev->SetRenderState(D3DRS_COLORWRITEENABLE, 0x0F);
        dev->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
        dev->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0);
        D3DVIEWPORT9 vp = { 0, 0, bd.Width, bd.Height, 0.0f, 1.0f };
        dev->SetViewport(&vp);
        const float fw = (float)bd.Width, fh = (float)bd.Height;
        struct V { float x, y, z, rhw, u, v; };
        const V q[4] = {
            { -0.5f,     -0.5f,     0.0f, 1.0f, 0.0f, 0.0f },
            { fw - 0.5f, -0.5f,     0.0f, 1.0f, 1.0f, 0.0f },
            { -0.5f,     fh - 0.5f, 0.0f, 1.0f, 0.0f, 1.0f },
            { fw - 0.5f, fh - 0.5f, 0.0f, 1.0f, 1.0f, 1.0f },
        };
        dev->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, q, sizeof(V));
        dev->SetTexture(0, nullptr);
        if (sb) { sb->Apply(); sb->Release(); }
        bb->Release();
    }

    void release() {
        for (auto& p : s_ui) { if (p) { p->Release(); p = nullptr; } }
        if (s_full) { s_full->Release(); s_full = nullptr; }
        if (s_copy) { s_copy->Release(); s_copy = nullptr; }
        s_copyW = s_copyH = 0;
        s_compiled = s_failed = s_bound = false;
    }
}
