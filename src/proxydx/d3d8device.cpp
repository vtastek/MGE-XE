
#include "direct3d8.h"
#include "d3d8device.h"
#include "d3d8surface.h"
#include "d3d8texture.h"
#include "devicelock.h"
#include "drawstats.h"
#include "mge/mgedirect3d8.h"
#include "mge/mwstall.h"
#include "mge/renderprocess.h"
#include "mge/ffeshader.h"
#include "support/log.h"
#include <cmath>

// Device-submission lock (see devicelock.h). Armed by the MGE render thread until S5a
// deleted it; nothing sets g_deviceLockEnabled now, so every MGE_DEVLOCK below takes the
// lock's cheap disabled branch. Kept for whoever next needs to serialise a worker against
// the proxy forwarders.
std::mutex g_deviceMtx;
bool       g_deviceLockEnabled = false;
bool       g_useD3D9Ex = true;
bool       g_spikeForceDefaultPool = false;



// ─── MW's GAMMA, IN SOFTWARE ─────────────────────────────────────────────────────────────────
// Morrowind turns its Video-menu gamma slider (and the registry value it starts from) into a
// D3DGAMMARAMP and calls SetGammaRamp. Passing that to the hardware ramp was unreliable: the
// result differs between an elevated and a normal run, the Windows ramp API is buggy, and a crash
// left the desktop with the game's curve. The hardware ramp is now NEVER touched. The ramp is kept
// here (GetGammaRamp hands it back, so MW reads what it wrote) and reduced to the per-channel power
// it encodes, y = x^p, fitted by least squares in log space over the mid codes. g_displayGamma
// carries that power to whoever renders: the Forge host applies it in resolve.frag before the
// 8-bit write; MW's own UI draws and any frame without a Forge composite get it in mgecore
// (mged3d8device.cpp). w = 1 when the ramp is not the identity.
float g_displayGamma[4] = { 1.0f, 1.0f, 1.0f, 0.0f };

static void fitGammaRamp(const D3DGAMMARAMP* r) {
    const WORD* ch[3] = { r->red, r->green, r->blue };
    float p[3];
    for (int c = 0; c < 3; ++c) {
        double sxy = 0.0, sxx = 0.0;
        for (int i = 16; i <= 240; ++i) {
            const double x = i / 255.0;
            const double y = ch[c][i] / 65535.0;
            if (y <= 0.0) { continue; }
            const double lx = std::log(x), ly = std::log(y);
            sxy += lx * ly; sxx += lx * lx;
        }
        p[c] = (sxx > 0.0) ? (float)(sxy / sxx) : 1.0f;
        if (!(p[c] > 0.05f && p[c] < 20.0f)) { p[c] = 1.0f; }
    }
    const bool ident = std::fabs(p[0] - 1.0f) < 0.002f && std::fabs(p[1] - 1.0f) < 0.002f && std::fabs(p[2] - 1.0f) < 0.002f;
    g_displayGamma[0] = ident ? 1.0f : p[0];
    g_displayGamma[1] = ident ? 1.0f : p[1];
    g_displayGamma[2] = ident ? 1.0f : p[2];
    g_displayGamma[3] = ident ? 0.0f : 1.0f;
}

ProxyDevice::ProxyDevice(IDirect3DDevice9* real, ProxyD3D* d3d) : refcount(1), realDevice(real), proxD3D8(d3d), baseVertexIndex(0) {
    // gammaDefault is now MW's CURRENT ramp as MW sees it (software), starting at the identity —
    // never a read of the hardware ramp, which may hold a desktop calibration or a crashed run's curve.
    for (int i = 0; i < 256; ++i) {
        const WORD v = (WORD)(i * 257);
        gammaDefault.red[i] = gammaDefault.green[i] = gammaDefault.blue[i] = v;
    }
}

//-----------------------------------------------------------------------------
/*** IUnknown methods ***/
//-----------------------------------------------------------------------------
HRESULT _stdcall ProxyDevice::QueryInterface(REFIID a, LPVOID* b) {
    return realDevice->QueryInterface(a, b);
}

ULONG _stdcall ProxyDevice::AddRef(void) {
    return ++refcount;
}

ULONG _stdcall ProxyDevice::Release(void) {
    if (--refcount == 0) {
        // No ramp to restore: the hardware ramp is never changed (see fitGammaRamp).
        realDevice->Release();
        return 0;
    }
    return refcount;
}

//-----------------------------------------------------------------------------
/*** IDirect3DDevice8 methods ***/
//-----------------------------------------------------------------------------
HRESULT _stdcall ProxyDevice::TestCooperativeLevel(void) {
    return realDevice->TestCooperativeLevel();
}
UINT _stdcall ProxyDevice::GetAvailableTextureMem(void) {
    return realDevice->GetAvailableTextureMem();
}
HRESULT _stdcall ProxyDevice::ResourceManagerDiscardBytes(DWORD a) {
    return D3D_OK;
}
HRESULT _stdcall ProxyDevice::GetDirect3D(IDirect3D8** a) {
    *a = proxD3D8;
    proxD3D8->AddRef();
    return D3D_OK;
}
HRESULT _stdcall ProxyDevice::GetDeviceCaps(D3DCAPS8* a) {
    return proxD3D8->GetDeviceCaps(0, D3DDEVTYPE_HAL, a);
}
HRESULT _stdcall ProxyDevice::GetDisplayMode(D3DDISPLAYMODE* a) {
    return realDevice->GetDisplayMode(0, a);
}
HRESULT _stdcall ProxyDevice::GetCreationParameters(D3DDEVICE_CREATION_PARAMETERS* a) {
    return realDevice->GetCreationParameters(a);
}

HRESULT _stdcall ProxyDevice::SetCursorProperties(UINT a, UINT b, IDirect3DSurface8* c) {
    return 1;
}
void _stdcall ProxyDevice::SetCursorPosition(int X, int Y, DWORD c) { }
BOOL _stdcall ProxyDevice::ShowCursor(BOOL a) {
    return 1;
}

HRESULT _stdcall ProxyDevice::Present(const RECT* a, const RECT* b, HWND c, const RGNDATA* d) {
    MGE_DEVLOCK();
    DrawStats::op(DrawStats::OpPresent);
    return realDevice->Present(a, b, c, d);
}

HRESULT _stdcall ProxyDevice::Reset(D3DPRESENT_PARAMETERS8* a) {
    // Any in-session backbuffer change (alt-tab fullscreen recovery, mode/window switch, a
    // mod/MWSE-driven resolution change) reaches MW's device here. Historically this was a stub
    // (the real D3D9 device was never touched) so MW desynced and froze. Drive the real reset.

    // Quiesce every background user of the device BEFORE locking + resetting — a device reset must
    // not overlap any other device work on another thread:
    //   - the async FFE shader precache (D3DXCreateEffectFromFile; overlapping ResetEx corrupts the
    //     shared effect pool — the c0000005 in D3DX9's _CopyTypeAndData),
    //   - the Forge seam (finish any in-flight/parked host frame + idle the produce worker).
    // Done before MGE_DEVLOCK so the joins/drains never wait while holding the device lock.
    FixedFunctionShader::waitPrecache();
    RenderProcess::preDeviceReset(realDevice);

    MGE_DEVLOCK();

    // Is this the D3D9Ex takeover device (CreateDeviceEx path)? ResetEx resizes the swap chain
    // with all other surfaces PERSISTENT — no DEFAULT-pool release/recreate needed. A plain
    // (non-Ex) device is the legacy DX9 path; a fully correct Reset there would need the DEFAULT
    // release dance, which is out of scope here (pre-existing behaviour, best-effort).
    IDirect3DDevice9Ex* exDevice = nullptr;
    const bool isEx = SUCCEEDED(realDevice->QueryInterface(__uuidof(IDirect3DDevice9Ex),
                                                           reinterpret_cast<void**>(&exDevice))) && exDevice;

    // Translate the DX8 params with the SAME MGE overrides + Ex fixups as CreateDevice.
    D3DPRESENT_PARAMETERS9 pp;
    D3DDISPLAYMODEEX dm = {};
    D3DDISPLAYMODEEX* pdm = nullptr;
    translatePresentParams8to9(a, isEx, pp, dm, &pdm);

    HRESULT hr;
    if (isEx) {
        // ResetEx: pPresentationParameters non-NULL; pFullscreenDisplayMode required for
        // fullscreen (pdm), NULL for windowed. Must run on the device-creation thread (this is it).
        hr = exDevice->ResetEx(&pp, pdm);
        exDevice->Release();
    } else {
        hr = realDevice->Reset(&pp);
    }

    if (SUCCEEDED(hr)) {
        // Seam follows the new backbuffer size (no host RPC / surface rebuild — Ex persists them).
        RenderProcess::postDeviceReset(realDevice);
    } else {
        // Device lost/hung: keep the seam safe and return hr unchanged so MW runs its own
        // recovery / CheckDeviceState loop. Never freeze; recover on a later successful reset.
        LOG::logline("!! [seam] device %s FAILED 0x%08X — returning to MW for recovery",
                     isEx ? "ResetEx" : "Reset", hr);
        RenderProcess::onDeviceResetFailed();
    }
    return hr;
}

HRESULT _stdcall ProxyDevice::GetBackBuffer(UINT a, D3DBACKBUFFER_TYPE b, IDirect3DSurface8** c) {
    IDirect3DSurface9* c_real = NULL;
    *c = NULL;

    HRESULT hr = realDevice->GetBackBuffer(0, a, b, &c_real);
    if (hr != D3D_OK || c_real == NULL) {
        return hr;
    }

    ProxySurface* surface = ProxySurface::getProxyFromDX(c_real);
    if (surface) {
        *c = surface;
    } else {
        *c = factoryProxySurface(c_real);
    }

    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::GetRasterStatus(D3DRASTER_STATUS* a) {
    return realDevice->GetRasterStatus(0, a);
}

void _stdcall ProxyDevice::SetGammaRamp(DWORD a, const D3DGAMMARAMP* b) {
    // LOCKED: never the hardware. Kept for GetGammaRamp and reduced to a power for the renderers.
    if (!b) { return; }
    gammaDefault = *b;
    fitGammaRamp(b);
}

void _stdcall ProxyDevice::GetGammaRamp(D3DGAMMARAMP* a) {
    if (a) { *a = gammaDefault; }
}

HRESULT _stdcall ProxyDevice::CreateTexture(UINT a, UINT b, UINT c, DWORD d, D3DFORMAT e, D3DPOOL f, IDirect3DTexture8** g) {
    const MwLine::Timed line(MwLine::CreateTex);
    // The map cap (d3d8texture.h): only what Morrowind LOADS -- a GPU-pool texture with no usage
    // flags and a mip chain -- never a target, a dynamic texture, or anything single-level.
    // Morrowind loads through a PAIR (census, 2026-09-19): a SYSTEMMEM texture it fills, and a DEFAULT
    // usage-0 twin of the same size and chain that it fills with UpdateTexture; it creates no MANAGED
    // textures at all. The DEFAULT twin is the VRAM, so that is what is capped. The SYSTEMMEM source
    // keeps its full chain, and UpdateTexture copies its bottom levels into the shorter chain
    // (DXVK matches a longer source to a shorter destination by the bottom mips; see UpdateTexture).
    const UINT skip = ((f == D3DPOOL_DEFAULT || f == D3DPOOL_MANAGED) && d == 0)
                    ? proxyTextureCapSkip(a, b, c, e) : 0u;
    // Spike (D3D9Ex): MANAGED is invalid on Ex. Move to DEFAULT and add DYNAMIC so the
    // engine's LockRect uploads still work (managed textures are lockable; default ones
    // are only lockable when dynamic). Render targets / depth aren't created here.
    if (g_spikeForceDefaultPool && f == D3DPOOL_MANAGED) {
        f = D3DPOOL_DEFAULT;
        d |= D3DUSAGE_DYNAMIC;
    }
    IDirect3DTexture9* g_real = NULL;
    HRESULT hr = D3DERR_INVALIDCALL;
    if (skip) {
        const UINT ra = a >> skip, rb = b >> skip, rc = c ? c - skip : 0u;
        hr = realDevice->CreateTexture(ra, rb, rc, d, e, f, &g_real, NULL);
    }
    const UINT keptSkip = (hr == D3D_OK && g_real) ? skip : 0u;   // a refused capped create goes whole
    if (!keptSkip) {
        g_real = NULL;
        hr = realDevice->CreateTexture(a, b, c, d, e, f, &g_real, NULL);
    }
    if (hr != D3D_OK || g_real == NULL) {
        return hr;
    }

    ProxyTexture* pt = static_cast<ProxyTexture*>(factoryProxyTexture(g_real));
    const UINT realLevels = g_real->GetLevelCount();
    if (keptSkip) {
        pt->capArm(keptSkip, a, b, e);
        ProxyTexLedger& L = proxyTexLedger();
        ++L.capCount;
        L.capSavedBytes += proxyTextureBytes(a, b, realLevels + keptSkip, e)
                         - proxyTextureBytes(a >> keptSkip, b >> keptSkip, realLevels, e);
    }
    // Meter it (tasks/forge-memory-shape.md): GPU pools only, sized from the REAL texture, so a
    // c = 0 "full chain" request is priced as the chain it actually got, and a capped one as what
    // is actually resident.
    if (f == D3DPOOL_DEFAULT || f == D3DPOOL_MANAGED) {
        pt->ledgerTrack(proxyTextureBytes(a >> keptSkip, b >> keptSkip, realLevels, e));
    }
    *g = pt;
    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::CreateVertexBuffer(UINT a, DWORD b, DWORD c, D3DPOOL d, IDirect3DVertexBuffer8** e) {
    const MwLine::Timed line(MwLine::CreateBuf);
    // Spike (D3D9Ex): MANAGED -> DEFAULT. Default-pool vertex buffers are lockable, so
    // no usage change is needed for the engine's buffer fills.
    if (g_spikeForceDefaultPool && d == D3DPOOL_MANAGED) {
        d = D3DPOOL_DEFAULT;
    }
    return realDevice->CreateVertexBuffer(a, b, c, d, (IDirect3DVertexBuffer9**)e, NULL);
}

HRESULT _stdcall ProxyDevice::CreateIndexBuffer(UINT a, DWORD b, D3DFORMAT c, D3DPOOL d, IDirect3DIndexBuffer8** e) {
    const MwLine::Timed line(MwLine::CreateBuf);
    if (g_spikeForceDefaultPool && d == D3DPOOL_MANAGED) {
        d = D3DPOOL_DEFAULT;
    }
    return realDevice->CreateIndexBuffer(a, b, c, d, (IDirect3DIndexBuffer9**)e, NULL);
}

HRESULT _stdcall ProxyDevice::CreateRenderTarget(UINT a, UINT b, D3DFORMAT c, D3DMULTISAMPLE_TYPE d, BOOL e, IDirect3DSurface8** f) {
    IDirect3DSurface9* f_real = NULL;
    HRESULT hr = realDevice->CreateRenderTarget(a, b, c, d, 0, e, &f_real, NULL);
    if (hr != D3D_OK || f_real == NULL) {
        return hr;
    }

    *f = factoryProxySurface(f_real);
    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::CreateDepthStencilSurface(UINT a, UINT b, D3DFORMAT c, D3DMULTISAMPLE_TYPE d, IDirect3DSurface8** e) {
    // Not sure if Discard should be true or false
    IDirect3DSurface9* e_real = NULL;
    HRESULT hr = realDevice->CreateDepthStencilSurface(a, b, c, d, 0, FALSE, &e_real, NULL);
    if (hr != D3D_OK) {
        return hr;
    }

    *e = factoryProxySurface(e_real);
    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::CreateImageSurface(UINT a, UINT b, D3DFORMAT c, IDirect3DSurface8** d) {
    IDirect3DSurface9* d_real = NULL;
    DrawStats::op(DrawStats::OpImageSurface);
    HRESULT hr = realDevice->CreateOffscreenPlainSurface(a, b, c, D3DPOOL_SYSTEMMEM, &d_real, NULL);
    if (hr != D3D_OK || d_real == NULL) {
        return hr;
    }

    *d = factoryProxySurface(d_real);
    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::CopyRects(IDirect3DSurface8* a, const RECT* b, UINT c, IDirect3DSurface8* d, const POINT* e) {
    const MwLine::Timed line(MwLine::Copy);
    IDirect3DSurface9* a_real = static_cast<ProxySurface*>(a)->realSurface;
    IDirect3DSurface9* d_real = static_cast<ProxySurface*>(d)->realSurface;
    DrawStats::op(DrawStats::OpCopyRects);
    {
        IDirect3DTexture9* dt = nullptr;
        if (SUCCEEDED(d_real->GetContainer(IID_IDirect3DTexture9, (void**)&dt)) && dt) {
            proxyTexNoteWrite(dt);
            dt->Release();
        }
    }

    if (b == NULL && e == NULL) {
        D3DSURFACE_DESC9 source;
        D3DSURFACE_DESC9 dest;

        if (a_real->GetDesc(&source) != D3D_OK || d_real->GetDesc(&dest) != D3D_OK) {
            return UnusedFunction();
        } else if (source.Usage == 1 && dest.Usage == 0) {
            return realDevice->GetRenderTargetData(a_real, d_real);
        } else if (source.Usage == 0 && dest.Usage == 1) {
            return realDevice->UpdateSurface(a_real, NULL, d_real, NULL);
        } else {
            return realDevice->StretchRect(a_real, NULL, d_real, NULL, D3DTEXF_NONE);
        }
    } else {
        // Really cant be bothered to get this working unless absolutely neccessery
    }

    return UnusedFunction();
}

HRESULT _stdcall ProxyDevice::UpdateTexture(IDirect3DBaseTexture8* a, IDirect3DBaseTexture8* b) {
    const MwLine::Timed line(MwLine::UpdateTex);
    ProxyTexture* src = static_cast<ProxyTexture*>(a);
    ProxyTexture* dst = static_cast<ProxyTexture*>(b);
    DrawStats::op(DrawStats::OpUpdateTexture);
    HRESULT hr = realDevice->UpdateTexture(src->realTexture, dst->realTexture);
    if (hr == D3D_OK) { proxyTexNoteWrite(dst->realTexture); }
    // A capped destination (the map cap) has fewer levels than its full-chain SYSTEMMEM source; the
    // copy lands the source's bottom levels, which are exactly the kept ones. This is how Morrowind
    // fills its textures, so it is the cap's receipt -- and a refusal here is a BLANK texture.
    if (dst->capSkip) {
        if (hr == D3D_OK) {
            dst->capNoteFilled();
        } else {
            static unsigned s_refused = 0;
            if (s_refused++ < 8) {
                LOG::logline("!! [mwcap] UpdateTexture REFUSED 0x%08X into a capped %ux%u (skip %u) -- the"
                             " texture is blank on Morrowind's side", (unsigned)hr, dst->capWidth,
                             dst->capHeight, dst->capSkip);
            }
        }
    }
    return hr;
}

HRESULT _stdcall ProxyDevice::SetRenderTarget(IDirect3DSurface8* a, IDirect3DSurface8* b) {
    MGE_DEVLOCK();
    IDirect3DSurface9* a_real = NULL;
    IDirect3DSurface9* b_real = NULL;
    if (a != NULL) {
        a_real = static_cast<ProxySurface*>(a)->realSurface;
    }
    if (b != NULL) {
        b_real = static_cast<ProxySurface*>(b)->realSurface;
    }

    HRESULT hr1 = D3D_OK, hr2 = D3D_OK;
    if (a_real != NULL) {
        hr1 = realDevice->SetRenderTarget(0, a_real);
    }
    hr2 = realDevice->SetDepthStencilSurface(b_real);

    return (hr1 != D3D_OK) ? hr1 : hr2;
}

HRESULT _stdcall ProxyDevice::GetRenderTarget(IDirect3DSurface8** a) {
    IDirect3DSurface9* a_real = NULL;
    *a = NULL;

    HRESULT hr = realDevice->GetRenderTarget(0, &a_real);
    if (hr != D3D_OK || a_real == NULL) {
        return hr;
    }

    ProxySurface* surface = ProxySurface::getProxyFromDX(a_real);
    if (surface) {
        *a = surface;
    } else {
        *a = factoryProxySurface(a_real);
    }

    return D3D_OK;
}

HRESULT _stdcall ProxyDevice::GetDepthStencilSurface(IDirect3DSurface8** a) {
    IDirect3DSurface9* a_real = NULL;
    *a = NULL;

    HRESULT hr = realDevice->GetDepthStencilSurface(&a_real);
    if (hr != D3D_OK || a_real == NULL) {
        return hr;
    }

    ProxySurface* surface = ProxySurface::getProxyFromDX(a_real);
    if (surface) {
        *a = surface;
    } else {
        *a = factoryProxySurface(a_real);
    }

    return D3D_OK;
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::BeginScene() {
    MGE_DEVLOCK();
    return realDevice->BeginScene();
}

HRESULT _stdcall ProxyDevice::EndScene() {
    MGE_DEVLOCK();
    return realDevice->EndScene();
}

HRESULT _stdcall ProxyDevice::Clear(DWORD a, const D3DRECT* b, DWORD c, D3DCOLOR d, float e, DWORD f) {
    const MwLine::Timed line(MwLine::Clear);
    MGE_DEVLOCK();
    DrawStats::op(DrawStats::g_offscreen ? DrawStats::OpClearOff : DrawStats::OpClear);
    return realDevice->Clear(a, b, c, d, e, f);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetTransform(D3DTRANSFORMSTATETYPE a, const D3DMATRIX* b) {
    MGE_DEVLOCK();
    return realDevice->SetTransform(a, b);
}
HRESULT _stdcall ProxyDevice::GetTransform(D3DTRANSFORMSTATETYPE a, D3DMATRIX* b) {
    return realDevice->GetTransform(a, b);
}
HRESULT _stdcall ProxyDevice::MultiplyTransform(D3DTRANSFORMSTATETYPE a, const D3DMATRIX* b) {
    return realDevice->MultiplyTransform(a, b);
}
HRESULT _stdcall ProxyDevice::SetViewport(const D3DVIEWPORT8* a) {
    MGE_DEVLOCK();
    return realDevice->SetViewport(a);
}
HRESULT _stdcall ProxyDevice::GetViewport(D3DVIEWPORT8* a) {
    return realDevice->GetViewport(a);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetMaterial(const D3DMATERIAL8* a) {
    MGE_DEVLOCK();
    return realDevice->SetMaterial(a);
}
HRESULT _stdcall ProxyDevice::GetMaterial(D3DMATERIAL8* a) {
    return realDevice->GetMaterial(a);
}
HRESULT _stdcall ProxyDevice::SetLight(DWORD a, const D3DLIGHT8* b) {
    MGE_DEVLOCK();
    return realDevice->SetLight(a, b);
}
HRESULT _stdcall ProxyDevice::GetLight(DWORD a, D3DLIGHT8* b) {
    return realDevice->GetLight(a, b);
}
HRESULT _stdcall ProxyDevice::LightEnable(DWORD a, BOOL b) {
    MGE_DEVLOCK();
    return realDevice->LightEnable(a, b);
}
HRESULT _stdcall ProxyDevice::GetLightEnable(DWORD a, BOOL* b) {
    return realDevice->GetLightEnable(a, b);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetClipPlane(DWORD a, const float* b) {
    MGE_DEVLOCK();
    return realDevice->SetClipPlane(a, b);
}
HRESULT _stdcall ProxyDevice::GetClipPlane(DWORD a, float* b) {
    return realDevice->GetClipPlane(a, b);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetRenderState(D3DRENDERSTATETYPE a, DWORD b) {
    MGE_DEVLOCK();
    return realDevice->SetRenderState(a, b);
}

HRESULT _stdcall ProxyDevice::GetRenderState(D3DRENDERSTATETYPE a, DWORD* b) {
    return realDevice->GetRenderState(a, b);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetTexture(DWORD a, IDirect3DBaseTexture8* b) {
    MGE_DEVLOCK();
    IDirect3DTexture9* currentTexture = (b != NULL) ? static_cast<ProxyTexture*>(b)->realTexture : NULL;
    return realDevice->SetTexture(a, currentTexture);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::GetTextureStageState(DWORD a, D3DTEXTURESTAGESTATETYPE b, DWORD* c) {
    D3DSAMPLERSTATETYPE sampler;
    switch (b) {
    case D3DTSS_ADDRESSU:
        sampler = D3DSAMP_ADDRESSU;
        break;
    case D3DTSS_ADDRESSV:
        sampler = D3DSAMP_ADDRESSV;
        break;
    case D3DTSS_BORDERCOLOR:
        sampler = D3DSAMP_BORDERCOLOR;
        break;
    case D3DTSS_MAGFILTER:
        sampler = D3DSAMP_MAGFILTER;
        break;
    case D3DTSS_MINFILTER:
        sampler = D3DSAMP_MINFILTER;
        break;
    case D3DTSS_MIPFILTER:
        sampler = D3DSAMP_MIPFILTER;
        break;
    case D3DTSS_MIPMAPLODBIAS:
        sampler = D3DSAMP_MIPMAPLODBIAS;
        break;
    case D3DTSS_MAXMIPLEVEL:
        sampler = D3DSAMP_MAXMIPLEVEL;
        break;
    case D3DTSS_MAXANISOTROPY:
        sampler = D3DSAMP_MAXANISOTROPY;
        break;
    case D3DTSS_ADDRESSW:
        sampler = D3DSAMP_ADDRESSW;
        break;
    default:
        return realDevice->GetTextureStageState(a, b, c);
    }
    return realDevice->GetSamplerState(a, sampler, c);
}

HRESULT _stdcall ProxyDevice::SetTextureStageState(DWORD a, D3DTEXTURESTAGESTATETYPE b, DWORD c) {
    D3DSAMPLERSTATETYPE sampler;
    switch (b) {
    case D3DTSS_ADDRESSU:
        sampler = D3DSAMP_ADDRESSU;
        break;
    case D3DTSS_ADDRESSV:
        sampler = D3DSAMP_ADDRESSV;
        break;
    case D3DTSS_BORDERCOLOR:
        sampler = D3DSAMP_BORDERCOLOR;
        break;
    case D3DTSS_MAGFILTER:
        sampler = D3DSAMP_MAGFILTER;
        break;
    case D3DTSS_MINFILTER:
        sampler = D3DSAMP_MINFILTER;
        break;
    case D3DTSS_MIPFILTER:
        sampler = D3DSAMP_MIPFILTER;
        break;
    case D3DTSS_MIPMAPLODBIAS:
        sampler = D3DSAMP_MIPMAPLODBIAS;
        break;
    case D3DTSS_MAXMIPLEVEL:
        sampler = D3DSAMP_MAXMIPLEVEL;
        break;
    case D3DTSS_MAXANISOTROPY:
        sampler = D3DSAMP_MAXANISOTROPY;
        break;
    case D3DTSS_ADDRESSW:
        sampler = D3DSAMP_ADDRESSW;
        break;
    default:
        return realDevice->SetTextureStageState(a, b, c);
    }
    return realDevice->SetSamplerState(a, sampler, c);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::ValidateDevice(DWORD* a) {
    return realDevice->ValidateDevice(a);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetPaletteEntries(UINT a, const PALETTEENTRY* b) {
    return realDevice->SetPaletteEntries(a, b);
}
HRESULT _stdcall ProxyDevice::GetPaletteEntries(UINT a, PALETTEENTRY* b) {
    return realDevice->GetPaletteEntries(a, b);
}
HRESULT _stdcall ProxyDevice::SetCurrentTexturePalette(UINT a) {
    return realDevice->SetCurrentTexturePalette(a);
}
HRESULT _stdcall ProxyDevice::GetCurrentTexturePalette(UINT* a) {
    return realDevice->GetCurrentTexturePalette(a);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::DrawPrimitive(D3DPRIMITIVETYPE a, UINT b, UINT c) {
    const MwLine::Timed line(MwLine::Draw);
    MGE_DEVLOCK();
    DrawStats::count(c);
    return realDevice->DrawPrimitive(a, b, c);
}

HRESULT _stdcall ProxyDevice::DrawIndexedPrimitive(D3DPRIMITIVETYPE a, UINT b, UINT c, UINT d, UINT e) {
    const MwLine::Timed line(MwLine::Draw);
    MGE_DEVLOCK();
    DrawStats::count(e);
    return realDevice->DrawIndexedPrimitive(a, (INT)baseVertexIndex, b, c, d, e);
}

HRESULT _stdcall ProxyDevice::DrawPrimitiveUP(D3DPRIMITIVETYPE a, UINT b, const void* c, UINT d) {
    MGE_DEVLOCK();
    DrawStats::count(b);
    return realDevice->DrawPrimitiveUP(a, b, c, d);
}

HRESULT _stdcall ProxyDevice::DrawIndexedPrimitiveUP(D3DPRIMITIVETYPE a, UINT b, UINT c, UINT d, const void* e, D3DFORMAT f, const void* g, UINT h) {
    MGE_DEVLOCK();
    DrawStats::count(c);
    return realDevice->DrawIndexedPrimitiveUP(a, b, c, d, e, f, g, h);
}

HRESULT _stdcall ProxyDevice::ProcessVertices(UINT a, UINT b, UINT c, IDirect3DVertexBuffer8* d, DWORD e) {
    return realDevice->ProcessVertices(a, b, c, (IDirect3DVertexBuffer9*)d, NULL, e);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetVertexShader(DWORD a) {
    MGE_DEVLOCK();
    return realDevice->SetFVF(a);
}

//-----------------------------------------------------------------------------

HRESULT _stdcall ProxyDevice::SetStreamSource(UINT a, IDirect3DVertexBuffer8* b, UINT c) {
    MGE_DEVLOCK();
    return realDevice->SetStreamSource(a, (IDirect3DVertexBuffer9*)b, 0, c);
}

HRESULT _stdcall ProxyDevice::GetStreamSource(UINT a, IDirect3DVertexBuffer8** b, UINT* c) {
    UINT unused;
    return realDevice->GetStreamSource(a, (IDirect3DVertexBuffer9**)b, &unused, c);
}

HRESULT _stdcall ProxyDevice::SetIndices(IDirect3DIndexBuffer8* a, UINT b) {
    MGE_DEVLOCK();
    baseVertexIndex = b;
    return realDevice->SetIndices((IDirect3DIndexBuffer9*)a);
}

HRESULT _stdcall ProxyDevice::GetIndices(IDirect3DIndexBuffer8** a, UINT* b) {
    *b = baseVertexIndex;
    return realDevice->GetIndices((IDirect3DIndexBuffer9**)a);
}

//-----------------------------------------------------------------------------

// Proxy methods
IDirect3DTexture8* ProxyDevice::factoryProxyTexture(IDirect3DTexture9* tex) {
    return new ProxyTexture(tex, this);
}

IDirect3DSurface8* ProxyDevice::factoryProxySurface(IDirect3DSurface9* surface) {
    return new ProxySurface(surface, this);
}
