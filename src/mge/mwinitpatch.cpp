
#include "mge/mwinitpatch.h"
#include "mge/configuration.h"
#include "mge/mwbridge.h"
#include "proxydx/devicelock.h"
#include "support/timing.h"
#include "support/log.h"
#include <algorithm>
#include <cstring>

struct TES3GameOptions {
    void *vtbl;
    const char *registryKey;
    int windowWidth;
    int windowHeight;
    int screenDepth;
    int backBuffers;
    int multiSamples;
    char fullscreen;
    // ...
};

// Override UI scaling callback: set new UI scaling and mouse bounds, setup borderless window
static void _stdcall onUIScaleInit() {
    auto mwBridge = MWBridge::get();
    auto hMainWnd = mwBridge->getWindowHandle();
    auto gameOptions = (TES3GameOptions*)mwBridge->getGameOptionsStruct();

    // Setup borderless window, if selected
    if (!gameOptions->fullscreen && Configuration.Borderless) {
        int wx = std::max(0, Configuration.WindowAlignX * (GetSystemMetrics(SM_CXSCREEN) - gameOptions->windowWidth) / 2);
        int wy = std::max(0, Configuration.WindowAlignY * (GetSystemMetrics(SM_CYSCREEN) - gameOptions->windowHeight) / 2);

        // Remove non-client window parts and move window flush to screen edge / centre if smaller than display
        SetWindowLong(hMainWnd, GWL_STYLE, WS_VISIBLE);
        SetWindowPos(hMainWnd, NULL, wx, wy, gameOptions->windowWidth, gameOptions->windowHeight, SWP_NOACTIVATE|SWP_NOCOPYBITS|SWP_NOZORDER);
    }

    mwBridge->setUIScale(Configuration.UIScale);
}

// ─── GAMMA FROM MGE.ini, NOT THE REGISTRY ──────────────────────────────────────────────────────
// Morrowind reads and writes its gamma as the DWORD value "Gamma" (a float's bits) under
// Software\Bethesda Softworks\Morrowind. Under UAC a normal run cannot write HKLM, so Windows
// redirects it to the per-user VirtualStore copy: an elevated run and a normal run each keep their
// OWN gamma. The game's imports of RegQueryValueExA / RegSetValueExA are redirected here, and the
// value named "Gamma" is answered from / saved to MGE.ini [Rendering State] Gamma. Every other value
// passes straight through — only gamma moved.
typedef LONG (WINAPI *RegQueryValueExA_t)(HKEY, LPCSTR, LPDWORD, LPDWORD, LPBYTE, LPDWORD);
typedef LONG (WINAPI *RegSetValueExA_t)(HKEY, LPCSTR, DWORD, DWORD, const BYTE*, DWORD);
static RegQueryValueExA_t s_realQuery = nullptr;
static RegSetValueExA_t   s_realSet = nullptr;

static LONG WINAPI hookRegQueryValueExA(HKEY k, LPCSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD cb) {
    if (name && _stricmp(name, "Gamma") == 0) {
        if (type) { *type = REG_DWORD; }
        if (!cb) { return data ? ERROR_INVALID_PARAMETER : ERROR_SUCCESS; }
        if (!data) { *cb = sizeof(float); return ERROR_SUCCESS; }
        if (*cb < sizeof(float)) { *cb = sizeof(float); return ERROR_MORE_DATA; }
        std::memcpy(data, &Configuration.Gamma, sizeof(float));
        *cb = sizeof(float);
        return ERROR_SUCCESS;
    }
    return s_realQuery(k, name, reserved, type, data, cb);
}

static LONG WINAPI hookRegSetValueExA(HKEY k, LPCSTR name, DWORD reserved, DWORD type, const BYTE* data, DWORD cb) {
    if (name && _stricmp(name, "Gamma") == 0) {
        if (data && cb >= sizeof(float)) {
            float g;
            std::memcpy(&g, data, sizeof(float));
            if (g != Configuration.Gamma) {
                Configuration.Gamma = g;
                Configuration.SaveGamma();
            }
        }
        return ERROR_SUCCESS;
    }
    return s_realSet(k, name, reserved, type, data, cb);
}

// Point one of Morrowind.exe's ADVAPI32 import slots at a hook. By NAME when the import has its
// name table, else by matching the bound address. Returns the original target.
static void* patchImport(const char* func, void* hook) {
    auto base = (BYTE*)GetModuleHandleA(nullptr);
    auto dos = (IMAGE_DOS_HEADER*)base;
    auto nt = (IMAGE_NT_HEADERS*)(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) { return nullptr; }
    const void* target = (const void*)GetProcAddress(GetModuleHandleA("advapi32.dll"), func);
    for (auto imp = (IMAGE_IMPORT_DESCRIPTOR*)(base + dir.VirtualAddress); imp->Name; ++imp) {
        if (_stricmp((const char*)(base + imp->Name), "ADVAPI32.dll") != 0) { continue; }
        auto iat = (IMAGE_THUNK_DATA*)(base + imp->FirstThunk);
        auto names = imp->OriginalFirstThunk ? (IMAGE_THUNK_DATA*)(base + imp->OriginalFirstThunk) : nullptr;
        for (int i = 0; iat[i].u1.Function; ++i) {
            bool match = false;
            if (names && !(names[i].u1.Ordinal & IMAGE_ORDINAL_FLAG)) {
                auto byName = (IMAGE_IMPORT_BY_NAME*)(base + names[i].u1.AddressOfData);
                match = std::strcmp((const char*)byName->Name, func) == 0;
            } else {
                match = target && (const void*)iat[i].u1.Function == target;
            }
            if (!match) { continue; }
            void* orig = (void*)iat[i].u1.Function;
            DWORD old;
            if (VirtualProtect(&iat[i].u1.Function, sizeof(void*), PAGE_READWRITE, &old)) {
                iat[i].u1.Function = (decltype(iat[i].u1.Function))hook;
                VirtualProtect(&iat[i].u1.Function, sizeof(void*), old, &old);
                return orig;
            }
            return nullptr;
        }
    }
    return nullptr;
}

static void hookGammaRegistry() {
    s_realQuery = (RegQueryValueExA_t)patchImport("RegQueryValueExA", (void*)&hookRegQueryValueExA);
    s_realSet   = (RegSetValueExA_t)patchImport("RegSetValueExA", (void*)&hookRegSetValueExA);
    if (!s_realQuery || !s_realSet) {
        // Restore whichever half landed: a query hook without its set partner (or vice versa) would
        // split gamma between two stores, the exact bug this exists to remove.
        if (s_realQuery) { patchImport("RegQueryValueExA", (void*)s_realQuery); s_realQuery = nullptr; }
        if (s_realSet)   { patchImport("RegSetValueExA",   (void*)s_realSet);   s_realSet = nullptr; }
        LOG::logline("!! [gamma] could not hook Morrowind's registry imports — gamma stays in the registry");
        return;
    }
}

void MWInitPatch::patch() {
    auto mwBridge = MWBridge::get();

    hookGammaRegistry();

    if ((Configuration.MGEFlags & MGE_DISABLED) || Configuration.OnlyProxyD3D8To9) {
        // User interface still needs to be scaled, normally done by the D3DDevice proxy
        // Without the proxy, patch Morrowind UI creation instead
        mwBridge->patchUIConfigure(onUIScaleInit);
    }

    if (Configuration.MGEFlags & SKIP_INTRO) {
        // Disable intro movies on initialization as the logo appears before game init
        mwBridge->disableIntroMovies();
    }

    if (Configuration.UseDefaultTexturePool || g_useD3D9Ex) {
        // Patch texture loading to reduce process memory footprint. Also force-on for the
        // D3D9Ex seam path: Ex rejects D3DPOOL_MANAGED, and this routes Morrowind's static
        // textures through a SYSTEMMEM staging texture into a DEFAULT-pool texture.
        mwBridge->patchLoadTexture2D();
    }

    // Patches certain calls to timeGetTime to redirect to a better time.
    HighResolutionTimer::init();
    mwBridge->patchFrameTimer(&HighResolutionTimer::getMilliseconds);

    // Patch engine issue with light emissive particle material that affects particle rendering
    mwBridge->patchLightParticleMaterialModifier();
}
