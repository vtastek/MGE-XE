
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

// ─── GAMMA AND THE DISPLAY SETTINGS FROM MGE.ini, NOT THE REGISTRY ──────────────────────────────
// Morrowind reads and writes its settings under Software\Bethesda Softworks\Morrowind. Under UAC a normal run
// cannot write HKLM, so Windows redirects it to the per-user VirtualStore copy: an elevated run and a normal run each
// keep their OWN values. The game's imports of RegQueryValueExA / RegSetValueExA are redirected here:
//   - "Gamma" (a float's bits in a DWORD) <-> MGE.ini [Rendering State] Gamma;
//   - "Screen Width" / "Screen Height" (DWORD) <-> MGE.ini [Global Graphics] Screen Width / Height, seeded once from
//     the registry (else the desktop) when MGE.ini has none (12-16, step 4);
//   - "Fullscreen" (1 byte) is always 0 and "Refresh Rate" always 0: borderless only (user 12-16), so MW opens a
//     window and MGE makes it borderless (Borderless Window). Writes of both are swallowed.
// Every other value passes straight through, and its name is logged once ([registry]).
typedef LONG (WINAPI *RegQueryValueExA_t)(HKEY, LPCSTR, LPDWORD, LPDWORD, LPBYTE, LPDWORD);
typedef LONG (WINAPI *RegSetValueExA_t)(HKEY, LPCSTR, DWORD, DWORD, const BYTE*, DWORD);
static RegQueryValueExA_t s_realQuery = nullptr;
static RegSetValueExA_t   s_realSet = nullptr;

// Answer a query with `n` bytes of `src`, by the RegQueryValueEx size protocol.
static LONG answerValue(DWORD regType, const void* src, DWORD n, LPDWORD type, LPBYTE data, LPDWORD cb) {
    if (type) { *type = regType; }
    if (!cb) { return data ? ERROR_INVALID_PARAMETER : ERROR_SUCCESS; }
    if (!data) { *cb = n; return ERROR_SUCCESS; }
    if (*cb < n) { *cb = n; return ERROR_MORE_DATA; }
    std::memcpy(data, src, n);
    *cb = n;
    return ERROR_SUCCESS;
}

// Every name Morrowind reads or writes that MGE does not answer, logged once each.
static void noteRegName(const char* verb, LPCSTR name) {
    static char seen[48][40];
    static int nSeen = 0;
    if (!name) { return; }
    for (int i = 0; i < nSeen; ++i) { if (_stricmp(seen[i], name) == 0) { return; } }
    if (nSeen < 48) { strncpy_s(seen[nSeen++], name, _TRUNCATE); }
    LOG::logline(">> [registry] MW %s \"%s\" (passed through to the registry)", verb, name);
}

static LONG WINAPI hookRegQueryValueExA(HKEY k, LPCSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD cb) {
    if (name) {
        if (_stricmp(name, "Gamma") == 0) {
            return answerValue(REG_DWORD, &Configuration.Gamma, sizeof(float), type, data, cb);
        }
        if (_stricmp(name, "Screen Width") == 0) {
            const DWORD v = (DWORD)Configuration.ScreenWidth;
            return answerValue(REG_DWORD, &v, sizeof(v), type, data, cb);
        }
        if (_stricmp(name, "Screen Height") == 0) {
            const DWORD v = (DWORD)Configuration.ScreenHeight;
            return answerValue(REG_DWORD, &v, sizeof(v), type, data, cb);
        }
        if (_stricmp(name, "Fullscreen") == 0) {
            const BYTE v = 0;
            return answerValue(REG_BINARY, &v, 1, type, data, cb);
        }
        if (_stricmp(name, "Refresh Rate") == 0) {
            const DWORD v = 0;
            return answerValue(REG_DWORD, &v, sizeof(v), type, data, cb);
        }
    }
    noteRegName("reads", name);
    return s_realQuery(k, name, reserved, type, data, cb);
}

static LONG WINAPI hookRegSetValueExA(HKEY k, LPCSTR name, DWORD reserved, DWORD type, const BYTE* data, DWORD cb) {
    if (name) {
        if (_stricmp(name, "Gamma") == 0) {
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
        const bool w = _stricmp(name, "Screen Width") == 0, h = _stricmp(name, "Screen Height") == 0;
        if (w || h) {
            if (data && cb >= sizeof(DWORD)) {
                DWORD v;
                std::memcpy(&v, data, sizeof(v));
                int& dst = w ? Configuration.ScreenWidth : Configuration.ScreenHeight;
                if ((int)v != dst && v > 0) { dst = (int)v; Configuration.SaveScreenSize(); }
            }
            return ERROR_SUCCESS;
        }
        if (_stricmp(name, "Fullscreen") == 0 || _stricmp(name, "Refresh Rate") == 0) {
            return ERROR_SUCCESS;   // borderless only: nothing to keep
        }
    }
    noteRegName("writes", name);
    return s_realSet(k, name, reserved, type, data, cb);
}

// First run with MGE.ini holding no window size: take Morrowind's registry values once (the launcher's or MGEgui's
// old choice), else the desktop size, and write them to MGE.ini. From then on MGE.ini is the only source.
static void seedScreenSize() {
    if (Configuration.ScreenWidth > 0 && Configuration.ScreenHeight > 0) {
        LOG::logline(">> [registry] window %dx%d from MGE.ini", Configuration.ScreenWidth, Configuration.ScreenHeight);
        return;
    }
    DWORD w = 0, h = 0, cb = sizeof(DWORD);
    const char* from = "the registry";
    const char* key = "Software\\Bethesda Softworks\\Morrowind";
    if (RegGetValueA(HKEY_LOCAL_MACHINE, key, "Screen Width", RRF_RT_REG_DWORD, nullptr, &w, &cb) != ERROR_SUCCESS) { w = 0; }
    cb = sizeof(DWORD);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, key, "Screen Height", RRF_RT_REG_DWORD, nullptr, &h, &cb) != ERROR_SUCCESS) { h = 0; }
    // A game whose launcher was never opened has 640x480 there: not a choice anyone made.
    const DWORD sw = (DWORD)GetSystemMetrics(SM_CXSCREEN), sh = (DWORD)GetSystemMetrics(SM_CYSCREEN);
    if (w < 1024 || h < 768 || w > sw || h > sh) {
        w = sw;
        h = sh;
        from = "the desktop";
    }
    Configuration.ScreenWidth = (int)w;
    Configuration.ScreenHeight = (int)h;
    const bool saved = Configuration.SaveScreenSize();
    LOG::logline(">> [registry] MGE.ini had no window size: %ux%u seeded from %s%s", w, h, from,
                 saved ? "" : " (MGE.ini NOT WRITTEN)");
}

// Point one of Morrowind.exe's import slots (`dll` as its import table names it) at a hook. By NAME when the import has its
// name table, else by matching the bound address. Returns the original target.
static void* patchImport(const char* dll, const char* func, void* hook) {
    auto base = (BYTE*)GetModuleHandleA(nullptr);
    auto dos = (IMAGE_DOS_HEADER*)base;
    auto nt = (IMAGE_NT_HEADERS*)(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) { return nullptr; }
    const void* target = (const void*)GetProcAddress(GetModuleHandleA(dll), func);
    for (auto imp = (IMAGE_IMPORT_DESCRIPTOR*)(base + dir.VirtualAddress); imp->Name; ++imp) {
        if (_stricmp((const char*)(base + imp->Name), dll) != 0) { continue; }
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

static void hookRegistry() {
    s_realQuery = (RegQueryValueExA_t)patchImport("ADVAPI32.dll", "RegQueryValueExA", (void*)&hookRegQueryValueExA);
    s_realSet   = (RegSetValueExA_t)patchImport("ADVAPI32.dll", "RegSetValueExA", (void*)&hookRegSetValueExA);
    if (!s_realQuery || !s_realSet) {
        // Restore whichever half landed: a query hook without its set partner (or vice versa) would
        // split gamma between two stores, the exact bug this exists to remove.
        if (s_realQuery) { patchImport("ADVAPI32.dll", "RegQueryValueExA", (void*)s_realQuery); s_realQuery = nullptr; }
        if (s_realSet)   { patchImport("ADVAPI32.dll", "RegSetValueExA",   (void*)s_realSet);   s_realSet = nullptr; }
        LOG::logline("!! [registry] could not hook Morrowind's registry imports — gamma and the window size stay in the registry");
        return;
    }
}

// ─── WHAT WE NEED OF Morrowind.ini, ANSWERED FROM MEMORY ────────────────────────────────────
//
// The player's Morrowind.ini is never written. Two things in it have to be ours while we draw: the lamps' falloff the
// renderer is balanced against (a fresh install holds vanilla's linear 3, made for per-vertex light), and the engine's
// own frame limiter out of the way of ours (framePaceWait). Morrowind asks for them with GetPrivateProfile*.
struct IniAnswer { const char* section; const char* key; const char* value; };
static const IniAnswer kMwIni[] = {
    { "LightAttenuation", "UseConstant", "1" },   { "LightAttenuation", "ConstantValue", "0.36" },
    { "LightAttenuation", "UseLinear", "1" },     { "LightAttenuation", "LinearMethod", "1" },
    { "LightAttenuation", "LinearValue", "0" },   { "LightAttenuation", "LinearRadiusMult", "1.0" },
    { "LightAttenuation", "UseQuadratic", "1" },  { "LightAttenuation", "QuadraticMethod", "2" },
    { "LightAttenuation", "QuadraticValue", "3.25" }, { "LightAttenuation", "QuadraticRadiusMult", "1.0" },
    { "LightAttenuation", "OutQuadInLin", "0" },
    { "General", "Max FPS", "1000" },
};
typedef UINT  (WINAPI *GetIniInt_t)(LPCSTR, LPCSTR, INT, LPCSTR);
typedef DWORD (WINAPI *GetIniStr_t)(LPCSTR, LPCSTR, LPCSTR, LPSTR, DWORD, LPCSTR);
static GetIniInt_t s_realIniInt = nullptr;
static GetIniStr_t s_realIniStr = nullptr;

static const char* iniAnswer(LPCSTR section, LPCSTR key) {
    if (!section || !key) { return nullptr; }
    for (const IniAnswer& a : kMwIni) {
        if (_stricmp(section, a.section) == 0 && _stricmp(key, a.key) == 0) {
            LOG::logline(">> [mwini] [%s] %s = %s (answered, the file is not touched)", section, key, a.value);
            return a.value;
        }
    }
    return nullptr;
}

static UINT WINAPI hookIniInt(LPCSTR section, LPCSTR key, INT def, LPCSTR file) {
    if (const char* v = iniAnswer(section, key)) { return (UINT)std::atoi(v); }
    return s_realIniInt(section, key, def, file);
}

static DWORD WINAPI hookIniStr(LPCSTR section, LPCSTR key, LPCSTR def, LPSTR out, DWORD cb, LPCSTR file) {
    const char* v = iniAnswer(section, key);
    if (!v || !out || cb == 0) { return s_realIniStr(section, key, def, out, cb, file); }
    strncpy_s(out, cb, v, _TRUNCATE);
    return (DWORD)std::strlen(out);
}

static void hookMorrowindIni() {
    s_realIniInt = (GetIniInt_t)patchImport("KERNEL32.dll", "GetPrivateProfileIntA", (void*)&hookIniInt);
    s_realIniStr = (GetIniStr_t)patchImport("KERNEL32.dll", "GetPrivateProfileStringA", (void*)&hookIniStr);
    if (!s_realIniInt || !s_realIniStr) {
        LOG::logline("!! [mwini] could not hook Morrowind's ini reads: lamps fall off as Morrowind.ini says");
    }
}

void MWInitPatch::patch() {
    auto mwBridge = MWBridge::get();

    seedScreenSize();
    Configuration.MatchScreen();
    hookRegistry();
    if (!(Configuration.MGEFlags & MGE_DISABLED)) { hookMorrowindIni(); }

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
