
#include "support/xespaths.h"
#include "mge/configuration.h"
#include "mge/mgeversion.h"
#include "mge/mwinitpatch.h"
#include "mwse/mgebridge.h"
#include "support/winheader.h"
#include "support/log.h"

#include <cstdio>
#include <cstdlib>



extern void* CreateD3DWrapper(UINT);
extern void* CreateInputWrapper(void*);

static FARPROC getProc1(const char* lib, const char* funcname);
static void setDPIScalingAware();
static void applyRenderMode();

static const char* welcomeMessage = XE_VERSION_STRING;
static bool isMW;

// Request the high-performance GPU on hybrid (Optimus / PowerXpress) systems.
// Morrowind.exe doesn't trigger the auto-switch, so the driver scans our wrapper
// DLL's exports for these symbols at device creation time. (Same mechanism dxvk,
// ReShade, and ENB rely on. dllexport coexists with the /DEF export list.)
extern "C" {
    __declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}



extern "C" BOOL _stdcall DllMain(HANDLE hModule, DWORD reason, void* unused) {
    if (reason != DLL_PROCESS_ATTACH) {
        return true;
    }

    // Check if MW is in-process, avoid hooking the CS
    isMW = bool(GetModuleHandle("Morrowind.exe"));

    if (isMW) {
        LOG::open(XES_DIR "mgexes.log");
        LOG::logline(welcomeMessage);

        setDPIScalingAware();

        if (!Configuration.LoadSettings()) {
            LOG::logline("Error: MGE XES is not configured. MGE XES will be disabled for this session.");
            isMW = false;
            return true;
        }

        if (Configuration.MGEFlags & MGE_DISABLED) {
            // Signal that DirectX proxies should not load
            isMW = false;
        }

        if (isMW) {
            applyRenderMode();
        }

        // Early startup patches
        MWInitPatch::patch();

        if (~Configuration.MGEFlags & MWSE_DISABLED) {
            // Load MWSE dll, it injects by itself
            HMODULE dll = LoadLibraryA("MWSE.dll");

            if (dll) {
                if ((~Configuration.MGEFlags & MGE_DISABLED) && !Configuration.OnlyProxyD3D8To9) {
                    // MWSE-MGE integration
                    MWSE_MGEPlugin::init(dll);
                }
                LOG::logline("MWSE.dll injected.");
            } else {
                LOG::logline("MWSE.dll failed to load.");
            }
        } else {
            LOG::logline("MWSE is disabled.");
        }
    }

    // CS/CSSE handling lives in the d3d8.dll shim; mgecore never loads in the CS.

    return true;
}



extern "C" void* _stdcall FakeDirect3DCreate(UINT version) {
    // Wrap Morrowind only, not TESCS
    if (isMW) {
        return CreateD3DWrapper(version);
    } else {
        // Use system D3D8
        typedef void* (_stdcall * D3DProc) (UINT);
        D3DProc func = (D3DProc)getProc1("d3d8.dll", "Direct3DCreate8");
        return (func)(version);
    }
}

extern "C" HRESULT _stdcall FakeDirectInputCreate(HINSTANCE a, DWORD b, REFIID c, void** d, void* e) {
    typedef HRESULT (_stdcall * DInputProc) (HINSTANCE, DWORD, REFIID, void**, void*);
    DInputProc func = (DInputProc)getProc1("dinput8.dll", "DirectInput8Create");

    void* dinput = 0;
    HRESULT hr = (func)(a, b, c, &dinput, e);

    if (hr == S_OK) {
        if (isMW) {
            *d = CreateInputWrapper(dinput);
        } else {
            *d = dinput;
        }
    }

    return hr;
}


FARPROC getProc1(const char* lib, const char* funcname) {
    // Get the address of a single function from a dll
    char syspath[MAX_PATH], path[MAX_PATH];
    GetSystemDirectoryA(syspath, sizeof(syspath));

    int str_sz = std::snprintf(path, sizeof(path), "%s\\%s", syspath, lib);
    if (str_sz >= sizeof(path)) {
        return NULL;
    }

    HMODULE dll = LoadLibraryA(path);
    if (dll == NULL) {
        return NULL;
    }

    return GetProcAddress(dll, funcname);
}

void setDPIScalingAware() {
    // Prevent DPI scaling from affecting chosen window size
    typedef BOOL (WINAPI * dpiProc)();
    dpiProc SetProcessDPIAware = (dpiProc)getProc1("user32.dll", "SetProcessDPIAware");

    if (SetProcessDPIAware) {
        SetProcessDPIAware();
    }
}

// MGE.ini [Global Graphics] Render Mode -> the process environment, before anything reads it or spawns the host (which
// inherits it: forgerender.cpp reads MGE_D3D11_PRESENT). Takeover = MGE_HOST_UI=1 + MGE_D3D11_PRESENT=1 (the host draws
// the UI, Morrowind's process presents through D3D11, d3d11present.h). A variable already in the environment wins, so a
// dev launcher can still A/B. _putenv_s updates the CRT copy (std::getenv readers) and the Win32 block (children).
// Takeover also keeps the picture alive while Morrowind loads (MGE_KEEPALIVE=1: fly-by, loading pictures).
// Wine / Proton has no takeover path yet: there Takeover falls back to the composite; the same variables set by hand still win.
static void applyRenderMode() {
    const bool wine = GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_get_version") != nullptr;
    const bool takeover = Configuration.RenderMode == RENDER_MODE_TAKEOVER && !wine;
    if (takeover) {
        static const char* const kVars[] = { "MGE_HOST_UI", "MGE_D3D11_PRESENT" };
        for (const char* name : kVars) {
            char v[8] = {};
            if (GetEnvironmentVariableA(name, v, sizeof(v)) == 0) {
                _putenv_s(name, "1");
            } else {
                LOG::logline("Render Mode: %s=%s from the environment (overrides MGE.ini)", name, v);
            }
        }
        char ui[8] = {}, ka[8] = {};
        GetEnvironmentVariableA("MGE_HOST_UI", ui, sizeof(ui));
        if (ui[0] == '1' && GetEnvironmentVariableA("MGE_KEEPALIVE", ka, sizeof(ka)) == 0) { _putenv_s("MGE_KEEPALIVE", "1"); }
    }
    LOG::logline("Render Mode: %s", takeover ? "Takeover (D3D11 present)" : wine ? "Composite (Wine: no takeover path yet)" : "Composite (dev A/B, F11)");
}
