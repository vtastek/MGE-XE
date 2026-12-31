
#include "../support/xespaths.h"
#include "mgedirect3d8.h"
#include "mge/configuration.h"
#include "proxydx/devicelock.h"
#include "support/log.h"


typedef IDirect3D9* (_stdcall* D3DProc9)(UINT);
typedef HRESULT (_stdcall* D3DProc9Ex)(UINT, IDirect3D9Ex**);



static const UINT MorrowindRequiredD3DVersion = 120;

void* CreateD3DWrapper(UINT version) {
    // Routing: MW's MAIN device runs on DXVK, renamed d3d9_dxvk.dll in the game dir. DXVK
    // is Vulkan-backed, so it pays no native-D3D9 cold-init stall, and — crucially — it
    // exposes ID3D9VkInteropDevice, which the present seam uses to import the Forge host's
    // shared D3D12 render target straight into DXVK's own VkDevice (see renderprocess.cpp).
    // The D3D11 takeover needs no interop (renderprocess.cpp lazyInit): env MGE_D3D9_NATIVE=1 runs MW's device on the
    // system's own D3D9 for the DXVK-vs-native A/B (step 3). The composite cannot run without DXVK.
    HMODULE d3ddll = nullptr;
    char nat[4] = {};
    if (GetEnvironmentVariableA("MGE_D3D9_NATIVE", nat, sizeof(nat)) > 0 && nat[0] == '1') {
        char path[MAX_PATH] = {};
        const UINT n = GetSystemDirectoryA(path, MAX_PATH);
        if (n > 0 && n + 10 < MAX_PATH) {
            strcat_s(path, "\\d3d9.dll");
            d3ddll = LoadLibraryA(path);
        }
        LOG::logline(">> [routing] MGE_D3D9_NATIVE=1: MW's device on the system d3d9.dll (%s)", d3ddll ? "loaded" : "FAILED");
    }
    if (!d3ddll) {
        // DXVK's log files beside ours, not in the game folder.
        if (GetEnvironmentVariableA("DXVK_LOG_PATH", nullptr, 0) == 0) { SetEnvironmentVariableA("DXVK_LOG_PATH", "mgexes"); }
        d3ddll = LoadLibrary(XES_DIR "d3d9_dxvk.dll");
    }
    if (!d3ddll) {
        LOG::logline("!! [routing] d3d9_dxvk.dll not found; using system d3d9.dll (native, no DXVK interop seam)");
        d3ddll = LoadLibrary("d3d9.dll");
    }

    IDirect3D9* d3d = nullptr;

    // Present seam: create a D3D9Ex factory so MW's main device is a D3D9Ex device.
    // If the Ex factory is unavailable we fall through to plain D3D9.
    if (g_useD3D9Ex) {
        D3DProc9Ex func9Ex = (D3DProc9Ex)GetProcAddress(d3ddll, "Direct3DCreate9Ex");
        IDirect3D9Ex* d3dEx = nullptr;
        if (func9Ex && SUCCEEDED(func9Ex(D3D_SDK_VERSION, &d3dEx)) && d3dEx) {
            d3d = d3dEx;   // IDirect3D9Ex derives from IDirect3D9
            LOG::logline(">> [seam] Direct3DCreate9Ex OK (DXVK D3D9Ex main device)");
        } else {
            LOG::logline("!! [seam] Direct3DCreate9Ex unavailable; disabling D3D9Ex seam path for this run");
            g_useD3D9Ex = false;
        }
    }

    if (!d3d) {
        D3DProc9 func9 = (D3DProc9)GetProcAddress(d3ddll, "Direct3DCreate9");
        d3d = func9(D3D_SDK_VERSION);
    }

    if (!Configuration.OnlyProxyD3D8To9) {
        return new MGEProxyD3D(d3d);
    }
    else {
        LOG::logline(">> Using D3D8To9 proxy mode");
        return new ProxyD3D(d3d, MorrowindRequiredD3DVersion);
    }
}
