
#include "../support/xespaths.h"
#include "proxydx/d3d8header.h"
#include "proxydx/devicelock.h"
#include "support/log.h"
#include "configuration.h"
#include "distantland.h"
#include "distantshader.h"
#include "dlformat.h"
#include "postshaders.h"
#include "morrowindbsa.h"
#include "enginecull.h"
#include "mwbridge.h"
#include "mgeversion.h"
#include "scenegraph_geometry_cache.h"
#include "statusoverlay.h"
#include "renderprocess.h"
#include "ipc/dlshare.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>



using std::string;
using std::string_view;
using std::vector;

bool DistantLand::ready = false;
bool DistantLand::isRenderCached = false;
bool DistantLand::isPPLActive = false;
bool DistantLand::earlyWalkedCache = false;
bool DistantLand::earlyForgeKickoff = false;
bool DistantLand::menuFreeze = false;
// Branch A (lead-in shrink): boot HOST-CULL-ONLY. The host's two-phase Hi-Z GPU cull owns
// occlusion, which lets frameSetupEarly skip the ~1.4ms main-thread MSOC classify entirely —
// the single largest serial item between MW's physics and the produce kick. VK_SCROLL flips
// back to the MSOC path for the A/B.
//
// ROUTE A MEASUREMENT (2026-07-20): booted OFF to price the other side of that trade. Skipping
// the classify does save its ~1.4ms, but the classify is also our DISCOVERY feed: without it
// liveDrawBuild is forced false (distantland.cpp) and onFrameReady runs the full refresh walk
// — measured at 7.05ms over 12,572 entries ([fse] walk=, [gc] visited=). We were re-walking the
// scene to rediscover what MW's own CullShow traversal already enumerated. Trading 1.4 for 7 is
// the wrong direction; this flip measures the other side. See tasks/cache-walk-offthread.md.
bool DistantLand::hostCullOnly = false;
// MW-ONLY-UI: boot OFF. Suppressing landscape has no visible cost, but its frame-time payoff was
// never isolated, and the whole suppression line measured only ~0.75ms while costing smoke and
// sorted alpha (tasks/forge-world-particles.md) — not enough to justify shipping an engine-state
// change by default. Opt in per root from the Forge Dev imgui panel.
int  DistantLand::mwWorldSuppress = 0;
int  DistantLand::debugOverlayCycle = 0;

IDirect3DDevice9* DistantLand::device;
ID3DXEffect* DistantLand::effect;
ID3DXEffectPool* DistantLand::effectPool;
IDirect3DVertexDeclaration9* DistantLand::LandDecl;
IDirect3DVertexDeclaration9* DistantLand::StaticDecl;


IPC::Client DistantLand::ipcClient;
std::vector<DistantLand::DynamicVisGroup> DistantLand::dynamicVisGroups;
void* DistantLand::lastDistantVisCell;
bool DistantLand::isDistantLandLoaded = false;


IPC::VecView<IPC::DynVisFlag> DistantLand::dynVisFlagsShared;

IPC::VecId DistantLand::dynVisFlagsSharedId = IPC::InvalidVector;
IPC::VecView<IPC::NearRefWire> DistantLand::nearRefsShared;
IPC::VecId DistantLand::nearRefsSharedId = IPC::InvalidVector;
std::uint32_t DistantLand::nearRefsVersion = 0;

unsigned DistantLand::recordMWCount = 0;

IDirect3DTexture9* DistantLand::texWorldColour, *DistantLand::texWorldNormals, *DistantLand::texWorldDetail;
IDirect3DTexture9* DistantLand::texMenuCache;


D3DXMATRIX DistantLand::mwView, DistantLand::mwProj;
D3DXMATRIX DistantLand::smView[2], DistantLand::smProj[2];
D3DXMATRIX DistantLand::smViewproj[2];
D3DXVECTOR4 DistantLand::eyeVec, DistantLand::eyePos;
D3DXVECTOR4 DistantLand::sunVec, DistantLand::sunPos;
float DistantLand::sunVis;
RGBVECTOR DistantLand::sunCol, DistantLand::sunAmb, DistantLand::ambCol;
RGBVECTOR DistantLand::nearFogCol, DistantLand::horizonCol;
RGBVECTOR DistantLand::atmOutscatter(0.07, 0.36, 0.76);
RGBVECTOR DistantLand::atmInscatter(0.25, 0.38, 0.48);
D3DXVECTOR4 DistantLand::atmSkylightScatter(0.4456, 0.6194, 1.0, 0.44);
float DistantLand::fogStart, DistantLand::fogEnd;
float DistantLand::fogExpStart, DistantLand::fogExpDivisor;
float DistantLand::fogNearStart, DistantLand::fogNearEnd;
float DistantLand::nearViewRange;
float DistantLand::windScaling, DistantLand::niceWeather;
float DistantLand::lightSunMult, DistantLand::lightAmbMult;

D3DXHANDLE DistantLand::ehRcpRes;
D3DXHANDLE DistantLand::ehShadowRcpRes;
D3DXHANDLE DistantLand::ehWorld;
D3DXHANDLE DistantLand::ehView;
D3DXHANDLE DistantLand::ehProj;
D3DXHANDLE DistantLand::ehShadowViewproj;
D3DXHANDLE DistantLand::ehVertexBlendState;
D3DXHANDLE DistantLand::ehVertexBlendPalette;
D3DXHANDLE DistantLand::ehBoneMatrices;
D3DXHANDLE DistantLand::ehAlphaRef;
D3DXHANDLE DistantLand::ehMaterialAlpha;
D3DXHANDLE DistantLand::ehHasAlpha;
D3DXHANDLE DistantLand::ehHasBones;
D3DXHANDLE DistantLand::ehHasVCol;
D3DXHANDLE DistantLand::ehTex0;
D3DXHANDLE DistantLand::ehTex1;
D3DXHANDLE DistantLand::ehTex2;
D3DXHANDLE DistantLand::ehTex3;
D3DXHANDLE DistantLand::ehTex4;
D3DXHANDLE DistantLand::ehTex5;
D3DXHANDLE DistantLand::ehEyePos;
D3DXHANDLE DistantLand::ehFootPos;
D3DXHANDLE DistantLand::ehSunCol;
D3DXHANDLE DistantLand::ehSunAmb;
D3DXHANDLE DistantLand::ehSunVec;
D3DXHANDLE DistantLand::ehSunVecView;
D3DXHANDLE DistantLand::ehSunPos;
D3DXHANDLE DistantLand::ehSunVis;
D3DXHANDLE DistantLand::ehOutscatter;
D3DXHANDLE DistantLand::ehInscatter;
D3DXHANDLE DistantLand::ehSkyScatterFar;
D3DXHANDLE DistantLand::ehSkyCol;
D3DXHANDLE DistantLand::ehFogColNear;
D3DXHANDLE DistantLand::ehFogColFar;
D3DXHANDLE DistantLand::ehFogStart;
D3DXHANDLE DistantLand::ehFogRange;
D3DXHANDLE DistantLand::ehFogNearStart;
D3DXHANDLE DistantLand::ehFogNearRange;
D3DXHANDLE DistantLand::ehNearViewRange;
D3DXHANDLE DistantLand::ehStaticNearCull;
D3DXHANDLE DistantLand::ehLandNearCull;
D3DXHANDLE DistantLand::ehLightData, DistantLand::ehLightDataParams, DistantLand::ehLightIndices, DistantLand::ehTexLightView;
D3DXHANDLE DistantLand::ehWindVec;
D3DXHANDLE DistantLand::ehNiceWeather;
D3DXHANDLE DistantLand::ehTime;
std::function<void(IDirect3DSurface9*)> DistantLand::captureScreenHandler = nullptr;
bool DistantLand::captureScreenWithUI;


struct MeshResources {
    IDirect3DVertexBuffer9* vb;
    IDirect3DIndexBuffer9* ib;
    IDirect3DTexture9* tex;

    MeshResources(IDirect3DVertexBuffer9* _vb, IDirect3DIndexBuffer9* _ib, IDirect3DTexture9* _tex) : vb(_vb), ib(_ib), tex(_tex) {}
};
static vector<MeshResources> meshCollectionLand;
static vector<MeshResources> meshCollectionStatics;


// World mesh vertex declaration
const D3DVERTEXELEMENT9 LandElem[] = {
    {0, 0,  D3DDECLTYPE_FLOAT3,  D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
    {0, 12, D3DDECLTYPE_SHORT2N, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_TEXCOORD, 0},
    D3DDECL_END()
};

// Distant static vertex declaration
const D3DVERTEXELEMENT9 StaticElem[] = {
    {0, 0,  D3DDECLTYPE_FLOAT16_4, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
    {0, 8,  D3DDECLTYPE_UBYTE4N,   D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_NORMAL,   0},
    {0, 12, D3DDECLTYPE_D3DCOLOR,  D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_COLOR,    0},
    {0, 16, D3DDECLTYPE_FLOAT16_2, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_TEXCOORD, 0},
    D3DDECL_END()
};




// The discovery sink. Fired by MGE's absorbed CullShow traversal (enginecull.cpp)
// once it has the engine's current-frame drawn set and before any display() calls.
// Stores it for buildFrustumVisibleSet to consume this frame.
static void __cdecl onVisibleGeom(void* const* shapes, const float* /*boundsXYZR*/, int count) {
    DistantLand::updateVisibleSet(shapes, count);
}

bool DistantLand::init() {
    if (ready) {
        return true;
    }
    if (!device) {
        return false;
    }

    LOG::logline(">> Starting Distant Land init at %.1f ms since launch", LOG::sinceLaunchMs());
    // [startup] timeline: each stage's own ms and where it ends on the since-launch clock, so
    // startup work can be priced before it is retired (tasks/startup-time.md).
    double tStage = LOG::sinceLaunchMs();
    const double tInit0 = tStage;
    auto stage = [&tStage](const char* name) {
        const double t = LOG::sinceLaunchMs();
        LOG::logline(">> [startup] %-24s %8.1f ms  (at %8.1f ms since launch)", name, t - tStage, t);
        tStage = t;
    };
    LOG::logline(">> [startup] DL init begins at %.1f ms since launch", tInit0);
    MGE::GeometryCache::init(device);
    BSA::init();
    stage("cache + BSA");

    // A resolution change in the D3D11 takeover keeps the running host (RenderProcess::keepHostForNewDevice): its
    // process, shared vecs, distant statics and resident distant land all stay, so no restart, no re-send, no
    // prewarm; RenderProcess::init re-attaches the seam to this device.
    const bool keepHost = Configuration.UseSharedMemory && RenderProcess::keepHostForNewDevice(device);
    if (keepHost) {
        RenderProcess::init(&ipcClient, device);
    } else if (Configuration.UseSharedMemory && !initIpc()) {
        return false;
    }
    stage(keepHost ? "IPC + render process (host kept)" : "IPC + render process");

    if (!initShader()) {
        return false;
    }
    stage("DL effect");

    if (!FixedFunctionShader::init(device, effectPool)) {
        return false;
    }
    stage("FFE shaders");

    if (!PostShaders::init(device)) {
        return false;
    }
    stage("post shaders");

    if (!initLandscape()) {
        return false;
    }
    stage("landscape");

    if (!initDistantStaticsClient(keepHost)) {
        return false;
    }
    stage("distant statics");

    // S1 (tasks/startup-time.md): the host's distant-land residency (~3.1 s) loads NOW, while MW
    // loads the save, instead of inside the first exterior frame. This is the client's last init
    // RPC; the host acknowledges before it starts, so nothing here waits on it.
    if (RenderProcess::wantsGeometryCapture() && !keepHost) {
        ipcClient.dlPrewarm();
        LOG::logline(">> [startup] host DL prewarm sent at %.1f ms since launch", LOG::sinceLaunchMs());
    }


    // MSOC retirement D2/D3/D5: MGE owns the CullShow traversal that produces the
    // engine-driven discovery feed (tasks/msoc-detour-absorb.md). The visible-geom
    // callback fires at BeginScene(0) with the engine's current-frame drawn set,
    // which buildFrustumVisibleSet consumes as the engine-classified cache set.
    // Runs after the rest of distant-land is wired up so install()'s banner lands
    // next to the other distant-land init lines in mgexes.log; install() refuses
    // whenever msoc.dll is present at all (two detours on one 5-byte prologue is
    // unrecoverable), which then leaves the frustum-only fallback standing.
    MGE::EngineCull::setVisibleGeomCallback(onVisibleGeom);
    MGE::EngineCull::install();

    MWBridge::get()->patchResolveDuringInit(&resolveDynamicVisGroups);
    stage("engine cull + patches");
    LOG::logline(">> [startup] DL init total %.1f ms", tStage - tInit0);

    LOG::logline("<< Completed Distant Land init");
    ready = true;
    isRenderCached = false;
    return true;
}

bool DistantLand::initIpc() {
    if (!IPC::initImports()) {
        LOG::logline("!! Disabling shared memory because required memory mapping APIs are not available");
        Configuration.UseSharedMemory = false;
        // we'll return success so we can continue on the non-IPC path
        return true;
    }

    if (!ipcClient.startServer(XES_DIR XES_HOST ".exe")) {
        return false;
    }

    // allocate shared vectors that will be reused for the duration of the program
    // S4b: two 200k-RenderMesh shared vectors were allocated here, for the distant-land
    // and distant-statics visible sets. Both consumers are gone (the host owns distant
    // land and statics); the land one was never even filled — nothing requested VIS_LAND.

    // S4: a MaxGrassElements RenderMesh vector was allocated here, kept fully resident so
    // the grass instance VB could be built without copying. MGE no longer renders grass.

    // S3: a 4th 200k-RenderMesh shared vector (visExtraShared) was allocated here for
    // the water-reflection statics query. Nothing fills or reads it now.

    auto maybeDynVisVec = ipcClient.allocVecBlocking<IPC::DynVisFlag>(1, 1000, 1);
    if (!maybeDynVisVec.has_value()) {
        return false;
    }
    auto& dynVisVec = maybeDynVisVec.value();
    dynVisFlagsSharedId = dynVisVec.id();
    dynVisFlagsShared = dynVisVec;

    // Near/far handover: the held-reference list (scanNearRefs). A dense 3x3 of Tamriel Rebuilt runs
    // to a few thousand reference roots; 16k is the ceiling, sent whole only when the set changes.
    // ⚠ The vec reserves maxElements * windowBYTES (vec.cpp), not maxElements * elementBytes: a 64 KB
    // window (4096 of these) at 16k elements is a 1 GB host-side RESERVATION (committed as used; the
    // client maps one window at a time). 64k elements overflowed the 32-bit byte count and the host
    // failed to map the vec, stalling the channel.
    auto maybeNearRefs = ipcClient.allocVecBlocking<IPC::NearRefWire>(4096, 16384, 4096);
    if (!maybeNearRefs.has_value()) {
        return false;
    }
    nearRefsSharedId = maybeNearRefs.value().id();
    nearRefsShared = maybeNearRefs.value();

    // D5: a 192KB single-window chunk vec was allocated here to ship msoc's occlusion
    // mask blob to the host. It was never written — no caller ever passed its VecId to
    // getVisibleMeshesAllRanges — and the host-side filter it fed is gone with it.

    // Present-seam: bring up the out-of-process Forge D3D12 renderer + the DXVK
    // Vulkan-interop seam that imports its shared render target
    // (gated by Configuration.UseRenderProcess; no-op otherwise). Runs here, under the
    // "...MGE XES..." loading bar, so the cold bring-up hides behind the bar instead of
    // stalling the first menu present. DistantLand::device is set at startup.
    RenderProcess::init(&ipcClient, DistantLand::device);

    return true;
}

bool DistantLand::reloadShaders() {
    LOG::logline(">> Distant Land reloading");
    if (!initShader()) {
        return false;
    }

    FixedFunctionShader::release();
    if (!FixedFunctionShader::init(device, effectPool)) {
        return false;
    }

    return true;
}

static const string shaderCoreModPrefix = "XE Mod";
static const string pathCoreShaders = XES_DIR "shaders\\core\\";
static const string pathCoreMods = XES_DIR "shaders\\core-mods\\";

struct CoreModInclude : public ID3DXInclude {
    vector<string> modsFound;
    std::optional<string> testSingleMod;

    STDMETHOD(Open)(D3DXINCLUDE_TYPE IncludeType, LPCSTR pFileName, LPCVOID pParentData, LPCVOID *ppData, UINT *pBytes) {
        string filename(pFileName), shaderPath = filename;
        bool isMod = false;
        char *buffer = nullptr;
        HANDLE h;

        // Check if it uses the core shader path prefix, if not, add the prefix
        if (filename.compare(0, pathCoreShaders.length(), pathCoreShaders) != 0) {
            shaderPath = pathCoreShaders + filename;
        }

        if (!testSingleMod) {
            // Check if this file is moddable, and if a core-mod exists, use its path
            if (filename.substr(0, shaderCoreModPrefix.length()) == shaderCoreModPrefix) {
                string modShaderPath = pathCoreMods + filename;
                if (GetFileAttributes(modShaderPath.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    isMod = true;
                    shaderPath = modShaderPath;
                }
            }
        }
        else {
            // Only load the specified mod for testing, ignoring others
            if (testSingleMod.value() == filename) {
                isMod = true;
                shaderPath = pathCoreMods + filename;
            }
        }

        // Read file contents for the effect compiler
        h = CreateFile(shaderPath.c_str(), GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD bytesRead, bufferSize = GetFileSize(h, NULL);

            buffer = new char[bufferSize];
            ReadFile(h, buffer, bufferSize, &bytesRead, 0);
            CloseHandle(h);

            if (isMod) {
                modsFound.push_back(filename);
            }

            *ppData = buffer;
            *pBytes = bufferSize;
            return S_OK;
        }
        return E_FAIL;
    }

    STDMETHOD(Close)(LPCVOID pData) {
        char *buffer = (char*)(pData);
        delete [] buffer;
        return S_OK;
    }
};

static void logShaderError(ID3DXBuffer* errors) {
    if (errors) {
        LOG::write("!! Shader compile errors:\n");
        LOG::write(reinterpret_cast<const char*>(errors->GetBufferPointer()));
        LOG::write("\n");
        errors->Release();
    }
    LOG::flush();
}

static bool createCoreEffectWithMods(const char *name, IDirect3DDevice9* device, vector<D3DXMACRO>& features, ID3DXEffectPool *effectPool, ID3DXEffect **pEffect, bool reportMods) {
    string path = pathCoreShaders + name;
    ID3DXBuffer* errors;
    CoreModInclude includer;
    HRESULT hr;

    // Attempt to compile with core mods first
    hr = D3DXCreateEffectFromFile(device, path.c_str(), &*features.begin(), &includer, D3DXSHADER_OPTIMIZATION_LEVEL3|D3DXFX_LARGEADDRESSAWARE, effectPool, pEffect, &errors);
    if (hr == D3D_OK) {
        if (reportMods) {
            for (auto& m : includer.modsFound) {
                LOG::logline("-- Using core mod %s", m.c_str());
            }
        }
        return true;
    } else {
        LOG::logline("!! Core shader %s failed to compile with core-mods. All core-mods are disabled. Checking for errors...", name);
        StatusOverlay::setStatus("Shader core mod error. Core mods are disabled for this session. Check mgexes.log for error details.", StatusOverlay::PriorityError);
        if (errors) {
            errors->Release();
        }
    }

    // Individually test each core mod for errors
    auto modsFound = includer.modsFound;
    for(const auto& mod : modsFound) {
        ID3DXEffect *testEffect;
        includer.testSingleMod = mod;

        hr = D3DXCreateEffectFromFile(device, path.c_str(), &*features.begin(), &includer, D3DXSHADER_OPTIMIZATION_LEVEL0|D3DXFX_LARGEADDRESSAWARE, effectPool, &testEffect, &errors);
        if (hr == D3D_OK) {
            testEffect->Release();
        }
        else {
            LOG::logline("!! Shader core mod %s%s failed to compile. Disable or remove it until it is fixed.", pathCoreMods.c_str(), mod.c_str());
            logShaderError(errors);
        }
    }

    // Fallback to compiling without core mods
    hr = D3DXCreateEffectFromFile(device, path.c_str(), &*features.begin(), 0, D3DXSHADER_OPTIMIZATION_LEVEL3|D3DXFX_LARGEADDRESSAWARE, effectPool, pEffect, &errors);
    if (hr == D3D_OK) {
        return true;
    } else {
        LOG::logline("!! Core shader %s failed to compile. Do not replace core shaders. Reinstall MGE XES.", name);
        logShaderError(errors);
    }
    return false;
}

static const D3DXMACRO macroExpFog = { "USE_EXPFOG", "" };
static const D3DXMACRO macroScattering = { "USE_SCATTERING", "" };
static const D3DXMACRO macroFilterReflection = { "FILTER_WATER_REFLECTION", "" };
static const D3DXMACRO macroDynamicRipples = { "DYNAMIC_RIPPLES", "" };
static const D3DXMACRO macroWaterFlowMap = { "WATER_FLOW_MAP", "" };
static const D3DXMACRO macroWaterLodMesh = { "WATER_LOD_MESH", "" };
static const D3DXMACRO macroWaterFoam = { "WATER_FOAM", "" };
static const D3DXMACRO macroTerminator = { 0, 0 };

bool DistantLand::initShader() {
    vector<D3DXMACRO> features;
    HRESULT hr;

    // Disable exponential fog if distant land is initially off
    if (~Configuration.MGEFlags & USE_DISTANT_LAND) {
        Configuration.MGEFlags &= ~(EXP_FOG | USE_ATM_SCATTER);
    }

    // Set shader defines corresponding to required features
    if (Configuration.MGEFlags & EXP_FOG) {
        features.push_back(macroExpFog);

        // Requires exp. fog
        if (Configuration.MGEFlags & USE_ATM_SCATTER) {
            features.push_back(macroScattering);
        }
    }
    if (Configuration.MGEFlags & BLUR_REFLECTIONS) {
        features.push_back(macroFilterReflection);
    }
    if (Configuration.MGEFlags & DYNAMIC_RIPPLES) {
        features.push_back(macroDynamicRipples);
    }
    if (Configuration.UseWaterFlowMap) {
        features.push_back(macroWaterFlowMap);
        // 3D waves are meaningless without the flow direction, so the world-snapped
        // LOD mesh + flow-steered crest displacement rides the same gate.
        features.push_back(macroWaterLodMesh);
        // World-anchored hybrid particle foam: the flow map IS the foam sim's velocity
        // field, so the foam rides the same gate. The sim only runs when DYNAMIC_RIPPLES
        // is also active (it reuses the wave-sim fullscreen quad); the shader sample is a
        // harmless no-op (texFoam stays cleared) otherwise.
        features.push_back(macroWaterFoam);
    }
    features.push_back(macroTerminator);

    if (!effectPool) {
        hr = D3DXCreateEffectPool(&effectPool);
        if (hr != D3D_OK) {
            LOG::logline("!! Effect pool creation failure");
            return false;
        }
    }

    // The shared-uniform carrier (tasks/startup-time.md S2): setupCommonEffect writes the pool's
    // shared uniforms through `effect`, and XE FixedFuncEmu.fx reads them. This was XE Main.fx, whose
    // DX9 distant-land/water/grass/sky techniques nothing draws any more, ~2.9 s of compile at the
    // "Loading MGE XES..." bar. XE Shared.fx declares the same parameters (it is XE Common.fx).
    if (!createCoreEffectWithMods("XE Shared.fx", device, features, effectPool, &effect, true)) {
        return false;
    }

    ehRcpRes = effect->GetParameterByName(0, "rcpRes");
    ehShadowRcpRes = effect->GetParameterByName(0, "shadowRcpRes");
    ehWorld = effect->GetParameterByName(0, "world");
    ehView = effect->GetParameterByName(0, "view");
    ehProj = effect->GetParameterByName(0, "proj");
    ehShadowViewproj = effect->GetParameterByName(0, "shadowViewProj");
    ehVertexBlendState = effect->GetParameterByName(0, "vertexBlendState");
    ehVertexBlendPalette = effect->GetParameterByName(0, "vertexBlendPalette");
    ehBoneMatrices = effect->GetParameterByName(0, "boneMatrices");
    ehAlphaRef = effect->GetParameterByName(0, "alphaRef");
    ehMaterialAlpha = effect->GetParameterByName(0, "materialAlpha");
    ehHasAlpha = effect->GetParameterByName(0, "hasAlpha");
    ehHasBones = effect->GetParameterByName(0, "hasBones");
    ehHasVCol = effect->GetParameterByName(0, "hasVCol");
    ehTex0 = effect->GetParameterByName(0, "tex0");
    ehTex1 = effect->GetParameterByName(0, "tex1");
    ehTex2 = effect->GetParameterByName(0, "tex2");
    ehTex3 = effect->GetParameterByName(0, "tex3");
    ehEyePos = effect->GetParameterByName(0, "eyePos");
    ehFootPos = effect->GetParameterByName(0, "footPos");
    ehSunCol = effect->GetParameterByName(0, "sunCol");
    ehSunAmb = effect->GetParameterByName(0, "sunAmb");
    ehSunVec = effect->GetParameterByName(0, "sunVec");
    ehSunVecView = effect->GetParameterByName(0, "sunVecView");
    ehSunPos = effect->GetParameterByName(0, "sunPos");
    ehSunVis = effect->GetParameterByName(0, "sunVis");
    ehSkyCol = effect->GetParameterByName(0, "skyCol");
    ehFogColNear = effect->GetParameterByName(0, "fogColNear");
    ehFogColFar = effect->GetParameterByName(0, "fogColFar");
    ehFogStart = effect->GetParameterByName(0, "fogStart");
    ehFogRange = effect->GetParameterByName(0, "fogRange");
    ehFogNearStart = effect->GetParameterByName(0, "nearFogStart");
    ehFogNearRange = effect->GetParameterByName(0, "nearFogRange");
    ehNearViewRange = effect->GetParameterByName(0, "nearViewRange");
    ehStaticNearCull = effect->GetParameterByName(0, "staticNearCull");
    ehLandNearCull = effect->GetParameterByName(0, "landNearCull");
    ehLightData = effect->GetParameterByName(0, "texLightData");
    ehLightDataParams = effect->GetParameterByName(0, "lightDataParams");
    ehLightIndices = effect->GetParameterByName(0, "lightIndices");
    ehTexLightView = effect->GetParameterByName(0, "texLightView");
    ehWindVec = effect->GetParameterByName(0, "windVec");
    ehNiceWeather = effect->GetParameterByName(0, "niceWeather");
    ehTime = effect->GetParameterByName(0, "time");

    // Every handle setupCommonEffect writes must resolve in the carrier; a null one would silently
    // stop feeding the pool. (The light-data handles above are resolved but never written here.)
    {
        const struct { D3DXHANDLE h; const char* name; } written[] = {
            { ehView, "view" }, { ehProj, "proj" }, { ehEyePos, "eyePos" }, { ehSunVec, "sunVec" },
            { ehSunVecView, "sunVecView" }, { ehSunCol, "sunCol" }, { ehSunAmb, "sunAmb" },
            { ehSunPos, "sunPos" }, { ehSunVis, "sunVis" }, { ehFogStart, "fogStart" },
            { ehFogRange, "fogRange" }, { ehFogNearStart, "nearFogStart" }, { ehFogNearRange, "nearFogRange" },
            { ehSkyCol, "skyCol" }, { ehFogColNear, "fogColNear" }, { ehFogColFar, "fogColFar" },
            { ehNearViewRange, "nearViewRange" }, { ehNiceWeather, "niceWeather" }, { ehWindVec, "windVec" },
            { ehFootPos, "footPos" }, { ehTime, "time" }, { ehRcpRes, "rcpRes" },
        };
        for (const auto& w : written) {
            if (!w.h) {
                LOG::logline("!! [shared-fx] carrier effect has no parameter '%s'", w.name);
            }
        }
    }

    D3DVIEWPORT9 vp;
    device->GetViewport(&vp);
    float rcpres[2] = { 1.0f / vp.Width, 1.0f / vp.Height };
    effect->SetFloatArray(ehRcpRes, rcpres, 2);

    // S5a: "XE Depth.fx" (effectDepth) was loaded here — the lean depth-only effect the
    // pre-pass drew every pass with. Deleted with the pre-pass.

    // Atmosphere scattering specific parameters
    if (Configuration.MGEFlags & USE_ATM_SCATTER) {

        ehOutscatter = effect->GetParameterByName(0, "outscatter");
        ehInscatter = effect->GetParameterByName(0, "inscatter");
        ehSkyScatterFar = effect->GetParameterByName(0, "skyScatterColFar");

        // Mark moon geometry for detection
        MWBridge::get()->markMoonNodes(kMoonTag);
    }
    else {
        ehOutscatter = 0;
        ehInscatter = 0;
        ehSkyScatterFar = 0;
    }

    // S3: dynamic-ripple, water-flow-map and foam-sim uniforms were resolved here.
    // Their whole subsystem went with MGE's water renderer.

    return true;
}

// S5a: initDepth() lived here. It created texDepthFrame (R32F render target) plus its own
// D24X8 depth-stencil, the position-only vertex declaration and the fullscreen quad VB — the
// resources MGE's depth pre-pass rendered into and cleared with. The pre-pass is gone and the
// only thing that ever sampled texDepthFrame, the DX9 post chain's SSAO/DOF, is skipped
// whenever the Forge seam owns the frame (the host applies its own GTAO).

bool DistantLand::initDistantStaticsClient(bool hostKept) {
    if (FAILED(device->CreateVertexDeclaration(StaticElem, &StaticDecl))) {
        LOG::logline("!! Failed to to create static vertex declaration");
        return false;
    }

    if (GetFileAttributes(XES_DL "\\statics") == INVALID_FILE_ATTRIBUTES) {
        LOG::logline("!! Distant statics have not been generated");
        LOG::flush();
        // A new player who has not made distant land yet still gets the renderer: the world is drawn as far as Morrowind loads it.
        if (Configuration.UseRenderProcess) {
            StatusOverlay::setStatus("MGE XES: distant land is not made yet, so far land and sun shadows are missing. Make it with MGEXESgui.exe.", StatusOverlay::PriorityWarning);
            return true;
        }
        return !(Configuration.MGEFlags & USE_DISTANT_LAND);
    }

    if (Configuration.UseSharedMemory && hostKept) {
        // The kept host has them; the client side under Forge is metadata only (loadStaticMeshes), and its vis
        // groups (dynamicVisGroups) survive DistantLand::release.
        LOG::logline("-- Distant statics: kept on the running host (device re-creation)");
    } else if (Configuration.UseSharedMemory) {
        auto staticsId = IPC::InvalidVector;
        auto subsetsId = IPC::InvalidVector;
        {
            auto maybeStatics = ipcClient.allocVecBlocking<DistantStatic>(1, 500000, 1);
            if (!maybeStatics.has_value()) {
                return false;
            }

            auto maybeSubsets = ipcClient.allocVecBlocking<DistantSubset>(1, 500000, 1);
            if (!maybeSubsets.has_value()) {
                return false;
            }

            auto& statics = maybeStatics.value();
            auto& subsets = maybeSubsets.value();
            if (!loadDistantStaticsClient(statics, subsets)) {
                return false;
            }

            staticsId = statics.id();
            subsetsId = subsets.id();
            if (!ipcClient.initDistantStatics(staticsId, subsetsId)) {
                return false;
            }

            // our views are destroyed
        }

        // free on server
        ipcClient.freeVecBlocking(staticsId);
        ipcClient.freeVec(subsetsId);
    } else {
        vector<DistantStatic> distantStatics;
        vector<DistantSubset> distantSubsets;
        if (!loadDistantStaticsClient(distantStatics, distantSubsets)) {
            return false;
        }
    }

    DistantLandShare::currentWorldSpace = nullptr;
    DistantLandShare::hasCurrentWorldSpace = false;
    isDistantLandLoaded = true;
    return true;
}

template<class T, class U>
bool DistantLand::loadStaticMeshes(HANDLE h, T& distantStatics, U& distantSubsets) {
    DWORD unused;

    size_t DistantStaticCount;
    ReadFile(h, &DistantStaticCount, 4, &unused, 0);
    distantStatics.reserve(DistantStaticCount);

    // we don't actually know yet how many subsets there will be, but it'll probably be at least this many
    distantSubsets.reserve(DistantStaticCount);
    
    HANDLE h2 = CreateFile(XES_DL "\\statics\\static_meshes", GENERIC_READ, 0, 0, OPEN_EXISTING, 0, 0);
    if (h2 == INVALID_HANDLE_VALUE) {
        LOG::logline("!! Required distant statics files are missing, regeneration required - distantland_xes/statics/static_meshes");
        LOG::flush();
        return false;
    }

    // UNDER FORGE THIS IS METADATA ONLY. The host loads, culls and draws distant statics from the
    // same files itself; since S4 nothing in this process draws them, so the per-subset VB/IB and the
    // BSA textures were ~450 MB of Morrowind.exe's VRAM (267 MB geometry + 185 MB / 2008 textures,
    // 2026-09-19) that nothing sampled — and Morrowind's VRAM is taken off the host's DXGI budget.
    // What still matters is the parse: the statics/subsets ship to the host, whose world-space table
    // answers setWorldSpace, i.e. isDistantCell(), which picks this client's frame shape and fog. So
    // the records are built exactly as before with null GPU handles (the host only ever carried them
    // as opaque 32-bit values), and the geometry bytes are skipped instead of uploaded.
    const bool metadataOnly = Configuration.UseRenderProcess;

    // Bright yellow error texture
    IDirect3DTexture9* errorTexture = nullptr;
    if (!metadataOnly) {
        device->CreateTexture(1, 1, 1, g_spikeForceDefaultPool ? D3DUSAGE_DYNAMIC : 0, D3DFMT_A8R8G8B8, g_spikeForceDefaultPool ? D3DPOOL_DEFAULT : D3DPOOL_MANAGED, &errorTexture, NULL);

        D3DLOCKED_RECT yellow;
        errorTexture->LockRect(0, &yellow, NULL, 0);
        *(DWORD*)yellow.pBits = 0xffffff00;
        errorTexture->UnlockRect(0);
    }
    std::uint64_t skippedGeomBytes = 0;
    std::uint32_t skippedTextures = 0;

    // Read entire file into one big memory buffer
    DWORD file_size = GetFileSize(h2, NULL);
    auto file_buffer = std::make_unique<char[]>(file_size);
    ReadFile(h2, file_buffer.get(), file_size, &unused, NULL);
    membuf_reader reader(file_buffer.get());
    CloseHandle(h2);

    for (DWORD distantStaticIndex = 0; distantStaticIndex < DistantStaticCount; distantStaticIndex++) {
        DistantStatic i = {};
        reader.read(&i.numSubsets, 4);
        reader.read(&i.sphere.radius, 4);
        reader.read(&i.sphere.center, 12);
        reader.read(&i.type, 1);

        i.aabbMin = D3DXVECTOR3(FLT_MAX, FLT_MAX, FLT_MAX);
        i.aabbMax = D3DXVECTOR3(-FLT_MAX, -FLT_MAX, -FLT_MAX);

        i.firstSubsetIndex = distantSubsets.size();
        for (size_t subsetIndex = 0; subsetIndex < i.numSubsets; subsetIndex++) {
            DistantSubset subset = {};

            // Get bounding sphere
            reader.read(&subset.sphere.radius, 4);
            reader.read(&subset.sphere.center, 12);

            // Get AABB min and max
            reader.read(&subset.aabbMin, 12);
            reader.read(&subset.aabbMax, 12);

            // Get vertex and face count
            reader.read(&subset.verts, 4);
            reader.read(&subset.faces, 4);

            // Update parent AABB
            i.aabbMin.x = std::min(i.aabbMin.x, subset.aabbMin.x);
            i.aabbMin.y = std::min(i.aabbMin.y, subset.aabbMin.y);
            i.aabbMin.z = std::min(i.aabbMin.z, subset.aabbMin.z);
            i.aabbMax.x = std::max(i.aabbMax.x, subset.aabbMax.x);
            i.aabbMax.y = std::max(i.aabbMax.y, subset.aabbMax.y);
            i.aabbMax.z = std::max(i.aabbMax.z, subset.aabbMax.z);

            // Load mesh data
            IDirect3DVertexBuffer9* vb = nullptr;
            IDirect3DIndexBuffer9* ib = nullptr;
            void* lockdata;

            if (metadataOnly) {
                reader.advance(subset.verts * SIZEOFSTATICVERT);
                reader.advance(subset.faces * 6);
                skippedGeomBytes += (std::uint64_t)subset.verts * SIZEOFSTATICVERT + (std::uint64_t)subset.faces * 6;
            } else {
                device->CreateVertexBuffer(subset.verts * SIZEOFSTATICVERT, D3DUSAGE_WRITEONLY, 0, D3DPOOL_DEFAULT, &vb, 0);
                vb->Lock(0, 0, &lockdata, 0);
                reader.read(lockdata, subset.verts * SIZEOFSTATICVERT);
                vb->Unlock();

                device->CreateIndexBuffer(subset.faces * 6, D3DUSAGE_WRITEONLY, D3DFMT_INDEX16, D3DPOOL_DEFAULT, &ib, 0);
                ib->Lock(0, 0, &lockdata, 0);
                reader.read(lockdata, subset.faces * 6); // Morrowind nifs don't support 32 bit indices?
                ib->Unlock();
            }

            subset.vbuffer = vb;
            subset.ibuffer = ib;

            // Texturing flags
            bool texturingFlags[2];
            reader.read(&texturingFlags, 2);
            subset.hasAlpha = texturingFlags[0];
            subset.hasUVController = texturingFlags[1];

            // Load referenced texture
            unsigned short pathsize;
            reader.read(&pathsize, 2);
            const char* texname = reader.get();
            reader.advance(pathsize);

            IDirect3DTexture9* tex = nullptr;
            if (metadataOnly) {
                ++skippedTextures;
            } else {
                tex = BSA::loadTexture(device, texname);
                if (!tex) {
                    LOG::logline("Cannot load texture %s", texname);
                    errorTexture->AddRef();
                    tex = errorTexture;
                }
                // Keep resource pointers for deallocation
                meshCollectionStatics.push_back(MeshResources(vb, ib, tex));
            }
            subset.tex = tex;

            distantSubsets.push_back(subset);
        }

        distantStatics.push_back(i);
    }
    file_buffer.reset();
    if (errorTexture) {
        errorTexture->Release();
    }

    if (metadataOnly) {
        LOG::logline("-- Distant statics: metadata only under Forge (%zu statics, %zu subsets) — the host"
                     " draws them; %llu MB of geometry and %u texture loads NOT made in this process",
                     (size_t)distantStatics.size(), (size_t)distantSubsets.size(),
                     (unsigned long long)(skippedGeomBytes >> 20), skippedTextures);
        LOG::flush();
        return true;
    }

    // Texture memory reporting
    int texturesLoaded, texMemUsage;
    BSA::cacheStats(&texturesLoaded, &texMemUsage);

    LOG::logline("-- Distant static geometry memory use: %d MB", file_size / (1 << 20));
    LOG::logline("-- Distant textures loaded, %d textures", texturesLoaded);
    LOG::logline("-- Distant texture memory use: %d MB", texMemUsage);
    LOG::flush();

    return true;
}

void DistantLand::loadVisGroupsClient(HANDLE h) {
    DWORD unused;

    // Load dynamic vis groups
    size_t dynamicVisGroupCount;
    ReadFile(h, &dynamicVisGroupCount, 4, &unused, 0);
    dynamicVisGroups.clear();

    if (dynamicVisGroupCount > 0) {
        const size_t visGroupRecordSize = 130;
        size_t visDataSize = visGroupRecordSize * dynamicVisGroupCount;
        auto visData = std::make_unique<char[]>(visDataSize);
        ReadFile(h, visData.get(), visDataSize, &unused, 0);
        membuf_reader visReader(visData.get());

        // VisGroup indexes use a 1-based index, group 0 is reserved for testing
        dynamicVisGroups.resize(dynamicVisGroupCount + 1);

        for (size_t nVisGroup = 1; nVisGroup <= dynamicVisGroupCount; ++nVisGroup) {
            DynamicVisGroup& dvg = dynamicVisGroups[nVisGroup];
            visReader.read(&dvg.source, 1);
            dvg.enabled = true;
            dvg.gameObject = nullptr;

            char id[64];
            visReader.read(&id, sizeof(id));
            dvg.id = id;

            uint8_t rangeCount;
            visReader.read(&rangeCount, sizeof(rangeCount));

            DynamicVisGroup::Range ranges[8];
            visReader.read(&ranges, sizeof(ranges));
            dvg.ranges.assign(ranges, ranges + rangeCount);
        }

        visData.reset();
    }
}

template<class T, class U>
bool DistantLand::loadDistantStaticsClient(T& distantStatics, U& distantSubsets) {
    auto h = DistantLandShare::beginReadStatics();
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }

    if (!loadStaticMeshes(h, distantStatics, distantSubsets)) {
        CloseHandle(h);
        return false;
    }
    loadVisGroupsClient(h);
    
    if (Configuration.UseSharedMemory) {
        CloseHandle(h);
        return true; // server will handle the rest of the logic
    }

    DistantLandShare::readDistantStatics(h, distantStatics, distantSubsets, dynamicVisGroups);
    CloseHandle(h);
    return true;
}

bool DistantLand::initLandscapeClient() {
    HANDLE file = CreateFile(XES_DL "\\world", GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }

    DWORD file_size = GetFileSize(file, NULL);
    DWORD mesh_count, unused;
    ReadFile(file, &mesh_count, 4, &unused, 0);
    if (mesh_count == 0) {
        CloseHandle(file);
        return true;
    }

    auto id = IPC::InvalidVector;
    {
        // allocVecBlocking returns the optional by value; bind via auto&& so the
        // temporary's lifetime extends to this block (C++20 rejects auto& here).
        auto&& maybeBuffers = ipcClient.allocVecBlocking<IPC::LandscapeBuffers>(1, 200000, mesh_count);
        if (!maybeBuffers.has_value()) {
            return false;
        }

        auto& buffers = maybeBuffers.value();
        id = buffers.id();

        // the server will read data as we populate it
        if (!ipcClient.initLandscape(id)) {
            ipcClient.freeVecBlocking(id);
            return false;
        }

        buffers.start_write();
        for (DWORD i = 0; i < mesh_count; i++) {
            // skip info that will be handled by the server
            SetFilePointer(file, 40, NULL, FILE_CURRENT);

            DWORD verts = 0, faces = 0;
            IDirect3DVertexBuffer9* vb;
            IDirect3DIndexBuffer9* ib;
            void* lockdata;

            ReadFile(file, &verts, 4, &unused, 0);
            ReadFile(file, &faces, 4, &unused, 0);
            bool large = (verts > 0xFFFF || faces > 0xFFFF);

            // Stage both VB and IB bytes into CPU-side buffers, then push
            // to the GPU via memcpy. Reading WRITEONLY locked memory goes
            // through uncached slow paths on DXVK — staging avoids that
            // entirely. (Keep the staging: the land-mesh capture that
            // shared it is gone, but this reason stands on its own.)
            device->CreateVertexBuffer(verts * SIZEOFLANDVERT, D3DUSAGE_WRITEONLY, 0, D3DPOOL_DEFAULT, &vb, 0);
            device->CreateIndexBuffer(faces * (large ? 12 : 6), D3DUSAGE_WRITEONLY, large ? D3DFMT_INDEX32 : D3DFMT_INDEX16, D3DPOOL_DEFAULT, &ib, 0);
            {
                std::vector<char> cpuVerts(static_cast<size_t>(verts) * SIZEOFLANDVERT);
                std::vector<char> cpuIndices(static_cast<size_t>(faces) * (large ? 12 : 6));
                ReadFile(file, cpuVerts.data(),   (DWORD)cpuVerts.size(),   &unused, 0);
                ReadFile(file, cpuIndices.data(), (DWORD)cpuIndices.size(), &unused, 0);

                vb->Lock(0, 0, &lockdata, 0);
                std::memcpy(lockdata, cpuVerts.data(), cpuVerts.size());
                vb->Unlock();

                ib->Lock(0, 0, &lockdata, 0);
                std::memcpy(lockdata, cpuIndices.data(), cpuIndices.size());
                ib->Unlock();
            }

            buffers.push_back({ vb, ib });

            meshCollectionLand.push_back(MeshResources(vb, ib, 0));
        }
        buffers.end_write();

        // our views must be destroyed before we can free the vec
    }

    ipcClient.freeVec(id);
    CloseHandle(file);
    return true;
}

bool DistantLand::initLandscape() {
    HRESULT hr;

    hr = device->CreateVertexDeclaration(LandElem, &LandDecl);
    if (hr != D3D_OK) {
        LOG::logline("!! Failed to to create world vertex declaration");
        return false;
    }

    // Under Forge nothing here has a consumer: the host builds the land from the plugins' LAND
    // records itself, and the one thing the upload below fed — the host's legacy LandQuadTree,
    // keyed by this process's VB pointers — only ever answered VIS_LAND cull requests, which nothing
    // has issued since S4b. Skipping it keeps ~80 MB of VB/IB + atlas textures out of Morrowind.exe.
    //
    // ⚠ AND IT MUST COME BEFORE THE FILE CHECK. The generator no longer writes distantland_xes\world,
    // so a clean install has none; checked first, its absence failed the whole distant-land init
    // (the "serious error condition" overlay and a white screen) for a file Forge never reads. Dev
    // installs never saw it because they still carry a world file from an older generator.
    if (Configuration.UseRenderProcess) {
        LOG::logline("-- Distant landscape: not loaded in this process under Forge (the host draws it)");
        return true;
    }

    if (GetFileAttributes(XES_DL "\\world") == INVALID_FILE_ATTRIBUTES) {
        LOG::logline("!! Distant land files have not been generated");
        LOG::flush();
        return !(Configuration.MGEFlags & USE_DISTANT_LAND);
    }

    hr = D3DXCreateTextureFromFileEx(device, XES_DL "\\world.dds", 0, 0, 0, 0, D3DFMT_UNKNOWN, D3DPOOL_DEFAULT, D3DX_DEFAULT, D3DX_DEFAULT, 0, 0, 0, &texWorldColour);
    if (hr != D3D_OK) {
        LOG::logline("!! Could not load world texture for distant land - distantland_xes/world.dds");
        LOG::flush();
        return false;
    }

    hr = D3DXCreateTextureFromFileEx(device, XES_DL "\\world_n.dds", 0, 0, 0, 0, D3DFMT_UNKNOWN, D3DPOOL_DEFAULT, D3DX_DEFAULT, D3DX_DEFAULT, 0, 0, 0, &texWorldNormals);
    if (hr != D3D_OK) {
        LOG::logline("!! Could not load world normal map texture for distant land - distantland_xes/world_n.dds");
        LOG::flush();
        return false;
    }

    hr = D3DXCreateTextureFromFileEx(device, XES_DIR "textures\\world_detail.dds", 0, 0, 0, 0, D3DFMT_UNKNOWN, D3DPOOL_DEFAULT, D3DX_DEFAULT, D3DX_DEFAULT, 0, 0, 0, &texWorldDetail);
    if (hr != D3D_OK) {
        LOG::logline("!! Could not load world detail texture for distant land - textures/MGE/world_detail.dds");
        LOG::flush();
        return false;
    }

    LOG::logline("-- Landscape textures loaded");

    if (Configuration.UseSharedMemory) {
        return initLandscapeClient();
    }

    HANDLE file = CreateFile(XES_DL "\\world", GENERIC_READ, 0, 0, OPEN_EXISTING, 0, 0);
    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }

    DWORD file_size = GetFileSize(file, NULL);
    DWORD mesh_count, unused;
    ReadFile(file, &mesh_count, 4, &unused, 0);

    vector<LandMesh> meshesLand;
    meshesLand.resize(mesh_count);

    if (!meshesLand.empty()) {
        D3DXVECTOR2 qtmin(FLT_MAX, FLT_MAX), qtmax(-FLT_MAX, -FLT_MAX);
        D3DXMATRIX world;
        D3DXMatrixIdentity(&world);

        // Load meshes and calculate max size of quadtree
        for (auto& i : meshesLand) {
            ReadFile(file, &i.sphere.radius, 4, &unused,0);
            ReadFile(file, &i.sphere.center, 12, &unused,0);

            D3DXVECTOR3 boxMin, boxMax;
            ReadFile(file, &boxMin, 12, &unused, 0);
            ReadFile(file, &boxMax, 12, &unused, 0);
            i.box.Set(boxMin, boxMax);

            ReadFile(file, &i.verts, 4, &unused, 0);
            ReadFile(file, &i.faces, 4, &unused, 0);

            bool large = (i.verts > 0xFFFF || i.faces > 0xFFFF);
            IDirect3DVertexBuffer9* vb;
            IDirect3DIndexBuffer9* ib;
            void* lockdata;

            // Same CPU-staging pattern as the IPC path above: stage vertex
            // and index bytes into plain std::vector buffers, then push to
            // the GPU via memcpy — avoiding any reads from WRITEONLY-locked
            // driver memory.
            device->CreateVertexBuffer(i.verts * SIZEOFLANDVERT, D3DUSAGE_WRITEONLY, 0, D3DPOOL_DEFAULT, &vb, 0);
            device->CreateIndexBuffer(i.faces * (large ? 12 : 6), D3DUSAGE_WRITEONLY, large ? D3DFMT_INDEX32 : D3DFMT_INDEX16, D3DPOOL_DEFAULT, &ib, 0);
            {
                std::vector<char> cpuVerts(static_cast<size_t>(i.verts) * SIZEOFLANDVERT);
                std::vector<char> cpuIndices(static_cast<size_t>(i.faces) * (large ? 12 : 6));
                ReadFile(file, cpuVerts.data(),   (DWORD)cpuVerts.size(),   &unused, 0);
                ReadFile(file, cpuIndices.data(), (DWORD)cpuIndices.size(), &unused, 0);

                vb->Lock(0, 0, &lockdata, 0);
                std::memcpy(lockdata, cpuVerts.data(), cpuVerts.size());
                vb->Unlock();

                ib->Lock(0, 0, &lockdata, 0);
                std::memcpy(lockdata, cpuIndices.data(), cpuIndices.size());
                ib->Unlock();
            }

            i.vbuffer = vb;
            i.ibuffer = ib;

            qtmin.x = std::min(qtmin.x, i.sphere.center.x - i.sphere.radius);
            qtmin.y = std::min(qtmin.y, i.sphere.center.y - i.sphere.radius);
            qtmax.x = std::max(qtmax.x, i.sphere.center.x + i.sphere.radius);
            qtmax.y = std::max(qtmax.y, i.sphere.center.y + i.sphere.radius);
        }

        DistantLandShare::LandQuadTree.SetBox(std::max(qtmax.x - qtmin.x, qtmax.y - qtmin.y), 0.5 * (qtmax + qtmin));

        // Add meshes to the quadtree
        for (auto& i : meshesLand) {
            meshCollectionLand.push_back(MeshResources(i.vbuffer, i.ibuffer, 0));
            DistantLandShare::LandQuadTree.AddMesh(i.sphere, i.box, world, false, false, texWorldColour, i.verts, i.vbuffer, i.faces, i.ibuffer);
        }
    }

    CloseHandle(file);
    DistantLandShare::LandQuadTree.CalcVolume();

    // Log approximate memory use
    LOG::logline("-- Distant landscape memory use: %d MB", file_size / (1 << 20));

    return true;
}

void DistantLand::release() {
    if (!ready) {
        return;
    }

    LOG::logline("-- Renderer unloading at %.1f ms since launch", LOG::sinceLaunchMs());

    recordMWCount = 0;

    PostShaders::release();
    FixedFunctionShader::release();

    DistantLandShare::mapWorldSpaces.clear();

    for (auto& iM : meshCollectionStatics) {
        iM.vb->Release();
        iM.ib->Release();
        iM.tex->Release();
    }
    meshCollectionStatics.clear();

    DistantLandShare::LandQuadTree.Clear();
    for (auto& iM : meshCollectionLand) {
        iM.vb->Release();
        iM.ib->Release();
        // A shared texture is used for land, and is released below
    }
    meshCollectionLand.clear();

    if (texWorldColour) {
        texWorldColour->Release();
        texWorldColour = nullptr;
        texWorldNormals->Release();
        texWorldNormals = nullptr;
        texWorldDetail->Release();
        texWorldDetail = nullptr;
    }

    BSA::clearTextureCache();

    LandDecl->Release();
    LandDecl = nullptr;
    StaticDecl->Release();
    StaticDecl = nullptr;
    effectPool->Release();
    effectPool = nullptr;
    effect->Release();
    effect = nullptr;

    LOG::logline("-- Renderer unloaded");
    LOG::flush();

    fogNearEnd = 0;
    device = nullptr;
    ready = false;
}
