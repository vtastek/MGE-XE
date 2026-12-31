#pragma once

#include <basetyps.h>



#define MASK(x) (1U << x)

// MGE Generic flags
#define MGE_DISABLED_BIT        0
#define MGE_DISABLED            MASK(MGE_DISABLED_BIT)
#define FOG_ENABLED_BIT         1
#define FOG_ENABLED             MASK(FOG_ENABLED_BIT)
#define FPS_COUNTER_BIT         2
#define FPS_COUNTER             MASK(FPS_COUNTER_BIT)
#define DISPLAY_MESSAGES_BIT    3
#define DISPLAY_MESSAGES        MASK(DISPLAY_MESSAGES_BIT)
#define USE_HW_SHADER_BIT       4
#define USE_HW_SHADER           MASK(USE_HW_SHADER_BIT)
#define NO_MW_SUNGLARE_BIT      5
#define NO_MW_SUNGLARE          MASK(NO_MW_SUNGLARE_BIT)
#define INPUT_LAG_FIX_BIT       6
#define INPUT_LAG_FIX           MASK(INPUT_LAG_FIX_BIT)
#define USE_MENU_CACHING_BIT    7
#define USE_MENU_CACHING        MASK(USE_MENU_CACHING_BIT)
#define ZOOM_ASPECT_BIT         8
#define ZOOM_ASPECT             MASK(ZOOM_ASPECT_BIT)
#define MWSE_DISABLED_BIT       9
#define MWSE_DISABLED           MASK(MWSE_DISABLED_BIT)
#define USE_FFESHADER_BIT       10
#define USE_FFESHADER           MASK(USE_FFESHADER_BIT)
#define TRANSPARENCY_AA_BIT     11
#define TRANSPARENCY_AA         MASK(TRANSPARENCY_AA_BIT)
#define USE_HDR_BIT             12
#define USE_HDR                 MASK(USE_HDR_BIT)
#define CROSSHAIR_AUTOHIDE_BIT  13
#define CROSSHAIR_AUTOHIDE      MASK(CROSSHAIR_AUTOHIDE_BIT)
#define SKIP_INTRO_BIT          14
#define SKIP_INTRO              MASK(SKIP_INTRO_BIT)
#define CPU_IDLE_BIT            15
#define CPU_IDLE                MASK(CPU_IDLE_BIT)
// Distant Land flags
#define USE_DISTANT_WATER_BIT   16
#define USE_DISTANT_WATER       MASK(USE_DISTANT_WATER_BIT)
#define USE_DISTANT_LAND_BIT    17
#define USE_DISTANT_LAND        MASK(USE_DISTANT_LAND_BIT)
#define USE_DISTANT_STATICS_BIT 18
#define USE_DISTANT_STATICS     MASK(USE_DISTANT_STATICS_BIT)
#define NO_INTERIOR_DL_BIT      19
#define NO_INTERIOR_DL          MASK(NO_INTERIOR_DL_BIT)
#define REFLECTIVE_WATER_BIT    20
#define REFLECTIVE_WATER        MASK(REFLECTIVE_WATER_BIT)
#define REFLECT_NEAR_BIT        21
#define REFLECT_NEAR            MASK(REFLECT_NEAR_BIT)
#define REFLECT_INTERIOR_BIT    22
#define REFLECT_INTERIOR        MASK(REFLECT_INTERIOR_BIT)
#define NOT_USING_DL_BIT        23
#define NOT_USING_DL            MASK(NOT_USING_DL_BIT)
#define NO_MW_MGE_BLEND_BIT     24
#define NO_MW_MGE_BLEND         MASK(NO_MW_MGE_BLEND_BIT)
#define REFLECT_SKY_BIT         25
#define REFLECT_SKY             MASK(REFLECT_SKY_BIT)
#define DYNAMIC_RIPPLES_BIT     26
#define DYNAMIC_RIPPLES         MASK(DYNAMIC_RIPPLES_BIT)
#define BLUR_REFLECTIONS_BIT    27
#define BLUR_REFLECTIONS        MASK(BLUR_REFLECTIONS_BIT)
#define EXP_FOG_BIT             28
#define EXP_FOG                 MASK(EXP_FOG_BIT)

#define USE_ATM_SCATTER_BIT     29
#define USE_ATM_SCATTER         MASK(USE_ATM_SCATTER_BIT)
#define USE_GRASS_BIT           30
#define USE_GRASS               MASK(USE_GRASS_BIT)
#define USE_SHADOWS_BIT         31
#define USE_SHADOWS             MASK(USE_SHADOWS_BIT)

// [Global Graphics] Render Mode
#define RENDER_MODE_TAKEOVER    0
#define RENDER_MODE_COMPOSITE   1



typedef unsigned long DWORD;
typedef unsigned char BYTE;
#pragma once

struct ConfigurationStruct {
    DWORD MGEFlags;
    bool OnlyProxyD3D8To9;
    BYTE AALevel;
    // DLSS mode for the Forge host (0 Off, 1 DLAA, 2 Quality, 3 Balanced, 4 Performance,
    // 5 Ultra Performance; upscale.h kUpscaleMode*). Non-zero replaces MSAA on the host.
    BYTE Upscaler;
    BYTE ZBufFormat;
    BYTE VWait;
    BYTE RefreshRate;
    // MGE-owned frame limiter target (fps). 0 = off (uncapped). Read from
    // MGE.ini; the engine's own "Max FPS" limiter is neutralized by MGEgui
    // forcing Morrowind.ini Max FPS high, so this is the sole pacer.
    int FPSLimit;
    bool Borderless;
    // Morrowind's window size (MGE.ini [Global Graphics] Screen Width/Height), answered to MW's registry reads
    // (mwinitpatch.cpp). 0 = not set yet: seeded once from the registry (or the desktop) at startup.
    int ScreenWidth, ScreenHeight;
    bool SaveScreenSize();
    void MatchScreen();
    // Render Mode (RENDER_MODE_*): Takeover = the Forge host draws world + UI and Morrowind's own process presents it
    // through D3D11 (G-Sync, d3d11present.h); Composite = the dev A/B mode, host frame composited over MW's DX9 frame
    // through DXVK + Vulkan interop, F11 flips Forge/vanilla.
    BYTE RenderMode;
    BYTE AnisoLevel;
    BYTE ScaleFilter;
    bool UseDefaultTexturePool;
    float ScreenFOV;
    BYTE FogMode;
    BYTE SSFormat;
    BYTE SSSuffix;
    char SSDir[208];
    char SSName[32];
    float HDRReactionSpeed;
    DWORD PerPixelLightFlags;
    int StatusTimeout;
    bool Force3rdPerson;
    struct {
        float x, y, z;
    } Offset3rdPerson;
    float UIScale;
    bool AutoFOV, AutoUIScale;      // follow the window's size (MatchScreen)
    float Gamma;      // MW's Video-menu gamma, kept HERE instead of the registry (mwinitpatch.cpp)
    int WindowAlignX, WindowAlignY;
    bool UseSharedMemory;
    // (MSOC retirement D5: UseOcclusionCulling / UseHostOcclusionCull / the two
    // Occlusion* tuning knobs are gone with msocclient and the mask wire. The Forge
    // host's two-phase Hi-Z GPU cull owns occlusion and has no ini switch.)
    bool LogDistantPipeline;        // gate per-frame diagnostic loglines + phase-timer reports + Numpad-5 mask dump
    bool UseSceneGraphSnapshot;     // enable MGE-side per-frame scene-graph walk (drives the texture-light variant of FFE)
    bool UseAsyncSceneGraphWalk;    // sub-flag: run the scene-graph walk on a worker thread; main signals at onFrameReady and returns immediately. Snapshot is one frame stale. Default off; on hides the ~350µs walk from the main-thread frame budget.
    bool UseTiledLights;            // main-view point lights via per-frame screen-tile binning (USE_TILED_LIGHTS) instead of per-mesh selection. Rides the scene-graph snapshot. Runtime A/B on VK_DECIMAL. Default off.
    bool UseWaterFlowMap;           // per-water-body directional waves & storm-calm ponds: bake a low-res flow map (distance-to-sea BFS over the wet/dry grid) and sample it in the water shader (WATER_FLOW_MAP). Runtime A/B on VK_NUMPAD9. Default off. (MGEFlags bits 0-31 are full, so this is a standalone bool like UseTiledLights.)
    bool UseRenderProcess;          // master switch for the Forge takeover: bring up the out-of-process 64-bit renderer (mgeHost64) and composite its output into MW's window. Gates RenderInit + framebuffer-vec setup; per-frame blit additionally toggled by a debug key (F11). Default ON — the only knob left that turns the render takeover off wholesale (no-DX12 machines, seam bring-up debugging). Everything the takeover does downstream of this is unconditional; the bring-up A/B flags they used to ride on are gone (see 2026-07-26 "make all defaults").

    struct {
        float zoom, zoomRate, zoomRateTarget;
        bool rotateUpdate;
        float rotation, rotationRate;
        bool shake;
        float shakeMagnitude, shakeAccel;
    } CameraEffects;

    struct {
        float DrawDist;
        float NearStaticEnd;
        float FarStaticEnd;
        float VeryFarStaticEnd;
        float FarStaticMinSize;
        float VeryFarStaticMinSize;
        float AboveWaterFogStart;
        float AboveWaterFogEnd;
        float BelowWaterFogStart;
        float BelowWaterFogEnd;
        float InteriorFogStart;
        float InteriorFogEnd;
        BYTE WaterWaveHeight;
        BYTE WaterCaustics;
        DWORD ShadowResolution;
        float ShadowNearStaticRadius;   // include static objects within this distance in near cascade (0 = off)
        float Wind[10];
        float FogD[10];
        float FgOD[10];
    } DL;

    struct {
        float SunMult[10];
        float AmbMult[10];
    } Lighting;

    struct {
        bool AltCombat;
        bool MouseSmoothing;
        char Macros[4096];
        char Triggers[4096];
        char Remap[4096];
    } Input;

    char ShaderChain[512];

    // The distant-land BAKE's "Minimum static size" ([DLWizard Settings], MGEgui): a static smaller than this never
    // reached distant land. Read-only here (never saved: the GUI owns the key). The host applies it per SHAPE to the
    // far hero copies (tasks/forge-hero-statics.md Phase 7): a shape too small to have been baked on its own ends at
    // the handover, as any small object does. Outside the DL block, which the MWSE API mirrors.
    int DLMinStaticSize;

    bool LoadSettings();
    bool SaveGamma();   // writes Gamma alone to MGE.ini [Rendering State]
    bool SaveSettings();
};

extern ConfigurationStruct Configuration;
