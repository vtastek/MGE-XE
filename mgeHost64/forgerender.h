// The Forge renderer bootstrap for mgeHost64 (Milestone D).
//
// This header is deliberately Forge-free and STL-free: it only declares plain
// entry points so the rest of the host (which compiles with the default MSVC
// ABI: exceptions + RTTI on) can call into the Forge glue. forgerender.cpp and
// all vendored Forge TUs compile with _HAS_EXCEPTIONS=0 / no-RTTI to match The
// Forge's required ABI — keeping that boundary at this one C-style seam avoids
// STL ODR mismatches across the link.
#pragma once

// Forward-declared, not included: ipc/hostframetimings.h pulls <cstdint>, and this header is
// deliberately dependency-free (see above). forgerender.cpp includes the real definition.
namespace IPC { struct HostFrameTimings; }
// Same rule for the S1 weather row: ipc/weatherwire.h is itself dependency-free (<cstdint> only),
// but forgerender.cpp is the TU that includes it, not this header.
namespace IPC { struct WeatherWire; }
// ...and the NIF fog-map table (ipc/fogmapwire.h, <cstdint> only).
namespace IPC { struct FogMapWire; }

namespace ForgeRender {
    // D1 probe: bring the full Forge stack up (mem/filesystem/log → GPU config →
    // Renderer → graphics queue → resource loader), log the selected GPU, then
    // tear everything back down. Returns true if a Renderer was created.
    // Proves the vendored build manifest compiles, links, and initialises a
    // device under DXVK/native — no rendering yet.
    bool probe();

    // D3 render probe: same bring-up, then load the precompiled FSL triangle
    // shaders + root signature, create a Forge-OWNED 640x360 render target,
    // draw the hardcoded triangle, read the result back to system memory and
    // verify a coloured (non-clear) centre pixel. No MW present seam yet — this
    // proves the full Forge render path (shader/pipeline/RT/cmd/submit/readback)
    // standalone before D4 re-attaches the shared-image seam. Returns true if
    // the triangle rendered (centre pixel != clear colour).
    bool renderTriangle();

    // D4 host half: like renderTriangle, but the render target is a CROSS-PROCESS
    // SHARED D3D12 resource (D3D12_HEAP_FLAG_SHARED + B8G8R8A8_UNORM +
    // LAYOUT_UNKNOWN) adopted into a Forge RT, with an exported NT handle. Proves
    // the shared-resource creation + render path in isolation before the IPC
    // handoff + MW-side D3D9Ex ingestion are wired. Returns true if the triangle
    // rendered into the shared RT.
    bool renderTriangleShared();

    // --- D4 live path: persistent out-of-process renderer ---------------------
    // Unlike the one-shot --forge-* probes above, these keep the Forge stack +
    // shared render target alive across frames, driven by the IPC server's
    // RenderInit / RenderFrame / shutdown.

    // Bring up Forge and create a SHARED D3D12 render target (width x height,
    // B8G8R8A8) with an exported NT handle. Returns true on success. Idempotent
    // re-init tears down a prior instance first.
    // sampleCount is the requested MSAA level (1 = none). When >1 the scene renders
    // into an internal MSAA color+depth and resolves into the shared (single-sample)
    // RT before handoff; if the device can't support the count the host logs and uses 1.
    // anisoLevel is MGE's Configuration.AnisoLevel (0 = off/linear, else max anisotropy);
    // it parameterises the texture sampler built in the Phase 2 texturing path.
    // upscaleMode is MGE.ini's Upscaler (kUpscaleMode*, 0 = Off). Non-zero sets the startup DLSS
    // mode and asks for the NGX backend; 0 leaves the dev knobs / saved panel as they are.
    bool init(unsigned width, unsigned height, unsigned sampleCount, unsigned anisoLevel,
              unsigned upscaleMode = 0);

    // Live render-scale (supersampling): set the CURRENT internal render resolution for the
    // next renderScene, clamped to the allocation size passed at init() (ceiling scale x
    // backbuffer). The scene viewports/dispatches to this size while every size-dependent RT
    // stays allocated at the ceiling — so a scale change is a per-frame viewport move, no
    // reallocation. w==0 || h==0 ⇒ render at the full allocation size (the default).
    void setRenderSize(unsigned w, unsigned h);

    // Statics near/far handover: MW's ACTIVE exterior cell set (centre grid coords + a 9-bit
    // LOADED mask, bit (dy+1)*3 + (dx+1)) and how far MW's own cull reaches (its view distance).
    // The distant-statics cull drops the LOD proxies the near path is already drawing at full
    // detail. Centre bit clear / reach 0 ⇒ gate off, the fixed near-cut distance applies instead.
    void setNearCells(int centreX, int centreY, unsigned loadedMask, float reach, unsigned nearRefsVersion,
                      const float buildFwd[3]);

    // NIF FOG_MAP texture effects visible this frame (ipc/fogmapwire.h): each one's camera-relative
    // world projection, read by the fog-map overlay alpha draws (alpha.frag, ShadowMaskParams::fogMapRow).
    void setFogMaps(unsigned count, const IPC::FogMapWire* maps);

    // ...and WHICH references MW actually holds in those cells: each reference root's placement
    // origin with the cell it is FILED under. A reference can stand outside its own cell, so the
    // cell its position falls in says nothing certain about whether MW is drawing it; the DL cull
    // overrides the per-cell verdict for exactly the instances where the two disagree.
    // Plain pointer + count: this header stays STL-free (see the top), the host copies. `version`
    // is held PENDING until setNearCells brings a frame whose draw list was built at or after it.
    struct NearRef { float x, y, z; int cellX, cellY; };
    void setNearRefs(const NearRef* refs, unsigned count, unsigned version);

    // Startup S1 (tasks/startup-time.md): run the distant-land resident load now (IPC DlPrewarm),
    // not on the first exterior frame. Idempotent; the first-frame call stays for a session that
    // never sent it.
    void dlPrewarm();

    // The exported NT shared-RT handle of frame slot `slot` (0/1) — valid in the HOST process. Null
    // until a successful init(). The IPC server DuplicateHandles both into MW's process. The host
    // renders frame N into slot (N & 1)'s RT so the client can still copy N while N+1 is drawn.
    void* sharedHandle(unsigned slot);
    void* keptHandle();   // D3D11 present: the kept-frame shared texture (null otherwise)

    // Tier 1 (tasks/forge-host-gpu-lane.md): the exported NT handle of the SHARED, monotonic
    // D3D12 fence the host signals on each frame submit — valid in the HOST process, null until
    // a successful init() (and null if the device refused a shared fence). The IPC server
    // DuplicateHandles it into MW's process, where the client imports it as a Vulkan timeline
    // semaphore so its RT copy can order itself behind the host's draw WITHOUT the host CPU
    // blocking on its own fence. Null ⇒ client keeps the old "RPC reply implies GPU-complete".
    void* sharedFenceHandle();

    // Tier 1 EVENT handoff: a manual-reset Win32 event (host-process handle) the host sets, via
    // SetEventOnCompletion, when the shared fence reaches the frame's value. For clients that cannot
    // import the fence as a semaphore (Wine/Proton): they CPU-wait this before the RT copy. Null
    // when the host has no shared fence. One per frame slot, paired with that slot's RT.
    void* frameEventHandle(unsigned slot);

    // The frame slot (RT + event) the frame just rendered used. The server puts it in the
    // RenderFrame reply (bridge.h rtSlot).
    unsigned lastRtSlot();

    // THE WARM HOLD (knob pgiWarm): true while a new interior's probe GI is still being built (the RenderFrame reply's giHold;
    // the client keeps MW's last loading image on screen meanwhile).
    bool giHold();
    // Mip feedback (bridge.h mipFeedbackW): the last completed window's serial (0 = none); fills w (kMipFeedbackSlots
    // entries) when the serial differs from the one the reply already carries.
    unsigned mipFeedback(unsigned short* w);
    // MW's local-map tiles (bridge.h mapTile*): the request before renderScene; the state and a finished tile after it
    // (rep + pixels are written only when a new one is done).
    void setMapTileRequest(unsigned serial, int cellX, int cellY);
    bool mapTileReady();
    bool rainReady();   // the host would draw the rain itself: the client hides Morrowind's
    void mapTileReply(unsigned* rep, unsigned char* pixels);

    // Tier 1: the value signalled on that shared fence for the frame renderScene just submitted.
    // Monotonic, one increment per submitted frame. The server puts it in the RenderFrame reply so
    // the client knows WHICH value to wait on before copying the shared RT. 0 until the first
    // submit. Declared as unsigned long long, not uint64_t, to keep this header <cstdint>-free.
    unsigned long long lastFrameFenceValue();

    // Tier 1 fail-safe. The overlap is only sound if the CLIENT can wait the shared fence before it
    // copies the shared RT. The client reports that per frame (bridge.h clientSyncsOnFence); pass it
    // here before renderScene. false ⇒ renderScene fence-waits its own frame before returning, i.e.
    // the pre-Tier-1 behaviour, so the reply again implies "GPU-complete". Defaults to false, so a
    // client that never calls this can never be handed a half-drawn frame.
    // mode (bridge.h clientSyncsOnFence): 0 = host must settle, 1 = client GPU-waits the fence as a
    // semaphore, 2 = client CPU-waits frameEventHandle().
    void setClientSyncsOnFence(unsigned mode);

    // TEST ONLY: N copies of a 64 MB scratch buffer added to this frame's GPU work (bridge.h devGpuBurn).
    void setDevGpuBurn(unsigned copies);
    // P3.1: render the next frame into the shared RT (no zero-copy), the UI only on the presented copy.
    void setKeepFrame(unsigned mode);   // 0 / 1 (no UI in the shared RT) / 2 (with the UI)

    // (eyeNow - bakeEye) for this frame: the mode-3 park delta the client pre-cancelled the SKY
    // payload by. Zero on the serial paths. The reflect pass needs it to place its sky mirror plane
    // at the fire-time camera height — see bridge.h's skyParkEyeDelta. Call before renderScene.
    void setSkyParkEyeDelta(const float d[4]);

    // G7 grass plasticity: the PLAYER's crush disc for this frame — xyz = world position (MW's own
    // reference point, i.e. the feet), w = radius in world units; w <= 0 means "no player disc".
    // Every other crusher is harvested host-side from the skinned bone walk; the player has to ride
    // the wire because in FIRST PERSON there is no skinned draw to harvest, which is precisely the
    // view where a missing footprint is most obvious. Call before renderScene.
    void setPlayerCrush(const float c[4]);
    void setOwnLean(const float lean[4]);   // FP3: bridge.h ownLean

    // S1 ATMOSPHERE: MW's live weather for this frame (ipc/weatherwire.h). The host turns
    // cur/next/transition into a MEDIUM through its per-weather physics table (mgeHost64/
    // atmosphere.h) — the only place in the renderer where a weather index becomes physics. An
    // invalid row (interior, menu, no world) parks the medium at Clear. Call before renderScene.
    void setWeather(const IPC::WeatherWire& w);
    void setVista(const float v[16]);   // bridge.h RenderFrameParameters::vista
    // Host-drawn UI (tasks/forge-host-ui.md P1): this frame's [UiVertexWire][uint16] list, a view into
    // IPC memory valid for the next renderScene. Null / 0 = no host UI this frame.
    void setUiList(const void* blob, unsigned vertBytes, unsigned idxBytes, unsigned rectBytes);
    // A UI-only frame (P3.5): the UI list into shared slot 0 for the client's D3D11 present (takeover only). For MW's
    // frames with no world behind them: loading screens, the load menu. False when the host does not present.
    bool renderUiOnly(unsigned uiClear);   // uiClear: IPC RenderFrameParameters::uiClear
    // Probe-GI near emitters (bridge.h pgiEmitList): DrawItemWire[] + MultiMapDrawWire[], views into
    // IPC memory valid for the next renderScene, drawn only into probe-GI captures. Null / 0 = none.
    void setPgiEmitters(const void* blob, unsigned count, unsigned bytes,
                        const void* mmBlob, unsigned mmCount, unsigned mmBytes);

    // True if the M1c opaque scene path (depth RT + opaque pipeline + descriptor sets)
    // built successfully in init(). False ⇒ renderScene returns false and the seam
    // falls back to the triangle. The server logs this so the buffered host stdout
    // isn't needed to know whether the scene path is live.
    void* d3d12Device();   // the live renderer's ID3D12Device, null before init (any thread; loadscreen.h)
    bool sceneReady();

    // M1b: build a D3D12 VB/IB per part from a packed upload blob (model-space
    // pos+normal+indices, slot-indexed; see ipc/geomwire.h) and store each in the
    // host's slot-indexed mesh array. blobBytes points at the contiguous batch;
    // byteCount is its length; partCount is the number of parts to parse. Returns
    // the number of parts successfully built. Safe to call before/independently of
    // renderFrame (M1c will draw these). No-op if Forge isn't live.
    unsigned uploadGeometry(const void* blobBytes, unsigned byteCount, unsigned partCount);

    // Phase 2 bindless texturing: parse [TexUploadWire][dds bytes]* and decode each DDS into
    // gTextures[slot] (BCn/uncompressed + mip chain), rebinding that bindless descriptor.
    // count entries, byteCount total. Returns the number built. No-op until the opaque path
    // (PerFrame set) exists. The sampler is built from the AF level passed to init().
    unsigned uploadTextures(const void* blob, unsigned byteCount, unsigned count);

    // Async texture STREAM (tasks/forge-async-texture-stream.md). Begin validates a batch of
    // [TexUploadWire][dds]* (<= IPC::kMaxStreamBatch entries, fresh client-reserved slots) and hands
    // it to the stream worker, which parses, classifies, creates and copies on its OWN queue. Returns
    // true when accepted (completion pending: the worker signals streamDoneEvent()); false when it
    // completed at once, with outBuilt/outFailedMask filled (0xFFFFFFFF built = not ready yet).
    // Finish runs on the service thread at the done event: installs every finished texture
    // (g_live.pTextures, ledgers, cold bind) and fills the receipt; false = not finished yet.
    void* streamDoneEvent();   // HANDLE; auto-reset, created on first call
    bool streamTexturesBegin(const void* blob, unsigned byteCount, unsigned count,
                             unsigned* outBuilt, unsigned* outFailedMask);
    bool streamTexturesFinish(unsigned* outBuilt, unsigned* outFailedMask);

    // Render one frame (clear + triangle) into the shared RT and leave it in a
    // state MW's D3D9Ex StretchRect can read (COMMON). Blocking: waits on the GPU
    // fence before returning, so the RPC reply implies the frame is ready.
    bool renderFrame(unsigned frameIndex);

    // M1c: render the cached opaque scene into the shared RT (depth-tested), then
    // leave it COMMON for MW's StretchRect. viewProj is 16 floats (D3DXMATRIX bytes,
    // row-major). drawBlob is an array of IPC::DrawItemWire (slot + world[16]);
    // drawCount entries, drawBytes total. Parts whose slot has no uploaded mesh are
    // skipped. Returns false if the opaque path isn't built (caller can fall back to
    // renderFrame's triangle). Blocking (fence-waits like renderFrame).
    // M-Skinning: skinnedBlob is a sequence of [SkinnedDrawWire][palette]* (geomwire.h);
    // skinnedCount items, skinnedBytes total. The host GPU palette-skins each (no per-draw
    // world matrix — the palette is world-space). drawBlob/skinnedBlob may each be null.
    // lighting = 24 floats (6 × float4): sunDir, sunCol, ambCol, fogColNear, fogParams
    // (x=fogNearStart, y=fogNearEnd), eyePos — uploaded into gFrameData after viewProj.
    // May be null (then lighting stays whatever the cbuffer last held).
    // Tier 4: multiMapBlob is an array of IPC::MultiMapDrawWire (static opaque parts with
    // dark/detail/glow sibling maps), drawn through the host's wide multimap pipeline;
    // multiMapCount items, multiMapBytes total. May be null / 0 (no multi-map parts this frame).
    // Tier 3a: lightBlob is an array of IPC::PointLightWire (world-space point lights);
    // lightCount items, lightBytes total. Uploaded into the host light cbuffer for the
    // per-pixel FFE evalOnePointLight loop. May be null / 0 (no point lights this frame).
    // SK1: skyBlob is an array of IPC::SkyDrawWire (alpha-blended sky shapes, SK1 = the gradient
    // dome); skyCount items, skyBytes total. Drawn FIRST in the colour pass with depth off + alpha
    // blend so it sits behind the opaque world. May be null / 0 (Forge sky toggle off → MW sky).
    // AT1: alphaBlob is an array of IPC::AlphaDrawWire (the scene-1 sorted-alpha world shapes,
    // CLIENT-sorted back-to-front); alphaCount items, alphaBytes total. Drawn AFTER water with
    // depth GEQUAL test + no write, per-draw blend PSO from the captured (src,dst) pair. May be
    // null / 0 (Forge Alpha Pass off → MW draws its own sorted alpha).
    // FP1a: the per-frame first-person bundle — the arms/weapon lists MW renders in its
    // own post-z-clear scene, with the ARM camera's viewProj (client-built, same
    // camera-relative convention as the main viewProj; the host applies the same
    // reverse-Z + half-pixel fixups). drawBlob = DrawItemWire[] (rigid parts),
    // skinnedBlob = [SkinnedDrawWire][palette]*. Drawn by the dedicated FP pass after
    // sorted-alpha: fresh reverse-Z depth clear, world screen-space AO/shadow masks
    // neutralized. Null ⇒ no FP pass this frame.
    struct FPScene {
        const float* viewProj = nullptr;      // 16 floats
        const void*  drawBlob = nullptr;
        unsigned     drawCount = 0;
        unsigned     drawBytes = 0;
        const void*  skinnedBlob = nullptr;
        unsigned     skinnedCount = 0;
        unsigned     skinnedBytes = 0;
        // FP1c: blended FP parts (torch flame, enchant glow) — AlphaDrawWire[] client-sorted
        // back-to-front vs the ARM camera, drawn last in the FP pass with the main alpha PSOs.
        const void*  alphaBlob = nullptr;
        unsigned     alphaCount = 0;
        unsigned     alphaBytes = 0;
        // FP1e: multi-map FP parts (a glass weapon's glow map, a detail-mapped gauntlet) —
        // IPC::MultiMapDrawWire[], the world multi-map list's exact wire format, drawn opaque in
        // the FP pass with its own GEQUAL + depth-write PSO pair and its OWN world/instance
        // windows (the world MM fill is a destructive memcpy earlier in the same command list).
        const void*  mmBlob = nullptr;
        unsigned     mmCount = 0;
        unsigned     mmBytes = 0;
    };

    bool renderScene(const float* viewProj, const float* lighting, const void* drawBlob,
                     unsigned drawCount, unsigned drawBytes,
                     const void* skinnedBlob, unsigned skinnedCount, unsigned skinnedBytes,
                     const void* multiMapBlob, unsigned multiMapCount, unsigned multiMapBytes,
                     const void* lightBlob, unsigned lightCount, unsigned lightBytes,
                     const void* skyBlob = nullptr, unsigned skyCount = 0, unsigned skyBytes = 0,
                     const void* alphaBlob = nullptr, unsigned alphaCount = 0, unsigned alphaBytes = 0,
                     // AT3: captured-alpha geometry — one blob [verts (GeomVertexWire)][indices (uint16)]
                     // (indices at capturedVertBytes). Referenced by AlphaDrawWire items with
                     // slot == IPC::kAlphaSlotCaptured. Null/0 ⇒ no captured geometry this frame.
                     const void* capturedAlphaBlob = nullptr, unsigned capturedVertBytes = 0, unsigned capturedIdxBytes = 0,
                     // WT1: per-frame water params (12 floats; see bridge.h RenderFrameParameters)
                     // + the F7 water-enable gate. Null/0 ⇒ no Forge water pass this frame.
                     const float* waterParams = nullptr, unsigned waterEnabled = 0,
                     // FP1a: first-person bundle (see FPScene above). Null ⇒ no FP pass.
                     const FPScene* fp = nullptr,
                     // R2: MW's actor ripples, nearest-to-eye first, 4 floats each
                     // (xy world, z age 0..1, w MW decal scale). Count <= IPC::kMaxActorRipples.
                     const float* actorRipples = nullptr, unsigned actorRippleCount = 0);

    // F12 debug view: 0 = normal, 1 = depth (world-distance grayscale), 2 = scatter (client-side).
    // Stored in a host global and written into FrameData.debugParams.x each renderScene.
    void setDebugMode(unsigned m);

    // Dev overlay input bridge (Stage 2): the client forwards polled mouse each frame; the host
    // pushes it into Forge UI via uiSetExternalInput. buttons bitmask: bit0=L,bit1=R,bit2=M.
    void setDevInput(int x, int y, unsigned buttons, float wheel, unsigned uiVisible);
    // Dev panel typing (client-forwarded keys, queued into ImGui before the next UI frame).
    void setDevText(const char* text, unsigned len, unsigned keys);
    void setDisplayGamma(const float g[4]);   // MW gamma slider in software (bridge.h displayGamma)
    // Frame-ahead observability: client-forwarded last-frame timings + the host-side idle
    // gap (server-measured, ms between RenderFrame exits/entries) for the Stats panel.
    void setClientStats(unsigned frameAhead, float clientWaitMs, float clientDtMs,
                        float clientMwStartMs, double hostIdleMs);

    // Dev hot-reload (F8): rebuild the compute pipelines (gtao + linearize) from the on-disk dxil,
    // no game restart. Recompile + redeploy the *_0.dxil first. Idles the queue before swapping.
    void reloadComputeShaders();

    // Perf A/B (numpad -): flip the baked distant point-light loop on/off live. Same host bool the
    // dev panel "Dist lights: enable" checkbox drives — diff the gpu-split `dl=` bracket with it.
    void toggleDistLights();

    // Dynamic distant visibility: show/hide every distant-land instance gated on a usage.data vis
    // group (unbuilt strongholds, Raven Rock colony stages, quest-toggled ruins). Fed by the enable
    // deltas the client already ships on every cell change (Server::updateDynVis). group is the
    // 1-based usage.data vis index; 0 means "ungated" and is ignored.
    void setDistantVisGroup(unsigned group, bool enable);

    // Last frame's CPU/GPU phase split, copied into the RenderFrame completion so the client can
    // plot it in Tracy (tasks/forge-host-gpu-lane.md, Tier 1). Pure reads of values renderScene
    // already computed. See ipc/hostframetimings.h for what each field means and why it exists.
    void fillFrameTimings(IPC::HostFrameTimings& out);

    // Parts actually drawn (slot valid) in the last renderScene — for diagnostics.
    unsigned lastDrawn();

    // Skinned parts actually drawn in the last renderScene — for diagnostics.
    unsigned lastSkinnedDrawn();

    // Multi-map (Tier 4) parts actually drawn in the last renderScene — for diagnostics.
    unsigned lastMultiMapDrawn();

    // Standalone scene-path exercise (init → uploadGeometry → renderScene with a dummy
    // mesh) so host-side printf/asserts are visible in a terminal. Run via --forge-scene.
    //
    // `samples` is the MSAA count to bring the probe up at, and it is a real second arm rather
    // than a convenience (M0, tasks/forge-upscale.md): since 1x acquired its own scene-referred
    // staging target and its own resolve variant, "1x" and "4x" are two different pipelines
    // through the same shaders. The probe draws a FLAT FULLSCREEN triangle, which has no edge for
    // antialiasing to act on, so the two arms must deliver IDENTICAL centre pixels — that equality
    // is the M0 gate, and it is checkable without launching Morrowind. `--forge-scene 1x`.
    bool sceneProbe(unsigned samples = 4);

    // M1: arm the motion-vector pass for the probe, and report what the field came out as.
    // sceneProbe() lives in the first ForgeRender block, above the anonymous namespace that owns
    // g_mvEnable, so these are declared here and defined beside the globals — expDisableForProbe()'s
    // exact arrangement, and for the same reason.
    //
    // ⚠ THE PROBE IS THE RIGHT HOME FOR THIS PASS'S CORE INVARIANT. Its camera is identity and does
    // not move between renderScene calls, so "a still camera produces ZERO motion" is checkable
    // there, headlessly, every run — and that is the plan's acceptance test for the pass, the one
    // that is otherwise by eye and the one the bakeEye origin error is specifically able to survive.
    void mvEnableForProbe();
    void mvReportForProbe();

    // M1 4b: the UPSCALE SEAM's probe stage (tasks/forge-upscale.md). Same arrangement and the same
    // reason as the two above — sceneProbe() lives above the anonymous namespace that owns g_live
    // and the g_upscale* knobs.
    //
    // ⚠ IT EXISTS BECAUSE EVERY OTHER PROBE FRAME RUNS AT in == out AND THEREFORE PROVES NOTHING
    // ABOUT THIS SEAM. init() seeds all three rects equal and the probe never calls setRenderSize,
    // so the upscaler takes its identity fast path — returns the source, records nothing — on every
    // frame. Narrow() calls setRenderSize the way the CLIENT does, so the input-rect derivation is
    // the thing under test rather than something poked around; Report() then says whether the pass
    // actually recorded.
    //
    // ⚠⚠ WHAT THIS CANNOT TEST is the filter's REGISTRATION. The probe's triangle is flat and
    // fullscreen, and a constant field is invariant under any partition-of-unity kernel — which
    // Mitchell(B=0) is for every C — so a half-pixel error would still return the same centre pixel.
    // That is what the in-game APL check is for; do not read a green probe as covering it.
    //
    // ⚠⚠⚠ Narrow() DRIVES setRenderSize EVEN WITH NO BACKEND ARMED, and that case is an ASSERTION,
    // not a skip: the input rect must come back EXACTLY equal to the output rect. Its first version
    // returned early there, which left the scale knob-without-a-consumer — the one state that
    // actually shipped broken, and reached the game as "scale shrinks the view" — as the one state
    // nothing headless exercised. Reproduce with MGE_HOST_KNOBS=upscaleInputScale=0.5 and NO
    // upscaleEnable: the stage must print `UPSCALE invariant OK`.
    bool upscaleProbeNarrow();
    void upscaleProbeReport();

    // Arm PIX programmatic GPU capture — MUST be called before sceneProbe()/init() so
    // WinPixGpuCapturer.dll hooks d3d12 device creation. sceneProbe wraps one renderScene.
    bool enablePixCapture();
    bool pixCaptureBegin(const wchar_t* fileName);   // programmatic capture (replay); false if not loaded
    void pixCaptureEnd();

    // Arm RenderDoc in-application capture — MUST be called before sceneProbe()/init() so
    // renderdoc.dll hooks d3d12 device creation. sceneProbe wraps one renderScene in
    // StartFrameCapture/EndFrameCapture (no Present needed). Best launched via the RenderDoc UI.
    // allowLoad: true = LoadLibrary renderdoc.dll if it is not already in the process (the probes);
    // false = attach only if the RenderDoc UI already injected it (the live game path, so a shipped
    // install never pulls the hooks in). MGE_RDOC=1 in the environment forces true.
    bool enableRdocCapture(bool allowLoad);

    // Apply MGE_HOST_KNOBS="name=value,..." from the environment to the dev knobs, ONCE at
    // startup. The perf harness runs minimized and nobody is at the dev panel, so without
    // this an A/B that turns on a checkbox simply cannot be measured by the harness. Unknown
    // names are logged and ignored — a silently-dropped typo would produce an "A/B" whose two
    // arms are the same build. See the definition in forgerender.cpp for the knob table.
    void applyEnvOverrides();

    // Print every registered MGE_HOST_KNOBS knob to stdout, sorted by name, one per line, and
    // return the count. `mgexesHost64.exe --knob-dump` — no GPU, no IPC, no Morrowind, the same
    // standalone shape as --terrain-census.
    //
    // ⚠ THIS EXISTS AS A REFACTOR ORACLE FIRST AND A TOOL SECOND. tasks/forge-host-decomposition.md
    // Phase 1 replaces four static tables with a registry, and the only honest way to show that a
    // 277-entry mechanical move changed nothing is to compare the whole table before and after. A
    // dump that needs a game session is a dump nobody runs; this one is a shell redirect.
    //
    // The format is fixed and machine-diffable — `kind<TAB>name<TAB>value<TAB>limit` — and the sort
    // is by NAME rather than by table position deliberately, so the comparison survives a change
    // that reorders registration. Registration order is otherwise unobservable (see the note above
    // the tables in forgerender.cpp), which is what makes that safe.
    //
    // It also reports DUPLICATE names and DUPLICATE pointers, because those are the only two ways
    // table order can be load-bearing, and a registry makes both easier to introduce by accident.
    int dumpKnobs();

    // Arm N whole HOST frames for programmatic RenderDoc capture, from the client's numpad-0
    // one-shot. Bracketed host-side across renderScene boundaries rather than by RenderDoc's own
    // hotkey: the host never Presents (the client does, a frame or two later), so a UI-triggered
    // capture never lands on the frame you were looking at. No-op + a loud log if RenderDoc is
    // not attached.
    void armGpuCapture(unsigned frames);

    // Arm ONE dump of the host's LINEAR scene target — hdrdump/mge_NNNN.exr (uncompressed 4xHALF,
    // the fp16 MSAA colour target resolved, BEFORE the exposure multiply and BEFORE the curve) plus
    // mge_NNNN.tga (the composited BGRA8 frame). From the client's numpad-1 one-shot or the Tonemap
    // dev panel. The only way scene-referred radiance leaves this process: every other path out goes
    // through resolve.frag, which exposes, tone-maps, encodes and dithers into 8 bits. Declines with
    // a log line on a build that is not scene-referred — there is no linear target to dump there.
    void armHdrDump();

    // Debug: read back the live shared RT centre pixel and printf it (BGRA). Used by the
    // --forge-scene probe to ground-truth the fragment output offline.
    void debugReadbackCenterPixel();

    // WHOLE-FRAME PER-CHANNEL MAXIMUM, for a question the centre pixel cannot answer.
    //
    // A format test wants to know which CHANNELS a texture lit, anywhere in the frame: a BC4 height
    // map decodes to (h,0,0,1) and a BC5 pair to (r,g,0,1), so a correct load lights ONE channel and
    // a silent fall-back to the default white lights all three equally. No pixel has to be known in
    // advance, and it also reports the signed channel imbalance, which stays readable however much
    // grey content the frame carries.
    //
    // ⚠ WHY THIS WAS WRITTEN, AND THE FIRST DIAGNOSIS WAS WRONG. With the dev panel up, the centre
    // pixel read 15,15,15 in every probe frame — including the two with stated expectations of
    // ~129 and ~248 — and every channel maximum read 255. That looked like a probe pointing at
    // background, and it was first put down to the triangle's corner missing (W/2, H/2) under the
    // fill rule. It was the PANEL: drawn into the delivered frame, its dark backdrop covered the
    // centre and its white text saturated every maximum. The probe now hides it (uiHideForProbe)
    // and the centre reads the scene again (149 and 240).
    void debugReadbackChannelMax(const char* tag);
    // Mean (B+G+R)/3 of the delivered rect, 0..255 (-1 when nothing can be read). For the PBR sign
    // test, where the surface under test IS the frame and the question is which way it moved.
    double debugReadbackMeanLuma();
    // The delivered rect's centre pixel, BGRA, returned rather than printed. For F12 mode 19 (the
    // PBR gradient-source view), which encodes its answer as a HUE — a luma cannot separate its two
    // interesting classes, because red and green were deliberately chosen at the same brightness.
    bool debugReadbackCenterBGRA(unsigned char out[4]);

    // Tier 2 diag: read back pAO (RGBA16F) and printf 3 texels — GTAO write vs graphics read.
    void debugReadbackAO();

    // Phase 1a standalone probe (--forge-dl): bring Forge up, build the land pipeline, load the
    // host-owned distant land (Data Files\distantland_xes\world + atlas) from the cwd, render it from a
    // synthetic camera into the owned RT and read back. No MW / IPC — proves the DL loader +
    // pipeline + atlas in isolation. Returns true if any land covered the frame. Run from morrowind64.
    bool renderDistantLandProbe();

    // Phase 1b standalone probe (--forge-statics): like renderDistantLandProbe, but also loads the
    // host-owned distant STATICS (static_meshes library + usage.data placements), builds the mega
    // VB/IB + per-instance stream + indirect-args for the densest exterior cell, and draws them with
    // a single cmdExecuteIndirect (instancing + bindless per-subset textures + execute-indirect) over
    // the distant land. Dumps forge_statics.tga. Proves the GPU-driven statics path in isolation.
    bool renderDistantStaticsProbe();

    // Standalone interactive world viewer (--forge-view): a real Win32 window + Forge swapchain
    // showing the host-owned distant land + statics that you fly around (WASD + arrows, Shift = fast,
    // ESC = quit). No Morrowind / IPC / client — isolates Forge renderer bugs from integration bugs
    // and iterates fast. Renders into the headless pRT (probe path) then copies pRT -> backbuffer ->
    // present, in a message loop. tasks/forge-viewer.md.
    bool worldViewer();

    // Tear down the persistent renderer (shared RT, pipeline, Forge stack).
    void shutdown();
}
