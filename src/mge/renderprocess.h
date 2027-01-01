#pragma once

#include "proxydx/d3d9header.h"
#include "ipc/geomwire.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace IPC { class Client; }
struct RenderedState;
struct FragmentState;
struct LightState;

// Present-seam spike (client side). Coordinates the out-of-process 64-bit Vulkan
// renderer: maps the host's framebuffer, drives the per-frame RenderFrame RPC, and
// composites the result as a non-destructive corner quad on MW's backbuffer just
// before Present. All gated by Configuration.UseRenderProcess; the per-frame blit is
// additionally toggled live with F11. Off = the game frame is untouched.
namespace RenderProcess {
    // Called once after the IPC host is up, from inside DistantLand::init() — i.e.
    // UNDER the "...MGE XES..." loading bar, before the first menu present. No-op unless
    // Configuration.UseRenderProcess. Brings up the seam synchronously here (DXVK
    // Vulkan-interop QI + RenderInit RPC + shared-RT import) so the cost hides behind the
    // bar instead of stalling the first menu frame. Needs the live device for the bring-up.
    void init(IPC::Client* client, IDirect3DDevice9* device);

    // A RESOLUTION CHANGE KEEPS THE HOST (12-16, tasks/forge-device-recreation.md). Morrowind changes resolution by
    // releasing its device and creating a new one, which re-runs DistantLand::init. In the D3D11 takeover the host's
    // slots are sized to the desktop, so a new back buffer that fits needs no new host: true = DistantLand::init keeps
    // the running host, its vecs and its distant land (no restart, no prewarm), and init() re-attaches the seam to
    // the new device instead of a renderInit. False (not the takeover, no live host, a bigger back buffer, an
    // upscaler at a different size) = the full restart. Call once per device creation, before init().
    bool keepHostForNewDevice(IDirect3DDevice9* device);

    // THE WARM HOLD (bridge.h giHold, host knob pgiWarm): the host is still building a new interior's probe GI, so
    // MGEProxyDevice::Present keeps MW's last image on screen (its loading screen or fade) instead of showing the frame.
    // The host ends it at pgiWarmMaxMs; this side lets go after 5 s of one unbroken hold whatever the host says.
    bool giHold();
    // MW's local-map tiles drawn by the host (maptiles.cpp; IPC::Client's calls of the same names).
    bool mapTileReady();
    void requestMapTile(std::uint32_t serial, int cellX, int cellY);
    const std::uint8_t* mapTileDone(std::uint32_t serial);
    bool pictureHeld();   // either hold is on (no side effects)
    bool loadHold();   // the picture waits for a new cell's textures (g_loadHoldT0)

    // Drive the host + composite the Forge layer into MW's frame. Called from EndScene at the
    // end of scene 0 (after renderStageBlend, before scene 1) so Forge's opaque world lands
    // BEHIND s1's sorted-alpha + first-person and post-process works on the whole composite.
    // (Was onPresent — moved earlier so the opaque layer composites in scene order.)
    //
    // Async-frame split. Kickoff: flush geom/tex, build the draw
    // lists + frame params, and START the host RenderFrame without waiting — the host
    // renders frame N while MW's own frame-N work continues. Finish: wait for the host
    // (GPU-complete fence), copy the shared RT, composite over MW's backbuffer. The two
    // must be called as a pair within one scene 0; between them NO IPC may run on either
    // channel (the client refuses it loudly — see IPC::Client::renderSceneKickoff). Every
    // kickoff early-out (seam down, F11 off, no scene data) makes the paired Finish a
    // no-op, so the pair degrades to exactly the old whole-function early-outs.
    void onStage0CompositeKickoff(IDirect3DDevice9* device);
    void onStage0CompositeFinish(IDirect3DDevice9* device);

    // Frame-start kick (async OVERLAP mode + early-kickoff frames only): dispatch the produce the
    // instant frameSetupEarly has built its inputs, instead of after frameSetupEarly returns. The
    // paired finish still runs from onStage0CompositeKickoff moments later, under the build.
    // No-op on every other path — those kick from the dispatcher as before.
    // In produce mode 3 (PARK) the dispatched job is BUILD-ONLY: it parks the payload
    // client-private and the next frame's fireParked ships it.
    void kickProduceEarly(IDirect3DDevice9* device);

    // Produce mode 3 "PARK-AND-FIRE" fire point. Called from frameSetupEarly at the START of the
    // frame — right after the camera read + grass cull, before classify/walk/build — to ship the
    // payload the worker parked LAST frame, restamped with THIS frame's camera. The host then
    // owns essentially the whole client frame (frame = max(client CPU, host wall), not the sum).
    // No-op outside mode 3 / frame-ahead / early-kickoff frames; drops the park (one repeated
    // composite frame) on a cell-epoch change between build and fire.
    void fireParked(IDirect3DDevice9* device);

    // The cell-epoch check (and purge) for every frame the park fire does NOT own, run at the same
    // frame-start point, so a purge can never land after this frame's cache walks (which are the
    // only thing that recaptures sky and first-person entries). Call right before fireParked.
    void epochCheckAtFrameStart(IDirect3DDevice9* device);

    // Produce-worker OVERLAP mode (NUMPAD8 -> 2): drains the async produce kicked at BeginScene(0)
    // so it completes within the quiescent scene-0 window (before the finish reads g_kick and before
    // mwstart(N+1) mutates the live scene graph the worker read). No-op in the OFF/FENCED modes and
    // whenever no async produce is in flight — safe to call unconditionally at the EndScene(0)
    // finish boundary, which is the ONLY place it must run.
    void waitProduce();

    // True while a kicked-off host RenderFrame awaits its Finish (the async window is
    // open). The EndScene call site uses this to skip its late kickoff when the Phase 2
    // early kickoff (BeginScene(0), gated by DistantLand::earlyForgeKickoff) already
    // fired this frame.
    bool kickoffPending();

    // Frame-ahead pipelining (on by default, numpad-* live A/B). On early-kickoff
    // frames the kickoff marks its finish DEFERRED: the EndScene(0) composite point only
    // blits the PREVIOUS host frame (onFrameAheadBlit — zero IPC, zero wait), and the
    // finish + RT copy run at the NEXT frame's BeginScene(0) (onFrameAheadCollect —
    // before frameSetupEarly, so the IPC window closes before any of the new frame's
    // RPCs need the channel). The host D3D12 frame thus overlaps the whole MW frame;
    // the composited world lags input by one frame (UI stays current). Late/warm-up
    // frames keep the same-frame finish, which also primes g_mainTex before the first
    // deferred blit. Collect additionally owns the once-per-frame dev-key poll (deduped
    // against the finish via onFramePresented's frame serial), so call it on EVERY
    // scene-0 frame, not just deferred ones.
    void onFrameAheadCollect(IDirect3DDevice9* device);
    void onFrameAheadBlit(IDirect3DDevice9* device);

    // Phase 0 (deferred wait): the previous frame's deferred finish no longer runs inside
    // onFrameAheadCollect. On NON-early / not-ready frames the caller invokes this after
    // frameSetupEarly has latched earlyForgeKickoff — it finishes+copies the pending frame at
    // BeginScene, before the MGE pipeline's scene-0 IPC needs the channel. On EARLY-kickoff
    // frames the caller skips this; the finish moves into onStage0CompositeKickoff (run late,
    // just before the kickoff reuses the channel, so the host had the whole BeginScene window to
    // finish and the exposed wait collapses to ~0). No-op unless a deferred finish is pending.
    void collectDeferredFinish(IDirect3DDevice9* device);

    // True when the current kickoff deferred its finish to the next frame's collect:
    // the EndScene composite point must blit (onFrameAheadBlit) instead of finishing.
    bool finishDeferred();

    // Display-frame tick, called from the proxy Present's scene-reset block. Drives the
    // once-per-frame dedup of the dev-key poll across the collect/finish call sites.
    void onFramePresented();

    // A0 Cut-4 probe: called right after the engine's Present returns. The span from
    // here to the next BeginScene(0) is MW's un-zoned frame start (input/sim/AI/
    // animation); onFrameAheadCollect closes it and the [hb] heartbeat reports the
    // average as mwstart=. Its magnitude decides whether a frame-start cut exists.
    void noteEnginePresentReturn();

    // [lowfps] probe: this frame's MGE frame limiter and engine Present durations (ms). Averaged
    // into the [hb] proc line and the slow-state edge lines: a Present that blocks for the slow
    // state's extra time names presentation, not the copy.
    void notePresentTiming(double paceMs, double presentMs);

    // Device-reset seam hooks (a backbuffer resolution/mode change: alt-tab fullscreen recovery,
    // window/mode switch, a mod/MWSE-driven resolution change). The proxy Reset calls these around
    // the real D3D9Ex ResetEx:
    //   preDeviceReset  — BEFORE the reset: finish any in-flight/parked host frame + idle the
    //                     produce worker so nothing is mid-submit while ResetEx tears down and
    //                     recreates the swap chain (and pumps window messages).
    //   postDeviceReset — AFTER a successful reset: re-read the new backbuffer and re-derive the
    //                     composite render size. The 2x host allocation (g_w/g_h) + the imported
    //                     host image persist across ResetEx (Ex "all other surfaces persistent"),
    //                     so there is NO host RPC and NO seam-surface rebuild.
    //   onDeviceResetFailed — on a FAILED reset (device lost/hung): mark the seam safe (skip the
    //                     composite) so MW can drive its own recovery without a stale/torn blit.
    // All no-op unless the seam came up. Called on MW's render thread (the device-creation thread).
    void preDeviceReset(IDirect3DDevice9* device);
    void postDeviceReset(IDirect3DDevice9* device);
    void onDeviceResetFailed();

    void shutdown();

    // --- M1b: opaque-geometry capture (32-bit cache -> 64-bit Forge host) ---------
    // Cheap gate the cache checks before building capture buffers: true only when the
    // seam is live and wants static opaque geometry. Avoids any cost when off.
    bool wantsGeometryCapture();

    // Provenance for the [geomflush] batch shape (tasks/forge-crossing-frame.md P0): the cache sets
    // it around the post-load window walk, so a flush reports how much of what it ships is the
    // window's (off-screen) captures vs this frame's draws. Measurement only — changes nothing shipped.
    void setWindowCapture(bool on);

    // Register a NiFlipController's whole frame list as one gFlipArrays Texture2DArray, so a flip
    // book costs ONE bindless descriptor instead of one slot per frame (a 300-frame book was a
    // third of the client's whole residency). Names are NI SourceTexture::fileName; the call is
    // idempotent per book — keyed by the first frame, so every instance playing the same book
    // shares one array. Returns false when the book is refused (non-uniform frames, unreadable, or
    // no free bucket), which simply leaves it on the per-slot path.
    bool registerFlipBook(const char* const* names, std::uint32_t count);

    // THE mode predicate: true when the Forge seam is live (g_initOk) AND the composite is ON
    // (g_enabled, F11). While true the host owns the whole frame — opaque world, distant land,
    // sky, water, depth — and MW's own draws for any of it are redundant (the full-screen
    // composite overwrites exactly those pixels), so MGE suppresses them.
    //
    // This single call replaces the former ownsOpaqueWorld / ownsDistantLand / wantsSkyCapture /
    // wantsWaterCapture family. Those were separately-toggled A/B gates from the era when each
    // takeover was landing one at a time; every takeover is now DONE and always-on, so all four
    // had collapsed to the same expression (the sky flag was latched true when SK finished, the
    // water flag when WT finished). F7 (the last per-pass toggle, water) is retired with them.
    //
    // The A/B that remains is F11: off → g_enabled false → every suppression releases and MW
    // renders its own scene. That vanilla-Morrowind fallback is also what a dead host or a
    // failed seam falls back to (g_initOk false), and it is the ONLY fallback.
    bool forgeOwnsFrame();
    bool started();   // the host runs and its pictures arrive (said once after init: a card it cannot use = false)
    // A Forge composite reached the backbuffer this frame (compositeBlitMainTex). Read by the
    // software gamma (swgamma.h) to choose per-UI-draw gamma vs one full-screen pass; cleared at Present.
    bool compositedThisFrame();
    void clearCompositedThisFrame();
    // MGE_SEAM_PROBE bits (measurement only; renderprocess.cpp g_seamProbe).
    unsigned seamProbe();

    // HOST-DRAWN UI (tasks/forge-host-ui.md P1; client env MGE_HOST_UI=1, set by MGE.ini Render Mode=Takeover with
    // MGE_D3D11_PRESENT=1: Morrowind's process presents the host's frame, d3d11present.h). True while the host owns the frame
    // and MW's UI draws are captured instead of drawn: the device's DIP hands them to captureUiDraw.
    bool hostUiActive();
    // MGE's own text (statusoverlay.cpp): one picture rectangle over the captured UI. px = left, top, right, bottom in back-buffer
    // pixels, uv the same way in the texture (a lockable one).
    void addUiQuad(IDirect3DTexture9* tex, const float px[4], const float uv[4], std::uint32_t argb);
    bool uiScreen(unsigned& w, unsigned& h);
    // The host's dev panel (F9) is up. It is drawn by the host and fed (cursor, clicks) by the frame
    // kick, so a menu's low-rate world refresh would run it at 1/8 rate: the choppy panel mouse.
    bool devUiVisible();
    // One UI-stage DrawIndexedPrimitive: transformed to clip space and fixed-function lit on the CPU,
    // appended to this frame's UI list. proj = the projection MW set (not tracked in RenderedState).
    void captureUiDraw(const RenderedState* rs, const FragmentState* frs, const LightState* lrs,
                       const D3DMATRIX* proj);
    // The other draw calls MW's UI uses (P3.5: main menu, loading screens, cursor, videos): DrawPrimitive from the
    // bound stream, and the user-pointer DrawPrimitiveUP / DrawIndexedPrimitiveUP. Lists, strips and fans; XYZ or XYZRHW.
    void captureUiDrawPrim(const RenderedState* rs, const FragmentState* frs, const LightState* lrs, const D3DMATRIX* proj,
                           D3DPRIMITIVETYPE prim, UINT startVertex, UINT primCount);
    void captureUiDrawUP(const RenderedState* rs, const FragmentState* frs, const LightState* lrs, const D3DMATRIX* proj,
                         D3DPRIMITIVETYPE prim, UINT primCount, const void* verts, UINT stride);
    void captureUiDrawIndexedUP(const RenderedState* rs, const FragmentState* frs, const LightState* lrs,
                                const D3DMATRIX* proj, D3DPRIMITIVETYPE prim, UINT minIndex, UINT numVerts,
                                UINT primCount, const void* idx, bool is16, const void* verts, UINT stride);
    // D3DTSS_ADDRESSU/V as MW set them on stages 0-1 (FragmentState does not carry them): the map's tiles
    // CLAMP, and a wrapped tile bleeds its opposite edge into a line along the tile border.
    void noteUiTexAddress(unsigned stage, bool v, unsigned mode);
    // P3.1: under the takeover MW's back buffer is never drawn. Fill it with the host's newest kept frame (the world,
    // no UI) right before something reads it: MW's save picture / screenshot (CopyRects), MGE's screenshot.
    bool fillBackBufferFromHost(IDirect3DDevice9* dev, bool withUi = false);
    // The same into any render-target surface: MW's save picture (its own 128x128 target), centre-cropped to a square.
    bool fillSurfaceFromHost(IDirect3DDevice9* dev, IDirect3DSurface9* target, bool withUi, bool squareCrop);
    // MGE's screenshot WITH UI under the takeover: asks the host for a frame with its UI in the shared RT (keepFrame 2)
    // and says when one has come back. True at once outside the takeover.
    bool keptUiReady();
    // D3DTS_TEXTURE0/1 as MW set them: applied to a UI draw's UVs when that stage's D3DTSS_TEXTURETRANSFORMFLAGS is on.
    void noteUiTexMatrix(unsigned stage, const D3DMATRIX* m);
    // D3D viewport as MW set it: a UI-stage 3D draw into a sub-rectangle (the race menu's head) is remapped from that
    // rectangle to the full screen the host UI draws in.
    void noteUiViewport(unsigned x, unsigned y, unsigned w, unsigned h, float minZ, float maxZ);
    // At MW's Present: this frame's UI list becomes the one the NEXT kick ships.
    void endUiFrame();

    // True when this frame's classify will be FIRED to the host next frame with a newer camera
    // (produce mode 3, park-and-fire). The early classify then collects a lead band past the
    // frustum's side planes (EngineCull::setFeedLead) so a fast turn does not lose the leading edge.
    bool parkFiresLater();

    // Lift the first-sight capture budget for the next `frames` builds. Called when the references
    // MW holds change (a grid shift): the host hands those references to the near path at once, so
    // the near path must be able to draw every newly held shape in that same build.
    void openCaptureGrace(unsigned frames);

    // The real IDirect3DTexture9* MW binds for the sun disc (tx_sun_05), recorded by the sky-list
    // build. MW's sky passthrough (inspectIndexedPrimitive) draws the sun AND the host draws it too;
    // where the host's semi-transparent lower dome band lets MW bleed through the composite, the two
    // suns ADD — a bright horizontal seam across the disc at the fog line ("double sun", reported
    // 2026-07-23). inspectIndexedPrimitive matches rs->texture against this and rejects MW's copy so
    // the host's sun is the only one. Pointer identity (not a name) targets tx_sun_05 exactly and
    // never a fade quad / loading bar. null until the first sky build records it (one frame of double
    // at cell load — negligible).
    IDirect3DTexture9* sunDX9Texture();

    // True when g_mainTex holds a host frame the composite can re-show. The menu freeze
    // (DistantLand::menuFreeze) requires it: with no valid frame there is nothing to re-blit and
    // freezing would leave the world blank. Also false after a host death / failed finish, which is
    // what releases the freeze back to normal rendering.
    bool hasCompositeFrame();

    // A MENU NEVER WAITS FOR THE WORLD (renderprocess.cpp, at copyHostRtToDst). While on, a host frame's
    // RT copy whose GPU work is not finished is OWED rather than waited for: the composite keeps the
    // previous frame and each blit/Present retries without blocking. menuCopyOwed() = one is pending; the
    // menu freeze kicks no new world frame until it lands. DistantLand sets it while a menu is frozen.
    void setMenuCopyNoWait(bool on);
    bool menuCopyOwed();

    // GPU time of the last host frame the client finished (the host's own timing, one frame behind).
    // The menu freeze reads it to stop its timed world refresh when the world is expensive.
    float lastHostGpuFrameMs();

    // Drop the captured-alpha buffers filling for a frame that will never be built. Only the menu
    // freeze needs this: it skips the produce, and swapCaptureBuffers() (the sole clear point) goes
    // with it, so captureAlphaDraw would otherwise accumulate for the life of the menu.
    void discardPendingCaptures();

    // Latch MW's loading-bar flag from the per-frame path. The cache's save-reload purge
    // (checkCellEpochAndPurge) needs the bar's FALLING edge to know the scene graph was rebuilt
    // under it, but it runs only on PRODUCED frames and no frame is produced during a load — so it
    // can never see the bar up on its own. frameSetupEarly reads the flag every frame regardless;
    // this hands it over. Sticky until the purge consumes it.
    void kaNoteLoadPicture(double ms);
    void noteLoadingBar(bool loading);

    // A load happened that no produced frame has acted on yet (the latch above, unconsumed).
    // frameSetupEarly's warm-up latch reads it: frameSetupEarly does not run while the bar is up,
    // so isLoadingBar() alone never resets the latch on a save load.
    bool loadPending();

    // FP1a first-person takeover: true when the seam is live AND compositing AND the player
    // is in FIRST person. Gates the cache's armCamera-root walk + the per-frame FP draw lists
    // + the FP camera crossing. False (3rd person / seam down) → MW's own first-person
    // rendering is untouched.
    bool wantsFPCapture();

    // FP1b: true when the host FP pass is live (wantsFPCapture + camera math validated) AND
    // suppression is on (default, flipped live with numpad-/). The cache walk
    // applies it by force-culling MW's arm-scene root each frame (restored once on release),
    // so MW's own first-person draws no-op while the host draws the arms.
    bool wantsFPSuppression();

    // FP camera ground-truth diagnostic (offset-from-center triage): the proxy arms this at
    // the z-only clear MW issues before its first-person scene, then forwards the next
    // view/proj it SUBMITS (post camEffects/proj-edit — exactly what rasterizes the native
    // arms). buildFPFrame diffs the latched pair against the built fpView/fpProj and logs.
    void noteFPZClear();
    // MW cleared its back buffer's colour (whole target): the next UI-only frame's background (IPC uiClear).
    void noteBackBufferClear(D3DCOLOR colour);
    void noteFPSceneTransform(bool isProj, const D3DMATRIX* m);

    // Called from the cache upload path (scenegraph_geometry_cache.cpp) for each
    // non-skinned opaque part when its model-space geometry is (re)built. Assigns the
    // part a dense host slot (keyed on the cache key), packs pos+normal+indices into a
    // pending blob, and ships it to the host on the next onPresent flush. verts/indices
    // are model-space; world transform + camera arrive per-frame in M1c.
    //
    // `modelId` = the part's NI GeometryData pointer (object identity). The dedup is on
    // (modelId, vertexCount, revision), NOT revision alone: the cache key is an NiTriShape*
    // that Morrowind RECYCLES across cell transitions, so a new object can reuse a freed
    // object's key+slot. Static meshes share revisionID (often 0), so revision-only dedup
    // skipped the re-upload and the slot kept the previous mesh ("barrel for head"). The
    // GeometryData ptr differs on reuse → forces the re-upload. Morphed parts keep their
    // data ptr but bump revisionID, so they still refresh.
    // `forceReupload` (SK1 sky) bypasses the (modelId, vertexCount, revision) dedup so a part whose
    // vertex data changes WITHOUT a revisionID bump (the sky dome's per-frame gradient) re-ships
    // every frame. Default false keeps every existing caller's dedup behaviour.
    // `uvAnim`/`uvAnimBytes` (NiUVController takeover): optional GeomUVAnimWire key-track blob
    // appended after the part's indices (flags |= kGeomFlagUVAnim); default null = no payload.
    void captureGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                         const IPC::GeomVertexWire* verts, std::uint32_t vertexCount,
                         const std::uint16_t* indices, std::uint32_t indexCount,
                         bool forceReupload = false,
                         const std::uint8_t* uvAnim = nullptr, std::uint16_t uvAnimBytes = 0,
                         std::uint64_t* hashOut = nullptr);

    // M-Skinning: capture a skinned part's bind-pose VB (model-space pos/normal +
    // per-vertex weights + packed bone indices). Like captureGeometry it assigns/reuses a
    // dense host slot (shared g_keySlot) and packs the part into the geometry blob with the
    // SKINNED flag + numBones; dedup on (modelId, vertexCount, revision) — see captureGeometry
    // for why identity (not revision alone) is required. The per-frame bone palette is
    // shipped separately (built in onPresent from the cache entry).
    void captureSkinnedGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                                const IPC::SkinnedVertexWire* verts, std::uint32_t vertexCount,
                                const std::uint16_t* indices, std::uint32_t indexCount,
                                std::uint32_t numBones, std::uint64_t* hashOut = nullptr);

    // Tier 4 multi-map: capture a STATIC opaque part carrying dark/detail/glow sibling maps,
    // with up to 4 per-vertex UV sets (GeomVertexWireMM). Like captureGeometry it assigns/reuses
    // a dense host slot (shared g_keySlot) and packs the part into the geometry blob with the
    // MULTIMAP flag; dedup on (modelId, vertexCount, revision). The per-frame ordered stage list
    // (texture slots + ops + UV sets) is built separately in buildMultiMapDrawList (onPresent).
    void captureMultiMapGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                                 const IPC::GeomVertexWireMM* verts, std::uint32_t vertexCount,
                                 const std::uint16_t* indices, std::uint32_t indexCount,
                                 const std::uint8_t* uvAnim = nullptr, std::uint16_t uvAnimBytes = 0,
                                 std::uint64_t* hashOut = nullptr);

    // Geometry dedup 1b-1 (tasks/forge-geometry-dedup.md): the cache memoises each source mesh's
    // content hash. `hashOut` on the captures above receives it whenever the dedup hashed the part
    // (left untouched otherwise; 0 = never hashed). captureAliasKnown ships a repeat instance of a
    // memoised source as an alias without its vertices: true = done (aliased, or this exact identity
    // was already shipped), false = the caller builds the wire vertices and captures as usual.
    enum GeomKind : std::uint8_t { kGeomStatic = 0, kGeomSkinned = 1, kGeomMultiMap = 2 };
    bool captureAliasKnown(std::uint8_t kind, std::uint32_t key, std::uint16_t revision,
                           std::uint32_t modelId, std::uint32_t vertexCount, std::uint32_t indexCount,
                           std::uint64_t hash);

    // AT3 captured-alpha: called from the AT1 sorted-alpha reject gate
    // (distantland.cpp inspectIndexedPrimitive) for each alpha-BLENDED DIP MW is about to skip
    // in scenes >= 1. MW already billboarded + sorted it; we Lock the live VB/IB, copy the final
    // verts + rebased indices into pending scratch, and record the draw metadata so the next
    // buildGeometryDrawLists ships the geometry and draws it in the Forge post-water sorted-alpha
    // pass — restoring NiParticles (smoke/flames) + multimap/decal/untextured blends the host
    // cache pass doesn't own. Silent no-op on any guard miss (flag off, HW-skinned, non-tri-list,
    // caps, dedup); reject at the gate is unchanged whether or not this captures.
    // `lightrs` = the device's light state for this DIP (its ambient decides MW's VFX lighting).
    void captureAlphaDraw(const RenderedState* rs, const FragmentState* frs, const LightState* lightrs);
    // [scene0-blend] triage: a blended DIP MW issued in scene 0 (outside the sorter), which
    // nothing captures and the composite covers. Logs once per texture.
    void noteScene0Blend(const RenderedState* rs);

    // Upload cost accounting (Part A, upload-debug). The geometry cache calls noteUpload()
    // once per host geom reship, tagged by cause so the [uploads] heartbeat line can break the
    // per-frame cost down and the host panel can show total KB/parts per frame. Categories are
    // derived for free from the content-gate's changed-component diff + isSkinned — no extra NIF
    // walking. `bytes` = the model-space wire payload shipped (VB verts + IB indices).
    enum UploadCat : std::uint8_t {
        kUpNew = 0,    // first upload of a part (not a reship)
        kUpSkin,       // reship on a skinned actor (NPC/creature) — expected
        kUpMorph,      // non-skinned changed=pos (morphing statics + particle-system regen)
        kUpVcol,       // changed=vcol
        kUpTopo,       // vertex/tri/uvset count change → full re-alloc
        kUpUvLeak,     // changed=uv after the UVController takeover (should be ~0)
        kUpOther,      // anything else (normals, etc.)
        kUpCount
    };
    void noteUpload(std::uint8_t cat, std::uint32_t bytes);
    // A sky shape's bytes as uploaded (GeomVertexWire): kept so a main menu vista can be saved with its sky (vista.h).
    // The fly-by (flyby.h): a save load from the menu, out of the vista to where the player will stand. Main thread, before the load.
    void flyLight(float hour, int weather, float days, int next, float ofNext);   // before flyTo: the save's own
    bool flyTo(const float player[3], float yaw);
    void voyagePart(const float* v, int nv, const unsigned short* idx, int ni, const char* texture, float alphaRef, bool coloured);   // a new game
    void newGame();   // New was pressed: no vista behind what follows
    bool voyageStart(float stern, float high);
    int voyageStep(bool skip, int* strikes);
    void voyageWords(const char* utf8);
    void voyageSound(const char* id, float moons, float storm, float hit, float faster);
    int flyState(float out[7]);   // 0 none, 1 under way, 2 the world gets ready, 3 the world shows, 4 there; out: the camera now, yaw, pitch, 0..1 of the way down, distance from the player
    void flyAim(const float eye[3], float yaw, float pitch, const float open[6]);   // every world frame: the player's own view, the room behind them (FlyBy::Way::open)
    void flyBefore();             // a hidden world frame is about to be asked for, and has been: the flight comes first
    void flyAfter();
    void flyWorldFrame();         // a world frame begins: the flight ends first
    bool noWorldYet();   // the main menu, its vistas, a flight out of it: no world picture has been kept, a screenshot is the picture itself
    // What a screenshot says about itself: Location, Position, Looking, Time, Weather, Description (all of it in a line).
    std::vector<std::pair<std::string, std::string>> pictureFacts();
    void vistaClick();   // the mouse was clicked at the main menu: beside it, the next vista comes
    void keepSkyMesh(std::uint32_t key, const void* verts, std::uint32_t vertexCount, const std::uint16_t* indices, std::uint32_t indexCount);

    // Geometry dedup 1b-0 probe (MGE_GEOM_CONTENT_PROBE=1, tasks/forge-geometry-dedup.md). The cache
    // times its content-identity gate hash and its wire build per upload; the costs land in the
    // per-load [geom-src] line next to the dedup hash. Off: contentProbeOn() is false and nothing is timed.
    bool contentProbeOn();
    double contentProbeClockMs();
    void noteCaptureCostMs(bool firstSight, double gateHashMs, double wireBuildMs);
}
