#include "renderprocess.h"
#include "framepace.h"
#include "mwstall.h"
#include "loadpicture.h"
#include "vista.h"
#include "d3d11present.h"
#include "configuration.h"
#include "ipc/client.h"
#include "ipc/geomwire.h"
#include "ipc/frametrace.h"   // MGE_FRAME_TRACE=1 timeline spans (frametrace-html.py)
#include "support/detachingthread.h"
#include "support/log.h"
#include "dxvk_interop.h"
#include "distantland.h"
#include "enchantcolor.h"
#include "mwbridge.h"
#include "scenegraph_geometry_cache.h"
#include "cachebounds.h"
#include "scenegraph.h"
#include "datahandler_view.h"
#include "worldcontroller_view.h"
#include "exactpos.h"
#include "morrowindbsa.h"
#include "statusoverlay.h"
#include "mge_tracy.h"
#include "imgui.h"
#include "proxydx/texledger.h"   // Morrowind's own texture bytes (tasks/forge-memory-shape.md)
bool MGEDInputKeyDown(unsigned dik);   // mgedinput.cpp: MW's last DirectInput keyboard read (dev panel typing)

#include <windows.h>
#include <dxgi1_4.h>   // QueryVideoMemoryInfo: Morrowind.exe's OWN VRAM
#include <algorithm>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <deque>
#include <list>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern unsigned g_testHostBurn;   // TEST ONLY: MGE_STALL_TEST's host GPU burn (mged3d8device.cpp)

namespace RenderProcess {
    void kaReclaim();       // KEEP-ALIVE FRAMES: take the frame pipeline back, at every point that settles a frame
    bool kaPresenting();    // ...the caller is the keep-alive thread, showing a frame of its own
    void kaNotePresent();   // ...and a world frame reached the window (both defined after drainPendingCopy)
    void dropPendingCopy();   // 1.5-ahead parked copy (defined with g_pendingCopy); used by lazyInit
}

namespace {
    using MGE::GeometryCache::hasBaseTex;
    using MGE::GeometryCache::isMultiMapTex;
    using MGE::GeometryCache::hasDarkTex;
    using MGE::GeometryCache::hasDetailTex;
    using MGE::GeometryCache::hasGlowTex;
    // Seam ALLOCATION size. Set at bring-up to ceiling render-scale x backbuffer (the host's
    // Forge render target + the imported VkImage + g_mainTex are all created at THIS size).
    // Falls back to 640x360 if the backbuffer can't be queried.
    UINT g_w = 640;
    UINT g_h = 360;

    // Live render-scale (supersampling). The host renders into a g_rw x g_rh sub-rect of the
    // g_w x g_h allocation; the composite samples that sub-rect and stretches it to the g_bbW x
    // g_bbH backbuffer. Changing g_renderScale (panel slider) just re-derives g_rw/g_rh and
    // restamps the host render size — no reallocation, no host re-init.
    // ⚠ THE CEILING IS A VRAM DECISION, NOT A QUALITY ONE, AND IT IS PAID WHETHER OR NOT SSAA RUNS.
    // Every scene target is allocated at ceiling x backbuffer, so a 2.0 ceiling is 2x LINEAR = 4x
    // AREA: at 2560x1600 that reserves 5120x3200 across 17 render targets and leaves ~75% of each
    // one allocated and never rendered into. Measured 2026-09-03: the host sits at 3660 MB with only
    // 178 textures resident — i.e. the fixed allocation, not the scene, is the footprint — and a
    // cell-churn run then crossed the DXGI budget (102% OVER), started the driver paging, and took
    // the frame from 105 to 64 fps. See [[project_forge_vram_overbudget_degradation]].
    //
    // So the ceiling now DEFAULTS TO OFF (1.0 = allocate exactly the backbuffer). SSAA is opt-in via
    // MGE_RENDER_SCALE at startup, which raises the ceiling to what was asked for. It has to be a
    // STARTUP decision because the shared RT, the imported VkImage and g_mainTex are all created at
    // the allocation size; the panel slider moves the render sub-rect within it and cannot grow it.
    constexpr float kRenderScaleHardCap = 2.0f;   // most the ceiling may ever be raised to
    constexpr float kMinRenderScale     = 1.0f;   // supersampling-only (no downscale)
    float g_maxRenderScale = 1.0f;                // live ceiling; 1.0 unless MGE_RENDER_SCALE asks
    float g_renderScale = 1.0f;               // live, panel-driven; [kMin..kMax]
    UINT  g_bbW = 640, g_bbH = 360;           // backbuffer (composite destination)
    UINT  g_rw = 640, g_rh = 360;             // current internal render size (<= g_w/g_h)
    // MW's full colour clear of its back buffer since the last Present (0 = none): IPC RenderFrameParameters::uiClear.
    std::uint32_t g_mwBackClear = 0;

    IPC::Client* g_client = nullptr;
    bool   g_initOk  = false;
    bool   g_enabled = true;           // composite ON by default; F11 toggles it OFF/ON
    IDirect3DTexture9* g_sunDX9Texture = nullptr;  // real tex MW binds for the sun disc; set by the
                                                   // sky-list build, read by inspectIndexedPrimitive
                                                   // to suppress MW's double-drawn sun (see header)
    int    g_debugMode = 0;            // F12 diagnostic cycle: 0=normal, 1=depth (world-distance), 2=scatter, 3=AO, 4=bent normal
    unsigned g_frame = 0;

    // Dev overlay (Stage 2): F9 toggles the in-host Forge panel; mouse is polled each frame and
    // forwarded over the renderScene RPC. The host injects it into Forge UI (uiSetExternalInput).
    bool   g_devUiVisible = false;     // F9; default off so it never blocks normal play
    HWND   g_devHwnd = nullptr;        // MW focus window (cached from device creation params)
    bool   g_reloadShadersPending = false; // F8 latched at composite finish, consumed by the next kickoff
    bool   g_distLightsTogglePending = false; // numpad- latched at composite finish; one-shot host dist-light A/B
    unsigned g_gpuCapturePending = 0;  // numpad0 latched at composite finish; N host frames of RenderDoc capture
    bool g_hdrDumpPending = false;     // numpad1 latched at composite finish; one linear-scene EXR + TGA dump
    bool   g_fpSuppressLive = true;    // FP1b: MW arm suppression; on by default, numpad-/ flips live for the A/B

    // T3 (tasks/forge-terrain.md): stop emitting MW's OWN near terrain once the host is drawing the
    // real LAND heightfield for near AND far on one LOD ladder. Two producers of one surface is the
    // seam this whole plan exists to delete — and the old handover (z-sink, nearViewRange-1152, the
    // band) has nothing left to reconcile.
    //
    // Gated on the HOST's report, not on a client setting: g_hostOwnsTerrain mirrors
    // HostFrameTimings::terrainOwned, so if the host is not actually drawing terrain (still loading,
    // load failed, panel toggle off) MW keeps drawing its own. Suppressing without that check turns
    // a double-draw into a HOLE, which is strictly worse. Cleared whenever the seam drops so an
    // F11-off frame is always vanilla.
    // No client-side override and no new key: the host's own "Draw: terrain" panel checkbox IS the
    // A/B. Unchecking it drops terrainOwned to 0, which hands the near field straight back to MW on
    // the very next frame. One switch, both halves, and the keyspace stays untouched (the free
    // numpad keys collide with the water-flow handlers' edge polls — see the note at the key block).
    bool   g_hostOwnsTerrain = false;

    // Frame-ahead pipelining: on early-kickoff frames the paired
    // renderSceneFinish + RT copy defer to the NEXT frame's BeginScene(0) collect, and the
    // EndScene(0) composite point blits the PREVIOUS host frame from g_mainTex (which the
    // copy left as a stable snapshot — the blit never reads the shared RT directly). The
    // host frame thus overlaps the WHOLE MW frame, not just scene 0. World image lags
    // input by one frame (UI stays current).
    bool   g_frameAheadLive = true;    // on by default; numpad-* flips live (A/B)
    // 1.5-ahead (tasks/forge-pipeline-depth.md P4). On a park-fired frame the collect does the
    // finish RPC only — it waits host CPU, not GPU — and parks {fence, rtSlot} in g_pendingCopy;
    // the RT copy (the host-GPU wait) moves to the blit point. The next park fire therefore goes
    // out while the host GPU is still drawing the previous frame, so the host records N+1 under
    // GPU N instead of leaving the GPU idle for its whole setup+cull+record. What is displayed, and
    // when, is unchanged: frame N still reaches g_mainTex before this MW frame's blit.
    // numpad-* cycles off -> 1-ahead -> 1.5-ahead; MGE_COPY_AT_BLIT=0|1 sets it at seam init.
    bool   g_copyAtBlit = true;
    // MGE_SEAM_PROBE (measurement only, the picture is WRONG while set): bit 0 skips the host-RT copy,
    // bit 1 the composite blit, bit 2 MW's UI draws AND the real Present (mged3d8device.cpp) — with all
    // three the client issues no GPU work in a game frame: the ceiling of tasks/forge-host-ui.md.
    // Bit 3 (8) skips the kickoff's wait for F-2's RT copy (the slot-reuse wait): its ceiling.
    unsigned g_seamProbe = 0;

    // The pipelining mode as ONE value (numpad-* and the panel's radio set it; both flags derive).
    enum PipeMode { kPipeOff = 0, kPipeAhead1 = 1, kPipeAhead15 = 2 };
    int pipeMode() { return !g_frameAheadLive ? kPipeOff : g_copyAtBlit ? kPipeAhead15 : kPipeAhead1; }
    const char* pipeModeName(int m) {
        return m == kPipeOff ? "OFF (serial)" : m == kPipeAhead1 ? "1-ahead" : "1.5-ahead (copy at blit)";
    }
    // Set, log, and SAY it on screen: a key press with no visible answer reads as a key that did
    // nothing, and this switch has no instant visual tell of its own.
    void setPipeMode(int m) {
        g_frameAheadLive = (m != kPipeOff);
        g_copyAtBlit     = (m == kPipeAhead15);
        char msg[96];
        std::snprintf(msg, sizeof(msg), "Forge pipelining: %s", pipeModeName(m));
        LOG::logline(">> [seam] %s", msg);
        StatusOverlay::setStatus(msg);
    }
    // Client produce (buildGeometryDrawLists + flush + RPC-start, D3D9-free after Tier 1a) on a
    // fresh dedicated worker. NUMPAD8 cycles 3 modes. (S5a: every mode was additionally gated on
    // !UseRenderThread — the legacy MGE render thread owned the device lock and forced a
    // MULTITHREADED device, and the two workers could not be mixed. It is gone.)
    //   0 OFF     — run inline on the MW main thread (pre-worker behaviour).
    //   1 FENCED  — Tier 1b: run on the worker, wait() immediately (serial, behaviour-identical;
    //               a correctness checkpoint that the produce runs correctly off-main).
    //   2 OVERLAP — Tier 2: on early-kickoff frames kick at BeginScene(0) and DON'T wait; wait at
    //               EndScene(0) before the finish. The produce overlaps MW's scene-0 draw window.
    //               Bounded to scene 0 on purpose: the worker reads the LIVE NI scene graph, which
    //               is quiescent during the scene-0 draw but mutated by mwstart(N+1) — deferring the
    //               wait past EndScene would race that. Non-early frames (interior/menu/warm-up)
    //               fence like mode 1 (the finish follows immediately, no window to overlap).
    int    g_produceMode = 3;          // 0 OFF / 1 FENCED / 2 OVERLAP / 3 PARK; NUMPAD8/panel cycles. DEFAULT PARK
    // The panel's REQUEST (-1 = none). A live switch applied mid-frame stranded whatever the old mode had in
    // flight (PARK -> FENCED left the host's RPC window open for good: "IPC RPC attempted inside the async
    // RenderFrame window" every frame, the world frozen). onFrameAheadCollect drains the old mode completely
    // and only then switches.
    int    g_produceModeReq = -1;

    // THE SCENE-READ GATE. The produce worker reads the LIVE scene graph (ensureLive's shapes and bone
    // palettes, lights, sky, the FP frame) while main runs on. In the overlapped modes main used to leave
    // for MW's next frame (input/sim/AI/animation) with the worker still reading, so the worker saw bones
    // MW was rewriting: an animated-dialogue head bob (written on the render event, reset by the next
    // animation update) came out as a violent shake, PARK only, gone under FENCED (user 2026-11-17).
    // Main opens the gate at every kick; the worker closes it after its last scene read; main waits for
    // it where it hands control back to MW (noteEnginePresentReturn). Only the reads are fenced — the
    // emit/sort/pack and the shared-memory half keep overlapping.
    std::mutex              g_sceneReadMx;
    std::condition_variable g_sceneReadCv;
    bool                    g_sceneReading = false;
    double                  g_sceneReadWaitMs = 0.0, g_sceneReadWaitMax = 0.0;   // heartbeat accumulators
    unsigned                g_sceneReadWaitN = 0;
    // OPT-IN (MGE_SCENE_READ_GATE=1): measured at 3.5-3.8 ms of main-thread wait per frame in PARK (dt 19.4 ->
    // 21.5-24.7 ms, ibonarsiscouncildialogzoom): main reaches Present soon after the BeginScene kick, so the
    // build's overlap is almost all with MW's next frame and fencing the reads is nearly fencing the build.
    // Kept as the A/B oracle for "a worker read raced MW" until the reads come from a main-thread snapshot.
    bool sceneReadGateOn() {
        static const bool on = [] { const char* e = std::getenv("MGE_SCENE_READ_GATE"); return e && e[0] == '1'; }();
        return on;
    }
    void sceneReadsBegin() {
        if (!sceneReadGateOn()) return;
        std::lock_guard<std::mutex> l(g_sceneReadMx); g_sceneReading = true;
    }
    void sceneReadsDone() {
        { std::lock_guard<std::mutex> l(g_sceneReadMx); g_sceneReading = false; }
        g_sceneReadCv.notify_all();
    }
                                       // (user 2026-07-18: keep overlap always on) — degrades to a
                                       // fence on non-early frames, so it's safe as the boot default.
    bool   g_produceInFlight = false;  // an async (mode 2) produce is running / not yet waited
    // Tracy host-frame fiber lane (see mge_tracy.h): the ctx spans the host's inflight window
    // (kickoff RPC issued on the produce worker -> completion drained on the main thread).
    TracyCZoneCtx g_hostZoneCtx{};
    bool          g_hostZoneOpen = false;
    double g_produceKickMs = 0.0;      // nowMs() at the async kick (overlap measurement)
    double g_produceWorkerMs = 0.0;    // last worker run duration (set by the worker)
    double g_produceBlockedMs = 0.0;   // last main-thread block at waitProduce (0 == fully hidden)
    bool   g_mainTexValid = false;     // g_mainTex holds a successfully copied host frame (deferred-blit gate)
    double g_lastBlitMs = 0.0;         // deferred EndScene blit cost, folded into the next collect's [hb]
    unsigned g_frameSerial = 0;        // Present tick (onFramePresented) — dedups the dev-key poll
    unsigned g_lastPollSerial = ~0u;   // frame serial of the last dev-key poll

    // A0 Cut-4 probe: MW frame-start span = engine Present return → BeginScene(0).
    // Everything MW does there (input, sim, AI, animation) is engine-side and has never
    // been zoned; its magnitude decides whether a frame-start no-op (Cut 4) exists at
    // all. Stamped in the proxy Present, consumed at the BeginScene(0) collect, averaged
    // into the [hb] heartbeat as mwstart=.
    double g_presentReturnMs = 0.0;    // engine Present return stamp (0 = none pending)
    // LATENCY PACING (MGE_PACE=1, margin MGE_PACE_MARGIN ms, default 2; tasks/forge-host-ui.md "the lag"). GPU-bound, MW used to
    // run as far ahead as the host's frame slots allowed: its finished frame waited ~18 ms for the host's reply, the host ~18 ms
    // for a free slot, the commands ~18 ms behind the previous GPU frame. The hold below sits at the engine Present's return,
    // BEFORE MW reads input and simulates the next frame, and lasts until that frame's fire + the host's record would land the
    // commands `margin` before the GPU runs dry (the Reflex idea). Same frame rate; the waits upstream of the GPU go to ~0.
    // Prediction: the host's GPU-idle time after the PREVIOUS fire (HostFrameTimings, QPC mod 65536, unwrapped here), pushed on
    // by this frame's fire: idle = max(fire + hostLead, idlePrev) + gpuFrame. All QPC ms (FrameTrace::qpcMs).
    struct PaceState {
        bool   on = false;
        double marginMs = 2.0;
        bool   haveHost = false;       // a prediction arrived with the last collected reply
        double idlePrev = 0.0;         // GPU idle after the previous fire (QPC ms)
        double gpuMs = 0.0, hostLeadMs = 0.0;
        bool   fired = false;          // this frame fired a park payload
        double fireQpc = 0.0;
        double presentRetQpc = 0.0;    // last Present return, AFTER the hold
        double finishWaitMs = 0.0;     // this frame's collect wait for the host reply
        double clientLeadMs = 0.0;     // EMA: Present return -> fire, minus the collect wait (MW's frame start + our setup)
        // heartbeat
        double sumSleep = 0.0, maxSleep = 0.0, sumWait = 0.0, sumLead = 0.0; unsigned n = 0, nHeld = 0;
    } g_pace;
    double g_pendingMwStart = 0.0;     // this frame's Present→BeginScene(0) gap (ms)
    // [lowfps] probe: the frame limiter and engine Present durations (notePresentTiming). The last
    // frame's pair feeds the slow-state blocks; the sums feed the [hb] proc line.
    double   g_lfPace = 0.0, g_lfPresent = 0.0;
    double   g_lfPaceSum = 0.0, g_lfPresSum = 0.0, g_lfPresMax = 0.0;
    unsigned g_lfPresN = 0;
    // [hb] frame spikes: whole-frame time (Present to Present), not only our feed. A frame whose dt
    // jumps while feed stays small lost its time in MW's own work or in DXVK (MW's device), which the
    // [spike] line (feed >= kSpikeMs) never sees. lost = the sum of dt above the running mean.
    struct FrameSpikes {
        double emaDt = 0.0; unsigned n25 = 0, n50 = 0; double lostMs = 0.0;
        double wDt = 0.0, wFeed = 0.0, wMwPre = 0.0, wPresent = 0.0, wPace = 0.0, wHost = 0.0; unsigned wFrame = 0;
        double totalLostMs = 0.0; unsigned totalN = 0;
    } g_fspk;

    // Frame-ahead observability: last-frame values shipped to the host Stats panel via
    // DevInput each kickoff (bridge.h DevInput frame-ahead fields). Set at the collect
    // (wait) and the mwstart close; read at the next kickoff — 1-frame skew, panel only.
    double g_lastWaitMsStat = 0.0;     // last residual collect wait (pipeline success metric)
    // Tier 1 event handoff: CPU ms the last RT copy spent waiting the host's frame event (part of
    // the [hb] copy= bucket; echoed alone as evw= so a host GPU tail landing on MW's main thread is
    // visible). Always 0 on the semaphore and blocking paths.
    double g_lastEventWaitMs = 0.0;
    // Frame trace: the shared-fence value of the frame the last RT copy delivered — the key that
    // ties the client's spans to the host's in the timeline.
    std::int64_t g_traceCopyFence = -1;
    // Last host phase split received over the wire (Tier 1, tasks/forge-host-gpu-lane.md). Feeds
    // the Tracy plots at the finish site and the [hb] echo below — the echo is the CHECK that the
    // x86/x64 struct actually arrived intact: its numbers must match mgeHost64.log's own
    // `host split` / `gpu split` for the same frames. Garbage or zeros here = layout mismatch.
    IPC::HostFrameTimings g_lastHostTimings{};
    // VRAM TIERS state (see updateVramFull / evictStaleTextures).
    bool g_vramFull = false;
    // LOAD HOLD (user 12-16: "hold the frame for loading, no need for a stutter; we can wait a few more ms"). From
    // the first produced frame of a new cell (door, teleport, load) the picture is held, like the GI warm hold, until
    // the new cell's textures have streamed in (or kLoadHoldMaxMs): the first frames' upload hitches and placeholders
    // happen behind the last image instead of on screen. MW's simulation runs on; only the picture waits.
    DWORD    g_loadHoldT0 = 0;          // 0 = no hold; else GetTickCount at the cell change
    unsigned g_loadHoldFrames = 0;      // presents held so far
    constexpr DWORD    kLoadHoldMaxMs = 1500;
    constexpr unsigned kLoadHoldMinFrames = 3;   // the new cell's first sights queue over the first frames
    // A save load (not a door) also waits until the frames themselves run: textures in is not enough, the first frames after
    // a load build the whole scene and took 110-190 ms each on screen.
    // Its second frame alone takes ~900 ms (every mesh and texture of the scene), hence the longer limit.
    bool     g_loadHoldSettle = false;
    constexpr DWORD kSaveLoadHoldMaxMs = 2500;
    constexpr DWORD kLoadScreenHoldMaxMs = 6000;   // our loading screen is up: a live picture can wait longer than a still one (12-23: 1 load of 70 was cut off at 2.5 s)
    unsigned g_loadHoldQuick = 0;       // frames in a row under kLoadHoldQuickMs
    double   g_loadHoldLastMs = 0.0;    // the frame before
    constexpr double   kLoadHoldQuickMs = 60.0;
    constexpr unsigned kLoadHoldQuickFrames = 4;   // (the driver still pauses 20-70 ms now and then right after the big upload)
    bool g_quietEpisode = false;   // a load or a menu freeze since the last eviction pass (noteLoadingBar, discardPendingCaptures)
    struct EvictedTex { double ms; std::uint32_t bytes; };
    std::unordered_map<std::string, EvictedTex> g_evictedAt;   // name -> when it was evicted (churn: re-sighted soon after)
    std::uint64_t g_resightCount = 0, g_resightBytes = 0;      // session: evicted, then needed again within 60 s
    constexpr double kResightWindowMs = 60000.0;
    double g_lastMwStartStat = 0.0;    // last Present-return → BeginScene(0) gap

    // --- Feeding-side spike logging --------------------------------------------------
    // Periodic FPS dips are suspected to come from the client feed (geometry/texture
    // uploads + the blocking host RPC), not the host GPU. Time each phase of onPresent
    // with QPC and, when the whole feed exceeds kSpikeMs, emit ONE breakdown line to
    // mgeXE.log so the periodic culprit (almost certainly texture streaming) is visible.
    constexpr double kSpikeMs = 10.0;  // spike-log threshold (raised from 5.0 — 5ms was log spam)
    double g_lastPresentMs = 0.0;      // for the inter-present delta (dip magnitude)

    // Baseline heartbeat: the spike log only fires on >=kSpikeMs frames, so it's BLIND to the
    // normal per-frame cost ("always slow" lives in the baseline, not the spikes). Accumulate
    // every composited frame and log avg/max over a window so the true standing-still cost and
    // its breakdown are visible without spamming.
    //
    // `overlap` = wall time between kickoff-return and finish-entry: MW frame work the host
    // render ran UNDER (recovered time). It is NOT part of `feed` — feed stays the client's
    // own cost (kickoff prep + residual wait + copy + blit), so feed is comparable across
    // fused/async modes and IS the perf baseline once the wait bucket collapses.
    constexpr unsigned kHeartbeatFrames = 300;
    struct Accum { double feed, geom, build, render, host, overlap, copy, evwait, blit, dt, mwstart; double maxFeed, maxDt; double captured; unsigned n, earlyN, pipeN;
                   unsigned atBlitN;   // pipe frames whose RT copy ran at the blit (1.5-ahead)
                   double bEnsure, bEmit, bTail, bTailEnsure, bTailScan, bTailAlpha; double bKeys;
                   double maxBuild, bCaptures; };   // Phase 0: build-split sub-probe (+ Stage 0 spike observability)
    Accum g_hb = {};

    // Phase 0 build sub-probe: decompose buildGeometryDrawLists' cost (the main-thread `build=`
    // bucket) into ensureLive (live NiTriShape read — immovable, must stay main) vs emit/dispatch
    // (our own scratch memory — a worker-offload candidate) vs the tail (offscreen casters + pose
    // refresh + alpha sort/pack). Decision gate: emit ≥ ~2ms ⇒ the emit→worker offload is worth it.
    // buildGeometryDrawLists writes these; the kickoff copies them into g_kick so accumFrameStats
    // reads them skew-free alongside build= (same 1-frame pipelined discipline as tBuild).
    double g_lastBuildEnsureLiveMs = 0.0;
    double g_lastBuildEmitMs       = 0.0;
    double g_lastBuildTailMs       = 0.0;
    double g_lastBuildTailEnsureMs = 0.0;   // live pose-refresh subset of the tail (immovable)
    double g_lastBuildTailScanMs   = 0.0;   // offscreen-caster full-cacheMap scan subset of the tail
    double g_lastBuildTailAlphaMs  = 0.0;   // alpha merge/sort/pack subset of the tail
    std::uint32_t g_lastBuildKeys  = 0;
    std::uint32_t g_lastBuildCaptures = 0;  // first-sight lazy captures during the build

    // Build-spike observability (Forge Dev panel): throttled [bspike] one-liner naming the
    // component that carried a slow build. DEFAULT OFF — hot-path logging has collapsed the
    // frame twice before (LOGF/printf lessons), so even when on it is hard-throttled >=1s
    // apart + a session cap. All three build-shrink toggles are panel-only (no keys — the
    // free numpad keys collide with the water-flow handlers' edge polls).
    bool g_buildSpikeLog = false;
    // FP2: set only while buildGeometryDrawLists emits its OFF-VIEW tail (the hidden 1st-person body,
    // see MGE::GeometryCache::offViewBodyKeys). The three emit helpers OR their list's OffView bit
    // in, so those parts reach the host's casters and reflections and never its main view.
    bool g_emitOffView = false;
    // Sky/FP membership-set drift validation (panel): run the old full-cache scans alongside
    // the set-driven consumers and log !! [memb-cmp] on any kept-key mismatch. DEFAULT OFF.
    bool g_membershipValidate = false;
    // First-sight capture budget A/B (panel): capped (default, the fix) vs unlimited (the
    // old behavior — a reveal burst captures whole in one build). See buildGeometryDrawLists.
    bool g_captureBudgetOn = true;
    constexpr int      kCaptureBudgetPerFrame   = 32;
    // Frames after a cell-epoch change during which the budget stays unlimited. Every load-door
    // transition runs purgeAll() (the one-frame-flash guard), so the WHOLE cell re-captures
    // through the budget — and the first look-around takes seconds, not 30 frames (0.2s at
    // 150fps was the "buildings appear late after interior->exterior" trickle). ~4s covers a
    // full post-transition 360; the capture spikes it allows hide inside the load hitch, and
    // steady state stays capped (the eviction parent-chain rescue prevents re-capture churn).
    constexpr unsigned kCaptureEpochGraceFrames = 600;
    // ...and a short grace opened by a change in the references MW holds (a grid shift), for the same
    // reason — see openCaptureGrace.
    unsigned g_captureGraceUntil = 0;

    // NEAR-MISS diagnostic. A classify key is a shape MW DREW this frame; the engine-cull skip drops
    // MW's own display of it on category alone, and the DL slab clips the far copy at MW's reach — so
    // every key the build fails to emit is drawn by NOBODY. Counted per reason and averaged into
    // [nearmiss]; a key missed for kNearMissStreak consecutive frames is named once (the standing-
    // still hole), and a transient burst shows up as the per-frame averages.
    enum class NearMiss : std::uint8_t { Deferred, NoEntry, NoSlot, Count };
    struct NearMissTrack { unsigned lastFrame; unsigned streak; bool named; };
    std::unordered_map<std::uint32_t, NearMissTrack> g_nearMissTrack;
    std::uint64_t g_nearMissCount[(int)NearMiss::Count] = {};
    std::uint32_t g_nearMissFrameMax = 0, g_nearMissFrameN = 0;
    unsigned      g_nearMissNamed = 0;
    constexpr unsigned kNearMissStreak = 30;
    constexpr unsigned kNearMissNameCap = 200;

    // This build's misses by reason, and the first few keys by name — a transient (one grid shift,
    // one capture burst) is only attributable from the frame it happened in.
    std::uint32_t g_nearMissBuild[(int)NearMiss::Count] = {};
    char          g_nearMissSample[3][320] = {};
    unsigned      g_nearMissBuildLines = 0;
    std::uint32_t g_nearMissFresh = 0;
    constexpr unsigned kNearMissBuildLineCap = 300;

    void noteNearMiss(std::uint32_t key, NearMiss why) {
        ++g_nearMissCount[(int)why];
        ++g_nearMissBuild[(int)why];
        ++g_nearMissFrameN;
        auto& t = g_nearMissTrack[key];
        t.streak = (t.streak != 0 && t.lastFrame + 1 == g_frame) ? t.streak + 1 : 1;
        t.lastFrame = g_frame;
        if (t.streak == 1) {   // FRESH: not missed last frame — the transient class
            if (g_nearMissFresh < 3 && g_nearMissBuildLines < kNearMissBuildLineCap) {
                MGE::GeometryCache::describeKey(key, g_nearMissSample[g_nearMissFresh], sizeof(g_nearMissSample[0]));
            }
            ++g_nearMissFresh;
        }
        if (t.streak >= kNearMissStreak && !t.named && g_nearMissNamed < kNearMissNameCap) {
            t.named = true;
            ++g_nearMissNamed;
            char desc[512];
            MGE::GeometryCache::describeKey(key, desc, sizeof(desc));
            static const char* kWhy[] = { "DEFERRED", "NO-ENTRY", "NO-SLOT" };
            LOG::logline("!! [nearmiss] %s for %u frames: %s", kWhy[(int)why], t.streak, desc);
        }
    }

    // Once per build, after the visible loop: fold this build's misses into the window, report it.
    void nearMissEndBuild() {
        if (g_nearMissFrameN > g_nearMissFrameMax) g_nearMissFrameMax = g_nearMissFrameN;
        if (g_nearMissFresh > 0 && g_nearMissBuildLines < kNearMissBuildLineCap) {
            ++g_nearMissBuildLines;
            LOG::logline("!! [nearmiss] frame=%u t=%llu fresh=%u of missed=%u (deferred=%u noEntry=%u noSlot=%u) e.g. %s | %s | %s",
                         g_frame, (unsigned long long)GetTickCount64(), g_nearMissFresh, g_nearMissFrameN,
                         g_nearMissBuild[0], g_nearMissBuild[1], g_nearMissBuild[2],
                         g_nearMissSample[0], g_nearMissFresh > 1 ? g_nearMissSample[1] : "-",
                         g_nearMissFresh > 2 ? g_nearMissSample[2] : "-");
        }
        for (auto& c : g_nearMissBuild) c = 0;
        g_nearMissFrameN = 0;
        g_nearMissFresh = 0;
        static unsigned s_builds = 0;
        if (++s_builds >= 300) {
            LOG::logline(">> [nearmiss] %u builds: deferred=%.2f noEntry=%.2f noSlot=%.2f /build, worst build=%u, named=%u",
                         s_builds, g_nearMissCount[0] / (double)s_builds, g_nearMissCount[1] / (double)s_builds,
                         g_nearMissCount[2] / (double)s_builds, g_nearMissFrameMax, g_nearMissNamed);
            s_builds = 0;
            g_nearMissFrameMax = 0;
            for (auto& c : g_nearMissCount) c = 0;
            // Drop keys not missed in the window, so the table tracks only live holes.
            for (auto it = g_nearMissTrack.begin(); it != g_nearMissTrack.end();) {
                if (g_frame - it->second.lastFrame > 2) it = g_nearMissTrack.erase(it); else ++it;
            }
        }
    }

    // Upload cost accounting (Part A). Two accumulators: g_upFrame is THIS frame's per-category
    // reship cost (parts + bytes), read into lighting[33..34] when the kickoff builds the frame
    // and then zeroed; g_upHb sums the same over the kHeartbeatFrames window for the [uploads]
    // breakdown line logged alongside [hb]. noteUpload() (called from the geometry cache) is the
    // only writer; both are single-threaded with the cache walk + kickoff.
    struct UploadAccum { std::uint32_t parts[RenderProcess::kUpCount]; std::uint64_t bytes[RenderProcess::kUpCount]; };
    UploadAccum g_upFrame = {};
    UploadAccum g_upHb    = {};

    // Async-frame split: everything the finish half needs from the kickoff half. Reset at
    // every kickoff entry; rpcPending=true only when renderSceneKickoff actually started the
    // host (finish no-ops otherwise, so every kickoff early-out stays a whole-frame no-op).
    struct KickState {
        bool rpcPending;
        bool early;     // fired from the BeginScene(0) site (DistantLand::earlyForgeKickoff latch)
        // Frame-ahead: this kickoff's finish is deferred to the NEXT frame's
        // BeginScene(0) collect; the EndScene(0) composite point blits the previous
        // frame instead of finishing. Set only on early-kickoff frames — exactly the
        // frames whose whole MW frame is already validated IPC-free on both channels.
        bool deferFinish;
        // Mid-walk geometry drain (drainPendingIfFull) fired inside the async window and
        // closed it early: renderSceneFinish already ran; the composite finish must consume
        // these stored results instead of finishing again. Load-burst frames only.
        bool rpcEarlyFinished;
        // Mode 3 (PARK): this kickoff was a frame-start fire of a parked payload
        // (fireParked). The collect keys its window-close on THIS state, not on the
        // current g_produceMode, so a NUMPAD8 switch mid-flight can never orphan it.
        bool parkFired;
        bool earlyOk;
        double earlyHostMs;
        // Host phase split captured by that early finish — the composite path must plot THESE,
        // not a fresh read, or early-finish frames would plot the previous frame's numbers.
        IPC::HostFrameTimings earlyHostTimings;
        // Tier 1: the shared frame-fence value that early finish read. Same reasoning as the
        // timings — the composite path must wait on THIS frame's value, and re-reading the shared
        // Parameters later would hand it whatever the next frame has since written.
        std::uint64_t earlyFenceValue;
        std::uint32_t earlyRtSlot;   // P3: ...and which of the host's two RTs it rendered into
        bool keepAlive;   // kicked by the keep-alive thread (its fire -> present time is not main's)
        double tEarlyFinish;
        unsigned frame;
        std::uint32_t drawCount, skinnedCount, multiMapCount, lightCount, skyCount, alphaCount;
        std::uint32_t capturedCount;   // AT3: captured blended DIPs merged into the alpha list this frame
        std::uint32_t geomParts, texCount;
        std::size_t geomBytes, texBytes;
        double dtPresent;
        double tStart, tGeomFlush, tBuild, tTexFlush, tAssign, tKick;
        double bEnsure, bEmit, bTail, bTailEnsure, bTailScan, bTailAlpha; std::uint32_t bKeys;   // Phase 0 build-split sub-probe
        std::uint32_t bCaptures;   // first-sight captures during that build (Stage 0)
    };
    KickState g_kick = {};

    // Frame-ahead finish holder. The produce worker OWNS g_kick from the moment it is kicked
    // (kickoffBody resets it), so N-1's deferred-finish state must be moved out of g_kick BEFORE
    // the kick — that hand-off is what lets the kick run ahead of the finish instead of behind it.
    // stashDeferredFinish() moves it here; doDeferredFinish() consumes it. Main thread only.
    KickState g_pendingFinish = {};

    // Host-RPC serialisation gate. The host must not begin frame N until the client has finished
    // frame N-1 and copied its RT out. (Since P3 the host alternates between TWO shared RTs, so N
    // itself only overwrites N-2's. This gate is mode 2's and still copies N-1 first; the 1.5-ahead
    // copy-at-blit is park-only — see g_copyAtBlit — and park frames never arm it.) With the kick
    // moved ahead of the finish, the worker can reach renderSceneKickoff before main has done
    // either — so the worker blocks here until main signals. In practice main's finish+copy runs
    // under the worker's ~3.5ms build and the gate is already open when the worker arrives (wait
    // ≈ 0); the block is correctness insurance, not the expected path. Armed only on the async
    // (mode 2, early-kickoff) path — every other path is main-thread-serial and leaves it open.
    inline double nowMs();   // fwd (defined below)

    std::mutex              g_finishGateMx;
    std::condition_variable g_finishGateCv;
    bool                    g_finishGateOpen = true;

    // Set by kickProduceEarly, cleared at the frame-start collect. Guards the dispatcher against
    // re-kicking (and re-waiting on) a produce that frameSetupEarly already dispatched.
    bool g_earlyKicked = false;

    void armFinishGate()  { std::lock_guard<std::mutex> l(g_finishGateMx); g_finishGateOpen = false; }
    void openFinishGate() {
        { std::lock_guard<std::mutex> l(g_finishGateMx); g_finishGateOpen = true; }
        g_finishGateCv.notify_all();
    }
    // Worker-side: block until the previous frame's finish+copy has released the shared state.
    // MAIN thread returns immediately — main is the thread that OPENS the gate, so waiting on it
    // there would self-deadlock (flushGeometry has main-thread callers on the non-async paths).
    std::atomic<std::thread::id> g_produceThreadId{};

    double waitFinishGate(const char* who) {
        if (std::this_thread::get_id() != g_produceThreadId.load(std::memory_order_relaxed)) {
            return 0.0;
        }
        std::unique_lock<std::mutex> l(g_finishGateMx);
        if (g_finishGateOpen) return 0.0;
        MGE_ZoneScopedN("Forge kickoff gate (prev finish)");
        const double t0 = nowMs();
        // BOUNDED wait — this is the ONLY unbounded wait left in the pipeline (every IPC wait caps
        // at MaxWait=60s and fails loud). The gate is normally opened by main's doDeferredFinish
        // within a few ms of the kick; an unbounded wait here turned any missed open — a circular
        // main<->worker wait, or a frame whose EndScene(0) gate-open never runs — into a PERMANENT,
        // silent freeze. Every prior "doesn't recover, no log" freeze was this. Cap it, break the
        // deadlock by proceeding, and log LOUD with the caller. Proceeding early can at worst tear
        // ONE host frame (host begins N before main copied N-1's shared RT), which self-corrects the
        // next frame — infinitely better than a hang, and now observable.
        constexpr auto kGateDeadline = std::chrono::milliseconds(500);
        if (!g_finishGateCv.wait_for(l, kGateDeadline, [] { return g_finishGateOpen; })) {
            const double waited = nowMs() - t0;
            LOG::logline("!! [gate] finish-gate WEDGED %.0fms in '%s' — breaking deadlock, proceeding "
                         "(one frame may tear)", waited, who ? who : "?");
            return waited;
        }
        return nowMs() - t0;
    }

    // Gate + probe. Called at every point where the produce crosses from client-private memory
    // into shared memory the host may still be reading for the previous frame.
    void gateOnPrevFinish(const char* who) {
        const double gateMs = waitFinishGate(who);
        if (gateMs > 0.05) {
            MGE_TracyPlot("Forge kickoff gate ms", gateMs);   // compiles out in Release
            (void)gateMs;
        }
    }

    inline double nowMs() {
        static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
        LARGE_INTEGER c; QueryPerformanceCounter(&c);
        return 1000.0 * (double)c.QuadPart / (double)freq.QuadPart;
    }

    // --- Main-thread wedge watchdog (freeze diagnostic) ------------------------------
    // Every prior freeze this session left MW's main thread wedged with NO log naming WHERE.
    // All internal waits are now bounded (finish-gate 500ms, IPC 60s) yet a freeze still
    // reproduces (user suspects alt-tab / focus loss), so a bounded-wait audit is blind. This
    // breadcrumbs the whole main-thread present pipeline into an atomic phase id + a monotonically
    // bumped tick; a detached watchdog thread notices when the tick stops advancing and logs the
    // last phase plus the focus state — the wedge names itself on the next freeze. Observe-only,
    // zero behaviour change. markMainPhase MUST be called from the MAIN thread only (never the
    // produce worker) or the breadcrumb would report the wrong thread's location.
    enum MainPhase : std::uint32_t {
        MP_MW_FRAME = 0,        // between our frames — MW input/sim/AI/anim (or paused on focus loss)
        MP_FRAME_COLLECT,       // onFrameAheadCollect entry
        MP_WAIT_PRODUCE,        // blocked on the produce worker
        MP_DEFERRED_FINISH,     // doDeferredFinish (host wait + RT copy of N-1)
        MP_FINISH_COPY,         // finishAndCopy — the host renderSceneFinish IPC wait
        MP_KICKOFF,             // onStage0CompositeKickoff (main-thread dispatch)
        MP_COMPOSITE_FINISH,    // onStage0CompositeFinish
        MP_BLIT,                // onFrameAheadBlit
        MP_COUNT
    };
    const char* const kMainPhaseName[MP_COUNT] = {
        "MW-frame(input/sim)", "frame-collect", "wait-produce", "deferred-finish",
        "finish-copy(IPC)", "kickoff", "composite-finish", "blit"
    };
    std::atomic<std::uint32_t> g_mainPhase{MP_MW_FRAME};
    std::atomic<std::uint64_t> g_mainPhaseTick{0};
    inline void markMainPhase(std::uint32_t p) {
        g_mainPhase.store(p, std::memory_order_relaxed);
        g_mainPhaseTick.fetch_add(1, std::memory_order_relaxed);
    }

    // Produce-WORKER phase breadcrumb. When main stalls in 'wait-produce' the wedge is inside the
    // worker's kickoffBody, invisible to the main breadcrumb — this names WHICH stage the worker is
    // stuck in (build-drawlists reading g_cache, a flush RPC, the kickoff RPC, …). Set from the
    // worker thread only; read by the watchdog. Observe-only.
    enum WorkerPhase : std::uint32_t {
        WK_IDLE = 0,        // between jobs / kickoffBody returned
        WK_BUILD_DRAW,      // buildGeometryDrawLists — ensureLive reads g_cache + LIVE scene graph (prime hang suspect)
        WK_BUILD_LIGHT,     // buildLightList
        WK_BUILD_SKY,       // buildSkyDrawList
        WK_BUILD_FP,        // buildFPFrame
        WK_GATE,            // gateOnPrevFinish("kickoff")
        WK_GEOM,            // flushGeometry (blocking geom RPC)
        WK_TEX,             // flushTextures (blocking tex RPC)
        WK_ASSIGN,          // assign shared draw/skinned/multimap/light/sky vectors
        WK_KICKOFF,         // renderSceneKickoff (start the host frame)
        WK_COUNT
    };
    const char* const kWorkerPhaseName[WK_COUNT] = {
        "idle/done", "build-drawlists", "build-lights", "build-sky", "build-fp",
        "gate-kickoff", "geom-flush", "tex-flush", "assign-vecs", "kickoff-rpc"
    };
    std::atomic<std::uint32_t> g_workerPhase{WK_IDLE};
    inline void markWorkerPhase(std::uint32_t p) {
        g_workerPhase.store(p, std::memory_order_relaxed);
    }

    std::atomic<bool> g_watchdogStarted{false};
    void startWedgeWatchdog() {
        bool expected = false;
        if (!g_watchdogStarted.compare_exchange_strong(expected, true)) return;
        std::thread([] {
            using namespace std::chrono;
            // A real freeze is indefinite; a legit cell-load / interior transition can pause the
            // main thread ~1-2s. 4s clears the noise and still names a true wedge fast.
            constexpr double kStallMs = 4000.0;
            std::uint64_t lastTick = g_mainPhaseTick.load(std::memory_order_relaxed);
            double lastMoveMs = nowMs();
            bool reported = false;
            for (;;) {
                std::this_thread::sleep_for(milliseconds(500));
                const std::uint64_t t = g_mainPhaseTick.load(std::memory_order_relaxed);
                const double now = nowMs();
                if (t != lastTick) {
                    if (reported) {
                        LOG::logline(">> [watchdog] main thread RECOVERED after %.1fs stall",
                                     (now - lastMoveMs) / 1000.0);
                    }
                    lastTick = t;
                    lastMoveMs = now;
                    reported = false;
                    continue;
                }
                if (!reported && now - lastMoveMs > kStallMs) {
                    const std::uint32_t ph =
                        std::min<std::uint32_t>(g_mainPhase.load(std::memory_order_relaxed), MP_COUNT - 1);
                    const HWND fg = GetForegroundWindow();
                    const std::uint32_t wph =
                        std::min<std::uint32_t>(g_workerPhase.load(std::memory_order_relaxed), WK_COUNT - 1);
                    LOG::logline("!! [watchdog] MAIN STALLED %.1fs at phase '%s' | worker at '%s' — "
                                 "foreground=%s (MW hwnd=%p fg=%p) frame=%u",
                                 (now - lastMoveMs) / 1000.0, kMainPhaseName[ph], kWorkerPhaseName[wph],
                                 (fg == g_devHwnd) ? "MW" : "OTHER", (void*)g_devHwnd, (void*)fg, g_frame);
                    reported = true;
                }
            }
        }).detach();
    }

    // Focus-transition probe: log when MW gains/loses foreground so a freeze can be correlated
    // with an alt-tab. Main thread only (called from onFrameAheadCollect).
    void probeFocusTransition() {
        static int s_lastFg = -1;
        const int fg = (GetForegroundWindow() == g_devHwnd) ? 1 : 0;
        if (fg != s_lastFg) {
            if (s_lastFg != -1) {
                LOG::logline("-- [focus] MW %s (frame=%u)",
                             fg ? "GAINED foreground" : "LOST foreground", g_frame);
            }
            s_lastFg = fg;
        }
    }

    // [lowfps] PROBE (2026-10-15): the display MW's window is on, as the slow-state lines need it. The
    // 10-14 episode sat at a flat 41.4 ms (24 Hz) with the RT copy waiting ~35 ms behind DXVK's queue
    // and cleared the moment MW lost focus — the shape of a PRESENT locked to a slow rate, not of a
    // workload. hz = the monitor's current refresh, cover = the window covers its monitor (borderless or
    // exclusive), fg = foreground, min = minimised. Cheap Win32 queries; called per heartbeat and at
    // slow-state edges only.
    void describeDisplay(char* out, size_t n) {
        const HWND h = g_devHwnd;
        unsigned hz = 0;
        int cover = 0, fg = 0, mn = 0;
        if (h) {
            MONITORINFOEXW mi = {};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfoW(MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST), &mi)) {
                DEVMODEW dm = {};
                dm.dmSize = sizeof(dm);
                if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm)) { hz = dm.dmDisplayFrequency; }
                RECT r = {};
                if (GetWindowRect(h, &r)) {
                    cover = (r.left <= mi.rcMonitor.left && r.top <= mi.rcMonitor.top
                          && r.right >= mi.rcMonitor.right && r.bottom >= mi.rcMonitor.bottom) ? 1 : 0;
                }
            }
            // By owning PID, as the [hb] proc fg does: h is the device's focus window, which need not
            // be the top-level window Windows reports as foreground (this read 0 all session).
            DWORD fgPid = 0;
            GetWindowThreadProcessId(GetForegroundWindow(), &fgPid);
            fg = (fgPid == GetCurrentProcessId()) ? 1 : 0;
            mn = IsIconic(h) ? 1 : 0;
        }
        _snprintf_s(out, n, _TRUNCATE, "hz=%u cover=%d fg=%d min=%d", hz, cover, fg, mn);
    }

    // --- M1b: opaque-geometry capture + upload -----------------------------------
    // The cache hands us model-space parts (pos+normal+indices). We assign each a
    // dense host slot, accumulate them into a pending byte blob, and flush them to
    // the Forge host in window-sized whole-part chunks at present time (a safe point
    // with no other RPC in flight). Slots are stable per cache key; re-upload only on
    // revision change. The host stores meshes slot-indexed for M1c's per-frame draw.
    // Chunked shared vec (see ipc/geomwire.h): an 8MB window as 8x1MB chunks, so the
    // Vec reservation (maxSize*windowBytes) stays small. Chunk cap = the full window.
    constexpr std::uint32_t kGeomChunkCap = IPC::kGeomWindowBytes;  // <= window (assign_bytes)
    // Mid-walk drain cap on the staging blob. A showcase-scale interior can capture ~1GB of
    // geometry in ONE cell-load walk; accumulating it all until the present-time flush killed
    // the 32-bit process (bad_alloc growing g_pendingBlob past ~700MB). Draining mid-walk is
    // safe: geometry rides its own IPC channel, and the host is never mid-frame while the
    // client walks (renderScene fence-waits before returning; only the arena-blind Hi-Z
    // prologue overlaps). Steady-state frames never come near this, so it only fires on loads.
    constexpr std::size_t kPendingFlushBytes = 32u << 20;           // 32 MB

    std::optional<IPC::VecView<IPC::GeomChunk>> g_geomVec;          // persistent geometry upload vec
    std::optional<IPC::VecView<IPC::GeomChunk>> g_drawVec;          // persistent per-frame draw-list vec
    std::optional<IPC::VecView<IPC::GeomChunk>> g_skinnedVec;       // persistent per-frame skinned draw-list vec
    std::optional<IPC::VecView<IPC::GeomChunk>> g_multiMapVec;      // persistent per-frame multi-map draw-list vec (Tier 4)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_lightVec;         // persistent per-frame point-light vec (Tier 3a)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_skyVec;           // persistent per-frame sky draw-list vec (SK1)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_alphaVec;         // persistent per-frame sorted-alpha draw-list vec (AT1)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_fpDrawVec;        // persistent per-frame FP rigid draw-list vec (FP1a)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_fpSkinnedVec;     // persistent per-frame FP skinned draw-list vec (FP1a)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_fpAlphaVec;       // persistent per-frame FP alpha draw-list vec (FP1c)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_fpMultiMapVec;    // persistent per-frame FP multi-map draw-list vec (FP1e)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_pgiEmitVec;       // probe-GI near emitters, DrawItemWire[]
    std::optional<IPC::VecView<IPC::GeomChunk>> g_pgiEmitMMVec;     // probe-GI near emitters, MultiMapDrawWire[]
    std::vector<std::uint8_t>                 g_pendingBlob;        // packed parts awaiting flush
    std::uint32_t                             g_pendingParts = 0;
    // [geomflush] batch shape (setWindowCapture): parts/bytes appended while the post-load window
    // walk ran, since the last flush. Measurement only.
    bool                                      g_windowCapture = false;
    std::uint32_t                             g_windowParts   = 0;
    std::uint64_t                             g_windowBytes   = 0;
    inline void noteWindowPart(std::size_t bytes) {
        if (g_windowCapture) { ++g_windowParts; g_windowBytes += bytes; }
    }
    // Cache key -> host slot, plus per-key cached bindless texture slots so the
    // per-frame draw-list build doesn't re-run resolveTextureSlot's normalize
    // (heap string) + string-hash find for every item every frame. A cached slot
    // is valid iff BOTH hold:
    //   - the entry's texture-name POINTER is unchanged (NiSourceTexture fileName
    //     storage is stable; NiFlipController animation swaps to a different
    //     SourceTexture = different pointer, so animated textures still re-resolve)
    //   - the epoch matches g_texEpoch (bumped when the LRU recycles a bindless
    //     slot to a new texture, which invalidates every cached slot value).
    // The cached fast path still refreshes g_slotLastUsed so the LRU stays exact.
    struct SlotInfo {
        std::uint32_t slot = 0;              // host geometry slot (stable per key)
        const char*   baseNamePtr = nullptr; // texture-name identity for baseSlot
        std::uint32_t baseSlot = 0;
        std::uint32_t baseEpoch = 0;
        const char*   ovNamePtr = nullptr;   // texture-name identity for ovSlot
        std::uint32_t ovSlot = 0;
        std::uint32_t ovEpoch = 0;           // separate epochs: one field re-validating
                                             // the other's stale slot after a recycle
                                             // would alias textures
        // PBR param map (tasks/forge-pbr-materials.md): the slot of the BASE texture's
        // <base>_paramh.dds, 0 = the base has none. Keyed on the BASE name's pointer, because the
        // param map is a property of the base texture — the same identity rule as baseSlot, with
        // its own epoch for the same aliasing reason as ovEpoch.
        const char*   paramNamePtr = nullptr;
        std::uint32_t paramSlot = 0;
        std::uint32_t paramEpoch = 0;
        // Exterior cell the part was last emitted in (stampSlotCell). evictStaleTextures lets a
        // part pin its textures only while that cell is in Morrowind's ACTIVE grid.
        std::int32_t  cellX = 0, cellY = 0;
        bool          cellKnown = false;
        // Its shadow caster SAMPLES the base texture: alpha-tested (cutout), or emissive (shadowcaster.frag's per-texel
        // carve of fixture glass). The host's persistent caster record reads the slot (lastTexAlpha) without the client
        // re-stamping it, so VRAM-pressure eviction never lifts this part's pin.
        bool          casterSamples = false;
    };
    std::unordered_map<std::uint32_t, SlotInfo> g_keySlot;
    std::uint32_t g_texEpoch = 0;            // bumped on bindless-slot LRU recycle
    // Last-shipped identity per cache key. Dedup is on (modelId, vc, rev), NOT rev alone:
    // the key is a recycled NiTriShape*, so a new object can inherit a freed key+slot; the
    // GeometryData ptr (modelId) + vertexCount disambiguate it (see captureGeometry).
    struct UploadSig { std::uint32_t id; std::uint32_t vc; std::uint16_t rev; };
    std::unordered_map<std::uint32_t, UploadSig> g_uploadedRev;    // cache key -> last sent identity
    std::uint32_t                             g_nextSlot = 0;
    // GEOMETRY DEDUP (tasks/forge-geometry-dedup.md). Vertices ship model-space, so every placed copy
    // of a mesh is byte-identical; the host keeps one arena range (a BLOCK) per unique content and
    // further instances send a header-only kGeomFlagAlias record. Keyed on {hash, vc, ic, kind} so a
    // 64-bit collision must also match both sizes, and a skinned / multimap / static mesh never aliases
    // another kind (different vertex formats, different host storage). `refs` counts the slots holding
    // the block (owner + aliases) and is dropped when a slot is QUEUED for release (drainReleasedSlots)
    // or re-uploads — always no later than the host drops it, so an alias is only ever sent for a
    // block the host still holds. Phase 3: skinned and multimap parts share blocks too (per-mesh
    // buffers on the host instead of an arena range).
    enum : std::uint8_t { kContentStatic = 0, kContentSkinned = 1, kContentMultiMap = 2 };
    struct ContentKey {
        std::uint64_t hash;
        std::uint32_t vc, ic;
        std::uint8_t  kind;   // kContent*
        bool operator==(const ContentKey& o) const {
            return hash == o.hash && vc == o.vc && ic == o.ic && kind == o.kind;
        }
    };
    struct ContentKeyHash {
        std::size_t operator()(const ContentKey& k) const {
            return (std::size_t)(k.hash ^ (k.hash >> 32) ^ ((std::uint64_t)k.vc * 0x9E3779B1u) ^ k.ic
                                 ^ ((std::uint64_t)k.kind << 29));
        }
    };
    // PHASE 2 — COLD BLOCKS. A pinned block whose last holder slot went away stays in the host arena
    // and in this table with refs = 0, on g_coldBlocks (front = cold longest). An instance shipped
    // after a later load aliases it like any live block and takes it off the list. Past the byte cap
    // the front is dropped and UNPINNED on the host (g_pendingUnpins, shipped at the next flush).
    struct BlockRef {
        std::uint32_t block;
        std::uint32_t refs;
        std::uint32_t bytes;    // vertex + index bytes the block holds in the host arena
        bool          pinned;   // created with kGeomFlagPinned: the host keeps it at refs 0
        bool          cold;     // refs == 0 and on g_coldBlocks at coldIt
        std::list<ContentKey>::iterator coldIt;
    };
    std::unordered_map<ContentKey, BlockRef, ContentKeyHash> g_blockByContent;
    std::unordered_map<std::uint32_t, ContentKey>            g_slotBlock;     // host slot -> the block it holds a ref on
    std::uint32_t                                            g_nextBlock = 0; // never reused (0 = none)
    std::list<ContentKey>                                    g_coldBlocks;    // LRU, front = oldest
    std::uint64_t                                            g_coldBytes = 0;
    std::vector<std::uint32_t>                               g_pendingUnpins; // block ids, shipped next flush

    // MGE_GEOM_ALIAS=0 is the kill switch (the A/B oracle arm). Default ON.
    bool geomAliasOn() {
        static const bool on = [] {
            const char* e = std::getenv("MGE_GEOM_ALIAS");
            return !(e && e[0] == '0');
        }();
        return on;
    }

    // MGE_GEOM_ALIAS_SKIN=0 turns off phase 3 only (skinned + multimap blocks), so it A/Bs against
    // phase 1/2. MGE_GEOM_ALIAS=0 still turns every kind off.
    bool geomAliasKindOn(std::uint8_t kind) {
        static const bool skinOn = [] {
            const char* e = std::getenv("MGE_GEOM_ALIAS_SKIN");
            return !(e && e[0] == '0');
        }();
        return geomAliasOn() && (kind == kContentStatic || skinOn);
    }

    // MGE_GEOM_KEEP_MB: the byte cap on cold blocks (phase 2). 0 = phase 1 (a block dies with its last
    // holder). A SUM bound on what the host keeps for nobody — [[feedback_content_sized_staging_buffer]].
    // The host arena starts at 256 MB with ~15-60 MB live, so the default fits without a grow.
    std::uint64_t geomKeepBytes() {
        static const std::uint64_t bytes = [] {
            const char* e = std::getenv("MGE_GEOM_KEEP_MB");
            const long mb = e ? std::atol(e) : 96;
            return (std::uint64_t)(mb > 0 ? mb : 0) << 20;
        }();
        return geomAliasOn() ? bytes : 0;
    }

    // Per load window (logged at the load that ends it): what dedup did, and what the hash cost.
    struct AliasStats {
        std::uint32_t blocks = 0;        // first sights shipped as a new block
        std::uint32_t aliases = 0;       // instances shipped as a header-only alias
        std::uint64_t aliasedBytes = 0;  // vertex+index bytes those aliases did not ship
        double        hashMs = 0.0;      // content hashing, all first uploads
        std::uint32_t revived = 0;       // of `aliases`: onto a COLD block (phase 2 — kept across a load)
        std::uint64_t revivedBytes = 0;
        std::uint32_t unpinned = 0;      // cold blocks dropped at the cap
        std::uint64_t unpinnedBytes = 0;
        std::uint32_t kindBlocks[3] = {};    // `blocks` / `aliases` split by kContent*
        std::uint32_t kindAliases[3] = {};
        std::uint64_t kindAliasedBytes[3] = {};
        std::uint32_t memoAliases = 0;   // of `aliases`: by a memoised hash, nothing built or hashed (1b-1)
        std::uint32_t memoMisses = 0;    // memoised hash whose block had died: built and hashed again
    };
    AliasStats g_aliasStats;

    void aliasWindowEnd(unsigned frame) {
        if (!geomAliasOn()) {
            return;
        }
        const AliasStats& s = g_aliasStats;
        LOG::logline(">> [geom-alias] window ending at frame %u: %u new blocks, %u aliases (%.1f MB not shipped), hash %.2f ms, live blocks %zu / slots holding %zu | kept: %u revived (%.1f MB), %u unpinned (%.1f MB), cold now %zu (%.1f / %llu MB) | blocks/aliases (MB): static %u/%u (%.1f) skin %u/%u (%.1f) mm %u/%u (%.1f) | memo %u aliases, %u misses",
                     frame, s.blocks, s.aliases, s.aliasedBytes / 1048576.0,
                     s.hashMs, g_blockByContent.size(), g_slotBlock.size(),
                     s.revived, s.revivedBytes / 1048576.0,
                     s.unpinned, s.unpinnedBytes / 1048576.0,
                     g_coldBlocks.size(), g_coldBytes / 1048576.0,
                     (unsigned long long)(geomKeepBytes() >> 20),
                     s.kindBlocks[0], s.kindAliases[0], s.kindAliasedBytes[0] / 1048576.0,
                     s.kindBlocks[1], s.kindAliases[1], s.kindAliasedBytes[1] / 1048576.0,
                     s.kindBlocks[2], s.kindAliases[2], s.kindAliasedBytes[2] / 1048576.0,
                     s.memoAliases, s.memoMisses);
        g_aliasStats = AliasStats{};
    }

    // Drop `slot`'s block ref, if it holds one. At refs 0 a pinned block goes COLD (kept, host and
    // here); an unpinned one dies with its last ref, as in phase 1.
    void dropBlockRef(std::uint32_t slot) {
        auto sb = g_slotBlock.find(slot);
        if (sb == g_slotBlock.end()) {
            return;
        }
        auto it = g_blockByContent.find(sb->second);
        if (it != g_blockByContent.end() && --it->second.refs == 0) {
            BlockRef& b = it->second;
            if (b.pinned) {
                b.cold   = true;
                b.coldIt = g_coldBlocks.insert(g_coldBlocks.end(), it->first);
                g_coldBytes += b.bytes;
            } else {
                g_blockByContent.erase(it);
            }
        }
        g_slotBlock.erase(sb);
    }

    // Trim the cold list to the cap, oldest first, queueing an UNPIN per dropped block. Run at FLUSH
    // time, after the frame's build, never at the load's bulk release: a door return makes the
    // interior cold at the same moment the exterior starts to revive, and trimming before the build
    // would drop the older exterior — the very blocks the return is about to alias.
    // HELD while the post-load window walk runs (setWindowCapture, ~50 budgeted frames): the cell
    // revives across those frames, not in the first one. The hold has a hard ceiling of twice the cap
    // so the sum stays bounded however long a window stays open.
    unsigned g_coldHoldFrame = 0;   // last frame a post-load window walk ran
    void enforceColdCap() {
        const std::uint64_t cap  = geomKeepBytes();
        const bool          hold = (g_frame - g_coldHoldFrame) <= 1u;
        const std::uint64_t lim  = hold ? 2 * cap : cap;
        while (g_coldBytes > lim && !g_coldBlocks.empty()) {
            auto it = g_blockByContent.find(g_coldBlocks.front());
            g_coldBlocks.pop_front();
            if (it == g_blockByContent.end()) {
                continue;   // cannot happen: a cold entry is erased only here
            }
            g_coldBytes -= it->second.bytes;
            g_pendingUnpins.push_back(it->second.block);
            ++g_aliasStats.unpinned;
            g_aliasStats.unpinnedBytes += it->second.bytes;
            g_blockByContent.erase(it);
        }
    }

    // Ship the queued unpins as header-only records. Unbounded per flush: an unpin only parks a range
    // the host already holds, no caster or slot work, and the queue is bounded by the cold list.
    void appendUnpinRecords() {
        for (std::uint32_t block : g_pendingUnpins) {
            IPC::GeomPartWire hdr = {};
            hdr.flags = IPC::kGeomFlagUnpin;   // vertexCount = indexCount = 0 -> header-only
            hdr.block = block;
            const std::size_t at = g_pendingBlob.size();
            g_pendingBlob.resize(at + sizeof(hdr));
            memcpy(g_pendingBlob.data() + at, &hdr, sizeof(hdr));
            ++g_pendingParts;
        }
        g_pendingUnpins.clear();
    }

    // Forget every block (a fresh host has an empty table).
    void clearBlocks() {
        g_blockByContent.clear();
        g_slotBlock.clear();
        g_coldBlocks.clear();
        g_coldBytes = 0;
        g_pendingUnpins.clear();
    }
    // Deferred host-slot release queue. Evicted keys resolve to their (old, monotonic, never-reused)
    // host slot immediately in drainReleasedSlots, but the release SENTINEL is shipped a bounded
    // number per flush (appendBoundedReleaseRecords) so a mass eviction can't flood the blocking
    // geometry RPC at present time. Same produce-thread context as g_keySlot/g_pendingBlob → no lock.
    std::vector<std::uint32_t>                g_pendingReleaseSlots;
    // Per-flush release cap. Freeze evidence: 517 release parts in one flush cost 5.49ms host-side
    // (~10us each) and the backlog blew the 32MB staging cap. 64/flush ~ 0.7ms, backlog drains over
    // frames. Slots are monotonic so deferral is always safe (a late release only frees a dead mesh).
    constexpr std::uint32_t                   kMaxReleasesPerFlush = 64;
    std::vector<std::uint8_t>                 g_drawScratch;        // packed DrawItemWire[] this frame
    std::vector<std::uint8_t>                 g_skinnedScratch;     // packed [SkinnedDrawWire][palette]* this frame
    std::vector<std::uint8_t>                 g_fpDrawScratch;      // packed FP rigid DrawItemWire[] this frame (FP1a)
    std::vector<std::uint8_t>                 g_fpSkinnedScratch;   // packed FP [SkinnedDrawWire][palette]* this frame (FP1a)
    std::vector<std::uint8_t>                 g_fpAlphaScratch;     // packed FP AlphaDrawWire[] this frame (FP1c, back-to-front)
    std::vector<std::uint8_t>                 g_fpMultiMapScratch;  // packed FP MultiMapDrawWire[] this frame (FP1e)
    std::vector<std::uint8_t>                 g_pgiEmitScratch;     // probe-GI near emitters: DrawItemWire[] this frame
    std::vector<std::uint8_t>                 g_pgiEmitMMScratch;   // ...and MultiMapDrawWire[]
    std::vector<std::uint8_t>                 g_multiMapScratch;    // packed MultiMapDrawWire[] this frame (Tier 4)
    std::vector<std::uint8_t>                 g_lightScratch;       // packed PointLightWire[] this frame
    std::vector<IPC::LightGoboWire>           g_lightGoboScratch;   // G3: the parallel gobo side array

    // PARK-LAG CORRECTION for the player's own geometry.
    //
    // Park mode builds frame N's payload on the worker and fires it at the start of N+1 with a
    // restamped camera: v_view = (v_rel + bakeEye - eyeNow)·R_now. For anything world-anchored
    // that resolves to (world - eyeNow)·R_now — exactly right, and the whole point of the restamp
    // (no camera latency). For the PLAYER it is exactly wrong: the body ships as (pcBake -
    // bakeEye), so it renders at (pcBake - eyeNow) when it wants (pcNow - eyeNow). The error is
    // one frame of the player's own motion, and because the camera tracks the player it is fully
    // correlated with the camera — which is why it reads as the body sliding off centre and
    // catching up when you stop, while nothing else in the world looks late.
    //
    // Same disease and same cure as the camera-anchored sky (see the pre-cancel in
    // flushAssignAndKick): record where the player's transforms landed in the scratch, then add
    // the player's own bake→fire delta back before the bytes are assigned. Deltas come from the
    // player NODE, not the eye — in 3rd person the camera also ORBITS a standing player, and an
    // eye delta would shove the body sideways on a pure mouse-look.
    struct PlayerPatch {
        std::uint8_t  scratch;   // 0 = static, 1 = skinned palette, 2 = multimap
        std::uint32_t at;        // byte offset of the FIRST translation
        std::uint32_t count;     // translations at 64-byte stride (bone count; 1 for rigid)
    };
    std::vector<PlayerPatch>                  g_playerPatch;
    // The carried torch rides the same correction: byte offsets of its PointLightWire::posRadius in
    // g_lightScratch. Left uncorrected it lit and shadowed from one frame behind the corrected body,
    // so walking threw the body's shadow out in FRONT of you (user 2026-11-15).
    std::vector<std::uint32_t>                g_playerLightPatch;
    double                                    g_playerBake[3] = {};
    float                                     g_playerBakeM[9] = {};   // root rotation x scale at build (pos*M)
    bool                                      g_playerBakeValid = false;
    std::uint64_t                             g_buildCacheFrame = 0;   // cache frame the build read
    // The bake, taken on MAIN at the frame-start kick (kickProduceEarly), right after the cache walk
    // that captured the body's transforms. The worker used to read the player node live at build
    // start, while MW was already moving the player for the next frame: the body's transforms (main
    // walk, frame N) and the bake (worker, part N+1) disagreed by a frame of motion, so the welded
    // correction left the 1st-person body visibly OFF the camera in PARK/OVERLAP — lagging in a
    // flyby, ahead when walking (user 2026-11-19; FENCED cured it). Also the live read that crashed
    // (playerRootXform on the worker, 2026-11-19). `frame` = the cache frame it belongs to.
    struct PlayerBakeSnap { bool taken = false; bool valid = false; std::uint64_t frame = 0;
                            double t[3] = {}; float m[9] = {}; };
    PlayerBakeSnap                            g_playerSnap;
    unsigned                                  g_seamSkipRun = 0;       // consecutive no-payload seam skips

    // markSubtreePlayer stamps the body subtree every 3rd-person frame, so a stale stamp from an
    // earlier frame never counts — which is what keeps a piece of equipment you just dropped from
    // being dragged along by the correction.
    inline bool isPlayerOwned(const MGE::GeometryCache::CachedGeometry& e) {
        return g_playerBakeValid && e.playerFrame == g_buildCacheFrame;
    }

    // CAMERA-RELATIVE translation of a rigid entry (world rows 12..14): float(T - eye), with T the
    // entry's exact double translation under ExactPos kRigid, else its stored float one — mode 0
    // is float(stored - eyePos), bit for bit the old `world[12..14] -= eyePos`. Also feeds the
    // [exactpos] shipped-vs-exact diagnostic. See exactpos.h.
    inline void shipEntryT(float out[3], const MGE::GeometryCache::CachedGeometry& e) {
        MGE::ExactPos::rel(out, &e.worldTransformD3D[12], e.worldT,
                           MGE::ExactPos::on(MGE::ExactPos::kRigid));
        MGE::ExactPos::noteShipped(MGE::ExactPos::kShipRigid, e.isFP, out, e.worldT);
    }


    // Offscreen shadow casters: skinned + multimap NPC parts this far (world units) from the eye
    // are re-emitted for shadowing even when frustum-culled, so their shadows don't freeze/lose
    // parts as they leave view. ~2r of the largest shadow lights; bounded to a few NPCs indoors.
    constexpr float kShadowCasterRadius = 2048.0f;
    // H2-A: plain statics this near the eye are re-emitted EVERY frame when off screen, not seeded once
    // per cell — the host's near probes draw the near content within pgiNearAct (350 u) of the camera
    // into their reflections from this frame's list, so a barrel behind you belongs in it.
    constexpr float kProbeContentRadius = 512.0f;

    // Live near-actor pose refresh (fixes the offscreen dyn-shadow drift). Offscreen movers
    // were re-emitted from CACHED palettes, which the geometry cache only refreshes on the
    // eviction sweep (~every 30 frames) — so a still-animating offscreen NPC's shadow baked a
    // 30-frame-stale pose and SNAPPED every 30 frames (measured: skinnedΔ=0 for 29f, ~1.9u
    // spike on the 30th). ON = fresh pose every frame; OFF = the old 30-frame-stale re-emit (A/B).
    //
    // This ensureLive()s OFFSCREEN keys, which is only safe because GeometryCache now holds a real
    // engine reference to every cached shape (g_geomRefs), pinning it alive for as long as we hold
    // the key. It shipped originally on the argument that these movers are radius-gated (2048u) →
    // "near ⇒ alive" — which is a PROXIMITY argument, not a liveness one. A scene teardown (save
    // load) frees near and far alike, and this path then dereferenced the freed shapes: crash
    // 2026-07-13, AV in ensureLive → NI::Pointer::claim. Distance never implied liveness; only
    // owning a reference does.
    bool g_shadowLiveNearActors = true;

    // --- P2 light identity tracking -------------------------------------------------------
    // Persistent per-light id across frames, keyed by the scene-graph snapshot's stable
    // NI::PointLight* (PointLight::source). Feeds the host shadow manager a real identity
    // (P2 = log-only; P3 holds a shadow slot on the id instead of the position-tolerance
    // hack). A live light keeps its id; the id is RECYCLED (fresh + NEW flag) when the same
    // pointer resurfaces after a long gap (a freed NiLight's address reused) OR teleports
    // farther than max(2r, floor) in one step (cell-door swap onto the same address).
    struct LightTrack {
        std::uint32_t id;
        std::uint32_t lastFrame;    // g_frame it was last seen
        float         lastPos[3];   // world position when last seen (for moved / teleport test)
        // Actor-held lights (an NPC's / creature's torch) only — see actorLightSmooth in buildLightList.
        double        rawPrev[3];   // last frame's walked position
        double        rawChange[3]; // the walked position at its last change
        double        vel[3];       // per-frame velocity between the last two changes
        std::uint32_t changeFrame;  // g_frame of the last change (0 = none yet)
    };
    std::unordered_map<const void*, LightTrack> g_lightTracks;
    std::uint32_t                               g_nextLightId = 1;   // 0 = "no identity"
    constexpr std::uint32_t kLightIdGapFrames = 10;      // gap > this frames -> recycle id
    constexpr float         kLightIdJumpFloor = 512.0f;  // teleport floor (min of the 2r/floor test)
    constexpr float         kLightMovedEps    = 0.5f;    // moved flag threshold (world units)
    constexpr std::uint32_t kLightTrackEvict  = 300u;    // drop map entries unseen this long

    // Cell-change shadow eviction. A load-door transition (interior<->interior/exterior, fast
    // travel, coc) discontinuously swaps the resident geometry AND recycles NiPointLight
    // addresses, so a lantern in the NEW cell can inherit an OLD cell's light id (address reuse
    // inside the recycle window at a similar local position) and, host-side, keep sampling the
    // previous cell's cached shadow tile — the "shadows from another interior" bug. This monotonic
    // epoch is bumped on any such transition (shipped in lighting[19]); the host evicts every
    // shadow slot + stale caster record when it changes, and the client drops all identity tracks
    // so every new-cell light takes a fresh id. Continuous exterior walking never trips it.
    std::uint32_t                               g_cellEpoch = 0;
    constexpr float         kCellTeleportDist = 8192.0f;   // one MW cell moved in ONE frame = teleport
    // MW's loading bar was up since the last cell-epoch check ⇒ the scene graph was rebuilt under
    // the cache. Set by noteLoadingBar from the per-frame path, consumed by checkCellEpochAndPurge.
    // STICKY on purpose: the two run on different cadences (every frame vs produced frames only).
    bool                                        g_sawLoadingBar = false;
    // This frame's cell-epoch check already ran at frame start (epochCheckAtFrameStart, before the
    // cache walks); kickoffBody consumes it instead of checking a second time after them.
    bool                                        g_epochCheckedAtStart = false;

    // --- Produce mode 3 "PARK-AND-FIRE" ---------------------------------------------------
    // The worker builds frame N's payload into the client-private scratch vectors and PARKS it
    // (no flush/assign/RPC); at the START of frame N+1 (frameSetupEarly, camera fresh, window
    // closed) the main thread fires it with a restamped camera (fireParked). The payload parks
    // IN PLACE: the scratch vectors are cleared only at the start of the next build, and the
    // fire (main, frame start) always precedes the next worker kick in the same frameSetupEarly
    // — zero copy. Only counts + the FP bundle + the build-time eye need holding here.
    // Invalidated (a) at every kickoffBody entry (a serial/inline kickoff supersedes it),
    // (b) at fire on a cell-epoch mismatch (teleport between build and fire → drop, one
    // repeated composite frame), (c) at fire on a POV flip (see bake3rd), (d) on fire (consumed).
    // Statics near/far handover: MW's ACTIVE exterior cell set plus how far MW's own cull reaches,
    // so the host can clip its distant-statics LOD proxies at the same plane the NEAR path stops at
    // (both drawing = the handover z-fight; neither = a hole). MW culls per NiTriShape against its
    // view distance, so that plane is what `reach` means — the host slices the proxies there rather
    // than dropping whole objects. Read straight off DataHandler::exteriorCellData[9] — the engine's
    // own residency table, no detour. Only a cell confirmed LOADED counts; everything else
    // (background-loading, unloading, world edge, no DataHandler) leaves its bit clear so the host
    // keeps drawing DL there. The CENTRE bit is the valid flag: without the player's own cell there
    // is nothing to trust, and the host falls back to its fixed near-cut distance.
    //
    // ⚠ SNAPPED WHEN THE DRAW LIST IS BUILT, not when it is fired. The mask and the held-reference
    // version describe which references the near path covers, and in park mode the payload is fired
    // a frame after it was built: reading them at fire time handed the host the NEXT frame's cells
    // with THIS frame's draw list — on a grid shift, DL cut for a whole cell row the fired near set
    // did not carry yet.
    struct NearCellsSnap {
        std::int32_t  x = 0, y = 0;
        std::uint32_t mask = 0;
        float         reach = 0.0f;
        std::uint32_t refsVersion = 0;
        float         fwd[3] = { 0.0f, 1.0f, 0.0f };   // the classify camera's forward (view-Z axis)
    };
    NearCellsSnap snapNearCells() {
        NearCellsSnap n;
        n.refsVersion = DistantLand::nearRefsVersion;
        n.fwd[0] = DistantLand::eyeVec.x; n.fwd[1] = DistantLand::eyeVec.y; n.fwd[2] = DistantLand::eyeVec.z;
        if (MWBridge::get()->IsExterior()) {
            void* dh = MGE::SceneGraph::getDataHandler();
            if (dh) {
                n.x = MGE::DataHandlerView::centralGridX(dh);
                n.y = MGE::DataHandlerView::centralGridY(dh);
                for (std::size_t i = 0; i < MGE::DataHandlerView::EXT_CELL_DATA_COUNT; ++i) {
                    void* ecd = MGE::DataHandlerView::exteriorCellData(dh, i);
                    if (!MGE::DataHandlerView::exteriorCellLoaded(ecd)) { continue; }
                    void* cell = MGE::DataHandlerView::exteriorCellRecord(ecd);
                    // Grid coords come from the cell record, not the slot index — the CellGrid
                    // slot order never has to be assumed correct.
                    const int dx = MGE::DataHandlerView::cellExteriorGridX(cell) - n.x;
                    const int dy = MGE::DataHandlerView::cellExteriorGridY(cell) - n.y;
                    if (dx < -1 || dx > 1 || dy < -1 || dy > 1) { continue; }
                    n.mask |= 1u << ((dy + 1) * 3 + (dx + 1));
                }
                // MW's cull reach = its view distance (the engine culls subtrees on view-z against
                // it — the same bound distantland.cpp's cache gate uses). nearViewRange is that
                // value, re-read every frame in adjustFog.
                n.reach = DistantLand::nearViewRange;
            }
        }
        if (n.reach <= 0.0f) { n.mask = 0; }   // no reach ⇒ nothing to hand over
        return n;
    }

    struct ParkedPayload {
        bool valid = false;
        NearCellsSnap nearCells;              // at BUILD (see snapNearCells)
        std::uint32_t epoch = 0;              // g_cellEpoch at build → fire-time invalidation
        // POV at build. The camera restamp re-aims the payload with the CURRENT camera, and a
        // 3rd→1st switch moves the camera INSIDE the head — so frame N's body geometry, which was
        // perfectly correct behind a 3rd-person camera, gets re-aimed from inside itself and you
        // see the inside of your own head for exactly one frame. No transform patch can fix that:
        // the body must not be DRAWN, and whether to draw it was decided a frame before MW
        // changed its mind. So treat a POV flip the way a teleport is treated — the payload
        // describes a world that no longer exists. Dropping repeats one composite frame, which
        // during a POV cut is invisible; drawing it is not.
        bool bake3rd = true;
        double bakeEye[3] = {};               // ExactPos::eye() at build (payload's relative space)
        std::uint32_t drawCount = 0, skinnedCount = 0, multiMapCount = 0,
                      lightCount = 0, skyCount = 0, alphaCount = 0;
        IPC::FPFrame fpFrame;                 // shipped VERBATIM at fire — self-consistent
        std::uint32_t fpDraws = 0, fpSkinnedDraws = 0, fpAlphaDraws = 0,
                      fpMMDraws = 0;                    // (pose N, arm-cam N) bundle
        bool fpHave = false;
        std::uint32_t capturedEmitted = 0;    // AT3 captured count at build (g_capturedEmitted snapshot)
        double tBuildEnd = 0.0, buildMs = 0.0;   // telemetry (parkAge at fire)
    };
    ParkedPayload g_park;

    std::vector<std::uint8_t>                 g_skyScratch;         // packed SkyDrawWire[] this frame (SK1)
    std::vector<std::uint8_t>                 g_alphaScratch;       // packed AlphaDrawWire[] this frame (AT1, back-to-front)

    // --- AT3 captured-alpha (particles/smoke/flames restored under Forge) ------------
    // MW already did the CPU billboarding + sort for these blended DIPs before the reject gate
    // (distantland.cpp inspectIndexedPrimitive). captureAlphaDraw Locks the live VB/IB, copies
    // the final verts + rebased indices into pending scratch DURING frame N, then the NEXT
    // buildGeometryDrawLists (kickoff N+1) merges them into the sorted-alpha list (ONE sort with
    // the cached blends) and ships the geometry to the host. Single-buffered: one pending scratch,
    // consumed + cleared at the next consume. 1-frame-late particle positions are accepted (they
    // were invisible before this feature); camera-relative subtraction uses the CURRENT eyePos at
    // emit so there is no swim.
    struct CapturedAlphaRec {
        std::uint32_t vertexBase, vertexCount;   // into g_capVertScratch
        std::uint32_t indexBase, indexCount;     // into g_capIdxScratch
        float world[16];                          // ABSOLUTE model->world (emit subtracts eyePos)
        float centroid[3];                        // ABSOLUTE world-space centroid (depth sort)
        std::uint32_t texIndex;
        std::uint32_t srcBlend, destBlend;
        float alphaRef;
        std::uint32_t vColSource;
        float matDiffuse[3], matAmbient[3], matEmissive[3], matAlpha;
        // FFE stages beyond the base map (dark/detail/glow folded into the same DIP) — see
        // IPC::AlphaDrawWire::stages. packMMStage-encoded, uvSet always 0.
        std::uint32_t stageCount;
        std::uint32_t stages[3];
        std::uint32_t cullFlags;   // IPC::kAlphaCull* from MW's own D3DRS_CULLMODE for this DIP
    };
    // CONSUME/SHIP side (produce WORKER only): buildGeometryDrawLists reads g_capRecs, appends FP
    // particles to g_capVertScratch/g_capIdxScratch, and the kickoff ships them. Filled by the swap
    // below from the main-thread INCOMING buffers — never written by captureAlphaDraw directly.
    std::vector<IPC::GeomVertexWire> g_capVertScratch;   // consumed/shipped verts (frame N-1)
    std::vector<std::uint16_t>       g_capIdxScratch;    // consumed/shipped indices (frame N-1)
    std::vector<CapturedAlphaRec>    g_capRecs;          // consumed records (frame N-1)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_capturedVec;   // shipped at kickoff ([verts][indices])
    // Host-drawn UI state (tasks/forge-host-ui.md P1; see hostUiActive / captureUiDraw).
    int  g_hostUiEnv = -1;
    std::vector<IPC::UiVertexWire> g_uiIn, g_uiReady;
    std::vector<std::uint16_t>     g_uiInIdx, g_uiReadyIdx;
    std::vector<std::uint16_t>     g_uiInRects, g_uiReadyRects;   // x,y,w,h per clip rect (pad index - 1)
    std::optional<IPC::VecView<IPC::GeomChunk>> g_uiVec;
    struct UiTex { std::uint32_t slot; std::string name; std::uint32_t serial; };   // serial: proxyTexWriteSerial at upload
    std::unordered_map<IDirect3DTexture9*, UiTex> g_uiTex;
    std::uint32_t g_uiTexSerial = 0, g_uiRejects = 0;
    // [verts][uint16 indices][uint16 x,y,w,h rects] into the UI vec, and its three byte counts for the next render RPC.
    // HUD COST (12-16, "only the realtime HUD matters for fps"): MW's CPU time inside the four capture entry points (the
    // VB/IB locks included: that part is the D3D9 runtime's, DXVK or native) and the per-kick pack. Reported every 300
    // world frames by endUiFrame, split into frames with no menu (the HUD) and frames with one.
    struct UiCost { double capMs = 0.0, packMs = 0.0; std::uint32_t draws = 0; };
    UiCost g_uiCostFrame;
    struct UiCapTimer {
        double t0 = nowMs();
        ~UiCapTimer() { g_uiCostFrame.capMs += nowMs() - t0; ++g_uiCostFrame.draws; }
    };

    void packUiList() {
        const double tPack0 = nowMs();
        struct PackTime { double t0; ~PackTime() { g_uiCostFrame.packMs += nowMs() - t0; } } packTime{ tPack0 };
        const std::uint32_t vb = (std::uint32_t)(g_uiReady.size() * sizeof(IPC::UiVertexWire));
        const std::uint32_t ib = (std::uint32_t)(g_uiReadyIdx.size() * sizeof(std::uint16_t));
        const std::uint32_t rb = (std::uint32_t)(g_uiReadyRects.size() * sizeof(std::uint16_t));
        static std::vector<std::uint8_t> blob;
        blob.resize((size_t)vb + ib + rb);
        std::memcpy(blob.data(), g_uiReady.data(), vb);
        std::memcpy(blob.data() + vb, g_uiReadyIdx.data(), ib);
        if (rb) { std::memcpy(blob.data() + vb + ib, g_uiReadyRects.data(), rb); }
        if (g_uiVec->assign_bytes(blob.data(), (std::uint32_t)blob.size())) {
            g_client->setNextUiList(g_uiVec->id(), vb, ib, rb);
        }
    }
    // P3.1 MW'S BACK-BUFFER READS (save picture, screenshot) UNDER THE TAKEOVER. The back buffer is never drawn there, so
    // a read returned black. The host keeps some frames in the shared RT (keepFrame: a menu is open, every 8th frame),
    // without the UI; the newest one is copied into MW's back buffer right before MW (or MGE) reads it.
    std::atomic<bool> g_keepFrameWant{ false };
    struct KeptFrame { bool valid = false; std::uint64_t fence = 0; std::uint32_t rtSlot = 0; std::uint32_t frame = 0; };
    KeptFrame g_lastKept;     // no UI: MW's save picture
    KeptFrame g_lastKeptUi;   // with the UI: MGE's screenshot with UI (requested, keepFrame 2)
    bool g_keepUiWant = false;
    std::uint32_t g_keepUiReqFrame = 0;
    // A world kick since MW's last Present (P3.5): a Present without one is a frame with no world behind it.
    std::atomic<bool> g_worldKickSincePresent{ false };
    // At the kick: the UI MW drew last frame goes out with this frame's world.
    void shipUiList() {
        g_worldKickSincePresent.store(true, std::memory_order_release);
        if (g_hostUiEnv != 1 || !g_uiVec || g_uiReady.empty() || g_uiReadyIdx.empty() || !g_client) { return; }
        packUiList();
    }
    // Old-msoc double-draw guard: (bindless slot << 32 | vertCount) of every cached blended shape
    // the host already draws; a captured DIP that matches one is a duplicate and is skipped.
    //
    // The key used to be the GPU TEXTURE POINTER, which silently stopped working for flip books.
    // A NiFlipController at secondsPerFrame=0.0067 (150 fps) rebinds a different
    // IDirect3DTexture9* nearly every displayed frame, so the pointer the worker recorded never
    // matched the one MAIN saw — Enhanced Light's magelight quad was drawn TWICE every frame
    // (Route C base x dark, plus an AT3 base-only copy blended on top = the "too bright" orb).
    // Keying on the RESOLVED BINDLESS SLOT fixes it: since the flip-array work every frame of a
    // book encodes as bit15|bucket<<11|layer, so masking the LAYER off yields one value for the
    // whole book, and both sides already resolve that slot for their own draw.
    // Slot 0 (unnamed / host default white) is NEVER inserted or matched — a pointer key kept
    // unnamed draws distinct, a slot key would alias every unnamed draw of the same vertCount.
    inline std::uint64_t alphaDedupKey(std::uint32_t texSlot, std::uint32_t vertCount) {
        const std::uint32_t book = IPC::isFlipSlot(texSlot)
                                 ? (texSlot & ~IPC::kFlipLayerMask) : texSlot;
        return ((std::uint64_t)book << 32) | (std::uint64_t)vertCount;
    }
    // The one exception to "slot 0 never matches": a FLIP-BOOK FRAME MW HAS NOT BOUND BEFORE. MW creates
    // a frame's GPU texture the first time it draws it, AFTER the worker's refreshAnimatedTexture visit
    // could have named it, so that frame's first DIP reaches captureAlphaDraw unnamed (slot 0), skipped
    // the dedup and drew as a WHITE copy over the cached book (the mages-guild orb's 300-frame sray fan,
    // 12-07: a white "flower" flickering through the book's whole first cycle after entering the cell).
    // Every cached flip-animated blend therefore also records this key; an unnamed DIP whose
    // (triangle, vertex) counts match one is that unregistered frame and is dropped. The high half is a
    // sentinel no bindless slot reaches (slots fit 16 bits), the triangle count narrows the alias.
    inline std::uint64_t alphaDedupUnnamedFlipKey(std::uint32_t triCount, std::uint32_t vertCount) {
        return ((std::uint64_t)(0xFFFF0000u | (triCount & 0xFFFFu)) << 32) | (std::uint64_t)vertCount;
    }
    // DOUBLE-BUFFERED (2026-07-21): the WORKER clears+builds g_alphaDedup in buildGeometryDrawLists
    // while MAIN's captureAlphaDraw reads it — the same worker-build/main-read race as the capture
    // scratch. Reading it directly made the glow-window blended-MM draw flicker white/orange (main
    // read the set before the worker inserted the window's key → dedup miss → MW's AT3 white drew
    // too; worse at distance = later insert order). swapCaptureBuffers() swaps the worker's freshly
    // built set into g_alphaDedupActive at the drained dispatch, and MAIN reads ONLY g_alphaDedupActive
    // (the PREVIOUS frame's completed set — 1 frame late, fine since the visible set changes slowly).
    std::unordered_set<std::uint64_t> g_alphaDedup;         // WORKER builds (clear + insert)
    std::unordered_set<std::uint64_t> g_alphaDedupActive;   // MAIN reads (stable prev-frame snapshot)
    // Per-frame texture-slot memo for the CONSUME side (FP-particle append): rs.texture ptr -> slot.
    std::unordered_map<IDirect3DTexture9*, std::uint32_t> g_capTexMemo;

    // CAPTURE/INCOMING side (MAIN thread only): captureAlphaDraw appends here during MW's scene
    // render. swapCaptureBuffers() (main, at the per-frame produce dispatch, AFTER waitProduce drains
    // the previous worker) std::swaps these into the consume-side buffers above and clears these, so
    // MAIN's fill and the WORKER's consume/ship always touch DIFFERENT vectors under produce OVERLAP.
    // Single-buffered before (2026-07-21): main's push_back realloc raced the worker's iterate/clear,
    // handing torn CapturedAlphaRec.world[16] (90°/stretch) and torn vertex ranges (vanish) — the
    // "wrong geometry frames" on flames/smoke + the glow-window alpha quad. The swap point is drained
    // by waitProduce and re-kicked, both full barriers, so no atomics are needed (as with g_drawScratch).
    std::vector<IPC::GeomVertexWire> g_capInVerts;       // captured verts, filling for frame N
    std::vector<std::uint16_t>       g_capInIdx;         // captured indices, filling for frame N
    std::vector<CapturedAlphaRec>    g_capInRecs;        // captured records, filling for frame N
    std::unordered_map<IDirect3DTexture9*, std::uint32_t> g_capInTexMemo;   // main's per-frame slot memo
    // Swap the just-filled INCOMING captures onto the consume/ship side and reset incoming for the new
    // frame. Call on the MAIN thread at the produce dispatch, AFTER waitProduce (previous worker done)
    // and BEFORE the kick / inline kickoffBody + this frame's captureAlphaDraw appends.
    void swapCaptureBuffers() {
        std::swap(g_capVertScratch, g_capInVerts);
        std::swap(g_capIdxScratch,  g_capInIdx);
        std::swap(g_capRecs,        g_capInRecs);
        std::swap(g_capTexMemo,     g_capInTexMemo);
        g_capInVerts.clear();
        g_capInIdx.clear();
        g_capInRecs.clear();
        g_capInTexMemo.clear();
        // Hand the worker's just-built alpha-dedup set to MAIN (captureAlphaDraw reads Active only).
        // The worker refills g_alphaDedup next frame (it clears at buildGeometryDrawLists start).
        std::swap(g_alphaDedup, g_alphaDedupActive);
    }
    // Drop counters (one-shot logged): lock fail / cap overflow / INDEX32 rebase / no-name-white.
    std::uint32_t g_capDropLock = 0, g_capDropCap = 0, g_capDropIdx32 = 0, g_capNoName = 0;
    // AT3 extra-stage drops: a dark/detail/glow stage sampling UV set 1+ that the single-UV
    // captured VB cannot carry (see captureAlphaDraw). Non-zero means the documented limit is
    // being hit by real content and the captured path needs a wide-vertex variant.
    std::uint32_t g_capStageUVDrop = 0;
    // [alpha-dedup] Is the (texture, vertexCount) dedup key eating LIVE particle draws?
    // World particles are never cached shapes ("not NiTriShapes, not captured by the cache walk"),
    // so the dedup must never drop one — but its key is a coarse alias, and a particle system whose
    // count momentarily makes vertCount match a cached blend on the SAME texture hashes identically
    // (a 1-particle flame and a cached flame billboard are both a 4-vert 2-tri quad). Particle counts
    // vary per frame, so such a draw would drop and undrop = flicker. Count drops and the distinct
    // keys they hit; a nonzero, FLUCTUATING count is the flicker's signature.
    std::uint32_t g_capDedupDrops = 0;        // this frame
    std::uint32_t g_capDedupDropsMin = ~0u, g_capDedupDropsMax = 0;   // over the log window
    std::uint32_t g_capDedupWindow = 0;
    // Captured blended DIPs merged into the alpha list this frame (heartbeat cap=N). Set in
    // buildGeometryDrawLists before the records are cleared; read into KickState at kickoff.
    std::uint32_t g_capturedEmitted = 0;

    // --- Phase 2 bindless texture residency (client) ---
    // Each unique texture (by normalized name) gets a dense bindless slot; its raw DDS bytes
    // are loaded once via BSA::loadFileBytes and shipped to the host (which decodes into
    // gTextures[slot]). Misses/oversize map to slot 0 (host default white) and are cached so
    // we don't retry. Rides the geometry channel's chunked vec (g_texVec).
    std::optional<IPC::VecView<IPC::GeomChunk>> g_texVec;           // persistent texture upload vec
    // Texture residency (g_texSlot + g_slotName/g_slotLastUsed + g_nextTexSlot/g_texEpoch +
    // g_texPendingEntries/Bytes/Count) is mutated from TWO threads: the produce worker's build
    // (buildGeometryDrawLists -> resolveTextureSlot) AND the MAIN thread's captured-alpha proxy
    // interception (captureAlphaDraw -> resolveTextureSlot). produce-off-main OVERLAPS them by
    // design, so a concurrent emplace/rehash on g_texSlot corrupted the heap (crash walking a torn
    // std::string key in _Forced_rehash, 2026-07-20). This mutex serialises the whole subsystem.
    // NEVER held across a blocking IPC RPC — flushTextures swaps the blob out under the lock and
    // RPCs on the local copy (holding it across texUploadBlocking would be a new 60s-freeze class).
    std::mutex                                g_texResidencyMx;
    std::unordered_map<std::string, std::uint32_t> g_texSlot;       // normalized name -> bindless slot
    // A cached miss (slot 0) is PERMANENT for the session when the file is absent or too large: the
    // data files do not change between cells. Most misses are _paramh/_paramh_np companion probes,
    // ~700 per exterior, and re-probing them after every load cost ~28 ms of 40 us file-system misses
    // on the return frame. Only a STAGING failure (out of memory, not a bad file) is worth retrying;
    // those names are listed here and dropped at the next load's bookkeeping.
    std::unordered_set<std::string>           g_texRetryMiss;
    std::uint32_t                             g_nextTexSlot = 1;    // 0 = host default white
    // Staged texture uploads awaiting flush: ONE ENTRY PER ELEMENT ([TexUploadWire][dds]), never a
    // single contiguous blob. This was a `std::vector<std::uint8_t>` that every staged entry was
    // appended to, and in a 32-bit process that is a loaded gun. kickoffBody resolves the WHOLE
    // frame's first-seen texture set before flushTextures runs, so a cell load stages everything at
    // once: measured 568 MB on one load (273 MB of base textures + 213 MB of 4096 _paramh + 82 MB of
    // 4096 _paramd), and a geometric regrow at that size needs old+new live — ~1.4 GB of CONTIGUOUS
    // address space. Morrowind is 4GB-patched but heavily fragmented, so the regrow threw
    // std::bad_alloc on the produce worker, where nothing catches it: uncaught -> fail-fast
    // c0000409, the "crash at load" of 2026-09-17. It died appending a 1.4 MB file; its own size was
    // never the point. Per-entry elements cap the largest single allocation at one window
    // (kTexWindowBytes, 32 MB) and, as a bonus, make the requeue below a splice instead of an
    // insert-at-front that memmoved half a gigabyte.
    std::deque<std::vector<std::uint8_t>>     g_texPendingEntries;  // one [TexUploadWire][dds] each
    std::size_t                               g_texPendingBytes = 0;// sum of the above (stats + budget)
    std::uint32_t                             g_texPendingCount = 0;
    // NOTE: no staging budget. Chunking (above) is what makes the peak survivable; rationing it by
    // refusing to resolve textures is not, because "deferred" and "white" are the same return value
    // and the callers memoise. The peak itself is capped at the SOURCE — see the mip-slice plan in
    // tasks/forge-pbr-materials.md.
    // LRU eviction over the client's bindless range [1, kMaxTextures-kDlReserve). Residency is
    // cumulative all session (no per-cell reset), so without eviction a long traversal exhausts the
    // slots and every NEW near texture goes white ("near white far from spawn"). Recycle the
    // least-recently-used slot instead. g_frame is the LRU clock.
    std::vector<std::string>                  g_slotName;           // slot -> name (for eviction; size kMaxTextures)
    std::vector<std::uint32_t>                g_slotLastUsed;       // slot -> last g_frame it was referenced
    // H2 occupancy (external audit PR #2 items 1/2). The audit read this pool as "no eviction,
    // hard-bounded per session" — stale: the LRU above recycles. What was genuinely silent is the
    // PRESSURE. Recycling is not free (each one bumps g_texEpoch, forcing a re-resolve of every
    // cached slot), and thrash — recycling a slot that was used THIS frame — means the working set
    // does not fit and some texture is drawing white. That warning used to be a `static bool`:
    // one line per session, then unbounded silence. Now counted and surfaced in the heartbeat.
    std::uint64_t                             g_texRecycles = 0;    // LRU evictions, session total
    std::uint64_t                             g_texThrashes = 0;    // recycled a slot used this frame

    // STALE-TEXTURE EVICTION (tasks/forge-memory-shape.md). The LRU above only ever recycles once the
    // range is FULL, and the host frees a texture only when its slot is re-uploaded, so residency
    // ratcheted to 872 slots (~3.2 GB of mostly-unsampled textures) and never came back down.
    // evictStaleTextures releases a slot when BOTH hold:
    //   - no live g_keySlot part INSIDE MORROWIND'S ACTIVE GRID names it (base / overlay / param).
    //     The active 3x3 is the gone-signal: a texture only cells behind the grid use stops being
    //     pinned the moment the grid moves on (and indoors every live part pins). Every cross-frame
    //     copy of a slot lives in a SlotInfo in g_keySlot, so after a release the SlotInfos still
    //     naming it (outer-ring parts) are cleared in the same pass and re-resolve by name — no epoch
    //     bump, no re-resolve storm. The host's persistent shadow-caster records carry the base slot
    //     of a live key; an outer-ring key is a cell or more away, beyond the sun cascades.
    //   - it has not been referenced for g_texEvictAgeFrames. Every per-frame consumer that resolves
    //     by name (multimap stages, captured alpha, sky, FP, glow) stamps g_slotLastUsed, so the age
    //     covers them — and doubles as the hysteresis that stops a door hop re-uploading a cell.
    // Released slots go on g_texFreeSlots and are reused before the range grows; the host is told
    // with a zero-length TexUploadWire flagged kTexUploadRelease, and retires the texture.
    std::vector<std::uint32_t>                g_texFreeSlots;
    std::vector<std::uint32_t>                g_slotBytes;          // slot -> DDS bytes shipped (eviction log)
    std::uint32_t                             g_texEvictAgeFrames = 600;   // MGE_TEX_EVICT_FRAMES; 0 = off
    std::uint64_t                             g_texEvictions = 0;   // session totals
    std::uint64_t                             g_texEvictedBytes = 0;

    // ---- Texture I/O thread (tasks/forge-crossing-frame.md P1) -----------------------------------
    // The frame after a crossing spent 13-17 ms of the BUILD (which main's waitProduce blocks on in
    // park mode) reading texture files: the stream lane's full files (~4.5 ms read + ~5 ms copying
    // each into a fresh vector) and the prefetch drain's first sights (a 2 ms read cap, 4.5-6 ms
    // measured). None of those bytes is needed THIS frame. So one thread reads them ahead and the
    // build only takes reads that have FINISHED: stream entries gather straight from the read buffer
    // into the stream window, prefetch resolves hand their bytes to resolveTextureSlotEx.
    //
    // The thread touches no residency state and takes no residency lock; BSA reads are positional
    // (BSA::readAt), so they need none. A request is a refcounted TexIoRead: whoever drops the last
    // ref (a consumer, or the thread finding the request abandoned) frees the bytes. Bytes read but
    // not yet consumed are capped (kTexIoMaxHeldBytes): this is a 32-bit process, and an unbounded
    // read-ahead of 21 MB 4K maps would be the content-sized buffer again
    // ([[feedback_content_sized_staging_buffer]]). MGE_TEX_IO_THREAD=0 = read inline in the build.
    struct FirstSightBytes {
        void*    data = nullptr;   // malloc'd: the full file, or the LOD placeholder when `deferred`
        unsigned size = 0;
        bool     deferred = false; // the full file streams later (data = placeholder, or null)
        bool     found = false;    // false = a miss (the slot goes white)
    };
    // resolveTextureSlotEx's first-sight read, factored out so it can run on any thread: the
    // placeholder decision (deferAllowed) is made by the caller under the residency lock and carried.
    FirstSightBytes readFirstSight(const std::string& name, bool dataTexture, bool deferAllowed) {
        FirstSightBytes r;
        if (deferAllowed) {
            // The LOD library carries the PBR companions too since 2026-09-20, so a _paramh can have
            // a stand-in like any base map. Bakes made before that have none, and a param map then
            // defers with nothing to show.
            r.deferred = BSA::loadDistantLodBytes(name.c_str(), &r.data, &r.size) && r.data && r.size > 0;
            if (!r.deferred && r.data) { std::free(r.data); r.data = nullptr; r.size = 0; }
            if (!r.deferred && dataTexture) {
                r.deferred = BSA::fileExists(name.c_str(), true);
            }
        }
        if (r.deferred) {
            r.found = true;
            return r;
        }
        // skipDistantStatics=true: the Forge near path must NOT pick the distantland\statics
        // downscaled-LOD copies (they blur near geometry) — resolve loose Data Files -> BSA.
        if (BSA::loadFileBytes(name.c_str(), &r.data, &r.size, true) && r.data && r.size > 0) {
            r.found = true;
        } else {
            if (r.data) { std::free(r.data); }
            r.data = nullptr;
            r.size = 0;
        }
        return r;
    }

    constexpr std::uint64_t kTexIoMaxHeldBytes = 48ull << 20;
    struct TexIoRead {
        enum Kind : std::uint8_t { kFull, kFirstSight };
        std::string       name;
        Kind              kind = kFull;
        bool              dataTexture = false;   // kFirstSight only
        bool              deferAllowed = false;  // kFirstSight only: the decision the read was made under
        FirstSightBytes   r;                     // kFull: data/size/found only
        std::atomic<bool> done{ false };
        ~TexIoRead();
    };
    using TexIoHandle = std::shared_ptr<TexIoRead>;

    class TexIo {
    public:
        bool on() const { return m_thread.joinable(); }
        void start() {
            if (on()) { return; }
            m_stop = false;
            m_thread = std::thread([this] { run(); });
        }
        void stop() {
            {
                std::lock_guard<std::mutex> lk(m_mx);
                m_stop = true;
                // Complete what never ran as a failed read, so no consumer still holding one waits on it
                // forever (the stream stage stops at an unfinished head).
                for (auto& q : m_queue) { q->done.store(true, std::memory_order_release); }
                m_queue.clear();
            }
            m_cv.notify_all();
            if (m_thread.joinable()) { m_thread.join(); }
        }
        ~TexIo() {
            // Normal teardown stops the thread in RenderProcess::shutdown. If that never ran, a joinable
            // std::thread here would std::terminate, and joining under the loader lock can deadlock.
            if (m_thread.joinable()) { m_thread.detach(); }
        }
        // Queue a read. With the thread off, read it now (MGE_TEX_IO_THREAD=0: today's inline reads).
        TexIoHandle submit(std::string name, TexIoRead::Kind kind, bool dataTexture = false, bool deferAllowed = false) {
            auto h = std::make_shared<TexIoRead>();
            h->name = std::move(name);
            h->kind = kind;
            h->dataTexture = dataTexture;
            h->deferAllowed = deferAllowed;
            if (!on()) {
                read(*h);
                return h;
            }
            {
                std::lock_guard<std::mutex> lk(m_mx);
                m_queue.push_back(h);
            }
            m_cv.notify_one();
            return h;
        }
        void release(std::uint64_t bytes) {
            m_held.fetch_sub(bytes);
            m_cv.notify_one();
        }
        // Session totals for the [tex-stream] line.
        std::atomic<std::uint64_t> reads{ 0 }, readBytes{ 0 }, abandoned{ 0 }, heldPeak{ 0 };
        std::atomic<double>        readMs{ 0.0 };

    private:
        void read(TexIoRead& q) {
            MGE_ZoneScopedN("tex:io read");
            const auto t0 = std::chrono::steady_clock::now();
            if (q.kind == TexIoRead::kFull) {
                q.r.found = BSA::loadFileBytes(q.name.c_str(), &q.r.data, &q.r.size, true) && q.r.data && q.r.size > 0;
                if (!q.r.found && q.r.data) { std::free(q.r.data); q.r.data = nullptr; q.r.size = 0; }
            } else {
                q.r = readFirstSight(q.name, q.dataTexture, q.deferAllowed);
            }
            if (q.r.data) {
                const std::uint64_t held = m_held.fetch_add(q.r.size) + q.r.size;
                std::uint64_t peak = heldPeak.load();
                while (held > peak && !heldPeak.compare_exchange_weak(peak, held)) {}
            }
            reads.fetch_add(1);
            readBytes.fetch_add(q.r.size);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double cur = readMs.load();
            while (!readMs.compare_exchange_weak(cur, cur + ms)) {}
            q.done.store(true, std::memory_order_release);
        }
        void run() {
            for (;;) {
                TexIoHandle q;
                {
                    std::unique_lock<std::mutex> lk(m_mx);
                    // Back-pressure: hold off the next read while the unconsumed bytes are over the cap.
                    m_cv.wait(lk, [this] { return m_stop || (!m_queue.empty() && m_held.load() < kTexIoMaxHeldBytes); });
                    if (m_stop) { return; }
                    q = std::move(m_queue.front());
                    m_queue.pop_front();
                }
                if (q.use_count() == 1) {
                    abandoned.fetch_add(1);   // its job was dropped while it waited: nobody wants the bytes
                    q->done.store(true, std::memory_order_release);
                    continue;
                }
                read(*q);
            }
        }
        std::thread                 m_thread;
        std::mutex                  m_mx;
        std::condition_variable     m_cv;
        std::deque<TexIoHandle>     m_queue;
        std::atomic<std::uint64_t>  m_held{ 0 };
        bool                        m_stop = false;
    };
    TexIo g_texIo;   // defined BEFORE every queue holding a TexIoHandle: destroyed after them
    TexIoRead::~TexIoRead() {
        if (r.data) {
            std::free(r.data);
            g_texIo.release(r.size);
        }
    }
    // Take a finished read's bytes out of its handle (the caller now owns and frees them).
    inline FirstSightBytes takeBytes(TexIoRead& q) {
        FirstSightBytes r = q.r;
        if (q.r.data) { g_texIo.release(q.r.size); }
        q.r.data = nullptr;
        q.r.size = 0;
        return r;
    }

    // FIRST-SIGHT STREAMING (user, 2026-09-20: "same texture is already in DL and it can just be
    // reused until real texture is loaded, without a stall or hitch"). A cell load or a door used to
    // resolve 100-370 MB of textures in ONE frame and ship them in one blocking flush (texflush 50-105
    // ms). Now a first-sight texture that the distant-land bake made a LOD copy of gets that copy
    // (distantland\statics\textures, KB-sized) as its slot's first upload — drawable this frame — and
    // the full file joins g_texStreamQueue; streamPendingTextures ships at most g_texStreamBudgetMB
    // of full files per frame into the SAME slots (the host replaces a slot's texture in place, as it
    // always has for re-uploads). _paramh companions have no LOD copy: they are queued with the slot
    // reset to white, which the shader already reads as "no param map", so PBR pops in instead of the
    // frame stalling. Everything else (no LOD copy, not data) stays synchronous — a white card would
    // be worse than the stall. MGE_TEX_STREAM_MB overrides; 0 = off (everything synchronous).
    struct TexStreamJob {
        std::uint32_t slot;
        std::string   name;
        bool          data;   // a _paramh: upload with kTexUploadData
        TexIoHandle   io;     // its full-file read, once the stream lane has asked for it (P1)
    };
    std::deque<TexStreamJob>                  g_texStreamQueue;
    // Mip streaming meter (tasks/forge-mip-streaming.md): the top-mip width and mip count of every texture whose FULL
    // file was staged (placeholders are not in it). Guarded by g_texResidencyMx.
    struct TexFullDims { std::uint16_t w = 0, h = 0; std::uint8_t mips = 0; };
    std::unordered_map<std::string, TexFullDims> g_texFullDims;
    // The top-mip width of what each slot holds NOW (placeholder or full file), for the GPU feedback check.
    std::vector<std::uint16_t> g_slotCurW;
    std::uint16_t ddsWidth(const void* dds, std::size_t size) {
        if (!dds || size < 128) { return 0; }
        const std::uint8_t* b = static_cast<const std::uint8_t*>(dds);
        if (b[0] != 'D' || b[1] != 'D' || b[2] != 'S' || b[3] != ' ') { return 0; }
        std::uint32_t w = 0, h = 0;
        std::memcpy(&h, b + 12, 4); std::memcpy(&w, b + 16, 4);
        return (std::uint16_t)std::min<std::uint32_t>(std::max(w, h), 65535u);
    }
    void noteSlotW(std::uint32_t slot, const void* dds, std::size_t size) {
        if (g_slotCurW.size() != IPC::kMaxTextures) { g_slotCurW.assign(IPC::kMaxTextures, 0u); }
        if (slot < IPC::kMaxTextures) { g_slotCurW[slot] = ddsWidth(dds, size); }
    }
    void noteFullDims(const std::string& name, const void* dds, std::size_t size) {
        if (!dds || size < 128) { return; }
        const std::uint8_t* b = static_cast<const std::uint8_t*>(dds);
        if (b[0] != 'D' || b[1] != 'D' || b[2] != 'S' || b[3] != ' ') { return; }
        std::uint32_t h = 0, w = 0, m = 0;
        std::memcpy(&h, b + 12, 4); std::memcpy(&w, b + 16, 4); std::memcpy(&m, b + 28, 4);
        TexFullDims d; d.w = (std::uint16_t)std::min<std::uint32_t>(w, 65535u); d.h = (std::uint16_t)std::min<std::uint32_t>(h, 65535u);
        d.mips = (std::uint8_t)std::max<std::uint32_t>(1u, std::min<std::uint32_t>(m, 16u));
        g_texFullDims[name] = d;
    }
    // A streamed texture's full file goes into a FRESH slot, not over its placeholder: the host is
    // 2-deep, so frames that draw with the placeholder are usually still executing when the full file
    // lands, and rewriting their slot's descriptor under them is a race the host could only avoid by
    // waiting (tasks/forge-pipeline-depth.md P4 refinement). The name moves to the new slot at once;
    // the placeholder's slot retires here and returns to the pool IPC::kTexColdFrames later, when no
    // draw list still in flight can name it.
    struct TexSlotRetire {
        std::uint32_t slot;
        std::uint32_t frame;   // g_frame when the name moved off it
    };
    std::deque<TexSlotRetire>                 g_texRetireSlots;
    std::uint64_t                             g_texFreshStreams = 0;   // session totals
    std::uint64_t                             g_texInPlaceStreams = 0; // no fresh slot free: old path
    std::uint32_t                             g_texStreamBudgetMB = 16;
    // The g_frame value of a load's first produced build: first sights then load their FULL file, no
    // placeholder (see texBookkeepingRelease's neighbour comment, "FIRST FRAME AFTER A LOAD").
    std::uint32_t                             g_texSyncFrame = 0xFFFFFFFFu;
    // ...and the WINDOW after it. MW keeps revealing objects for several frames after a load, and a texture
    // first seen there took a DL placeholder and streamed at g_texStreamBudgetMB per frame: on the session's
    // first load (nothing resident yet) ~70 textures / ~390 MB, ~25 frames of visibly low-res surfaces (user,
    // 12-14: "only the very first game load"). Later loads find their textures kept, so their queue is near empty.
    // Inside the window first sights read the full file; those frames run late instead of blurry.
    constexpr std::uint32_t                   kTexSyncWindowFrames = 60;
    inline bool texSyncWindow() {
        return g_texSyncFrame != 0xFFFFFFFFu && g_frame - g_texSyncFrame < kTexSyncWindowFrames;
    }
    std::uint64_t                             g_texPlaceholders = 0;  // session totals
    std::uint64_t                             g_texDeferredData = 0;
    std::uint64_t                             g_texStreamed = 0;
    std::uint64_t                             g_texStreamedBytes = 0;

    // ASYNC STREAM LANE (tasks/forge-async-texture-stream.md). The full files above used to ride the
    // blocking sync flush: 5-7 ms of host ingest per 4K replacer inside the client's wait, and the
    // host's next frame queued behind it (crossings: 45-69 ms frames). Now they go on the host's third
    // IPC channel, where a host worker ingests them, and the client only POLLS for the receipt.
    //   - The name moves on CONFIRMATION, not at stage time: the full file goes into a fresh COLD slot
    //     that is RESERVED meanwhile (empty name, out of the free list, age pinned), the placeholder
    //     keeps drawing, and the move happens in the first build after the host reports the slot bound.
    //   - One batch in flight (<= IPC::kMaxStreamBatch entries, its own 32 MB window g_texStreamVec).
    //   - A fresh slot must have NO unshipped sync traffic: a release staged for a free-list slot but
    //     not yet flushed would land on the host AFTER the stream installed into it and blank the full
    //     texture. g_slotStagedBatch[s] = the sync flush that carries s's last staged record;
    //     g_texShippedSerial = the last flush fully consumed. Usable iff staged <= shipped.
    //   - In-place streams (no cold slot to spare) stay on the SYNC path: an in-place upload landing
    //     out of band could overwrite a slot the sync lane has since given to another texture.
    // MGE_TEX_STREAM_ASYNC=0 = the previous path (full files staged into the sync flush).
    struct TexStreamFlight {
        std::uint32_t oldSlot;   // the placeholder's slot (the name stays on it until confirmed)
        std::uint32_t newSlot;   // the reserved fresh slot the full file goes into
        std::string   name;
        std::uint32_t size;
        bool          data;
    };
    bool                                      g_texStreamAsync = true;   // MGE_TEX_STREAM_ASYNC
    std::optional<IPC::VecView<IPC::GeomChunk>> g_texStreamVec;         // the stream lane's window
    std::vector<TexStreamFlight>              g_texStreamFlight;          // under g_texResidencyMx
    std::uint32_t                             g_texSwapSerial = 0;        // sync flushes started
    std::uint32_t                             g_texShippedSerial = 0;     // ...and fully shipped
    std::vector<std::uint32_t>                g_slotStagedBatch;          // slot -> carrying flush
    std::uint64_t                             g_texStreamBatches = 0;     // session totals
    std::uint64_t                             g_texStreamConfirmed = 0;
    std::uint64_t                             g_texStreamFailed = 0;
    std::uint64_t                             g_texStreamStale = 0;

    // GRID PREFETCH (tasks/forge-pipeline-depth.md "Fast-turn fps drop"). Textures reach the host on
    // FIRST SIGHT, so the first look behind you after a load resolved ~400 of them in 4 frames
    // (50-80 ms each on Dragonstar East): ~290 with no DL LOD copy shipped full-size, synchronously.
    // But the post-load residency walk has already captured the whole active grid into the geometry
    // cache — the names are known long before the turn. prefetchGridTextures resolves them in the
    // background, a few MB per frame, through the same resolveTextureSlotEx the draws use (so
    // placeholders, streaming and cold slots all behave exactly as on first sight). The first turn
    // then finds every slot already resident.
    //
    // The set it built also PINS: evictStaleTextures only held textures named by an emitted part in
    // the grid, and a prefetched texture behind the camera has none — it would be released 600
    // frames later and the first look would hitch again. g_gridTexPins holds every normalized name
    // (base, overlay, multimap, param companions) of the active grid's cached entries; it is rebuilt
    // when the grid moves. Guarded by g_texResidencyMx (eviction reads it on the fire thread).
    struct GridTexJob {
        std::string name;   // normalized; for a param job, the base STEM
        bool        param;  // try <stem>_paramh.dds, then <stem>_paramh_np.dds (resolveParamSlot's order)
        TexIoHandle io;     // its first-sight read (P1); for a param job, the _paramh one
        TexIoHandle io2;    // param job only: the _paramh_np read
    };
    std::deque<GridTexJob>                    g_gridTexQueue;       // produce-owned
    std::unordered_set<std::string>           g_gridTexPins;        // under g_texResidencyMx
    std::uint32_t                             g_gridPrefetchMB = 4; // MGE_TEX_PREFETCH_MB; 0 = off
    std::uint64_t                             g_gridPrefetched = 0; // session totals
    std::uint64_t                             g_gridPrefetchedBytes = 0;

    // ---- Flip-book texture arrays (NiFlipController) ---------------------------------------
    // A book used to claim ONE SLOT PER FRAME out of the ~872 client slots; Enhanced Light's
    // magelight is 300 frames. Books are uniform by construction, so each becomes a run of LAYERS
    // in a gFlipArrays bucket (see IPC::makeFlipSlot) and the whole book costs ONE descriptor.
    //
    // Buckets are keyed by (format, width, height) and sized in blocks so small books SHARE one:
    // a 4-frame candle flame should not burn a descriptor. The declared size is fixed at creation
    // and every slice of every book in the bucket ships it (TexUploadWire::arraySize), which is
    // what lets the host build the array from whichever slice arrives first.
    struct FlipBucket {
        std::uint64_t key = 0;        // (fourcc/format, w, h) identity; 0 = unused
        std::uint32_t declared = 0;   // layer count declared to the host at creation
        std::uint32_t used = 0;       // layers handed out so far
    };
    FlipBucket                                g_flipBuckets[IPC::kMaxFlipBuckets];
    // Books already registered, keyed by their FIRST frame's normalized name. Books are shared by
    // every instance that plays them (six orbs = one book), which is why the key is the content and
    // not the controller: controllers are per-clone.
    std::unordered_set<std::string>           g_flipBooksDone;
    std::uint32_t                             g_flipBooksBuilt = 0;
    std::uint32_t                             g_flipLayersBuilt = 0;
    std::uint32_t                             g_flipRefused = 0;    // non-uniform / no bucket / unreadable
    // Layer granularity. Rounding up lets several small books share a bucket; a big book still gets
    // an almost-exact fit (300 -> 304). Too large wastes VRAM on tiny books, too small fragments
    // the 16 buckets.
    constexpr std::uint32_t kFlipLayerBlock = 16;

    // Per-frame draw list rides a 4-chunk (4MB) vec: ~61K DrawItemWire, well over the
    // host's kMaxDraws cap. Geometry vec stays 8 chunks (8MB).
    constexpr unsigned kDrawChunks = 4;

    void initSceneVecs();   // defined below; called from lazyInit
    void flushGeometry();
    void flushTextures();
    std::uint32_t resolveTextureSlot(const char* textureName);
    // supplied: a FINISHED first-sight read of this name (the prefetch's, off the I/O thread); its bytes
    // are used instead of reading, when it was made under the same placeholder decision.
    std::uint32_t resolveTextureSlotEx(const char* textureName, bool dataTexture, bool quietMiss,
                                       TexIoRead* supplied = nullptr);

    // --- DXVK Vulkan-interop seam ---
    // MW's MAIN device is DXVK (Vulkan-backed). DXVK exposes ID3D9VkInteropDevice, which
    // hands us its own VkInstance/VkPhysicalDevice/VkDevice/VkQueue. We:
    //   - import the Forge host's shared D3D12 render target (an NT handle) as external
    //     memory bound to a VkImage on DXVK's device, and
    //   - create a DXVK-owned D3D9 render-target texture (via ID3D9VkInteropDevice::
    //     CreateImage, with TRANSFER_DST usage) whose VkImage we copy INTO each frame
    //     with a raw vkCmdCopyImage on DXVK's queue.
    // The MAIN device then StretchRects that D3D9 texture to its backbuffer (unchanged).
    // One Vulkan device throughout: no native d3d9, no D3D9On12, no cross-backend share.
    // The D3D12->Vulkan import handle type (D3D12_RESOURCE / D3D11_TEXTURE) is chosen at
    // bring-up by querying the physical device, so the same binary adapts per vendor.

    ID3D9VkInteropDevice* g_vki = nullptr;       // QI of MW's DXVK device (owned ref)

    VkInstance       g_inst   = VK_NULL_HANDLE;  // DXVK's handles (borrowed; do not destroy)
    VkPhysicalDevice g_phys   = VK_NULL_HANDLE;
    VkDevice         g_dev    = VK_NULL_HANDLE;
    VkQueue          g_queue  = VK_NULL_HANDLE;
    uint32_t         g_qFamily = 0;

    // P3: the host renders into a PAIR of shared RTs, one per host frame slot, so it can draw frame
    // N+1 while we still copy N. Each frame's finish reply names its slot (rtSlot); we copy from it.
    HANDLE           g_hostHandle[2] = {};       // Forge RT shared NT handles (we own them)
    VkExternalMemoryHandleTypeFlagBits g_htype = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
    VkImage          g_importImg[2] = {};        // imported host RTs (owned)
    VkDeviceMemory   g_importMem[2] = {};        // imported external memory (owned)

    // The copy destinations: DXVK D3D9 RT textures the host frame is copied into and the composite
    // samples. THREE since the copy thread (tasks/stuck-24fps.md): one the composite shows, one a copy
    // may be writing, one free. The inline path (no copy timeline) uses [0] only.
    constexpr unsigned kDstCount = 3;
    IDirect3DTexture9* g_dstTex[kDstCount] = {};
    VkImage            g_dstImg[kDstCount] = {};                 // backing VkImages (borrowed)
    VkImageLayout      g_dstLayout[kDstCount] = {};              // DXVK's resting layouts
    // When the composite last READ each one: an event query issued after its blit. A copy goes only
    // into a texture whose last read has completed (WAR; the copy thread's submit may precede DXVK's
    // submission of a blit still queued on DXVK's CS thread, so queue order alone does not cover it).
    IDirect3DQuery9*   g_dstQuery[kDstCount] = {};
    bool               g_dstQueryIssued[kDstCount] = {};

    VkCommandPool   g_cmdPool = VK_NULL_HANDLE;  // owned
    VkCommandBuffer g_cmd     = VK_NULL_HANDLE;
    // PRE-RECORDED COPIES, one per host RT slot. The copy is the same three commands every frame (two
    // barriers + one image copy, differing only by slot), but recording them per frame on DXVK's
    // device was where the low-fps episodes lived: the 2026-10-18 play session spent 36 ms/frame
    // inside those three vkCmd* calls for 1020 frames, and ~5 ms/frame after the alt-tab that ended
    // it, while every minimized harness run logged none. Recording is pure CPU, so the driver was
    // blocking inside it, apparently on a lock it shares with presentation. A pre-recorded buffer is
    // only re-recorded when what it names changes (g_copyKey). MGE_COPY_PRERECORD=0 = per-frame record.
    struct CopyKey {
        VkImage src, dst; VkImageLayout layout; UINT rw, rh;
        bool operator==(const CopyKey& o) const {   // field-wise: memcmp would compare the padding
            return src == o.src && dst == o.dst && layout == o.layout && rw == o.rw && rh == o.rh;
        }
    };
    VkCommandBuffer g_copyCmd[2] = {};
    CopyKey         g_copyKey[2] = {};
    bool            g_copyPrerecord = true;
    // The copy thread's pre-recorded buffers, one per (host RT slot, dst texture), and the copy
    // timeline value each last signalled (a buffer is re-submitted only after that executed).
    VkCommandBuffer g_tCmd[2][kDstCount] = {};
    CopyKey         g_tKey[2][kDstCount] = {};
    std::uint64_t   g_tCmdLast[2][kDstCount] = {};
    VkFence         g_fence   = VK_NULL_HANDLE;  // owned
    // The RT copy's COMPLETION, as a client-owned timeline semaphore: the copy signals g_copySeq and
    // returns without a CPU wait. The copy used to vkWaitForFences inline, which parked MW's main
    // thread for the host's whole GPU frame (the [hb] copy= column, ~1.4 ms on the docks) and cost
    // ~0.4 ms of frame. Nothing after the copy on THIS queue needs it: the composite is ordered behind
    // it by the copy's closing barrier (barrier scopes span submissions on one queue). What does need
    // it waits here instead, at the point of reuse: the next copy (g_cmd), the next kickoff (the host
    // may then draw into the slot this copy reads), a device reset, teardown. vkWaitSemaphores is
    // thread-safe, which the kickoff (produce worker) needs. MGE_COPY_SYNC=0 = the old inline wait.
    VkSemaphore     g_copySem = VK_NULL_HANDLE;  // owned; timeline
    bool            g_copySemOk = false;
    bool            g_copyAsync = true;          // MGE_COPY_SYNC=0 clears it
    // DXVK flush before the copy: OFF by default. It split MW's frame into an extra submission (one more
    // cross-process GPU switch per frame) to order work the copy never touches — what is pending in
    // DXVK at the copy is MW's frame-so-far; the last read of g_mainTex (the previous composite) went
    // out with the previous Present. A copy that lands after this frame's composite (a backstop drain)
    // just hands that composite a newer, complete frame: the copy's own barriers cover the layout and
    // the order. MGE_COPY_FLUSH=1 restores it.
    bool            g_copyFlush = false;
    std::uint64_t   g_copySeq = 0;               // main thread only
    std::atomic<std::uint64_t> g_copySubmitted{0};   // last value a submitted copy signals
    // Slot-reuse guard for the kickoff. The host alternates its two RTs (frame F draws into F-2's), and
    // the contract is that F-2 was copied before F is kicked; with an async copy "copied" must mean
    // EXECUTED. One RPC is in flight at a time, so F-1 has always finished before kick F: the copy of
    // F-2 is the latest copy, unless the latest copy already read F-1 (the latest finished frame) — then
    // it is the one before. Waiting the right one, not simply the latest, is what keeps the 1-ahead
    // pipeline from waiting out F-1's whole GPU frame before kicking F.
    struct CopyRec { std::uint64_t hostFence; std::uint64_t value; };
    std::mutex     g_copyRecMx;
    CopyRec        g_copyRec[2] = {};             // [0] = latest copy, [1] = the one before
    std::atomic<std::uint64_t> g_lastFinishedFence{0};

    // THE COPY THREAD (tasks/stuck-24fps.md). Submitting the copy needs DXVK's LockSubmissionQueue,
    // which first drains dxvk-submit — and that thread is presenting MW's previous frame and
    // waiting for the compositor to hand back a swapchain image. On the main thread that made every
    // play frame wait for the display: once windowed G-Sync dropped to its 24 Hz low-framerate state,
    // the frames arrived at 24 Hz and held it there (menus, which skip the copy, ran free). So the
    // lock + submit live here; the main thread posts a job and never waits on DXVK's queue drain.
    //   job        = one host frame to copy: {fence, host RT slot, dst texture, render size}.
    //   pending    = posted, not started. A newer post REPLACES it (the older frame is simply skipped).
    //   inflight   = the thread holds it (possibly blocked in DXVK's lock). The kick that reuses its
    //                host RT slot CANCELS it instead of waiting; the thread re-checks under g_jobMx
    //                right before vkQueueSubmit, so a cancelled job never reads the slot.
    //   newest     = the dst of the newest SUBMITTED copy; the composite shows it. Our submit is on
    //                DXVK's queue ahead of any blit recorded after it, so RAW needs no wait.
    // OFF by default (MGE_COPY_THREAD=1 turns it on): the lock wait was where the 24 fps stall
    // SURFACED, not its cause. The cause was the GPU-side wait on the host's fence (see
    // probeSharedFenceSemaphore); with the event handoff the inline lock costs ~0.1 ms in play.
    struct CopyJob {
        bool valid = false, cancelled = false;
        std::uint64_t hostFence = 0, seq = 0;
        std::uint32_t rtSlot = 0;
        unsigned dst = 0;
        UINT rw = 0, rh = 0;
    };
    bool                    g_copyThreaded = false;
    // Normal teardown joins it (releaseAll); an exit that skipped it detaches (support/detachingthread.h).
    DetachingThread         g_copyThread;
    std::mutex              g_jobMx;
    std::condition_variable g_jobCv;
    bool                    g_jobStop = false;
    CopyJob                 g_jobPending, g_jobInflight;   // under g_jobMx
    std::uint64_t           g_jobSeq = 0;                   // under g_jobMx
    int                     g_newestDst = -1;               // under g_jobMx
    int                     g_displayDst = -1;              // main thread (the composite)
    double                  g_copyBlitWaitMs = 3.0;         // MGE_COPY_WAIT_MS: the composite's wait cap
    // [hb] accounting (copy= is the main thread's own cost now; these say what the thread did).
    std::atomic<std::uint32_t> g_ctN{0}, g_ctReplaced{0}, g_ctCancelled{0}, g_ctNoDst{0}, g_ctLate{0};
    std::atomic<std::uint64_t> g_ctLockUs{0}, g_ctLockMaxUs{0};

    // Tier 1 (tasks/forge-host-gpu-lane.md): the host's SHARED monotonic D3D12 frame fence,
    // imported here as a Vulkan TIMELINE semaphore. When the host stops CPU-blocking on its own
    // frame fence, the RPC reply no longer means "GPU-complete" — this is the sync object that
    // makes the RT copy wait for the host's draw instead. g_frameSemOk is the ONLY authority on
    // whether the import actually worked: a resolved vkImportSemaphoreWin32HandleKHR pointer is
    // not proof the extension was enabled at vkCreateDevice (loaders hand those out regardless).
    HANDLE      g_fenceHandle = nullptr;          // duplicated host fence NT handle (we own it)
    HANDLE      g_keptHandle = nullptr;           // D3D11 present: the host's kept-frame texture (we own it)
    VkSemaphore g_frameSem    = VK_NULL_HANDLE;   // owned
    bool        g_frameSemOk  = false;
    // Tier 1 EVENT handoff — the fallback when the semaphore import is unavailable (Wine/Proton).
    // A manual-reset event the HOST resets and re-arms (SetEventOnCompletion) with every frame's
    // fence signal; we only ever WAIT it, on the CPU, before the RT copy. g_frameEventOk ⇒ we told
    // the host clientSyncsOnFence = 2. Never used while g_frameSemOk. The DEFAULT on every platform
    // since 12-07: the GPU wait pinned windowed G-Sync at 24 Hz (probeSharedFenceSemaphore).
    // One per host RT slot (P3): the host re-arms only the slot it is about to draw into, so the
    // event we wait for frame N is never reset by the arming of N+1.
    HANDLE      g_frameEvent[2] = {};             // duplicated host event handles (we own them)
    bool        g_frameEventOk = false;

    HMODULE g_vulkanDll = nullptr;

    // Dynamically-resolved Vulkan entry points (DXVK's loader, via vulkan-1.dll).
    struct VkApi {
        PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
        PFN_vkGetDeviceProcAddr   GetDeviceProcAddr;
        PFN_vkGetPhysicalDeviceImageFormatProperties2 GetPhysicalDeviceImageFormatProperties2;
        PFN_vkGetPhysicalDeviceMemoryProperties       GetPhysicalDeviceMemoryProperties;
        PFN_vkCreateImage                CreateImage;
        PFN_vkDestroyImage               DestroyImage;
        PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
        PFN_vkAllocateMemory             AllocateMemory;
        PFN_vkFreeMemory                 FreeMemory;
        PFN_vkBindImageMemory            BindImageMemory;
        PFN_vkGetMemoryWin32HandlePropertiesKHR GetMemoryWin32HandlePropertiesKHR;
        PFN_vkCreateCommandPool          CreateCommandPool;
        PFN_vkDestroyCommandPool         DestroyCommandPool;
        PFN_vkAllocateCommandBuffers     AllocateCommandBuffers;
        PFN_vkBeginCommandBuffer         BeginCommandBuffer;
        PFN_vkEndCommandBuffer           EndCommandBuffer;
        PFN_vkResetCommandBuffer         ResetCommandBuffer;
        PFN_vkCmdPipelineBarrier         CmdPipelineBarrier;
        PFN_vkCmdCopyImage               CmdCopyImage;
        PFN_vkQueueSubmit                QueueSubmit;
        PFN_vkCreateFence                CreateFence;
        PFN_vkDestroyFence               DestroyFence;
        PFN_vkWaitForFences              WaitForFences;
        PFN_vkResetFences                ResetFences;
        // Tier 1 shared-fence import. OPTIONAL — resolved outside the required-entry-point block
        // below, because a device that lacks VK_KHR_external_semaphore_win32 must still get the
        // (working) seam, just without the semaphore handoff.
        PFN_vkGetPhysicalDeviceExternalSemaphoreProperties GetPhysicalDeviceExternalSemaphoreProperties;
        PFN_vkImportSemaphoreWin32HandleKHR ImportSemaphoreWin32HandleKHR;
        PFN_vkCreateSemaphore            CreateSemaphore;
        PFN_vkDestroySemaphore           DestroySemaphore;
        PFN_vkWaitSemaphores             WaitSemaphores;   // optional: the async copy needs it
        PFN_vkGetSemaphoreCounterValue   GetSemaphoreCounterValue;   // optional: the [lowfps] probe
        // Optional: host-drawn UI reads back DEFAULT-pool textures once, at first sight.
        PFN_vkCreateBuffer               CreateBuffer;
        PFN_vkDestroyBuffer              DestroyBuffer;
        PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
        PFN_vkBindBufferMemory           BindBufferMemory;
        PFN_vkMapMemory                  MapMemory;
        PFN_vkUnmapMemory                UnmapMemory;
        PFN_vkCmdCopyImageToBuffer       CmdCopyImageToBuffer;
    } vk = {};

    bool loadVulkan() {
        if (!g_vulkanDll) {
            g_vulkanDll = LoadLibraryA("vulkan-1.dll");
        }
        if (!g_vulkanDll) {
            LOG::logline("!! [seam] LoadLibrary(vulkan-1.dll) failed — seam disabled");
            return false;
        }
        vk.GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(g_vulkanDll, "vkGetInstanceProcAddr");
        if (!vk.GetInstanceProcAddr) {
            LOG::logline("!! [seam] vkGetInstanceProcAddr missing — seam disabled");
            return false;
        }
        vk.GetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)vk.GetInstanceProcAddr(g_inst, "vkGetDeviceProcAddr");

        bool ok = vk.GetDeviceProcAddr != nullptr;
        #define INST(name) do { vk.name = (PFN_vk##name)vk.GetInstanceProcAddr(g_inst, "vk" #name); ok = ok && vk.name; } while (0)
        #define DEV(name)  do { vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(g_dev, "vk" #name);   ok = ok && vk.name; } while (0)
        INST(GetPhysicalDeviceImageFormatProperties2);
        INST(GetPhysicalDeviceMemoryProperties);
        DEV(CreateImage);
        DEV(DestroyImage);
        DEV(GetImageMemoryRequirements);
        DEV(AllocateMemory);
        DEV(FreeMemory);
        DEV(BindImageMemory);
        DEV(GetMemoryWin32HandlePropertiesKHR);
        DEV(CreateCommandPool);
        DEV(DestroyCommandPool);
        DEV(AllocateCommandBuffers);
        DEV(BeginCommandBuffer);
        DEV(EndCommandBuffer);
        DEV(ResetCommandBuffer);
        DEV(CmdPipelineBarrier);
        DEV(CmdCopyImage);
        DEV(QueueSubmit);
        DEV(CreateFence);
        DEV(DestroyFence);
        DEV(WaitForFences);
        DEV(ResetFences);
        #undef INST
        #undef DEV
        // Tier 1 optional set — deliberately NOT folded into `ok`. Missing entry points here cost
        // us the semaphore handoff, not the seam.
        vk.GetPhysicalDeviceExternalSemaphoreProperties =
            (PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)vk.GetInstanceProcAddr(g_inst, "vkGetPhysicalDeviceExternalSemaphoreProperties");
        vk.ImportSemaphoreWin32HandleKHR =
            (PFN_vkImportSemaphoreWin32HandleKHR)vk.GetDeviceProcAddr(g_dev, "vkImportSemaphoreWin32HandleKHR");
        vk.CreateSemaphore  = (PFN_vkCreateSemaphore)vk.GetDeviceProcAddr(g_dev, "vkCreateSemaphore");
        vk.DestroySemaphore = (PFN_vkDestroySemaphore)vk.GetDeviceProcAddr(g_dev, "vkDestroySemaphore");
        vk.WaitSemaphores   = (PFN_vkWaitSemaphores)vk.GetDeviceProcAddr(g_dev, "vkWaitSemaphores");
        vk.GetSemaphoreCounterValue =
            (PFN_vkGetSemaphoreCounterValue)vk.GetDeviceProcAddr(g_dev, "vkGetSemaphoreCounterValue");
        #define OPT(name) vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(g_dev, "vk" #name)
        OPT(CreateBuffer); OPT(DestroyBuffer); OPT(GetBufferMemoryRequirements); OPT(BindBufferMemory);
        OPT(MapMemory); OPT(UnmapMemory); OPT(CmdCopyImageToBuffer);
        #undef OPT
        if (!ok) {
            LOG::logline("!! [seam] failed to resolve required Vulkan entry points — seam disabled");
        }
        return ok;
    }

    uint32_t pickMemoryType(uint32_t typeBits, VkMemoryPropertyFlags want) {
        VkPhysicalDeviceMemoryProperties mp = {};
        vk.GetPhysicalDeviceMemoryProperties(g_phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    // Is a given external handle type importable for our RT format on this physical device?
    bool handleTypeImportable(VkExternalMemoryHandleTypeFlagBits htype) {
        VkPhysicalDeviceExternalImageFormatInfo ext = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO };
        ext.handleType = htype;
        VkPhysicalDeviceImageFormatInfo2 fi = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2 };
        fi.pNext  = &ext;
        fi.format = VK_FORMAT_B8G8R8A8_UNORM;
        fi.type   = VK_IMAGE_TYPE_2D;
        fi.tiling = VK_IMAGE_TILING_OPTIMAL;
        fi.usage  = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkExternalImageFormatProperties efp = { VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES };
        VkImageFormatProperties2 ifp = { VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 };
        ifp.pNext = &efp;
        if (vk.GetPhysicalDeviceImageFormatProperties2(g_phys, &fi, &ifp) != VK_SUCCESS) {
            return false;
        }
        return (efp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
    }

    // Tier 1 step 0a: can DXVK's device import the host's shared D3D12 fence as a Vulkan semaphore?
    //
    // This is NOT answerable by reading our code: we do not create the Vulkan device, DXVK does, and
    // device extensions must be enabled at vkCreateDevice. So the question is entirely about the
    // shipped DXVK build, and the ONLY honest test is a real vkImportSemaphoreWin32HandleKHR on the
    // real handle — a non-null function pointer proves nothing (loaders return pointers for
    // extensions the device never enabled).
    //
    // A D3D12 fence is a monotonic 64-bit counter, so the natural Vulkan mirror is a TIMELINE
    // semaphore; that is what the RT copy wants to wait on (a specific frame's value). We try
    // timeline first and fall back to BINARY (the pre-timeline VK_KHR_external_semaphore_win32
    // shape, driven by VkD3D12FenceSubmitInfoKHR) only to distinguish "no external-semaphore
    // support at all" from "no timeline import" in the log — the caller only uses the timeline.
    // Sets g_frameSem/g_frameSemOk on success. Never fatal.
    void probeSharedFenceSemaphore() {
        if (!g_fenceHandle) {
            LOG::logline(">> [seam][tier1] host provided no shared frame fence — semaphore handoff unavailable");
            return;
        }
        LOG::logline(">> [seam][tier1] shared frame-fence handle (this process) = %p", g_fenceHandle);

        // Advisory: does the physical device even claim D3D12_FENCE is importable? Logged, not gated
        // on — the import call below is the authority.
        if (vk.GetPhysicalDeviceExternalSemaphoreProperties) {
            VkPhysicalDeviceExternalSemaphoreInfo si = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO };
            si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            VkExternalSemaphoreProperties sp = { VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES };
            vk.GetPhysicalDeviceExternalSemaphoreProperties(g_phys, &si, &sp);
            LOG::logline(">> [seam][tier1] D3D12_FENCE external-semaphore features=0x%X (importable=%d) compatible=0x%X",
                         (unsigned)sp.externalSemaphoreFeatures,
                         (int)((sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) != 0),
                         (unsigned)sp.compatibleHandleTypes);
        } else {
            LOG::logline(">> [seam][tier1] vkGetPhysicalDeviceExternalSemaphoreProperties unresolved");
        }
        LOG::logline(">> [seam][tier1] entry points: ImportSemaphoreWin32HandleKHR=%p CreateSemaphore=%p",
                     (void*)vk.ImportSemaphoreWin32HandleKHR, (void*)vk.CreateSemaphore);
        if (!vk.ImportSemaphoreWin32HandleKHR || !vk.CreateSemaphore || !vk.DestroySemaphore) {
            LOG::logline("!! [seam][tier1] RESULT: semaphore import UNAVAILABLE (entry points missing)");
            return;
        }

        // The semaphore handoff is OPT-IN (MGE_TIER1_SEM=1); the default is the EVENT handoff, a CPU
        // wait before the submit. The GPU-side wait put an unresolved cross-process fence wait into
        // DXVK's queue right ahead of MW's present, and that is what pinned windowed G-Sync at 24 Hz
        // after a menu + one late host frame (tasks/stuck-24fps.md, 12-07: semaphore locked 4 of 6
        // trigger runs, event 0 of 3; steady-play dt equal, 24.1 vs 24.2 ms).
        {
            char v[4] = {};
            if (!(GetEnvironmentVariableA("MGE_TIER1_SEM", v, sizeof(v)) > 0 && v[0] == '1')) {
                LOG::logline(">> [seam][tier1] semaphore import skipped — EVENT handoff (default; MGE_TIER1_SEM=1 = GPU wait)");
                return;
            }
        }

        // Wine/Proton (through GE-Proton 11-7 at least) cannot import a D3D12 fence owned by another
        // process: win32u logs "fixme: d3d12 fence from other process" and then faults inside its own
        // Unix side, taking Morrowind down with it. The call never returns an error we could handle,
        // so skip it and let the host keep its own fence wait. MGE_WINE_FENCE_IMPORT=1 retries it.
        if (GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_get_version")) {
            char force[8] = {};
            if (GetEnvironmentVariableA("MGE_WINE_FENCE_IMPORT", force, sizeof(force)) == 0 || force[0] != '1') {
                LOG::logline("!! [seam][tier1] RESULT: running under Wine — cross-process D3D12 fence import "
                             "skipped (crashes win32u); set MGE_WINE_FENCE_IMPORT=1 to try it anyway");
                return;
            }
            LOG::logline(">> [seam][tier1] running under Wine, MGE_WINE_FENCE_IMPORT=1 — attempting the import");
        }

        // The import does NOT consume the handle (NT handles: we keep ownership and CloseHandle it),
        // so both attempts can use g_fenceHandle directly.
        for (int pass = 0; pass < 2; ++pass) {
            const bool timeline = (pass == 0);
            VkSemaphoreTypeCreateInfo stci = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
            stci.semaphoreType = timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY;
            stci.initialValue  = 0;
            VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
            sci.pNext = &stci;
            VkSemaphore sem = VK_NULL_HANDLE;
            VkResult r = vk.CreateSemaphore(g_dev, &sci, nullptr, &sem);
            if (r != VK_SUCCESS || sem == VK_NULL_HANDLE) {
                LOG::logline("!! [seam][tier1] vkCreateSemaphore (%s) failed VkResult=%d",
                             timeline ? "timeline" : "binary", (int)r);
                continue;
            }
            VkImportSemaphoreWin32HandleInfoKHR imp = { VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
            imp.semaphore  = sem;
            imp.flags      = 0;   // permanent import: the payload outlives any single wait
            imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            imp.handle     = g_fenceHandle;
            r = vk.ImportSemaphoreWin32HandleKHR(g_dev, &imp);
            LOG::logline(">> [seam][tier1] vkImportSemaphoreWin32HandleKHR(%s, D3D12_FENCE) VkResult=%d",
                         timeline ? "timeline" : "binary", (int)r);
            if (r == VK_SUCCESS) {
                if (timeline) {
                    g_frameSem   = sem;
                    g_frameSemOk = true;
                    LOG::logline(">> [seam][tier1] RESULT: shared-fence semaphore import OK (timeline) — "
                                 "Tier 1 can use the semaphore handoff");
                    return;
                }
                // Binary imported but timeline did not: usable in principle, but the RT copy needs a
                // per-frame VALUE, so we do not adopt it. Report the distinction and stop.
                vk.DestroySemaphore(g_dev, sem, nullptr);
                LOG::logline("!! [seam][tier1] RESULT: only BINARY import works — timeline unavailable; "
                             "Tier 1 must take the double-RT branch");
                return;
            }
            vk.DestroySemaphore(g_dev, sem, nullptr);
        }
        LOG::logline("!! [seam][tier1] RESULT: shared-fence semaphore import FAILED — "
                     "Tier 1 must take the double-RT branch");
    }

    // Import the host's shared NT handle of RT slot i as a VkImage on DXVK's device.
    bool importHostImage(unsigned i) {
        VkExternalMemoryImageCreateInfo extImg = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
        extImg.handleTypes = g_htype;
        VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ici.pNext         = &extImg;
        ici.imageType     = VK_IMAGE_TYPE_2D;
        ici.format        = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent        = { g_w, g_h, 1 };
        ici.mipLevels     = 1;
        ici.arrayLayers   = 1;
        ici.samples       = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vk.CreateImage(g_dev, &ici, nullptr, &g_importImg[i]) != VK_SUCCESS) {
            LOG::logline("!! [seam] vkCreateImage (imported host RT %u) failed", i);
            return false;
        }

        VkMemoryRequirements mr = {};
        vk.GetImageMemoryRequirements(g_dev, g_importImg[i], &mr);

        VkMemoryWin32HandlePropertiesKHR whp = { VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
        uint32_t handleTypeBits = mr.memoryTypeBits;
        if (vk.GetMemoryWin32HandlePropertiesKHR(g_dev, g_htype, g_hostHandle[i], &whp) == VK_SUCCESS) {
            handleTypeBits &= whp.memoryTypeBits;
        }
        uint32_t typeIdx = pickMemoryType(handleTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (typeIdx == UINT32_MAX) {
            typeIdx = pickMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (typeIdx == UINT32_MAX) {
            LOG::logline("!! [seam] no device-local memory type for imported handle");
            return false;
        }

        VkMemoryDedicatedAllocateInfo ded = { VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
        ded.image = g_importImg[i];
        VkImportMemoryWin32HandleInfoKHR imp = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
        imp.pNext      = &ded;
        imp.handleType = g_htype;
        imp.handle     = g_hostHandle[i];
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.pNext           = &imp;
        mai.allocationSize  = mr.size;
        mai.memoryTypeIndex = typeIdx;
        VkResult r = vk.AllocateMemory(g_dev, &mai, nullptr, &g_importMem[i]);
        if (r != VK_SUCCESS) {
            LOG::logline("!! [seam] *** vkAllocateMemory (import %u) FAILED VkResult=%d *** (handle type %d not importable on this GPU)", i, (int)r, (int)g_htype);
            return false;
        }
        if (vk.BindImageMemory(g_dev, g_importImg[i], g_importMem[i], 0) != VK_SUCCESS) {
            LOG::logline("!! [seam] vkBindImageMemory (imported host RT %u) failed", i);
            return false;
        }
        return true;
    }

    // Create the DXVK D3D9 RT texture (copy destination + StretchRect source) and capture
    // its backing VkImage + resting layout. Priming with ColorFill forces DXVK to settle
    // the image into a defined, content-preserving layout (so our copy isn't discarded).
    bool createDstTexture(unsigned i) {
        D3D9VkExtImageDesc d = {};
        d.Type               = D3DRTYPE_TEXTURE;
        d.Width              = g_w;
        d.Height             = g_h;
        d.Depth              = 1;
        d.MipLevels          = 1;
        d.Usage              = D3DUSAGE_RENDERTARGET;
        d.Format             = D3DFMT_A8R8G8B8;
        d.Pool               = D3DPOOL_DEFAULT;
        d.MultiSample        = D3DMULTISAMPLE_NONE;
        d.MultiSampleQuality = 0;
        d.Discard            = false;
        d.IsAttachmentOnly   = false;
        d.IsLockable         = false;
        d.ImageUsage         = VK_IMAGE_USAGE_TRANSFER_DST_BIT;   // we vkCmdCopyImage INTO it

        IDirect3DResource9* res = nullptr;
        if (FAILED(g_vki->CreateImage(&d, &res)) || !res) {
            LOG::logline("!! [seam] ID3D9VkInteropDevice::CreateImage (dst RT %u) failed", i);
            return false;
        }
        HRESULT hr = res->QueryInterface(__uuidof(IDirect3DTexture9), (void**)&g_dstTex[i]);
        res->Release();
        if (FAILED(hr) || !g_dstTex[i]) {
            LOG::logline("!! [seam] dst resource %u is not a Texture9", i);
            return false;
        }

        // Prime the layout: ColorFill the surface so DXVK transitions+tracks a real layout. The same
        // device makes the texture's read-completion query (see g_dstQuery).
        IDirect3DSurface9* surf = nullptr;
        if (SUCCEEDED(g_dstTex[i]->GetSurfaceLevel(0, &surf)) && surf) {
            // g_vki's device is MW's device; reach it through the surface's device.
            IDirect3DDevice9* dev = nullptr;
            if (SUCCEEDED(surf->GetDevice(&dev)) && dev) {
                dev->ColorFill(surf, nullptr, D3DCOLOR_ARGB(255, 0, 0, 0));
                if (FAILED(dev->CreateQuery(D3DQUERYTYPE_EVENT, &g_dstQuery[i]))) { g_dstQuery[i] = nullptr; }
                g_dstQueryIssued[i] = false;
                dev->Release();
            }
            surf->Release();
        }
        g_vki->FlushRenderingCommands();

        ID3D9VkInteropTexture* vkt = nullptr;
        if (FAILED(g_dstTex[i]->QueryInterface(__uuidof(ID3D9VkInteropTexture), (void**)&vkt)) || !vkt) {
            LOG::logline("!! [seam] dst texture %u has no ID3D9VkInteropTexture", i);
            return false;
        }
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        hr = vkt->GetVulkanImageInfo(&g_dstImg[i], &layout, nullptr);
        vkt->Release();
        if (FAILED(hr) || g_dstImg[i] == VK_NULL_HANDLE) {
            LOG::logline("!! [seam] GetVulkanImageInfo (dst %u) failed", i);
            return false;
        }
        // Restore target must preserve contents; never transition back to UNDEFINED.
        g_dstLayout[i] = (layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : layout;
        LOG::logline(">> [seam] dst DXVK texture %u VkImage=%p resting layout=%d query=%s", i, (void*)g_dstImg[i],
                     (int)g_dstLayout[i], g_dstQuery[i] ? "yes" : "NO");
        return true;
    }

    bool createCopyInfra() {
        VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = g_qFamily;
        if (vk.CreateCommandPool(g_dev, &pci, nullptr, &g_cmdPool) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbi.commandPool        = g_cmdPool;
        cbi.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbi.commandBufferCount = 1;
        if (vk.AllocateCommandBuffers(g_dev, &cbi, &g_cmd) != VK_SUCCESS) {
            return false;
        }
        {
            char v[4] = {};
            g_copyPrerecord = !(GetEnvironmentVariableA("MGE_COPY_PRERECORD", v, sizeof(v)) > 0 && v[0] == '0');
            cbi.commandBufferCount = 2;
            if (vk.AllocateCommandBuffers(g_dev, &cbi, g_copyCmd) != VK_SUCCESS) {
                g_copyCmd[0] = g_copyCmd[1] = VK_NULL_HANDLE;
                g_copyPrerecord = false;
            }
            g_copyKey[0] = g_copyKey[1] = CopyKey{};
            LOG::logline(">> [seam] RT copy: %s", g_copyPrerecord ? "pre-recorded per slot"
                                                                  : "recorded every frame (MGE_COPY_PRERECORD=0)");
        }
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vk.CreateFence(g_dev, &fci, nullptr, &g_fence) != VK_SUCCESS) {
            return false;
        }
        // Optional: without it the copy keeps its inline fence wait.
        {
            char v[4] = {};
            if (GetEnvironmentVariableA("MGE_COPY_SYNC", v, sizeof(v)) > 0 && v[0] == '0') {
                g_copyAsync = false;
            }
            if (GetEnvironmentVariableA("MGE_COPY_FLUSH", v, sizeof(v)) > 0) {
                g_copyFlush = (v[0] != '0');
            }
        }
        g_copySemOk = false;
        if (g_copyAsync && vk.CreateSemaphore && vk.WaitSemaphores) {
            VkSemaphoreTypeCreateInfo stci = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
            stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            stci.initialValue  = 0;
            VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
            sci.pNext = &stci;
            g_copySemOk = vk.CreateSemaphore(g_dev, &sci, nullptr, &g_copySem) == VK_SUCCESS;
            g_copySeq = 0;
            g_copySubmitted.store(0);
        }
        LOG::logline(">> [seam] RT copy: DXVK flush before it %s", g_copyFlush ? "ON (MGE_COPY_FLUSH=1)" : "off");
        LOG::logline(">> [seam] RT copy completion: %s", g_copySemOk
                     ? "timeline semaphore, waited at reuse (no inline CPU wait)"
                     : g_copyAsync ? "fence, inline CPU wait (no timeline semaphore)" : "fence, inline CPU wait (MGE_COPY_SYNC=0)");
        return true;
    }

    void waitCopyValue(std::uint64_t v) {
        if (!g_copySemOk || v == 0) {
            return;
        }
        VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        wi.semaphoreCount = 1;
        wi.pSemaphores    = &g_copySem;
        wi.pValues        = &v;
        vk.WaitSemaphores(g_dev, &wi, UINT64_MAX);
    }

    // Block until the last submitted RT copy has executed (see g_copySem). Any thread. ~0 in the steady
    // state: the copy only waits on the host frame it reads, which retired long before anyone asks.
    void waitCopyRetired() {
        waitCopyValue(g_copySubmitted.load());
    }

    // Before a kickoff: the copy that reads the RT slot the kicked frame will draw into (g_copyRec).
    // Copy thread: a copy of an OLDER frame than F-1 that is not submitted yet is CANCELLED rather than
    // waited for — it may sit behind DXVK's lock for a whole present, and its frame is superseded anyway.
    void waitCopyForSlotReuse() {
        if (D3D11Present::enabled()) {   // the D3D11 copy of F-2 must have executed (d3d11present.h)
            D3D11Present::waitSlotReuse(g_lastFinishedFence.load());
            return;
        }
        if (!g_copySemOk || (g_seamProbe & 8u)) {   // MGE_SEAM_PROBE bit 3: measurement only
            return;
        }
        const std::uint64_t f1 = g_lastFinishedFence.load();
        if (g_copyThreaded && f1 != 0) {
            std::lock_guard<std::mutex> lk(g_jobMx);
            if (g_jobPending.valid && g_jobPending.hostFence != f1) {
                g_jobPending.valid = false;
                ++g_ctCancelled;
            }
            if (g_jobInflight.valid && !g_jobInflight.cancelled && g_jobInflight.hostFence != f1) {
                g_jobInflight.cancelled = true;   // the thread re-checks this before its submit
                ++g_ctCancelled;
            }
        }
        std::uint64_t v;
        {
            std::lock_guard<std::mutex> lk(g_copyRecMx);
            v = (f1 != 0 && g_copyRec[0].hostFence == f1) ? g_copyRec[1].value : g_copyRec[0].value;
        }
        waitCopyValue(v);
    }

    // The copy's three commands into a (pre-recorded, re-used) buffer: dst resting -> TRANSFER_DST, the
    // g_rw x g_rh sub-rect copy, dst back to its resting layout so DXVK's tracking stays valid.
    void recordCopy(VkCommandBuffer cmd, const CopyKey& k) {
        vk.ResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vk.BeginCommandBuffer(cmd, &bi);
        const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkImageMemoryBarrier toDst = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        toDst.srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        toDst.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
        toDst.oldLayout           = k.layout;
        toDst.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toDst.image               = k.dst;
        toDst.subresourceRange    = range;
        vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toDst);
        VkImageCopy region = {};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.extent         = { k.rw, k.rh, 1 };
        vk.CmdCopyImage(cmd, k.src, VK_IMAGE_LAYOUT_GENERAL, k.dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VkImageMemoryBarrier toRest = toDst;
        toRest.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toRest.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        toRest.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toRest.newLayout     = k.layout;
        vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &toRest);
        vk.EndCommandBuffer(cmd);
    }

    void copyThreadMain() {
        for (;;) {
            CopyJob job;
            {
                std::unique_lock<std::mutex> lk(g_jobMx);
                g_jobCv.wait(lk, [] { return g_jobStop || g_jobPending.valid; });
                if (g_jobStop) {
                    return;
                }
                job = g_jobPending;
                g_jobPending.valid = false;
                g_jobInflight = job;
            }
            const unsigned s = job.rtSlot & 1u, d = job.dst;
            VkCommandBuffer cmd = g_tCmd[s][d];
            // A buffer may not be re-submitted (or re-recorded) while its last submission is pending.
            waitCopyValue(g_tCmdLast[s][d]);
            const CopyKey key = { g_importImg[s], g_dstImg[d], g_dstLayout[d], job.rw, job.rh };
            if (!(g_tKey[s][d] == key)) {
                recordCopy(cmd, key);
                g_tKey[s][d] = key;
            }
            // Event handoff (no imported host fence): hold the submit until the host's frame is done.
            if (g_frameEventOk && job.hostFence != 0 && WaitForSingleObject(g_frameEvent[s], 2000) != WAIT_OBJECT_0) {
                static unsigned s_evTimeouts = 0;
                if (s_evTimeouts++ < 8) {
                    LOG::logline("!! [copythread] frame event wait for fence %llu timed out — copying anyway",
                                 (unsigned long long)job.hostFence);
                }
            }
            const double t0 = nowMs();
            g_vki->LockSubmissionQueue();   // drains dxvk-submit: may wait out MW's present here, not on main
            const double lockMs = nowMs() - t0;
            VkResult r = VK_SUCCESS;
            bool cancelled;
            {
                std::lock_guard<std::mutex> lk(g_jobMx);
                cancelled = g_jobInflight.cancelled;
                if (!cancelled) {
                    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    si.commandBufferCount = 1;
                    si.pCommandBuffers    = &cmd;
                    const std::uint64_t waitValue = job.hostFence;
                    const std::uint64_t copyValue = g_copySeq + 1;
                    VkTimelineSemaphoreSubmitInfo tsi = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
                    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                    if (g_frameSemOk && waitValue != 0) {   // GPU-side wait for the host's draw (Tier 1)
                        tsi.waitSemaphoreValueCount = 1;
                        tsi.pWaitSemaphoreValues    = &waitValue;
                        si.waitSemaphoreCount       = 1;
                        si.pWaitSemaphores          = &g_frameSem;
                        si.pWaitDstStageMask        = &waitStage;
                    }
                    tsi.signalSemaphoreValueCount = 1;
                    tsi.pSignalSemaphoreValues    = &copyValue;
                    si.signalSemaphoreCount       = 1;
                    si.pSignalSemaphores          = &g_copySem;
                    si.pNext                      = &tsi;
                    r = vk.QueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
                    if (r == VK_SUCCESS) {
                        g_copySeq = copyValue;
                        g_tCmdLast[s][d] = copyValue;
                        {
                            std::lock_guard<std::mutex> rk(g_copyRecMx);
                            g_copyRec[1] = g_copyRec[0];
                            g_copyRec[0] = { job.hostFence, copyValue };
                        }
                        g_copySubmitted.store(copyValue);
                        g_newestDst = (int)d;
                    }
                }
                g_jobInflight.valid = false;
            }
            g_vki->ReleaseSubmissionQueue();
            g_jobCv.notify_all();

            const std::uint64_t us = (std::uint64_t)(lockMs * 1000.0);
            g_ctLockUs += us;
            std::uint64_t mx = g_ctLockMaxUs.load();
            while (us > mx && !g_ctLockMaxUs.compare_exchange_weak(mx, us)) {}
            ++g_ctN;
            if (r != VK_SUCCESS) {
                static bool s_logged = false;
                if (!s_logged) { s_logged = true; LOG::logline("!! [copythread] vkQueueSubmit failed (%d)", (int)r); }
            }
        }
    }

    void startCopyThread() {
        {
            std::lock_guard<std::mutex> lk(g_jobMx);
            g_jobStop = false;
            g_jobPending = CopyJob{};
            g_jobInflight = CopyJob{};
            g_newestDst = -1;
        }
        g_displayDst = -1;
        for (unsigned s = 0; s < 2; ++s) {
            for (unsigned d = 0; d < kDstCount; ++d) { g_tKey[s][d] = CopyKey{}; g_tCmdLast[s][d] = 0; }
        }
        g_copyThreaded = true;
        g_copyThread = std::thread(copyThreadMain);
    }

    void stopCopyThread() {
        if (!g_copyThread.joinable()) {
            g_copyThreaded = false;
            return;
        }
        {
            std::lock_guard<std::mutex> lk(g_jobMx);
            g_jobStop = true;
        }
        g_jobCv.notify_all();
        g_copyThread.join();
        g_copyThreaded = false;
    }

    // Until every posted copy is submitted or dropped (device reset, teardown).
    void waitCopyThreadIdle() {
        if (!g_copyThreaded) {
            return;
        }
        std::unique_lock<std::mutex> lk(g_jobMx);
        g_jobCv.wait(lk, [] { return !g_jobPending.valid && !g_jobInflight.valid; });
    }

    // Main thread: hand this host frame to the copy thread. Its dst is one no blit is still reading
    // (the read query has completed) and that is neither shown nor being written. A post that finds
    // one still pending replaces it (that older frame is skipped). Never blocks on DXVK.
    bool postCopyJob(std::uint64_t hostFence, std::uint32_t rtSlot) {
        if (g_seamProbe & 1u) {
            return true;
        }
        if (g_copyFlush) {
            g_vki->FlushRenderingCommands();
        }
        bool readDone[kDstCount];
        for (unsigned i = 0; i < kDstCount; ++i) {
            readDone[i] = !g_dstQueryIssued[i] || g_dstQuery[i]->GetData(nullptr, 0, 0) == S_OK;
        }
        {
            std::lock_guard<std::mutex> lk(g_jobMx);
            int target = -1;
            if (g_jobPending.valid) {
                target = (int)g_jobPending.dst;
                ++g_ctReplaced;
            } else {
                for (unsigned i = 0; i < kDstCount && target < 0; ++i) {
                    if ((int)i == g_newestDst || (int)i == g_displayDst || !readDone[i]
                        || (g_jobInflight.valid && g_jobInflight.dst == i)) {
                        continue;
                    }
                    target = (int)i;
                }
            }
            if (target < 0) {
                ++g_ctNoDst;
                return true;   // every dst busy: this frame is skipped, the composite keeps the last one
            }
            CopyJob j;
            j.valid = true;
            j.hostFence = hostFence;
            j.seq = ++g_jobSeq;
            j.rtSlot = rtSlot;
            j.dst = (unsigned)target;
            j.rw = g_rw;
            j.rh = g_rh;
            g_jobPending = j;
        }
        g_jobCv.notify_all();
        return true;
    }

    // The composite's source: the newest SUBMITTED copy. Waits up to g_copyBlitWaitMs for a posted copy to
    // be submitted (normally ~0: the same frame as the inline path showed). Past that it shows the newest
    // already submitted — one frame older, never torn — instead of waiting on DXVK's queue drain.
    IDirect3DTexture9* compositeSource() {
        if (!g_copyThreaded) {
            return g_dstTex[0];
        }
        std::unique_lock<std::mutex> lk(g_jobMx);
        auto idle = [] { return !g_jobPending.valid && !g_jobInflight.valid; };
        if (!idle()) {
            g_jobCv.wait_for(lk, std::chrono::microseconds((long long)(g_copyBlitWaitMs * 1000.0)), idle);
            if (!idle()) {
                ++g_ctLate;
            }
        }
        if (g_newestDst < 0) {
            return nullptr;
        }
        g_displayDst = g_newestDst;
        return g_dstTex[g_displayDst];
    }

    void releaseAll() {
        stopCopyThread();   // before anything it uses goes away (it may hold DXVK's lock)
        if (g_dev) {
            if (g_frameSem && vk.DestroySemaphore) { vk.DestroySemaphore(g_dev, g_frameSem, nullptr); }
            g_frameSem = VK_NULL_HANDLE;
            g_frameSemOk = false;
            waitCopyRetired();
            if (g_copySem && vk.DestroySemaphore) { vk.DestroySemaphore(g_dev, g_copySem, nullptr); }
            g_copySem = VK_NULL_HANDLE;
            g_copySemOk = false;
            g_copySubmitted.store(0);
            if (g_fence)     { vk.DestroyFence(g_dev, g_fence, nullptr); g_fence = VK_NULL_HANDLE; }
            if (g_cmdPool)   { vk.DestroyCommandPool(g_dev, g_cmdPool, nullptr); g_cmdPool = VK_NULL_HANDLE; g_cmd = VK_NULL_HANDLE; }
            g_copyCmd[0] = g_copyCmd[1] = VK_NULL_HANDLE;   // freed with the pool
            g_copyKey[0] = g_copyKey[1] = CopyKey{};
            for (unsigned s = 0; s < 2; ++s) {
                for (unsigned d = 0; d < kDstCount; ++d) { g_tCmd[s][d] = VK_NULL_HANDLE; g_tKey[s][d] = CopyKey{}; }
            }
            for (unsigned i = 0; i < 2; ++i) {
                if (g_importImg[i]) { vk.DestroyImage(g_dev, g_importImg[i], nullptr); g_importImg[i] = VK_NULL_HANDLE; }
                if (g_importMem[i]) { vk.FreeMemory(g_dev, g_importMem[i], nullptr); g_importMem[i] = VK_NULL_HANDLE; }
            }
        }
        for (unsigned i = 0; i < kDstCount; ++i) {
            if (g_dstQuery[i]) { g_dstQuery[i]->Release(); g_dstQuery[i] = nullptr; }
            if (g_dstTex[i])   { g_dstTex[i]->Release();   g_dstTex[i] = nullptr; }
            g_dstImg[i] = VK_NULL_HANDLE;
            g_dstQueryIssued[i] = false;
        }
        g_mainTexValid = false;
        for (unsigned i = 0; i < 2; ++i) {
            if (g_hostHandle[i]) { CloseHandle(g_hostHandle[i]); g_hostHandle[i] = nullptr; }
            if (g_frameEvent[i]) { CloseHandle(g_frameEvent[i]); g_frameEvent[i] = nullptr; }
        }
        LoadPicture::end("the seam closed");
        D3D11Present::releaseHost();   // before the handles it opened are closed; the window's swapchain stays
        if (g_keptHandle) { CloseHandle(g_keptHandle); g_keptHandle = nullptr; }
        D3D11Present::configureKept(nullptr);
        if (g_fenceHandle) { CloseHandle(g_fenceHandle); g_fenceHandle = nullptr; }
        g_frameEventOk = false;
        if (g_vki)         { g_vki->Release(); g_vki = nullptr; }
        g_inst = VK_NULL_HANDLE; g_phys = VK_NULL_HANDLE; g_dev = VK_NULL_HANDLE; g_queue = VK_NULL_HANDLE;
    }

    // Re-derive the current internal render size from g_renderScale + the backbuffer, clamp it to
    // the allocation (g_w/g_h), and restamp it into every subsequent host render RPC. Cheap — call
    // on any scale change (panel slider). Takes effect on the next kickoff with no reallocation.
    void recomputeRenderSize() {
        float s = g_renderScale;
        if (s < kMinRenderScale)  s = kMinRenderScale;
        if (s > g_maxRenderScale) s = g_maxRenderScale;   // never exceed what was ALLOCATED
        UINT rw = (UINT)(g_bbW * s + 0.5f);
        UINT rh = (UINT)(g_bbH * s + 0.5f);
        if (rw > g_w) rw = g_w;   if (rw < 1) rw = 1;
        if (rh > g_h) rh = g_h;   if (rh < 1) rh = 1;
        g_rw = rw;
        g_rh = rh;
        if (g_client) g_client->setNextRenderSize(g_rw, g_rh);
    }

    // Reset ALL client-side host-residency + dedup state so a freshly re-initialised host is fully
    // re-fed. Called on a seam RE-init (device re-creation, e.g. an in-session resolution change:
    // MW releases the device and calls CreateDevice again, re-running DistantLand::init → lazyInit).
    // The host's init() tears down its prior instance (fresh geometry arena + EMPTY bindless texture
    // table), so every stale client map would otherwise make the client believe old slots are still
    // resident and never re-ship. Pure client-side state (maps/ints/pending blobs); no D3D/VK release.
    //
    // NOTE (2026-07-22): an in-session RESOLUTION change (MW re-creating its device) is NOT supported
    // while the D3D9Ex takeover is live — see tasks/forge-device-recreation.md. g_spikeForceDefaultPool
    // translates MW's MANAGED allocations to DEFAULT, and MW's engine assumes MANAGED survives a device
    // change, so its own resources (UI textures included) are left dangling and it crashes in unrelated
    // subsystems. This reset is kept because it is correct and needed for the paths that DO re-init,
    // but it cannot make a full device re-creation safe on its own.
    void resetResidencyForReinit() {
        // The stream lane's batch belongs to the OLD host frame state: let it finish (the host's
        // worker answers it, or answers it failed if its renderer is torn down) before forgetting it.
        if (g_client) { g_client->streamUploadDrain(); }
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            g_texStreamFlight.clear();
            g_slotStagedBatch.clear();
            g_texSwapSerial = 0;
            g_texShippedSerial = 0;
            g_texSlot.clear();
            g_texRetryMiss.clear();
            g_slotName.clear();
            g_slotLastUsed.clear();
            g_slotBytes.clear();
            g_texFreeSlots.clear();
            g_texStreamQueue.clear();          // its slots belonged to the OLD host
            g_texRetireSlots.clear();          // ...and so did these
            g_gridTexQueue.clear();            // the epoch bump below makes the prefetch rescan
            g_nextTexSlot = 1;                 // 0 = host default white
            ++g_texEpoch;                      // invalidate every cached ResolvedTex fast-path (name+epoch)
            g_texPendingEntries.clear();       // drop tex uploads staged for the OLD host
            g_texPendingBytes = 0;
            g_texPendingCount = 0;
        }
        g_keySlot.clear();
        g_uploadedRev.clear();
        clearBlocks();                         // the fresh host has an empty block table
        g_nextSlot = 0;
        g_pendingBlob.clear();                 // drop geom staged for the OLD host
        g_pendingParts = 0;
        // Bump the cell epoch so the fresh host evicts its stale shadow/caster records.
        ++g_cellEpoch;
        // The geometry cache is purged by GeometryCache::init, which sees the device change and runs
        // earlier in DistantLand::init — the cache must not outlive its device.
        LOG::logline(">> [seam] device re-creation: reset client residency (epoch=%u)", g_cellEpoch);
    }

    bool initVulkanCopy();
    void lazyInitTail();
    bool g_keepHostPending = false;   // keepHostForNewDevice said yes: init() re-attaches (reattachNewDevice)
    IDirect3DTexture9* g_keptSys = nullptr;   // keptTextureD3D11's pair, on MW's CURRENT device (releaseOldDeviceObjects)
    IDirect3DTexture9* g_keptDef = nullptr;
    UINT g_keptW = 0, g_keptH = 0;

    // Every object this file holds from MW's D3D9 device: on a device re-creation they belong to the dead one. The UI
    // memo's references also kept the old device alive (its textures hold it). Host slots named after them age out.
    void releaseOldDeviceObjects() {
        for (auto& kv : g_uiTex) { kv.first->Release(); }
        g_uiTex.clear();
        g_capTexMemo.clear();
        g_capInTexMemo.clear();
        g_sunDX9Texture = nullptr;
        if (g_keptSys) { g_keptSys->Release(); g_keptSys = nullptr; }
        if (g_keptDef) { g_keptDef->Release(); g_keptDef = nullptr; }
        g_keptW = g_keptH = 0;
    }


    // Seam bring-up (called from RenderProcess::init, under the loading bar / live by menu).
    void lazyInit(IDirect3DDevice9* device) {
        // Seam already up ⇒ this is a RE-init on a re-created device (resolution/mode change). Drop all
        // stale residency BEFORE the fresh renderInit so the new host gets a complete re-feed.
        if (g_initOk) {
            g_initOk = false;                  // a failed re-init must report the seam down, not stale-up
            releaseOldDeviceObjects();
            resetResidencyForReinit();
            RenderProcess::dropPendingCopy();  // its fence/slot name the OLD host's frame
        }
        // THE TAKEOVER NEEDS NO VULKAN (step 3, 12-16): Morrowind's process presents the host's slots through D3D11
        // (d3d11present.h), screenshots and save pictures read them through D3D11 too, and UI textures are read back
        // by a D3D9 draw (readbackTexDraw). So the DXVK interop (slot import, dst textures, copy infrastructure,
        // semaphore) is brought up only for the composite (Render Mode = Composite), and MW's device may be any D3D9.
        const bool vulkanSeam = !D3D11Present::enabled();
        if (vulkanSeam) {
            if (FAILED(device->QueryInterface(__uuidof(ID3D9VkInteropDevice), (void**)&g_vki)) || !g_vki) {
                LOG::logline("!! [seam] main device is not DXVK (no ID3D9VkInteropDevice) — seam disabled");
                return;
            }
            g_vki->GetVulkanHandles(&g_inst, &g_phys, &g_dev);
            uint32_t queueIndex = 0;
            g_vki->GetSubmissionQueue(&g_queue, &queueIndex, &g_qFamily);
            if (!g_inst || !g_phys || !g_dev || !g_queue) {
                LOG::logline("!! [seam] DXVK returned null Vulkan handles — seam disabled");
                releaseAll();
                return;
            }
            if (!loadVulkan()) {
                releaseAll();
                return;
            }
        } else {
            LOG::logline(">> [seam] D3D11 takeover: no Vulkan interop (MW's device needs no DXVK)");
        }

        // Size the ALLOCATION to ceiling render-scale x backbuffer (the shared RT + imported
        // VkImage + g_mainTex are all created at this size). The scene renders into a g_rw x g_rh
        // sub-rect for live supersampling; the composite stretches it to the g_bbW x g_bbH
        // backbuffer. At the default scale 1.0 the render size equals the backbuffer.
        {
            IDirect3DSurface9* bb = nullptr;
            if (SUCCEEDED(device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) && bb) {
                D3DSURFACE_DESC sd = {};
                if (SUCCEEDED(bb->GetDesc(&sd)) && sd.Width && sd.Height) {
                    g_bbW = sd.Width;
                    g_bbH = sd.Height;
                }
                bb->Release();
            }
            // ⚠ ORDER: the env override is read BEFORE g_w/g_h are derived. It used to be read
            // after, which was harmless only because the ceiling was a hardcoded 2.0 that always
            // covered it. Now that the ceiling defaults to 1.0, reading it afterwards would size
            // the allocation to 1.0x and then set a render scale it has no room for.
            {
                char rs[32] = {};
                if (GetEnvironmentVariableA("MGE_RENDER_SCALE", rs, sizeof(rs)) > 0) {
                    const float s = (float)std::atof(rs);
                    if (s >= kMinRenderScale && s <= kRenderScaleHardCap) {
                        g_maxRenderScale = s;   // raise the ceiling to exactly what was asked for
                        g_renderScale    = s;
                        LOG::logline(">> [seam] MGE_RENDER_SCALE=%.2f applied at init "
                                     "(SSAA opt-in; allocation ceiling raised to %.2fx)", s, s);
                    } else {
                        LOG::logline("!! [seam] MGE_RENDER_SCALE='%s' out of [%.2f..%.2f] — ignored,"
                                     " ceiling stays %.2fx",
                                     rs, kMinRenderScale, kRenderScaleHardCap, g_maxRenderScale);
                    }
                }
            }
            g_w = (UINT)(g_bbW * g_maxRenderScale + 0.5f);
            g_h = (UINT)(g_bbH * g_maxRenderScale + 0.5f);
            // D3D11 takeover: the slots are sized to the window's monitor (borderless only, so the window never
            // exceeds it) and a later resolution change is only a render-rect change: keepHostForNewDevice. Not with
            // an upscaler: it writes the whole slot, so its output size must be the back buffer.
            if (D3D11Present::enabled() && Configuration.Upscaler == 0) {
                UINT monW = 0, monH = 0;
                D3DDEVICE_CREATION_PARAMETERS cp = {};
                if (SUCCEEDED(device->GetCreationParameters(&cp))) {
                    MONITORINFO mi = { sizeof(mi) };
                    if (GetMonitorInfoA(MonitorFromWindow(cp.hFocusWindow, MONITOR_DEFAULTTOPRIMARY), &mi)) {
                        monW = (UINT)(mi.rcMonitor.right - mi.rcMonitor.left);
                        monH = (UINT)(mi.rcMonitor.bottom - mi.rcMonitor.top);
                    }
                }
                g_w = std::max(g_w, (UINT)(monW * g_maxRenderScale + 0.5f));
                g_h = std::max(g_h, (UINT)(monH * g_maxRenderScale + 0.5f));
            }
            // MGE_RENDER_SCALE is read above, before the sizing. It exists so a resolution sweep can
            // be SCRIPTED: the scale is otherwise reachable only through the panel slider, and the
            // perf harness runs minimized with no one at the keyboard — without it, "measure at 3
            // resolutions" means 3 rebuilds that are then not provably identical in anything else.
            // GetEnvironmentVariableA rather than getenv: getenv reads a CRT snapshot and trips
            // C4996 here, and we already have windows.h.
            recomputeRenderSize();   // sets g_rw/g_rh + stamps the host render size (g_client is live here)
            LOG::logline(">> [seam] backbuffer %ux%u — alloc %ux%u (ceiling %.2fx%s), render %ux%u (scale %.2fx)",
                         g_bbW, g_bbH, g_w, g_h, g_maxRenderScale,
                         g_maxRenderScale > 1.0f ? "" : ", SSAA off", g_rw, g_rh, g_renderScale);
        }

        // Host brings up Forge + creates the shared RT; returns the NT handle already
        // duplicated into THIS process.
        HANDLE hostHandle[2] = {};
        HANDLE hostFence = nullptr;
        HANDLE hostEvent[2] = {};
        // MSAA: Configuration.AALevel is the D3DMULTISAMPLE value (0/2/4/8); map 0 -> 1 sample.
        // DLSS / DLAA (MGE.ini Upscaler) REPLACES MSAA: the host's upscaler only runs single-sample.
        // ...except value 6, MSAA 4x + 2x UPSAMPLE: the host rasterises at half the output with MSAA 4x
        // and widens it itself (msaaup), so it NEEDS the 4 samples whatever Antialiasing Level says.
        const std::uint32_t upscaleMode = Configuration.Upscaler;
        const bool msaaUpsample = (upscaleMode == 6u);
        const std::uint32_t sampleCount = msaaUpsample ? 4u
                                        : ((upscaleMode == 0 && Configuration.AALevel > 0)
                                           ? (std::uint32_t)Configuration.AALevel : 1u);
        if (upscaleMode != 0 && !msaaUpsample && Configuration.AALevel > 0) {
            LOG::logline(">> [seam] Upscaler %u set: MSAA %ux ignored on the host", upscaleMode,
                         (unsigned)Configuration.AALevel);
        }
        // AF: Configuration.AnisoLevel (0 = off, else max anisotropy) — host sampler (Phase 2).
        const std::uint32_t anisoLevel = (std::uint32_t)Configuration.AnisoLevel;
        const bool initOk = g_client->renderInitBlocking(g_w, g_h, sampleCount, anisoLevel, nullptr, nullptr,
                                                         &hostHandle[0], &hostFence, &hostEvent[0],
                                                         &hostHandle[1], &hostEvent[1], upscaleMode, &g_keptHandle);
        D3D11Present::configureKept(g_keptHandle);
        // Adopt everything we were handed first, so releaseAll() closes it on any failure below.
        for (unsigned i = 0; i < 2; ++i) {
            g_hostHandle[i] = hostHandle[i];
            g_frameEvent[i] = hostEvent[i];   // may be null; only used if the semaphore import fails
        }
        g_fenceHandle = hostFence;   // may be null; probeSharedFenceSemaphore reports either way
        if (!initOk || hostHandle[0] == nullptr || hostHandle[1] == nullptr) {
            LOG::logline("!! [seam] renderInit RPC failed or no shared RT pair (%p %p); seam disabled",
                         hostHandle[0], hostHandle[1]);
            releaseAll();
            return;
        }
        LOG::logline(">> [seam] host shared-RT NT handles (this process) = %p %p", hostHandle[0], hostHandle[1]);

        if (vulkanSeam && !initVulkanCopy()) {
            releaseAll();
            return;
        }
        if (!vulkanSeam) {
            LOG::logline(">> [seam][tier1] D3D11 takeover: the presenter GPU-waits the host's shared fence");
        }
        // No semaphore ⇒ fall back to the host's frame EVENT: a CPU wait before the copy instead of
        // a GPU one, but it still frees the host from settling its own frame. Needs the fence too —
        // the event is only ever set by that fence's SetEventOnCompletion.
        g_frameEventOk = !g_frameSemOk && g_frameEvent[0] != nullptr && g_frameEvent[1] != nullptr
                      && g_fenceHandle != nullptr;
        {   // MGE_TIER1_EVENT=0: force the old blocking contract, for A/B against the event handoff.
            char v[4] = {};
            if (g_frameEventOk && GetEnvironmentVariableA("MGE_TIER1_EVENT", v, sizeof(v)) > 0 && v[0] == '0') {
                g_frameEventOk = false;
                LOG::logline(">> [seam][tier1] MGE_TIER1_EVENT=0 — event handoff declined");
            }
        }
        g_client->setClientSyncsOnFence(g_frameSemOk ? 1u : g_frameEventOk ? 2u : 0u);
        LOG::logline(">> [seam][tier1] host frame overlap %s",
                     g_frameSemOk   ? "ENABLED (client GPU-waits the shared fence before each RT copy)"
                     : g_frameEventOk ? "ENABLED via EVENT (client CPU-waits the host's frame event before each RT copy)"
                                      : "DISABLED (no semaphore, no event — host keeps its own fence wait)");
        lazyInitTail();
    }

    // The composite's Vulkan side: import the host's two slots, the DXVK dst texture(s), the copy infrastructure and
    // (opt-in) the copy thread, then the shared-fence semaphore probe. False = the seam is disabled.
    bool initVulkanCopy() {
        // Cross-vendor: pick the first external handle type the GPU can import.
        const VkExternalMemoryHandleTypeFlagBits candidates[] = {
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
        };
        bool picked = false;
        for (VkExternalMemoryHandleTypeFlagBits c : candidates) {
            if (handleTypeImportable(c)) { g_htype = c; picked = true; break; }
        }
        if (!picked) {
            LOG::logline("!! [seam] GPU reports no importable D3D12/D3D11 external image type — seam disabled");
            return false;
        }
        LOG::logline(">> [seam] importing host RT as external handle type %d", (int)g_htype);

        if (!importHostImage(0) || !importHostImage(1)) {
            return false;
        }
        if (!createDstTexture(0)) {
            return false;
        }
        if (!createCopyInfra()) {
            LOG::logline("!! [seam] failed to create Vulkan copy infrastructure — seam disabled");
            return false;
        }
        // The copy thread (g_copyThreaded) needs the copy timeline, the two further dst textures, every
        // one with its read query, and its own command buffers; short of any of it, the inline path.
        {
            char v[8] = {};
            // Opt-in (MGE_COPY_THREAD=1). Measured 12-07: no dt gain over inline, every composite came
            // out late (one host frame of extra latency), and it did not stop the 24 fps lock on its own.
            const bool want = GetEnvironmentVariableA("MGE_COPY_THREAD", v, sizeof(v)) > 0 && v[0] == '1';
            if (GetEnvironmentVariableA("MGE_COPY_WAIT_MS", v, sizeof(v)) > 0) {
                g_copyBlitWaitMs = std::max(0.0, std::atof(v));
            }
            bool ok = want && g_copySemOk && g_dstQuery[0] != nullptr;
            for (unsigned i = 1; ok && i < kDstCount; ++i) {
                ok = createDstTexture(i) && g_dstQuery[i] != nullptr;
            }
            if (ok) {
                VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
                cbi.commandPool        = g_cmdPool;
                cbi.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                cbi.commandBufferCount = 2 * kDstCount;
                ok = vk.AllocateCommandBuffers(g_dev, &cbi, &g_tCmd[0][0]) == VK_SUCCESS;
            }
            if (ok) {
                startCopyThread();
            } else {
                for (unsigned i = 1; i < kDstCount; ++i) {   // the inline path keeps [0] only
                    if (g_dstQuery[i]) { g_dstQuery[i]->Release(); g_dstQuery[i] = nullptr; }
                    if (g_dstTex[i])   { g_dstTex[i]->Release();   g_dstTex[i] = nullptr; }
                    g_dstImg[i] = VK_NULL_HANDLE;
                }
            }
            LOG::logline(">> [seam] RT copy %s", g_copyThreaded
                         ? "on the COPY THREAD (main never waits on DXVK's queue drain), 3 dst textures"
                         : want ? "INLINE (copy thread unavailable: no copy timeline / query / buffers)"
                                : "INLINE (default; MGE_COPY_THREAD=1 = the copy thread)");
            if (g_copyThreaded) {
                LOG::logline(">> [seam] composite waits up to %.1f ms for this frame's copy (MGE_COPY_WAIT_MS)", g_copyBlitWaitMs);
            }
        }
        // Tier 1: import the host's shared frame fence as a timeline semaphore, and tell the host
        // whether it worked. THIS CALL IS THE SAFETY INTERLOCK — the host only stops fence-waiting
        // its own frame once we have said we can wait it ourselves, so an import failure silently
        // degrades to the old blocking behaviour instead of to a torn composite.
        probeSharedFenceSemaphore();
        return true;
    }

    // The rest of the seam bring-up, both modes: env switches, then the seam is up.
    void lazyInitTail() {
        {   // MGE_COPY_AT_BLIT=0|1: the harness's switch for the 1-ahead vs 1.5-ahead A/B (numpad-*
            // cycles it live). Read here so every seam bring-up starts from the environment's choice.
            char v[4] = {};
            if (GetEnvironmentVariableA("MGE_COPY_AT_BLIT", v, sizeof(v)) > 0) {
                g_copyAtBlit = (v[0] != '0');
                LOG::logline(">> [seam] MGE_COPY_AT_BLIT=%c — RT copy %s", v[0],
                             g_copyAtBlit ? "at the blit (1.5-ahead)" : "at the collect (1-ahead)");
            }
            if (GetEnvironmentVariableA("MGE_SEAM_PROBE", v, sizeof(v)) > 0) {
                g_seamProbe = static_cast<unsigned>(std::atoi(v)) & 15u;
                LOG::logline("!! [seam] MGE_SEAM_PROBE=%u — measurement only: %s%s%s%s", g_seamProbe,
                             (g_seamProbe & 1u) ? "RT copy SKIPPED " : "", (g_seamProbe & 2u) ? "composite SKIPPED " : "",
                             (g_seamProbe & 4u) ? "UI + Present SKIPPED " : "",
                             (g_seamProbe & 8u) ? "slot-reuse copy wait SKIPPED (may tear)" : "");
            }
            // G-Sync prototype: the client presents through D3D11, so MW's own Present, its back-buffer UI and the
            // composite blit go (bits 2 and 1, the takeover's), and the copy is replaced (copyHostRtToDst).
            if (D3D11Present::enabled()) {
                g_seamProbe |= 6u;
                LOG::logline(">> [seam] MGE_D3D11_PRESENT=1: probe bits 1|2 set (no blit, no MW Present) -> %u", g_seamProbe);
            }
            // MGE_FRAME_AHEAD=0: boot with frame-ahead OFF — the third numpad-* state, which the
            // harness cannot reach by key. Exists so the OFF path gets tested at all (it once froze).
            if (GetEnvironmentVariableA("MGE_FRAME_AHEAD", v, sizeof(v)) > 0) {
                g_frameAheadLive = (v[0] != '0');
                LOG::logline(">> [seam] MGE_FRAME_AHEAD=%c — frame-ahead pipelining %s", v[0],
                             g_frameAheadLive ? "ON" : "OFF");
            }
        }

        g_initOk = true;
        LOG::logline(">> [seam] %s seam ready (%ux%u). F11 toggles Forge / vanilla.",
                     D3D11Present::enabled() ? "D3D11 takeover" : "DXVK Vulkan-interop", g_w, g_h);

        // M1b/M1c: bring up the geometry upload + per-frame draw-list channels.
        initSceneVecs();

        // NOTE: do NOT walk the geometry cache here. lazyInit runs inside DistantLand::init during MW's
        // device RE-CREATION, while the engine is mid-teardown — dereferencing cached NiTriShape
        // pointers at that point walks memory MW is in the middle of freeing (observed: MW's own
        // "Menu Error: Memory pointer corrupted" dialog on an exterior resolution change). The world
        // is re-captured later, by the warm-up's full walks, once MW is back in a stable state.
    }

    // Copy the imported host RT -> the DXVK D3D9 texture's VkImage, on DXVK's own queue.
    // Blocking: CPU-waits the copy so the subsequent StretchRect reads finished pixels.
    //
    // hostFenceValue (Tier 1): the value the host signalled on the SHARED D3D12 frame fence for the
    // frame we are copying. The host no longer blocks on its own fence, so the RPC reply arrives
    // while the GPU may still be drawing into this very image — without an explicit wait, every
    // frame would copy a half-drawn RT. We add the imported timeline semaphore as a WAIT on the
    // copy's submit, which is a GPU-side dependency: it costs nothing on the CPU, and under
    // frame-ahead (deferFinish) the copy already happens at the NEXT frame's BeginScene, by which
    // point the semaphore is long signalled and the wait is free in the steady state.
    //
    // 0 (or no imported semaphore) ⇒ no sync object. We cannot make the copy safe from this side, so
    // the client tells the host so every kickoff (renderFrameParams.clientSyncsOnFence) and the host
    // keeps its old end-of-frame fence wait — the reply then means "GPU-complete" exactly as before
    // and this copy is safe with no wait at all. That is the fallback for a DXVK build where step
    // 0a's import fails; it costs the Tier 1 win, not correctness.
    //
    // rtSlot (P3): which of the host's two shared RTs this frame rendered into (the finish reply's
    // rtSlot) — the image copied, and in event mode the event waited.
    // ─── A MENU NEVER WAITS FOR THE WORLD (2026-12-10, the "stuck at 24 fps" recurrence) ─────────────
    // User recipe (ibowildernessmiddleofnowhere): open a menu, click; on release a burst of 24 fps; leave
    // the menu, stuck at 24. The click refreshes the world for kMenuClickRefresh frames, and each of those
    // copies waited here for the host's frame — 20-26 ms of GPU while MW's own menu frames (6 ms) share
    // the GPU — so the presents went 6, 6, 6, 40: the cadence G-Sync's low-framerate mode locks onto, and
    // the copy then kept the pin (lock=39 ms) after the menu closed. The fix keeps the menu's present
    // rhythm whatever the world costs: while a menu is open (setMenuCopyNoWait), a copy whose host frame
    // is not finished is OWED instead of waited for — g_mainTex keeps the previous frame, the menu keeps
    // presenting it — and every blit/Present retries it without blocking (retryOwedCopy). The menu kicks
    // no new world frame while one is owed (menuCopyOwed), so the host cannot reuse the owed RT slot.
    // Leaving the menu drops the no-wait flag; an owed copy then lands (blocking, as before) at the next
    // drain, ahead of any newer frame's copy. Event handoff only (the default); the semaphore handoff
    // waits on the GPU, not here.
    bool g_menuCopyNoWait = false;
    // ─── BREAKING THE 24 FPS LOOP ONCE IT HAS FORMED (2026-12-10, user catch after the no-wait menu) ──────────
    // The no-wait menu kept the menu's cadence (median 6.1 ms over 3 menus), yet after the third one play still sat
    // at 41.7 ms: the last two menu refreshes already waited lock=40 ms, i.e. MW's own present had become a 41.7 ms
    // present (G-Sync's low-framerate mode at 2x its 24 Hz floor). From there the loop feeds itself: every play
    // frame copies, the copy takes DXVK's submission lock, the lock waits for the submit thread, which is inside
    // MW's 41.7 ms present — so every present lands 41.7 ms after the last, and the display keeps seeing 24 fps.
    // Menus (no copy) run free, which is why only PLAY stays pinned. Breaking it: when kUnpinRun copies in a row
    // each waited > kUnpinLockMs on that lock, the next kUnpinSkip copies are DROPPED (not owed: a newer frame
    // follows, and g_mainTex keeps showing the previous one), so MW presents freely for those frames, exactly as in
    // a menu, and the display can leave the mode. A cooldown keeps a genuinely slow frame from being skipped over
    // and over. Off with MGE_NO_UNPIN=1.
    constexpr double   kUnpinLockMs   = 30.0;
    constexpr unsigned kUnpinRun      = 3;
    constexpr unsigned kUnpinSkip     = 2;
    constexpr double   kUnpinCooldown = 5000.0;   // ms
    unsigned g_unpinRun = 0, g_unpinSkipLeft = 0, g_unpinFired = 0;
    double   g_unpinLastMs = -1.0e9;
    int      g_unpinEnabled = -1;   // -1 = not read yet
    struct OwedCopy { bool valid = false; std::uint64_t fence = 0; std::uint32_t rtSlot = 0; };
    OwedCopy g_owedCopy;
    unsigned g_owedCopies = 0, g_owedRetries = 0;   // [menu] accounting

    double g_pictureReadyMs = 0.0, g_picturePacedMs = 0.0;   // [present-gap]: the picture was finished; the FPS limit let it go
    bool g_readbackCopy = false;   // the kept-frame readback's copy (P3.1): always the Vulkan copy into g_dstTex
    bool copyHostRtToDst(std::uint64_t hostFenceValue, std::uint32_t rtSlot) {
        // G-Sync prototype (d3d11present.h): Morrowind's process presents the host's finished frame through D3D11
        // instead of copying it into DXVK's back buffer (probe bits 1|2 skip the blit and MW's own Present).
        if (D3D11Present::enabled() && !g_readbackCopy) {
            // The holds (GI warm hold, load hold): here, not at MW's Present. In the takeover MW's own Present is always
            // skipped (probe bit 4), so a hold tested there never ran; the host's frame reaches the screen only here.
            // A held frame counts as delivered (the next one replaces it) and the window keeps the last image.
            if (RenderProcess::giHold() || RenderProcess::loadHold()) { return true; }   // (a loading screen that is up stays up)
            if (LoadPicture::up()) {
                if (!LoadPicture::ripe()) { return true; }
                LoadPicture::end("the world is ready");
                D3D11Present::fadeLoadPicture();
                RenderProcess::kaNoteLoadPicture(LoadPicture::lastMs());   // the gap to the first world picture is measured from it
            }
            g_pictureReadyMs = nowMs();
            D3D11Present::configureHost(g_hostHandle[0], g_hostHandle[1], g_fenceHandle, g_rw, g_rh);
            if (RenderProcess::kaPresenting()) { D3D11Present::nextKind(D3D11Present::Kind::KeepAlive); }
            else { framePacePicture(); }
            g_picturePacedMs = nowMs();
            const bool shown = D3D11Present::presentHostFrame(g_devHwnd, g_bbW, g_bbH, hostFenceValue, rtSlot);
            if (shown) { RenderProcess::kaNotePresent(); }
            return shown;
        }
        if (g_copyThreaded) {
            return postCopyJob(hostFenceValue, rtSlot);   // the copy thread does the lock + submit
        }
        if (g_seamProbe & 1u) {
            return true;
        }
        const unsigned slot = rtSlot & 1u;
        if (g_owedCopy.valid && g_owedCopy.fence != hostFenceValue) {
            // A newer frame's copy while an older one is owed (the menu closed between them): land the old
            // one first, waiting if it must, so g_mainTex never goes backwards — the pre-fix behaviour.
            const OwedCopy o = g_owedCopy;
            g_owedCopy.valid = false;
            const bool nw = g_menuCopyNoWait;
            g_menuCopyNoWait = false;
            copyHostRtToDst(o.fence, o.rtSlot);
            g_menuCopyNoWait = nw;
        }
        if (g_menuCopyNoWait && g_frameEventOk && hostFenceValue != 0
            && WaitForSingleObject(g_frameEvent[slot], 0) != WAIT_OBJECT_0) {
            g_owedCopy.valid = true; g_owedCopy.fence = hostFenceValue; g_owedCopy.rtSlot = rtSlot;
            ++g_owedCopies;
            return true;   // g_mainTex keeps the previous frame; retryOwedCopy lands this one
        }
        g_owedCopy.valid = false;   // this call is the owed one (retry), or none was owed
        if (g_unpinSkipLeft > 0 && !g_menuCopyNoWait) {
            --g_unpinSkipLeft;
            return true;   // BREAKING THE 24 FPS LOOP: this frame's copy is dropped; MW presents freely
        }
        // Spike attribution (rare 12ms "Forge RT copy" with host already finished): the outer
        // zone can't say WHICH of the three main-thread blockers stalled — the DXVK flush (drains
        // MW's whole pending D3D9 batch), the submit-queue lock (contends DXVK's submit thread),
        // or the fence wait (our copy drains BEHIND MW's already-queued GPU work). Wall-time each
        // phase; on a spike, log the split so the next occurrence names its own cause.
        const double tc0 = nowMs();
        {
            // Flush any DXVK rendering that touches the dst image before we use its queue.
            MGE_ZoneScopedN("RTcopy: DXVK flush");
            if (g_copyFlush) {
                g_vki->FlushRenderingCommands();
            }
        }
        const double tcFlush = nowMs();

        // [lowfps] PROBE: before waiting for the previous copy, read where both timelines stand. If the
        // HOST's fence already passed the value that copy waits on, the host is done and the copy is
        // stuck behind something else on DXVK's queue (MW's present); if not, we are waiting on the host.
        std::uint64_t lfPendCopy = 0, lfPendHost = 0, lfCopyNow = 0, lfHostNow = 0;
        if (vk.GetSemaphoreCounterValue && g_copySemOk) {
            lfPendCopy = g_copySubmitted.load();
            {
                std::lock_guard<std::mutex> lk(g_copyRecMx);
                lfPendHost = g_copyRec[0].hostFence;
            }
            vk.GetSemaphoreCounterValue(g_dev, g_copySem, &lfCopyNow);
            if (g_frameSemOk) { vk.GetSemaphoreCounterValue(g_dev, g_frameSem, &lfHostNow); }
        }
        const double lfW0 = nowMs();
        waitCopyRetired();   // g_cmd is reused: the previous copy must have executed
        const double lfW1 = nowMs();
        // The PREVIOUS call's split (this call's is only known at its end). The 2026-10-17 evening
        // episode spent 36 ms/frame inside "record" with this wait under 10 ms, so the probe never
        // armed: it now also arms on the whole non-wait copy time and names its parts.
        static double s_lfPrevCopy = 0.0, s_lfPrevSem = 0.0, s_lfPrevCmds = 0.0;
        {
            // SLOW-STATE edges, judged on 60-frame BLOCK MEANS: ENTER when a block's mean copy wait OR
            // mean non-wait copy time is >= 10 ms, EXIT when both are under 3 ms. (A run of 30 frames
            // all >= 20 ms never armed on the 2026-10-17 episode: it averaged 21 ms with frames dipping
            // under 20.) Two lines per episode. hostDone = slow-block frames whose host fence had
            // ALREADY passed at the wait's start (-> DXVK's queue, not the host); present / pace = the
            // engine Present and the MGE frame limiter just before (a Present that blocks for the
            // extra time = presentation). sem / cmds = the semaphore reads above / the command
            // recording below, the two other parts of "record".
            static unsigned s_bn = 0, s_bHost = 0, s_n = 0, s_hostDone = 0;
            static double   s_bW = 0.0, s_bPres = 0.0, s_bPace = 0.0, s_sum = 0.0, s_pres = 0.0;
            static double   s_bC = 0.0, s_bS = 0.0, s_bK = 0.0, s_sumC = 0.0, s_sumS = 0.0, s_sumK = 0.0;
            static double   s_bF = 0.0, s_sumF = 0.0;   // the DXVK flush before all of it (2026-12-07: the unnamed ~29 ms?)
            static bool     s_in = false;
            static std::uint32_t s_enter = 0;
            const double w = lfW1 - lfW0;
            const bool hostDone = lfPendHost != 0 && lfHostNow >= lfPendHost;
            ++s_bn; s_bW += w; s_bPres += g_lfPresent; s_bPace += g_lfPace; if (hostDone) { ++s_bHost; }
            s_bC += s_lfPrevCopy; s_bS += s_lfPrevSem; s_bK += s_lfPrevCmds; s_bF += tcFlush - tc0;
            if (s_bn >= 60) {
                const double mw = s_bW / s_bn, mp = s_bPres / s_bn, mpace = s_bPace / s_bn;
                const double mc = s_bC / s_bn, ms = s_bS / s_bn, mk = s_bK / s_bn, mf = s_bF / s_bn;
                if (s_in) {
                    s_n += s_bn; s_sum += s_bW; s_pres += s_bPres; s_hostDone += s_bHost;
                    s_sumC += s_bC; s_sumS += s_bS; s_sumK += s_bK; s_sumF += s_bF;
                }
                if (!s_in && (mw >= 10.0 || mc >= 10.0)) {
                    char disp[96];
                    describeDisplay(disp, sizeof(disp));
                    LOG::logline("!! [lowfps] ENTER frame=%u: 60-frame mean copy wait %.1f ms, present %.1f ms, pace %.1f ms"
                                 " | non-wait copy %.1f ms (sem %.1f wait %.1f cmds %.1f) | DXVK flush %.1f ms"
                                 " | host done on %u/60 (%s) | host fence %llu / needs %llu | copy sem %llu / pending %llu | %s",
                                 g_frame, mw, mp, mpace, mc, ms, mw, mk, mf, s_bHost,
                                 (s_bHost * 2u > s_bn) ? "stuck behind DXVK's queue" : "waiting on the host",
                                 (unsigned long long)lfHostNow, (unsigned long long)lfPendHost,
                                 (unsigned long long)lfCopyNow, (unsigned long long)lfPendCopy, disp);
                    s_in = true; s_enter = g_frame; s_n = 0; s_sum = 0.0; s_pres = 0.0; s_hostDone = 0;
                    s_sumC = 0.0; s_sumS = 0.0; s_sumK = 0.0; s_sumF = 0.0;
                } else if (s_in && mw < 3.0 && mc < 3.0) {
                    char disp[96];
                    describeDisplay(disp, sizeof(disp));
                    LOG::logline("!! [lowfps] EXIT frame=%u after %u frames: mean copy wait %.1f ms, present %.1f ms,"
                                 " non-wait copy %.1f ms (sem %.1f cmds %.1f), DXVK flush %.1f ms,"
                                 " host already done on %u/%u | now present %.1f ms | %s",
                                 g_frame, g_frame - s_enter, s_n ? s_sum / s_n : 0.0, s_n ? s_pres / s_n : 0.0,
                                 s_n ? s_sumC / s_n : 0.0, s_n ? s_sumS / s_n : 0.0, s_n ? s_sumK / s_n : 0.0, s_n ? s_sumF / s_n : 0.0,
                                 s_hostDone, s_n, mp, disp);
                    s_in = false;
                }
                s_bn = 0; s_bHost = 0; s_bW = 0.0; s_bPres = 0.0; s_bPace = 0.0;
                s_bC = 0.0; s_bS = 0.0; s_bK = 0.0; s_bF = 0.0;
            }
        }
        // Each Vulkan call of the record timed alone (one nowMs per call, ~free): the [rtcopy] spike line
        // names the call that blocked.
        // The buffer this frame submits: the slot's pre-recorded copy, re-recorded only when what it
        // names changed (a resize, a re-init's new images), or g_cmd recorded now (MGE_COPY_PRERECORD=0).
        // A pre-recorded buffer is idle here: waitCopyRetired above waited for the LAST submitted copy,
        // so every earlier one, including this slot's, has executed.
        const CopyKey key = { g_importImg[slot], g_dstImg[0], g_dstLayout[0], g_rw, g_rh };
        const bool reuse = g_copyPrerecord && g_copyKey[slot] == key;
        VkCommandBuffer cmd = g_copyPrerecord ? g_copyCmd[slot] : g_cmd;
        const double lfK0 = nowMs();
        double lfK1 = lfK0, lfK2 = lfK0, lfK3 = lfK0, lfK4 = lfK0;
        if (!reuse) {
            vk.ResetCommandBuffer(cmd, 0);
            lfK1 = nowMs();
            VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = g_copyPrerecord ? 0 : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk.BeginCommandBuffer(cmd, &bi);
            lfK2 = nowMs();

            const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

            // dst: DXVK resting layout -> TRANSFER_DST
            VkImageMemoryBarrier toDst = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            toDst.srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            toDst.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
            toDst.oldLayout           = g_dstLayout[0];
            toDst.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.image               = g_dstImg[0];
            toDst.subresourceRange    = range;
            vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0, 0, nullptr, 0, nullptr, 1, &toDst);

            VkImageCopy region = {};
            region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            // Copy only the current render sub-rect (top-left g_rw x g_rh of the g_w x g_h allocation);
            // the composite samples exactly this region. Outside it the host RT is the (transparent)
            // clear and is never sampled.
            region.extent         = { g_rw, g_rh, 1 };
            vk.CmdCopyImage(cmd, g_importImg[slot], VK_IMAGE_LAYOUT_GENERAL,
                            g_dstImg[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            // dst: TRANSFER_DST -> DXVK resting layout (so DXVK's tracking stays valid)
            VkImageMemoryBarrier toRest = toDst;
            toRest.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toRest.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            toRest.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toRest.newLayout     = g_dstLayout[0];
            vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  0, 0, nullptr, 0, nullptr, 1, &toRest);
            lfK3 = nowMs();

            vk.EndCommandBuffer(cmd);
            lfK4 = nowMs();
            if (g_copyPrerecord) { g_copyKey[slot] = key; }
        }

        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd;

        // Tier 1: order this copy behind the host's draw with a GPU-side wait on the imported
        // timeline semaphore. TOP_OF_PIPE is the correct stage mask for a timeline wait that must
        // gate everything in the command buffer, including the first layout transition — the copy
        // has no earlier work to overlap with, so nothing is lost by blocking the whole submit.
        const uint64_t waitValue = hostFenceValue;
        VkTimelineSemaphoreSubmitInfo tsi = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
        const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        if (g_frameSemOk && waitValue != 0) {
            tsi.waitSemaphoreValueCount = 1;
            tsi.pWaitSemaphoreValues    = &waitValue;
            si.pNext                = &tsi;
            si.waitSemaphoreCount   = 1;
            si.pWaitSemaphores      = &g_frameSem;
            si.pWaitDstStageMask    = &waitStage;
        }
        // Async completion: signal the copy's own timeline instead of the fence (see g_copySem).
        const uint64_t copyValue = g_copySeq + 1;
        if (g_copySemOk) {
            tsi.signalSemaphoreValueCount = 1;
            tsi.pSignalSemaphoreValues    = &copyValue;
            si.pNext                = &tsi;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores    = &g_copySem;
        }

        // Tier 1 EVENT handoff: no semaphore to put on the submit, so hold the submit itself until
        // the host's frame event says its fence reached this frame's value. Placed after recording
        // so the record overlaps the host's GPU tail. The event is manual-reset and only the host
        // resets it — slot `slot`'s event only when it arms the NEXT frame in this slot (N+2), which
        // cannot happen until we have copied this one and kicked N+2 off — so a set event here
        // always vouches for THIS frame. A timeout copies anyway: a torn frame beats a hung game;
        // it is logged.
        const double tcEv0 = nowMs();
        if (g_frameEventOk && waitValue != 0) {
            MGE_ZoneScopedN("RTcopy: frame event wait");
            const DWORD w = WaitForSingleObject(g_frameEvent[slot], 2000);
            if (w != WAIT_OBJECT_0) {
                static unsigned s_evTimeouts = 0;
                if (s_evTimeouts++ < 8) {
                    LOG::logline("!! [seam][tier1] frame event wait for fence %llu timed out (wait=0x%lX) — copying anyway",
                                 (unsigned long long)waitValue, (unsigned long)w);
                }
            }
        }
        const double tcRecord = nowMs();
        g_lastEventWaitMs = tcRecord - tcEv0;
        double tcLocked = tcRecord, tcSubmit = tcRecord;
        // [experimental, uncommitted] Hold DXVK's submission-queue lock ONLY for the submit —
        // NOT across the fence wait. The fence is ours; waiting on it touches no DXVK queue state.
        // Hygiene win (the old code blocked DXVK's submit thread for our whole GPU copy wait) but
        // did NOT move the lock= spike ([rtcopy] still lock-dominated post-change), so it stays
        // out of the commit pending a real-play A/B.
        g_vki->LockSubmissionQueue();
        tcLocked = nowMs();                       // time spent waiting on DXVK's submit lock
        VkResult r = vk.QueueSubmit(g_queue, 1, &si, g_copySemOk ? VK_NULL_HANDLE : g_fence);
        g_vki->ReleaseSubmissionQueue();
        tcSubmit = nowMs();
        if (r == VK_SUCCESS && g_copySemOk) {
            g_copySeq = copyValue;
            {
                std::lock_guard<std::mutex> lk(g_copyRecMx);
                g_copyRec[1] = g_copyRec[0];
                g_copyRec[0] = { hostFenceValue, copyValue };
            }
            g_copySubmitted.store(copyValue);
        } else if (r == VK_SUCCESS) {
            MGE_ZoneScopedN("RTcopy: fence wait");   // unlocked — our copy's GPU completion only
            vk.WaitForFences(g_dev, 1, &g_fence, VK_TRUE, UINT64_MAX);
            vk.ResetFences(g_dev, 1, &g_fence);
        }
        // The submit above waits on the host's timeline semaphore, so the fence clearing is the
        // first moment the client KNOWS the host GPU finished this frame. Pair for the 1.0 set at
        // kickoff. Set unconditionally (even on a failed submit) so a bad frame cannot leave the
        // step latched high and paint every later frame as GPU-inflight.
        MGE_TracyPlot("Forge host GPU inflight", 0.0);
        const double tcEnd = nowMs();

        const double total = tcEnd - tc0;
        MGE_TracyPlot("Forge RTcopy flush ms", tcFlush - tc0);
        MGE_TracyPlot("Forge RTcopy wait ms",  tcEnd - tcSubmit);
        MGE_TracyPlot("Forge RTcopy event wait ms", tcRecord - tcEv0);
        if (FrameTrace::enabled()) {
            const std::int64_t fv = (std::int64_t)waitValue;
            g_traceCopyFence = fv;
            FrameTrace::span("client main", "RT flush",      tc0,      tcFlush,  fv);
            FrameTrace::span("client main", "RT record",     tcFlush,  tcEv0,    fv);
            FrameTrace::span("client main", "event wait",    tcEv0,    tcRecord, fv);
            FrameTrace::span("client main", "RT submit",     tcRecord, tcSubmit, fv);
            FrameTrace::span("client main", "RT copy GPU",   tcSubmit, tcEnd,    fv);
        }
        // Only rare spikes log. The trigger deliberately EXCLUDES the fence-wait phase: since Tier 1
        // that phase also contains the semaphore wait for the host's draw, which is multi-ms by
        // design on every frame — testing `total` here made this fire once per frame (1848 lines in
        // one session), and a LOG::logline on the per-frame path is the exact shape that collapsed
        // the multimap night scene. What is still worth a line is a stall in the parts that are
        // supposed to be ~0: the DXVK flush, the submit lock, the record, the submit. The waiting
        // itself stays visible in the Tracy plot below and in the [hb] copy= average.
        // The frame-event wait (Wine path) is a host-GPU wait by design too, so it is excluded the
        // same way and reported as its own column.
        const double evWait = tcRecord - tcEv0;
        const double nonWait = total - (tcEnd - tcSubmit) - evWait;
        // BREAKING THE 24 FPS LOOP (see g_unpinRun): count copies that sat in a pinned present.
        if (g_unpinEnabled < 0) {
            char v[8] = {};
            g_unpinEnabled = (GetEnvironmentVariableA("MGE_NO_UNPIN", v, sizeof v) > 0 && v[0] == '1') ? 0 : 1;
        }
        if (g_unpinEnabled && !g_menuCopyNoWait) {
            if (tcLocked - tcRecord > kUnpinLockMs) {
                if (++g_unpinRun >= kUnpinRun && tcEnd - g_unpinLastMs > kUnpinCooldown) {
                    g_unpinRun = 0; g_unpinSkipLeft = kUnpinSkip; g_unpinLastMs = tcEnd; ++g_unpinFired;
                    if (g_unpinFired <= 64) {
                        LOG::logline("!! [unpin] %u copies in a row waited > %.0f ms on DXVK's present (last %.1f ms): "
                                     "dropping the next %u copies so MW presents freely (#%u)",
                                     kUnpinRun, kUnpinLockMs, tcLocked - tcRecord, kUnpinSkip, g_unpinFired);
                    }
                }
            } else {
                g_unpinRun = 0;
            }
        }
        s_lfPrevCopy = nonWait; s_lfPrevSem = lfW0 - tcFlush; s_lfPrevCmds = tcEv0 - lfK0;
        if (nonWait > 3.0) {
            LOG::logline(">> [rtcopy] spike nonWait=%.2fms total=%.2f | flush=%.2f record=%.2f"
                         " (sem=%.2f retire=%.2f probe=%.2f reset=%.2f begin=%.2f cmds=%.2f end=%.2f si=%.2f)"
                         " evwait=%.2f lock=%.2f submit=%.2f wait=%.2f",
                         nonWait, total, tcFlush - tc0, tcEv0 - tcFlush,
                         lfW0 - tcFlush, lfW1 - lfW0, lfK0 - lfW1, lfK1 - lfK0, lfK2 - lfK1, lfK3 - lfK2,
                         lfK4 - lfK3, tcEv0 - lfK4,
                         evWait, tcLocked - tcRecord, tcSubmit - tcLocked, tcEnd - tcSubmit);
        }
        return r == VK_SUCCESS;
    }

    // Allocate the persistent shared vecs: geometry upload (8 chunks) + per-frame draw
    // list (4 chunks). Both chunk-element typed to dodge the Vec uint32 reservation trap.
    void initSceneVecs() {
        auto gv = g_client->allocVecBlocking<IPC::GeomChunk>(
            IPC::kGeomChunks, IPC::kGeomChunks, IPC::kGeomChunks);
        if (!gv) {
            LOG::logline("!! [seam] geometry upload vec alloc failed — capture disabled");
            return;
        }
        g_geomVec.emplace(std::move(*gv));

        auto dv = g_client->allocVecBlocking<IPC::GeomChunk>(kDrawChunks, kDrawChunks, kDrawChunks);
        if (!dv) {
            LOG::logline("!! [seam] draw-list vec alloc failed — scene path disabled (triangle only)");
        } else {
            g_drawVec.emplace(std::move(*dv));
        }

        // Skinned draw list rides its own 4-chunk vec. The blob is [SkinnedDrawWire]
        // [palette]* — bounded at the host's 256-part cap (256 * (12 + 32*64) ≈ 527KB),
        // well under 4MB.
        auto sv = g_client->allocVecBlocking<IPC::GeomChunk>(kDrawChunks, kDrawChunks, kDrawChunks);
        if (!sv) {
            LOG::logline("!! [seam] skinned draw-list vec alloc failed — skinned path disabled");
        } else {
            g_skinnedVec.emplace(std::move(*sv));
        }

        // Multi-map draw list (Tier 4) rides its own 1-chunk vec. MultiMapDrawWire[] bounded at
        // the host's 256-part cap (256 * 132B ≈ 34KB), well under 1MB.
        auto mm = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!mm) {
            LOG::logline("!! [seam] multi-map draw-list vec alloc failed — multi-map path disabled");
        } else {
            g_multiMapVec.emplace(std::move(*mm));
        }

        // Point-light list (Tier 3a) rides its own 1-chunk vec — kMaxPointLights * 56B ≈ 7KB (48B wire + the G3 gobo side entry),
        // far under 1MB. PointLightWire[] world-space, rebuilt each frame from the SceneGraph snapshot.
        auto lv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!lv) {
            LOG::logline("!! [seam] light vec alloc failed — point lights disabled");
        } else {
            g_lightVec.emplace(std::move(*lv));
        }

        // Sky draw list (SK1) rides its own 1-chunk vec — kMaxSkyDraws * 88B ≈ 5.6KB, far under 1MB.
        // SkyDrawWire[] alpha-blended sky shapes, rebuilt each frame from the cache's isSky entries.
        auto kv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!kv) {
            LOG::logline("!! [seam] sky draw-list vec alloc failed — Forge sky (SK1) disabled");
        } else {
            g_skyVec.emplace(std::move(*kv));
        }

        // Sorted-alpha draw list (AT1) rides its own 1-chunk vec — kMaxAlphaDraws * 128B = 128KB,
        // well under 1MB. AlphaDrawWire[] back-to-front sorted, rebuilt each frame from the
        // blendEnable cache entries the opaque lists skip.
        auto av = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!av) {
            LOG::logline("!! [seam] alpha draw-list vec alloc failed — Forge alpha (AT1) disabled");
        } else {
            g_alphaVec.emplace(std::move(*av));
        }

        // FP draw lists (FP1a) ride two 1-chunk vecs — the arm scene is ~10-30 parts:
        // rigid DrawItemWire[] a few KB; skinned [SkinnedDrawWire][palette]* bounded far
        // under the main skinned list (same wire formats, drawn by the host FP pass).
        auto fdv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!fdv) {
            LOG::logline("!! [seam] FP draw-list vec alloc failed — Forge FP pass (FP1a) disabled");
        } else {
            g_fpDrawVec.emplace(std::move(*fdv));
        }
        auto fsv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!fsv) {
            LOG::logline("!! [seam] FP skinned draw-list vec alloc failed — Forge FP pass (FP1a) disabled");
        } else {
            g_fpSkinnedVec.emplace(std::move(*fsv));
        }
        // FP1c: blended FP parts (torch flame, enchant glow) ride their own tiny
        // AlphaDrawWire[] vec — a handful of shapes, same wire format as the world list.
        auto fav = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!fav) {
            LOG::logline("!! [seam] FP alpha draw-list vec alloc failed — FP alpha (FP1c) disabled");
        } else {
            g_fpAlphaVec.emplace(std::move(*fav));
        }
        // FP1e: multi-map FP parts (a glass weapon's glow map, an enchanted gauntlet's detail map)
        // ride their own tiny MultiMapDrawWire[] vec — the same wire format as the world multi-map
        // list, drawn by the host FP pass with its own GEQUAL+write PSO pair.
        auto fmv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!fmv) {
            LOG::logline("!! [seam] FP multi-map draw-list vec alloc failed — FP multi-map (FP1e) disabled");
        } else {
            g_fpMultiMapVec.emplace(std::move(*fmv));
        }
        // Probe-GI near emitters: two 1-chunk vecs, capped at kMaxPgiEmit items each (well under
        // one chunk in either wire format). Drawn only into probe-GI captures.
        auto pev = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        auto pmv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!pev || !pmv) {
            LOG::logline("!! [seam] probe-GI emitter vec alloc failed — near emitters stay out of the probes");
        } else {
            g_pgiEmitVec.emplace(std::move(*pev));
            g_pgiEmitMMVec.emplace(std::move(*pmv));
        }

        // AT3 captured-alpha geometry vec: one 1-chunk (1MB) vec carrying [captured verts][captured
        // indices] — 20000 verts (720KB) + 60000 uint16 (120KB) = 840KB fits one chunk (see
        // kMaxCapturedAlpha* in geomwire.h). A 1-chunk vec sidesteps the IPC uint32-reservation hazard.
        auto cv = g_client->allocVecBlocking<IPC::GeomChunk>(1, 1, 1);
        if (!cv) {
            LOG::logline("!! [seam] captured-alpha vec alloc failed — Forge captured alpha (AT3) disabled");
        } else {
            g_capturedVec.emplace(std::move(*cv));
        }

        // Host-drawn UI (P1): kUiChunks chunks, [UiVertexWire][uint16] (geomwire.h kMaxUi*).
        auto uv = g_client->allocVecBlocking<IPC::GeomChunk>(IPC::kUiChunks, IPC::kUiChunks, IPC::kUiChunks);
        if (!uv) {
            LOG::logline("!! [seam] host UI vec alloc failed — host-drawn UI disabled");
        } else {
            g_uiVec.emplace(std::move(*uv));
        }

        // Texture upload vec: kTexChunks (32MB window) — larger than geometry because a single DDS
        // must fit one window (oversize textures are dropped to white in resolveTextureSlot).
        auto tv = g_client->allocVecBlocking<IPC::GeomChunk>(
            IPC::kTexChunks, IPC::kTexChunks, IPC::kTexChunks);
        if (!tv) {
            LOG::logline("!! [seam] texture upload vec alloc failed — textures disabled (white)");
        } else {
            g_texVec.emplace(std::move(*tv));
        }
        LOG::logline(">> [seam] scene vecs ready (geom %u, draw %u, skinned %u, multimap 1, light 1, sky 1, alpha 1, tex %u chunks)",
                     IPC::kGeomChunks, kDrawChunks, kDrawChunks, IPC::kTexChunks);

        // First-sight streaming budget (g_texStreamQueue), read before the first texture resolves.
        {
            char e[32] = {};
            if (GetEnvironmentVariableA("MGE_TEX_STREAM_MB", e, sizeof(e)) > 0) {
                g_texStreamBudgetMB = (std::uint32_t)std::strtoul(e, nullptr, 10);
            }
            LOG::logline(">> [tex-stream] first-sight streaming %s (%u MB of full files per frame, DL LOD"
                         " copies as placeholders; MGE_TEX_STREAM_MB overrides, 0 = off)",
                         g_texStreamBudgetMB ? "ON" : "OFF", g_texStreamBudgetMB);
            if (GetEnvironmentVariableA("MGE_TEX_PREFETCH_MB", e, sizeof(e)) > 0) {
                g_gridPrefetchMB = (std::uint32_t)std::strtoul(e, nullptr, 10);
            }
            LOG::logline(">> [tex-prefetch] active-grid texture prefetch %s (%u MB per frame;"
                         " MGE_TEX_PREFETCH_MB overrides, 0 = off)",
                         g_gridPrefetchMB ? "ON" : "OFF", g_gridPrefetchMB);
            if (GetEnvironmentVariableA("MGE_TEX_STREAM_ASYNC", e, sizeof(e)) > 0) {
                g_texStreamAsync = std::strtoul(e, nullptr, 10) != 0;
            }
        }
        // The async stream lane's own window (see g_texStreamFlight). Only when the lane is on: it is
        // 32 MB of address space in a 32-bit process.
        if (g_texStreamAsync && g_texStreamBudgetMB != 0) {
            auto stv = g_client->allocVecBlocking<IPC::GeomChunk>(
                IPC::kTexChunks, IPC::kTexChunks, IPC::kTexChunks);
            if (!stv) {
                LOG::logline("!! [tex-stream] stream vec alloc failed — full files ride the sync flush");
            } else {
                g_texStreamVec.emplace(std::move(*stv));
            }
        }
        LOG::logline(">> [tex-stream] async lane %s (MGE_TEX_STREAM_ASYNC=0 = full files in the sync flush)",
                     g_texStreamVec ? "ON" : "OFF");
        // The texture I/O thread (see TexIo). It reads ahead for the stream lane and the prefetch, so
        // with neither on it has nothing to do.
        {
            bool ioOn = true;
            char e[16] = {};
            if (GetEnvironmentVariableA("MGE_TEX_IO_THREAD", e, sizeof(e)) > 0) {
                ioOn = std::strtoul(e, nullptr, 10) != 0;
            }
            if (ioOn && (g_texStreamBudgetMB != 0 || g_gridPrefetchMB != 0)) {
                g_texIo.start();
            }
            LOG::logline(">> [tex-io] texture I/O thread %s (MGE_TEX_IO_THREAD=0 = reads inline in the build)",
                         g_texIo.on() ? "ON" : "OFF");
        }
    }

    // Normalize an NI SourceTexture::fileName to the bare name BSA::loadFileBytes expects
    // (it re-adds "textures\"). Lower-cased (BSA hashing + case-insensitive loose lookup),
    // backslash-separated, with any leading "data files\" then "textures\" stripped.
    static std::string normalizeTextureName(const char* fileName) {
        if (!fileName) {
            return std::string();
        }
        std::string s(fileName);
        for (auto& c : s) {
            c = (char)std::tolower((unsigned char)c);
            if (c == '/') { c = '\\'; }
        }
        if (s.size() >= 11 && s.compare(0, 11, "data files\\") == 0) { s.erase(0, 11); }
        if (s.size() >= 9  && s.compare(0, 9,  "textures\\")  == 0) { s.erase(0, 9); }
        return s;
    }

    // No draw list still in flight can name slot s: its last reference is at least IPC::kTexColdFrames
    // old. Read BEFORE the caller stamps the slot for its new use. Callers hold g_texResidencyMx.
    // Released slots rest at g_slotLastUsed 0, so they are cold once the session is 8 frames old.
    inline bool slotIsCold(std::uint32_t s) {
        return s != 0 && s < g_slotLastUsed.size() && g_frame - g_slotLastUsed[s] >= IPC::kTexColdFrames;
    }
    inline std::uint32_t coldBit(std::uint32_t s) { return slotIsCold(s) ? IPC::kTexUploadCold : 0u; }

    // Stage one [TexUploadWire][dds] entry for the next flush. Callers hold g_texResidencyMx.
    // Returns false if the allocation failed — a texture we cannot stage must go WHITE, never take
    // the process down. The produce worker runs this with no handler above it (std::thread ->
    // ProduceWorker::run -> kickoffBody), so an escaping bad_alloc is a fail-fast, not an error.
    // Degrade, never dereference — the same rule the host-side index bounds follow.
    bool stageTexUpload(const IPC::TexUploadWire& hdr, const void* data, unsigned size) {
        try {
            std::vector<std::uint8_t> entry(sizeof(hdr) + size);
            std::memcpy(entry.data(), &hdr, sizeof(hdr));
            if (size) { std::memcpy(entry.data() + sizeof(hdr), data, size); }   // 0: a release
            g_texPendingBytes += entry.size();
            g_texPendingEntries.push_back(std::move(entry));
            ++g_texPendingCount;
            // The stream lane may not take this slot until the flush carrying this record has
            // shipped (see g_slotStagedBatch). The NEXT flush to start carries it.
            const std::uint32_t s = hdr.slot & ~(IPC::kTexUploadData | IPC::kTexUploadRelease | IPC::kTexUploadCold);
            if (!IPC::isFlipSlot(hdr.slot) && s < g_slotStagedBatch.size()) {
                g_slotStagedBatch[s] = g_texSwapSerial + 1;
            }
            return true;
        } catch (const std::bad_alloc&) {
            static std::uint32_t s_staged = 0;
            if (s_staged++ < 8) {
                LOG::logline("!! [tex] out of memory staging %u bytes (%zu MB already staged, %u "
                             "entries) — texture goes white",
                             size, g_texPendingBytes >> 20, g_texPendingCount);
            }
            return false;
        }
    }

    // Map a texture name to its bindless slot, loading + queueing its DDS on first sight.
    // Misses / oversize / residency-full → slot 0 (host default white), cached so we don't retry.
    std::uint32_t resolveTextureSlot(const char* textureName) {
        return resolveTextureSlotEx(textureName, false, false);
    }

    // dataTexture: ship it with IPC::kTexUploadData, so the host keeps its stored UNORM format
    //   instead of the scene's sRGB view (a _paramh's RGB is metal/rough/IOR, not colour).
    // quietMiss: a miss is the EXPECTED answer (probing for a companion file most textures do not
    //   have), so it must not spend the 20-line "not found (white)" budget — which exists to
    //   surface textures that SHOULD resolve — on files that were never there.
    // The second half of a first sight, split out of resolveTextureSlotEx so a texture whose bytes do
    // not come from a file (host-drawn UI: DDS built from a locked surface) takes the SAME slot
    // assignment, LRU recycle, cold bit and staging. Takes ownership of r.data (std::malloc'd).
    std::uint32_t stageFirstSight(const std::string& name, const FirstSightBytes& r, bool dataTexture,
                                  bool quietMiss) {
        const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;   // client range [1, cap)
        auto lookup = [&](std::uint32_t* out) {
            if (g_slotName.size() != IPC::kMaxTextures) {
                g_slotName.assign(IPC::kMaxTextures, std::string());
                g_slotLastUsed.assign(IPC::kMaxTextures, 0u);
                g_slotBytes.assign(IPC::kMaxTextures, 0u);
                g_slotStagedBatch.assign(IPC::kMaxTextures, 0u);
            }
            auto it = g_texSlot.find(name);
            if (it == g_texSlot.end()) { return false; }
            // A flip-book frame resolves to an ENCODED array slot, not an index into the LRU range —
            // subscripting g_slotLastUsed with it would run ~0x8000 past the end. Array-backed
            // textures are resident for the session and never recycled, so they have no LRU age.
            if (it->second != 0 && !IPC::isFlipSlot(it->second)) {
                g_slotLastUsed[it->second] = g_frame;   // refresh LRU age
            }
            *out = it->second;   // already resolved (slot, encoded flip slot, or cached-miss 0)
            return true;
        };
        void* data = r.data;
        unsigned size = r.size;
        const bool deferred = r.deferred;

        MGE_ZoneScopedN("tex:firstSight stage");   // lock wait + slot assign + staging copy
        std::lock_guard<std::mutex> lk(g_texResidencyMx);
        {
            std::uint32_t known = 0;
            if (lookup(&known)) {
                if (data) { std::free(data); }
                return known;
            }
        }
        if (!r.found) {
            static int misses = 0;
            if (!quietMiss && misses < 20) { LOG::logline("!! [tex] not found: %s (white)", name.c_str()); ++misses; }
            g_texSlot.emplace(name, 0);
            return 0;
        }

        const std::size_t windowBytes = (std::size_t)IPC::kTexWindowBytes;
        if (sizeof(IPC::TexUploadWire) + size > windowBytes) {
            LOG::logline("!! [tex] %s too large (%u bytes) for %zu window — white", name.c_str(), size, windowBytes);
            std::free(data);
            g_texSlot.emplace(name, 0);
            return 0;
        }

        // NO STAGING BUDGET HERE. There was one (defer past 96 MB, re-resolve next frame) and it was
        // the wrong mechanism twice over. Practically: a deferral returns 0, which is
        // indistinguishable from "white" to every caller that memoises, and it cost 130 permanently
        // white textures on the Seyda Neen load — measured 0 before the change. Threading a
        // `deferred` flag out to the three SlotInfo memos recovered 107 of them and left 23 still
        // stuck, i.e. the mechanism kept finding new ways to be mistaken for a miss.
        //
        // Structurally: the client is a D3D8 PROXY and controls what Morrowind loads. A 21 MB blob
        // should never reach this path — the size is capped at the source by shipping a mip slice,
        // not by rationing the staging buffer downstream of a decision already made wrong. Bounding
        // the SUM was the right instinct about a contiguous vector (the deque above is that fix);
        // bounding it by REFUSING WORK was not. See tasks/forge-pbr-materials.md for the slice plan.
        // Assign a slot: reuse one eviction released, else grow while the range has room, else
        // recycle the least-recently-used slot.
        std::uint32_t slot;
        if (!g_texFreeSlots.empty()) {
            slot = g_texFreeSlots.back();
            g_texFreeSlots.pop_back();
        } else if (g_nextTexSlot < cap) {
            slot = g_nextTexSlot++;
        } else {
            std::uint32_t lru = 1, best = 0xFFFFFFFFu;
            for (std::uint32_t s = 1; s < cap; ++s) {
                if (g_slotLastUsed[s] < best) { best = g_slotLastUsed[s]; lru = s; }
            }
            ++g_texRecycles;
            if (best == g_frame) {
                // Working set > capacity THIS frame: unavoidable thrash, textures go white. Rate
                // limited rather than once-per-session, so a scene that starts thrashing an hour
                // in still says so — but carrying the running count, so the log can't flood.
                ++g_texThrashes;
                static std::uint32_t lastWarnFrame = 0;
                if (g_frame - lastWarnFrame >= 600) {
                    lastWarnFrame = g_frame;
                    LOG::logline("!! [tex] working set exceeds %u client slots — thrashing (white)"
                                 " [%llu thrashes / %llu recycles this session]",
                                 cap, (unsigned long long)g_texThrashes,
                                 (unsigned long long)g_texRecycles);
                }
            }
            g_texSlot.erase(g_slotName[lru]);   // evict the recycled name
            slot = lru;
            // The recycled slot now means a different texture: every SlotInfo-cached
            // slot value is suspect. Epoch bump forces per-key re-resolve (one-off).
            ++g_texEpoch;
        }
        // Cold (no in-flight frame names it) is decided from the slot's PREVIOUS use: fresh and
        // released slots are, a just-recycled LRU slot may not be — then the host waits, as before.
        const std::uint32_t cold = coldBit(slot);
        g_texSlot[name] = slot;
        g_slotName[slot] = name;
        if (!g_evictedAt.empty()) {
            auto ev = g_evictedAt.find(name);
            if (ev != g_evictedAt.end()) {
                if (nowMs() - ev->second.ms < kResightWindowMs) { ++g_resightCount; g_resightBytes += ev->second.bytes; }
                g_evictedAt.erase(ev);
            }
        }
        g_slotLastUsed[slot] = g_frame;
        g_slotBytes[slot] = size;
        if (!deferred) { noteFullDims(name, data, size); }
        noteSlotW(slot, data, size);   // the placeholder's width when deferred
        const bool havePlaceholder = (data != nullptr);
        bool staged;
        if (deferred && !havePlaceholder) {
            // Nothing to show until the file lands (a param map whose bake predates the companion
            // copies). Reset the slot anyway: an LRU-recycled slot still holds its previous occupant
            // on the host, and a stale param map would shade this draw with someone else's material.
            // White + not-data is exactly "no param map" to the shader.
            const IPC::TexUploadWire rel{ slot | IPC::kTexUploadRelease | cold, 0u, 0u };
            staged = stageTexUpload(rel, nullptr, 0u);
        } else {
            IPC::TexUploadWire hdr{ slot | (dataTexture ? IPC::kTexUploadData : 0u) | cold, size, 0u };
            staged = stageTexUpload(hdr, data, size);
        }
        std::free(data);
        if (staged && deferred) {
            g_texStreamQueue.push_back(TexStreamJob{ slot, name, dataTexture });
            if (havePlaceholder) { ++g_texPlaceholders; } else { ++g_texDeferredData; }
        }
        if (!staged) {
            // Out of memory, not a bad file. Hand the slot straight back (free list, empty name)
            // and cache the miss so a scene full of textures we cannot stage doesn't re-read every
            // one of them from the BSA every frame.
            g_slotName[slot].clear();
            g_slotLastUsed[slot] = 0;
            g_slotBytes[slot] = 0;
            g_texFreeSlots.push_back(slot);
            g_texSlot[name] = 0;
            g_texRetryMiss.insert(name);
            return 0;
        }
        return slot;
    }

    std::uint32_t resolveTextureSlotEx(const char* textureName, bool dataTexture, bool quietMiss,
                                       TexIoRead* supplied) {
        if (!textureName || !*textureName || !g_texVec) {
            return 0;
        }
        std::string name = normalizeTextureName(textureName);
        if (name.empty()) {
            return 0;
        }
        // Serialise the whole residency mutation against the other thread (see g_texResidencyMx).
        // ⚠ NOT ACROSS THE DISK READ (P1, tasks/forge-crossing-frame.md). It used to be: the build's
        // first sights and the prefetch drain held the lock through every read, so main's
        // captureAlphaDraw waited on the worker's disk I/O. BSA reads are positional now and need no
        // lock, so the lookup takes the lock, the read runs without it, and the assignment takes it
        // again and RE-CHECKS: the other thread may have resolved the same name meanwhile, and then
        // its slot wins and these bytes are dropped.
        auto lookup = [&](std::uint32_t* out) {
            if (g_slotName.size() != IPC::kMaxTextures) {
                g_slotName.assign(IPC::kMaxTextures, std::string());
                g_slotLastUsed.assign(IPC::kMaxTextures, 0u);
                g_slotBytes.assign(IPC::kMaxTextures, 0u);
                g_slotStagedBatch.assign(IPC::kMaxTextures, 0u);
            }
            auto it = g_texSlot.find(name);
            if (it == g_texSlot.end()) { return false; }
            // A flip-book frame resolves to an ENCODED array slot, not an index into the LRU range —
            // subscripting g_slotLastUsed with it would run ~0x8000 past the end. Array-backed
            // textures are resident for the session and never recycled, so they have no LRU age.
            if (it->second != 0 && !IPC::isFlipSlot(it->second)) {
                g_slotLastUsed[it->second] = g_frame;   // refresh LRU age
            }
            *out = it->second;   // already resolved (slot, encoded flip slot, or cached-miss 0)
            return true;
        };
        // First-sight streaming (see g_texStreamQueue): a texture the DL bake has a LOD copy of goes
        // in as that copy now and streams its full file later; a _paramh that exists is deferred with
        // nothing to show. Both skip the full read here, which is the whole point. A load's first
        // build (g_texSyncFrame) reads full files.
        bool deferAllowed;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            std::uint32_t known = 0;
            if (lookup(&known)) { return known; }
            deferAllowed = g_texStreamBudgetMB != 0 && !texSyncWindow();
        }
        FirstSightBytes r;
        if (supplied && supplied->done.load(std::memory_order_acquire) && supplied->deferAllowed == deferAllowed
            && supplied->dataTexture == dataTexture && supplied->name == name) {
            r = takeBytes(*supplied);
        } else {
            MGE_ZoneScopedN("tex:firstSight read");
            r = readFirstSight(name, dataTexture, deferAllowed);
        }

        return stageFirstSight(name, r, dataTexture, quietMiss);
    }

    // Minimal DDS header identity for bucketing: (pixel-format, width, height). We never decode —
    // the host does that — so this only has to be a faithful EQUALITY key, and the raw format words
    // are exactly that. Returns 0 for anything that isn't a DDS we can key on.
    static std::uint64_t ddsBucketKey(const void* data, unsigned size,
                                      std::uint32_t* outW, std::uint32_t* outH) {
        if (!data || size < 128) { return 0; }
        const auto* d = static_cast<const std::uint8_t*>(data);
        auto rd = [&](unsigned off) {
            std::uint32_t v; std::memcpy(&v, d + off, 4); return v;
        };
        if (rd(0) != 0x20534444u) { return 0; }               // 'DDS '
        const std::uint32_t h = rd(12), w = rd(16);
        const std::uint32_t pfFlags = rd(80), fourCC = rd(84), rgbBits = rd(88);
        if (w == 0 || h == 0) { return 0; }
        // FourCC when compressed, else bit depth — enough to separate DXT1/3/5 from 32-bit BGRA,
        // which is all the host's own bucketing distinguishes.
        const std::uint32_t fmt = (pfFlags & 0x4u) ? fourCC : (0x80000000u | rgbBits);
        if (outW) { *outW = w; }
        if (outH) { *outH = h; }
        return ((std::uint64_t)fmt << 32) ^ ((std::uint64_t)w << 16) ^ (std::uint64_t)h;
    }

    // Register a NiFlipController's whole frame list as a run of layers in a gFlipArrays bucket,
    // and point every frame's NAME at its encoded array slot. That last part is what makes this
    // invisible to the rest of the client: every consumer already resolves a texture by name
    // (buildGeometryDrawLists via the entry's textureName, captureAlphaDraw via the reverse map),
    // so once g_texSlot holds encoded slots, both paths ship the right slice with no other change.
    //
    // Refuses — leaving the book on the per-slot path, which still works — when the frames are not
    // uniform, when no bucket can hold them, or when a frame won't load. Called once per distinct
    // book (keyed by its first frame), so N casts of the same spell share one array.
    bool registerFlipBookImpl(const char* const* names, std::uint32_t count) {
        if (!names || count == 0 || count > IPC::kMaxFlipLayers || !g_texVec) { return false; }

        std::vector<std::string> norm;
        norm.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            std::string n = normalizeTextureName(names[i]);
            if (n.empty()) { return false; }
            norm.push_back(std::move(n));
        }

        std::lock_guard<std::mutex> lk(g_texResidencyMx);
        if (!g_flipBooksDone.insert(norm[0]).second) { return true; }   // already built (or refused)

        // Pass 1: load every frame and check uniformity BEFORE claiming any layers — a half-built
        // book that then refuses would strand its bucket range and leave the rest per-slot, i.e.
        // the same texture reachable two ways.
        std::vector<void*>         blobs(count, nullptr);
        std::vector<unsigned>      sizes(count, 0u);
        std::uint64_t key = 0;
        std::uint32_t w = 0, h = 0;
        bool ok = true;
        for (std::uint32_t i = 0; i < count && ok; ++i) {
            if (!BSA::loadFileBytes(norm[i].c_str(), &blobs[i], &sizes[i], true)
                || !blobs[i] || sizes[i] == 0) { ok = false; break; }
            std::uint32_t fw = 0, fh = 0;
            const std::uint64_t k = ddsBucketKey(blobs[i], sizes[i], &fw, &fh);
            if (k == 0) { ok = false; break; }
            if (i == 0) { key = k; w = fw; h = fh; }
            else if (k != key) { ok = false; }                  // non-uniform book
            if (sizeof(IPC::TexUploadWire) + sizes[i] > (std::size_t)IPC::kTexWindowBytes) { ok = false; }
        }

        std::uint32_t bucket = IPC::kMaxFlipBuckets, baseLayer = 0;
        if (ok) {
            // Reuse a bucket of the same identity with room, else open a new one. Sizing in blocks
            // is what lets several small books share (a 4-frame flame must not burn a descriptor).
            for (std::uint32_t b = 0; b < IPC::kMaxFlipBuckets && bucket == IPC::kMaxFlipBuckets; ++b) {
                if (g_flipBuckets[b].key == key && g_flipBuckets[b].used + count <= g_flipBuckets[b].declared) {
                    bucket = b;
                }
            }
            if (bucket == IPC::kMaxFlipBuckets) {
                for (std::uint32_t b = 0; b < IPC::kMaxFlipBuckets; ++b) {
                    if (g_flipBuckets[b].key == 0) {
                        std::uint32_t decl = ((count + kFlipLayerBlock - 1) / kFlipLayerBlock) * kFlipLayerBlock;
                        if (decl > IPC::kMaxFlipLayers) { decl = IPC::kMaxFlipLayers; }
                        g_flipBuckets[b].key = key;
                        g_flipBuckets[b].declared = decl;
                        g_flipBuckets[b].used = 0;
                        bucket = b;
                        break;
                    }
                }
            }
            if (bucket == IPC::kMaxFlipBuckets) { ok = false; }   // all 16 buckets spoken for
            else { baseLayer = g_flipBuckets[bucket].used; }
        }

        if (!ok) {
            for (std::uint32_t i = 0; i < count; ++i) { if (blobs[i]) { std::free(blobs[i]); } }
            ++g_flipRefused;
            LOG::logline("!! [flipbook] '%s' (%u frames) refused — non-uniform, unreadable, or no free "
                         "bucket; stays on the per-slot path", norm[0].c_str(), count);
            return false;
        }

        // Pass 2: claim the layers and queue every slice. arraySize is the BUCKET's declared size,
        // not this book's frame count — the host creates one array per bucket and later books fill
        // the remaining layers of the same array.
        const std::uint32_t declared = g_flipBuckets[bucket].declared;
        g_flipBuckets[bucket].used += count;
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint32_t slot = IPC::makeFlipSlot(bucket, baseLayer + i);
            g_texSlot[norm[i]] = slot;
            IPC::TexUploadWire hdr{ slot, sizes[i], declared };
            // A slice that will not stage leaves its layer claimed but never uploaded — the host
            // shows that frame white. The book has already claimed its bucket range by here (pass 2
            // is past the point of refusal), so this is the honest degradation: keep going and say
            // so, rather than strand the whole book or take the process down.
            stageTexUpload(hdr, blobs[i], sizes[i]);
            std::free(blobs[i]);
        }
        ++g_flipBooksBuilt;
        g_flipLayersBuilt += count;
        LOG::logline(">> [flipbook] '%s' %u frames -> bucket %u layers %u..%u (%ux%u, bucket holds %u) "
                     "— %u bindless slots saved",
                     norm[0].c_str(), count, bucket, baseLayer, baseLayer + count - 1,
                     w, h, declared, count > 1 ? count - 1 : 0);
        return true;
    }

    // Put an unflushed remainder back at the FRONT of the pending queue, ahead of anything main
    // staged while the lock was released, and restore its share of the totals. Caller holds
    // g_texResidencyMx. Moves entry by entry — copying would defeat the whole point of chunking.
    void requeueTexEntries(std::deque<std::vector<std::uint8_t>>& entries) {
        while (!entries.empty()) {
            g_texPendingBytes += entries.back().size();
            ++g_texPendingCount;
            g_texPendingEntries.push_front(std::move(entries.back()));   // back-to-front: order kept
            entries.pop_back();
        }
    }

    // Ship queued texture uploads to the host in window-sized batches on whole-entry
    // boundaries (each entry is guaranteed <= window by resolveTextureSlot). Blocking RPCs.
    void flushTextures() {
        // Take ownership of the pending entries under the lock, then batch + RPC on the LOCAL deque
        // UNLOCKED — main's captureAlphaDraw keeps staging into a fresh g_texPendingEntries, and we
        // never hold g_texResidencyMx across a blocking RPC (that would be a new 60s-freeze class).
        std::deque<std::vector<std::uint8_t>> entries;
        std::uint32_t swapSerial = 0;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (!g_texVec || g_texPendingEntries.empty()) {
                return;
            }
            entries.swap(g_texPendingEntries);   // main now stages into an empty deque, race-free
            g_texPendingBytes = 0;               // fresh totals for whatever main stages from here
            g_texPendingCount = 0;
            swapSerial = ++g_texSwapSerial;      // this flush carries every record staged before now
        }
        // A0 sub-buckets (see flushGeometry): assign vs RPC wait, one line per >=1ms flush.
        const double tFlush0 = nowMs();
        double assignMs = 0.0, rpcMs = 0.0;
        const std::size_t windowBytes = (std::size_t)IPC::kTexWindowBytes;
        std::size_t total = 0;
        std::uint32_t entriesFlushed = 0;
        std::vector<const void*>   parts;      // window-sized batch, gathered by POINTER
        std::vector<std::uint32_t> partSizes;  // (assign_gather copies straight into shared memory)
        while (!entries.empty()) {
            // Select whole entries until the window is full. Nothing is copied or consumed here —
            // a host that isn't ready must be able to hand the whole remainder back, this batch
            // included, and the single copy that does happen goes direct to the IPC window.
            std::size_t bytes = 0;
            parts.clear();
            partSizes.clear();
            for (const std::vector<std::uint8_t>& e : entries) {
                if (bytes + e.size() > windowBytes) { break; }
                parts.push_back(e.data());
                partSizes.push_back((std::uint32_t)e.size());
                bytes += e.size();
            }
            const std::uint32_t batchCount = (std::uint32_t)parts.size();
            if (batchCount == 0) { break; }   // safety (each entry <= window by construction)
            total += bytes;
            std::uint32_t uploaded = 0;
            const double tAssign0 = nowMs();
            const bool assigned = g_texVec->assign_gather(parts.data(), partSizes.data(), batchCount);
            assignMs += nowMs() - tAssign0;
            if (assigned) {
                const double tRpc0 = nowMs();
                MGE_ZoneScopedN("Forge texUpload RPC");
                g_client->texUploadBlocking(g_texVec->id(), batchCount, (std::uint32_t)bytes, &uploaded);
                const double one = nowMs() - tRpc0;
                rpcMs += one;
                if (one > 12.0 && batchCount <= 32) {   // a slow one in play: which files (the host's [texcreate] names the slot)
                    std::string list;
                    std::lock_guard<std::mutex> lk(g_texResidencyMx);
                    for (std::uint32_t i = 0; i < batchCount; ++i) {
                        const std::uint32_t slot = reinterpret_cast<const IPC::TexUploadWire*>(entries[i].data())->slot;
                        for (const auto& kv : g_texSlot) {
                            if (kv.second == slot) { list += " " + std::to_string(slot) + "=" + kv.first; break; }
                        }
                    }
                    LOG::logline("-- [texflush] slow %.1f ms:%s", one, list.c_str());
                }
            }
            if (uploaded == 0xFFFFFFFFu) {
                // Host opaque path not built yet (first scene frame) — keep the UNFLUSHED remainder
                // for next frame, IN ORDER, ahead of whatever main staged during the unlocked RPC.
                // Nothing was popped, so `entries` IS the whole remainder, this batch included.
                // Slots are already assigned; draws show white until then.
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                requeueTexEntries(entries);
                return;
            }
            // The host returns how many it actually BUILT. Anything less is a silent drop —
            // unsupported DDS, an out-of-range slot, a flip slice whose bucket refused it — and the
            // only symptom downstream is geometry drawing white with nothing in either log saying
            // why. Cheap to check, and it is the receipt that a flip book's slices really landed.
            if (uploaded != batchCount) {
                static std::uint32_t s_mismatchLogged = 0;
                if (s_mismatchLogged++ < 8) {
                    LOG::logline("!! [texflush] host built %u of %u sent (%u dropped — unsupported "
                                 "format / bad slot / rejected flip slice)",
                                 uploaded, batchCount, batchCount - uploaded);
                }
            }
            entriesFlushed += batchCount;
            entries.erase(entries.begin(), entries.begin() + batchCount);   // consumed
        }
        // Fully consumed the local deque. Do NOT touch g_texPendingEntries/Bytes/Count here — they
        // now hold only what main staged during the unlocked RPC, kept for the next flush.
        {
            // Every record this flush carried is on the host now: the stream lane may use its slots.
            // (The requeue path above returns before this — its records ship with a later flush.)
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (swapSerial > g_texShippedSerial) { g_texShippedSerial = swapSerial; }
        }
        const double flushMs = nowMs() - tFlush0;
        if (flushMs >= 1.0) {
            LOG::logline("-- [texflush] %.2fms tex=%u bytes=%uKB assign=%.2f rpc=%.2f",
                         flushMs, entriesFlushed, (unsigned)(total >> 10), assignMs, rpcMs);
        }
    }

    // Turn this frame's cache evictions into host slot-release records. An object that LEFT the
    // world within a cell (picked up into inventory, despawned, MWSE-disabled) is dropped by the
    // geometry cache's eviction sweep; without a signal the host keeps its last transform as a
    // persistent SHADOW CASTER and its shadow ghosts in place. Emit a header-only GeomPartWire with
    // kGeomFlagRelease for each evicted key that owns a host slot, then prune the slot/upload maps
    // (a re-drop is a new NiTriShape → new key → fresh slot; a recycled key must re-upload, not
    // dedup-skip). Cross-cell removals are handled separately by the cell-epoch eviction (C1).
    // Resolve evicted keys to their (old) host slots and QUEUE them for release. Key->slot MUST be
    // resolved HERE, not at ship time: on a cell purge the caller runs this BEFORE
    // buildGeometryDrawLists re-captures the same recycled addresses into NEW slots, so a late
    // resolve would read the new slot and free the freshly-uploaded object (see the 3257 call site).
    // The queue is drained a bounded number per flush (appendBoundedReleaseRecords) so a mass
    // eviction — orphaned far cells under the walk-free rule, or a whole-cache purgeAll — can't flood
    // the blocking geometry RPC at present time (measured: 517 release parts = 5.5ms, backlog blew
    // the 32MB staging cap → the client freeze). Erasing g_keySlot here is what lets a returning
    // object re-capture into a fresh slot immediately; the old slot's release drains independently
    // and safely (monotonic slots, never reused).
    void drainReleasedSlots() {
        static std::vector<std::uint32_t> evicted;
        MGE::GeometryCache::takeEvictedKeys(evicted);
        for (std::uint32_t key : evicted) {
            auto ks = g_keySlot.find(key);
            if (ks == g_keySlot.end()) {
                continue;   // never had a host slot (culled-only / never shipped)
            }
            g_pendingReleaseSlots.push_back(ks->second.slot);
            dropBlockRef(ks->second.slot);   // the host drops its ref when the record arrives (later)
            g_keySlot.erase(ks);
            g_uploadedRev.erase(key);
        }
    }

    // Append up to `limit` queued slot-releases to g_pendingBlob as header-only sentinels. Called by
    // flushGeometry each present with kMaxReleasesPerFlush: bounding the per-flush count keeps the
    // release contribution to any one blocking RPC small while the backlog drains over subsequent
    // frames. A LOAD ships the whole queue instead (checkCellEpochAndPurge), ahead of the new cell's
    // parts. Queue order is irrelevant (monotonic slots, no reuse), so a plain front-drain is fine.
    void appendBoundedReleaseRecords(std::size_t limit = kMaxReleasesPerFlush) {
        if (g_pendingReleaseSlots.empty()) return;
        const std::size_t n = std::min<std::size_t>(g_pendingReleaseSlots.size(), limit);
        for (std::size_t i = 0; i < n; ++i) {
            IPC::GeomPartWire hdr = {};
            hdr.slot  = g_pendingReleaseSlots[i];
            hdr.flags = IPC::kGeomFlagRelease;   // vertexCount = indexCount = 0 → header-only sentinel
            const std::size_t at = g_pendingBlob.size();
            g_pendingBlob.resize(at + sizeof(hdr));
            memcpy(g_pendingBlob.data() + at, &hdr, sizeof(hdr));
            ++g_pendingParts;
        }
        g_pendingReleaseSlots.erase(g_pendingReleaseSlots.begin(),
                                    g_pendingReleaseSlots.begin() + n);
        // Backlog observability, throttled: watch a mass eviction drain instead of freeze.
        static std::uint32_t s_relLogThrottle = 0;
        if (!g_pendingReleaseSlots.empty() && (++s_relLogThrottle % 30) == 0) {
            LOG::logline("-- [release] draining: shipped %zu this flush, %zu still queued",
                         n, g_pendingReleaseSlots.size());
        }
    }

    // Ship queued full textures (see g_texStreamQueue) into their slots, at most g_texStreamBudgetMB
    // per frame and always at least one, so a single 21 MB 4K map cannot starve behind the budget.
    // Called at the end of the BUILD (worker in the async modes, never the park fire on main), so the
    // disk reads land where the draw-list build already pays for first-sight reads. (This sync path —
    // MGE_TEX_STREAM_ASYNC=0 — still reads under g_texResidencyMx. That is no longer REQUIRED: BSA reads
    // are positional since P1, so concurrent readers do not share a seek position.)
    // Placeholder slots whose name moved off kTexColdFrames ago: no draw list in flight names them
    // now. Release on the host (cold: no wait) and hand them back to the pool. Caller holds
    // g_texResidencyMx.
    void retireStreamedPlaceholders() {
        while (!g_texRetireSlots.empty() && g_frame - g_texRetireSlots.front().frame >= IPC::kTexColdFrames) {
            const std::uint32_t s = g_texRetireSlots.front().slot;
            g_texRetireSlots.pop_front();
            if (!g_slotName[s].empty()) {
                // Reallocated while it waited (only possible if something re-stamped its age and the
                // LRU took it): it belongs to another texture now — releasing it would blank that one.
                continue;
            }
            g_slotLastUsed[s] = 0;
            g_slotBytes[s] = 0;
            const IPC::TexUploadWire rel{ s | IPC::kTexUploadRelease | IPC::kTexUploadCold, 0u, 0u };
            stageTexUpload(rel, nullptr, 0u);   // a failed stage only delays the host's free
            g_texFreeSlots.push_back(s);
        }
    }

    // Every cross-frame copy of a slot lives in a SlotInfo (see g_texFreeSlots). Point the ones naming
    // a moved slot at its replacement directly — no epoch bump, so nothing else re-resolves.
    // g_keySlot is produce-owned, and both callers run in the produce.
    void retargetMovedSlots(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& moved) {
        if (moved.empty()) { return; }
        for (auto& kv : g_keySlot) {
            SlotInfo& si = kv.second;
            for (const auto& mv : moved) {
                if (si.baseSlot  == mv.first) { si.baseSlot  = mv.second; }
                if (si.ovSlot    == mv.first) { si.ovSlot    = mv.second; }
                if (si.paramSlot == mv.first) { si.paramSlot = mv.second; }
            }
        }
    }

    // ─── VRAM TIERS (12-16, tasks/forge-memory-shape.md "CHURN") ─────────────────────────────────────────────────
    // A 14 GB textures folder streamed 21 GB and evicted 30 GB in one session of interior/exterior walking: the
    // pressure rule (2 s unused = gone) evicted what was merely behind the camera, and streaming (16 MB/frame) refilled
    // faster than eviction (256 MB per 30 frames) emptied, so the host sat at 101-103% of budget (paging, 17 fps).
    //   < 0.92            normal: unused 10 s+ and no live part in the active grid names it;
    //   0.92 .. 0.97      PRESSURE: oldest first, unused 10 s+, the active grid still pins;
    //   >= 0.97           FULL: the old rule (unused 2 s, only shadow-caster samplers pin), bigger passes, and the
    //                     full-file stream is PACED (one file every kFullPaceFrames frames) until use drops below
    //                     0.93. Not paused: a pause left placeholders on screen for minutes (user 12-16: no low-res
    //                     textures, a slower stream is fine);
    //   quiet moment      a load or a menu (rest, wait, inventory) just ended and use >= 0.80: one TRIM, oldest first,
    //                     down to 0.78, at the first produced frame (the load hitch / the fade back in).
    // (state: g_vramFull, g_quietEpisode, g_evictedAt and the re-sight counters sit by g_lastHostTimings)
    void updateVramFull() {
        const float f = g_lastHostTimings.vramUseFrac;
        const bool was = g_vramFull;
        if (!g_vramFull && f >= 0.97f) { g_vramFull = true; }
        else if (g_vramFull && f < 0.93f) { g_vramFull = false; }
        if (was != g_vramFull) {
            LOG::logline("%s [tex-stream] VRAM %s (use %.0f%% of budget): full-file streaming %s", g_vramFull ? "!!" : ">>",
                         g_vramFull ? "FULL" : "ok again", f * 100.0f, g_vramFull ? "PACED (1 file per 4 frames)" : "at full rate");
        }
    }
    constexpr std::uint32_t kFullPaceFrames = 4;
    // FULL: this frame may stage one file (and only one); otherwise the stream waits.
    bool fullPaceFrame() { return !g_vramFull || g_loadHoldT0 != 0 || (g_frame % kFullPaceFrames) == 0; }   // a held picture streams at full rate

    void streamPendingTexturesAsync();

    void streamPendingTextures() {
        if (g_texStreamBudgetMB == 0 || !g_texVec) {
            return;
        }
        updateVramFull();
        if (!fullPaceFrame() && !(g_texStreamAsync && g_texStreamVec)) {
            return;   // FULL, off-pace frame (the async path below still takes its receipts)
        }
        if (g_texStreamAsync && g_texStreamVec) {
            streamPendingTexturesAsync();
            return;
        }
        const std::size_t budget = (std::size_t)g_texStreamBudgetMB << 20;
        const std::size_t windowBytes = (std::size_t)IPC::kTexWindowBytes;
        std::size_t staged = 0;
        std::uint32_t shipped = 0, dropped = 0;
        // (old slot -> new slot) moves made below, applied to the per-key caches after the lock.
        static std::vector<std::pair<std::uint32_t, std::uint32_t>> s_moved;
        s_moved.clear();
        std::unique_lock<std::mutex> lk(g_texResidencyMx);
        retireStreamedPlaceholders();
        const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;
        while (!g_texStreamQueue.empty() && (shipped == 0 || (staged < budget && !g_vramFull))) {
            TexStreamJob job = std::move(g_texStreamQueue.front());
            g_texStreamQueue.pop_front();
            // Evicted or recycled while it waited: the slot means something else now.
            if (job.slot >= g_slotName.size() || g_slotName[job.slot] != job.name) {
                ++dropped;
                continue;
            }
            void* data = nullptr;
            unsigned size = 0;
            if (!BSA::loadFileBytes(job.name.c_str(), &data, &size, true) || !data || size == 0
                || sizeof(IPC::TexUploadWire) + size > windowBytes) {
                // The placeholder stays (or, for a param map, no PBR) — degraded, never broken.
                static std::uint32_t s_failLogged = 0;
                if (s_failLogged++ < 8) {
                    LOG::logline("!! [tex-stream] full file for %s did not load (%u bytes) — keeping %s",
                                 job.name.c_str(), size, job.data ? "no param map" : "the LOD placeholder");
                }
                if (data) { std::free(data); }
                ++dropped;
                continue;
            }
            // A fresh slot (free list, else grow) — never the LRU: recycling would evict a live
            // texture to make room for one that already has a drawable stand-in.
            std::uint32_t slot = 0;
            if (!g_texFreeSlots.empty()) {
                slot = g_texFreeSlots.back();
                g_texFreeSlots.pop_back();
            } else if (g_nextTexSlot < cap) {
                slot = g_nextTexSlot++;
            }
            const std::uint32_t cold = slot ? coldBit(slot) : 0u;
            if (!cold) {
                // No cold slot to spare (range full, or the session is younger than kTexColdFrames):
                // replace the placeholder in place, as before — the host then waits the frames in
                // flight (descWriteGuard), which is correct, only slower.
                if (slot) { g_texFreeSlots.push_back(slot); }
                slot = job.slot;
            }
            const IPC::TexUploadWire hdr{ slot | (job.data ? IPC::kTexUploadData : 0u) | cold, size, 0u };
            if (stageTexUpload(hdr, data, size)) {
                if (slot != job.slot) {
                    // The name moves now; draws built from here on use the new slot. The old one is
                    // pinned out of the LRU (age "in the future") until it retires.
                    g_texSlot[job.name] = slot;
                    g_slotName[slot] = job.name;
                    g_slotLastUsed[slot] = g_frame;
                    g_slotName[job.slot].clear();
                    g_slotLastUsed[job.slot] = 0xFFFFFFFFu;
                    g_texRetireSlots.push_back(TexSlotRetire{ job.slot, g_frame });
                    s_moved.emplace_back(job.slot, slot);
                    ++g_texFreshStreams;
                } else {
                    ++g_texInPlaceStreams;
                }
                g_slotBytes[slot] = size;
                noteFullDims(job.name, data, size);
                noteSlotW(slot, data, size);
                staged += size;
                ++shipped;
                ++g_texStreamed;
                g_texStreamedBytes += size;
            } else if (slot != job.slot) {
                g_texFreeSlots.push_back(slot);   // not staged: the fresh slot goes back unused
            }
            std::free(data);
        }
        const std::size_t queued = g_texStreamQueue.size();
        lk.unlock();
        retargetMovedSlots(s_moved);
        if (shipped || dropped) {
            static std::uint32_t s_logThrottle = 0;
            if ((s_logThrottle++ % 30) == 0 || queued == 0) {
                LOG::logline("-- [tex-stream] shipped %u full textures (%.1f MB) this frame, %u dropped, %zu queued"
                             " | session: %llu into fresh slots, %llu in place",
                             shipped, (double)staged / (1024.0 * 1024.0), dropped, queued,
                             (unsigned long long)g_texFreshStreams, (unsigned long long)g_texInPlaceStreams);
            }
        }
    }

    // A reserved fresh slot that will not receive its full file goes back to the pool. Its host slot
    // is as the reservation found it (white or never used), unless `landed`: then the host holds the
    // full texture and it must be released first. Caller holds g_texResidencyMx.
    void unreserveStreamSlot(std::uint32_t s, bool landed) {
        g_slotLastUsed[s] = 0;   // was pinned out of the LRU; released slots rest at 0
        g_slotBytes[s] = 0;
        if (landed) {
            // Cold: a reserved slot was never named by any draw list.
            const IPC::TexUploadWire rel{ s | IPC::kTexUploadRelease | IPC::kTexUploadCold, 0u, 0u };
            stageTexUpload(rel, nullptr, 0u);
        }
        g_texFreeSlots.push_back(s);
    }

    // The async stream lane (see g_texStreamFlight). Produce context, like the sync path it replaces.
    //   1. POLL the batch in flight. Per entry: landed AND the name still on its placeholder -> move the
    //      name to the fresh slot (the old slot retires kTexColdFrames later, as before). Landed but
    //      the placeholder was evicted/recycled meanwhile -> release the fresh slot. Not landed -> the
    //      fresh slot goes back untouched and the placeholder stays (degraded, never broken).
    //   2. READ AHEAD: the queue's head reads on the I/O thread (TexIo), every call, in flight or not.
    //   3. STAGE the next batch only when none is in flight, from FINISHED reads only, in queue order
    //      (an unfinished head ends the batch): fresh slots RESERVED (never named until confirmed), then
    //      — outside the lock — one gather of header + read buffer into the stream window and a
    //      non-blocking kick. With MGE_TEX_IO_THREAD=0 the stage reads inline, as before.
    void streamPendingTexturesAsync() {
        MGE_ZoneScopedN("tex:stream");
        const std::size_t budget = (std::size_t)g_texStreamBudgetMB << 20;
        const std::size_t windowBytes = (std::size_t)IPC::kTexWindowBytes;
        static std::vector<std::pair<std::uint32_t, std::uint32_t>> s_moved;
        // The next batch: each entry is its header plus the read that holds its bytes, gathered as two
        // parts straight into the stream window — no intermediate [TexUploadWire][dds] vector (that copy,
        // with its zero-fill, was ~5 ms per 21 MB map). Index i matches g_texStreamFlight[i].
        struct BatchEntry { IPC::TexUploadWire hdr; TexIoHandle io; };
        static std::vector<BatchEntry> s_entries;
        s_moved.clear();
        s_entries.clear();
        std::uint32_t confirmed = 0, failed = 0, stale = 0, shipped = 0, dropped = 0, inPlace = 0;
        std::size_t staged = 0;
        bool notReady = false;

        std::uint32_t built = 0, failedMask = 0;
        const bool completed = g_client->streamUploadPoll(&built, &failedMask);

        std::unique_lock<std::mutex> lk(g_texResidencyMx);
        if (g_slotName.size() != IPC::kMaxTextures) {
            return;   // nothing has resolved yet, so nothing can be queued or in flight
        }
        retireStreamedPlaceholders();

        // --- 1. The receipt ---
        if (completed) {
            if (built == 0xFFFFFFFFu) {
                // Host not ready (first scene not built): nothing was touched. Unreserve and put the
                // jobs back at the FRONT, in order, for the next attempt.
                notReady = true;
                for (auto it = g_texStreamFlight.rbegin(); it != g_texStreamFlight.rend(); ++it) {
                    unreserveStreamSlot(it->newSlot, false);
                    g_texStreamQueue.push_front(TexStreamJob{ it->oldSlot, std::move(it->name), it->data });
                }
            } else {
                for (std::size_t i = 0; i < g_texStreamFlight.size(); ++i) {
                    TexStreamFlight& f = g_texStreamFlight[i];
                    const bool landed = (failedMask & (1u << i)) == 0u;
                    const bool live = f.oldSlot < g_slotName.size() && g_slotName[f.oldSlot] == f.name;
                    if (landed && live) {
                        g_texSlot[f.name] = f.newSlot;
                        g_slotName[f.newSlot] = f.name;
                        g_slotLastUsed[f.newSlot] = g_frame;
                        g_slotBytes[f.newSlot] = f.size;
                        g_slotName[f.oldSlot].clear();
                        g_slotLastUsed[f.oldSlot] = 0xFFFFFFFFu;   // pinned out of the LRU until it retires
                        g_texRetireSlots.push_back(TexSlotRetire{ f.oldSlot, g_frame });
                        s_moved.emplace_back(f.oldSlot, f.newSlot);
                        ++confirmed;
                        ++g_texFreshStreams;
                        ++g_texStreamed;
                        g_texStreamedBytes += f.size;
                    } else if (landed) {
                        unreserveStreamSlot(f.newSlot, true);
                        ++stale;
                    } else {
                        unreserveStreamSlot(f.newSlot, false);
                        ++failed;
                        static std::uint32_t s_failLogged = 0;
                        if (s_failLogged++ < 8) {
                            LOG::logline("!! [tex-stream] host did not build %s (slot %u) — keeping %s",
                                         f.name.c_str(), f.newSlot, f.data ? "no param map" : "the LOD placeholder");
                        }
                    }
                }
                g_texStreamConfirmed += confirmed;
                g_texStreamFailed += failed;
                g_texStreamStale += stale;
            }
            g_texStreamFlight.clear();
        }

        // --- Read-ahead (P1): the head of the queue reads on the I/O thread while a batch is in flight
        // or the window is busy, so the stage below finds finished reads instead of doing them. ---
        if (g_texIo.on()) {
            constexpr std::size_t kStreamReadAhead = 8;
            std::size_t n = 0;
            for (TexStreamJob& job : g_texStreamQueue) {
                if (n++ >= kStreamReadAhead) { break; }
                if (!job.io) { job.io = g_texIo.submit(job.name, TexIoRead::kFull); }
            }
        }

        // --- 2. The next batch ---
        if (!notReady && fullPaceFrame() && !g_client->streamUploadPending() && g_texStreamFlight.empty()) {
            MGE_ZoneScopedN("tex:stream stage");
            const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;
            std::size_t windowUsed = 0;
            while (!g_texStreamQueue.empty() && g_texStreamFlight.size() < IPC::kMaxStreamBatch
                   && (shipped + inPlace == 0 || (staged < budget && !g_vramFull))) {
                TexStreamJob& head = g_texStreamQueue.front();
                if (head.slot >= g_slotName.size() || g_slotName[head.slot] != head.name) {
                    g_texStreamQueue.pop_front();   // drops its read too (abandoned if not started)
                    ++dropped;   // evicted or recycled while it waited
                    continue;
                }
                if (!head.io) {
                    // Past the read-ahead (it covers the first kStreamReadAhead jobs, a batch can take
                    // more) or re-queued without its read. With the I/O thread on this only QUEUES the
                    // read — consuming it before `done` read found=false and dropped a file that exists,
                    // leaving its LOD placeholder for good. With the thread off it reads inline, as before P1.
                    MGE_ZoneScopedN("tex:stream read");
                    head.io = g_texIo.submit(head.name, TexIoRead::kFull);
                }
                if (!head.io->done.load(std::memory_order_acquire)) {
                    break;   // its read is still running: the batch goes with what is ready, in order
                }
                TexStreamJob job = std::move(head);
                g_texStreamQueue.pop_front();
                const unsigned size = job.io->r.size;
                if (!job.io->r.found || sizeof(IPC::TexUploadWire) + size > windowBytes) {
                    static std::uint32_t s_loadLogged = 0;
                    if (s_loadLogged++ < 8) {
                        LOG::logline("!! [tex-stream] full file for %s did not load (%u bytes) — keeping %s",
                                     job.name.c_str(), size, job.data ? "no param map" : "the LOD placeholder");
                    }
                    ++dropped;
                    continue;
                }
                const void* data = job.io->r.data;
                const std::size_t entryBytes = sizeof(IPC::TexUploadWire) + size;
                if (windowUsed + entryBytes > windowBytes) {
                    // The window is full: this one (and its finished read) leads the next batch.
                    g_texStreamQueue.push_front(std::move(job));
                    break;
                }
                // A fresh COLD slot with no unshipped sync record (see g_slotStagedBatch), else grow.
                std::uint32_t slot = 0;
                for (std::size_t k = g_texFreeSlots.size(); k-- > 0;) {
                    const std::uint32_t s = g_texFreeSlots[k];
                    if (slotIsCold(s) && g_slotStagedBatch[s] <= g_texShippedSerial) {
                        slot = s;
                        g_texFreeSlots.erase(g_texFreeSlots.begin() + (std::ptrdiff_t)k);
                        break;
                    }
                }
                if (slot == 0 && g_nextTexSlot < cap && slotIsCold(g_nextTexSlot)) {
                    slot = g_nextTexSlot++;
                }
                if (slot == 0) {
                    // No fresh slot to spare: replace the placeholder in place on the SYNC path, as
                    // before — never out of band (see g_texStreamFlight).
                    const IPC::TexUploadWire hdr{ job.slot | (job.data ? IPC::kTexUploadData : 0u)
                                                  | coldBit(job.slot), size, 0u };
                    if (stageTexUpload(hdr, data, size)) {
                        g_slotBytes[job.slot] = size;
                        noteFullDims(job.name, data, size);
                        noteSlotW(job.slot, data, size);
                        staged += size;   // the same per-frame budget as the async entries
                        ++inPlace;
                        ++g_texInPlaceStreams;
                        ++g_texStreamed;
                        g_texStreamedBytes += size;
                    }
                    continue;   // the read's bytes go with its handle
                }
                const IPC::TexUploadWire hdr{ slot | (job.data ? IPC::kTexUploadData : 0u)
                                              | IPC::kTexUploadCold, size, 0u };
                noteFullDims(job.name, data, size);
                noteSlotW(slot, data, size);
                s_entries.push_back(BatchEntry{ hdr, job.io });
                g_slotLastUsed[slot] = 0xFFFFFFFFu;   // RESERVED: no name, out of the free list and the LRU
                g_texStreamFlight.push_back(TexStreamFlight{ job.slot, slot, std::move(job.name), size, job.data });
                windowUsed += entryBytes;
                staged += size;
                ++shipped;
            }
        }
        const std::size_t queued = g_texStreamQueue.size();
        lk.unlock();
        retargetMovedSlots(s_moved);

        // --- Kick, outside the lock (the gather is the one copy; the RPC does not block) ---
        bool kicked = false;
        if (!s_entries.empty()) {
            static std::vector<const void*>   parts;
            static std::vector<std::uint32_t> partSizes;
            parts.clear();
            partSizes.clear();
            std::size_t bytes = 0;
            for (const auto& e : s_entries) {
                parts.push_back(&e.hdr);
                partSizes.push_back((std::uint32_t)sizeof(e.hdr));
                parts.push_back(e.io->r.data);
                partSizes.push_back(e.io->r.size);
                bytes += sizeof(e.hdr) + e.io->r.size;
            }
            MGE_ZoneScopedN("Forge texStream kick");
            // The entry count is what the host walks: one per texture, not per gathered part.
            kicked = g_texStreamVec->assign_gather(parts.data(), partSizes.data(), (std::uint32_t)parts.size())
                  && g_client->streamUploadKick(g_texStreamVec->id(), (std::uint32_t)s_entries.size(), (std::uint32_t)bytes);
            if (kicked) {
                ++g_texStreamBatches;
            } else {
                // Could not hand it over: undo the reservations and put the jobs back, in order, with
                // their finished reads (s_entries[i] is g_texStreamFlight[i]).
                std::lock_guard<std::mutex> lk2(g_texResidencyMx);
                for (std::size_t i = g_texStreamFlight.size(); i-- > 0;) {
                    TexStreamFlight& f = g_texStreamFlight[i];
                    unreserveStreamSlot(f.newSlot, false);
                    g_texStreamQueue.push_front(TexStreamJob{ f.oldSlot, std::move(f.name), f.data,
                                                              i < s_entries.size() ? s_entries[i].io : TexIoHandle{} });
                }
                g_texStreamFlight.clear();
                static std::uint32_t s_kickLogged = 0;
                if (s_kickLogged++ < 8) {
                    LOG::logline("!! [tex-stream] stream kick failed (%zu entries, %zu bytes) — requeued",
                                 s_entries.size(), bytes);
                }
            }
            s_entries.clear();   // the window holds the bytes now (or the requeued jobs do): free the reads
        }
        if (confirmed || failed || stale || shipped || dropped || inPlace) {
            static std::uint32_t s_logThrottle = 0;
            if ((s_logThrottle++ % 30) == 0 || (queued == 0 && !kicked) || failed || stale) {
                LOG::logline("-- [tex-stream] async: confirmed %u, failed %u, stale %u | kicked %u (%.1f MB), %u in place,"
                             " %u dropped, %zu queued | session: %llu batches, %llu confirmed, %llu failed, %llu stale"
                             " | io %s: %llu reads %.0f MB %.0f ms, %llu abandoned, held peak %.0f MB",
                             confirmed, failed, stale, kicked ? shipped : 0u, (double)staged / (1024.0 * 1024.0),
                             inPlace, dropped, queued,
                             (unsigned long long)g_texStreamBatches, (unsigned long long)g_texStreamConfirmed,
                             (unsigned long long)g_texStreamFailed, (unsigned long long)g_texStreamStale,
                             g_texIo.on() ? "thread" : "inline", (unsigned long long)g_texIo.reads.load(),
                             (double)g_texIo.readBytes.load() / (1024.0 * 1024.0), g_texIo.readMs.load(),
                             (unsigned long long)g_texIo.abandoned.load(),
                             (double)g_texIo.heldPeak.load() / (1024.0 * 1024.0));
            }
        }
    }

    // Resolve the active grid's textures ahead of first sight (see g_gridTexQueue). Called in the
    // BUILD, beside streamPendingTextures and before it, so its budget is measured against only this
    // frame's own first sights: a cell-load frame that already staged a lot prefetches nothing.
    constexpr std::uint32_t kGridPrefetchRescanFrames = 30;   // re-read the cache while it still grows
    constexpr std::uint64_t kGridPrefetchFreshFrames  = 600;  // entries visited this recently only
    constexpr std::uint32_t kGridPrefetchSlotHeadroom = 256;  // never prefetch into an LRU recycle
    constexpr double        kGridPrefetchMaxMs        = 2.0;  // disk reads, per frame
    // FAR ABOVE THE GROUND (user 12-24). Morrowind loads the 3x3 cells whatever the height, but the near path draws nothing past its
    // view distance: from higher up the distant land has the picture, with its own textures. A part this much farther below than
    // that is neither prefetched nor pinned; the scan runs again with every kGridPrefetchRescanZ of height, so on the way down its
    // textures are there before it can be drawn (the margin: 1.6 s at 3000 units/s, and the view's corners reach farther).
    constexpr float         kGridPrefetchBelowMargin  = 5000.0f;
    constexpr float         kGridPrefetchRescanZ      = 1024.0f;
    // THE REST OF THE LOAD BEHIND OUR LOADING SCREEN (12-23). The walk that brings the whole grid in and the uploads of its textures
    // were spread over the first ~80 frames of play: 1600 textures, 312 MB, 6 ms of every frame, and each driver pause among them a
    // late picture. While the screen is up nobody sees the frames: both run at full speed and the hold waits for them.
    constexpr std::size_t   kLoadBoostPrefetchMB      = 64;
    constexpr double        kLoadBoostPrefetchMs      = 60.0;
    std::atomic<bool>       g_loadBoost{ false };       // main sets it (loadHold), the produce side reads it
    std::atomic<bool>       g_gridWorkLeft{ false };    // the produce side: names not scanned or textures not uploaded yet
    bool                    g_gridScanDue = false;      // produce side: the cache grew since the last scan
    void prefetchGridTextures() {
        struct Left { ~Left() { g_gridWorkLeft.store(g_gridScanDue || !g_gridTexQueue.empty()); } } left;
        const bool boost = g_loadBoost.load();
        if (g_gridPrefetchMB == 0 || !g_texVec) {
            return;
        }
        // --- Scan: when the grid moved, or while the post-load walk is still filling the cache. ---
        void* dh = MGE::SceneGraph::getDataHandler();
        const void* interiorCell = dh ? MGE::DataHandlerView::currentInteriorCell(dh) : nullptr;
        const std::int32_t gx = dh ? MGE::DataHandlerView::centralGridX(dh) : 0;
        const std::int32_t gy = dh ? MGE::DataHandlerView::centralGridY(dh) : 0;
        static const void*   s_cell = nullptr;
        static std::int32_t  s_gx = 0, s_gy = 0;
        static std::uint32_t s_epoch = 0xFFFFFFFFu;
        static std::size_t   s_cacheSize = 0;
        static std::uint32_t s_scanFrame = 0;
        const auto& cacheMap = MGE::GeometryCache::cache();
        const bool gridMoved = interiorCell != s_cell || gx != s_gx || gy != s_gy || g_cellEpoch != s_epoch;
        static float s_scanZ = 0.0f;
        const float eyeZ = DistantLand::eyePos.z;
        const bool heightMoved = !interiorCell && std::fabs(eyeZ - s_scanZ) > kGridPrefetchRescanZ;
        const bool cacheGrew = cacheMap.size() != s_cacheSize && g_frame - s_scanFrame >= (boost ? 2u : kGridPrefetchRescanFrames);
        g_gridScanDue = cacheMap.size() != s_cacheSize && !gridMoved && !cacheGrew;
        if (dh && (gridMoved || cacheGrew || heightMoved)) {
            MGE_ZoneScopedN("tex:prefetch scan");
            s_scanZ = eyeZ;
            // A CROSSING (user, 2026-09-30: "we can predict and load textures early in a relaxed way
            // during cell crossing"). An exterior grid slide loads a new row of cells, but under the
            // seam the cache fills only from what the camera sees, so the new row's names would reach
            // this prefetch one glance at a time. Arm the post-load residency walk — budgeted (256
            // captures a frame) and self-closing, exactly as a load does — so the whole new row is
            // captured over the next frames and the rescans below (cacheGrew) queue its textures at
            // the prefetch budget. A purge (same test with the epoch moved) arms it on its own.
            const bool crossing = gridMoved && s_epoch == g_cellEpoch && !interiorCell && !s_cell
                               && s_epoch != 0xFFFFFFFFu;
            if (crossing) {
                // Scoped to the cells outside the OLD centre's 3x3 (s_gx/s_gy, not yet updated).
                MGE::GeometryCache::armCrossingWalk(s_gx, s_gy);
            }
            s_cell = interiorCell; s_gx = gx; s_gy = gy; s_epoch = g_cellEpoch;
            s_cacheSize = cacheMap.size();
            s_scanFrame = g_frame;
            // Every distinct name pointer in the grid, once. Names are engine pointers, and a string is
            // only READ through one whose entry was visited recently, so the NiSourceTexture behind it
            // is alive (the post-load walk stamps the whole grid; the draw build stamps what it sees).
            // Older entries — a cell behind you that you have not looked at since — reuse the name
            // their pointer normalised to when it was fresh (s_ptrName), so they stay pinned across a
            // grid move without the pointer being dereferenced. A recycled pointer in that map can at
            // worst pin or prefetch one wrong texture; the map is dropped with every cell epoch.
            const std::uint64_t cacheFrame = MGE::GeometryCache::currentFrame();
            static std::unordered_map<const char*, std::string> s_ptrName;
            static std::uint32_t s_ptrEpoch = 0xFFFFFFFFu;
            if (s_ptrEpoch != g_cellEpoch) { s_ptrName.clear(); s_ptrEpoch = g_cellEpoch; }
            constexpr std::uint8_t kFresh = 1, kBase = 2, kInReach = 4;   // kBase: gets a param-companion probe
            static const bool s_skipBelow = [] { char v[8] = {}; return !GetEnvironmentVariableA("MGE_TEX_PREFETCH_BELOW", v, sizeof v) || v[0] != '1'; }();   // 1 = whatever the height (A/B)
            const float lowest = !interiorCell && s_skipBelow ? eyeZ - DistantLand::nearViewRange - kGridPrefetchBelowMargin : -FLT_MAX;
            static std::unordered_map<const char*, std::uint8_t> s_ptrs;
            s_ptrs.clear();
            for (const auto& kv : cacheMap) {
                const MGE::GeometryCache::CachedGeometry& e = kv.second;
                if (e.isSky || e.texAnimated) { continue; }
                if (!interiorCell) {
                    // Same cell derivation as stampSlotCell / the eviction's active-grid hold.
                    const std::int32_t cx = (std::int32_t)std::floor(e.worldTransformD3D[12] / 8192.0f);
                    const std::int32_t cy = (std::int32_t)std::floor(e.worldTransformD3D[13] / 8192.0f);
                    if (std::abs(cx - gx) > 1 || std::abs(cy - gy) > 1) { continue; }
                }
                const std::uint8_t fresh = cacheFrame - e.lastFrame <= kGridPrefetchFreshFrames ? kFresh : 0;
                const float* w = e.worldTransformD3D;
                const float top = e.boundsCenter[0] * w[2] + e.boundsCenter[1] * w[6] + e.boundsCenter[2] * w[10] + w[14]
                                + e.boundsRadius * std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                const std::uint8_t part = fresh | (top < lowest ? 0 : kInReach);   // (a NaN counts as in reach)
                if (e.textureName) {
                    s_ptrs[e.textureName] |= part | (!e.isSkinned && !e.isFP ? kBase : 0);
                }
                if (e.isLandscape && e.d3dOverlay && e.overlayTextureName) { s_ptrs[e.overlayTextureName] |= part; }
                if (e.darkTextureName)   { s_ptrs[e.darkTextureName]   |= part; }
                if (e.detailTextureName) { s_ptrs[e.detailTextureName] |= part; }
                if (e.glowTextureName)   { s_ptrs[e.glowTextureName]   |= part; }
            }
            std::vector<GridTexJob> jobs;
            std::unordered_set<std::string> names;
            std::size_t below = 0;
            for (const auto& pf : s_ptrs) {
                std::string n;
                if (pf.second & kFresh) {
                    n = normalizeTextureName(pf.first);
                    s_ptrName[pf.first] = n;
                } else {
                    const auto known = s_ptrName.find(pf.first);
                    if (known == s_ptrName.end()) { continue; }   // never seen fresh: not read
                    n = known->second;
                }
                if (n.empty()) { continue; }
                if (!(pf.second & kInReach)) { ++below; continue; }   // (its name is known now, for the way down)
                if (pf.second & kBase) {
                    std::string stem = n;
                    const std::size_t dot = stem.find_last_of('.');
                    const std::size_t sep = stem.find_last_of('\\');
                    if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) { stem.erase(dot); }
                    if (!stem.empty() && names.insert(stem + "_paramh.dds").second) {
                        names.insert(stem + "_paramh_np.dds");
                        jobs.push_back(GridTexJob{ stem, true });
                    }
                }
                if (names.insert(n).second) { jobs.push_back(GridTexJob{ std::move(n), false }); }
            }
            std::size_t queued = 0, resident = 0;
            {
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                if (gridMoved || heightMoved) {
                    g_gridTexPins.swap(names);   // the old grid's textures age out normally
                } else {
                    g_gridTexPins.insert(names.begin(), names.end());
                }
                // `jobs` is the whole current set, so it REPLACES the queue: appending re-queued every
                // name the last scan had queued and not yet reached (444 duplicates on Dragonstar).
                g_gridTexQueue.clear();
                for (GridTexJob& j : jobs) {
                    bool known;
                    if (j.param) {
                        // Settled once _paramh resolved, or missed AND _paramh_np has been tried.
                        const auto ph = g_texSlot.find(j.name + "_paramh.dds");
                        known = ph != g_texSlot.end() && (ph->second != 0 || g_texSlot.count(j.name + "_paramh_np.dds"));
                    } else {
                        known = g_texSlot.count(j.name) != 0;
                    }
                    if (known) { ++resident; continue; }
                    g_gridTexQueue.push_back(std::move(j));
                    ++queued;
                }
            }
            static bool s_wasBelow = false;
            if (queued || (below != 0) != s_wasBelow) {
                s_wasBelow = below != 0;
                LOG::logline("-- [tex-prefetch] grid (%d,%d)%s: %zu textures, %zu too far below, %zu resident, %zu queued"
                             " (%zu entries)", gx, gy, interiorCell ? " interior" : "",
                             s_ptrs.size(), below, resident, queued, cacheMap.size());
            }
        }
        if (g_gridTexQueue.empty()) {
            return;
        }
        // --- Drain: resolve until this frame has staged the budget, or spent its time cap. ---
        MGE_ZoneScopedN("tex:prefetch drain");
        const std::size_t budget = (boost ? kLoadBoostPrefetchMB : (std::size_t)g_gridPrefetchMB) << 20;
        const double maxMs = boost ? kLoadBoostPrefetchMs : kGridPrefetchMaxMs;
        const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;
        // P1: with the I/O thread on, the reads run AHEAD of the drain — the head of the queue is
        // submitted every frame, and the drain only resolves jobs whose reads have finished, in queue
        // order. The time cap then bounds staging copies, not disk reads. The placeholder decision a
        // read is made under is this frame's; a read made under the other one (a load's sync frame in
        // between) is simply redone inline by the resolve.
        bool deferAllowed;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            deferAllowed = g_texStreamBudgetMB != 0 && !texSyncWindow();
        }
        if (g_texIo.on()) {
            const std::size_t kPrefetchReadAhead = boost ? 256 : 16;
            std::size_t n = 0;
            for (GridTexJob& j : g_gridTexQueue) {
                if (n++ >= kPrefetchReadAhead) { break; }
                if (j.io) { continue; }
                if (j.param) {
                    j.io  = g_texIo.submit(j.name + "_paramh.dds",    TexIoRead::kFirstSight, true, deferAllowed);
                    j.io2 = g_texIo.submit(j.name + "_paramh_np.dds", TexIoRead::kFirstSight, true, deferAllowed);
                } else {
                    j.io  = g_texIo.submit(j.name, TexIoRead::kFirstSight, false, deferAllowed);
                }
            }
        }
        auto ready = [](const GridTexJob& j) {
            return (!j.io  || j.io->done.load(std::memory_order_acquire))
                && (!j.io2 || j.io2->done.load(std::memory_order_acquire));
        };
        const double t0 = nowMs();
        std::uint32_t done = 0;
        std::size_t bytes = 0;
        while (!g_gridTexQueue.empty() && nowMs() - t0 < maxMs
               && (!g_texIo.on() || ready(g_gridTexQueue.front()))) {
            std::size_t before;
            {
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                if (g_texPendingBytes >= budget) { break; }
                // A prefetch must never push a slot out: with the range full the resolve recycles the
                // LRU — a live texture, and an epoch bump that re-resolves every cached slot.
                const std::uint32_t freeSlots = (std::uint32_t)g_texFreeSlots.size() + (cap - std::min(g_nextTexSlot, cap));
                if (freeSlots <= kGridPrefetchSlotHeadroom) {
                    LOG::logline("!! [tex-prefetch] only %u free slots — dropping %zu queued prefetches",
                                 freeSlots, g_gridTexQueue.size());
                    g_gridTexQueue.clear();
                    break;
                }
                before = g_texPendingBytes;
            }
            const GridTexJob j = std::move(g_gridTexQueue.front());
            g_gridTexQueue.pop_front();
            if (j.param) {
                if (resolveTextureSlotEx((j.name + "_paramh.dds").c_str(), true, true, j.io.get()) == 0) {
                    resolveTextureSlotEx((j.name + "_paramh_np.dds").c_str(), true, true, j.io2.get());
                }
            } else {
                resolveTextureSlotEx(j.name.c_str(), false, false, j.io.get());   // a miss logs, as the draw's would
            }
            {
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                if (g_texPendingBytes > before) { bytes += g_texPendingBytes - before; }
            }
            ++done;
        }
        g_gridPrefetched += done;
        g_gridPrefetchedBytes += bytes;
        if (done && g_gridTexQueue.empty()) {
            LOG::logline("-- [tex-prefetch] grid done | session: %llu prefetched, %.1f MB staged",
                         (unsigned long long)g_gridPrefetched, (double)g_gridPrefetchedBytes / (1024.0 * 1024.0));
        }
    }

    // Release the texture slots no live part names and nothing has sampled for g_texEvictAgeFrames
    // (the rule, and why it is safe, is at g_texFreeSlots). Runs in the produce context between
    // flushGeometry and flushTextures: g_keySlot is produce-owned, and the releases staged here ride
    // THIS frame's texture flush, which the host takes after this frame's geometry releases.
    constexpr std::uint32_t kTexEvictPeriodFrames = 30;
    constexpr std::uint32_t kMaxTexEvictPerPass   = 128;
    // VRAM pressure (evictStaleTextures): age floor 120 frames (~2 s), at most 256 MB of DDS per 30-frame pass.
    constexpr std::uint32_t kPressureAgeFrames    = 120;
    constexpr std::uint64_t kPressureBytesPerPass = 256ull << 20;
    constexpr std::uint32_t kPressureCalmAgeFrames = 600;   // 0.92 .. 0.97 (VRAM TIERS): unused 10 s

    // A part may still NAME a slot just released, in a SlotInfo whose fast path would hand it back
    // unchecked — and the slot is about to be reused for another texture. Forget the cached value, so
    // that part re-resolves by name if it ever draws again. (No epoch bump: only the holders of a
    // released slot re-resolve, not every cached slot in the scene.) g_keySlot is produce-owned.
    void forgetReleasedSlots(const std::vector<std::uint8_t>& gone) {
        for (auto& kv : g_keySlot) {
            SlotInfo& si = kv.second;
            if (si.baseSlot  < IPC::kMaxTextures && gone[si.baseSlot])  { si.baseNamePtr  = nullptr; si.baseSlot  = 0; }
            if (si.ovSlot    < IPC::kMaxTextures && gone[si.ovSlot])    { si.ovNamePtr    = nullptr; si.ovSlot    = 0; }
            if (si.paramSlot < IPC::kMaxTextures && gone[si.paramSlot]) { si.paramNamePtr = nullptr; si.paramSlot = 0; }
        }
    }

    // THE HOST MIRRORS MORROWIND (see g_texNameLive in scenegraph_geometry_cache.cpp). Release every
    // texture Morrowind itself let go of since the last produce — and its _paramh companion, which
    // exists only because its base does — so the host holds what Morrowind holds, at full resolution,
    // instead of everything seen in the last 600 frames. It overrides the grid pin: a name Morrowind
    // has freed is not in any grid it will draw. evictStaleTextures' age rule stays as the backstop
    // for names the reverse map never saw. Same produce context and same release protocol (cold bit,
    // free list, SlotInfo holders forgotten) as evictStaleTextures.
    std::vector<const char*> g_mwDroppedNames;   // produce-owned: drained, not yet released
    std::uint64_t            g_texMirrorReleases = 0;
    std::uint64_t            g_texMirrorBytes = 0;
    void releaseMorrowindDroppedTextures() {
        static std::vector<const char*> s_new;
        MGE::GeometryCache::takeDroppedTextureNames(s_new);
        g_mwDroppedNames.insert(g_mwDroppedNames.end(), s_new.begin(), s_new.end());
        if (g_mwDroppedNames.empty()) {
            return;
        }
        // NO wait on the geometry release backlog, unlike evictStaleTextures. That wait keeps a departed
        // key's host shadow-caster record from sampling a slot after its texture left — but the host
        // puts DEFAULT WHITE back in a released slot (and retires the old texture only once no frame in
        // flight can reach it), so the worst case is a gone object's ghost shadow drawing white-cut for
        // the frames until its own release ships, a ghost that exists either way. What the wait cost
        // was measured by AutoZip: fast cell changes kept the backlog non-empty (15403 releases queued
        // at 64 per flush), so NOTHING was released and the host held 4-5 GB of textures.
        // Normalised candidates, decided BEFORE taking the residency lock (textureNameLive takes the
        // name-map lock; the two are never nested). A name Morrowind re-created before we got here is
        // live again and stays.
        static std::vector<std::string> s_cands;
        static std::vector<const char*> s_candRaw;   // the dropped spelling, for the held-skip log
        s_cands.clear();
        s_candRaw.clear();
        for (const char* p : g_mwDroppedNames) {
            if (MGE::GeometryCache::textureNameLive(p)) { continue; }
            std::string n = normalizeTextureName(p);
            if (n.empty()) { continue; }
            std::string stem = n;
            const std::size_t dot = stem.find_last_of('.');
            const std::size_t sep = stem.find_last_of('\\');
            if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) { stem.erase(dot); }
            s_cands.push_back(std::move(n));
            s_candRaw.push_back(p);
            if (!stem.empty()) {
                s_cands.push_back(stem + "_paramh.dds");
                s_cands.push_back(stem + "_paramh_np.dds");
                s_candRaw.push_back(p);
                s_candRaw.push_back(p);
            }
        }
        g_mwDroppedNames.clear();
        // A LIVE PART STILL NAMING THE SLOT HOLDS IT (white rock flash at a crossing). Liveness above
        // counts Morrowind's textures per RAW file-name spelling, so a cell unloading the last texture
        // under one spelling dropped the normalized name while the parts around the player still drew
        // it under another. The slot was released under them, re-resolved as a first sight into the
        // same (LIFO) slot one frame after the host blanked it — a white frame — and the full file
        // re-streamed into a new slot, every crossing. The cache is the truth for what is on screen:
        // a slot any SlotInfo names stays, and age eviction frees it once no part does (the same
        // holder scan evictStaleTextures makes). g_keySlot is produce-owned, as this function is.
        static std::vector<std::uint8_t> s_held;
        s_held.assign(IPC::kMaxTextures, 0u);
        for (const auto& kv : g_keySlot) {
            const SlotInfo& si = kv.second;
            const std::uint32_t held[3] = { si.baseSlot, si.ovSlot, si.paramSlot };
            for (std::uint32_t s : held) {
                if (s != 0 && s < IPC::kMaxTextures) { s_held[s] = 1u; }
            }
        }
        static std::vector<std::uint8_t> s_gone;
        s_gone.assign(IPC::kMaxTextures, 0u);
        std::uint32_t released = 0;
        std::uint64_t bytes = 0;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (g_slotName.size() != IPC::kMaxTextures) {
                return;
            }
            for (std::size_t ci = 0; ci < s_cands.size(); ++ci) {
                const std::string& n = s_cands[ci];
                const auto it = g_texSlot.find(n);
                if (it == g_texSlot.end()) { g_gridTexPins.erase(n); continue; }
                const std::uint32_t s = it->second;
                if (s == 0) { g_gridTexPins.erase(n); continue; }   // a cached miss stays (g_texRetryMiss)
                if (IPC::isFlipSlot(s) || s >= IPC::kMaxTextures || g_slotName[s] != n) {
                    g_gridTexPins.erase(n);
                    continue;
                }
                if (s_held[s]) {
                    static std::uint32_t s_heldLog = 0;
                    if (s_heldLog++ < 32) {
                        LOG::logline("-- [tex-mirror] kept slot %u '%s': Morrowind dropped '%s' but a live part"
                                     " still draws it", s, n.c_str(), s_candRaw[ci] ? s_candRaw[ci] : "?");
                    }
                    continue;   // the grid pin stays too: the name is still on screen
                }
                g_gridTexPins.erase(n);
                const std::uint32_t cold = coldBit(s);
                g_texSlot.erase(it);
                g_slotName[s].clear();
                // g_slotLastUsed KEPT (unlike evictStaleTextures, whose slots are 600+ frames old):
                // Morrowind may have dropped a texture drawn last frame, and the slot's reuse must
                // still read hot so the host waits the frames in flight before rewriting it.
                bytes += g_slotBytes[s];
                g_slotBytes[s] = 0;
                g_texFreeSlots.push_back(s);
                const IPC::TexUploadWire rel{ s | IPC::kTexUploadRelease | cold, 0u, 0u };
                stageTexUpload(rel, nullptr, 0u);   // a failed stage only delays the host's free
                s_gone[s] = 1u;
                ++released;
            }
            g_texMirrorReleases += released;
            g_texMirrorBytes += bytes;
        }
        if (released) {
            forgetReleasedSlots(s_gone);
            static std::uint32_t s_logThrottle = 0;
            if ((s_logThrottle++ % 16) == 0) {
                LOG::logline("-- [tex-mirror] Morrowind dropped them: released %u slots (%.1f MB) | session"
                             " %llu slots, %.0f MB", released, (double)bytes / (1024.0 * 1024.0),
                             (unsigned long long)g_texMirrorReleases, (double)g_texMirrorBytes / (1024.0 * 1024.0));
            }
        }
    }

    // BOOKKEEPING AT A QUIET MOMENT (user, 2026-09-30: "player is expected to enter an interior or
    // sleep or pause the game etc. best moment for bookkeeping"). Releasing textures one by one frees
    // their bytes but not the VRAM: D3D12MA hands out 64 MB heap blocks and returns one to the driver
    // only when it is EMPTY, and streamed textures share blocks with each other and with long-lived
    // resources. So the host's local VRAM ratcheted to its high-water mark — AutoZip, 500 cell
    // changes: allocator slack up to 1.77 GB, local VRAM ending at its max while textures had fallen.
    // A load is the moment nobody is looking and everything is being re-resolved anyway (the geometry
    // cache was just purged): release EVERY streamed slot, so whole blocks empty and go back, and let
    // the post-load window + grid prefetch refill what the new cell uses into fresh blocks.
    // Flip-book arrays stay (session-resident, one descriptor each). Produce context, like the purge.
    // MGE_TEX_BOOKKEEP=0 turns it off (A/B).
    //
    // KEEP THE LAST LOCATION (user: "I like fast load of last cell, interior<->exterior"). Morrowind
    // itself keeps the exterior loaded across an interior visit (the mirror releases ~nothing on the
    // way in), so a release-all here was the ONLY thing throwing it away — and the way back out then
    // re-streamed it through placeholders, visibly low-res for several frames. Kept: every slot used
    // within g_texEvictAgeFrames (the place being LEFT) and every name kept at the previous load (the
    // place before it — for an interior hop, the exterior). Two locations, bounded; the next load
    // drops whichever of them is no longer one of the last two.
    std::unordered_set<std::string> g_texKeptLastLoad;   // produce-owned
    void texBookkeepingRelease(const char* why) {
        static int s_on = -1;
        if (s_on < 0) {
            char e[16] = {};
            s_on = (GetEnvironmentVariableA("MGE_TEX_BOOKKEEP", e, sizeof(e)) > 0 && e[0] == '0') ? 0 : 1;
            LOG::logline(">> [tex-bookkeep] release-all at loads %s (MGE_TEX_BOOKKEEP=0 turns it off)",
                         s_on ? "ON" : "OFF");
        }
        if (!s_on || !g_texVec) {
            return;
        }
        std::uint32_t released = 0, kept = 0;
        std::uint64_t bytes = 0, keptBytes = 0;
        std::unordered_set<std::string> keepNow;   // the place being left -> next load's "previous"
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (g_slotName.size() != IPC::kMaxTextures) {
                return;
            }
            const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;
            const std::uint32_t hotAge = g_texEvictAgeFrames ? g_texEvictAgeFrames : 600u;
            for (std::uint32_t s = 1; s < g_nextTexSlot && s < cap; ++s) {
                if (g_slotName[s].empty()) { continue; }   // free, or a placeholder awaiting retire
                const bool hot = g_frame - g_slotLastUsed[s] < hotAge;
                if (hot || g_texKeptLastLoad.count(g_slotName[s])) {
                    if (hot) { keepNow.insert(g_slotName[s]); }
                    ++kept;
                    keptBytes += g_slotBytes[s];
                    continue;
                }
                const std::uint32_t cold = coldBit(s);
                g_texSlot.erase(g_slotName[s]);
                g_slotName[s].clear();
                // g_slotLastUsed KEPT: this slot may have been drawn last frame, and its reuse must
                // still read hot (host waits the frames in flight) — zeroing it would make it look cold.
                bytes += g_slotBytes[s];
                g_slotBytes[s] = 0;
                g_texFreeSlots.push_back(s);
                const IPC::TexUploadWire rel{ s | IPC::kTexUploadRelease | cold, 0u, 0u };
                stageTexUpload(rel, nullptr, 0u);
                ++released;
            }
            // Cached misses STAY (see g_texRetryMiss): only staging failures get another try.
            // Released names were erased above; kept and flip-book names stay.
            for (const std::string& n : g_texRetryMiss) {
                const auto it = g_texSlot.find(n);
                if (it != g_texSlot.end() && it->second == 0) { g_texSlot.erase(it); }
            }
            g_texRetryMiss.clear();
            ++g_texEpoch;   // every cached slot re-resolves by name (kept ones find themselves again)
        }
        g_texKeptLastLoad.swap(keepNow);
        g_capTexMemo.clear();
        g_gridTexQueue.clear();
        LOG::logline("-- [tex-bookkeep] %s: released %u streamed slots (%.0f MB), kept %u (%.0f MB) — the"
                     " place left and the one before it", why, released, (double)bytes / (1024.0 * 1024.0),
                     kept, (double)keptBytes / (1024.0 * 1024.0));
    }

    // FIRST FRAME AFTER A LOAD: SYNCHRONOUS (user: "first frame being late is acceptable and it hides
    // the issues"). First-sight streaming shows a DL placeholder and ships the full file over the next
    // frames — right mid-play, wrong on the first frame of a new place, where it reads as several
    // frames of low-res on arrival. On the load's first produced build, first sights take the full
    // file at once, and so do the kTexSyncWindowFrames after it (texSyncWindow): those frames run late, every
    // later frame is sharp. (g_texSyncFrame is declared with the streaming globals; set in checkCellEpochAndPurge.)

    // MIP STREAMING METER (tasks/forge-mip-streaming.md, phase 1: numbers only). Every 60 produced frames: for every
    // cached part naming a full-file texture, the coarsest mip that still out-resolves the screen at the part's
    // nearest point, with one mip of margin; per texture the finest any part needs. Logs what the full-file textures
    // hold against what they would hold at their needed level. Unknown density (skinned, no UVs) needs mip 0.
    void meterMipNeed() {
        static std::uint32_t s_last = 0;
        if (g_frame - s_last < 60) { return; }
        s_last = g_frame;
        const float f = DistantLand::mwProj._22 * 0.5f * (float)g_rh;   // pixels per world unit at distance 1
        if (!(f > 0.0f)) { return; }
        const float ex = DistantLand::eyePos.x, ey = DistantLand::eyePos.y, ez = DistantLand::eyePos.z;
        static std::vector<std::uint8_t> s_need;   // per slot: finest level needed (255 = no part)
        s_need.assign(IPC::kMaxTextures, 255u);
        const auto& cacheMap = MGE::GeometryCache::cache();
        // Pass 1 without the lock: per part, the ratio of mip-0 texels to screen pixels per model unit.
        struct Need { std::uint32_t slot; float ratio; };   // ratio <= 0 = needs mip 0
        static std::vector<Need> s_parts;
        s_parts.clear();
        for (const auto& kv : g_keySlot) {
            const SlotInfo& si = kv.second;
            if (si.baseSlot == 0 && si.paramSlot == 0) { continue; }
            const auto it = cacheMap.find(kv.first);
            if (it == cacheMap.end()) { continue; }
            const auto& e = it->second;
            const float* m = e.worldTransformD3D;
            const float scale = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            const float cx = e.boundsCenter[0] * m[0] + e.boundsCenter[1] * m[4] + e.boundsCenter[2] * m[8] + m[12];
            const float cy = e.boundsCenter[0] * m[1] + e.boundsCenter[1] * m[5] + e.boundsCenter[2] * m[9] + m[13];
            const float cz = e.boundsCenter[0] * m[2] + e.boundsCenter[1] * m[6] + e.boundsCenter[2] * m[10] + m[14];
            const float dx = cx - ex, dy = cy - ey, dz = cz - ez;
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz) - e.boundsRadius * scale;
            // texels per pixel at mip 0 = (uvDensity * W) / (f * scale / d); W is applied per slot below
            const float r = (e.uvDensity > 0.0f && scale > 0.0f && d > 1.0f) ? e.uvDensity * d / (f * scale) : 0.0f;
            if (si.baseSlot && si.baseSlot < IPC::kMaxTextures)   { s_parts.push_back({ si.baseSlot, r }); }
            if (si.paramSlot && si.paramSlot < IPC::kMaxTextures) { s_parts.push_back({ si.paramSlot, r }); }
        }
        // The GPU's answer (bridge.h mipFeedbackW): the width each slot was actually sampled at.
        static std::uint16_t s_gpuW[IPC::kMipFeedbackSlots] = {};
        static std::uint32_t s_gpuSerial = 0;
        static_assert(IPC::kMipFeedbackSlots == IPC::kMaxTextures, "mip feedback covers every slot");
        const std::uint32_t gs = g_client ? g_client->mipFeedback(s_gpuSerial, s_gpuW) : 0u;
        const bool haveGpu = gs != 0u;
        s_gpuSerial = gs;
        unsigned nGpu = 0, nLow = 0, nUnsafe = 0;
        double gpuFullMB = 0.0, gpuNeedMB = 0.0;   // sampled full-file slots: as held vs at the GPU's level + 1 mip margin
        float worstLow = 0.0f, worstUnsafe = 0.0f;
        std::string worstLowName, worstUnsafeName;
        double fullMB = 0.0, needMB = 0.0;
        unsigned nFull = 0, nCoarser = 0, hist[5] = {};
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (g_slotName.size() != IPC::kMaxTextures) { return; }
            for (const Need& p : s_parts) {
                const std::string& n = g_slotName[p.slot];
                if (n.empty()) { continue; }
                const auto d = g_texFullDims.find(n);
                if (d == g_texFullDims.end() || d->second.w == 0) { continue; }
                std::uint8_t lvl = 0;
                const float ratio = p.ratio * (float)std::max(d->second.w, d->second.h);
                if (ratio >= 4.0f) {   // floor(log2(ratio)) - 1 margin, so level >= 1 needs ratio >= 4
                    lvl = (std::uint8_t)std::min<int>((int)std::floor(std::log2(ratio)) - 1, d->second.mips - 1);
                }
                if (lvl < s_need[p.slot]) { s_need[p.slot] = lvl; }
            }
            if (haveGpu && g_slotCurW.size() == IPC::kMaxTextures) {
                for (std::uint32_t sl = 1; sl < IPC::kMaxTextures; ++sl) {
                    const float gw = (float)s_gpuW[sl];
                    if (gw <= 0.0f || g_slotName[sl].empty()) { continue; }
                    ++nGpu;
                    // VISIBLE LOW-RES: sampled finer than the slot holds (more than half a mip short), where the slot holds
                    // LESS than its file (a placeholder, or later a reduced level). A small original magnified up close is
                    // not a streaming problem and is not counted.
                    const float cur = (float)g_slotCurW[sl];
                    const auto fd = g_texFullDims.find(g_slotName[sl]);
                    const bool holdsLess = fd == g_texFullDims.end() || cur < (float)std::max(fd->second.w, fd->second.h);
                    if (holdsLess && cur > 0.0f && gw > cur * 1.41f) {
                        ++nLow;
                        const float short_ = std::log2(gw / cur);
                        if (short_ > worstLow) { worstLow = short_; worstLowName = g_slotName[sl]; }
                    }
                    if (fd != g_texFullDims.end() && fd->second.w && !holdsLess) {
                        const float fw = (float)std::max(fd->second.w, fd->second.h);
                        const int k = std::max(0, (int)std::floor(std::log2(fw / std::max(gw, 1.0f))) - 1);
                        const double mb = (double)g_slotBytes[sl] / (1024.0 * 1024.0);
                        gpuFullMB += mb;
                        gpuNeedMB += mb / std::pow(4.0, (double)std::min(k, (int)fd->second.mips - 1));
                    }
                    // CPU ESTIMATE UNSAFE: the meter's level would hold less than the GPU sampled.
                    const auto d = g_texFullDims.find(g_slotName[sl]);
                    if (s_need[sl] != 255u && d != g_texFullDims.end() && d->second.w) {
                        const float lvlW = (float)(std::max(d->second.w, d->second.h) >> s_need[sl]);
                        if (gw > lvlW * 1.41f && gw <= (float)std::max(d->second.w, d->second.h) * 1.41f) {
                            ++nUnsafe;
                            const float short_ = std::log2(gw / lvlW);
                            if (short_ > worstUnsafe) { worstUnsafe = short_; worstUnsafeName = g_slotName[sl]; }
                        }
                    }
                }
            }
            for (std::uint32_t sl = 1; sl < IPC::kMaxTextures; ++sl) {
                if (s_need[sl] == 255u) { continue; }
                const double mb = (double)g_slotBytes[sl] / (1024.0 * 1024.0);
                ++nFull;
                fullMB += mb;
                const unsigned k = s_need[sl];
                needMB += mb / std::pow(4.0, (double)k);
                if (k) { ++nCoarser; }
                ++hist[std::min(k, 4u)];
            }
        }
        static std::uint32_t s_logged = 0;
        if (nFull && (g_frame - s_logged >= 300 || nLow)) {   // (something blurred on the screen: said at once)
            s_logged = g_frame;
            LOG::logline(">> [mip-need] %u full-file textures named by parts: %.0f MB at full, %.0f MB at their needed"
                         " level (-%.0f MB) | needs mip 0:%u 1:%u 2:%u 3:%u 4+:%u",
                         nFull, fullMB, needMB, fullMB - needMB, hist[0], hist[1], hist[2], hist[3], hist[4]);
            if (haveGpu) {
                LOG::logline("%s [mip-gpu] window %u: %u slots sampled | VISIBLE LOW-RES %u (worst %.1f mips short: %s)"
                             " | CPU estimate coarser than the GPU sampled: %u (worst %.1f mips: %s)"
                             " | sampled full files %.0f MB, at the GPU's level + 1 mip %.0f MB",
                             (nLow || nUnsafe) ? "!!" : ">>", gs, nGpu, nLow, worstLow, worstLowName.c_str(),
                             nUnsafe, worstUnsafe, worstUnsafeName.c_str(), gpuFullMB, gpuNeedMB);
            }
        }
        (void)nCoarser;
    }

    void evictStaleTextures() {
        static bool s_envRead = false;
        if (!s_envRead) {
            s_envRead = true;
            char e[32] = {};
            if (GetEnvironmentVariableA("MGE_TEX_EVICT_FRAMES", e, sizeof(e)) > 0) {
                g_texEvictAgeFrames = (std::uint32_t)std::strtoul(e, nullptr, 10);
            }
            LOG::logline(">> [tex-evict] stale-texture eviction %s (age %u frames; MGE_TEX_EVICT_FRAMES"
                         " overrides, 0 = off)", g_texEvictAgeFrames ? "ON" : "OFF", g_texEvictAgeFrames);
        }
        if (g_texEvictAgeFrames == 0) {
            return;
        }
        static std::uint32_t s_lastPass = 0;
        // QUIET-MOMENT TRIM (VRAM TIERS above): the first produced frame after a load or a menu, over 0.80 of budget.
        const float useFrac = g_lastHostTimings.vramUseFrac;
        const float budgetMB = g_lastHostTimings.vramBudgetMB;
        const bool trim = g_quietEpisode && useFrac >= 0.80f && budgetMB > 0.0f;
        if (g_quietEpisode && !trim) { g_quietEpisode = false; }   // nothing to trim this time
        if (!trim && g_frame - s_lastPass < kTexEvictPeriodFrames) {
            return;
        }
        // A geometry release still queued (or unshipped) means a departed key's host shadow-caster
        // record may still carry its base slot. Its SlotInfo is already gone, so the reference scan
        // below cannot see it: wait until the host has dropped the record.
        if (!g_pendingReleaseSlots.empty() || !g_pendingBlob.empty()) {
            return;
        }
        s_lastPass = g_frame;

        // VRAM PRESSURE (host-reported usage / DXGI budget; tasks/forge-host-ui.md "OBS"). Over budget the driver pages and
        // cheap passes collapse 20-50x (OBS recording took ~0.5 GB of the budget: 106-111%, linearize 0.16 -> 3.4 ms). While
        // pressed, a live part no longer pins a texture nothing has drawn for g_texEvictAgeFrames: it re-resolves by name
        // when it draws again (low-mip placeholder, then the full file streams in). Parts whose shadow caster samples the texture (alpha
        // test, emissive carve) keep their pin, and the age rule still decides what is unused. Hysteresis
        // 0.92 on / 0.85 off.
        static bool s_pressure = false;
        updateVramFull();
        const bool full = g_vramFull;   // >= 0.97: the old 2 s rule; below it the active grid keeps its textures
        {
            const float f = g_lastHostTimings.vramUseFrac;
            const bool was = s_pressure;
            if (!s_pressure && f >= 0.92f) { s_pressure = true; }
            else if (s_pressure && f < 0.85f) { s_pressure = false; }
            if (s_pressure != was) {
                LOG::logline("%s [tex-evict] VRAM pressure %s (use %.0f%% of budget): live parts %s unused textures",
                             s_pressure ? "!!" : ">>", s_pressure ? "ON" : "off", f * 100.0f,
                             s_pressure ? "no longer pin" : "pin again");
            }
        }

        // WHO PINS A TEXTURE: a live part inside Morrowind's ACTIVE grid (the 3x3 around the central
        // cell). The geometry cache keeps a 5x5 (cellGridGone, radius 2) as hysteresis for its own
        // meshes; letting that outer ring pin textures held 50-66 high-res resident against 5-22
        // actually sampled (gridwalk, 2026-09-19). Indoors, or with no grid to read, every live part
        // pins. An outer-ring part is at least a cell from the player, beyond the sun cascades, so its
        // host shadow-caster record cannot be sampling the texture it loses.
        void* dh = MGE::SceneGraph::getDataHandler();
        const bool interior = !dh || MGE::DataHandlerView::currentInteriorCell(dh) != nullptr;
        const std::int32_t gx = dh ? MGE::DataHandlerView::centralGridX(dh) : 0;
        const std::int32_t gy = dh ? MGE::DataHandlerView::centralGridY(dh) : 0;
        constexpr std::int32_t kActiveGridRadius = 1;
        static std::vector<std::uint8_t> s_ref;
        s_ref.assign(IPC::kMaxTextures, 0u);
        for (const auto& kv : g_keySlot) {
            const SlotInfo& si = kv.second;
            const bool pins = (interior || !si.cellKnown
                || (std::abs(si.cellX - gx) <= kActiveGridRadius && std::abs(si.cellY - gy) <= kActiveGridRadius))
                && (!full || si.casterSamples);
            if (!pins) { continue; }
            // Flip slots are >= 0x8000 and never evicted, so the bound drops them too.
            const std::uint32_t held[3] = { si.baseSlot, si.ovSlot, si.paramSlot };
            for (std::uint32_t s : held) {
                if (s != 0 && s < IPC::kMaxTextures) { s_ref[s] = 1u; }
            }
        }

        static std::vector<std::uint8_t> s_gone;
        s_gone.assign(IPC::kMaxTextures, 0u);
        std::uint32_t released = 0, heldStale = 0;
        std::uint64_t bytes = 0;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            if (g_slotName.size() != IPC::kMaxTextures) {
                return;
            }
            const std::uint32_t cap = IPC::kMaxTextures - IPC::kDlReserve;
            // UNDER PRESSURE: OLDEST FIRST, ONLY AS MUCH AS NEEDED (12-14 cell-hop soak: hopping every 4 s kept
            // several cells' textures inside the 600-frame age, 24% of heartbeats over budget). The age floor
            // drops to kPressureAgeFrames, but candidates go least-recently-drawn first and a pass stops at
            // kPressureBytesPerPass, so what was drawn 2 s ago (behind the camera: emission is frustum-limited)
            // goes only when everything older is already gone. vramUseFrac refreshes every 30 host frames, so
            // the loop corrects itself and pressure exits below 0.85.
            // FULL: the old 2 s floor. PRESSURE: 10 s (and the active grid pins, above). TRIM: no floor (the pins
            // protect what the new place draws; the old place's textures are 1 frame old at the first frame back).
            const std::uint32_t ageFloor = trim ? 1u
                                         : full ? std::min(g_texEvictAgeFrames, kPressureAgeFrames)
                                         : s_pressure ? std::min(g_texEvictAgeFrames, kPressureCalmAgeFrames)
                                         : g_texEvictAgeFrames;
            const bool oldestFirst = s_pressure || full || trim;
            // Bytes this pass may release: the trim's need down to 0.78 of budget; FULL twice the pressure pass.
            const std::uint64_t passBytes = trim ? (std::uint64_t)std::max(0.0, ((double)useFrac - 0.78) * budgetMB) << 20
                                          : full ? 2 * kPressureBytesPerPass : kPressureBytesPerPass;
            const std::uint32_t passSlots = (trim || full) ? IPC::kMaxTextures : kMaxTexEvictPerPass;
            static std::vector<std::uint32_t> s_cand;
            s_cand.clear();
            for (std::uint32_t s = 1; s < g_nextTexSlot && s < cap; ++s) {
                if (g_slotName[s].empty()) { continue; }   // already free
                if (g_frame - g_slotLastUsed[s] < ageFloor) { continue; }
                if (s_ref[s]) { ++heldStale; continue; }     // a live part still names it
                if (!s_pressure && !full && !trim && g_gridTexPins.count(g_slotName[s])) { ++heldStale; continue; }   // grid prefetch set
                s_cand.push_back(s);
            }
            if (oldestFirst) {
                std::sort(s_cand.begin(), s_cand.end(),
                          [](std::uint32_t a, std::uint32_t b) { return g_slotLastUsed[a] < g_slotLastUsed[b]; });
            }
            for (std::uint32_t s : s_cand) {
                if (released >= passSlots) { break; }   // next pass
                if (oldestFirst && bytes >= passBytes) { break; }
                const std::uint32_t cold = coldBit(s);   // before the age resets below
                g_evictedAt[g_slotName[s]] = { nowMs(), g_slotBytes[s] };   // churn: is it needed again soon?
                g_texSlot.erase(g_slotName[s]);
                g_slotName[s].clear();
                g_slotLastUsed[s] = 0;
                bytes += g_slotBytes[s];
                g_slotBytes[s] = 0;
                g_texFreeSlots.push_back(s);
                const IPC::TexUploadWire rel{ s | IPC::kTexUploadRelease | cold, 0u, 0u };
                stageTexUpload(rel, nullptr, 0u);   // a failed stage only delays the host's free
                s_gone[s] = 1u;
                ++released;
            }
            g_texEvictions += released;
            g_texEvictedBytes += bytes;
        }
        if (released) { forgetReleasedSlots(s_gone); }
        if (trim) {
            g_quietEpisode = false;
            LOG::logline(">> [tex-evict] quiet-moment trim at %.0f%% of %.0f MB: released %u slots (%.1f MB of DDS), target"
                         " 78%%; %u stale slots held by live parts", useFrac * 100.0f, budgetMB, released,
                         (double)bytes / (1024.0 * 1024.0), heldStale);
        } else if (released) {
            LOG::logline("-- [tex-evict] released %u slots (%.1f MB of DDS); %u stale slots held by"
                         " live parts%s", released, (double)bytes / (1024.0 * 1024.0), heldStale,
                         full ? " [VRAM FULL]" : s_pressure ? " [VRAM pressure]" : "");
        }
        // The churn map only needs the last minute.
        if (g_evictedAt.size() > 4096) {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);   // stageFirstSight reads it under this lock
            const double now = nowMs();
            for (auto it = g_evictedAt.begin(); it != g_evictedAt.end();) {
                it = (now - it->second.ms > kResightWindowMs) ? g_evictedAt.erase(it) : std::next(it);
            }
        }
    }

    // Drain g_pendingBlob to the host in window-sized whole-part chunks. Parts are
    // self-describing (GeomPartWire carries vert/index counts), so we walk part
    // boundaries to never split a part across a chunk. Blocking RPCs — called at
    // present time. Static cost: each part ships once per (key,revision).
    void flushGeometry() {
        // A0 geom-flush sub-buckets: the [hb]/[spike] geom= bucket is this whole
        // function; split it into drain (eviction records) / assign (shared-vec memcpy)
        // / rpc (geomUploadBlocking wait — the host-side turnaround) so an anomalous
        // flush names its component. One [geomflush] line per >=1ms flush.
        const double tFlush0 = nowMs();
        double drainMs = 0.0, assignMs = 0.0, rpcMs = 0.0;
        std::uint32_t chunkCount = 0;
        {
            const double t0 = nowMs();
            drainReleasedSlots();          // resolve evictions → release queue (cheap, unbounded)
            appendBoundedReleaseRecords(); // ship <=kMaxReleasesPerFlush sentinels before the empty check
            enforceColdCap();              // dedup phase 2: after the build, so a load revives first
            appendUnpinRecords();
            drainMs = nowMs() - t0;
        }
        if (!g_geomVec || g_pendingBlob.empty() || g_pendingParts == 0) {
            return;
        }
        // Geometry now ships on the client's DEDICATED geometry IPC channel
        // (geomUploadBlocking → its own Parameters + events), so it no longer contends
        // with the one-at-a-time cull/scene RPCs on the main channel. That contention used
        // to starve this flush at present time and leave exteriors black (the draw list
        // referenced slots whose geometry never shipped). The old isRpcPending() bail —
        // and its clobber hazard — is gone because there is no shared Parameters union to
        // interleave. The host services the geometry channel on its single thread (WFMO),
        // so this upload just waits its turn behind any in-flight cull instead of being
        // skipped, and can never race renderScene.
        const std::uint8_t* const data = g_pendingBlob.data();
        const std::uint32_t total = static_cast<std::uint32_t>(g_pendingBlob.size());

        std::uint32_t off = 0;
        std::uint32_t shippedParts = 0;
        bool corrupt = false;
        // Consecutive failures on the LEADING chunk, surviving across flush calls. Bounded
        // retry: a transient failure retries next flush, but a chunk the host persistently
        // won't take is dropped after kFlushFailLimit attempts — an unbounded retry loop
        // here re-sends 8MB per capture and grows the blob to the load-time bad_alloc
        // (seen live: host miscounted release sentinels → 3376 re-sends of one chunk).
        constexpr std::uint32_t kFlushFailLimit = 8;
        static std::uint32_t s_flushFailStreak = 0;
        while (off < total) {
            std::uint32_t chunkBytes = 0;
            std::uint32_t chunkParts = 0;
            std::uint32_t cursor = off;
            while (cursor < total) {
                IPC::GeomPartWire hdr;
                memcpy(&hdr, data + cursor, sizeof(hdr));
                const std::size_t vStride = (hdr.flags & IPC::kGeomFlagSkinned)
                    ? sizeof(IPC::SkinnedVertexWire)
                    : (hdr.flags & IPC::kGeomFlagMultiMap)
                        ? sizeof(IPC::GeomVertexWireMM) : sizeof(IPC::GeomVertexWire);
                const std::uint32_t partSize = static_cast<std::uint32_t>(
                    sizeof(IPC::GeomPartWire)
                    + (std::uint64_t)hdr.vertexCount * vStride
                    + (std::uint64_t)hdr.indexCount * sizeof(std::uint16_t)
                    + hdr.uvAnimBytes);   // NiUVController key track (0 for most parts)
                if (chunkBytes != 0 && chunkBytes + partSize > kGeomChunkCap) {
                    break;  // close this chunk on a part boundary
                }
                chunkBytes += partSize;
                ++chunkParts;
                cursor += partSize;
            }
            if (chunkParts == 0) {
                // Single part exceeds the window — impossible for real content (uint16 indices
                // cap a part at ~4.3MB < 8MB window), so this means a corrupt header. The blob
                // is unparseable from here — drop it all, loudly.
                LOG::logline("!! [seam] geometry part exceeds chunk cap at offset %u/%u — dropping %u remaining bytes",
                             off, total, total - off);
                corrupt = true;
                break;
            }

            const double tAssign0 = nowMs();
            const bool assigned = g_geomVec->assign_bytes(data + off, chunkBytes);
            assignMs += nowMs() - tAssign0;
            if (!assigned) {
                if (++s_flushFailStreak >= kFlushFailLimit) {
                    LOG::logline("!! [seam] geometry chunk assign_bytes failed %u times — DROPPING chunk (%u bytes, %u parts)",
                                 s_flushFailStreak, chunkBytes, chunkParts);
                    s_flushFailStreak = 0;
                    shippedParts += chunkParts;   // gone either way — keep the parts count in sync
                    off = cursor;
                    continue;
                }
                LOG::logline("!! [seam] geometry chunk assign_bytes failed (%u bytes) — keeping %u bytes for retry",
                             chunkBytes, total - off);
                break;
            }
            // Blocking upload. With the dynamic-VB ring the host side is now a cheap memcpy
            // (animated re-uploads) or a one-time static build, so blocking no longer carries
            // the old recreate+fence cost — and it keeps the present pipeline simple (async
            // kickoff was reverted: it cost the framerate cap without helping the steady state).
            std::uint32_t uploaded = 0;
            const double tRpc0 = nowMs();
            bool rpcOk;
            {
                MGE_ZoneScopedN("Forge geomUpload RPC");
                rpcOk = g_client->geomUploadBlocking(g_geomVec->id(), chunkParts, chunkBytes, &uploaded);
            }
            rpcMs += nowMs() - tRpc0;
            ++chunkCount;
            if (!rpcOk) {
                // Transient (async-window refusal / lost RPC): keep this chunk onward and let
                // the next flush retry — slots are idempotent, a re-send just rebuilds. The
                // old clear-anyway lost the geometry FOREVER (revs were already stamped).
                // Bounded (kFlushFailLimit): a chunk the host persistently rejects gets
                // dropped, not re-sent every capture until the blob re-creates the bad_alloc.
                if (++s_flushFailStreak >= kFlushFailLimit) {
                    LOG::logline("!! [seam] geomUpload built %u/%u parts %u times running — DROPPING chunk (%u bytes)",
                                 uploaded, chunkParts, s_flushFailStreak, chunkBytes);
                    s_flushFailStreak = 0;
                    shippedParts += chunkParts;   // gone either way — keep the parts count in sync
                    off = cursor;
                    continue;
                }
                LOG::logline("!! [seam] geomUpload RPC built %u/%u parts — keeping %u bytes for retry",
                             uploaded, chunkParts, total - off);
                break;
            }
            s_flushFailStreak = 0;
            shippedParts += chunkParts;
            off = cursor;
        }

        if (corrupt || off >= total) {
            g_pendingBlob.clear();
            g_pendingParts = 0;
        } else if (off > 0) {
            g_pendingBlob.erase(g_pendingBlob.begin(), g_pendingBlob.begin() + off);
            g_pendingParts = (shippedParts < g_pendingParts) ? (g_pendingParts - shippedParts) : 0;
        }

        const double flushMs = nowMs() - tFlush0;
        if (flushMs >= 1.0) {
            // window= the share appended by the post-load window walk (off-screen captures) since
            // the last flush; the rest is this frame's draws + releases (tasks/forge-crossing-frame.md P0).
            LOG::logline("-- [geomflush] %.2fms parts=%u bytes=%uKB chunks=%u drain=%.2f assign=%.2f rpc=%.2f window=%u/%lluKB",
                         flushMs, shippedParts, total >> 10, chunkCount, drainMs, assignMs, rpcMs,
                         g_windowParts, (unsigned long long)(g_windowBytes >> 10));
        }
        g_windowParts = 0;
        g_windowBytes = 0;
    }

    // Mid-walk drain (see kPendingFlushBytes): called by the capture functions before they
    // append, so the staging blob's peak stays bounded on cell-load bursts instead of
    // accumulating the whole cell until present time. The walk runs inside the async
    // RenderFrame window (host frame overlaps MW scene 0), where geomUploadBlocking REFUSES
    // — so first close the window early (renderSceneFinish now, composite consumes the
    // stored result). Costs that frame's overlap; load-burst frames only.
    void drainPendingIfFull() {
        if (g_pendingBlob.size() < kPendingFlushBytes) {
            return;
        }
        // Load-burst escape hatch out of the client-private half: this drains to shared memory
        // mid-build, so it needs the same release as the flush below (see gateOnPrevFinish).
        gateOnPrevFinish("drain");
        RenderProcess::kaReclaim();
        if (g_kick.rpcPending) {
            g_kick.rpcPending       = false;
            g_kick.rpcEarlyFinished = true;
            g_kick.earlyHostMs      = 0.0;
            g_kick.earlyHostTimings = {};
            g_kick.earlyFenceValue  = 0;
            g_kick.earlyRtSlot      = 0;
            g_kick.earlyOk          = g_client->renderSceneFinish(&g_kick.earlyHostMs,
                                                                  &g_kick.earlyHostTimings,
                                                                  &g_kick.earlyFenceValue,
                                                                  &g_kick.earlyRtSlot);
            g_kick.tEarlyFinish     = nowMs();
        }
        LOG::logline("-- [seam] geometry staging at %u KB mid-walk — draining to host",
                     static_cast<unsigned>(g_pendingBlob.size() >> 10));
        flushGeometry();
        // Failsafe: if flushes keep failing (host gone), the retry-kept blob would grow
        // right back to the ~1GB bad_alloc this drain exists to prevent. Cap it loudly.
        constexpr std::size_t kPendingAbandonBytes = 8 * kPendingFlushBytes;   // 256 MB
        if (g_pendingBlob.size() >= kPendingAbandonBytes) {
            LOG::logline("!! [seam] geometry staging still %u KB after drain — host unreachable, ABANDONING blob",
                         static_cast<unsigned>(g_pendingBlob.size() >> 10));
            g_pendingBlob.clear();
            g_pendingBlob.shrink_to_fit();
            g_pendingParts = 0;
        }
    }

    // Gather this frame's visible opaque parts into g_drawScratch as DrawItemWire[]:
    // each is the part's host slot + its current world transform. Source is the cache's
    // current-frame frustum-visible key set (built in renderStage0); only keys we've
    // assigned a host slot (uploaded, non-skinned, non-landscape) are included. Returns
    // the packed item count (0 if nothing to draw / scene path unavailable).
    // Resolve a bindless texture slot through a SlotInfo cache field (see SlotInfo).
    // Fast path = pointer-identity + epoch check, no string normalize/hash. The
    // LRU age refresh matches what resolveTextureSlot's memoized path would do.
    // Where a part was last emitted, for evictStaleTextures' active-grid hold. Same derivation as the
    // geometry cache's cellGridGone (world translation / 8192), so both agree on a part's cell.
    inline void stampSlotCell(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e) {
        si.cellX = (std::int32_t)std::floor(e.worldTransformD3D[12] / 8192.0f);
        si.cellY = (std::int32_t)std::floor(e.worldTransformD3D[13] / 8192.0f);
        si.cellKnown = true;
        si.casterSamples = e.alphaTest
            || std::max(e.matEmissive[0], std::max(e.matEmissive[1], e.matEmissive[2])) > 0.01f;
    }

    std::uint32_t resolveCachedSlot(const char* name, const char*& namePtr,
                                    std::uint32_t& slotVal, std::uint32_t& slotEpoch) {
        if (name == namePtr && slotEpoch == g_texEpoch) {
            // isFlipSlot is NOT optional here. A flip-book frame resolves to an ENCODED array slot
            // (bucket<<16|layer), not an index into the LRU range, so subscripting g_slotLastUsed
            // with it runs ~0x8000 elements (~128 KB) past the end. resolveTextureSlot's memoized
            // return guards exactly this (:1452); this fast path — which is the one that actually
            // runs, every frame, once a name is cached — did not. The stray store lands in whatever
            // the allocator put after the vector, so the crash surfaces LATER and ELSEWHERE: the
            // reported one was an access violation inside g_texSlot's own node insert, on the
            // produce worker, with a garbage list pointer. Array-backed textures are resident for
            // the session and never recycled, so they have no LRU age to refresh.
            if (slotVal != 0 && !IPC::isFlipSlot(slotVal)) { g_slotLastUsed[slotVal] = g_frame; }
            return slotVal;
        }
        slotVal = resolveTextureSlot(name);
        namePtr = name;
        slotEpoch = g_texEpoch;
        return slotVal;
    }

    // PBR param map for a draw's base texture: <base>_paramh.dds beside it (texturematcher's
    // Morrowind export, tasks/forge-pbr-materials.md), else <base>_paramh_np.dds — the variant
    // authored for "no parallax", whose height is still valid for the gradient, which is all this
    // path reads. 0 = the base has no param map, which is the COMMON case and must stay cheap: the
    // miss is cached twice, in g_texSlot (name -> 0, never recycled) and here per key, so a
    // texture without one costs one pointer compare per frame after its first sight.
    //
    // Deliberately client-side: the client already reads every texture's bytes and ships them
    // (TexUploadWire carries the DDS inline), so the host needs no filesystem knowledge at all.
    std::uint32_t resolveParamSlot(const char* baseName, std::uint32_t baseSlot, SlotInfo& si) {
        // Nothing to pair: textureless, a cached miss on the base, or a flip-book frame (an
        // animated base has no single companion file).
        if (!baseName || baseSlot == 0 || IPC::isFlipSlot(baseSlot)) { return 0; }
        if (baseName == si.paramNamePtr && si.paramEpoch == g_texEpoch) {
            // Same LRU refresh as resolveCachedSlot's fast path: the param map is referenced
            // every frame its draw is, so it ages exactly as its base does and is never recycled
            // out from under a draw that still names it.
            if (si.paramSlot != 0) { g_slotLastUsed[si.paramSlot] = g_frame; }
            return si.paramSlot;
        }
        std::string stem = normalizeTextureName(baseName);
        const std::size_t dot = stem.find_last_of('.');
        const std::size_t sep = stem.find_last_of('\\');
        if (dot != std::string::npos && (sep == std::string::npos || dot > sep)) { stem.erase(dot); }
        std::uint32_t slot = 0;
        if (!stem.empty()) {
            slot = resolveTextureSlotEx((stem + "_paramh.dds").c_str(), true, true);
            if (slot == 0) { slot = resolveTextureSlotEx((stem + "_paramh_np.dds").c_str(), true, true); }
        }
        si.paramNamePtr = baseName;
        si.paramSlot    = slot;
        si.paramEpoch   = g_texEpoch;   // AFTER resolving: a recycle inside it bumps the epoch
        return slot;
    }

    // Emit one STATIC opaque draw (pre-filtered by buildGeometryDrawLists — the
    // per-entry filter rationale lives there). Mirrors the PROVEN D3D9 cache color
    // pass's per-entry packing (drawEntry in rendercachedcolor.cpp) so the Forge
    // draw list draws the same set. Terrain draws too (near worldLandscapeRoot
    // patches; flat-shaded geometry).
    // TEMP normal-flip diagnostic (remove after triage): one-shot per (name,tag) dump of the world
    // 3x3 determinant sign. Negative det = MIRRORED placement — mul((float3x3)world, N) then flips
    // the normal relative to the surface (green<->purple in F12 mode 8), which mis-lights the shape.
    // Called from BOTH the opaque (STATIC) and sorted-alpha (ALPHA) emit so a wall's sign can be
    // compared directly to a tapestry's.
    // THREAD SAFETY FOR BOTH PROBES BELOW. The emit helpers run on the produce worker AND on the
    // main thread (that is why resolveTextureSlot holds g_texResidencyMx at all), so a `static`
    // container inside one of them is shared mutable state. Unsynchronized, it corrupts the heap
    // under cell-change churn — when the set of names turns over fastest — and the access violation
    // then lands somewhere else entirely, on whichever thread next touches the damaged block.
    // Each probe is ARMED until it has said everything it has to say; the lock is taken only while
    // armed, so once disarmed a call is one relaxed atomic load and a predicted branch.
    std::mutex            g_diagProbeMx;
    std::atomic<bool>     g_normDiagArmed{true};
    std::atomic<bool>     g_texCensusArmed{true};

    void diagWorldDet(const char* tag, const char* name, const float* w) {
        if (!g_normDiagArmed.load(std::memory_order_relaxed)) { return; }
        static std::unordered_set<std::string> s_seen;
        std::string key = std::string(tag) + "|" + (name ? name : "(null)");
        std::lock_guard<std::mutex> lk(g_diagProbeMx);
        if (!s_seen.insert(key).second) { return; }
        if (s_seen.size() >= 128) { g_normDiagArmed.store(false, std::memory_order_relaxed); }
        const float det = w[0] * (w[5]*w[10] - w[6]*w[9])
                        - w[1] * (w[4]*w[10] - w[6]*w[8])
                        + w[2] * (w[4]*w[9]  - w[5]*w[8]);
        LOG::logline(">> [norm-diag] %s %s det=%.3f %s", tag, name ? name : "(null)",
                     det, det < 0.0f ? "MIRRORED" : "normal");
    }

    // WHITE-TEXTURE TRIAGE (TEMP): a census of what each draw path actually SHIPS as its bindless
    // slot. resolveTextureSlot only speaks up on its loud failures (not found / too large /
    // thrashing); a draw can still reach the host with slot 0 = host default white through routes
    // that say nothing at all — a null or empty texture name, a name-gated call site that never
    // asks the resolver, or a cached SlotInfo holding a stale 0. This prints one line per unique
    // (path, name, slot) triple and then switches itself off, so the steady-state cost on the
    // produce path is one predicted branch. A name that reappears under a DIFFERENT slot prints
    // again, which is exactly the LRU-recycle signal. Pairs with the host's "referenced slot(s)
    // still DEFAULT WHITE" line: this side maps name -> slot, that side maps slot -> white.
    void diagTexSlot(const char* tag, const char* name, std::uint32_t slot, bool hasD3D, bool glow) {
        if (!g_texCensusArmed.load(std::memory_order_relaxed)) { return; }
        static std::unordered_set<std::string> s_seen;
        std::string key = std::string(tag) + "|" + (name ? name : "(null)") + "|" + std::to_string(slot);
        std::lock_guard<std::mutex> lk(g_diagProbeMx);
        if (!s_seen.insert(key).second) { return; }
        if (s_seen.size() >= 600) { g_texCensusArmed.store(false, std::memory_order_relaxed); }
        LOG::logline(">> [tex-census] %-5s slot=%-4u d3d=%d glow=%d %s", tag, slot,
                     hasD3D ? 1 : 0, glow ? 1 : 0, name ? name : "(null)");
    }

    // NIF FOG_MAP overlays (ipc/fogmapwire.h). emitStaticDraw notes each fog-mapped main-pass shape here;
    // the alpha merge turns them into overlay candidates sorted with the rest of the blended set. The
    // table holds one camera-relative world projection per distinct effect, built lazily at emit and
    // shipped with the payload (same lifecycle as g_alphaScratch: reset at the build, read at the kick).
    struct FogCand { SlotInfo* si; const MGE::GeometryCache::CachedGeometry* e; };
    std::vector<FogCand> g_fogCands;
    IPC::FogMapWire g_fogMapTable[IPC::kFogMapMax];
    const void*     g_fogMapFx[IPC::kFogMapMax];
    std::uint32_t   g_fogMapTex[IPC::kFogMapMax];
    std::uint32_t   g_fogMapClamp[IPC::kFogMapMax];
    std::uint32_t   g_fogMapCount = 0;

    // 1-based table index for this effect (0 = table full). MW refreshes the effect's world projection
    // (NiTextureEffect 0xD8 rows, 0xFC translation: uv = M * P_world + t) every update, so reading it
    // per frame follows the animated 'Effect' node exactly. The build eye folds into t so the host can
    // apply the rows to its camera-relative WorldPos (P_world = P_rel + eye).
    std::uint32_t fogMapIndex(const void* fx) {
        for (std::uint32_t i = 0; i < g_fogMapCount; ++i) { if (g_fogMapFx[i] == fx) { return i + 1; } }
        if (g_fogMapCount >= IPC::kFogMapMax) { return 0; }
        float rows[2][4]; unsigned clamp = 3u; const char* tex = nullptr;
        MGE::GeometryCache::fogMapRead(fx, rows, clamp, tex);
        const double* eye = MGE::ExactPos::eye();
        IPC::FogMapWire& w = g_fogMapTable[g_fogMapCount];
        for (int r = 0; r < 2; ++r) {
            float* row = (r == 0) ? w.uRow : w.vRow;
            row[0] = rows[r][0]; row[1] = rows[r][1]; row[2] = rows[r][2];
            row[3] = (float)((double)rows[r][3] + rows[r][0] * eye[0] + rows[r][1] * eye[1] + rows[r][2] * eye[2]);
        }
        g_fogMapFx[g_fogMapCount]    = fx;
        g_fogMapTex[g_fogMapCount]   = tex ? resolveTextureSlot(tex) : 0u;
        g_fogMapClamp[g_fogMapCount] = clamp;
        return ++g_fogMapCount;
    }

    // The overlay itself: the SAME mesh slot and world as the shape's opaque draw, MW's second pass —
    // the effect's texture at the projected UV, SRCALPHA/INVSRCALPHA, no vertex colour, white material.
    // The host's alpha.frag takes the fog-map branch on stageCount's marker.
    void emitFogMapDraw(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e, std::uint32_t& count) {
            const std::uint32_t fi = fogMapIndex(e.fogMap);
            if (fi == 0u) { return; }
            IPC::AlphaDrawWire item;
            item.slot      = si.slot;
            item.texIndex  = g_fogMapTex[fi - 1];
            item.srcBlend  = 5u;   // D3DBLEND_SRCALPHA
            item.destBlend = 6u;   // D3DBLEND_INVSRCALPHA
            item.alphaRef  = 0.0f;
            item.clampMode = g_fogMapClamp[fi - 1];
            for (int k = 0; k < 3; ++k) {
                item.matDiffuse[k] = item.matAmbient[k] = item.matEmissive[k] = 1.0f;
                item.emissiveGain[k] = 1.0f;
            }
            item.matAlpha   = 1.0f;
            item.vColSource = 0u;
            memcpy(item.world, e.worldTransformD3D, 16 * sizeof(float));
            shipEntryT(&item.world[12], e);
            item.vertexBase = item.indexBase = item.indexCount = 0;
            item.cullFlags  = (e.twoSided ? IPC::kAlphaCullTwoSided : 0u) | (e.mirrored ? IPC::kAlphaCullMirrored : 0u);
            item.stageCount = IPC::kAlphaFogMapFlag | (fi - 1u);
            item.stages[0] = item.stages[1] = item.stages[2] = 0;
            const std::size_t at = g_alphaScratch.size();
            g_alphaScratch.resize(at + sizeof(item));
            memcpy(g_alphaScratch.data() + at, &item, sizeof(item));
            ++count;
    }

    // FP1a: `dst` defaults to the main-pass scratch; buildFPDrawLists redirects the
    // identical packing into the FP scratch (same wire format, different host pass).
    void emitStaticDraw(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e,
                        std::uint32_t& count, std::vector<std::uint8_t>& dst = g_drawScratch,
                        std::uint32_t portalFlags = 0) {
            IPC::DrawItemWire item;
            item.slot = si.slot;
            stampSlotCell(si, e);
            diagWorldDet("STATIC", e.textureName, e.worldTransformD3D);
            // Textureless visual (e.textureName null) → slot 0 = host default white; resolveCachedSlot
            // would std::string(nullptr) on the name lookup, so short-circuit it.
            item.texIndex = e.textureName
                ? resolveCachedSlot(e.textureName, si.baseNamePtr, si.baseSlot, si.baseEpoch) : 0u;
            diagTexSlot("STAT", e.textureName, item.texIndex, e.d3dTexture != nullptr, e.enchantGlow);
            // Terrain DECAL_1 overlay (second land texture). resolveTextureSlot ships its DDS
            // bytes the same way as the base map. Non-landscape / single-texture draws get 0,
            // which gates the frag's splat off → byte-for-byte unchanged.
            item.overlayTexIndex = (e.isLandscape && e.d3dOverlay && e.overlayTextureName)
                ? resolveCachedSlot(e.overlayTextureName, si.ovNamePtr, si.ovSlot, si.ovEpoch) : 0u;
            // PBR param map of the base texture (0 = none → the host shades it exactly as before).
            item.paramTexIndex = resolveParamSlot(e.textureName, item.texIndex, si);
            item.alphaRef = e.alphaTest ? e.alphaRef : 0.0f;     // alpha-test cutout (0 = no test)
            // MW's per-map texture address mode, plus the enchanted-item glow bit riding this
            // lane's spare bits (see IPC::kTexFlagEnchantGlow — one decode, in packTexAlpha).
            item.clampMode = e.baseClamp | (e.enchantGlow ? IPC::kTexFlagEnchantGlow : 0u);
            // Tier 2b material: ship the captured MaterialProperty colours + the vertex-colour
            // routing, replicating buildCacheReflectionState/buildCacheMainState EXACTLY. useVCol
            // = mesh has colours AND its VertexColorProperty says to use them (else real material
            // colours get white-washed); when off we send vColSource 0 so the frag uses the
            // constant material (vertexMaterialNone), ignoring the VB's colour slot.
            item.matDiffuse[0]  = e.matDiffuse[0];  item.matDiffuse[1]  = e.matDiffuse[1];  item.matDiffuse[2]  = e.matDiffuse[2];
            item.matAmbient[0]  = e.matAmbient[0];  item.matAmbient[1]  = e.matAmbient[1];  item.matAmbient[2]  = e.matAmbient[2];
            // The AUTHORED emissive rides its own lane and gets decodeAuthored() on the host;
            // the flux/area GAIN rides its own and deliberately does not. See emissiveForDraw.
            item.matEmissive[0] = e.matEmissive[0];  item.matEmissive[1] = e.matEmissive[1];  item.matEmissive[2] = e.matEmissive[2];
            MGE::GeometryCache::emissiveForDraw(e, item.emissiveGain);
            item.vColSource = (e.hasVertexColor && e.vColSource != 0) ? e.vColSource : 0u;
            if (item.vColSource == 2u) { item.matAmbient[0] = item.matAmbient[1] = item.matAmbient[2] = e.vcolRef; }   // VERTEX-COLOUR SPLIT ref (MW never reads ambient on DiffAmb)
            // C4d shadow-caster category: LIVE (NPC/creature parts + held equipment,
            // activators, doors) → the host's dynamic shadow tile, not the cached statics.
            // …plus the stencil-portal role (IPC::kDrawPortalMask): 0 for every ordinary draw, so
            // the host's classify sees no change until a portal is actually on screen.
            item.casterFlags = (e.isLive ? IPC::kDrawCasterLive : 0u)
                             | (e.animated ? IPC::kDrawCasterAnimated : 0u)
                             | (e.isActorPart ? IPC::kDrawActorPart : 0u)
                             | (e.isClutter ? IPC::kDrawClutter : 0u)
                             | (e.isFlora ? IPC::kDrawFlora : 0u)
                             | portalFlags
                             | (g_emitOffView ? IPC::kDrawOffView : 0u);   // FP2 off-view tail
            memcpy(item.world, e.worldTransformD3D, 16 * sizeof(float));
            // CAMERA-RELATIVE rendering: subtract the camera world position from the world
            // translation so vertices reach the shader near the origin. At MW's exterior
            // coordinates (|eye| ~150k) absolute world positions quantise to ~0.01-0.1 units
            // in float32, and the combined viewProj's per-vertex cancellation then produces
            // orientation-dependent stretching. Shifting world + viewProj + lights + eyePos by
            // -eye keeps all vertex math small/precise. (viewProj is built translation-free below.)
            // Far from the origin the eye and the translation are each exact in double (ExactPos).
            shipEntryT(&item.world[12], e);
            // F12 diagnostic: displace each object by a deterministic per-slot vector. The
            // world matrix is row-major D3DX (translation in m[12..14]); a fixed offset per
            // slot means duplicates of one object (same or different slot) appear as two
            // separated copies. Hash the slot to a pseudo-random ±range.
            if (g_debugMode == 2) {
                const std::uint32_t s = si.slot;
                std::uint32_t h = s * 2654435761u;        // Knuth multiplicative hash
                auto axis = [&](std::uint32_t shift) {
                    std::uint32_t v = (h >> shift) & 0x3FF;   // 10 bits
                    return (static_cast<float>(v) / 1023.0f - 0.5f) * 100.0f;  // ±50 units
                };
                item.world[12] += axis(0);
                item.world[13] += axis(10);
                item.world[14] += axis(20);
            }
            const std::size_t at = dst.size();
            dst.resize(at + sizeof(item));
            memcpy(dst.data() + at, &item, sizeof(item));
            if (isPlayerOwned(e) && &dst == &g_drawScratch) {
                g_playerPatch.push_back({ 0, (std::uint32_t)(at + offsetof(IPC::DrawItemWire, world)
                                                                + 12 * sizeof(float)), 1 });
            }
            // A NIF fog map reaches this shape: its overlay joins the sorted alpha list (main pass only —
            // the probe/FP scratches have no alpha stage of their own for it, and a portal role is not a view).
            if (e.fogMap && &dst == &g_drawScratch && portalFlags == 0u) { g_fogCands.push_back({ &si, &e }); }
            ++count;
    }

    // M-Skinning: emit one visible SKINNED part into g_skinnedScratch as
    // [SkinnedDrawWire][palette] (pre-filtered by buildGeometryDrawLists; skinned
    // keys are EXCLUDED from the static list — stride-44 VB + GPU palette pipeline).
    // There is no per-draw world transform — the bone palette (read fresh from the
    // cache entry each frame, that IS the animation) is world-space.
    void emitSkinnedDraw(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e,
                         std::uint32_t& count, std::vector<std::uint8_t>& dst = g_skinnedScratch) {
            // Only GPU-skinnable parts: a built skinned VB, bones within the palette cap,
            // and a current bone palette of the expected size.
            if (e.skinnedUnsupported || e.numBones == 0) {
                return;
            }
            stampSlotCell(si, e);
            if (e.bonePalette.size() < (std::size_t)e.numBones * 16) {
                return;   // palette not yet built this frame
            }

            IPC::SkinnedDrawWire item;
            item.slot     = si.slot;
            item.numBones = e.numBones;
            item.mirror   = e.mirrored ? 1u : 0u;
            item.texIndex = resolveCachedSlot(e.textureName, si.baseNamePtr, si.baseSlot, si.baseEpoch);
            diagTexSlot("SKIN", e.textureName, item.texIndex, e.d3dTexture != nullptr, e.enchantGlow);
            item.alphaRef = e.alphaTest ? e.alphaRef : 0.0f;     // alpha-test cutout (0 = no test)
            // Address mode + the enchanted-item glow bit (IPC::kTexFlagEnchantGlow). Skinned parts
            // are how ENCHANTED ARMOUR AND CLOTHING glow — they are body parts, not rigid props.
            item.clampMode = e.baseClamp | (e.enchantGlow ? IPC::kTexFlagEnchantGlow : 0u);
            // Alpha-BLEND state. dispatch() still routes every skinned entry here — a blended
            // skinned part needs the bone palette that only this list carries — so the blend is a
            // TAG, not a re-route: the host packs it in every walk exactly as before and moves only
            // its draw into the alpha stage. Ghosts and hair/mane cards live entirely in this flag.
            // alphaTest rides its OWN bit rather than being inferred from alphaRef != 0: MW lets a
            // cutout test at ref 0 (GREATER 0 = drop only fully transparent texels), and the velk's
            // mane does exactly that, so alphaRef alone reports it as untested. The host uses these
            // two to tell a solid-body-that-fades from a card whose texture alpha carves it.
            item.blendFlags = (e.blendEnable  ? IPC::kSkinFlagBlended   : 0u)
                            | (e.twoSided     ? IPC::kSkinFlagTwoSided  : 0u)
                            | (e.alphaTest    ? IPC::kSkinFlagAlphaTest : 0u)
                            | (e.alphaAnimated? IPC::kSkinFlagAlphaAnim : 0u)
                            | (g_emitOffView  ? IPC::kSkinFlagOffView   : 0u);   // FP2 off-view tail
            item.matAlpha   = e.matDiffuse[3];   // FFE per-draw fade (same source as emitAlphaDraw)
            item.srcBlend   = e.srcBlend;
            item.destBlend  = e.destBlend;
            // Glow map (MW's ADD stage). Skinned vertices carry UV set 0 only, so a glow on another
            // set is left out rather than sampled with the wrong coordinates. Resolved per frame like
            // the multi-map stages: a flip book can rebind it (refreshAnimatedTexture).
            item.glowIndex  = 0u;
            if (e.glowTextureName && e.glowUV == 0u) {
                const std::uint32_t g = resolveTextureSlot(e.glowTextureName);
                if (g != 0u) item.glowIndex = (g & 0xFFFFu) | ((std::uint32_t)(e.glowClamp & 3u) << 16);
            }
            // Sort key: BONE 0's world translation, eye-relative, along the view forward. Read
            // BEFORE the camera-relative shift below (the shift subtracts the same eyePos, so the
            // key would be identical either way — taking it here keeps it independent of that).
            {
                const float bx = e.bonePalette[12] - DistantLand::eyePos.x;
                const float by = e.bonePalette[13] - DistantLand::eyePos.y;
                const float bz = e.bonePalette[14] - DistantLand::eyePos.z;
                item.viewDepth = bx * DistantLand::mwView._13
                               + by * DistantLand::mwView._23
                               + bz * DistantLand::mwView._33;
            }

            const std::size_t paletteBytes = (std::size_t)e.numBones * 64;  // numBones * 16 floats
            const std::size_t at = dst.size();
            dst.resize(at + sizeof(item) + paletteBytes);
            std::uint8_t* out = dst.data() + at;
            memcpy(out, &item, sizeof(item));                  out += sizeof(item);
            memcpy(out, e.bonePalette.data(), paletteBytes);
            // CAMERA-RELATIVE: the bone palette is world-space; shift each bone matrix's
            // translation by -eye so the skinned vertices land near the origin, consistent
            // with the translation-free viewProj + shifted lights (see buildDrawList).
            // ExactPos kSkinned ships each bone's exact double translation instead (bonePaletteT,
            // filled beside the palette by buildBonePalette); mode 0 is the old float subtraction.
            {
                float* pal = reinterpret_cast<float*>(out);
                const bool haveExact = e.bonePaletteT.size() >= (std::size_t)e.numBones * 3;
                const bool useExact = haveExact && MGE::ExactPos::on(MGE::ExactPos::kSkinned);
                for (std::uint32_t b = 0; b < e.numBones; ++b) {
                    const double* exactT = haveExact ? &e.bonePaletteT[b * 3] : nullptr;
                    MGE::ExactPos::rel(&pal[b * 16 + 12], &e.bonePalette[b * 16 + 12], exactT, useExact);
                    if (haveExact) {
                        MGE::ExactPos::noteShipped(MGE::ExactPos::kShipSkinned, e.isFP,
                                                   &pal[b * 16 + 12], exactT);
                    }
                }
            }
            // The palette IS this part's transform, so the whole palette carries the player's
            // motion — every bone, not just the root.
            if (isPlayerOwned(e) && &dst == &g_skinnedScratch) {
                g_playerPatch.push_back({ 1, (std::uint32_t)(at + sizeof(item) + 12 * sizeof(float)),
                                          e.numBones });
            }
            ++count;
    }

    // Tier 4 multi-map: emit one visible STATIC multi-map part (dark/detail/glow
    // siblings) into g_multiMapScratch as a MultiMapDrawWire (pre-filtered by
    // buildGeometryDrawLists; multi-map keys are EXCLUDED from the static list —
    // wide stride-60 VB + multimap pipeline). The ORDERED stage list is built here
    // on the CLIENT, replicating rendercachedcolor.cpp::buildCacheStages EXACTLY
    // (present maps pushed with their op + UV set, stable-sorted by texCoordSet
    // ascending — MW assigns the D3D stage index = texCoordSet, not the map slot).
    // Stage textures resolve through resolveTextureSlot directly (multi-map items
    // are rare — a handful per frame — not worth SlotInfo fields for 4 maps).
    // FP1e: `dst` defaults to the main-pass scratch; buildFPFrame redirects the identical
    // packing into the FP multi-map scratch (same wire format, drawn by the host FP pass) —
    // the same redirection emitStaticDraw/emitSkinnedDraw/emitAlphaDraw already take.
    void emitMultiMapDraw(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e,
                          std::uint32_t& count, std::vector<std::uint8_t>& dst = g_multiMapScratch,
                          bool blended = false) {
            // Build the ordered stage list, replicating buildCacheStages. A present map is usable
            // only if the wide VB carries the UV set it samples (uv < uvSetCount) — cacheMapActive.
            // Base is pushed unconditionally (e.d3dTexture); the others gated by cacheMapActive.
            // clamp rides PER STAGE: each NiTexturingProperty::Map has its own address mode, so a
            // glow map can clamp over a base map that wraps. It follows the map through the sort.
            struct Stage { const char* name; std::uint8_t uv; std::uint32_t op; std::uint8_t clamp; };
            Stage st[4];
            int ns = 0;
            st[ns++] = { e.textureName, e.baseUV, IPC::kMMOpBase, e.baseClamp };
            if (hasDarkTex(e)   && e.darkUV   < e.uvSetCount) st[ns++] = { e.darkTextureName,   e.darkUV,   IPC::kMMOpMod,   e.darkClamp };
            if (hasDetailTex(e) && e.detailUV < e.uvSetCount) st[ns++] = { e.detailTextureName, e.detailUV, IPC::kMMOpMod2X, e.detailClamp };
            if (hasGlowTex(e)   && e.glowUV   < e.uvSetCount) st[ns++] = { e.glowTextureName,   e.glowUV,   IPC::kMMOpAdd,   e.glowClamp };
            // Stable insertion sort by UV ascending (<=4 stages; keeps slot order on ties).
            for (int a = 1; a < ns; ++a) {
                Stage tmp = st[a];
                int b = a - 1;
                while (b >= 0 && st[b].uv > tmp.uv) { st[b + 1] = st[b]; --b; }
                st[b + 1] = tmp;
            }

            IPC::MultiMapDrawWire item = {};
            item.slot = si.slot;
            memcpy(item.world, e.worldTransformD3D, 16 * sizeof(float));
            // CAMERA-RELATIVE: shift translation by -eye (see emitStaticDraw).
            shipEntryT(&item.world[12], e);
            item.matDiffuse[0]  = e.matDiffuse[0];  item.matDiffuse[1]  = e.matDiffuse[1];  item.matDiffuse[2]  = e.matDiffuse[2];
            item.matAmbient[0]  = e.matAmbient[0];  item.matAmbient[1]  = e.matAmbient[1];  item.matAmbient[2]  = e.matAmbient[2];
            // The AUTHORED emissive rides its own lane and gets decodeAuthored() on the host;
            // the flux/area GAIN rides its own and deliberately does not. See emissiveForDraw.
            item.matEmissive[0] = e.matEmissive[0];  item.matEmissive[1] = e.matEmissive[1];  item.matEmissive[2] = e.matEmissive[2];
            MGE::GeometryCache::emissiveForDraw(e, item.emissiveGain);
            item.vColSource = (e.hasVertexColor && e.vColSource != 0) ? e.vColSource : 0u;
            if (item.vColSource == 2u) { item.matAmbient[0] = item.matAmbient[1] = item.matAmbient[2] = e.vcolRef; }   // VERTEX-COLOUR SPLIT ref (MW never reads ambient on DiffAmb)
            item.alphaRef   = e.alphaTest ? e.alphaRef : 0.0f;   // base-stage alpha test
            item.stageCount = (std::uint32_t)ns;
            item.drawFlags  = (blended ? IPC::kMMDrawFlagBlended : 0u)   // Route C: alpha-stage blend draw
                            | (e.enchantGlow ? IPC::kMMDrawFlagEnchantGlow : 0u)
                            | (e.isActorPart ? IPC::kMMDrawFlagActorPart : 0u)
                            | (e.isClutter ? IPC::kMMDrawFlagClutter : 0u)
                            | (e.isFlora ? IPC::kMMDrawFlagFlora : 0u)
                            | (g_emitOffView ? IPC::kMMDrawFlagOffView : 0u)    // FP2 off-view tail
                            // Route C blend pair + cull, as emitAlphaDraw ships them on AlphaDrawWire.
                            | ((blended && e.srcBlend == 5u /*SRCALPHA*/ && e.destBlend == 2u /*ONE*/)
                                   ? IPC::kMMDrawFlagAdditive : 0u)
                            | ((blended && e.twoSided) ? IPC::kMMDrawFlagTwoSided : 0u)
                            | ((blended && e.mirrored) ? IPC::kMMDrawFlagMirrored : 0u);
            if (blended) {
                // What Route C receives (bounded): the blend pair and cull MW used, per shape.
                static unsigned s_rcLogged = 0;
                if (s_rcLogged < 24) {
                    ++s_rcLogged;
                    LOG::logline(">> [route-c] %s blend=%u/%u twoSided=%d mirrored=%d stages=%d matA=%.2f",
                                 e.textureName ? e.textureName : "?", (unsigned)e.srcBlend, (unsigned)e.destBlend,
                                 e.twoSided ? 1 : 0, e.mirrored ? 1 : 0, ns, e.matDiffuse[3]);
                }
            }
            item.matAlpha   = e.matDiffuse[3];   // FFE per-draw fade (same source as emitAlphaDraw)
            for (int s = 0; s < ns; ++s) {
                const std::uint32_t tex = resolveTextureSlot(st[s].name);   // bindless slot (0 = white)
                diagTexSlot(s == 0 ? "MM0" : "MMn", st[s].name, tex, true, e.enchantGlow);
                item.stages[s] = IPC::packMMStage(tex, st[s].uv, st[s].op, st[s].clamp);
            }
            const std::size_t at = dst.size();
            dst.resize(at + sizeof(item));
            memcpy(dst.data() + at, &item, sizeof(item));
            // Scratch id 2 IS g_multiMapScratch (see the park-lag patch loop), so an offset
            // recorded from another scratch would patch a stranger's matrix — guard the push the
            // way emitStaticDraw/emitAlphaDraw do. The arms are camera-welded anyway: the FP
            // payload ships with the ARM camera and needs no player park-lag correction.
            if (isPlayerOwned(e) && &dst == &g_multiMapScratch) {
                g_playerPatch.push_back({ 2, (std::uint32_t)(at + offsetof(IPC::MultiMapDrawWire, world)
                                                                + 12 * sizeof(float)), 1 });
            }
            ++count;
    }

    // AT1 sorted-alpha: emit one blended STATIC part into g_alphaScratch as an AlphaDrawWire.
    // Called AFTER the visible-set loop in back-to-front order (the collect/sort lives in
    // buildGeometryDrawLists), so the wire order IS the draw order — the host never re-sorts.
    // Field packing mirrors emitStaticDraw (texture SlotInfo cache, material, vColSource,
    // camera-relative world) plus the SkyDrawWire blend fields and the material alpha.
    // FP1c: `dst` defaults to the main-pass scratch; buildFPFrame redirects the identical
    // packing into the FP alpha scratch (same wire format, drawn by the host FP pass).
    void emitAlphaDraw(SlotInfo& si, const MGE::GeometryCache::CachedGeometry& e,
                       std::uint32_t& count, std::vector<std::uint8_t>& dst = g_alphaScratch) {
            IPC::AlphaDrawWire item;
            item.slot      = si.slot;
            stampSlotCell(si, e);
            diagWorldDet("ALPHA", e.textureName, e.worldTransformD3D);
            item.texIndex  = resolveCachedSlot(e.textureName, si.baseNamePtr, si.baseSlot, si.baseEpoch);
            diagTexSlot("ALPH", e.textureName, item.texIndex, e.d3dTexture != nullptr, e.enchantGlow);
            item.srcBlend  = e.srcBlend;
            item.destBlend = e.destBlend;
            item.alphaRef  = e.alphaTest ? e.alphaRef : 0.0f;
            // Address mode + the enchanted-item glow bit (IPC::kTexFlagEnchantGlow).
            item.clampMode = e.baseClamp | (e.enchantGlow ? IPC::kTexFlagEnchantGlow : 0u);
            item.matDiffuse[0]  = e.matDiffuse[0];  item.matDiffuse[1]  = e.matDiffuse[1];  item.matDiffuse[2]  = e.matDiffuse[2];
            item.matAlpha       = e.matDiffuse[3];   // MaterialProperty::alpha (the FFE per-draw fade)
            item.matAmbient[0]  = e.matAmbient[0];  item.matAmbient[1]  = e.matAmbient[1];  item.matAmbient[2]  = e.matAmbient[2];
            // The AUTHORED emissive rides its own lane and gets decodeAuthored() on the host;
            // the flux/area GAIN rides its own and deliberately does not. See emissiveForDraw.
            item.matEmissive[0] = e.matEmissive[0];  item.matEmissive[1] = e.matEmissive[1];  item.matEmissive[2] = e.matEmissive[2];
            MGE::GeometryCache::emissiveForDraw(e, item.emissiveGain);
            item.vColSource = (e.hasVertexColor && e.vColSource != 0) ? e.vColSource : 0u;
            if (item.vColSource == 2u) { item.matAmbient[0] = item.matAmbient[1] = item.matAmbient[2] = e.vcolRef; }   // VERTEX-COLOUR SPLIT ref (MW never reads ambient on DiffAmb)
            memcpy(item.world, e.worldTransformD3D, 16 * sizeof(float));
            // CAMERA-RELATIVE: shift translation by -eye (see emitStaticDraw).
            shipEntryT(&item.world[12], e);
            // AT3 captured-geometry locators unused for a cached-mesh (slot) item — the host
            // reads them only when slot == kAlphaSlotCaptured. Zero so they never alias garbage.
            item.vertexBase = item.indexBase = item.indexCount = 0;
            // Cull mode from the shape's live NiStencilProperty (DRAW_BOTH → CULL_NONE) + winding
            // from the mirror flag, so the host draws it exactly as MW does (single-sided alpha
            // like the draped altar cloth gets CULL_BACK, hiding its back/interior faces).
            item.cullFlags = (e.twoSided ? IPC::kAlphaCullTwoSided : 0u)
                           | (e.mirrored ? IPC::kAlphaCullMirrored : 0u);
            // A CACHED blend on this list is single-map by construction — dispatch() routes any
            // entry carrying dark/detail/glow to Route C (MultiMapDrawWire) instead, which has its
            // own full stage loop. The AT3 extra stages are for captured DIPs only; zero them so
            // the host's per-draw stage table never reads stale bytes for a cached item.
            item.stageCount = 0;
            item.stages[0] = item.stages[1] = item.stages[2] = 0;
            const std::size_t at = dst.size();
            dst.resize(at + sizeof(item));
            memcpy(dst.data() + at, &item, sizeof(item));
            if (isPlayerOwned(e) && &dst == &g_alphaScratch) {
                g_playerPatch.push_back({ 3, (std::uint32_t)(at + offsetof(IPC::AlphaDrawWire, world)
                                                                + 12 * sizeof(float)), 1 });
            }
            ++count;
    }

    // FAR HERO PROTOS (tasks/forge-hero-statics.md Phase 6): one AlphaDrawWire per blended shape of each
    // `_herodist` model's MW master, at the HEAD of the alpha list, packed by emitAlphaDraw itself so the host
    // gets exactly what a near fence shape ships (slot, texture resolved THIS frame, blend, material, cull). Then
    // the two fields a template needs: world = the shape in NIF-root space (no eye shift), vertexBase = the DL
    // static ordinal. The host never draws these; it places one copy per far DL instance (heroFarMerge).
    std::uint32_t emitHeroProtos(std::uint32_t& count) {
        const auto& protos = MGE::GeometryCache::heroProtos();
        if (protos.empty()) { return 0; }
        const auto& cacheMap = MGE::GeometryCache::cache();
        std::uint32_t n = 0;
        for (const auto& hp : protos) {
            if (hp.kind != MGE::GeometryCache::kHeroProtoAlpha) { continue; }   // Phase 7: the list heads below
            const auto cit = cacheMap.find(hp.key);
            const auto ks  = g_keySlot.find(hp.key);
            if (cit == cacheMap.end() || ks == g_keySlot.end()) { continue; }   // not shipped yet
            const std::size_t at = g_alphaScratch.size();
            emitAlphaDraw(ks->second, cit->second, count);
            if (g_alphaScratch.size() != at + sizeof(IPC::AlphaDrawWire)) { continue; }
            auto* w = reinterpret_cast<IPC::AlphaDrawWire*>(g_alphaScratch.data() + at);
            IPC::heroProtoPack(w->world, hp.local, hp.ordinal, hp.billboard ? hp.bbNode : nullptr);
            w->cullFlags |= IPC::kAlphaHeroProto | (hp.billboard ? IPC::kAlphaHeroBillboard : 0u)
                          | ((std::uint32_t)hp.lodGroup << IPC::kHeroLodGroupShift);
            w->vertexBase = hp.ordinal;
            ++n;
        }
        return n;
    }

    // LIVE HERO PROTOS (tasks/forge-hero-statics.md Phase 7): the opaque and multi-map shapes of a live model's
    // master, at the HEAD of the opaque and multi-map lists (emitted before the visible set), packed by the near
    // emitters themselves, then turned into templates: world = IPC::heroProtoPack, flags += PROTO (+ BILLBOARD).
    // The host strips them and places one copy per far DL instance (heroFarPrepare). Blended multi-map shapes
    // ride Route C exactly as a near one does.
    void emitLiveHeroProtos(std::uint32_t& drawCount, std::uint32_t& multiMapCount, bool wantStatic, bool wantMM) {
        const auto& protos = MGE::GeometryCache::heroProtos();
        if (protos.empty()) { return; }
        const auto& cacheMap = MGE::GeometryCache::cache();
        for (const auto& hp : protos) {
            const bool opq = hp.kind == MGE::GeometryCache::kHeroProtoOpaque;
            const bool mm  = hp.kind == MGE::GeometryCache::kHeroProtoMultiMap;
            if (!(opq && wantStatic) && !(mm && wantMM)) { continue; }
            const auto cit = cacheMap.find(hp.key);
            const auto ks  = g_keySlot.find(hp.key);
            if (cit == cacheMap.end() || ks == g_keySlot.end()) { continue; }   // not shipped yet
            const float* bb = hp.billboard ? hp.bbNode : nullptr;
            if (opq) {
                const std::size_t at = g_drawScratch.size();
                const std::size_t fog = g_fogCands.size();
                emitStaticDraw(ks->second, cit->second, drawCount);
                g_fogCands.resize(fog);   // a template has no place for a fog overlay
                if (g_drawScratch.size() != at + sizeof(IPC::DrawItemWire)) { continue; }
                auto* w = reinterpret_cast<IPC::DrawItemWire*>(g_drawScratch.data() + at);
                IPC::heroProtoPack(w->world, hp.local, hp.ordinal, bb);
                w->casterFlags |= IPC::kDrawHeroProto | (hp.billboard ? IPC::kDrawHeroBillboard : 0u)
                                | ((std::uint32_t)hp.lodGroup << IPC::kHeroLodGroupShift);
            } else {
                const std::size_t at = g_multiMapScratch.size();
                emitMultiMapDraw(ks->second, cit->second, multiMapCount, g_multiMapScratch, hp.blended);
                if (g_multiMapScratch.size() != at + sizeof(IPC::MultiMapDrawWire)) { continue; }
                auto* w = reinterpret_cast<IPC::MultiMapDrawWire*>(g_multiMapScratch.data() + at);
                IPC::heroProtoPack(w->world, hp.local, hp.ordinal, bb);
                w->drawFlags |= IPC::kMMDrawFlagHeroProto | (hp.billboard ? IPC::kMMDrawFlagHeroBillboard : 0u)
                              | ((std::uint32_t)hp.lodGroup << IPC::kHeroLodGroupShift);
            }
        }
    }

    // AT3: emit one captured blended DIP as a sentinel-slot AlphaDrawWire. Unlike emitAlphaDraw
    // there is no uploaded mesh slot — slot = kAlphaSlotCaptured and vertexBase/indexBase/indexCount
    // locate the geometry in the shared captured VB/IB the kickoff ships. Camera-relative world
    // subtraction uses the CURRENT eyePos (rec.world is absolute), so 1-frame-old records don't swim.
    void emitCapturedAlphaDraw(const CapturedAlphaRec& rec, std::uint32_t& count) {
            IPC::AlphaDrawWire item;
            item.slot      = IPC::kAlphaSlotCaptured;
            item.texIndex  = rec.texIndex;
            item.srcBlend  = rec.srcBlend;
            item.destBlend = rec.destBlend;
            item.alphaRef  = rec.alphaRef;
            item.matDiffuse[0]  = rec.matDiffuse[0];  item.matDiffuse[1]  = rec.matDiffuse[1];  item.matDiffuse[2]  = rec.matDiffuse[2];
            item.matAlpha       = rec.matAlpha;
            item.matAmbient[0]  = rec.matAmbient[0];  item.matAmbient[1]  = rec.matAmbient[1];  item.matAmbient[2]  = rec.matAmbient[2];
            item.matEmissive[0] = rec.matEmissive[0]; item.matEmissive[1] = rec.matEmissive[1]; item.matEmissive[2] = rec.matEmissive[2];
            // Captured DIPs are reconstructed from D3D8 render state, not from the cache, so there is
            // no fixture/light/area to derive a flux-per-area gain from — 1.0 = no boost. It MUST be
            // written: `item` is not zero-initialised, and the gain's identity is 1, not 0 (the host's
            // vert MULTIPLIES by it, so a zero would black this DIP's emissive out entirely).
            item.emissiveGain[0] = item.emissiveGain[1] = item.emissiveGain[2] = 1.0f;
            item.vColSource = rec.vColSource;
            if (item.vColSource == 2u) { item.matAmbient[0] = item.matAmbient[1] = item.matAmbient[2] = 0.0f; }   // no mesh: no vertex-colour split
            memcpy(item.world, rec.world, 16 * sizeof(float));
            // Same eye as every other subtraction (ExactPos::eye); the record itself carries no
            // node, so its translation stays the float one — a recorded residual.
            MGE::ExactPos::rel(&item.world[12], &rec.world[12], nullptr, false);
            item.vertexBase = rec.vertexBase;
            item.indexBase  = rec.indexBase;
            item.indexCount = rec.indexCount;
            // MW's own cull mode for this DIP (see captureAlphaDraw). Was pinned two-sided, which
            // doubled closed shells (the Shield capsule's inner wall showed through and cut the floor).
            item.cullFlags  = rec.cullFlags;
            // SCOPE GAP (disclosed, not a silent default): captured DIPs are reconstructed from D3D8
            // render state, not from the scene graph, and RenderedState does not carry the sampler
            // address mode (the proxy translates D3DTSS_ADDRESSU->D3DSAMP_ADDRESSU but never records
            // it). So we ship MW's default here. Harmless for what actually lands on this path —
            // billboarded particle quads whose UVs live inside [0,1], where wrap and clamp are the
            // same sample. If a captured DECAL ever shows the tiling artifact, the fix is to snapshot
            // D3DSAMP_ADDRESSU/V into RenderedState at the reject gate and ship it here.
            item.clampMode  = IPC::kTexWrapSWrapT;
            // Dark/detail/glow stages MW folded into this same DIP (captureAlphaDraw resolved them).
            item.stageCount = rec.stageCount;
            item.stages[0] = rec.stages[0]; item.stages[1] = rec.stages[1]; item.stages[2] = rec.stages[2];
            const std::size_t at = g_alphaScratch.size();
            g_alphaScratch.resize(at + sizeof(item));
            memcpy(g_alphaScratch.data() + at, &item, sizeof(item));
            ++count;
    }

    // Cut 2 (dense-city frame attack): ONE pass over the visible set builds all three
    // geometry draw lists. Previously three functions each re-iterated
    // frustumVisibleKeys with their own g_keySlot + cache-map finds — 3x the hash
    // work on the frame's hottest client loop — and re-resolved every texture name
    // through resolveTextureSlot's normalize (heap string) + string-hash find every
    // frame (now SlotInfo-cached, see resolveCachedSlot). Emission order within each
    // list is unchanged (same key iteration order), so the wire bytes are identical.
    //
    // Source = MGE's OWN current-frame frustum-visible set (frustumVisibleKeys /
    // buildFrustumVisibleSet, built in renderStage0) — the SAME source the proven D3D9
    // cache color path (renderCachedOpaque) consumes. This is adaptive and decouples the
    // Forge near draw from the MWSE occlusion plugin entirely:
    //   - plugin ON  → buildFrustumVisibleSet fills it from the engine's drawn set
    //     (s_visibleKeys: de-duped, one LOD per object, occlusion-correct, CURRENT frame).
    //   - plugin OFF → frustum-only fallback (whole-cache frustum walk). Near still renders.
    //
    // Dispatch replicates the three old loops' per-entry filters EXACTLY:
    //   - skinned first (stride-44 VB + GPU palette pipeline), regardless of texture.
    //   - !d3dTexture: drops UNTEXTURED entries — the worldPickObjectRoot collision
    //     proxies that mirror each visual object; drawing them z-fights movers. This is
    //     THE de-dup. (Do NOT also filter isPickRoot — legit movers like dropped
    //     items/projectiles LIVE in the pick root and ARE textured.)
    //   - blendEnable (non-landscape): alpha-blended OBJECTS stay on the engine/alpha
    //     path. Terrain is the exception — the D9 oracle draws ALL isLandscape
    //     regardless of blendEnable (alpha-splat trishapes included).
    //   - non-landscape parts with dark/detail/glow siblings → multi-map pipeline
    //     (stride-60 wide VB); everything else (terrain included) → static pipeline.
    void buildGeometryDrawLists(std::uint32_t& drawCount, std::uint32_t& skinnedCount,
                                std::uint32_t& multiMapCount, std::uint32_t& alphaCount) {
        MGE_ZoneScopedN("build:geometry");
        const double tFn0 = nowMs();   // whole-function wall (the [bspike] "build" number)
        const std::uint32_t cap0 = MGE::GeometryCache::liveCaptureCount();
        drawCount = 0;
        skinnedCount = 0;
        multiMapCount = 0;
        alphaCount = 0;
        // Phase 0 sub-probe accumulators (published to g_lastBuild* below; ~20-30ns/call QPC tax).
        // tailEnsureMs = the tail's LIVE near-actor pose-refresh ensureLive (immovable, subset of
        // tailMs); tailMs - tailEnsureMs is the worker-safe part of the tail (cached caster re-emit
        // + alpha sort/pack). movable = emit + (tail - tailEnsure); immovable = ensureLive + tailEnsure.
        double ensureLiveMs = 0.0, emitMs = 0.0, tailMs = 0.0, tailEnsureMs = 0.0;
        // Tail sub-probe: is the fixed ~1.1ms tail the offscreen-caster full-cacheMap scan
        // (tailScanMs — the @1694 for-loop over EVERY cached entry) or the alpha merge/sort/pack
        // (tailAlphaMs)? The scan is the reduce-directly candidate (near-caster spatial list).
        double tailScanMs = 0.0, tailAlphaMs = 0.0;
        std::uint32_t visitedKeys = 0;
        // Cut 2B fold: on fold frames buildFrustumVisibleSet deferred its ensureLive
        // loop here (foldVisibleKeys = the raw classify set) instead of running it AND
        // having this function re-hash the same keys — ONE pass does live-freshen +
        // emit. Non-fold frames iterate frustumVisibleKeys exactly as before (entries
        // already freshened by buildFrustumVisibleSet or the full walk).
        const auto* foldKeys = DistantLand::foldVisibleKeys();
        const auto& keys = DistantLand::frustumVisibleKeys();
        const auto& cacheMap = MGE::GeometryCache::cache();

        // Park-lag correction: where the player was when this payload was built, and a clean patch
        // list for the emit helpers to fill. Captured HERE, not at the stamp, so the origin and the
        // transforms that ride it come from the same instant.
        g_playerPatch.clear();
        g_buildCacheFrame = MGE::GeometryCache::currentFrame();
        if (g_playerSnap.taken && g_playerSnap.frame == g_buildCacheFrame) {
            g_playerBakeValid = g_playerSnap.valid;   // main's copy, same instant as the body walk
            std::memcpy(g_playerBake,  g_playerSnap.t, sizeof(g_playerBake));
            std::memcpy(g_playerBakeM, g_playerSnap.m, sizeof(g_playerBakeM));
        } else {
            // serial / fenced builds run on main, so the live read is the same instant there
            g_playerBakeValid = MGE::GeometryCache::playerRootXform(g_playerBake, g_playerBakeM);
        }

        g_drawScratch.clear();
        g_drawScratch.reserve((foldKeys ? foldKeys->size() : keys.size()) * sizeof(IPC::DrawItemWire));
        g_skinnedScratch.clear();
        g_multiMapScratch.clear();
        g_alphaScratch.clear();
        g_fogCands.clear();
        g_fogMapCount = 0;

        const bool wantStatic  = (bool)g_drawVec;
        const bool wantSkinned = (bool)g_skinnedVec;
        const bool wantMM      = (bool)g_multiMapVec;
        const bool wantAlpha   = (bool)g_alphaVec;
        // Phase 7: live hero protos FIRST, so they sit at the head of both lists (the host pulls them off there).
        emitLiveHeroProtos(drawCount, multiMapCount, wantStatic, wantMM);
        if (!wantStatic && !wantSkinned && !wantMM && !wantAlpha) {
            // AT3 defensive clear: drop any captured records/geometry so an idle frame (menu/
            // loading) can't leave last frame's captures to accumulate or ship stale.
            g_capturedEmitted = 0;
            g_capRecs.clear();
            g_capVertScratch.clear();
            g_capIdxScratch.clear();
            g_capTexMemo.clear();
            g_alphaDedup.clear();
            g_lastBuildEnsureLiveMs = 0.0;   // Phase 0: idle frame did no build work
            g_lastBuildEmitMs       = 0.0;
            g_lastBuildTailMs       = 0.0;
            g_lastBuildTailEnsureMs = 0.0;
            g_lastBuildTailScanMs   = 0.0;
            g_lastBuildTailAlphaMs  = 0.0;
            g_lastBuildKeys         = 0;
            g_lastBuildCaptures     = 0;
            return;
        }

        // AT1 collect: blended shapes are gathered (not emitted) during the loop, then sorted
        // back-to-front and packed AFTER it — MW's sorter criterion is bound-center view depth.
        // Pointers into the two unordered_maps are element-stable across ensureLive inserts.
        // AT1 cached-mesh (si+e) OR AT3 captured-geometry (cap) candidate — ONE sort covers both
        // so cross-set blend order is correct. Exactly one of {e, cap} is non-null per entry.
        struct AlphaCand {
            float depth;
            SlotInfo* si;                                       // cached: valid; captured: nullptr
            const MGE::GeometryCache::CachedGeometry* e;        // cached: valid; captured: nullptr
            const CapturedAlphaRec* cap;                        // captured: valid; cached: nullptr
            bool fog = false;                                   // a NIF fog-map overlay of the cached opaque e
        };
        static std::vector<AlphaCand> alphaCands;   // single-threaded; reused frame-to-frame
        alphaCands.clear();
        // AT3 old-msoc double-draw guard set — rebuilt THIS frame from the cached blends the host
        // draws, then read by captureAlphaDraw during this frame's scene>=1 (see g_alphaDedup).
        g_alphaDedup.clear();
        // World-space view forward (mwView's 3rd column) for the depth key; eye-relative so the
        // key is invariant to the camera-relative world shift emitAlphaDraw applies later.
        const float fwdX = DistantLand::mwView._13;
        const float fwdY = DistantLand::mwView._23;
        const float fwdZ = DistantLand::mwView._33;

        // T3: MW's near terrain is the host's job now — one heightfield covers near and far on a
        // single LOD ladder, so emitting MW's copy is a second producer of one surface. OFF unless
        // the host reports it is actually drawing terrain this frame (see g_hostOwnsTerrain):
        // suppressing when the host is not drawing turns a double-draw into a HOLE.
        // forgeOwnsFrame() is ANDed in for correctness-by-construction, not belt-and-braces: when
        // the seam drops there is no RPC, so g_hostOwnsTerrain keeps its last value and would read
        // stale-true. Every other suppression keys on this same predicate for the same reason.
        const bool dropMWLand = g_hostOwnsTerrain && RenderProcess::forgeOwnsFrame();

        // STENCIL "FAKE HOLE" PORTALS. Which PLACED OBJECTS are portals? An object qualifies only if
        // it owns BOTH a mask and a hull — a mask alone has nothing to open, and a HULL alone is the
        // dangerous half: it is drawn depth-test-off, so with no gate to confine it, it erases the
        // depth of whatever it rasterizes over. Pair or don't play.
        //
        // Built from the cache's tiny roled-key set (~50 shapes install-wide), not the visible set,
        // so membership is a property of the OBJECT and does not flicker with what is on screen this
        // frame. Owners are TES3 reference pointers, compared only for identity.
        static std::unordered_map<const void*, std::uint32_t> s_portalRoles;  // owner -> mask|hull bits
        static std::unordered_set<const void*> s_portalOwners;
        s_portalRoles.clear();
        s_portalOwners.clear();
        for (std::uint32_t rk : MGE::GeometryCache::portalRoleKeys()) {
            auto rit = cacheMap.find(rk);
            if (rit == cacheMap.end()) continue;
            const auto& re = rit->second;
            if (!re.portalOwner) continue;                  // no TES3 reference → never a portal
            s_portalRoles[re.portalOwner] |= (re.stencilRole == 1) ? 1u : 2u;
        }
        for (const auto& kv : s_portalRoles) {
            if (kv.second == 3u) s_portalOwners.insert(kv.first);   // has a mask AND a hull
        }
        const bool anyPortals = !s_portalOwners.empty();
        // Is this entry part of a portal object? Its whole object leaves the GPU-driven indirect
        // groups together — the trick needs author-role ordering, which cmdExecuteIndirect cannot
        // express, and needs to escape the Hi-Z occlusion test, which culls anything living behind
        // the surface it is opening.
        auto portalOwned = [&](const MGE::GeometryCache::CachedGeometry& e) {
            return anyPortals && e.portalOwner && s_portalOwners.count(e.portalOwner) != 0;
        };
        // Deferred portal draws, emitted after the visible-set loop grouped by owner in role order.
        struct PortalCand {
            const void* owner;
            SlotInfo* si;
            const MGE::GeometryCache::CachedGeometry* e;
            std::uint8_t role;    // 0 member, 1 mask, 2 hull
        };
        static std::vector<PortalCand> portalCands;
        portalCands.clear();

        // Per-entry dispatch, identical on both paths (see the filter contract above).
        // slot is mutable — the emit helpers update its cached texture SlotInfo.
        auto dispatch = [&](auto& slot, const auto& e) {
            if (e.isSky) return;   // sky rides the Forge alpha-blend sky pass (buildSkyDrawList)
            if (e.isProto) return; // far hero proto: shipped only as a template (emitHeroProtos)
            if (e.isFP) return;    // FP arms ride the dedicated host FP pass (buildFPDrawLists)
            if (e.offViewFrame == g_buildCacheFrame) return;   // FP2 hidden body: the off-view tail ships it
            // Terrain: host-owned. Covers the alpha-SPLAT trishapes too (MW multi-passes terrain
            // texture blending), which is why this sits above the blendEnable branches — the host
            // heightfield already carries the blend, per-pixel, from the same VTEX data.
            if (e.isLandscape && dropMWLand) return;
            if (e.isSkinned) {
                if (wantSkinned) emitSkinnedDraw(slot, e, skinnedCount);
                return;
            }
            if (!hasBaseTex(e)) {
                // Textureless. Pick-root entries are worldPickObjectRoot COLLISION PROXIES that
                // mirror each visual object and z-fight movers → still dropped (THE de-dup). But
                // genuine textureless VISUAL geometry in the object root (e.g. ex_de_shack_02's
                // solid day plane behind the netting) is drawn OPAQUE by MW — emit it on the static
                // path with slot 0 (host default white) so material/vcol give the solid colour.
                // Skip the blend path (a textureless alpha shape has no base to composite).
                // Portal helpers are textureless BY DESIGN — comGravePit's mask and hull are both
                // bare geometry — which puts them in front of the collision-proxy filter below,
                // and a dropped mask or hull is the whole feature gone. They are not proxies and
                // the mesh says so: a roled shape carries a NiStencilProperty driving the stencil
                // buffer, which no worldPickObjectRoot proxy ever does. So the ROLE, not the
                // texture, decides here. Untagged portal MEMBERS keep the ordinary filter.
                if (wantStatic && e.stencilRole && portalOwned(e)) {
                    portalCands.push_back({ e.portalOwner, &slot, &e, e.stencilRole });
                    return;
                }
                if (e.isPickRoot || e.blendEnable) return;
                if (wantStatic && portalOwned(e)) {
                    portalCands.push_back({ e.portalOwner, &slot, &e, e.stencilRole });
                    return;
                }
                if (wantStatic) emitStaticDraw(slot, e, drawCount);
                return;
            }
            if (!e.isLandscape && e.blendEnable) {
                // AT1: non-landscape blended shapes ride the host alpha pass. Single-map tri shapes
                // go to the sorted-alpha list; MULTI-map blends (Glow-in-the-Dahrk night windows =
                // base orange x dark shape) ride the multimap vec tagged BLENDED (Route C) — the
                // host draws them in the alpha stage with multimap_alpha.frag so the dark modulate
                // shows (else base-map-only white via AT3). Skinned blends went to the skinned path.
                const bool multiMap = isMultiMapTex(e);
                if (wantAlpha && !multiMap) {
                    const float* w = e.worldTransformD3D;
                    const float cx = e.boundsCenter[0], cy = e.boundsCenter[1], cz = e.boundsCenter[2];
                    const float wx = cx * w[0] + cy * w[4] + cz * w[8]  + w[12] - DistantLand::eyePos.x;
                    const float wy = cx * w[1] + cy * w[5] + cz * w[9]  + w[13] - DistantLand::eyePos.y;
                    const float wz = cx * w[2] + cy * w[6] + cz * w[10] + w[14] - DistantLand::eyePos.z;
                    alphaCands.push_back({ wx * fwdX + wy * fwdY + wz * fwdZ, &slot, &e, nullptr });
                } else if (wantMM && multiMap) {
                    emitMultiMapDraw(slot, e, multiMapCount, g_multiMapScratch, /*blended=*/true);
                } else {
                    return;   // feature off — leave MW's DIP (AT3 white) as the fallback, no dedup
                }
                // AT3: record (bindless slot, vertexCount) so captureAlphaDraw skips this exact blend
                // if MW's own DIP for it still reaches the reject gate (old-msoc dll: opaque-only
                // skip → cached blends both DIP AND ride the host). Both host paths above suppress it.
                // The slot — not e.d3dTexture — is the key: a NiFlipController rebinds a new GPU
                // texture nearly every frame, so a pointer key never matched for flip books and the
                // magelight quad was drawn twice (see alphaDedupKey). resolveCachedSlot is memoized
                // into this SlotInfo, so the emit above/below re-reads it for free.
                if (e.textureName) {
                    const std::uint32_t texSlot = resolveCachedSlot(e.textureName, slot.baseNamePtr,
                                                                    slot.baseSlot, slot.baseEpoch);
                    if (texSlot != 0u) {
                        g_alphaDedup.insert(alphaDedupKey(texSlot, e.vertexCount));
                    }
                }
                if (e.texAnimated) {
                    g_alphaDedup.insert(alphaDedupUnnamedFlipKey(e.triangleCount, e.vertexCount));
                }
                return;
            }
            if (!e.isLandscape && isMultiMapTex(e)) {
                if (wantMM) emitMultiMapDraw(slot, e, multiMapCount);
            } else if (wantStatic && portalOwned(e)) {
                // Textured portal members and roled shapes (dwrvgratepipe's mask wears
                // stencilerror.dds; its hull IS the visible room behind the grate).
                portalCands.push_back({ e.portalOwner, &slot, &e, e.stencilRole });
            } else if (wantStatic) {
                emitStaticDraw(slot, e, drawCount);
            }
        };

        // Stage 2a: arm the first-sight capture budget for the visible-set loop only.
        // Unlimited when uncapped (panel A/B), when the cache is empty (boot), or within the
        // cell-epoch grace window (a transition's mass recapture must land at once, not
        // trickle). Reset to unlimited right after the loop so no OTHER ensureLive caller
        // (tail pose refresh here, main-thread classify in buildFrustumVisibleSet) is gated.
        {
            static std::uint32_t s_seenEpoch  = ~0u;
            static unsigned      s_epochFrame = 0;
            if (g_cellEpoch != s_seenEpoch) { s_seenEpoch = g_cellEpoch; s_epochFrame = g_frame; }
            const bool unlimited = !g_captureBudgetOn || cacheMap.empty()
                                   || (g_frame - s_epochFrame < kCaptureEpochGraceFrames)
                                   || (int)(g_captureGraceUntil - g_frame) > 0;
            MGE::GeometryCache::setCaptureBudget(unlimited ? -1 : kCaptureBudgetPerFrame);
        }
        {
            MGE_ZoneScopedN("geom:visLoop");
            if (foldKeys) {
                for (std::uint32_t key : *foldKeys) {
                    ++visitedKeys;
                    // Freshen (or lazily capture) straight off the live NiTriShape — a
                    // classify key is engine-drawn THIS frame, so the pointer is valid by
                    // construction. MUST run before the g_keySlot probe: a first-sight key
                    // has no slot until ensureLive's capture registers it (same frame).
                    const double te0 = nowMs();
                    const std::uint32_t defBefore = MGE::GeometryCache::captureDeferredLastBuild();
                    const auto* e = MGE::GeometryCache::ensureLive(key);
                    ensureLiveMs += nowMs() - te0;
                    if (!e) {                             // no model data / capture failed / deferred
                        noteNearMiss(key, MGE::GeometryCache::captureDeferredLastBuild() != defBefore
                                              ? NearMiss::Deferred : NearMiss::NoEntry);
                        continue;
                    }
                    // The unusable-skinned filter buildFrustumVisibleSet applies on
                    // non-fold frames (never drawn; trips the bound helper).
                    if (e->isSkinned && (e->skinnedUnsupported || e->numBones == 0)) continue;
                    auto ks = g_keySlot.find(key);
                    if (ks == g_keySlot.end()) {
                        noteNearMiss(key, NearMiss::NoSlot);
                        continue;   // not an uploaded part (or not yet shipped)
                    }
                    const double td0 = nowMs();
                    dispatch(ks->second, *e);
                    emitMs += nowMs() - td0;
                }
            } else {
                for (std::uint32_t key : keys) {
                    ++visitedKeys;
                    auto ks = g_keySlot.find(key);
                    if (ks == g_keySlot.end()) {
                        continue;   // not an uploaded part (or not yet shipped)
                    }
                    auto ce = cacheMap.find(key);
                    if (ce == cacheMap.end()) {
                        continue;   // evicted since the visible-set build
                    }
                    const double td0 = nowMs();
                    dispatch(ks->second, ce->second);
                    emitMs += nowMs() - td0;
                }
            }
        }
        // Snapshot BEFORE the reset — setCaptureBudget clears the deferred counter.
        const std::uint32_t capDeferred = MGE::GeometryCache::captureDeferredLastBuild();
        MGE::GeometryCache::setCaptureBudget(-1);
        if (foldKeys) nearMissEndBuild();

        // ---- STENCIL "FAKE HOLE" PORTALS: emit the deferred objects, in ROLE order ---------------
        // masks -> hulls -> the rest, per object. That is the order the trick is built on: the mask
        // stamps where the opening is VISIBLE (its own depth test is the gate the stencil used to
        // provide), the hull then overwrites the occluder's depth but only inside that stamp, and
        // the real content draws over the hull. Order WITHIN "the rest" does not matter — those are
        // ordinary depth-tested draws and depth resolves them — so this needs no author index.
        //
        // The pairing is re-checked HERE, on what was actually DEFERRED, not on what the cache
        // holds: an object whose mask or hull went down some other path (blended, skinned, multimap)
        // would otherwise ship a hull with no gate, which erases depth wherever it rasterizes.
        // Unpaired objects fall back to plain static draws — exactly today's behaviour.
        std::uint32_t portalObjects = 0, portalMasks = 0, portalHulls = 0, portalMembers = 0;
        std::uint32_t portalUnpaired = 0;
        {
            MGE_ZoneScopedN("geom:portals");
            static std::unordered_map<const void*, std::uint32_t> s_emitRoles;
            s_emitRoles.clear();
            for (const PortalCand& c : portalCands) {
                if (c.role) s_emitRoles[c.owner] |= (c.role == 1) ? 1u : 2u;
            }
            // Stable owner order (first appearance) so the emitted list does not reshuffle
            // frame-to-frame on unordered_map iteration order.
            static std::vector<const void*> s_owners;
            static std::unordered_set<const void*> s_seenOwner;
            s_owners.clear();
            s_seenOwner.clear();
            for (const PortalCand& c : portalCands) {
                if (s_seenOwner.insert(c.owner).second) s_owners.push_back(c.owner);
            }
            for (const void* owner : s_owners) {
                const bool paired = (s_emitRoles[owner] == 3u);
                if (paired) ++portalObjects;
                // Three sweeps per object: role 1, then 2, then 0. The candidate list is small
                // (one portal object is a handful of shapes), so this stays trivially cheap.
                for (std::uint8_t want = 1; want <= 3; ++want) {
                    const std::uint8_t role = (want == 3) ? 0 : want;
                    for (const PortalCand& c : portalCands) {
                        if (c.owner != owner || c.role != role) continue;
                        std::uint32_t flags = 0;
                        if (paired) {
                            flags = (role == 1) ? IPC::kDrawPortalMask
                                  : (role == 2) ? IPC::kDrawPortalHull
                                                : IPC::kDrawPortalMember;
                            if (role == 1)      ++portalMasks;
                            else if (role == 2) ++portalHulls;
                            else                ++portalMembers;
                        }
                        emitStaticDraw(*c.si, *c.e, drawCount, g_drawScratch, flags);
                    }
                }
            }
            portalUnpaired = (std::uint32_t)(s_owners.size() - portalObjects);
        }
        // One line per COMPOSITION change, in the style of [fp-set] / [alpha-cap] — and logged even
        // when the counts are all ZERO, which is the whole point. Counts alone cannot tell "no
        // portals in this cell" from "the walk dropped them", and that ambiguity is exactly the
        // failure mode this change exists to stop being invisible ([[project_shadowbox_name_prune]]
        // item 4). `deferred` is what separates them: a cell with no portal meshes defers NOTHING,
        // while a portal whose mask went missing still defers its hull and shows up as
        // deferred>0 objects=0 unpaired=1.
        {
            static std::uint64_t s_lastPortalSig = ~0ull;
            // Five 12-bit fields — non-overlapping, so a change in any one of them is always a
            // change in the signature (a portal object never approaches 4096 shapes).
            auto f12 = [](std::size_t v) { return (std::uint64_t)(v & 0xFFFu); };
            const std::uint64_t sig = (f12(portalObjects) << 48) | (f12(portalMasks) << 36)
                                    | (f12(portalHulls)   << 24) | (f12(portalMembers) << 12)
                                    | f12(portalCands.size());
            if (sig != s_lastPortalSig) {
                s_lastPortalSig = sig;
                LOG::logline(">> [portal] objects=%u masks=%u hulls=%u members=%u "
                             "(deferred=%u, unpaired=%u)",
                             portalObjects, portalMasks, portalHulls, portalMembers,
                             (unsigned)portalCands.size(), portalUnpaired);
            }
        }

        // Offscreen shadow casters: skinned + multimap NPC parts near the camera but OUTSIDE the
        // frustum were dropped by the visible-set loops above, so their shadows freeze and shed
        // parts as they leave view (the host can only cast what it receives). Re-emit them from
        // CACHED data — NO live NiTriShape read, because an offscreen key may be stale/freed and
        // ensureLive's recycled-address guard runs after the deref. The emit helpers subtract the
        // CURRENT eye from the absolute cached pose, so a stationary/idle NPC's frozen pose is
        // exactly right; a genuinely-moving offscreen NPC lags at its last-seen spot until it
        // re-enters view (a live near-actor walk is the follow-up). De-dup against the ACTUAL
        // emitted set (this frame's visible keys) — NOT lastFrame. The eviction sweep runs
        // ensureFullWalk() every kEvictSweepInterval (~30) frames, which visits offscreen near
        // entries and stamps lastFrame = currentFrame to keep them resident, WITHOUT adding them
        // to the visible set. A lastFrame de-dup would then skip the offscreen NPC on exactly
        // those frames while the main loop also skips it → the caster blinks every ~30 frames (the
        // tradehouse pulsing). Visible-set membership is immune to that stamping.
        const double tail0 = nowMs();   // Phase 0: offscreen casters + pose refresh + alpha sort/pack
        if (wantSkinned || wantMM || wantStatic) {
            MGE_ZoneScopedN("geom:offscreenCasters");
            static std::unordered_set<std::uint32_t> s_visLookup;
            s_visLookup.clear();
            if (foldKeys) { for (std::uint32_t k : *foldKeys) s_visLookup.insert(k); }
            else          { for (std::uint32_t k : keys)      s_visLookup.insert(k); }
            // [drift-fix] near offscreen movers to pose-refresh after this loop (see below).
            struct ReEmitCand { std::uint32_t key; std::uint8_t kind; };
            static std::vector<ReEmitCand> s_reEmitRefresh;   s_reEmitRefresh.clear();
            const float r2 = kShadowCasterRadius * kShadowCasterRadius;
            const std::uint64_t cacheFrame = MGE::GeometryCache::currentFrame();
            std::uint32_t suppressSkips = 0, ghostSkips = 0;
            // OFF-SCREEN is a frustum statement, and this loop exists only for off-screen casters.
            // "The engine didn't draw it" has three causes and only that one wants a re-emit; hidden
            // and DESPAWNED look identical from here and both ship a FROZEN cached transform. That is
            // the sheathed-weapon ghost: MW unparents the drawn weapon, so it leaves the classify set
            // and nothing updates its world transform again — while this loop keeps feeding the host
            // the last pose it had, so the sword hangs in the air where your hand was and you walk out
            // from under it. Only the eviction sweep retired it, up to 30 frames later.
            // So let the frustum answer its own question: a bound sphere in view (fully OR partly)
            // that the engine still declined to draw is not an off-screen caster, and only those pay
            // the parent climb below. Steady state costs 6 dot products — near movers that miss the
            // visible set genuinely are behind you, and their sphere tests OUTSIDE immediately.
            D3DXMATRIX viewProjNow;
            D3DXMatrixMultiply(&viewProjNow, &DistantLand::mwView, &DistantLand::mwProj);
            const ViewFrustum viewNow(&viewProjNow);
            // Iterate the cache's maintained mover-candidate set (skinned / multimap head / rigid
            // LIVE) instead of the WHOLE cache — the offscreen re-emit only ever cared about that
            // subset, and the full-map scan was the fixed ~1ms tail the build sub-probe pinned down.
            // The set is a want-flag-independent SUPERSET, so the per-frame filter below runs
            // unchanged (belt-and-braces: any key still fails exactly as it did in the full scan).
            const auto& moverKeys = MGE::GeometryCache::moverCandidates();
            for (std::uint32_t mkey : moverKeys) {
                auto cit = cacheMap.find(mkey);
                if (cit == cacheMap.end()) continue;        // set ⊆ cache invariant; guard anyway
                const auto& e = cit->second;
                if (s_visLookup.count(mkey)) continue;      // in the visible set → already emitted above
                // Portal objects ship ONLY through the inline portal block above. Re-emitting a
                // member here would put the same part in the host's indirect groups AND inline —
                // a double draw — and a re-emitted MASK or HULL would be a depth-eraser loose in
                // the GPU-driven path with no gate in front of it.
                if (portalOwned(e)) continue;
                if (e.isSky || e.isProto) continue;
                if (e.isFP) continue;   // FP arms: dedicated host FP pass, never a world caster (FP1a)
                // FP0: entries the engine appCulled this frame (the 1st-person player's
                // 3rd-person body — at the camera, so always inside the radius below).
                // Without this the freshly-culled body kept re-emitting into the colour
                // lists until the eviction sweep (the 3rd→1st POV-switch linger).
                if (e.suppressedFrame == cacheFrame || e.offViewFrame == cacheFrame) { ++suppressSkips; continue; }
                const bool isMM = !e.isLandscape && !e.blendEnable && hasBaseTex(e)
                                  && isMultiMapTex(e);
                if (e.isSkinned) {
                    if (!wantSkinned || e.skinnedUnsupported || e.numBones == 0) continue;
                } else if (isMM) {
                    if (!wantMM) continue;
                } else if (e.isLive && !e.blendEnable && !e.isLandscape) {
                    // Rigid LIVE parts (C4d): on NPCs that is MOST of the body — MW attaches
                    // hair/neck/arms/legs rigidly to bones; only a few parts are skin-deformed.
                    // Since C4d these render ONLY from the dynamic tile, whose gather requires a
                    // record refreshed within kMoverFresh(3) frames (forgerender.cpp:5637) — and
                    // LIVE records are barred from the static gathers (5806). So an offscreen
                    // actor's rigid parts vanished from the shadow in 3 frames (shack repro
                    // 2026-07-10; the expire-movers toggle can't help — it only gates record
                    // DELETION, not gather membership). Re-emitting here refreshes the host
                    // record every frame; emitStaticDraw already ships casterFlags=LIVE + the
                    // cached world (same freshness as the skinned palettes above).
                    // isPickRoot does NOT disqualify: NPCs live under worldPickObjectRoot, so
                    // every body part carries the flag — it only marks a COLLISION PROXY when
                    // the shape is also textureless (dispatch()'s exact rule, replicated here;
                    // first cut required !isPickRoot outright and skipped the whole body).
                    if (!hasBaseTex(e) && e.isPickRoot) continue;   // collision proxies only
                    if (!wantStatic) continue;
                } else {
                    continue;   // shadow-relevant movers only (skinned / MM heads / rigid LIVE)
                }
                // World-space centre from cached bounds (no NiTriShape deref).
                D3DXVECTOR3 c; float rad;
                if (e.isSkinned) cacheSkinnedWorldBounds(e, c, rad);
                else             cacheWorldBounds(e, c, rad);
                const float dx = c.x - DistantLand::eyePos.x;
                const float dy = c.y - DistantLand::eyePos.y;
                const float dz = c.z - DistantLand::eyePos.z;
                if (dx * dx + dy * dy + dz * dz > r2) continue;
                // In view (even partly) and still not drawn ⇒ ask the graph whether it is there at
                // all. PARTLY matters (2026-11-19, "sheathing shows a weapon part, lingers a few
                // frames"): the 1st-person player's hidden body sits AT the camera, so a weapon MW
                // just unparented from it always straddles the near plane — INTERSECTS, never INSIDE
                // — and the INSIDE-only test let it re-emit at its frozen pose until the sweep. Same
                // in 3rd person whenever the left-behind sword crosses a screen edge.
                BoundingSphere bs;
                bs.center = c;
                bs.radius = rad;
                if (viewNow.ContainsSphere(bs) != ViewFrustum::OUTSIDE
                    && !MGE::GeometryCache::attachedNow(mkey)) {
                    ++ghostSkips;
                    continue;
                }
                auto ks = g_keySlot.find(mkey);
                if (ks == g_keySlot.end()) continue;       // never uploaded a host slot
                if (g_shadowLiveNearActors) {
                    // Defer: these near movers get a live pose refresh AFTER the loop (ensureLive
                    // must not mutate cacheMap / the candidate set while we iterate it). kind: 0
                    // skinned, 1 MM, 2 rigid.
                    s_reEmitRefresh.push_back({ mkey, (std::uint8_t)(e.isSkinned ? 0 : isMM ? 1 : 2) });
                } else {
                    if (e.isSkinned)    emitSkinnedDraw(ks->second, e, skinnedCount);
                    else if (isMM)      emitMultiMapDraw(ks->second, e, multiMapCount);
                    else                emitStaticDraw(ks->second, e, drawCount);
                }
            }
            // [drift-fix] Live near-actor pose refresh. Now OUTSIDE the cacheMap iteration, so
            // ensureLive() may freely refresh/re-capture each entry. It rebuilds the bone palette
            // from the CURRENT skeleton pose (skips VB/material unless the mesh revision changed),
            // so the offscreen shadow tracks every frame instead of snapping on the 30-frame sweep.
            for (const auto& rc : s_reEmitRefresh) {
                const double tpr0 = nowMs();   // Phase 0: live pose-refresh ensureLive (immovable)
                const auto* fr = MGE::GeometryCache::ensureLive(rc.key);
                tailEnsureMs += nowMs() - tpr0;
                if (!fr) continue;                          // key gone/out-of-domain → skip (no stale fallback)
                auto ks = g_keySlot.find(rc.key);
                if (ks == g_keySlot.end()) continue;
                if      (rc.kind == 0) emitSkinnedDraw(ks->second, *fr, skinnedCount);
                else if (rc.kind == 1) emitMultiMapDraw(ks->second, *fr, multiMapCount);
                else                   emitStaticDraw(ks->second, *fr, drawCount);
            }
            // Offscreen PLAIN-STATIC shadow casters (lanterns, wall fixtures) — the mover loop above
            // handles skinned / MM-head / rigid-LIVE, but a plain static is not a mover candidate, so
            // on first cell load a fixture behind the camera has no host caster record and casts no
            // shadow until it enters the frustum once (then "completes" as you turn — the reported
            // bug). The cache maintains a near-eye static-caster snapshot on the eviction sweep; re-
            // emit any not already in this frame's visible set so the host seeds the record regardless
            // of view direction. Statics don't move, so one sighting's record stays correct for the
            // cell; re-emitting every frame just keeps it refreshed cheaply (the host overwrites the
            // same absolute world). CACHED data only — emitStaticDraw does no NiTriShape deref — and
            // the host GPU-culls these offscreen draws from the COLOUR pass while keeping their caster
            // record, exactly the movers' contract.
            // Once-per-cell seed gate. A plain static's host caster record persists for the WHOLE
            // cell once it is drawn once: everMoved stays false so the host's compaction sweep never
            // expires it (forgerender.cpp:7349 gates expiry on everMoved), and the record is only
            // wiped on a cell change — which bumps g_cellEpoch and clears g_casterSlots host-side
            // (forgerender.cpp:7069). So re-emitting the same near static every frame is pure waste.
            // Seed each key once, keyed to its host SLOT: an eviction+re-upload lands on a fresh slot
            // (host record gone) so the identity mismatch re-seeds it, while a resident static keeps
            // its slot and stays skipped. The map is cleared on epoch change, matching the host wipe.
            static std::unordered_map<std::uint32_t, std::uint32_t> s_offscreenSeeded;  // cacheKey -> host slot
            static std::uint32_t s_offscreenSeededEpoch = 0xFFFFFFFFu;
            // Moving plain statics collected by the two loops below (kind 0 opaque, 1 alpha),
            // pose-refreshed and emitted after both, like the movers' s_reEmitRefresh.
            static std::vector<ReEmitCand> s_animStaticRefresh;   s_animStaticRefresh.clear();
            // "Moving" = moved within kSettleResend cache frames. MUST outlast the host's settle window
            // (kCasterSettleFrames 10, forgerender.cpp): the host keeps a mover's record past its
            // expiry only if its LAST sighting was >10 frames after its last move, so the re-send
            // has to keep reporting the part at rest for that long. dynamicHint (4) alone stopped
            // first, and a pause menu — the script stops turning the lantern — dropped its shadow.
            constexpr std::uint64_t kSettleResend = 30;
            auto movingStatic = [cacheFrame](const MGE::GeometryCache::CachedGeometry& ge) {
                return ge.dynamicHint > 0
                    || (ge.lastMoveFrame != 0 && cacheFrame - ge.lastMoveFrame <= kSettleResend);
            };
            if (s_offscreenSeededEpoch != g_cellEpoch) {
                s_offscreenSeededEpoch = g_cellEpoch;
                s_offscreenSeeded.clear();
            }
            if (wantStatic) {
                const auto& staticCasters = MGE::GeometryCache::nearStaticCasters();
                for (std::uint32_t skey : staticCasters) {
                    auto cit = cacheMap.find(skey);
                    if (cit == cacheMap.end()) continue;                      // stale key (evicted since the sweep)
                    const auto& e = cit->second;
                    if (s_visLookup.count(skey)) continue;                    // already emitted in the visible set
                    if (portalOwned(e)) continue;                            // inline portal block only (see above)
                    if (e.suppressedFrame == cacheFrame || e.offViewFrame == cacheFrame) continue;
                    // Precise per-frame classification (the sweep collected a padded superset).
                    if (e.isSky || e.isFP || e.isSkinned || e.isLandscape || e.blendEnable || e.isLive) continue;
                    if (hasBaseTex(e) && isMultiMapTex(e)) continue;   // MM → mover loop
                    if (!hasBaseTex(e) && e.isPickRoot) continue;                             // collision proxy
                    D3DXVECTOR3 c; float rad;
                    cacheWorldBounds(e, c, rad);
                    const float dx = c.x - DistantLand::eyePos.x;
                    const float dy = c.y - DistantLand::eyePos.y;
                    const float dz = c.z - DistantLand::eyePos.z;
                    if (dx * dx + dy * dy + dz * dz > r2) continue;           // precise near-eye cull
                    auto ks = g_keySlot.find(skey);
                    if (ks == g_keySlot.end()) continue;                      // never uploaded a host slot
                    // A MOVING plain static is the exception to the seed rule: the host flags it
                    // everMoved and its mover expiry forgets the record kMoverFresh frames after the
                    // last sighting, so one seed per cell lost its shadow the moment it left view.
                    // Tribunal's Light_MH_Rope_Lantern swings by SCRIPT — its NIF holds no controller
                    // at all — so "moving" is read from MOTION (movingStatic: the transform changed
                    // within kSettleResend frames), not from controllers. Frozen at its last value
                    // off screen; the re-send's ensureLive keeps it current, so a part that comes to
                    // rest drops back to the seed rule once the host has had time to call it settled
                    // (C4b keeps a settled record). Deferred: ensureLive must not run while this loop
                    // reads cacheMap.
                    if (movingStatic(e)) { s_animStaticRefresh.push_back({ skey, 0 }); continue; }
                    // H2-A: near-probe content — every frame (kProbeContentRadius). Cached data, like the seed.
                    if (dx * dx + dy * dy + dz * dz <= (kProbeContentRadius + rad) * (kProbeContentRadius + rad)) {
                        emitStaticDraw(ks->second, e, drawCount);
                        continue;
                    }
                    auto seedIt = s_offscreenSeeded.find(skey);
                    if (seedIt != s_offscreenSeeded.end() && seedIt->second == ks->second.slot) continue;
                    s_offscreenSeeded[skey] = ks->second.slot;   // seed (or re-seed on a new slot)
                    emitStaticDraw(ks->second, e, drawCount);
                }
            }
            // Offscreen BLENDED (alpha-over) casters — the lantern case. Blended fixtures cast via
            // the host ALPHA shadow path (refreshCasterRecord alphaCaster=true), fed by the VISIBLE
            // alpha draw list, so an off-screen blended lantern casts nothing until looked at. Push
            // the near ones into alphaCands so they sort + emit with the visible alpha and the host
            // registers their caster records. They draw in the alpha pass but, being off-screen, are
            // GPU frustum-culled from the visible image — only the shadow persists. Same CACHED-data,
            // near-eye, deduped-against-visible discipline as the opaque re-emit above.
            if (wantAlpha) {
                const auto& alphaCasters = MGE::GeometryCache::nearAlphaCasters();
                for (std::uint32_t akey : alphaCasters) {
                    auto cit = cacheMap.find(akey);
                    if (cit == cacheMap.end()) continue;               // stale key (evicted since sweep)
                    const auto& e = cit->second;
                    if (s_visLookup.count(akey)) continue;             // already in the visible alpha set
                    if (e.suppressedFrame == cacheFrame || e.offViewFrame == cacheFrame) continue;
                    if (!e.blendEnable || e.isSky || e.isFP || e.isSkinned || e.isLandscape || e.isLive) continue;
                    if (!hasBaseTex(e)) continue;                       // need a base map to mask/composite
                    const float* w = e.worldTransformD3D;
                    const float cx = e.boundsCenter[0], cy = e.boundsCenter[1], cz = e.boundsCenter[2];
                    const float wx = cx*w[0] + cy*w[4] + cz*w[8]  + w[12] - DistantLand::eyePos.x;
                    const float wy = cx*w[1] + cy*w[5] + cz*w[9]  + w[13] - DistantLand::eyePos.y;
                    const float wz = cx*w[2] + cy*w[6] + cz*w[10] + w[14] - DistantLand::eyePos.z;
                    if (wx*wx + wy*wy + wz*wz > r2) continue;          // precise near-eye cull
                    auto ks = g_keySlot.find(akey);
                    if (ks == g_keySlot.end()) continue;               // never uploaded a host slot
                    // Moving: every frame with a fresh pose, as in the opaque loop above.
                    if (movingStatic(e)) { s_animStaticRefresh.push_back({ akey, 1 }); continue; }
                    // Once-per-cell seed gate (shares s_offscreenSeeded; alpha/static keys are disjoint).
                    // A blended static lantern's alpha caster record is likewise persistent (everMoved
                    // false), so it need only enter the alpha pass once per cell to register.
                    auto aSeedIt = s_offscreenSeeded.find(akey);
                    if (aSeedIt != s_offscreenSeeded.end() && aSeedIt->second == ks->second.slot) continue;
                    s_offscreenSeeded[akey] = ks->second.slot;
                    alphaCands.push_back({ wx*fwdX + wy*fwdY + wz*fwdZ, &ks->second, &e, nullptr });
                }
            }
            // The moving statics both loops deferred: refresh the pose from the live node (a script
            // keeps turning an off-screen reference; only its draw is skipped), then emit. The cache pointer
            // ensureLive returns is node-stable, so alphaCands may hold it like the loop's own.
            // [anim-static] DIAG: is the moving-static re-emit reaching its parts? Kept on purpose
            // (animated-light investigation) — one line per 120 frames.
            static std::uint32_t s_asFrames = 0, s_asQueued = 0, s_asEmitted = 0, s_asNull = 0;
            ++s_asFrames;
            s_asQueued += (std::uint32_t)s_animStaticRefresh.size();
            if (s_asFrames >= 120) {
                std::uint32_t nAnimAll = 0;
                for (std::uint32_t k : MGE::GeometryCache::nearStaticCasters()) {
                    auto c2 = cacheMap.find(k);
                    if (c2 != cacheMap.end() && movingStatic(c2->second)) { ++nAnimAll; }
                }
                for (std::uint32_t k : MGE::GeometryCache::nearAlphaCasters()) {
                    auto c2 = cacheMap.find(k);
                    if (c2 != cacheMap.end() && movingStatic(c2->second)) { ++nAnimAll; }
                }
                LOG::logline("[anim-static] 120f: queued=%u emitted=%u ensureNull=%u movingInNearSets=%u",
                             s_asQueued, s_asEmitted, s_asNull, nAnimAll);
                s_asFrames = s_asQueued = s_asEmitted = s_asNull = 0;
            }
            for (const auto& rc : s_animStaticRefresh) {
                const double tpr0 = nowMs();
                const auto* fr = MGE::GeometryCache::ensureLive(rc.key);
                tailEnsureMs += nowMs() - tpr0;
                if (!fr) { ++s_asNull; continue; }                     // key gone → skip, no stale pose
                auto ks = g_keySlot.find(rc.key);
                if (ks == g_keySlot.end()) continue;
                ++s_asEmitted;
                if (rc.kind == 0) {
                    emitStaticDraw(ks->second, *fr, drawCount);
                } else {
                    const float* w = fr->worldTransformD3D;
                    const float cx = fr->boundsCenter[0], cy = fr->boundsCenter[1], cz = fr->boundsCenter[2];
                    const float wx = cx*w[0] + cy*w[4] + cz*w[8]  + w[12] - DistantLand::eyePos.x;
                    const float wy = cx*w[1] + cy*w[5] + cz*w[9]  + w[13] - DistantLand::eyePos.y;
                    const float wz = cx*w[2] + cy*w[6] + cz*w[10] + w[14] - DistantLand::eyePos.z;
                    alphaCands.push_back({ wx*fwdX + wy*fwdY + wz*fwdZ, &ks->second, fr, nullptr });
                }
            }
            // FP0 instrumentation: each skipped frame is a frame the body WOULD have
            // lingered pre-fix. A run ends when the re-emit condition stops matching
            // (eviction / visible again) — its length is the exact pre-fix linger.
            static std::uint32_t s_supRunFrames = 0, s_supRunMax = 0;
            if (suppressSkips > 0) {
                ++s_supRunFrames;
                if (suppressSkips > s_supRunMax) s_supRunMax = suppressSkips;
            } else if (s_supRunFrames > 0) {
                LOG::logline("[fp0] re-emit suppression run ended: %u frames (pre-fix linger), max %u draws/frame",
                             s_supRunFrames, s_supRunMax);
                s_supRunFrames = 0;
                s_supRunMax = 0;
            }
            // Same run-length shape, same reason: each frame counted here is a frame a despawned
            // part WOULD have hung in full view, so the run length IS the pre-fix ghost duration —
            // and it should read as a fraction of the 30-frame sweep interval that used to own it.
            // A run that never ends means something in view is permanently condemned: look there
            // before believing the fix.
            static std::uint32_t s_ghostRunFrames = 0, s_ghostRunMax = 0;
            if (ghostSkips > 0) {
                ++s_ghostRunFrames;
                if (ghostSkips > s_ghostRunMax) s_ghostRunMax = ghostSkips;
            } else if (s_ghostRunFrames > 0) {
                LOG::logline("[ghost] in-view despawn run ended: %u frames (pre-fix linger), max %u draws/frame",
                             s_ghostRunFrames, s_ghostRunMax);
                s_ghostRunFrames = 0;
                s_ghostRunMax = 0;
            }
        }
        const double tScanEnd = nowMs();   // Phase 0: offscreen-caster scan done; alpha merge/sort next
        tailScanMs = tScanEnd - tail0;

        // AT3: merge the captured blended DIPs (particles/smoke/flames + multimap/decal/untextured
        // blends the host cache pass doesn't own) captured LAST frame (g_capRecs) into the SAME
        // candidate list so ONE sort orders the whole blended set back-to-front. Depth uses the
        // CURRENT eye + forward against the record's absolute world-space centroid (no swim from the
        // 1-frame latency). The records are consumed (cleared) after emit; the geometry bytes stay
        // in g_capVertScratch/g_capIdxScratch for the kickoff to ship.
        {
        MGE_ZoneScopedN("geom:alphaMergeSort");   // AT3 merge + AT1 sort/pack (the alpha tail)
        if (wantAlpha) {
            for (const auto& rec : g_capRecs) {
                const float dx = rec.centroid[0] - DistantLand::eyePos.x;
                const float dy = rec.centroid[1] - DistantLand::eyePos.y;
                const float dz = rec.centroid[2] - DistantLand::eyePos.z;
                alphaCands.push_back({ dx * fwdX + dy * fwdY + dz * fwdZ, nullptr, nullptr, &rec });
            }
            // NIF fog-map overlays, depth-keyed like a cached blend (bound centre through the world).
            for (const FogCand& fc : g_fogCands) {
                const float* w = fc.e->worldTransformD3D;
                const float cx = fc.e->boundsCenter[0], cy = fc.e->boundsCenter[1], cz = fc.e->boundsCenter[2];
                const float wx = cx * w[0] + cy * w[4] + cz * w[8]  + w[12] - DistantLand::eyePos.x;
                const float wy = cx * w[1] + cy * w[5] + cz * w[9]  + w[13] - DistantLand::eyePos.y;
                const float wz = cx * w[2] + cy * w[6] + cz * w[10] + w[14] - DistantLand::eyePos.z;
                alphaCands.push_back({ wx * fwdX + wy * fwdY + wz * fwdZ, fc.si, fc.e, nullptr, true });
            }
        }

        // Far hero protos first (Phase 6): the host pulls them off the head of the list before it draws.
        const std::size_t heroProtoCount = emitHeroProtos(alphaCount);
        // AT1/AT3: back-to-front (descending view depth — farthest drawn first, MW's sort) then pack.
        if (!alphaCands.empty()) {
            std::sort(alphaCands.begin(), alphaCands.end(),
                      [](const AlphaCand& a, const AlphaCand& b) { return a.depth > b.depth; });
            std::size_t first = 0;
            const std::size_t alphaCap = IPC::kMaxAlphaDraws - heroProtoCount;
            if (alphaCands.size() > alphaCap) {
                // Over cap: drop the FARTHEST (sorted front) — the near draws matter most.
                first = alphaCands.size() - alphaCap;
                static bool logged = false;
                if (!logged) {
                    LOG::logline("!! [alpha] %zu blended shapes this frame > cap %u — farthest dropped",
                                 alphaCands.size(), IPC::kMaxAlphaDraws);
                    logged = true;
                }
            }
            g_alphaScratch.reserve((alphaCands.size() - first) * sizeof(IPC::AlphaDrawWire));
            for (std::size_t i = first; i < alphaCands.size(); ++i) {
                if (alphaCands[i].cap) {
                    emitCapturedAlphaDraw(*alphaCands[i].cap, alphaCount);
                } else if (alphaCands[i].fog) {
                    emitFogMapDraw(*alphaCands[i].si, *alphaCands[i].e, alphaCount);
                } else {
                    emitAlphaDraw(*alphaCands[i].si, *alphaCands[i].e, alphaCount);
                }
            }
            // Bring-up diagnostic: name the set (what the alpha list actually IS — if the
            // in-game "sorted" the eye notices isn't in here, it's an AT3 leftover, not a draw
            // bug). Re-arms whenever the COUNT changes, not once per session: the list at the
            // first frame that has any alpha is the loading-screen scene, and the part being
            // asked about is routinely an actor that streams in later (the NPC belt did exactly
            // that — absent from the frame-0 dump, present in every frame after). Session-capped
            // so a scene whose particle count flickers cannot flood the log.
            static std::size_t s_lastAlphaCount = (std::size_t)-1;
            static unsigned    s_alphaDumps = 0;
            if (alphaCands.size() != s_lastAlphaCount && s_alphaDumps < 20u) {
                s_lastAlphaCount = alphaCands.size();
                ++s_alphaDumps;
                // Printed in DRAW order, which is the sorted order — back to front. An item that
                // paints over something it should sit behind is one whose row is BELOW the other's
                // while its depth says it is further away.
                LOG::logline(">> [alpha-cap] %zu blended shapes this frame (%zu captured AT3), draw order:",
                             alphaCands.size(), g_capRecs.size());
                const std::size_t nDump = (alphaCands.size() < 24u) ? alphaCands.size() : 24u;
                for (std::size_t i = 0; i < nDump; ++i) {
                    const auto& c = alphaCands[i];
                    if (c.cap) {
                        LOG::logline(">> [alpha-cap] #%zu depth=%.0f CAPTURED tex=%u vc=%u tri=%u blend=%u/%u matA=%.2f vcs=%u",
                                     i, c.depth, c.cap->texIndex, c.cap->vertexCount, c.cap->indexCount / 3,
                                     c.cap->srcBlend, c.cap->destBlend, c.cap->matAlpha, c.cap->vColSource);
                    } else {
                        const auto& e = *c.e;
                        LOG::logline(">> [alpha-cap] #%zu depth=%.0f tex=%s vc=%u tri=%u blend=%u/%u matA=%.2f",
                                     i, c.depth, e.textureName ? e.textureName : "(null)",
                                     e.vertexCount, e.triangleCount, e.srcBlend, e.destBlend, e.matDiffuse[3]);
                    }
                }
            }
        }
        }   // geom:alphaMergeSort

        // AT3: the captured RECORDS are now consumed (emitted as wire items). Clear them + the
        // per-frame texture memo so this frame's scene>=1 captures start fresh; the geometry BYTES
        // (g_capVertScratch/g_capIdxScratch) stay for the kickoff assign to ship, then are cleared
        // there. On !wantAlpha frames the records were never merged — drop them so they can't
        // accumulate (and drop the bytes too, since nothing will ship them).
        g_capturedEmitted = wantAlpha ? (std::uint32_t)g_capRecs.size() : 0u;
        g_capRecs.clear();
        g_capTexMemo.clear();
        if (!wantAlpha) {
            g_capVertScratch.clear();
            g_capIdxScratch.clear();
        }

        // ---- FP2 OFF-VIEW TAIL: the hidden 1st-person body ----------------------------------------
        // Walked this frame only while an MWSE mod poses it (GeometryCache g_offViewBodyLive), and
        // skipped by every emit path above (dispatch + the re-emit loops test offViewFrame). Emitted
        // HERE, LAST on each of the three lists, with that list's OffView bit: every main-view walk
        // on the host fills these slots and skips the draw, and because nothing follows them no other
        // part's slot moves. The casters and the reflections draw them. Classified in dispatch's own
        // order (skinned first, then multimap, then static). BLENDED rigid parts (a held candle's flames) go
        // on the alpha list flagged kAlphaCullOffView: shadow casters only, never drawn (not in reflections).
        {
            static std::uint32_t s_lastSk = ~0u, s_lastMM = ~0u, s_lastSt = ~0u;
            std::uint32_t nSk = 0, nMM = 0, nSt = 0;
            g_emitOffView = true;
            for (std::uint32_t key : MGE::GeometryCache::offViewBodyKeys()) {
                auto cit = cacheMap.find(key);
                if (cit == cacheMap.end()) continue;
                const auto& e = cit->second;
                if (e.offViewFrame != g_buildCacheFrame || e.isFP || e.isSky) continue;
                auto ks = g_keySlot.find(key);
                if (ks == g_keySlot.end()) continue;   // not uploaded yet (first sight)
                if (e.isSkinned) {
                    if (wantSkinned) { emitSkinnedDraw(ks->second, e, skinnedCount); ++nSk; }
                    continue;
                }
                if (e.isPickRoot) continue;
                const bool isMM = hasBaseTex(e) && isMultiMapTex(e);
                if (e.blendEnable) {
                    // A blended rigid part (the held candle's flames) goes on the ALPHA list as a shadow-only
                    // caster: in 3rd person the main-view alpha draw registers it, in 1st person nothing did, so
                    // the flames cast only from the records 3rd person left behind — frozen where the view
                    // switched (user 2026-12-07: "in FP after movement flames disappear").
                    if (wantAlpha && !isMM) {
                        const std::size_t at = g_alphaScratch.size();
                        emitAlphaDraw(ks->second, e, alphaCount);
                        if (g_alphaScratch.size() > at) {
                            IPC::AlphaDrawWire* w = reinterpret_cast<IPC::AlphaDrawWire*>(g_alphaScratch.data() + at);
                            w->cullFlags |= IPC::kAlphaCullOffView;
                        }
                    }
                    continue;
                }
                if (isMM) {
                    if (wantMM) { emitMultiMapDraw(ks->second, e, multiMapCount, g_multiMapScratch, /*blended=*/false); ++nMM; }
                } else if (wantStatic) {
                    emitStaticDraw(ks->second, e, drawCount);
                    ++nSt;
                }
            }
            g_emitOffView = false;
            if (nSk != s_lastSk || nMM != s_lastMM || nSt != s_lastSt) {
                LOG::logline("[fp2] off-view body shipped: skinned=%u multimap=%u static=%u (keys=%zu)",
                             nSk, nMM, nSt, MGE::GeometryCache::offViewBodyKeys().size());
                s_lastSk = nSk; s_lastMM = nMM; s_lastSt = nSt;
            }
        }

        // Phase 0: publish the build-split. tailMs covers the offscreen-caster re-emit + live
        // near-actor pose refresh + alpha merge/sort/pack (everything after the two main loops).
        const double tBuildEnd = nowMs();
        tailMs = tBuildEnd - tail0;
        tailAlphaMs = tBuildEnd - tScanEnd;   // alpha merge + sort + pack (worker-safe, but not the scan)
        g_lastBuildEnsureLiveMs = ensureLiveMs;
        g_lastBuildEmitMs       = emitMs;
        g_lastBuildTailMs       = tailMs;
        g_lastBuildTailEnsureMs = tailEnsureMs;
        g_lastBuildTailScanMs   = tailScanMs;
        g_lastBuildTailAlphaMs  = tailAlphaMs;
        g_lastBuildKeys         = visitedKeys;
        const std::uint32_t captures = MGE::GeometryCache::liveCaptureCount() - cap0;
        g_lastBuildCaptures     = captures;

        // Stage 0 sub-probe plots (no-ops without Tracy): the same split as [hb], but per-frame
        // so a spike frame's carrier is directly readable off the timeline.
        MGE_TracyPlot("build ensureLive ms", ensureLiveMs);
        MGE_TracyPlot("build emit ms", emitMs);
        MGE_TracyPlot("build tailScan ms", tailScanMs);
        MGE_TracyPlot("build tailAlpha ms", tailAlphaMs);
        MGE_TracyPlot("build captures", (std::int64_t)captures);
        MGE_TracyPlot("build alphaCands", (std::int64_t)alphaCands.size());

        // [bspike] (panel toggle, default OFF): one line naming WHICH component carried a slow build
        // and whether it aligns with an eviction sweep or a capture burst. Hard-throttled >=1s
        // apart + session cap — spike logging on this hot path has collapsed the frame before.
        const double buildTotal = tBuildEnd - tFn0;
        static double s_buildEma = 0.0;
        s_buildEma = (s_buildEma == 0.0) ? buildTotal : s_buildEma * 0.95 + buildTotal * 0.05;
        if (g_buildSpikeLog && buildTotal > std::max(1.5 * s_buildEma, 1.2)) {
            static double   s_lastSpikeLogMs = 0.0;
            static unsigned s_spikeLogged    = 0;
            if (tBuildEnd - s_lastSpikeLogMs >= 1000.0 && s_spikeLogged < 64) {
                s_lastSpikeLogMs = tBuildEnd;
                ++s_spikeLogged;
                LOG::logline("!! [bspike] build=%.2f ema=%.2f ensure=%.2f emit=%.2f scan=%.2f alpha=%.2f tailLive=%.2f "
                             "keys=%u captures=%u deferred=%u alphaCands=%zu movers=%zu cache=%zu sweepAge=%u",
                             buildTotal, s_buildEma, ensureLiveMs, emitMs, tailScanMs, tailAlphaMs,
                             tailEnsureMs, visitedKeys, captures, capDeferred, alphaCands.size(),
                             MGE::GeometryCache::moverCandidates().size(), cacheMap.size(),
                             MGE::GeometryCache::framesSinceEvictSweep());
            }
        }
    }

    // Tier 3a: gather this frame's point lights into g_lightScratch as PointLightWire[]. Source is
    // the MGE scene-graph snapshot (MGE::SceneGraph::pointLights()) — the same NI::PointLight POD
    // the FFE many-lights path consumes — read under the SnapshotReadLock (the async walk swaps the
    // vector atomically). World-space, no culling (Tier 3a is correctness-first; the frag loops the
    // whole set). Diffuse is already dimmer-scaled; pointLightMult is baked here (1.0 on the main
    // cache path → identity). Clamped to kMaxPointLights (logged once if exceeded). Returns the count.
    std::uint32_t buildLightList() {
        MGE_ZoneScopedN("build:lights");
        if (!g_lightVec) {
            return 0;
        }
        // The main cache color path (rendercachedcolor.cpp) renders the SAME opaque set Forge does
        // and passes pointLightMult = 1.0f, so bake 1.0 (kept explicit for future per-frame scaling).
        constexpr float pointLightMult = 1.0f;

        // Stage 4b feed: how long this builder stalls acquiring the walk-thread snapshot lock.
        // Plotted (not zoned — the lock must outlive any acquisition scope); >0.1ms stalls
        // coinciding with build spikes are the go-signal for the RCU snapshot swap.
        const double tLock0 = nowMs();
        // THIS frame's lights, never the previous walk's: the poses beside them are read live at this build, so a
        // one-frame-stale snapshot puts every carried light a frame behind its own actor — and the async walk
        // landed before or after this read by race, so walking torch-bearers' shadows alternated correct/skewed
        // every other frame (flickertorch, 2026-12-20). The walk starts at BeginScene(0); the wait is ~0.
        {
            static uint32_t s_waitTimeouts = 0;
            if (!MGE::SceneGraph::waitForCurrentSnapshot(4.0) && (s_waitTimeouts++ % 300u) == 0u) {
                LOG::logline("!! [light] snapshot wait timed out (4 ms) — lights read from the previous walk (%u timeouts)",
                             s_waitTimeouts);
            }
        }
        MGE::SceneGraph::SnapshotReadLock lk;
        MGE_TracyPlot("lights snapshotLock ms", nowMs() - tLock0);
        const auto& lights = MGE::SceneGraph::pointLights();

        // Frustum cull (host GPU shrink): only the NEAR scene consumes point lights
        // (opaque.frag/multimap.frag loop them; statics/distantland don't), and a light's
        // contribution is EXACTLY zero beyond 2·radius (the shader's smoothstep cutoff).
        // So a light whose 2r sphere misses the game frustum can't touch any lit pixel —
        // drop it before it costs every pixel a loop iteration. This also makes the
        // kMaxPointLights cap meaningful: cull first, THEN cap, so a dense cell keeps the
        // lights that can actually show (was: arbitrary first-128 of the snapshot order).
        D3DXMATRIX lightVP;
        D3DXMatrixMultiply(&lightVP, &DistantLand::mwView, &DistantLand::mwProj);
        const ViewFrustum lightFrustum(&lightVP);

        g_lightScratch.clear();
        g_lightGoboScratch.clear();
        g_playerLightPatch.clear();
        std::uint32_t count = 0;
        std::uint32_t culled = 0;
        // INTERIORS ship the WHOLE cell's lights (tasks/forge-gi.md "I1 landed", user 2026-10-20: "it is a
        // fixed area"): probe GI, its captures and the probe oracle light what the camera does not see,
        // and a frustum-culled list left them with the 14-16 lights in view of a guild that has many
        // more. The main view's froxel binning keeps an off-screen light off every pixel. The cap holds.
        const bool interior = !MWBridge::get()->IsExterior();
        std::uint32_t wouldCull = 0;
        // [npc-torch-diag] (2026-12-07, uncommitted probe): an NPC's carried torch makes the room's shadows jitter
        // while the NPC's own stays steady. Track ONE actor-owned light (the first seen, by source) and log per
        // second: path, mean/max frame step, the largest step-to-step change (jerk), and frames whose position did
        // not change at all (a stalled snapshot while the light is moving).
        static const void* s_ntSrc = nullptr;
        static bool   s_ntSeen = false, s_ntHave = false;
        static float  s_ntPrev[3] = {}, s_ntPrevStep = 0.0f;
        static float  s_ntPath = 0.0f, s_ntMax = 0.0f, s_ntJerk = 0.0f;
        static unsigned s_ntFrames = 0, s_ntStalls = 0;
        static double s_ntT0 = 0.0;
        s_ntSeen = false;
        for (const auto& pl : lights) {
            if (!pl.carried && pl.ownerBase) {
                const uint32_t ty = *reinterpret_cast<const uint32_t*>(static_cast<const char*>(pl.ownerBase) + 0x4);
                if ((ty == '_CPN' || ty == 'AERC') && (!s_ntSrc || s_ntSrc == pl.source)) {
                    if (s_ntSrc != pl.source) { s_ntSrc = pl.source; s_ntHave = false; }
                    s_ntSeen = true;
                    const float* p = pl.worldPos;
                    if (s_ntHave) {
                        const float dx = p[0] - s_ntPrev[0], dy = p[1] - s_ntPrev[1], dz = p[2] - s_ntPrev[2];
                        const float step = std::sqrt(dx * dx + dy * dy + dz * dz);
                        s_ntPath += step;
                        s_ntMax = std::max(s_ntMax, step);
                        s_ntJerk = std::max(s_ntJerk, std::fabs(step - s_ntPrevStep));
                        if (step == 0.0f) ++s_ntStalls;
                        s_ntPrevStep = step;
                    }
                    std::memcpy(s_ntPrev, p, sizeof s_ntPrev);
                    s_ntHave = true;
                    ++s_ntFrames;
                }
            }
        }
        if (!s_ntSeen) { s_ntSrc = nullptr; s_ntHave = false; }
        // OVER THE CAP, KEEP THE NEAREST (12-19). The list used to stop at the cap in SNAPSHOT order, which
        // is cell-load order: the docks (more than 128 in view) lit a different set after a fly-in than
        // after a load, and panning changed it. Rank every candidate (in-frustum outside, all inside) by
        // the distance from the eye to its lit sphere, and keep the cap's worth.
        static std::vector<std::uint8_t> s_keep;
        static std::vector<std::pair<float, std::uint32_t>> s_rank;
        s_keep.assign(lights.size(), 1u);
        s_rank.clear();
        {
            const float ex = DistantLand::eyePos.x, ey = DistantLand::eyePos.y, ez = DistantLand::eyePos.z;
            for (std::uint32_t i = 0; i < (std::uint32_t)lights.size(); ++i) {
                const auto& pl = lights[i];
                BoundingSphere bs;
                bs.center = D3DXVECTOR3(pl.worldPos[0], pl.worldPos[1], pl.worldPos[2]);
                bs.radius = 2.0f * pl.radius;
                if (!interior && lightFrustum.ContainsSphere(bs) == ViewFrustum::OUTSIDE) { continue; }
                const float dx = pl.worldPos[0] - ex, dy = pl.worldPos[1] - ey, dz = pl.worldPos[2] - ez;
                s_rank.emplace_back(std::sqrt(dx * dx + dy * dy + dz * dz) - bs.radius, i);
            }
            {   // census (verbose, ~5 s): snapshot lights / candidates (in frustum) / kept
                static std::uint32_t s_census = 0;
                if (LOG::verbose() && (++s_census % 300u) == 0u) {
                    LOG::logline("-- [light] census: %zu snapshot, %zu candidates, cap %u, eye (%.0f %.0f %.0f)",
                                 lights.size(), s_rank.size(), IPC::kMaxPointLights, ex, ey, ez);
                }
            }
            if (s_rank.size() > IPC::kMaxPointLights) {
                std::nth_element(s_rank.begin(), s_rank.begin() + IPC::kMaxPointLights, s_rank.end());
                for (std::size_t k = IPC::kMaxPointLights; k < s_rank.size(); ++k) { s_keep[s_rank[k].second] = 0u; }
                static std::size_t s_overLogged = 0;
                if (s_rank.size() > s_overLogged + 32u) {
                    LOG::logline("!! [light] %zu candidate point lights > cap %u: kept the nearest",
                                 s_rank.size(), IPC::kMaxPointLights);
                    s_overLogged = s_rank.size();
                }
            }
        }
        {
            const double tn = nowMs();
            if (s_ntT0 == 0.0) s_ntT0 = tn;
            if (tn - s_ntT0 >= 1000.0) {
                if (s_ntFrames) {
                    LOG::logline(">> [npc-torch-diag] 1s: frames=%u path %.1f u mean step %.2f max %.2f | jerk %.2f | stalls %u | at (%.0f %.0f %.0f)",
                                 s_ntFrames, s_ntPath, s_ntPath / std::max(1u, s_ntFrames), s_ntMax, s_ntJerk, s_ntStalls,
                                 s_ntPrev[0], s_ntPrev[1], s_ntPrev[2]);
                }
                s_ntT0 = tn; s_ntFrames = s_ntStalls = 0; s_ntPath = s_ntMax = s_ntJerk = 0.0f;
            }
        }
        for (const auto& pl : lights) {
            // P2: resolve persistent identity BEFORE the frustum cull so a light that steps
            // off-screen keeps its id + lastPos updated (it can't recycle just for being culled).
            std::uint32_t id = 0, flags = 0;
            {
                const float* p = pl.worldPos;
                auto it = g_lightTracks.find(pl.source);
                if (it == g_lightTracks.end()) {
                    LightTrack t{};
                    t.id = g_nextLightId++; t.lastFrame = g_frame;
                    t.lastPos[0] = p[0]; t.lastPos[1] = p[1]; t.lastPos[2] = p[2];
                    g_lightTracks.emplace(pl.source, t);
                    id = t.id;
                    flags = IPC::kLightFlagNew;
                } else {
                    LightTrack& t = it->second;
                    const float dx = p[0] - t.lastPos[0];
                    const float dy = p[1] - t.lastPos[1];
                    const float dz = p[2] - t.lastPos[2];
                    const float d2 = dx*dx + dy*dy + dz*dz;
                    const float jump = std::max(2.0f * pl.radius, kLightIdJumpFloor);
                    if ((g_frame - t.lastFrame) > kLightIdGapFrames || d2 > jump * jump) {
                        t.id = g_nextLightId++;       // recycled address -> new light
                        flags = IPC::kLightFlagNew;
                    } else if (d2 > kLightMovedEps * kLightMovedEps) {
                        flags = IPC::kLightFlagMoved;
                    }
                    id = t.id;
                    t.lastFrame  = g_frame;
                    t.lastPos[0] = p[0]; t.lastPos[1] = p[1]; t.lastPos[2] = p[2];
                }
            }
            // ACTOR-HELD LIGHT SMOOTHING (2026-12-07). MW updates an NPC's skeleton on every OTHER frame
            // (measured on the gallery save: the torch's AttachLight, its parent and the Shield bone all
            // held still on exactly half the frames, at the walk and at Present alike). The NPC steps at
            // half rate and its own shadow steps with it, but every shadow its torch throws on the room
            // swings over a long lever arm, so the room's shadows judder (user: "the NPC's shadow looks
            // more stable vs the surrounding objects' shadows which jitter a lot"). On a held frame right
            // after a change the light goes one frame further along its own velocity; two held frames
            // mean it stopped, and it holds. The player's light is rebuilt from its root (carried) instead.
            double smoothEx[3];
            bool   smoothOn = false;
            if (!pl.carried && pl.ownerBase) {
                const uint32_t ty = *reinterpret_cast<const uint32_t*>(static_cast<const char*>(pl.ownerBase) + 0x4);
                auto tit = g_lightTracks.find(pl.source);
                if ((ty == '_CPN' || ty == 'AERC') && tit != g_lightTracks.end() && !(flags & IPC::kLightFlagNew)) {
                    LightTrack& t = tit->second;
                    const double* raw = pl.worldPosExact;
                    const bool changed = raw[0] != t.rawPrev[0] || raw[1] != t.rawPrev[1] || raw[2] != t.rawPrev[2];
                    if (changed) {
                        const std::uint32_t gap = t.changeFrame ? (g_frame - t.changeFrame) : 0u;
                        double v2 = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            t.vel[c] = (gap >= 1u && gap <= 3u) ? (raw[c] - t.rawChange[c]) / (double)gap : 0.0;
                            v2 += t.vel[c] * t.vel[c];
                        }
                        if (v2 > 40.0 * 40.0) { t.vel[0] = t.vel[1] = t.vel[2] = 0.0; }   // a jump, not a walk
                        std::memcpy(t.rawChange, raw, sizeof t.rawChange);
                        t.changeFrame = g_frame;
                    } else if (t.changeFrame && g_frame - t.changeFrame == 1u) {
                        for (int c = 0; c < 3; ++c) smoothEx[c] = raw[c] + t.vel[c];
                        smoothOn = true;
                    }
                    std::memcpy(t.rawPrev, raw, sizeof t.rawPrev);
                    if (pl.source == s_ntSrc) {   // [npc-torch-diag] the EMITTED position's stalls
                        static double s_emPrev[3] = {};
                        static unsigned s_emN = 0, s_emStall = 0;
                        static double s_emT0 = 0.0;
                        const double* e = smoothOn ? smoothEx : raw;
                        ++s_emN;
                        if (e[0] == s_emPrev[0] && e[1] == s_emPrev[1] && e[2] == s_emPrev[2]) ++s_emStall;
                        std::memcpy(s_emPrev, e, sizeof s_emPrev);
                        const double tn = nowMs();
                        if (s_emT0 == 0.0) s_emT0 = tn;
                        if (tn - s_emT0 >= 1000.0) {
                            LOG::logline(">> [npc-torch-diag] emitted 1s: frames=%u stalls=%u", s_emN, s_emStall);
                            s_emT0 = tn; s_emN = s_emStall = 0;
                        }
                    }
                }
            }

            BoundingSphere ls;
            ls.center = D3DXVECTOR3(pl.worldPos[0], pl.worldPos[1], pl.worldPos[2]);
            ls.radius = 2.0f * pl.radius;
            if (lightFrustum.ContainsSphere(ls) == ViewFrustum::OUTSIDE) {
                if (!interior) {
                    ++culled;
                    continue;
                }
                ++wouldCull;
            }
            if (!s_keep[(std::size_t)(&pl - lights.data())]) { continue; }   // over the cap: a nearer light holds the slot
            if (count >= IPC::kMaxPointLights) {
                static bool logged = false;
                if (!logged) {
                    LOG::logline("!! [light] %zu in-frustum point lights this frame > cap %u — extra dropped (Tier 3b clustering lifts this)",
                                 lights.size() - culled, IPC::kMaxPointLights);
                    logged = true;
                }
                break;
            }
            // Magic-light falloff classification — mirror of the engine-emit PPL path
            // (ffeshader.cpp:1132-1167). The snapshot ships raw NiPointLight attenuation and
            // the host frag evaluates c + l·d + q·d² verbatim, so MW's magic-light encodings
            // need the same rewrites (FFE's post-memset default is c=0.33, l=0, q=0):
            //   x > 0              — standard placed light: ship as-is.
            //   z > 0 (x == 0)     — MCP-patched magic light: quadratic-only, over-bright diffuse.
            //   y == 0.10000001f   — projectile light (MW hardcodes {0, 3/30, 0}): FFE's brighter
            //                        pure-quadratic replacement, colour/position unchanged.
            //   y > 0              — Light magic effect {0, 3/(22·mag), 0}: brightness override +
            //                        quadratic falloff + Z lift. FFE's half-lambert ambient weight
            //                        has no wire lane / frag term — known fidelity gap (backface
            //                        glow-through is dimmer than PPL).
            constexpr float kFFEDefaultFalloffConstant = 0.33f;
            float diffuse[3] = { pl.diffuse[0], pl.diffuse[1], pl.diffuse[2] };
            float falloff[3] = { pl.falloff[0], pl.falloff[1], pl.falloff[2] };
            float zLift = 0.0f;
            if (falloff[0] <= 0.0f) {
                if (falloff[2] > 0.0f) {
                    diffuse[0] *= kFFEDefaultFalloffConstant;
                    diffuse[1] *= kFFEDefaultFalloffConstant;
                    diffuse[2] *= kFFEDefaultFalloffConstant;
                    falloff[0] = kFFEDefaultFalloffConstant;
                    falloff[1] = 0.0f;
                    falloff[2] = kFFEDefaultFalloffConstant * falloff[2];
                } else if (falloff[1] == 0.10000001f) {
                    falloff[0] = kFFEDefaultFalloffConstant;
                    falloff[1] = 0.0f;
                    falloff[2] = 5e-5f;
                } else if (falloff[1] > 0.0f) {
                    const float brightness = 0.25f + 1e-4f / falloff[1];
                    diffuse[0] = brightness;
                    diffuse[1] = brightness;
                    diffuse[2] = brightness;
                    falloff[0] = kFFEDefaultFalloffConstant;
                    falloff[2] = 0.5555f * falloff[1] * falloff[1];
                    falloff[1] = 0.0f;
                    zLift = 25.0f;
                }
            }

            IPC::PointLightWire w;
            // CAMERA-RELATIVE: light positions are compared against the (now camera-relative)
            // WorldPos in the frag, so shift them by -eye too (see buildDrawList).
            // Exact under ExactPos kRigid, like the rigid entries the light shades.
            // The carried torch is rebuilt from the body root this payload bakes the body against
            // (its walk may be a frame older on the async snapshot) and joins the fire-time patch.
            const bool carriedFix = pl.carried && pl.carriedLocalValid && g_playerBakeValid;
            if (carriedFix) {
                const float* L = pl.carriedLocal;
                const float* Mb = g_playerBakeM;
                double ex[3];
                float  st[3];
                for (int c = 0; c < 3; ++c) {
                    ex[c] = g_playerBake[c] + (double)(L[0] * Mb[0 * 3 + c] + L[1] * Mb[1 * 3 + c] + L[2] * Mb[2 * 3 + c]);
                    st[c] = (float)ex[c];
                }
                MGE::ExactPos::rel(w.posRadius, st, ex, MGE::ExactPos::on(MGE::ExactPos::kRigid));
                // [carried-diag] (2026-12-07, uncommitted probe): the 1st-person carried candle's shadow
                // swings. ONE line per second for the whole session: how far the light travelled in the
                // body root's frame (arm motion), how far the root moved (walking), the largest single
                // frame step, and the local position range.
                {
                    static float  s_prevL[3] = {};
                    static double s_prevB[3] = {};
                    static bool   s_have = false;
                    static double s_t0 = 0.0;
                    static unsigned s_frames = 0;
                    static float  s_pathL = 0.0f, s_pathB = 0.0f, s_maxStep = 0.0f;
                    static float  s_lo[3] = { 1e9f, 1e9f, 1e9f }, s_hi[3] = { -1e9f, -1e9f, -1e9f };
                    if (s_have) {
                        const float dL = std::sqrt((L[0] - s_prevL[0]) * (L[0] - s_prevL[0]) + (L[1] - s_prevL[1]) * (L[1] - s_prevL[1])
                                                   + (L[2] - s_prevL[2]) * (L[2] - s_prevL[2]));
                        const double b0 = g_playerBake[0] - s_prevB[0], b1 = g_playerBake[1] - s_prevB[1], b2 = g_playerBake[2] - s_prevB[2];
                        s_pathL += dL;
                        s_pathB += (float)std::sqrt(b0 * b0 + b1 * b1 + b2 * b2);
                        s_maxStep = (std::max)(s_maxStep, dL);
                    }
                    for (int c = 0; c < 3; ++c) { s_lo[c] = (std::min)(s_lo[c], L[c]); s_hi[c] = (std::max)(s_hi[c], L[c]); }
                    std::memcpy(s_prevL, L, sizeof s_prevL);
                    std::memcpy(s_prevB, g_playerBake, sizeof s_prevB);
                    s_have = true;
                    ++s_frames;
                    const double tNow = nowMs();
                    if (s_t0 == 0.0) s_t0 = tNow;
                    if (tNow - s_t0 >= 1000.0) {
                        LOG::logline(">> [carried-diag] 1s: frames=%u light path in body frame %.1f u (max step %.1f) | body moved %.1f u | "
                                     "local x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f",
                                     s_frames, s_pathL, s_maxStep, s_pathB, s_lo[0], s_hi[0], s_lo[1], s_hi[1], s_lo[2], s_hi[2]);
                        s_t0 = tNow; s_frames = 0; s_pathL = s_pathB = s_maxStep = 0.0f;
                        for (int c = 0; c < 3; ++c) { s_lo[c] = 1e9f; s_hi[c] = -1e9f; }
                    }
                }
            } else if (smoothOn) {
                const float st[3] = { (float)smoothEx[0], (float)smoothEx[1], (float)smoothEx[2] };
                MGE::ExactPos::rel(w.posRadius, st, smoothEx, MGE::ExactPos::on(MGE::ExactPos::kRigid));
            } else {
                MGE::ExactPos::rel(w.posRadius, pl.worldPos, pl.worldPosExact,
                                   MGE::ExactPos::on(MGE::ExactPos::kRigid));
            }
            w.posRadius[2] += zLift;
            w.posRadius[3] = pl.radius;
            w.color[0] = diffuse[0] * pointLightMult;
            w.color[1] = diffuse[1] * pointLightMult;
            w.color[2] = diffuse[2] * pointLightMult;
            if (pl.fixture) { flags |= IPC::kLightFlagFixture; }   // ESM fixture → host shadow-priority boost
            if (pl.carried) { flags |= IPC::kLightFlagCarried; }   // player's held light → host renders it dynamic
            w.color[3] = IPC::packLightIdFlags(id, flags);   // P2 identity lane (shader ignores .w)
            w.falloff[0] = falloff[0];
            w.falloff[1] = falloff[1];
            w.falloff[2] = falloff[2];
            w.falloff[3] = 0.0f;
            const std::size_t at = g_lightScratch.size();
            g_lightScratch.resize(at + sizeof(w));
            memcpy(g_lightScratch.data() + at, &w, sizeof(w));
            if (carriedFix) {
                g_playerLightPatch.push_back((std::uint32_t)(at + offsetof(IPC::PointLightWire, posRadius)));
            }
            g_lightGoboScratch.push_back({ pl.goboIdHash, pl.goboRot });
            ++count;
        }
        // G3: the gobo side array rides the SAME blob, after the PointLightWire[] (geomwire.h
        // LightGoboWire): lightBytes = count * 56 tells the host it is there.
        if (count > 0) {
            const std::size_t at = g_lightScratch.size();
            const std::size_t sz = g_lightGoboScratch.size() * sizeof(IPC::LightGoboWire);
            g_lightScratch.resize(at + sz);
            memcpy(g_lightScratch.data() + at, g_lightGoboScratch.data(), sz);
        }

        // Census (on change): the cell's lights indoors, and how many the old frustum cull dropped.
        {
            static std::size_t s_total = ~std::size_t(0);
            static bool s_interior = false;
            if (interior != s_interior || (interior && lights.size() != s_total)) {
                s_interior = interior;
                s_total = lights.size();
                if (interior) {
                    LOG::logline(">> [light] interior census: %zu point lights, %u shipped (cap %u), %u off-frustum (the exterior cull would drop them)",
                                 lights.size(), count, IPC::kMaxPointLights, wouldCull);
                }
            }
        }

        // Evict identity entries whose light hasn't been seen in a long time (cell changes drop
        // whole lantern sets — their pointers age out here so the map stays bounded and a future
        // NiLight reusing an old address is guaranteed a fresh id via the not-found path).
        for (auto it = g_lightTracks.begin(); it != g_lightTracks.end(); ) {
            if (g_frame - it->second.lastFrame > kLightTrackEvict) {
                it = g_lightTracks.erase(it);
            } else {
                ++it;
            }
        }
        return count;
    }

    // P2b — WHICH OF THE FIVE SKY ELEMENTS IS THIS.
    //
    // The base-map NAME is the only thing MW's sky subtree carries that identifies an element, and
    // it is a reliable one: the shapes are engine-built from a fixed texture set. Verified against
    // the in-game `[sk-diag]` census (14 shapes, exterior, clear):
    //
    //   (none)                  vc=32  order=0      -> DOME    the untextured atmosphere gradient
    //   Tx_Stars*.tga           vc=6..85 order=1..7 -> STARS   incl. Tx_Stars_Nebula*_02.tga
    //   tx_sun_05.dds           vc=4   order=8      -> SUN
    //   tx_mooncircle_full_M|S  vc=4   order=9,11   -> MOON    the shadow layer under each disc
    //   tx_masser_*/tx_secunda_*vc=4   order=10,12  -> MOON    the lit disc
    //   Tx_Sky_Clear.dds        vc=65  order=13     -> CLOUD   Tx_Sky_<weather> per preset
    //
    // ⚠ THE NAMES ARRIVE IN MIXED FORM — bare (`Tx_Stars.tga`) and path-prefixed
    // (`Data Files\Textures\tx_sun_05.dds`) in the SAME census — so every test is a
    // case-insensitive SUBSTRING over the whole string, never a prefix or an equality.
    //
    // ⚠ ORDER MATTERS ONCE, and only once: nothing else here can match a moon, but "secunda"
    // contains "cun" and not "sun", so the SUN test is safe wherever it sits. The moons are still
    // tested first because that is the ordering the reader will assume is load-bearing.
    //
    // ⚠ "sky_" IS ONLY SAFE BECAUSE THIS FUNCTION IS SKY-ONLY. Bloodmoon's whole architecture and
    // terrain set is named `TX_Sky_*` (Tx_Sky_FA_Pine_01, Tx_Sky_crops_01, ...). Those are world
    // meshes and never reach this function — it is called from the sky-list build, over entries the
    // scene walk already flagged isSky. Do not lift this test anywhere else.
    IPC::SkyClass classifySky(const char* texName, bool hasTexture,
                              std::uint32_t vertexCount, std::uint32_t triangleCount) {
        // The dome is the ONE shape with no base map, which is also exactly what makes it the one
        // the Hosek-Wilkie field can replace: it carries no MW art, only a baked gradient.
        if (!hasTexture || !texName) { return IPC::kSkyClassDome; }

        // case-insensitive substring (|32 lowercases ASCII letters; both strings are ASCII).
        auto has = [](const char* hay, const char* needle) -> bool {
            for (const char* h = hay; *h; ++h) {
                const char* a = h;
                const char* b = needle;
                while (*b && *a && ((*a | 32) == (*b | 32))) { ++a; ++b; }
                if (!*b) { return true; }
            }
            return false;
        };

        if (has(texName, "stars") || has(texName, "nebula")) { return IPC::kSkyClassStars; }
        // ⚠ MOONCIRCLE IS TESTED BEFORE THE MOONS AND IS A DIFFERENT CLASS. The moon arrives as a
        // STACK — `tx_mooncircle_full_M` alpha-over at order 9, then `tx_masser_*` ADDITIVELY at
        // order 10 (host [sk-mat], 2026-08-21: blend 5/6 then 5/2). The circle is painted with MW's
        // SKY colour and exists to occlude the stars behind the dark limb; the disc is the moon. One
        // class for both would pin the circle to MW's authored night sky, which is a dark blue over
        // an H-W night sky that is black — reported in play as a dark side that is "a tad brighter".
        if (has(texName, "mooncircle")) { return IPC::kSkyClassMoonShadow; }
        if (has(texName, "masser") || has(texName, "secunda")) {
            return IPC::kSkyClassMoon;
        }
        // The sun keeps the vc==4 && tri==2 quad guard the billboard fix has always applied — it is
        // the shape that gets RE-FACED to the camera, and re-facing anything else would deform it.
        if (vertexCount == 4 && triangleCount == 2 && has(texName, "sun")) { return IPC::kSkyClassSun; }
        if (has(texName, "sky_")) { return IPC::kSkyClassCloud; }
        return IPC::kSkyClassOther;
    }

    // SK1 sky takeover: gather this frame's sky parts into g_skyScratch as SkyDrawWire[]. Source is
    // the WHOLE geometry cache (sky shapes are NOT in DistantLand::visibleCacheKeys — that's the MSOC
    // world-object drawn set), filtered to isSky entries that have a host slot. SK1 emits ONLY the
    // dome: the untextured vertex-colour shape (isSky && !d3dTexture); SK2 adds the textured shapes
    // (sun/moons/clouds/stars). Camera-relative shift matches the host's translation-free viewProj
    // (the sky is camera-attached). Only runs while Forge owns the frame (F11). Returns the packed
    // item count.
    std::uint32_t buildSkyDrawList() {
        MGE_ZoneScopedN("build:sky");
        if (!g_skyVec) {
            return 0;
        }
        const auto& cacheMap = MGE::GeometryCache::cache();

        g_skyScratch.clear();
        // SK2: gather every isSky entry that has a host slot (dome + textured sun/moons/stars),
        // then sort by skyOrder (MW's back-to-front subtree order) so the alpha-blended shapes
        // layer correctly — the cache is an unordered_map, so we can't rely on iteration order.
        struct SkyCand { std::uint16_t order; const MGE::GeometryCache::CachedGeometry* e; std::uint32_t slot; };
        static std::vector<SkyCand> cands;   // single-threaded; reused frame-to-frame
        cands.clear();
        // Stage 1: iterate the cache's maintained sky membership set instead of scanning the
        // WHOLE cache (this was one of the two remaining full-map scans, cache-size-
        // proportional). Every filter is kept byte-identical — isSky stays as belt-and-braces
        // (membership mirrors it), and eviction being a periodic sweep still means stale
        // entries must be skipped here: a sky shape the walk stopped visiting (moon set,
        // weather change → appCulled) would otherwise keep drawing until the next sweep.
        const auto cacheFrame = MGE::GeometryCache::currentFrame();
        const auto& skySet = MGE::GeometryCache::skyKeys();
        for (std::uint32_t skey : skySet) {
            auto cit = cacheMap.find(skey);
            if (cit == cacheMap.end()) continue;   // set ⊆ cache invariant; guard anyway
            const auto& e = cit->second;
            if (!e.isSky) continue;
            if (e.lastFrame != cacheFrame) continue;   // stale (awaiting eviction sweep)
            auto ks = g_keySlot.find(skey);
            if (ks == g_keySlot.end()) {
                continue;   // not yet uploaded to the host
            }
            cands.push_back({ e.skyOrder, &e, ks->second.slot });
        }
        // Stage 1 drift safety (panel toggle, default off): the old full-cache scan must keep
        // exactly the keys the membership set delivered. Any line here = set-maintenance bug.
        if (g_membershipValidate) {
            for (const auto& kv : cacheMap) {
                if (kv.second.isSky && !skySet.count(kv.first)) {
                    LOG::logline("!! [memb-cmp] sky key=%08X tex=%s isSky in cache but NOT in skyKeys",
                                 kv.first, kv.second.textureName ? kv.second.textureName : "(none)");
                }
            }
            for (std::uint32_t skey : skySet) {
                auto cit = cacheMap.find(skey);
                if (cit == cacheMap.end()) {
                    LOG::logline("!! [memb-cmp] sky key=%08X in skyKeys but NOT in cache", skey);
                } else if (!cit->second.isSky) {
                    LOG::logline("!! [memb-cmp] sky key=%08X in skyKeys but entry !isSky", skey);
                }
            }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const SkyCand& a, const SkyCand& b) { return a.order < b.order; });

        // [sk-diag] night-sky decay: whenever the packed count CHANGES, dump every isSky entry
        // with its freshness (lastFrame vs cacheFrame) and host-slot state — the missing stars/
        // moons must show up here as either absent (walk/eviction), stale, or slot-less (upload
        // chain). Remove after the decay root-cause is fixed.
        {
            // Stage 1: the count loop rides the sky membership set too (it was the SECOND
            // unconditional full-cache scan in this builder).
            static std::size_t s_lastCandCount = (std::size_t)-1;
            std::size_t staleN = 0, noSlotN = 0, totalSky = 0;
            for (std::uint32_t skey : skySet) {
                auto cit = cacheMap.find(skey);
                if (cit == cacheMap.end()) continue;
                const auto& e = cit->second;
                if (!e.isSky) continue;
                ++totalSky;
                if (e.lastFrame != cacheFrame) { ++staleN; continue; }
                if (g_keySlot.find(skey) == g_keySlot.end()) { ++noSlotN; }
            }
            if (cands.size() != s_lastCandCount) {
                s_lastCandCount = cands.size();
                LOG::logline(">> [sk-diag] sky list CHANGED: packed=%zu (cache isSky=%zu stale=%zu noSlot=%zu) cacheFrame=%llu",
                             cands.size(), totalSky, staleN, noSlotN,
                             (unsigned long long)cacheFrame);
                for (std::uint32_t skey : skySet) {
                    auto cit = cacheMap.find(skey);
                    if (cit == cacheMap.end()) continue;
                    const auto& e = cit->second;
                    if (!e.isSky) continue;
                    const bool stale  = (e.lastFrame != cacheFrame);
                    const bool noSlot = (g_keySlot.find(skey) == g_keySlot.end());
                    // P2b: the CLASS beside the name, so this table is the one place the
                    // classifier can be read against the texture that produced it (verification
                    // step 2 — read once, never again). Same call the packer makes.
                    static const char* kClsName[] = { "OTHER", "DOME", "CLOUD", "SUN", "MOON",
                                                      "STARS", "MOONSHADOW" };
                    const IPC::SkyClass dcls = classifySky(e.textureName, hasBaseTex(e),
                                                           e.vertexCount, e.triangleCount);
                    LOG::logline(">> [sk-diag]   key=%08X tex=%s order=%u vc=%u cls=%s %s%s",
                                 skey, e.textureName ? e.textureName : "(none)",
                                 (unsigned)e.skyOrder, e.vertexCount,
                                 kClsName[(unsigned)dcls <= 6u ? (unsigned)dcls : 0u],
                                 stale ? "STALE " : "fresh ", noSlot ? "NOSLOT" : "slot-ok");
                }
            }
        }

        IPC::SkyDrawWire item;
        std::uint32_t count = 0;
        // The first cloud layer's texture + scroll offset (see the same-texture rule below).
        bool          cloudSeen = false;
        std::uint32_t cloudTex  = 0;
        float         cloudUV0[2] = { 0.0f, 0.0f };   // its vertex-0 UV as drawn (bake + scroll)
        for (const auto& c : cands) {
            const auto& e = *c.e;
            item.slot      = c.slot;
            // Dome stays 0 (vertex-colour only → host default white); textured shapes resolve
            // their DDS to a bindless slot via the existing residency path.
            item.texIndex  = e.textureName ? resolveTextureSlot(e.textureName) : 0u;
            item.srcBlend  = e.srcBlend;
            item.destBlend = e.destBlend;
            item.alphaRef  = e.alphaTest ? e.alphaRef : 0.0f;
            // SK2 FFP modulation: material diffuse rgb + per-element alpha fade + vcol routing,
            // exactly as buildDrawList ships for opaques.
            item.matColor[0] = e.matDiffuse[0];
            item.matColor[1] = e.matDiffuse[1];
            item.matColor[2] = e.matDiffuse[2];
            item.matAlpha    = e.matDiffuse[3];
            // SK3 cloud scroll: live-vs-uploaded UV diff from the sky walk (zero for every
            // non-UV-animated shape); sky.vert adds it back to the baked UV.
            item.uvOffset[0] = e.skyUVOffset[0];
            item.uvOffset[1] = e.skyUVOffset[1];
            {
                // SK4 retired the C3 host-gradient dome (vColSource 3): sky vcols now re-ship
                // whenever MW rebakes them, so the dome's REAL per-frame gradient (vcolsrc=2,
                // alpha FF — SKY DUMP-verified) renders through the standard In.Color path,
                // pixel-exact with vanilla instead of the fogColNear->skyZenith approximation
                // (which read slightly bright at the zenith). sky.frag keeps its 3-branch;
                // it's just never selected now.
                item.vColSource = (e.hasVertexColor && e.vColSource != 0) ? e.vColSource : 0u;
            }
            // P2b: WHAT IS THIS SHAPE. One classification, two consumers — the host's per-class
            // treatment and the sun-disc billboard fix immediately below, which used to run its own
            // copy of the "sun" substring test.
            const IPC::SkyClass cls = classifySky(e.textureName, hasBaseTex(e),
                                                  e.vertexCount, e.triangleCount);
            item.skyClass = (std::uint32_t)cls;
            // ONE CLOUD IMAGE, NEVER TWO OFFSET COPIES OF IT (2026-11-17). Through a weather
            // transition MW draws two cloud layers (current + next), each scrolled by its own UV
            // bake. When both weathers bind the SAME texture — a same-weather transition, which
            // MWSE's switchTransition allows and mods start (Glass Domes' random pick, Tamriel
            // Data's re-switch, our own weather ring until it was guarded) — that is one image
            // drawn twice at an offset: "the clouds look blurry, as if slightly offset double
            // superimposed", in vanilla MW too. Same texture => the second layer is scrolled to
            // the first layer's drawn UV, so the cross-fade is of identical images and draws exactly one. A
            // real transition (two different textures) keeps each layer's own scroll.
            if (cls == IPC::kSkyClassCloud && item.texIndex != 0u) {
                if (!cloudSeen) {
                    cloudSeen   = true;
                    cloudTex    = item.texIndex;
                    cloudUV0[0] = e.skyBaseUV[0] + item.uvOffset[0];
                    cloudUV0[1] = e.skyBaseUV[1] + item.uvOffset[1];
                } else if (item.texIndex == cloudTex) {
                    // Aligned on the DRAWN uv (each offset is relative to its own shape's bake).
                    item.uvOffset[0] = cloudUV0[0] - e.skyBaseUV[0];
                    item.uvOffset[1] = cloudUV0[1] - e.skyBaseUV[1];
                }
            }
            memcpy(item.world, e.worldTransformD3D, 16 * sizeof(float));
            // SK2 billboard fix (SUN ONLY): the sun disc hangs under a NiBillboardNode that MW
            // re-faces to the camera each frame via rotateToCamera — but that runs AFTER our
            // onFrameReady scene walk, so e.worldTransformD3D still holds the billboard's BASE
            // celestial-sphere (tangent) orientation. Replayed verbatim the quad is a flat plate
            // tangent to the sky sphere: round looking straight at it (zenith), squashed at grazing
            // angles (near the horizon). The two-part MOONS are also 4-vert/2-tri textured quads but
            // arrive ALREADY camera-faced in their captured transform (re-billboarding them broke
            // their facing in-game), so leave those alone — gate on the sun's base-texture name
            // ("tx_sun_05" — the moons are tx_masser/tx_secunda/tx_mooncircle, no "sun"). Rebuild a
            // camera-facing basis: preserve position (translation) + per-axis size; orient model
            // +X -> camera right, +Y -> camera up (spherical / full-facing → always round = vanilla).
            // ⚠ isSunDisc STAYS A SINGLE FLAG and is NOT widened into skyClass. It has two live
            // consumers that mean "the sun and nothing else" — the reflection re-face
            // (forgerender.cpp) and g_sunDX9Texture, which the proxy rejects MW's own sun draw by —
            // and `if (it.isSunDisc)` would fire for every moon the moment it became an enum. The
            // predicate is unchanged: classifySky applies the same vc==4 && tri==2 && has-texture
            // guard the inline test did.
            const bool isSunDisc = (cls == IPC::kSkyClassSun);
            if (isSunDisc) {
                const D3DXMATRIX& V = DistantLand::mwView;  // row-vector view: columns = world camera axes
                const float* m = item.world;
                const float sx = sqrtf(m[0]*m[0] + m[1]*m[1] + m[2]*m[2]);     // model +X length (width)
                const float sy = sqrtf(m[4]*m[4] + m[5]*m[5] + m[6]*m[6]);     // model +Y length (height)
                const float sz = sqrtf(m[8]*m[8] + m[9]*m[9] + m[10]*m[10]);   // model +Z length (normal)
                const float Rx = V._11, Ry = V._21, Rz = V._31;   // camera right  (world)
                const float Ux = V._12, Uy = V._22, Uz = V._32;   // camera up     (world)
                const float Fx = V._13, Fy = V._23, Fz = V._33;   // camera forward(world, into scene)
                item.world[0] =  sx*Rx; item.world[1] =  sx*Ry; item.world[2]  =  sx*Rz;   // +X -> right
                item.world[4] =  sy*Ux; item.world[5] =  sy*Uy; item.world[6]  =  sy*Uz;   // +Y -> up
                item.world[8] = -sz*Fx; item.world[9] = -sz*Fy; item.world[10] = -sz*Fz;   // +Z -> toward camera
            }
            // WT2: tell the Forge reflection pass which shape is the sun, so it can re-face the disc
            // for the mirrored view (the world above faces the MAIN camera → squashed once mirrored).
            item.isSunDisc = isSunDisc ? 1u : 0u;
            // Publish the sun's real D3D9 texture so inspectIndexedPrimitive can reject MW's own
            // sun draw (the double-sun seam). e.d3dTexture is non-null here — isSunDisc requires it.
            if (isSunDisc) { g_sunDX9Texture = e.d3dTexture; }
            // CAMERA-RELATIVE: the sky is camera-attached; shift by -eye to match the host's
            // translation-free viewProj (see buildDrawList) and keep vertex math near the origin.
            // Same eye as the park pre-cancel in flushAssignAndKick (ExactPos::eye), so the two
            // cancel exactly.
            MGE::ExactPos::rel(&item.world[12], &item.world[12], nullptr, false);
            const std::size_t at = g_skyScratch.size();
            g_skyScratch.resize(at + sizeof(item));
            memcpy(g_skyScratch.data() + at, &item, sizeof(item));
            if (++count >= IPC::kMaxSkyDraws) {
                break;
            }
        }
        return count;
    }

    // ---- FP1a first-person takeover --------------------------------------------------

    // Build a D3D row-major VIEW matrix the way MW's DX8 renderer derives it from a
    // NiCamera basis (D3D camera space: X=right, Y=up, Z=forward — the LookAtLH form),
    // with the camera position already made RELATIVE by the caller (camera-relative
    // pipeline: the emit helpers shift all world translations by -DistantLand::eyePos).
    void buildNiCameraView(const float dir[3], const float up[3], const float right[3],
                           const float eye[3], D3DXMATRIX* m) {
        m->_11 = right[0]; m->_12 = up[0]; m->_13 = dir[0]; m->_14 = 0.0f;
        m->_21 = right[1]; m->_22 = up[1]; m->_23 = dir[1]; m->_24 = 0.0f;
        m->_31 = right[2]; m->_32 = up[2]; m->_33 = dir[2]; m->_34 = 0.0f;
        m->_41 = -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]);
        m->_42 = -(up[0]    * eye[0] + up[1]    * eye[1] + up[2]    * eye[2]);
        m->_43 = -(dir[0]   * eye[0] + dir[1]   * eye[1] + dir[2]   * eye[2]);
        m->_44 = 1.0f;
    }

    // Build the D3D projection MW's scenes ACTUALLY rasterize with. fov/aspect come
    // from WorldControllerRenderCamera::CameraData {fovDegrees, near, far, viewportW,
    // viewportH}: fovDegrees is the HORIZONTAL field of view (proj._11 = cot(fov/2),
    // proj._22 = _11 * w/h), symmetric frustum — in-game validated element-exact
    // against mwProj. (The NiCamera's Gamebryo viewFrustum is NOT the projection
    // authority — it carries different (MGE-patched cull) values: FOV≈88°/near=1 vs
    // the real proj's 75°.) The z terms are NOT CameraData's near/far either: the
    // proxy re-edits every main-view projection (DistantLand::setProjection under
    // USE_DISTANT_LAND: near 4, far = DrawDist·cell), and the arm scene rides the
    // SAME edit (isMainView stays true there) — so copy _33/_43 from the LIVE
    // device-captured mwProj, which holds exactly the post-edit mapping.
    void buildNiCameraProj(const float cd[5], D3DXMATRIX* m) {
        const float fovRad = cd[0] * (3.14159265358979323846f / 180.0f);
        const float aspect = (cd[4] > 0.0f) ? (cd[3] / cd[4]) : 1.0f;
        memset(m, 0, sizeof(*m));
        m->_11 = 1.0f / tanf(fovRad * 0.5f);
        m->_22 = m->_11 * aspect;
        m->_33 = DistantLand::mwProj._33;
        m->_34 = 1.0f;
        m->_43 = DistantLand::mwProj._43;
    }

    // Build the ARM scene's projection the way the engine does for THAT scene: from the
    // live NiCamera viewFrustum (l/r/t/b = plane slopes at unit distance, + n/f), then
    // the same proxy z-edit every main-view projection submission receives
    // (DistantLand::setProjection — a no-op with DL off). In-game latch diag 2026-07-11:
    // MW's submitted arm proj is EXACTLY frustum-form (_11 = 1/r = 1.03553 → 88°
    // horizontal, _22 = 1/t, z = the frustum's n=1/f=7168 mapping) while its view
    // matched ours to the last digit — the arm scene genuinely draws WIDER than the
    // world scene's CameraData 75°, which is why CameraData-built arms rendered ~1.26x
    // too large (the "mirrored offset from center"). Off-center terms kept general.
    bool buildArmCameraProj(D3DXMATRIX* m) {
        float fr[6], port[4];
        if (!MWBridge::get()->getRenderCameraFrustum(1, fr, port)) {
            return false;
        }
        const float l = fr[0], r = fr[1], t = fr[2], b = fr[3], n = fr[4], f = fr[5];
        if (r - l <= 0.0f || t - b <= 0.0f || f - n <= 0.0f) {
            return false;
        }
        memset(m, 0, sizeof(*m));
        m->_11 = 2.0f / (r - l);
        m->_22 = 2.0f / (t - b);
        m->_31 = -(r + l) / (r - l);
        m->_32 = -(t + b) / (t - b);
        m->_33 = f / (f - n);
        m->_43 = -n * f / (f - n);
        m->_34 = 1.0f;
        DistantLand::setProjection((D3DMATRIX*)m);
        return true;
    }

    // FP camera ground-truth diagnostic (offset-from-center triage). The proxy arms this
    // at the z-only clear before MW's first-person scene (noteFPZClear) and the FIRST
    // view + proj MW submits afterwards latch here — the exact matrices the native arms
    // rasterize with. buildFPFrame logs them against the built fpView/fpProj so the log
    // answers "fov, scale, or offset?" directly. Diagnostic only; nothing consumes the
    // latched values. Requires FP suppression OFF (MW must actually render its arm scene).
    bool       g_fpDiagArmed = false;
    bool       g_fpDiagHaveView = false;
    bool       g_fpDiagHaveProj = false;
    D3DXMATRIX g_fpDiagView;
    D3DXMATRIX g_fpDiagProj;
    unsigned   g_fpDiagAge = 0;          // frames since the last complete latch

    // FP validation gate: rebuild the MAIN camera from engine state with the same code
    // and diff against the proxy-captured DistantLand::mwView/mwProj. Retires the
    // axis-convention risk before any FP frame ships — on mismatch the FP pass refuses
    // to enable (throttled log says why). Latches after the first clean pass.
    bool g_fpCamValid = false;
    bool validateFPCameraMath() {
        if (g_fpCamValid) {
            return true;
        }
        float pos[3], dir[3], up[3], right[3], cd[5];
        if (!MWBridge::get()->getRenderCameraState(0, pos, dir, up, right, cd)) {
            return false;
        }
        D3DXMATRIX view, proj;
        buildNiCameraView(dir, up, right, pos, &view);   // absolute eye == mwView's own form
        buildNiCameraProj(cd, &proj);
        // mwProj carries the ScreenFOV override (frameSetupEarly); CameraData keeps the engine's own
        // FOV. Compare like with like, or a configured FOV holds the FP pass off for good.
        DistantLand::applyScreenFOV(&proj);
        const float* a  = (const float*)&view;
        const float* av = (const float*)&DistantLand::mwView;
        const float* b  = (const float*)&proj;
        const float* bv = (const float*)&DistantLand::mwProj;
        float maxV = 0.0f, maxP = 0.0f;
        for (int i = 0; i < 16; ++i) {
            maxV = std::max(maxV, fabsf(a[i] - av[i]) / std::max(1.0f, fabsf(av[i])));
            maxP = std::max(maxP, fabsf(b[i] - bv[i]) / std::max(1.0f, fabsf(bv[i])));
        }
        if (maxV < 1e-3f && maxP < 1e-3f) {
            g_fpCamValid = true;
            LOG::logline(">> [fp] camera math VALIDATED (viewErr=%.2e projErr=%.2e) — FP pass may ship", maxV, maxP);
            return true;
        }
        static unsigned s_n = 0;
        if (s_n++ % 300 == 0) {
            LOG::logline("!! [fp] camera validation MISMATCH (viewErr=%.4f projErr=%.4f) — FP pass held off", maxV, maxP);
            LOG::logline("   built view r0 % .5f % .5f % .5f | mw % .5f % .5f % .5f", a[0], a[1], a[2], av[0], av[1], av[2]);
            LOG::logline("   built view r3 % .2f % .2f % .2f | mw % .2f % .2f % .2f", a[12], a[13], a[14], av[12], av[13], av[14]);
            LOG::logline("   built proj    % .5f % .5f % .5f % .2f | mw % .5f % .5f % .5f % .2f",
                         b[0], b[5], b[10], b[14], bv[0], bv[5], bv[10], bv[14]);
        }
        return false;
    }

    // Build the FP draw lists (rigid + skinned) from the isFP entries the FP walk
    // stamped THIS frame, plus the FP viewProj from the arm camera (camera-relative
    // against the SAME eye the emit helpers subtract, then the arm scene's own
    // projection — its FOV/near/far differ from the world camera's). Returns true
    // when the FP pass has something to ship this frame.
    bool buildFPFrame(IPC::FPFrame& fp, std::uint32_t& fpDraws, std::uint32_t& fpSkinned,
                      std::uint32_t& fpAlpha, std::uint32_t& fpMM) {
        MGE_ZoneScopedN("build:fp");
        fpDraws = 0;
        fpSkinned = 0;
        fpAlpha = 0;
        fpMM = 0;
        g_fpDrawScratch.clear();
        g_fpSkinnedScratch.clear();
        g_fpAlphaScratch.clear();
        g_fpMultiMapScratch.clear();
        if (!RenderProcess::wantsFPCapture() || !g_fpDrawVec || !g_fpSkinnedVec) {
            return false;
        }
        if (!validateFPCameraMath()) {
            return false;
        }

        float pos[3], dir[3], up[3], right[3], cd[5];
        if (!MWBridge::get()->getRenderCameraState(1, pos, dir, up, right, cd)) {
            return false;
        }
        // ExactPos kFP: the arm camera's exact position, if it is still where the FP walk read it
        // (the arm parts were composed at that instant, so camera and parts share one pose).
        double camExact[3] = {};
        const bool haveCamExact = MGE::ExactPos::armCameraExact(pos, camExact);
        float rel[3];
        MGE::ExactPos::rel(rel, pos, camExact, haveCamExact && MGE::ExactPos::on(MGE::ExactPos::kFP));
        MGE::ExactPos::setFPCamera(rel, haveCamExact ? camExact : nullptr);
        D3DXMATRIX view, proj, viewProj;
        buildNiCameraView(dir, up, right, rel, &view);
        if (!buildArmCameraProj(&proj)) {
            return false;
        }
        D3DXMatrixMultiply(&viewProj, &view, &proj);
        memcpy(fp.viewProj, &viewProj, 16 * sizeof(float));

        // FP1c fp-alpha candidates: blended FP parts (torch flame, enchant glow) are
        // collected during the loop, sorted back-to-front against the ARM camera, then
        // packed — same collect/sort/emit shape as the world alpha list (AT1). Same
        // representability rules too: single-map, non-skinned, textured (a textureless
        // blend has no base to composite; skinned/multimap blends aren't expressible in
        // AlphaDrawWire and are skipped exactly as before).
        struct FPAlphaCand {
            float depth;
            SlotInfo* si;
            const MGE::GeometryCache::CachedGeometry* e;
        };
        static std::vector<FPAlphaCand> s_fpAlphaCands;   // single-threaded; reused frame-to-frame
        s_fpAlphaCands.clear();

        const auto& cacheMap = MGE::GeometryCache::cache();
        const auto cacheFrame = MGE::GeometryCache::currentFrame();
        // Stage 1: iterate the cache's maintained FP membership set instead of scanning the
        // whole cache (the last remaining full-map scan on the build path). isFP stays as
        // belt-and-braces; every other filter unchanged. FP opaque emit order is
        // order-insensitive and fp-alpha is depth-sorted below, so set iteration order is fine.
        const auto& fpSet = MGE::GeometryCache::fpKeys();
        if (g_membershipValidate) {
            // Stage 1 drift safety (panel toggle, default off) — mirror of the sky check.
            for (const auto& kv : cacheMap) {
                if (kv.second.isFP && !fpSet.count(kv.first)) {
                    LOG::logline("!! [memb-cmp] fp key=%08X tex=%s isFP in cache but NOT in fpKeys",
                                 kv.first, kv.second.textureName ? kv.second.textureName : "(none)");
                }
            }
            for (std::uint32_t fkey : fpSet) {
                auto cit = cacheMap.find(fkey);
                if (cit == cacheMap.end()) {
                    LOG::logline("!! [memb-cmp] fp key=%08X in fpKeys but NOT in cache", fkey);
                } else if (!cit->second.isFP) {
                    LOG::logline("!! [memb-cmp] fp key=%08X in fpKeys but entry !isFP", fkey);
                }
            }
        }
        // Every `continue` below is a part the arms LOSE, and until now they were all silent and
        // indistinguishable in the heartbeat — which is why "some angles drop arm pieces" could not
        // be pinned to the client or the host from a log. Count them by cause; the heartbeat prints
        // the breakdown whenever the composition changes, so a part vanishing names its own reason
        // in the same instant. A drop with EVERY counter zero is the host's, not ours.
        struct FPSkips { std::uint32_t stale, multimap, noslot, blendless, blendSkin, proxy, palette; };
        FPSkips skip = {};
        // How far the furthest shipped FP part sits from the arm camera. A measurement, not a
        // verdict: a threshold I choose can hide the bug (and did — the first one was 256 units,
        // i.e. across the room), whereas a number in the heartbeat cannot. Arms-on-the-arm reads
        // as a few tens of units; anything larger is the artifact, in units, every frame.
        float fpMaxDist2 = 0.0f;
        // Of the multi-map parts shipped, how many are Route C (blended). Its own number because
        // "the blade draws" and "the hilt draws" are different questions — see the walk below.
        std::uint32_t fpMMBlend = 0;
        for (std::uint32_t fkey : fpSet) {
            auto cit = cacheMap.find(fkey);
            if (cit == cacheMap.end()) continue;   // set ⊆ cache invariant; guard anyway
            const auto& e = cit->second;
            if (!e.isFP) continue;
            if (e.lastFrame != cacheFrame) { ++skip.stale; continue; }
            auto ks = g_keySlot.find(fkey);
            if (ks == g_keySlot.end()) { ++skip.noslot; continue; }   // not uploaded yet (first sight)
            // FP1e: multi-map FP parts (dark/detail/glow siblings) ride their OWN list and the
            // host's FP multi-map PSO pair. Classified exactly as buildGeometryDrawLists' dispatch
            // classifies them, and the ORDER of the three tests below IS that dispatch's order: a
            // SKINNED part takes the skinned path whatever sibling maps it carries (the cache walk
            // uploads it as a skinned mesh, never as a wide-VB multi-map one, so the host would
            // reject it), and a TEXTURELESS part has no base stage to composite.
            //
            // ⚠ THIS GATE USED TO DROP EVERY ONE OF THEM — "none expected on arms". A glass weapon
            // carries a glow map with no enchantment involved, so the assumption was simply wrong,
            // and the cost was not a missing effect but MISSING PIXELS: wantsFPSuppression culls
            // MW's whole arm root, so a part the FP pass declines is a part NOBODY draws. Same
            // shape as MB-1c, one population along. [[feedback_confirm_population_reaches_the_filter]]
            const bool isMM = !e.isSkinned && hasBaseTex(e)
                            && isMultiMapTex(e);
            // ⚠ AND THE **BLENDED** ONES RIDE THE SAME LIST, TAGGED. The first FP1e build dropped
            // them ("nothing on the arms is expected here") and the very next look in game came back
            // as *"weapon is partial, only hilt is rendering"* — because a glass dagger's BLADE is a
            // blended multi-map part (`[fp-set] key=37E7C8E0 rigid blend tex=tx_w_crystal_blade_.tga`)
            // while its hilt and fittings are opaque ones. Two drops in a row from the same habit of
            // predicting what an arm carries; the counter is what named it in one line both times.
            //
            // Route C's own list, exactly as the world does it: same scratch, same wire, the
            // kMMDrawFlagBlended bit in drawFlags, and the HOST splits on that flag into an opaque
            // record list and an alpha-stage one. So this costs no second vec and no wire field.
            // Emitted INLINE and unsorted, which is also what the world dispatch does — with more
            // than one blended MM part on a weapon their relative order would be arbitrary, and
            // that is a limitation shared with the world path rather than a new one.
            if (isMM) {
                emitMultiMapDraw(ks->second, e, fpMM, g_fpMultiMapScratch, e.blendEnable);
                if (e.blendEnable) { ++fpMMBlend; }
            } else if (e.blendEnable && !e.isSkinned) {
                if (!hasBaseTex(e)) { ++skip.blendless; continue; }   // no base to composite
                // Depth key: bound-center view depth against the ARM camera (pos/dir from
                // getRenderCameraState above) — MW's sorter criterion, FP camera's frame.
                const float* w = e.worldTransformD3D;
                const float cx = e.boundsCenter[0], cy = e.boundsCenter[1], cz = e.boundsCenter[2];
                const float wx = cx * w[0] + cy * w[4] + cz * w[8]  + w[12] - pos[0];
                const float wy = cx * w[1] + cy * w[5] + cz * w[9]  + w[13] - pos[1];
                const float wz = cx * w[2] + cy * w[6] + cz * w[10] + w[14] - pos[2];
                s_fpAlphaCands.push_back({ wx * dir[0] + wy * dir[1] + wz * dir[2],
                                           &ks->second, &e });
                continue;
            } else if (e.isSkinned) {
                // Skinned blends stay dropped (as in FP1a) — the skinned pipeline has no
                // blend state, so drawing them opaquely would be wrong, not better.
                if (e.blendEnable) { ++skip.blendSkin; continue; }
                // emitSkinnedDraw returns SILENTLY on an unbuilt/short bone palette, which on a
                // per-frame-rebuilt skeleton is a real and invisible way to lose a limb. Ask the
                // same question here so the loss is attributable instead of just absent.
                if (e.skinnedUnsupported || e.numBones == 0
                    || e.bonePalette.size() < (std::size_t)e.numBones * 16) {
                    ++skip.palette;
                    continue;
                }
                emitSkinnedDraw(ks->second, e, fpSkinned, g_fpSkinnedScratch);
            } else {
                // Same textureless rule as dispatch: collision proxies drop; genuine
                // textureless visuals draw opaque on slot 0 (host default white).
                if (!hasBaseTex(e) && e.isPickRoot) { ++skip.proxy; continue; }
                emitStaticDraw(ks->second, e, fpDraws, g_fpDrawScratch);
            }
            // Distance of this part from the ARM camera; the heartbeat reports the max.
            {
                const float* bt = e.isSkinned && e.bonePalette.size() >= 16
                                  ? e.bonePalette.data() : e.worldTransformD3D;
                const float ox = bt[12] - pos[0], oy = bt[13] - pos[1], oz = bt[14] - pos[2];
                const float d2 = ox * ox + oy * oy + oz * oz;
                if (d2 > fpMaxDist2) { fpMaxDist2 = d2; }
            }
        }

        // FP1c: back-to-front (descending view depth), then pack into the FP alpha scratch.
        if (!s_fpAlphaCands.empty()) {
            std::sort(s_fpAlphaCands.begin(), s_fpAlphaCands.end(),
                      [](const FPAlphaCand& a, const FPAlphaCand& b) { return a.depth > b.depth; });
            for (const auto& c : s_fpAlphaCands) {
                emitAlphaDraw(*c.si, *c.e, fpAlpha, g_fpAlphaScratch);
            }
        }

        // FP1c particles (torch flame, enchant sparks): the cache walk billboarded each FP
        // particle system's live particles against the arm camera. Ship the quads through the
        // shared captured-alpha VB/IB (same buffers the world captured path uses; the host binds
        // them for kAlphaSlotCaptured items) and emit one FP alpha item per system. Appended to
        // g_capVertScratch AFTER buildGeometryDrawLists emitted the world captured items (their
        // bases already fixed), BEFORE the captured blob ships — so the FP quads ride this frame's
        // blob and the FP items' bases point past the world region. See tasks/forge-fp-particles.md.
        {
            const auto& precs = MGE::GeometryCache::fpParticleRecs();
            if (!precs.empty()) {
                std::uint32_t pvCount = 0, piCount = 0;
                const IPC::GeomVertexWire* pv =
                    (const IPC::GeomVertexWire*)MGE::GeometryCache::fpParticleVerts(pvCount);
                const std::uint16_t* pi =
                    (const std::uint16_t*)MGE::GeometryCache::fpParticleIndices(piCount);
                for (const auto& rec : precs) {
                    if (!rec.indexCount || rec.vertexBase + rec.vertexCount > pvCount
                        || rec.indexBase + rec.indexCount > piCount) continue;
                    if (g_capVertScratch.size() + rec.vertexCount > IPC::kMaxCapturedAlphaVerts
                        || g_capIdxScratch.size() + rec.indexCount > IPC::kMaxCapturedAlphaIndices)
                        break;
                    const std::uint32_t vBase = (std::uint32_t)g_capVertScratch.size();
                    const std::uint32_t iBase = (std::uint32_t)g_capIdxScratch.size();
                    g_capVertScratch.insert(g_capVertScratch.end(),
                                            pv + rec.vertexBase, pv + rec.vertexBase + rec.vertexCount);
                    for (std::uint32_t j = 0; j < rec.indexCount; ++j)
                        g_capIdxScratch.push_back(pi[rec.indexBase + j]);   // 0-based; host adds vertexBase

                    std::uint32_t texIndex = 0;
                    auto mit = g_capTexMemo.find(rec.texture);
                    if (mit != g_capTexMemo.end()) texIndex = mit->second;
                    else {
                        const char* name = rec.texture ? MGE::GeometryCache::resolveTextureName(rec.texture) : nullptr;
                        texIndex = name ? resolveTextureSlot(name) : 0u;
                        g_capTexMemo.emplace(rec.texture, texIndex);
                    }

                    IPC::AlphaDrawWire item{};
                    item.slot      = IPC::kAlphaSlotCaptured;
                    item.texIndex  = texIndex;
                    item.srcBlend  = rec.srcBlend;
                    item.destBlend = rec.destBlend;
                    item.alphaRef  = 0.0f;
                    // Two particle regimes, matching MW's FFP (which clamps the lit vertex colour to
                    // [0,1] BEFORE modulating the texture):
                    //   * Self-illuminated flame — NIF material emissive ~ (1,1,1). MW's clamp pins
                    //     the vertex colour to white, so the flame renders as PURE albedo, immune to
                    //     world lights (a blue point light can't tint it). We reproduce that with
                    //     vColSource=1 (lit = MatDiffuse*d + MatAmbient*a + Color.rgb) + zeroed
                    //     MatDiffuse/MatAmbient → d (incl. point lights) and a drop out → lit =
                    //     Color.rgb, and buildFPParticleQuads forces the flame vertex RGB to white →
                    //     lit = (1,1,1) → c = albedo. Per-particle ALPHA still drives the fade.
                    //   * Smoke — emissive 0. vColSource=2 (Color*(d+a)) so it picks up the scene's
                    //     sun+ambient like MW (values stay < 1, so the missing clamp is invisible).
                    // NOTE (accepted deviation, 2026-07-19): real MW DOES let a flame go faintly pale-
                    // blue when a blue point light is very close (its clamp saturates only most of the
                    // way, not fully). We render the flame fully light-immune instead — the user
                    // prefers this look. If exact MW parity is ever wanted, replace this with a real
                    // FFP-clamp path (saturate(Color*(d+a)+MatEmissive)) in alpha.frag. See also the
                    // emissive-lantern regression follow-up in tasks/forge-fp-particles.md.
                    const bool emissiveSat = (rec.matEmissive[0] > 0.5f || rec.matEmissive[1] > 0.5f
                                              || rec.matEmissive[2] > 0.5f);
                    item.matDiffuse[0] = item.matDiffuse[1] = item.matDiffuse[2] = 0.0f;
                    item.matAlpha      = 1.0f;
                    item.matAmbient[0] = item.matAmbient[1] = item.matAmbient[2] = 0.0f;
                    item.matEmissive[0] = item.matEmissive[1] = item.matEmissive[2] = 0.0f;
                    // ⚠ 1.0, and the `= {}` above is exactly why this line has to exist. The emissive
                    // gain's identity is 1, not 0, because the host's vert multiplies the selected
                    // emissive by it — and on the flame branch (vColSource 1) the selected emissive is
                    // the vertex COLOUR. A zero-initialised gain would therefore render every
                    // first-person flame particle black, not merely un-boosted.
                    item.emissiveGain[0] = item.emissiveGain[1] = item.emissiveGain[2] = 1.0f;
                    item.vColSource = emissiveSat ? 1u : 2u;
                    // Quads are already in absolute world space → identity world minus the
                    // camera-relative eye (matches the world captured path + FP emit helpers).
                    memset(item.world, 0, sizeof(item.world));
                    item.world[0] = item.world[5] = item.world[10] = item.world[15] = 1.0f;
                    const float origin[3] = { 0.0f, 0.0f, 0.0f };
                    MGE::ExactPos::rel(&item.world[12], origin, nullptr, false);
                    item.vertexBase = vBase;
                    item.indexBase  = iBase;
                    item.indexCount = rec.indexCount;
                    item.cullFlags  = IPC::kAlphaCullTwoSided;
                    item.clampMode  = IPC::kTexWrapSWrapT;
                    const std::size_t at = g_fpAlphaScratch.size();
                    g_fpAlphaScratch.resize(at + sizeof(item));
                    memcpy(g_fpAlphaScratch.data() + at, &item, sizeof(item));
                    ++fpAlpha;
                }
            }
        }

        // Heartbeat on CHANGE, not on a 300-frame timer. A part that disappears for the two
        // seconds between timed lines is invisible to the log at exactly the moment it matters,
        // and "rotate until the arm drops, then read the last line" is the whole diagnostic.
        // Timed lines still come through so a steady state is confirmable.
        static unsigned s_hb = 0;
        static std::uint32_t s_lastD = 0xFFFFFFFFu, s_lastS = 0, s_lastA = 0, s_lastM = 0;
        // maxDist joins the change test: the counts were constant all along while parts moved, so
        // composition alone could never have caught this. A 32-unit bucket keeps it from chattering.
        static std::uint32_t s_lastBucket = 0xFFFFFFFFu;
        const std::uint32_t distBucket = (std::uint32_t)(sqrtf(fpMaxDist2) / 32.0f);
        const bool composeChanged = (fpDraws != s_lastD || fpSkinned != s_lastS || fpAlpha != s_lastA
                                     || fpMM != s_lastM || distBucket != s_lastBucket);
        s_lastBucket = distBucket;
        if (composeChanged || s_hb % 300 == 0) {
            // mmDrawn is the FP1e lane and `blend=` its Route C half; mm= stays the SKIP counter it
            // always was, so the fix reads as `mm=0 mmDrawn=5(blend=1)` rather than as a number that
            // merely moved. mm= should now be 0 in every scene — a multi-map FP part has a lane
            // whatever it is, so a nonzero value there means a NEW cause, not this one.
            LOG::logline(">> [fp] draws=%u skinned=%u alpha=%u mmDrawn=%u(blend=%u) | skips stale=%u mm=%u noslot=%u "
                         "blendless=%u blendskin=%u proxy=%u palette=%u | set=%u maxDist=%.0f | "
                         "cam fov=%.1f near=%.1f far=%.1f vp=%.0fx%.0f",
                         fpDraws, fpSkinned, fpAlpha, fpMM, fpMMBlend,
                         skip.stale, skip.multimap, skip.noslot, skip.blendless,
                         skip.blendSkin, skip.proxy, skip.palette, (unsigned)fpSet.size(),
                         sqrtf(fpMaxDist2),
                         cd[0], cd[1], cd[2], cd[3], cd[4]);
            // ...and NAME the set. Counts alone cannot answer either of the two questions this
            // pass actually gets asked. "Why is part X missing" needs the roster to show X is
            // absent (a shape pruned in walk() never becomes an entry, so every skip counter
            // stays 0 while the part is gone — that is exactly how the candle's silver body
            // hid). "Why is X drawn over the world" needs it to show X is PRESENT, because the
            // FP pass clears depth and draws last, so anything wrongly in this set paints over
            // the finished frame no matter where it sits. Roster only on a composition change,
            // never on the 300-frame tick — it is one line per part.
            if (composeChanged) {
                for (std::uint32_t fkey : fpSet) {
                    auto cit = cacheMap.find(fkey);
                    if (cit == cacheMap.end()) continue;
                    const auto& fe = cit->second;
                    LOG::logline(">> [fp-set] key=%08X %-7s%s%s tex=%s",
                                 fkey,
                                 fe.isSkinned ? "skinned" : "rigid",
                                 fe.blendEnable ? " blend" : "",
                                 fe.lastFrame != cacheFrame ? " STALE" : "",
                                 fe.textureName ? fe.textureName : "(none)");
                }
            }
        }
        ++s_hb;
        s_lastD = fpDraws; s_lastS = fpSkinned; s_lastA = fpAlpha; s_lastM = fpMM;

        // Continuous arm-camera validation: diff the latched native-arm-scene matrices
        // (see noteFPZClear/noteFPSceneTransform) against what we built. The latch is
        // from LAST frame's FP scene (MW renders it after this kickoff), so only compare
        // a FRESH latch (age<=2 — a stale one means suppression is on / the camera moved
        // since). One PASS line on first agreement; full dump (throttled) on mismatch.
        // built view uses the ABSOLUTE eye to match MW's own form.
        ++g_fpDiagAge;
        if (g_fpDiagHaveView && g_fpDiagHaveProj && g_fpDiagAge <= 2) {
            D3DXMATRIX absView;
            buildNiCameraView(dir, up, right, pos, &absView);
            const float* mp = (const float*)&g_fpDiagProj;
            const float* bp = (const float*)&proj;
            const float* mv = (const float*)&g_fpDiagView;
            const float* bv = (const float*)&absView;
            float errP = 0.0f, errV = 0.0f;
            for (int i = 0; i < 16; ++i) {
                errP = std::max(errP, fabsf(bp[i] - mp[i]) / std::max(1.0f, fabsf(mp[i])));
                errV = std::max(errV, fabsf(bv[i] - mv[i]) / std::max(1.0f, fabsf(mv[i])));
            }
            static bool s_passLogged = false;
            if (errP < 1e-3f && errV < 2e-2f) {          // view tol loose: latch is 1 frame old
                if (!s_passLogged) {
                    s_passLogged = true;
                    LOG::logline(">> [fp cam-diag] arm camera MATCHES native arm scene (projErr=%.2e viewErr=%.2e)", errP, errV);
                }
            } else {
                static unsigned s_diag = 0;
                if (s_diag++ % 300 == 0) {
                    LOG::logline("!! [fp cam-diag] arm-scene MISMATCH (projErr=%.4f viewErr=%.4f, age=%u)", errP, errV, g_fpDiagAge);
                    LOG::logline("   proj mw   _11=%.5f _22=%.5f _31=%.5f _32=%.5f _33=%.6f _43=%.3f",
                                 mp[0], mp[5], mp[8], mp[9], mp[10], mp[14]);
                    LOG::logline("   proj built _11=%.5f _22=%.5f _31=%.5f _32=%.5f _33=%.6f _43=%.3f",
                                 bp[0], bp[5], bp[8], bp[9], bp[10], bp[14]);
                    LOG::logline("   view mw    r0=(% .5f % .5f % .5f) t=(% .2f % .2f % .2f)",
                                 mv[0], mv[1], mv[2], mv[12], mv[13], mv[14]);
                    LOG::logline("   view built r0=(% .5f % .5f % .5f) t=(% .2f % .2f % .2f)",
                                 bv[0], bv[1], bv[2], bv[12], bv[13], bv[14]);
                }
            }
        }
        return (fpDraws + fpSkinned) > 0;
    }

    // ── PROBE-GI NEAR EMITTERS (tasks/forge-gi.md "Inject missing emissives") ─────────────────
    // Probe captures draw the distant-land statics, terrain and grass, never MW's near set (it is
    // only what MW's CAMERA frustum holds, so probes changed as the camera turned). The near cache's
    // emitting shapes are the hole that leaves: the Step 0 census (Old Ebonheart, lit windows) found
    // ~200 per city, 84% under r 96 — GitD window pieces below the DL bake's own size floor, which
    // exist ONLY in the near set. This list ships them every frame, in or out of the frustum, from
    // the cache (filled distance-gated, not frustum-gated), for the host to draw into captures alone.
    //   emitter = material emissive > 0.02, emissive-routed vertex colour, or a glow map;
    //   OUT: light fixtures (emissiveGroup != 0 — their light carries the energy), skinned, sky,
    //        land, first person, the player, inactive switch children (suppressedFrame, the GitD
    //        day/night trap), blended single-map statics (no opaque reading of a sprite), and
    //        anything beyond kPgiEmitRange of the eye.
    // Blended MULTI-MAP parts (Route C GitD glass) ship as opaque: a window pane on its wall, which
    // is what a probe should see. MGE_PGI_EMIT=0 is the kill switch (nothing shipped).
    constexpr std::uint32_t kMaxPgiEmit   = 1024;      // per list; the host's world window is 1024
    constexpr float         kPgiEmitRange = 8192.0f;   // horizontal, from the eye
    std::vector<std::uint32_t> g_pgiEmitKeys;          // membership, rebuilt every 30 frames
    std::uint64_t              g_pgiEmitKeysFrame = 0;

    bool pgiEmitOn() {
        static const bool on = [] {
            const char* e = std::getenv("MGE_PGI_EMIT");
            return !(e && e[0] == '0');
        }();
        return on;
    }

    // INTERIORS (host knob pgiInterior, tasks/forge-gi.md "INTERIORS" I0): the same two lists carry the
    // WHOLE CELL — every opaque static shape in the cache, emitting or not, in or out of MW's frustum —
    // because an interior capture has nothing else to draw (no distant land, terrain or sky). Doors in;
    // skinned, blended single-map, stencil portal shapes, collision proxies and the player out. Cached
    // data only, like the offscreen caster re-emit. Over the cap the nearest win. The host draws it only
    // under its knob, so with the knob off this is shipped and ignored.
    constexpr std::uint32_t kMaxPgiInterior = 4096;    // per list: the host's kPgiEmitMax (4 world windows)
    std::vector<std::uint32_t> g_pgiIntKeys;           // membership, rebuilt every 30 frames and whenever the cache changes
    std::uint64_t              g_pgiIntKeysFrame = 0;
    std::uint32_t              g_pgiIntKeysEpoch = 0;
    std::size_t                g_pgiIntKeysSize  = 0;

    void buildPgiInterior() {
        const auto& cacheMap = MGE::GeometryCache::cache();
        const auto cacheFrame = MGE::GeometryCache::currentFrame();
        // ...and at once when the cell changes or the cache grows or shrinks: a new interior's parts stream into the cache
        // over its first frames, and a 30-frame clock alone shipped the OLD cell's list for up to 30 frames after a door
        // (the warm hold's "list first" landed +2..+29 frames after the reset, and its 0.5 s ran out before the cut).
        if (g_pgiIntKeys.empty() || cacheFrame - g_pgiIntKeysFrame >= 30 || cacheFrame < g_pgiIntKeysFrame
            || g_pgiIntKeysEpoch != g_cellEpoch || g_pgiIntKeysSize != cacheMap.size()) {
            g_pgiIntKeysEpoch = g_cellEpoch;
            g_pgiIntKeysSize  = cacheMap.size();
            g_pgiIntKeys.clear();
            for (const auto& kv : cacheMap) {
                const auto& e = kv.second;
                if (e.isSkinned || e.isSky || e.isLandscape || e.isFP || e.isProto || e.stencilRole != 0) { continue; }
                g_pgiIntKeys.push_back(kv.first);
            }
            g_pgiIntKeysFrame = cacheFrame;
        }

        struct Cand { float d2; std::uint32_t key; bool mm; };
        static std::vector<Cand> s_cand;
        s_cand.clear();
        struct Skips { std::uint32_t gone, suppressed, noslot, blend, proxy, player, cap; };
        Skips skip = {};
        float bmin[3] = { 1e30f, 1e30f, 1e30f }, bmax[3] = { -1e30f, -1e30f, -1e30f };
        const auto& eye = DistantLand::eyePos;
        for (std::uint32_t key : g_pgiIntKeys) {
            auto cit = cacheMap.find(key);
            if (cit == cacheMap.end()) { ++skip.gone; continue; }
            const auto& e = cit->second;
            if (e.suppressedFrame == cacheFrame || e.offViewFrame == cacheFrame) { ++skip.suppressed; continue; }
            if (isPlayerOwned(e)) { ++skip.player; continue; }
            if (g_keySlot.find(key) == g_keySlot.end()) { ++skip.noslot; continue; }   // never uploaded
            // The dispatch's own classification; blended MULTI-MAP parts ship opaque, as the emitters' do.
            const bool isMM = hasBaseTex(e) && isMultiMapTex(e);
            if (!isMM && e.blendEnable) { ++skip.blend; continue; }
            if (!isMM && !hasBaseTex(e) && e.isPickRoot) { ++skip.proxy; continue; }   // collision proxy
            D3DXVECTOR3 c; float rad;
            cacheWorldBounds(e, c, rad);
            // DIAGNOSTIC [pgi-int-far] (Narsis Guild of Mages: Commons, 2026-12-07): a part centred at the
            // world ORIGIN (r 128) — no plugin or save ref sits there — stretched the shell fit 16 km tall,
            // the voxel went 80 -> 896 u and the interior pool stayed 0 (no probe ambient). Name it, once.
            {
                const float hx = c.x - eye.x, hy = c.y - eye.y;
                const bool atOrigin = std::fabs(c.x) < 2.0f && std::fabs(c.y) < 2.0f && std::fabs(c.z) < 2.0f;
                if (atOrigin || hx * hx + hy * hy > kPgiEmitRange * kPgiEmitRange) {
                    static std::unordered_set<std::uint32_t> s_farLogged;
                    if (s_farLogged.size() < 64 && s_farLogged.insert(key).second) {
                        char chain[384] = "(stale: not visited this frame)";
                        if (e.lastFrame == cacheFrame) { MGE::GeometryCache::describeKey(key, chain, sizeof(chain)); }
                        const float* w = e.worldTransformD3D;
                        LOG::logline("!! [pgi-int-far] key=%08X c=(%.0f,%.0f,%.0f) r=%.0f modelC=(%.1f,%.1f,%.1f) modelR=%.1f"
                                     " worldT=(%.1f,%.1f,%.1f) diag=(%.3f,%.3f,%.3f) age=%llu live=%d anim=%d mm=%d actor=%d clutter=%d"
                                     " billboard=%d tex=%s | %s",
                                     key, c.x, c.y, c.z, rad, e.boundsCenter[0], e.boundsCenter[1], e.boundsCenter[2], e.boundsRadius,
                                     w[12], w[13], w[14], w[0], w[5], w[10],
                                     (unsigned long long)(cacheFrame - e.lastFrame), (int)e.isLive, (int)e.animated, (int)isMM,
                                     (int)e.isActorPart, (int)e.isClutter, (int)e.billboard,
                                     e.textureName ? e.textureName : "(none)", chain);
                    }
                }
            }
            for (int a = 0; a < 3; ++a) {
                bmin[a] = std::min(bmin[a], (&c.x)[a] - rad);
                bmax[a] = std::max(bmax[a], (&c.x)[a] + rad);
            }
            const float dx = c.x - eye.x, dy = c.y - eye.y, dz = c.z - eye.z;
            s_cand.push_back({ dx * dx + dy * dy + dz * dz, key, isMM });
        }
        std::uint32_t nMMAll = 0;
        for (const Cand& c : s_cand) { nMMAll += c.mm ? 1u : 0u; }
        const std::uint32_t nStAll = (std::uint32_t)s_cand.size() - nMMAll;
        if (nStAll > kMaxPgiInterior || nMMAll > kMaxPgiInterior) {
            std::sort(s_cand.begin(), s_cand.end(), [](const Cand& a, const Cand& b) { return a.d2 < b.d2; });
        }
        std::uint32_t nStatic = 0, nMM = 0;
        for (const Cand& c : s_cand) {
            const auto& e = cacheMap.find(c.key)->second;
            auto ks = g_keySlot.find(c.key);
            if (c.mm) {
                if (nMM >= kMaxPgiInterior) { ++skip.cap; continue; }
                emitMultiMapDraw(ks->second, e, nMM, g_pgiEmitMMScratch, false);
            } else {
                if (nStatic >= kMaxPgiInterior) { ++skip.cap; continue; }
                emitStaticDraw(ks->second, e, nStatic, g_pgiEmitScratch);
            }
        }

        static std::uint64_t s_lastLog = 0;
        if (cacheFrame - s_lastLog >= 300) {
            s_lastLog = cacheFrame;
            LOG::logline(">> [pgi-int] whole-cell list: %zu keys -> static %u mm %u | bounds (%.0f,%.0f,%.0f)..(%.0f,%.0f,%.0f)"
                         " | skip: suppressed %u, noslot %u, blend %u, proxy %u, player %u, cap %u, gone %u",
                         g_pgiIntKeys.size(), nStatic, nMM,
                         (double)bmin[0], (double)bmin[1], (double)bmin[2], (double)bmax[0], (double)bmax[1], (double)bmax[2],
                         skip.suppressed, skip.noslot, skip.blend, skip.proxy, skip.player, skip.cap, skip.gone);
        }
    }

    void buildPgiEmitters() {
        MGE_ZoneScopedN("build:pgiEmit");
        g_pgiEmitScratch.clear();
        g_pgiEmitMMScratch.clear();
        if (!pgiEmitOn() || !g_pgiEmitVec || !g_pgiEmitMMVec) { return; }
        if (!MWBridge::get()->IsExterior()) { buildPgiInterior(); return; }

        const auto& cacheMap = MGE::GeometryCache::cache();
        const auto cacheFrame = MGE::GeometryCache::currentFrame();
        if (g_pgiEmitKeys.empty() || cacheFrame - g_pgiEmitKeysFrame >= 30 || cacheFrame < g_pgiEmitKeysFrame) {
            g_pgiEmitKeys.clear();
            for (const auto& kv : cacheMap) {
                const auto& e = kv.second;
                if (e.isSkinned || e.isSky || e.isLandscape || e.isFP || e.isProto) { continue; }
                const float em = std::max(e.matEmissive[0], std::max(e.matEmissive[1], e.matEmissive[2]));
                const bool emits = em > 0.02f || (e.hasVertexColor && e.vColSource == 1)
                                || e.glowTextureName != nullptr;
                if (!emits || e.emissiveGroup != 0) { continue; }
                g_pgiEmitKeys.push_back(kv.first);
            }
            g_pgiEmitKeysFrame = cacheFrame;
        }

        struct Skips { std::uint32_t gone, suppressed, noslot, far, blend, cap, player; };
        Skips skip = {};
        std::uint32_t nStatic = 0, nMM = 0;
        const float ex = DistantLand::eyePos.x, ey = DistantLand::eyePos.y;
        for (std::uint32_t key : g_pgiEmitKeys) {
            auto cit = cacheMap.find(key);
            if (cit == cacheMap.end()) { ++skip.gone; continue; }
            const auto& e = cit->second;
            if (e.suppressedFrame == cacheFrame) { ++skip.suppressed; continue; }
            if (isPlayerOwned(e)) { ++skip.player; continue; }
            const float dx = e.worldTransformD3D[12] - ex, dy = e.worldTransformD3D[13] - ey;
            if (dx * dx + dy * dy > kPgiEmitRange * kPgiEmitRange) { ++skip.far; continue; }
            auto ks = g_keySlot.find(key);
            if (ks == g_keySlot.end()) { ++skip.noslot; continue; }   // never uploaded
            // The dispatch's own classification (buildGeometryDrawLists / buildFPFrame).
            const bool isMM = hasBaseTex(e) && isMultiMapTex(e);
            if (isMM) {
                if (nMM >= kMaxPgiEmit) { ++skip.cap; continue; }
                emitMultiMapDraw(ks->second, e, nMM, g_pgiEmitMMScratch, false);
            } else {
                if (e.blendEnable) { ++skip.blend; continue; }
                if (!hasBaseTex(e) && e.isPickRoot) { ++skip.gone; continue; }   // collision proxy
                if (nStatic >= kMaxPgiEmit) { ++skip.cap; continue; }
                emitStaticDraw(ks->second, e, nStatic, g_pgiEmitScratch);
            }
        }

        static std::uint64_t s_lastLog = 0;
        if (cacheFrame - s_lastLog >= 300) {
            s_lastLog = cacheFrame;
            LOG::logline(">> [pgi-emis] near list: %zu keys -> static %u mm %u | skip: suppressed %u, "
                         "far %u, noslot %u, blend %u, cap %u, player %u, gone %u",
                         g_pgiEmitKeys.size(), nStatic, nMM, skip.suppressed, skip.far, skip.noslot,
                         skip.blend, skip.cap, skip.player, skip.gone);
        }
    }
}

namespace RenderProcess {
    bool giHold() {
        // Only while the Forge frame is what would be shown (seam up, F11 on): otherwise there is nothing to wait for.
        const bool host = g_client && g_initOk && g_enabled && g_client->giHold();
        static DWORD s_since = 0;
        static bool  s_logged = false;
        if (!host) {
            if (s_since && s_logged) {
                LOG::logline(">> [pgi-warm] client: hold released after %lu ms", (unsigned long)(GetTickCount() - s_since));
            }
            s_since = 0; s_logged = false;
            return false;
        }
        const DWORD now = GetTickCount();
        if (!s_since) { s_since = now ? now : 1u; s_logged = true; LOG::logline(">> [pgi-warm] client: holding the picture (host building the GI)"); }
        if (now - s_since > 5000u) {   // safety: one unbroken hold never outlasts 5 s, whatever the host says
            static DWORD s_warned = 0;
            if (s_warned != s_since) { s_warned = s_since; LOG::logline("!! [pgi-warm] client: hold past 5000 ms, showing the frame"); }
            return false;
        }
        return true;
    }

    bool mapTileReady() { return g_client && g_initOk && g_enabled && g_client->mapTileReady(); }
    void requestMapTile(std::uint32_t serial, int cellX, int cellY) { if (g_client) { g_client->requestMapTile(serial, cellX, cellY); } }
    const std::uint8_t* mapTileDone(std::uint32_t serial) { return g_client ? g_client->mapTileDone(serial) : nullptr; }

    bool pictureHeld() { return g_loadHoldT0 || (g_client && g_initOk && g_enabled && g_client->giHold()); }

    static void setLoadBoost(bool on) {
        g_loadBoost.store(on);
        MGE::GeometryCache::setLoadBoost(on);
    }
    bool loadHold() {
        if (!g_loadHoldT0) { return false; }
        if (!(g_client && g_initOk && g_enabled)) {
            LOG::logline("!! [load-hold] dropped: client %d init %d enabled %d", (int)!!g_client, (int)g_initOk, (int)g_enabled);
            g_loadHoldT0 = 0; setLoadBoost(false); return false;
        }
        if (g_loadHoldFrames == 0) { LOG::logline(">> [load-hold] first check %lu ms after arming", (unsigned long)(GetTickCount() - g_loadHoldT0)); }
        std::size_t queued = 0, flight = 0;
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            queued = g_texStreamQueue.size();
            flight = g_texStreamFlight.size();
        }
        const DWORD ms = (DWORD)std::max(0L, (long)(GetTickCount() - g_loadHoldT0));   // (T0 is odd, so it can lie 1 ms ahead)
        const double now = nowMs(), dt = g_loadHoldLastMs > 0.0 ? now - g_loadHoldLastMs : 1e9;
        g_loadHoldLastMs = now;
        g_loadHoldQuick = dt < kLoadHoldQuickMs ? g_loadHoldQuick + 1 : 0;
        // Behind our loading screen the whole grid comes in first (g_loadBoost), then the frames settle.
        const bool boost = g_loadHoldSettle && LoadPicture::up();
        setLoadBoost(boost);
        const bool rest = boost && (MGE::GeometryCache::postLoadWalkPending() || g_gridWorkLeft.load());
        const bool busy = rest || queued || flight || (g_loadHoldSettle && g_loadHoldQuick < kLoadHoldQuickFrames);
        const DWORD limit = !g_loadHoldSettle ? kLoadHoldMaxMs : LoadPicture::up() ? kLoadScreenHoldMaxMs : kSaveLoadHoldMaxMs;
        if (ms < limit && (g_loadHoldFrames < kLoadHoldMinFrames || busy)) {
            ++g_loadHoldFrames;
            return true;
        }
        LOG::logline(">> [load-hold] picture held %lu ms (%u frames) after the cell change: %s", (unsigned long)ms,
                     g_loadHoldFrames, busy ? "TIMED OUT, still loading" : "textures in, frames running");
        if (busy) { LOG::logline("   [load-hold] still queued %zu, in flight %zu, last frame %.1f ms", queued, flight, dt); }
        g_loadHoldT0 = 0;
        setLoadBoost(false);
        return false;
    }

    // The new device with the host kept: the host's slots, fence, vecs, distant land and residency all stay valid
    // (the shared handles are the host's, the presenter keeps its swapchain). Only what came from the old device goes,
    // and the render rect follows the new back buffer. The world is released and re-fed by the load purge MGE's
    // loading bar arms (noteLoadingBar), as at any load; Morrowind's dropped textures release theirs as always.
    void reattachNewDevice(IDirect3DDevice9* device) {
        const double t0 = LOG::sinceLaunchMs();
        RenderProcess::dropPendingCopy();
        releaseOldDeviceObjects();
        const UINT oldW = g_bbW, oldH = g_bbH;
        IDirect3DSurface9* bb = nullptr;
        if (SUCCEEDED(device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) && bb) {
            D3DSURFACE_DESC sd = {};
            if (SUCCEEDED(bb->GetDesc(&sd)) && sd.Width && sd.Height) {
                g_bbW = sd.Width;
                g_bbH = sd.Height;
            }
            bb->Release();
        }
        recomputeRenderSize();
        LOG::logline(">> [seam] re-attached to the running host: back buffer %ux%u -> %ux%u, render %ux%u in slots %ux%u"
                     " (%.1f ms, at %.1f ms since launch)", oldW, oldH, g_bbW, g_bbH, g_rw, g_rh, g_w, g_h,
                     LOG::sinceLaunchMs() - t0, LOG::sinceLaunchMs());
    }

    void init(IPC::Client* client, IDirect3DDevice9* device) {
        if (!Configuration.UseRenderProcess) {
            return;
        }
        g_client = client;
        if (!device) {
            LOG::logline("!! [seam] no device at init; seam disabled");
            return;
        }
        if (g_keepHostPending) {
            g_keepHostPending = false;
            reattachNewDevice(device);
            return;
        }
        MGE::EnchantColor::init();   // reads every plugin, on its own thread
        // Bring up the seam NOW, under the "...MGE XE..." loading bar (this runs inside
        // DistantLand::init()), so the shared texture is live by the main menu.
        lazyInit(device);
    }

    bool keepHostForNewDevice(IDirect3DDevice9* device) {
        g_keepHostPending = false;
        if (!g_initOk || !device || !g_client || !D3D11Present::enabled() || !g_client->isServerActive()) {
            return false;
        }
        UINT w = 0, h = 0;
        IDirect3DSurface9* bb = nullptr;
        if (SUCCEEDED(device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) && bb) {
            D3DSURFACE_DESC sd = {};
            if (SUCCEEDED(bb->GetDesc(&sd))) { w = sd.Width; h = sd.Height; }
            bb->Release();
        }
        const bool fits = w && h && w <= g_w && h <= g_h;
        const bool upscalerOk = Configuration.Upscaler == 0 || (w == g_w && h == g_h);
        g_keepHostPending = fits && upscalerOk;
        LOG::logline(">> [seam] new device %ux%u, host slots %ux%u%s: %s", w, h, g_w, g_h,
                     Configuration.Upscaler ? " (upscaler on)" : "",
                     g_keepHostPending ? "KEEP the host (re-attach, no restart)" : "restart the host");
        return g_keepHostPending;
    }


    // --- Device-reset seam hooks (see header) -----------------------------------------
    void preDeviceReset(IDirect3DDevice9* device) {
        if (!g_initOk) {
            return;
        }
        // Quiesce the seam BEFORE the real device resets. collectDeferredFinish drains any
        // in-flight produce and finishes+copies a pending (frame-ahead) host frame; the copy
        // path signals+waits g_fence inline, so on return no host GPU work is in flight. The
        // extra waitProduce is belt-and-braces (idempotent no-op once collect has drained).
        collectDeferredFinish(device);
        waitProduce();
        waitCopyThreadIdle();
        waitCopyRetired();
        LOG::logline(">> [seam] preDeviceReset: host frame drained, produce worker idle");
    }

    void postDeviceReset(IDirect3DDevice9* device) {
        if (!g_initOk || !device) {
            return;
        }
        // Re-read the new backbuffer exactly as lazyInit does, then re-derive the render size.
        // g_w/g_h (the fixed 2x allocation) and the imported host image persist across ResetEx,
        // so there is NO host RPC and NO seam-surface rebuild — just follow the new backbuffer.
        const UINT oldW = g_bbW, oldH = g_bbH;
        IDirect3DSurface9* bb = nullptr;
        if (SUCCEEDED(device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) && bb) {
            D3DSURFACE_DESC sd = {};
            if (SUCCEEDED(bb->GetDesc(&sd)) && sd.Width && sd.Height) {
                g_bbW = sd.Width;
                g_bbH = sd.Height;
            }
            bb->Release();
        }
        if (g_bbW > g_w || g_bbH > g_h) {
            // New backbuffer exceeds the 2x launch-time allocation (launched low, jumped high).
            // recomputeRenderSize clamps the render size to the alloc — mild supersample-down.
            LOG::logline("!! [seam] new backbuffer %ux%u exceeds alloc %ux%u — render clamped to alloc (supersample-down)",
                         g_bbW, g_bbH, g_w, g_h);
        }
        recomputeRenderSize();   // clamps g_rw/g_rh to the alloc, restamps the host render size
        LOG::logline(">> [seam] device reset %ux%u -> %ux%u (alloc %ux%u, render %ux%u, scale %.2fx)",
                     oldW, oldH, g_bbW, g_bbH, g_w, g_h, g_rw, g_rh, g_renderScale);
    }

    void onDeviceResetFailed() {
        // The real device is in the lost/hung state: drop the last host frame so neither the
        // deferred blit nor the same-frame composite lays a stale image while MW retries. g_initOk
        // stays true (Ex persists the seam's resources); a later successful reset recovers via
        // postDeviceReset. The F11 composite toggle (g_enabled) is left untouched.
        g_mainTexValid = false;
        LOG::logline("!! [seam] device reset failed — composite suspended until next successful reset");
    }


    // --- Finish-half pieces -----------------------------------------------------------
    // The composite finish is split into once-per-frame pieces so frame-ahead pipelining
    // can run them at different points: dev-key poll + finish/copy at
    // the NEXT frame's BeginScene(0) collect, the composite blit alone at EndScene(0).
    // The non-deferred path (onStage0CompositeFinish) runs all of them back to back —
    // behaviour identical to before the split.

    // Poll the seam's edge-triggered dev keys, once per display frame (Present-serial
    // dedup — collect and finish can both run in one frame during mode transitions, and
    // a double edge-poll would eat or double-flip a keypress). Deferred mode polls at
    // the BeginScene(0) collect — BEFORE the earlyForgeKickoff latch and every
    // suppression gate, so all per-frame consumers see one consistent value; on
    // non-deferred frames the finish still polls (whichever runs first this frame wins).
    void pollDevKeys() {
        if (!g_initOk) {
            return;
        }
        if (g_lastPollSerial == g_frameSerial) {
            return;     // already polled this display frame
        }
        g_lastPollSerial = g_frameSerial;
        // F11: live composite toggle. Also fired by a one-shot `mge_seam_toggle` file in the game
        // folder (deleted on use), so an unattended MWSE fixture can take the MW-vs-host A/B —
        // GetAsyncKeyState cannot be reached from tes3.tapKey. Checked twice a second.
        bool seamFile = false;
        if ((g_frameSerial & 31u) == 0u && GetFileAttributesA("mge_seam_toggle") != INVALID_FILE_ATTRIBUTES) {
            seamFile = DeleteFileA("mge_seam_toggle") != 0;
        }
        if ((GetAsyncKeyState(VK_F11) & 0x0001) || seamFile) {
            g_enabled = !g_enabled;
            LOG::logline(">> [seam] composite %s", g_enabled ? "ON" : "OFF");
        }
        // F12 diagnostic: scatter each object by a fixed per-slot offset so any object that
        // is drawn more than once appears as TWO separated copies of the same mesh (a single
        // draw just looks displaced). Reveals duplicate draws regardless of source.
        if (GetAsyncKeyState(VK_F12) & 0x0001) {
            // Tier 2 GTAO added 3 (AO) + 4 (bent normal); dev panel added 5 (albedo) 6 (lit)
            // 7 (ambient) shading-isolation views; 8 (world normal) 9 (point-light count);
            // P1 shadows added 10 (shadow mask — the host panel's face-id/atlas checkboxes
            // pick what it displays); shadow observability added 11 (shadow-atlas static) +
            // 12 (shadow-atlas dynamic) fullscreen atlas blits; sun shadows added 13 (moments
            // cascade atlas); SH2 sky AO added 14 (the top-down world height map); S2a added the two
            // atmosphere LUT overlays 15/16 and did NOT move this modulus, which made them
            // unreachable until M1 found it; M1 added 17 (motion vectors) and 18 (reactive mask);
            // PBR materials added 19 (gradient source: baked vs 8-bit) and 20 (terrain blend
            // count: how many land textures meet at a pixel) — cycle is %21.
            // THIS MODULUS AND THE HOST'S kDebugModeNames MUST MOVE IN THE SAME COMMIT: the host
            // indexes that array with the value we send here, and a mode with no name is a garbage
            // char* straight into ImGui's dev panel (an instant AV, recorded in forgerender.cpp).
            // ...and 21 (terrain height AO) had ALREADY drifted the same way 15/16 did — its view
            // was in terrain.frag with no name and no modulus, so it was unreachable. 22 (terrain
            // filter width) and 23 (terrain texture size) land with both, which is what the
            // paragraph above asks for. Cycle is %28 — 27 (PBR specular only) lands with a name
            // here AND an entry in kDebugModeNames in the same commit, which is the whole of what
            // the paragraph above asks for and what nobody did the three times it drifted.
            // 28 (near/far producer: DL magenta, near green) lands with its host name — cycle %29.
            // 29/30 (sky AO, sky vis maps) drifted host-only; 31 (S3.3 aerial-perspective atlas) lands
            // with its host name and both get names here — cycle %32.
            g_debugMode = (g_debugMode + 1) % 32;
            const char* name = (g_debugMode == 1) ? "DEPTH" : (g_debugMode == 2) ? "SCATTER"
                             : (g_debugMode == 3) ? "AO" : (g_debugMode == 4) ? "BENT NORMAL"
                             : (g_debugMode == 5) ? "ALBEDO" : (g_debugMode == 6) ? "LIT"
                             : (g_debugMode == 7) ? "AMBIENT" : (g_debugMode == 8) ? "WORLD NORMAL"
                             : (g_debugMode == 9) ? "LIGHT COUNT"
                             : (g_debugMode == 10) ? "SHADOW MASK"
                             : (g_debugMode == 11) ? "SHADOW ATLAS (STATIC)"
                             : (g_debugMode == 12) ? "SHADOW ATLAS (DYN)"
                             : (g_debugMode == 13) ? "SUN MOMENTS"
                             : (g_debugMode == 14) ? "SKY HEIGHT MAP"
                             // 15/16 existed in the host from S2a and were UNREACHABLE: the modulus
                             // above stayed at 15 and the host's kDebugModeNames stayed at 15 entries,
                             // so setDebugMode() clamped both to 14. Corrected alongside mode 17.
                             : (g_debugMode == 15) ? "ATMOS SKY-VIEW LUT"
                             : (g_debugMode == 16) ? "ATMOS TRANSMITTANCE LUT"
                             : (g_debugMode == 17) ? "MOTION VECTORS"
                             : (g_debugMode == 18) ? "REACTIVE MASK"
                             : (g_debugMode == 19) ? "PBR GRADIENT SOURCE"
                             : (g_debugMode == 20) ? "TERRAIN BLEND COUNT"
                             : (g_debugMode == 21) ? "TERRAIN HEIGHT AO"
                             : (g_debugMode == 22) ? "TERRAIN FILTER WIDTH"
                             : (g_debugMode == 23) ? "TERRAIN TEXTURE SIZE"
                             : (g_debugMode == 24) ? "TERRAIN ANISOTROPY"
                             : (g_debugMode == 25) ? "PARALLAX UV DELTA"
                             : (g_debugMode == 26) ? "TERRAIN HEIGHT BLEND"
                             : (g_debugMode == 27) ? "PBR SPECULAR"
                             : (g_debugMode == 28) ? "NEAR/FAR PRODUCER"
                             : (g_debugMode == 29) ? "SKY AO (APPLIED)"
                             : (g_debugMode == 30) ? "SKY VIS MAPS (RAW)"
                             : (g_debugMode == 31) ? "ATMOS AERIAL VOLUME" : "NORMAL";
            LOG::logline(">> [seam] debug mode %d (%s)", g_debugMode, name);
        }
        // F9 toggles the in-host dev overlay.
        if (GetAsyncKeyState(VK_F9) & 0x0001) {
            g_devUiVisible = !g_devUiVisible;
            LOG::logline(">> [seam] dev overlay %s", g_devUiVisible ? "ON" : "OFF");
        }
        // F8: one-shot host compute-shader hot-reload — rebuild gtao/linearize from the
        // dxil on disk (recompile + redeploy first). Latched into the NEXT kickoff's
        // DevInput. Independent of panel visibility.
        if (GetAsyncKeyState(VK_F8) & 0x0001) {
            g_reloadShadersPending = true;
            LOG::logline(">> [seam] compute shader hot-reload requested (F8)");
        }
        // Numpad -: perf A/B for the baked distant point-light loop. Latched here (edge), flipped
        // host-side in the next kickoff's DevInput so the gpu-split `dl=` bracket can be diffed
        // on/off in a heavy night scene (the clustered-vs-forward cost measurement).
        if (GetAsyncKeyState(VK_SUBTRACT) & 0x0001) {
            g_distLightsTogglePending = true;
            LOG::logline(">> [seam] distant-light A/B toggle requested (numpad -)");
        }
        // Numpad 0: capture the NEXT host frame with RenderDoc, bracketed by the host itself.
        // Not RenderDoc's own hotkey: the host has no Present of its own (it hands a shared
        // texture back and WE present it, a frame or two later), so a UI-triggered capture lands
        // on whatever frame RenderDoc guessed at — never the one on screen. Needs renderdoc.dll in
        // the HOST process: launch via the RenderDoc UI with child-process capture, or set
        // MGE_RDOC=1. The host logs loudly to mgeHost64.log if it is not attached.
        if (GetAsyncKeyState(VK_NUMPAD0) & 0x0001) {
            g_gpuCapturePending = 1u;
            LOG::logline(">> [seam] GPU frame capture requested (numpad 0) — see mgeHost64.log");
        }
        // Numpad 1: dump the host's LINEAR scene target (fp16, pre-exposure, pre-curve) as an EXR,
        // plus the composited frame as a TGA, into hdrdump/ in the install dir. Latched on the same
        // edge and consumed into the same DevInput as numpad 0, for the same reason: the arm has to
        // reach the host BEFORE the frame it is meant to read. Needs a scene-referred (fp16 + MSAA)
        // build — at 1x or LDR there is no linear target to dump and the host says so and declines.
        if (GetAsyncKeyState(VK_NUMPAD1) & 0x0001) {
            g_hdrDumpPending = true;
            LOG::logline(">> [seam] linear HDR frame dump requested (numpad 1) — see mgeHost64.log");
        }
        // FP1b: numpad-/ toggles MW first-person arm suppression live (A/B of MW arms
        // over the host FP pass vs host arms alone). Only takes effect while the FP
        // pass ships (wantsFPSuppression gates on capture + camera validation).
        if (GetAsyncKeyState(VK_DIVIDE) & 0x0001) {
            g_fpSuppressLive = !g_fpSuppressLive;
            LOG::logline(">> [seam] FP suppression (FP1b) %s", g_fpSuppressLive ? "ON" : "OFF");
        }
        // Numpad *: frame-ahead pipelining live A/B. Takes effect at the
        // next kickoff; a pending deferred frame still collects normally (the collect keys
        // on g_kick.deferFinish, not this flag), so the toggle can never wedge the window.
        // Cycles OFF -> 1-ahead -> 1.5-ahead (copy at blit) -> OFF. A copy already parked when
        // g_copyAtBlit drops still drains at the blit or a backstop (drainPendingCopy keys on
        // g_pendingCopy.valid, not this flag).
        if (GetAsyncKeyState(VK_MULTIPLY) & 0x0001) {
            setPipeMode((pipeMode() + 1) % 3);   // OFF -> 1-ahead -> 1.5-ahead -> OFF
        }
        // (The NUMPAD8 produce-worker mode cycle lived here — a bring-up knob from before PARK
        // became the shipping default. Deleted 2026-08-02: one stray keypress cycled the mode to
        // OFF (inline), which DEADLOCKS against the async frame-split. Inline produce runs inside
        // the async RenderFrame window, so every geom upload it needs is refused by the
        // clobber guard and re-queued into the same forbidden window forever — observed 6988
        // consecutive "keeping N bytes for retry" with zero progress, image frozen, game live and
        // unrecoverable without a restart. The mode still exists behind the imgui combo; nothing
        // reaches it by accident any more.)
        // VK_SCROLL (Scroll Lock): Phase 1 host-cull-only A/B. ON routes the Forge produce
        // off the engine MSOC classify onto the self-contained frustum-only visible set
        // (full refresh walk + whole-cache frustum cull; host Hi-Z GPU cull owns occlusion).
        // OFF = the known-good MSOC/live-draw-build path. Takes effect next frame
        // (frameSetupEarly reads liveDrawBuild; buildFrustumVisibleSet reads the branch gate).
        if (GetAsyncKeyState(VK_SCROLL) & 0x0001) {
            DistantLand::hostCullOnly = !DistantLand::hostCullOnly;
            LOG::logline(">> [seam] host-cull-only (Phase 1, frustum set) %s",
                         DistantLand::hostCullOnly ? "ON" : "OFF");
        }

        // (MW-ONLY-UI world suppression has NO key: the keyspace is full — numpad - is already
        // the distant-light A/B a few lines above, and binding it there made one press fire both.
        // It lives in the Forge Dev imgui panel instead, where its level is also readable.
        // The build-shrink toggles — [bspike] spike log, sky/FP membership validation, the
        // first-sight capture budget — live there too: the free numpad keys collide with the
        // water-flow handlers' GetAsyncKeyState edge bits when UseWaterFlowMap is on, and a
        // panel checkbox is READABLE state besides.)
    }

    // Consume the pending host RenderFrame: drain the completion (or the stored mid-walk
    // early-finish result) and copy the shared RT into g_mainTex. Shared by the finish
    // (same frame) and the frame-ahead collect (next frame). Updates g_mainTexValid —
    // the deferred-blit gate; on failure the blit is skipped, which is exactly today's
    // "no composite this frame" failure behaviour.
    struct FinishResult {
        bool consumed;      // a pending / early-finished frame existed
        bool ok;            // finish AND copy both succeeded (finish only, when copyDeferred)
        bool copyDeferred;  // 1.5-ahead: finished, copy parked in g_pendingCopy (fence/rtSlot below)
        double hostMs, overlap, tWait0, tRender, tCopy;
        std::uint64_t frameFence;
        std::uint32_t rtSlot;
    };
    bool drainPendingCopy();   // fwd (defined after accumFrameStats)
    void noteKeptFrame(const IPC::HostFrameTimings& t, std::uint64_t fence, std::uint32_t slot) {
        if (t.frameKept <= 0.5f) { return; }
        KeptFrame& k = t.frameKept > 1.5f ? g_lastKeptUi : g_lastKept;
        k.valid = true; k.fence = fence; k.rtSlot = slot; k.frame = g_frame;
        // D3D11 present: a clean keep is in the kept-frame texture ("slot 2"), the frame's own slot has the UI.
        if (t.frameKept < 1.5f && D3D11Present::enabled() && g_keptHandle) { k.rtSlot = 2u; }
    }
    // ks = the kickoff state being finished: g_kick for a same-frame (fused/async) finish,
    // g_pendingFinish for a frame-ahead deferred finish — by then the worker owns g_kick.
    // deferCopy (1.5-ahead): stop after the finish RPC and hand back {frameFence, rtSlot} for the
    // caller to park; g_mainTex is left holding the previous frame until drainPendingCopy.
    FinishResult finishAndCopy(KickState& ks, bool deferCopy = false) {
        FinishResult r = {};
        const bool earlyFinished = ks.rpcEarlyFinished;   // mid-walk drain closed the window
        if (!ks.rpcPending && !earlyFinished) {
            return r;
        }
        // A parked copy is always of an OLDER frame than this one: land it first, so g_mainTex is
        // never overwritten backwards and its RT is read before the host's next use of that slot.
        drainPendingCopy();
        ks.rpcPending       = false;
        ks.rpcEarlyFinished = false;
        r.consumed = true;

        // overlap = the MW frame work the host render ran under. In fused mode (Finish
        // called straight after Kickoff) this is ~0 and every bucket reduces to the old
        // serial breakdown — the exact A/B. Async ≈ scene 0; deferred collect ≈ the whole
        // previous MW frame. An early finish ends the overlap at the drain.
        r.tWait0 = nowMs();
        r.overlap = (earlyFinished ? ks.tEarlyFinish : r.tWait0) - ks.tKick;

        IPC::HostFrameTimings hostT{};
        // Tier 1: the shared frame-fence value for the frame we are about to copy. The RPC reply no
        // longer implies the host's GPU is done, so this is what copyHostRtToDst waits on.
        std::uint64_t frameFence = 0;
        std::uint32_t rtSlot = 0;   // P3: the host RT (and frame event) this frame used
        if (earlyFinished) {
            r.ok     = ks.earlyOk;
            r.hostMs = ks.earlyHostMs;
            hostT    = ks.earlyHostTimings;   // captured at the mid-walk drain, not re-read here
            frameFence = ks.earlyFenceValue;  // ...and neither is the fence value (same reason)
            rtSlot     = ks.earlyRtSlot;      // ...nor the slot
        } else {
            MGE_ZoneScopedN("Forge renderSceneFinish (host wait)");
            markMainPhase(MP_FINISH_COPY);   // main is now blocked on the host IPC finish
            r.ok = g_client->renderSceneFinish(&r.hostMs, &hostT, &frameFence, &rtSlot);
        }
        if (r.ok) { noteKeptFrame(hostT, frameFence, rtSlot); }
        if (r.ok) {
            g_lastFinishedFence.store(frameFence);   // F-1 for the next kickoff's slot guard
        }
        r.tRender = nowMs();
        // Split the wait: hostMs = host self-timed cost; (residual wait + kickoff cost - hostMs)
        // = IPC/sync/host-present overhead. With the finish deferred to the next frame's
        // collect, the residual wait collapsing toward 0 is the whole point of the pipeline.
        MGE_TracyPlot("Forge client wait ms", r.tRender - r.tWait0);
        MGE_TracyPlot("Forge overlap ms", r.overlap);
        MGE_TracyPlot("Forge host ms", r.hostMs);
        // Host-inflight lane: the paired 1.0 is set when the kickoff RPC is issued — the
        // step plot spans the host's whole render window across the frame boundary, the
        // thing per-thread zones can't show (the host is another process). The fiber zone
        // below turns that same window into a box on the "Forge Host Frame (inflight)" lane.
        if (g_hostZoneOpen) { MGE_TracyHostFrameEnd(g_hostZoneCtx); g_hostZoneOpen = false; }
        MGE_TracyPlot("Forge host inflight", 0.0);
        // Tier 1 host CPU/GPU split (tasks/forge-host-gpu-lane.md). The inflight box above is the
        // whole RPC round trip, NOT GPU time — these plots are what tell you which half of it you
        // are actually looking at. "host GPU frame ms" is whole-command-buffer GPU execution: if
        // it sits far below the box width, the frame is host-CPU/serial-bound and shrinking shader
        // work buys little. Names carry (N-1) because under frame-ahead the drained frame is
        // one behind MW's current frame — the plot point lands on the frame that CONSUMED it.
        g_lastHostTimings = hostT;
        g_pace.finishWaitMs = r.tRender - r.tWait0;
        g_pace.haveHost = r.ok && hostT.gpuIdleQpcMod >= 0.0f && hostT.gpuFrameEmaMs > 0.0f;
        if (g_pace.haveHost) {
            const double now = FrameTrace::qpcMs();
            double d = (double)hostT.gpuIdleQpcMod - std::fmod(now, 65536.0);
            if (d >= 32768.0) { d -= 65536.0; } else if (d < -32768.0) { d += 65536.0; }
            g_pace.idlePrev   = now + d;
            g_pace.gpuMs      = hostT.gpuFrameEmaMs;
            g_pace.hostLeadMs = hostT.hostLeadMs;
        }
        // A slow HOST frame, split. [spike] fires on the CLIENT's feed, so a host-bound frame with a
        // small feed (the frame after a crossing: feed 12 ms, RT copy waiting 43 ms) never said where
        // the host's time went. One line per frame whose host total or GPU frame reached 20 ms.
        if (r.ok && (hostT.totalMs >= 20.0f || hostT.gpuFrameMs >= 20.0f)) {
            LOG::logline("!! [host-spike] client frame %u: host total=%.2f gpuWait=%.2f | cpu setup=%.2f cull=%.2f record=%.2f post=%.2f"
                         " | gpu frame=%.2f cull=%.2f prepass=%.2f shadow=%.2f postdepth=%.2f reflect=%.2f color=%.2f water=%.2f resolve=%.2f",
                         g_frame, hostT.totalMs, hostT.gpuWaitMs,
                         hostT.cpuSetupMs, hostT.cpuCullMs, hostT.cpuRecordMs, hostT.cpuPostMs,
                         hostT.gpuFrameMs, hostT.gpuCullMs, hostT.gpuPrepassMs, hostT.gpuShadowMs,
                         hostT.gpuPostDepthMs, hostT.gpuReflectMs, hostT.gpuColorMs, hostT.gpuWaterMs,
                         hostT.gpuResolveMs);
        }
        // T3: does the host own the world's terrain this frame? Only then may MW stop drawing its
        // own (buildGeometryDrawLists' dropMWLand). r.ok gates it because a FAILED finish leaves
        // hostT default-constructed — reading a zeroed block as "not owned" is the safe direction
        // anyway (MW keeps drawing), but keying on r.ok makes that explicit rather than incidental.
        {
            const bool owns = r.ok && hostT.terrainOwned > 0.5f;
            if (owns != g_hostOwnsTerrain) {
                g_hostOwnsTerrain = owns;
                LOG::logline(">> [seam] host terrain ownership %s — MW near land %s",
                             owns ? "ON" : "OFF", owns ? "SUPPRESSED" : "restored");
            }
        }
        MGE_TracyPlot("host GPU frame ms (N-1)",  (double)hostT.gpuFrameMs);
        MGE_TracyPlot("host CPU setup ms (N-1)",  (double)hostT.cpuSetupMs);
        MGE_TracyPlot("host CPU cull ms (N-1)",   (double)hostT.cpuCullMs);
        MGE_TracyPlot("host CPU record ms (N-1)", (double)hostT.cpuRecordMs);
        MGE_TracyPlot("host CPU post ms (N-1)",   (double)hostT.cpuPostMs);
        MGE_TracyPlot("host GPU wait ms (N-1)",   (double)hostT.gpuWaitMs);
        MGE_TracyPlot("host total ms (N-1)",      (double)hostT.totalMs);
        // Per-pass GPU, for locating cost once the frame total says the GPU is worth attacking.
        MGE_TracyPlot("host GPU: cull ms",      (double)hostT.gpuCullMs);
        MGE_TracyPlot("host GPU: prepass ms",   (double)hostT.gpuPrepassMs);
        MGE_TracyPlot("host GPU: shadow ms",    (double)hostT.gpuShadowMs);
        MGE_TracyPlot("host GPU: postdepth ms", (double)hostT.gpuPostDepthMs);
        MGE_TracyPlot("host GPU: reflect ms",   (double)hostT.gpuReflectMs);
        MGE_TracyPlot("host GPU: color ms",     (double)hostT.gpuColorMs);
        MGE_TracyPlot("host GPU: water ms",     (double)hostT.gpuWaterMs);
        MGE_TracyPlot("host GPU: resolve ms",   (double)hostT.gpuResolveMs);
        g_lastWaitMsStat = r.tRender - r.tWait0;   // → host Stats panel next kickoff
        if (!r.ok) {
            g_mainTexValid = false;
            return r;
        }
        if (deferCopy) {
            r.copyDeferred = true;
            r.frameFence   = frameFence;
            r.rtSlot       = rtSlot;
            r.tCopy        = r.tRender;   // restamped with the copy's own duration when it drains
            return r;
        }

        bool copyOk;
        {
            MGE_ZoneScopedN("Forge RT copy");
            copyOk = copyHostRtToDst(frameFence, rtSlot);
        }
        if (!copyOk) {
            static bool logged = false;
            if (!logged) { LOG::logline("!! [seam] copyHostRtToDst failed"); logged = true; }
            g_mainTexValid = false;
            r.ok = false;
            return r;
        }
        r.tCopy = nowMs();
        g_mainTexValid = true;
        return r;
    }

    // Composite the Forge layer (g_mainTex) OVER MW's frame as a full-screen textured quad
    // with PREMULTIPLIED alpha blend. The Forge RT clears to alpha=0 and geometry writes
    // alpha=1, so alpha is a coverage mask: sky/distant land (already on the backbuffer from
    // renderStage0) show through alpha=0 regions and alpha-test holes. Premultiplied
    // (SRCBLEND=ONE, DESTBLEND=INVSRCALPHA) — NOT SRCALPHA — because MSAA resolve leaves
    // edge pixels premultiplied (rgb already scaled by partial coverage); SRCALPHA would
    // darken edges. State-blocked so nothing leaks into MW's scene 1 (every DistantLand
    // stage does this). -0.5 px offset + POINT filter = the 1:1 texel mapping StretchRect
    // gave (the geometry half-pixel was already corrected host-side). Returns its cost (ms).
    bool g_compositedThisFrame = false;   // compositedThisFrame(): set by the blit below, cleared at Present

    double compositeBlitMainTex(IDirect3DDevice9* device) {
        MGE_ZoneScopedN("Forge composite blit");
        const double t0 = nowMs();
        if (g_seamProbe & 2u) {
            return 0.0;
        }
        IDirect3DTexture9* const src = compositeSource();
        if (!src) {
            return 0.0;   // copy thread: nothing submitted yet (startup)
        }
        static bool s_firstBlit = true;
        if (s_firstBlit) {
            s_firstBlit = false;
            LOG::logline(">> [startup] first Forge frame on screen at %.1f ms since launch", LOG::sinceLaunchMs());
        }
        IDirect3DStateBlock9* sb = nullptr;
        device->CreateStateBlock(D3DSBT_ALL, &sb);

        IDirect3DSurface9* backbuffer = nullptr;
        if (SUCCEEDED(device->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &backbuffer)) && backbuffer) {
            device->SetRenderTarget(0, backbuffer);
            backbuffer->Release();
        }

        device->SetPixelShader(nullptr);
        device->SetVertexShader(nullptr);
        device->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1);
        device->SetTexture(0, src);

        device->SetRenderState(D3DRS_ALPHABLENDENABLE, TRUE);
        device->SetRenderState(D3DRS_SRCBLEND, D3DBLEND_ONE);
        device->SetRenderState(D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA);
        device->SetRenderState(D3DRS_ALPHATESTENABLE, FALSE);
        device->SetRenderState(D3DRS_ZENABLE, FALSE);
        device->SetRenderState(D3DRS_ZWRITEENABLE, FALSE);
        device->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
        device->SetRenderState(D3DRS_LIGHTING, FALSE);
        device->SetRenderState(D3DRS_FOGENABLE, FALSE);
        device->SetRenderState(D3DRS_STENCILENABLE, FALSE);
        device->SetRenderState(D3DRS_COLORWRITEENABLE, 0x0F);

        device->SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1);
        device->SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
        device->SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1);
        device->SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
        device->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_DISABLE);
        device->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_DISABLE);
        // CRITICAL: disable texture-coordinate transformation. MW leaves a VIEW-DEPENDENT
        // texture matrix active for environment/sphere-map reflections; without this the FF
        // pipeline would transform our blit UVs by that matrix, shearing the composited image
        // as the camera rotates (host output g_mainTex is correct; only the sampled blit skews).
        device->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
        device->SetTextureStageState(1, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
        // CRITICAL: MW leaves environment/sphere-map TEXGEN active (D3DTSS_TEXCOORDINDEX carries
        // a TCI_CAMERASPACE* flag). With texgen the FF pipeline SYNTHESISES texcoords from
        // camera-space position/normal and IGNORES the vertex UVs — disabling the texture matrix
        // alone isn't enough (the generated coords are the zoom/skew gradient we saw). Force the
        // stage to read vertex texcoord set 0 with no texgen.
        device->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0);
        // Belt-and-suspenders: also neutralise the texture matrix itself. Identity == passthrough.
        {
            D3DMATRIX ident = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };
            device->SetTransform(D3DTS_TEXTURE0, &ident);
        }
        // Render-scale: the host draws a g_rw x g_rh sub-rect of the g_w x g_h allocation, which we
        // stretch to the g_bbW x g_bbH backbuffer. At scale 1.0 the sub-rect is a 1:1 aligned map so
        // LINEAR == POINT; at >1.0 LINEAR is the supersample downfilter. Sample the sub-rect only.
        const bool superSample = (g_rw != g_bbW) || (g_rh != g_bbH);
        const D3DTEXTUREFILTERTYPE filt = superSample ? D3DTEXF_LINEAR : D3DTEXF_POINT;
        device->SetSamplerState(0, D3DSAMP_MINFILTER, filt);
        device->SetSamplerState(0, D3DSAMP_MAGFILTER, filt);
        device->SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
        device->SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);

        const float fw = (float)g_bbW, fh = (float)g_bbH;         // destination: the backbuffer
        const float umax = (float)g_rw / (float)g_w;              // source: current render sub-rect
        const float vmax = (float)g_rh / (float)g_h;
        struct CV { float x, y, z, rhw, u, v; };
        const CV quad[4] = {
            { -0.5f,      -0.5f,      0.0f, 1.0f, 0.0f, 0.0f },
            { fw - 0.5f,  -0.5f,      0.0f, 1.0f, umax, 0.0f },
            { -0.5f,      fh - 0.5f,  0.0f, 1.0f, 0.0f, vmax },
            { fw - 0.5f,  fh - 0.5f,  0.0f, 1.0f, umax, vmax },
        };
        device->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, quad, sizeof(CV));
        g_compositedThisFrame = true;
        if (g_copyThreaded && g_displayDst >= 0 && g_dstQuery[g_displayDst]) {
            // Marks this read's completion: no copy goes into this dst until it has executed.
            g_dstQuery[g_displayDst]->Issue(D3DISSUE_END);
            g_dstQueryIssued[g_displayDst] = true;
        }

        device->SetTexture(0, nullptr);
        if (sb) { sb->Apply(); sb->Release(); }
        const double t1 = nowMs();
        FrameTrace::span("client main", "blit", t0, t1, g_traceCopyFence);
        return t1 - t0;
    }

    // [hb] heartbeat + spike accounting, shared by the finish (same-frame) and the
    // frame-ahead collect (next frame). On deferred frames tEnd is the collect end
    // (post-copy) and the blit bucket is the PREVIOUS EndScene's deferred blit — carried
    // in via pipeBlitMs (1-frame skew, irrelevant across the 300-frame window) — folded
    // into feed so it stays "the client's own cost" and comparable across all modes.
    void accumFrameStats(const KickState& ks, const FinishResult& fr, double tEnd,
                         bool pipelined, double pipeBlitMs) {
        const double blitMs = pipelined ? pipeBlitMs : (tEnd - fr.tCopy);
        // feed EXCLUDES the overlap window — it's the client's own cost, comparable
        // across fused/async/pipelined: (kickoff prep) + (residual wait + copy + blit).
        const double feed = (ks.tKick - ks.tStart) + (tEnd - fr.tWait0)
                          + (pipelined ? pipeBlitMs : 0.0);
        const double renderBucket = (ks.tKick - ks.tAssign) + (fr.tRender - fr.tWait0);

        // Baseline heartbeat over every composited frame (sees the <kSpikeMs majority).
        // Cut 2B: build first, then geom flush (fold frames capture during build).
        g_hb.feed += feed; g_hb.geom += (ks.tGeomFlush - ks.tBuild);
        g_hb.build += (ks.tBuild - ks.tStart);
        g_hb.render += renderBucket; g_hb.host += fr.hostMs; g_hb.overlap += fr.overlap;
        if (FrameTrace::enabled()) {
            // ks = the kick whose host frame fr collected, so all of these carry that frame's fence.
            const std::int64_t fv = g_traceCopyFence;
            if (ks.dtPresent > 0.0) {
                FrameTrace::span("client frames", "MW frame", ks.tStart - ks.dtPresent, ks.tStart, fv);
            }
            FrameTrace::span("client main", "build",       ks.tStart,     ks.tBuild,     fv);
            FrameTrace::span("client main", "geom flush",  ks.tBuild,     ks.tGeomFlush, fv);
            FrameTrace::span("client main", "kick",        ks.tGeomFlush, ks.tKick,      fv);
            FrameTrace::span("client RPC",  "host frame in flight", ks.tKick, fr.tRender, fv);
            FrameTrace::span("client main", "finish wait", fr.tWait0,     fr.tRender,    fv);
        }
        g_hb.copy += (fr.tCopy - fr.tRender); g_hb.evwait += g_lastEventWaitMs; g_hb.blit += blitMs; g_hb.dt += ks.dtPresent;
        {   // frame spikes (see g_fspk)
            const double dt = ks.dtPresent;
            if (dt > 0.0) {
                if (g_fspk.emaDt <= 0.0) { g_fspk.emaDt = dt; }
                if (dt >= 25.0 && dt >= 1.5 * g_fspk.emaDt) {
                    ++g_fspk.n25; ++g_fspk.totalN;
                    if (dt >= 50.0) { ++g_fspk.n50; }
                    g_fspk.lostMs += dt - g_fspk.emaDt; g_fspk.totalLostMs += dt - g_fspk.emaDt;
                    if (dt > g_fspk.wDt) {
                        g_fspk.wDt = dt; g_fspk.wFeed = feed; g_fspk.wMwPre = g_pendingMwStart; g_fspk.wPresent = g_lfPresent;
                        g_fspk.wPace = g_lfPace; g_fspk.wHost = fr.hostMs; g_fspk.wFrame = ks.frame;
                    }
                } else {
                    g_fspk.emaDt += 0.05 * (dt - g_fspk.emaDt);   // spikes do not move the mean
                }
            }
        }
        g_hb.mwstart += g_pendingMwStart; g_pendingMwStart = 0.0;   // A0 Cut-4 probe (1-frame skew on deferred frames)
        g_hb.captured += ks.capturedCount;
        // [alpha-dedup] window min/max. A steady count is a real duplicate being suppressed every
        // frame (working as designed); a count that swings frame to frame is the dedup aliasing
        // live particle draws — exactly the smoke/flame flicker signature.
        if (g_capDedupDrops < g_capDedupDropsMin) g_capDedupDropsMin = g_capDedupDrops;
        if (g_capDedupDrops > g_capDedupDropsMax) g_capDedupDropsMax = g_capDedupDrops;
        g_capDedupWindow += g_capDedupDrops;
        g_capDedupDrops = 0;
        g_hb.bEnsure += ks.bEnsure; g_hb.bEmit += ks.bEmit; g_hb.bTail += ks.bTail;   // Phase 0 build-split
        g_hb.bTailEnsure += ks.bTailEnsure; g_hb.bKeys += ks.bKeys;
        g_hb.bTailScan += ks.bTailScan; g_hb.bTailAlpha += ks.bTailAlpha;
        g_hb.bCaptures += ks.bCaptures;   // Stage 0: capture-burst visibility in the window
        const double buildMs = ks.tBuild - ks.tStart;
        if (buildMs > g_hb.maxBuild) g_hb.maxBuild = buildMs;
        if (feed > g_hb.maxFeed) g_hb.maxFeed = feed;
        if (ks.dtPresent > g_hb.maxDt) g_hb.maxDt = ks.dtPresent;
        if (ks.early) ++g_hb.earlyN;
        if (pipelined) ++g_hb.pipeN;
        if (++g_hb.n >= kHeartbeatFrames) {
            // pipe = frames whose finish deferred to the collect; refuse = CUMULATIVE
            // window-guard refusals (must stay 0 — nonzero means an unaudited RPC site
            // fired inside the now frame-long async window).
            LOG::logline(">> [hb] %u frames avg: feed=%.2f geom=%.2f build=%.2f render=%.2f[host=%.2f] "
                         "overlap=%.2f copy=%.2f[evw=%.2f] blit=%.2f dt=%.2f mwstart=%.2f early=%u pipe=%u(atblit=%u) refuse=%u cap=%.1f | max feed=%.2f dt=%.2f (~%.0f fps)",
                         g_hb.n, g_hb.feed / g_hb.n, g_hb.geom / g_hb.n, g_hb.build / g_hb.n,
                         g_hb.render / g_hb.n, g_hb.host / g_hb.n, g_hb.overlap / g_hb.n,
                         g_hb.copy / g_hb.n, g_hb.evwait / g_hb.n, g_hb.blit / g_hb.n, g_hb.dt / g_hb.n,
                         g_hb.mwstart / g_hb.n, g_hb.earlyN,
                         g_hb.pipeN, g_hb.atBlitN, g_client ? g_client->windowRefusals() : 0u,
                         g_hb.captured / g_hb.n,
                         g_hb.maxFeed, g_hb.maxDt,
                         g_hb.dt > 0.0 ? 1000.0 * g_hb.n / g_hb.dt : 0.0);
            FrameTrace::dump("mgeXE-trace.csv", "client");
            if (g_fspk.n25) {
                // worst: ours = our feed; mwPre = Present return -> BeginScene (MW input/sim/AI);
                // present = the engine Present call; rest = MW's scene work + its DXVK calls + anything unzoned.
                const double rest = g_fspk.wDt - g_fspk.wFeed - g_fspk.wMwPre - g_fspk.wPresent - g_fspk.wPace;
                LOG::logline("!! [hb] frame spikes: %u >= 1.5x mean (%u >= 50 ms), lost %.0f ms this window | worst frame %u dt=%.1f"
                             " (mean %.1f): ours=%.1f mwPre=%.1f present=%.1f pace=%.1f rest(MW scene + DXVK)=%.1f host=%.1f"
                             " | session %u spikes, %.1f s lost",
                             g_fspk.n25, g_fspk.n50, g_fspk.lostMs, g_fspk.wFrame, g_fspk.wDt, g_fspk.emaDt, g_fspk.wFeed,
                             g_fspk.wMwPre, g_fspk.wPresent, g_fspk.wPace, rest, g_fspk.wHost,
                             g_fspk.totalN, g_fspk.totalLostMs / 1000.0);
            }
            g_fspk.n25 = g_fspk.n50 = 0; g_fspk.lostMs = 0.0; g_fspk.wDt = 0.0;
            if (g_copyThreaded) {
                // The copy thread's side of the window. lock = its wait on DXVK's queue drain (MW's present
                // included) — the wait the main thread used to pay; late = composites that went past the
                // MGE_COPY_WAIT_MS cap and showed the previous copy; replaced / cancelled / noDst = host
                // frames never copied (superseded by a newer post / by the kick reusing their RT slot /
                // every dst still being read).
                const std::uint32_t n = g_ctN.exchange(0);
                const std::uint64_t lockUs = g_ctLockUs.exchange(0), maxUs = g_ctLockMaxUs.exchange(0);
                LOG::logline(">> [copythread] %u copies: lock avg %.2f max %.2f ms | late %u | replaced %u cancelled %u noDst %u",
                             n, n ? lockUs / 1000.0 / n : 0.0, maxUs / 1000.0, g_ctLate.exchange(0),
                             g_ctReplaced.exchange(0), g_ctCancelled.exchange(0), g_ctNoDst.exchange(0));
            }
            // white= is the count of captured-alpha DIPs in THIS window whose GPU texture had no
            // registered source name and drew as bindless slot 0 (host default white — an opaque
            // white quad). The [alpha-cap] log for it is capped at 20 per session, so only this
            // delta can distinguish a one-off warm-up from a per-frame strobe (a flip-book VFX
            // whose textures are not being registered fast enough shows up here and nowhere else).
            static std::uint32_t s_capNoNamePrev = 0;
            const std::uint32_t noNameWindow = g_capNoName - s_capNoNamePrev;
            s_capNoNamePrev = g_capNoName;
            LOG::logline(">> [alpha-dedup] %u frames: drops/frame avg=%.2f min=%u max=%u "
                         "(captured/frame=%.1f) white=%u (%llu session) "
                         "-- fluctuating min!=max => dedup is eating live particle draws",
                         g_hb.n, (double)g_capDedupWindow / g_hb.n,
                         g_capDedupDropsMin == ~0u ? 0u : g_capDedupDropsMin, g_capDedupDropsMax,
                         g_hb.captured / g_hb.n,
                         noNameWindow, (unsigned long long)g_capNoName);
            g_capDedupWindow = 0; g_capDedupDropsMin = ~0u; g_capDedupDropsMax = 0;
            // Phase 0 build sub-probe: how much of build= is ensureLive (immovable live read)
            // vs emit (worker-offload candidate) vs tail. Gate: emit ≥ ~2ms ⇒ emit→worker worth it.
            // movable = emit + (tail - tailEnsure); immovable = ensureLive + tailEnsure (live reads).
            LOG::logline(">> [hb] build split: ensureLive=%.2f emit=%.2f tail=%.2f (tailLive=%.2f) ms "
                         "=> movable=%.2f immovable=%.2f (keys=%u) | maxBuild=%.2f captures/f=%.2f",
                         g_hb.bEnsure / g_hb.n, g_hb.bEmit / g_hb.n, g_hb.bTail / g_hb.n,
                         g_hb.bTailEnsure / g_hb.n,
                         (g_hb.bEmit + g_hb.bTail - g_hb.bTailEnsure) / g_hb.n,
                         (g_hb.bEnsure + g_hb.bTailEnsure) / g_hb.n,
                         (unsigned)(g_hb.bKeys / g_hb.n),
                         g_hb.maxBuild, g_hb.bCaptures / g_hb.n);
            // Tail sub-probe: scan = offscreen-caster full-cacheMap loop (@1694, direct-reduce
            // candidate); alpha = merge/sort/pack. tailLive is the scan's live pose-refresh subset.
            LOG::logline(">> [hb] tail split: scan=%.2f alpha=%.2f ms (scan-live=%.2f => scan-scanwork=%.2f)",
                         g_hb.bTailScan / g_hb.n, g_hb.bTailAlpha / g_hb.n,
                         g_hb.bTailEnsure / g_hb.n,
                         (g_hb.bTailScan - g_hb.bTailEnsure) / g_hb.n);
            // H2 texture-residency occupancy (external audit PR #2 items 1/2). slots= is how much
            // of the client's bindless range is claimed; once it saturates every new texture costs
            // an LRU recycle + a g_texEpoch bump (re-resolve of every cached slot), so a climbing
            // recycles= is a real per-frame cost and not just bookkeeping. thrash= MUST stay 0 —
            // non-zero means the frame's working set does not fit and textures are drawing white.
            // Read the residency state under g_texResidencyMx — the worker mutates g_texSlot
            // concurrently with main, and an unlocked .size() on a rehashing map is exactly the
            // race that corrupted the heap once already (see the g_texResidencyMx comment).
            {
                std::size_t resident = 0, freeSlots = 0, streamQueue = 0;
                std::uint32_t nextSlot = 0, epoch = 0;
                std::uint64_t recycles = 0, thrashes = 0, evictions = 0, evictedBytes = 0;
                std::uint64_t placeholders = 0, deferredData = 0, streamed = 0, streamedBytes = 0;
                // Stale-slot histogram. slots= only ever CLIMBS (residency is cumulative all
                // session), so on its own it cannot distinguish "the working set really is this
                // big" from "we are hoarding textures nothing has sampled in minutes". The LRU
                // already stamps g_slotLastUsed[slot] = g_frame on every reference, so the age
                // distribution is free to read and answers exactly that.
                //
                // ⚠ Ages are only meaningful against the SAME clock: g_frame is the LRU clock and
                // the stamp is written under this mutex, so both are read here, together, rather
                // than sampling g_frame outside the lock and racing a concurrent stamp.
                //
                // Buckets are the timescales that mean different things at ~60 fps:
                //   >1800f  (~30 s)  a texture the current area stopped using
                //   >18000f (~5 min) a texture from an area we have LEFT, still holding a slot
                // A large hot count with a small stale count means the set is genuinely big and
                // eviction will not help; the reverse means it will.
                std::uint32_t stale30s = 0, stale5m = 0, hot = 0;
                std::uint32_t frameNow = 0;
                {
                    std::lock_guard<std::mutex> lk(g_texResidencyMx);
                    resident = g_texSlot.size();
                    nextSlot = g_nextTexSlot;
                    epoch    = g_texEpoch;
                    recycles = g_texRecycles;
                    thrashes = g_texThrashes;
                    evictions = g_texEvictions;
                    evictedBytes = g_texEvictedBytes;
                    freeSlots = g_texFreeSlots.size();
                    streamQueue = g_texStreamQueue.size();
                    placeholders = g_texPlaceholders;
                    deferredData = g_texDeferredData;
                    streamed = g_texStreamed;
                    streamedBytes = g_texStreamedBytes;
                    frameNow = g_frame;
                    // Slot 0 is the host default white and is never LRU-tracked, so start at 1. A
                    // free (evicted) slot holds nothing, so it is no age class at all.
                    for (std::uint32_t s = 1; s < nextSlot && s < g_slotLastUsed.size(); ++s) {
                        if (g_slotName[s].empty()) { continue; }
                        const std::uint32_t age = frameNow - g_slotLastUsed[s];
                        if (age > 18000u)     { ++stale5m; }
                        else if (age > 1800u) { ++stale30s; }
                        else                  { ++hot; }
                    }
                }
                LOG::logline(">> [hb] tex residency: slots=%u/%u (free %zu) resident=%zu | recycles=%llu"
                             " thrash=%llu epoch=%u | age hot=%u stale30s=%u stale5m=%u"
                             " | evicted %llu = %.0f MB this session",
                             nextSlot, IPC::kMaxTextures - IPC::kDlReserve, freeSlots, resident,
                             (unsigned long long)recycles, (unsigned long long)thrashes, epoch,
                             hot, stale30s, stale5m, (unsigned long long)evictions,
                             (double)evictedBytes / (1024.0 * 1024.0));
                {   // CHURN (VRAM TIERS): what the host holds of the client range, and what eviction cost us back.
                    std::uint64_t residentBytes = 0;
                    {
                        std::lock_guard<std::mutex> lk(g_texResidencyMx);
                        for (std::uint32_t b : g_slotBytes) { residentBytes += b; }
                    }
                    LOG::logline(">> [hb] tex churn: resident %.0f MB of DDS | VRAM %.0f%% of %.0f MB%s | re-sighted within 60 s"
                                 " of eviction: %llu = %.0f MB this session", (double)residentBytes / (1024.0 * 1024.0),
                                 g_lastHostTimings.vramUseFrac * 100.0f, g_lastHostTimings.vramBudgetMB,
                                 g_vramFull ? " FULL (stream paced)" : "", (unsigned long long)g_resightCount,
                                 (double)g_resightBytes / (1024.0 * 1024.0));
                }
                LOG::logline(">> [hb] tex stream: placeholders %llu, param maps deferred %llu | streamed %llu"
                             " = %.0f MB | queued now %zu",
                             (unsigned long long)placeholders, (unsigned long long)deferredData,
                             (unsigned long long)streamed, (double)streamedBytes / (1024.0 * 1024.0),
                             streamQueue);
            }
            // MORROWIND.EXE'S OWN MEMORY (tasks/forge-memory-shape.md, alarms 3 + 4). The Windows
            // "GPU Process Memory" counter showed this process holding 2355 MB beside the host's
            // 4595 MB, and nothing in either log could say of what. Two meters:
            //   process      WDDM's per-process accounting through the SYSTEM dxgi.dll (loaded by
            //                full System32 path: DXVK is loaded explicitly as d3d9_dxvk.dll and must
            //                never answer this), so it counts every API this process allocates
            //                through, Vulkan included. The adapter is the one where THIS process holds
            //                the most — a hybrid laptop also enumerates its iGPU — and it is only
            //                chosen once that is nonzero, so an early heartbeat cannot pin the wrong one.
            //   MW textures  the proxy's own ledger: what Morrowind created, in GPU bytes.
            // What neither covers (MGE's DX9 distant land and targets, DXVK's own) is the difference.
            {
                static IDXGIAdapter3* s_mwAdapter = nullptr;
                if (!s_mwAdapter) {
                    typedef HRESULT (WINAPI *PFN_CreateDXGIFactory1)(REFIID, void**);
                    static PFN_CreateDXGIFactory1 s_create = nullptr;
                    static bool s_looked = false;
                    if (!s_looked) {
                        s_looked = true;
                        wchar_t sys[MAX_PATH] = {};
                        const UINT n = GetSystemDirectoryW(sys, MAX_PATH);
                        if (n > 0 && n < MAX_PATH - 12) {
                            wcscat_s(sys, L"\\dxgi.dll");
                            if (HMODULE dx = LoadLibraryW(sys)) {
                                s_create = (PFN_CreateDXGIFactory1)GetProcAddress(dx, "CreateDXGIFactory1");
                            }
                        }
                    }
                    IDXGIFactory1* fac = nullptr;
                    if (s_create && SUCCEEDED(s_create(__uuidof(IDXGIFactory1), (void**)&fac)) && fac) {
                        UINT64 best = 0;
                        IDXGIAdapter1* a1 = nullptr;
                        for (UINT i = 0; fac->EnumAdapters1(i, &a1) != DXGI_ERROR_NOT_FOUND; ++i) {
                            IDXGIAdapter3* a3 = nullptr;
                            if (SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3) {
                                DXGI_QUERY_VIDEO_MEMORY_INFO q = {};
                                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &q))
                                    && q.CurrentUsage > best) {
                                    best = q.CurrentUsage;
                                    if (s_mwAdapter) { s_mwAdapter->Release(); }
                                    s_mwAdapter = a3;
                                    a3 = nullptr;
                                }
                                if (a3) { a3->Release(); }
                            }
                            a1->Release();
                        }
                        fac->Release();
                    }
                }
                // The envelope: Morrowind's world draw is a no-op under Forge, so what it needs is
                // the local map's textures and its UI. With the map cap and without the DX9 distant
                // land it measured 408 MB fresh (2026-09-20; it was 1608 before either); play adds a
                // few hundred MB of its own caches. MGE_MEM_MW_MB overrides.
                static uint32_t s_mwEnvMB = 0;
                if (s_mwEnvMB == 0) {
                    s_mwEnvMB = 640u;
                    char e[32] = {};
                    if (GetEnvironmentVariableA("MGE_MEM_MW_MB", e, sizeof(e)) > 0) {
                        const unsigned long v = std::strtoul(e, nullptr, 10);
                        if (v > 0) { s_mwEnvMB = (uint32_t)v; }
                    }
                }
                DXGI_QUERY_VIDEO_MEMORY_INFO q = {};
                const bool okQ = s_mwAdapter != nullptr &&
                    SUCCEEDED(s_mwAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &q));
                const ProxyTexLedger& L = proxyTexLedger();
                const uint64_t liveB = L.liveBytes.load(), bigB = L.bigBytes.load(), midB = L.midBytes.load();
                const uint32_t liveN = L.liveCount.load(), bigN = L.bigCount.load(), midN = L.midCount.load();
                const double kMB = 1024.0 * 1024.0;
                char proc[64];
                if (okQ) {
                    std::snprintf(proc, sizeof(proc), "%llu/%llu MB", (unsigned long long)(q.CurrentUsage >> 20),
                                  (unsigned long long)(q.Budget >> 20));
                } else {
                    std::snprintf(proc, sizeof(proc), "unavailable");
                }
                LOG::logline(">> [hb] mw mem: process local=%s | MW textures live %u = %.0f MB"
                             " (>=4MB %u = %.0f MB, 1-4MB %u = %.0f MB, <1MB %u = %.0f MB)"
                             " | created this session %u = %.0f MB",
                             proc, liveN, (double)liveB / kMB, bigN, (double)bigB / kMB,
                             midN, (double)midB / kMB, liveN - bigN - midN,
                             (double)(liveB - bigB - midB) / kMB,
                             L.createdCount.load(), (double)L.createdBytes.load() / kMB);
                // The map cap's receipt. filled < capped (after a load settles) means Morrowind fills
                // some textures by a route the cap does not redirect, and those are blank on its map.
                if (g_proxyTexCapDim != 0) {
                    const uint32_t capN = L.capCount.load(), capF = L.capFilled.load();
                    LOG::logline(">> [hb] mw cap %u: capped %u (filled %u) saved %.0f MB this session"
                                 " | dropped-level writes %u locks, %u surfaces",
                                 g_proxyTexCapDim, capN, capF, (double)L.capSavedBytes.load() / kMB,
                                 L.capScratchLocks.load(), L.capScratchSurfaces.load());
                    static uint32_t s_unfilledWarned = 0;
                    if (capN > capF + 16 && s_unfilledWarned < 4) {
                        ++s_unfilledWarned;
                        LOG::logline("!! [mwcap] %u of %u capped textures never had a kept level written"
                                     " — Morrowind fills them some other way; they are BLANK on its map",
                                     capN - capF, capN);
                    }
                }
                if (okQ && (q.CurrentUsage >> 20) > s_mwEnvMB) {
                    LOG::logline("!! [mem] Morrowind.exe holds %llu MB of VRAM (envelope %u MB) — its own"
                                 " textures are %.0f MB of it (%u at 2048^2+), and under Forge its world draw"
                                 " is a no-op: they serve the local map",
                                 (unsigned long long)(q.CurrentUsage >> 20), s_mwEnvMB,
                                 (double)liveB / kMB, bigN);
                }
            }
            // EcoQoS state of THIS process (Morrowind.exe). The seam's `copy=` bucket is almost
            // entirely FlushRenderingCommands, which is CPU work on this thread, so an execution-
            // speed throttle here would inflate it while leaving every GPU timestamp in the host's
            // `gpu split` untouched. That is precisely the signature of the sticky ~5.8x flush
            // regime change, and nothing currently logged can rule it in or out.
            //
            // ⚠ Tri-state on purpose: "unmanaged" and "managed, off" both mean full speed, but a
            // FAILED query must NOT read as "not throttled" — that is the one case this exists for.
            // Logged every heartbeat rather than once, because the regime FLIPS mid-session (it was
            // observed recovering on its own), so a startup-only reading would be worse than none.
            {
                // GetProcessInformation is gated behind a newer _WIN32_WINNT than this project
                // compiles with; resolved from kernel32 at runtime so a logging probe does not
                // move the SDK floor for the whole client.
                typedef BOOL (WINAPI *PFN_GetProcessInformation)(HANDLE, PROCESS_INFORMATION_CLASS, LPVOID, DWORD);
                static PFN_GetProcessInformation s_getProcInfo = nullptr;
                static bool s_looked = false;
                if (!s_looked) {
                    s_looked = true;
                    if (HMODULE k32 = GetModuleHandleW(L"kernel32.dll")) {
                        s_getProcInfo = (PFN_GetProcessInformation)GetProcAddress(k32, "GetProcessInformation");
                    }
                }
                // -1 = no such export, -(GetLastError()) = the call refused. Distinguishing them
                // matters: the first says "wrong Windows", the second says "wrong call", and they
                // want opposite fixes. One undifferentiated "?" is undiagnosable, which is exactly
                // what the first build of this probe produced.
                PROCESS_POWER_THROTTLING_STATE pt = {};
                pt.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
                int eco = -1;
                if (s_getProcInfo) {
                    SetLastError(0);
                    if (s_getProcInfo(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt))) {
                        eco = (pt.ControlMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
                            ? ((pt.StateMask & PROCESS_POWER_THROTTLING_EXECUTION_SPEED) ? 1 : 0)
                            : 0;
                    } else {
                        const DWORD e = GetLastError();
                        eco = e ? -(int)e : -1;
                    }
                }
                // fg=1 when the foreground window belongs to THIS process. Compared by owning
                // PID rather than against a stored HWND so it needs no handle from the proxy and
                // stays correct if MW recreates its window. This is the input to the throttle
                // question: EcoQoS normally spares a foreground app, so "fg=1 ecoqos=THROTTLED"
                // and "fg=0" are very different stories about the same slow frame.
                DWORD fgPid = 0;
                GetWindowThreadProcessId(GetForegroundWindow(), &fgPid);
                char ecobuf[32];
                if (eco == 1)       { _snprintf_s(ecobuf, sizeof(ecobuf), _TRUNCATE, "THROTTLED"); }
                else if (eco == 0)  { _snprintf_s(ecobuf, sizeof(ecobuf), _TRUNCATE, "off"); }
                else if (eco == -1) { _snprintf_s(ecobuf, sizeof(ecobuf), _TRUNCATE, "?(noexport)"); }
                else                { _snprintf_s(ecobuf, sizeof(ecobuf), _TRUNCATE, "?(err=%d)", -eco); }
                char dispBuf[96];
                describeDisplay(dispBuf, sizeof(dispBuf));   // [lowfps] probe: refresh + window mode
                LOG::logline(">> [hb] proc: ecoqos=%s prio=0x%lx fg=%d | %s | present=%.2f max %.2f pace=%.2f ms",
                             ecobuf,
                             (unsigned long)GetPriorityClass(GetCurrentProcess()),
                             (fgPid && fgPid == GetCurrentProcessId()) ? 1 : 0, dispBuf,
                             g_lfPresN ? g_lfPresSum / g_lfPresN : 0.0, g_lfPresMax,
                             g_lfPresN ? g_lfPaceSum / g_lfPresN : 0.0);
                g_lfPresSum = 0.0; g_lfPaceSum = 0.0; g_lfPresMax = 0.0; g_lfPresN = 0;
            }
            // Host phase split as the CLIENT received it (Tier 1 wire echo). Cross-check against
            // mgeHost64.log's `host split`/`gpu split`: matching numbers prove the x86/x64
            // HostFrameTimings layout agrees. gpuFrame is whole-command-buffer GPU EXECUTION —
            // compare it to the "Forge Host Frame (inflight)" Tracy box, which is the whole RPC
            // round trip and typically ~2x this. Instantaneous (last frame), not averaged.
            {
                const auto& h = g_lastHostTimings;
                LOG::logline(">> [hb] host recv: gpuFrame=%.2f | cpu setup=%.2f cull=%.2f record=%.2f post=%.2f"
                             " | gpuWait=%.2f total=%.2f ms",
                             h.gpuFrameMs, h.cpuSetupMs, h.cpuCullMs, h.cpuRecordMs, h.cpuPostMs,
                             h.gpuWaitMs, h.totalMs);
            }
            // Part A: per-frame host-geom upload cost, broken down by cause over the same window.
            // parts/frame + KB/frame per category; skin=NPC/creature, morph=pos rewrite (morphing
            // statics + particle regen), uvleak should stay ~0 after the UVController takeover.
            const double invN = 1.0 / g_hb.n;
            auto pf = [&](RenderProcess::UploadCat c) { return g_upHb.parts[c] * invN; };
            auto kf = [&](RenderProcess::UploadCat c) { return g_upHb.bytes[c] * invN / 1024.0; };
            std::uint64_t totB = 0; std::uint32_t totP = 0;
            for (int c = 0; c < RenderProcess::kUpCount; ++c) { totB += g_upHb.bytes[c]; totP += g_upHb.parts[c]; }
            LOG::logline(">> [uploads] %u frames avg/frame: total=%.1f parts/%.1fKB | "
                         "new=%.1f/%.1f skin=%.1f/%.1f morph=%.1f/%.1f vcol=%.1f/%.1f "
                         "topo=%.1f/%.1f uvleak=%.1f/%.1f other=%.1f/%.1f",
                         g_hb.n, totP * invN, totB * invN / 1024.0,
                         pf(RenderProcess::kUpNew),   kf(RenderProcess::kUpNew),
                         pf(RenderProcess::kUpSkin),  kf(RenderProcess::kUpSkin),
                         pf(RenderProcess::kUpMorph), kf(RenderProcess::kUpMorph),
                         pf(RenderProcess::kUpVcol),  kf(RenderProcess::kUpVcol),
                         pf(RenderProcess::kUpTopo),  kf(RenderProcess::kUpTopo),
                         pf(RenderProcess::kUpUvLeak),kf(RenderProcess::kUpUvLeak),
                         pf(RenderProcess::kUpOther), kf(RenderProcess::kUpOther));
            g_upHb = UploadAccum{};
            g_hb = Accum{};
        }

        if (feed >= kSpikeMs) {
            // Overlap diagnosis: early = kickoff fired at BeginScene(0) (vs late EndScene); defer =
            // frame-ahead deferred its finish to the next collect; pipe = this stat came from the
            // deferred collect path. A slow frame with early=0/defer=0 ran FUSED (host fully exposed
            // → the overlap was never armed); early=1/defer=1 but render≈host means the host GPU
            // simply outran the MW overlap window (host-bound — needs host shrink or earlier kick).
            LOG::logline("!! [spike] frame %u feed=%.2fms early=%u defer=%u pipe=%u (geomflush=%.2f build=%.2f texflush=%.2f "
                         "assign=%.2f render=%.2f[host=%.2f] overlap=%.2f copy=%.2f blit=%.2f) "
                         "draws=%u skin=%u mm=%u light=%u alpha=%u cap=%u geom+=%u/%uKB tex+=%u/%uKB dt=%.2fms",
                         ks.frame, feed,
                         (unsigned)ks.early, (unsigned)ks.deferFinish, (unsigned)pipelined,
                         ks.tGeomFlush - ks.tBuild, ks.tBuild - ks.tStart,
                         ks.tTexFlush - ks.tGeomFlush, ks.tAssign - ks.tTexFlush,
                         renderBucket, fr.hostMs, fr.overlap, fr.tCopy - fr.tRender, blitMs,
                         ks.drawCount, ks.skinnedCount, ks.multiMapCount, ks.lightCount,
                         ks.alphaCount, ks.capturedCount,
                         ks.geomParts, (unsigned)(ks.geomBytes >> 10),
                         ks.texCount, (unsigned)(ks.texBytes >> 10),
                         ks.dtPresent);
        }
    }

    // ═══ KEEP-ALIVE FRAMES (tasks/forge-mw-loader.md step 1; MGE_KEEPALIVE=1, off by default) ═══════════════
    // Morrowind loads on its main thread, between a Present and the next BeginScene(0): a cell crossing (37-54 ms), a
    // door (50-180 ms and more). That whole span touches no IPC and presents nothing, and the frame kicked just before
    // it (F) sits finished in the host. So while MW is stopped a small thread takes the pipeline over: it finishes F,
    // presents it, and has the host draw the same lists again with the clock and the camera carried on, one frame per
    // normal frame time, until MW is back. MW then finds an ordinary frame in flight and collects it as always.
    //
    // OWNERSHIP. g_ka.mx covers everything a hand-over touches: g_kick, the RenderFrame channel, the D3D11 context, the
    // shared lists. The thread works only while `armed`, inside the lock. Main arms at Present's return and takes it all
    // back with kaReclaim() at every place that settles a frame (BeginScene(0)'s collect, the next Present, the loading
    // screen, reset, shutdown); the longest it waits there is the finish it would have waited for itself. The produce
    // worker runs on: it writes client-private lists only.
    //
    // TIME. A frame normally shows the world `lag` ms before its present (fire -> blit). Keep-alive frames keep that same
    // lag, so the picture moves at the normal rate into the hand-over and out of it, and MW's next frame lands ahead of
    // the last one shown, never behind it.
    struct EyeAt { double eye[3]; double sim; unsigned epoch; };
    struct KeepAliveState {
        std::mutex              mx;
        std::condition_variable cv;
        std::atomic<bool>       armed{ false };
        bool started = false, inStep = false;
        int  on = -1;                     // MGE_KEEPALIVE, -1 = not read yet
        // presents (whoever presents, under mx or on main while nothing is armed)
        double lastPresentMs = 0.0;
        double lastStepMs    = 0.0;       // the thread's own pace, also when a hold keeps its frame off the screen
        double intervalMs    = 0.0;       // normal present-to-present time (main's frames only)
        double lastCadenceMs = 0.0;
        double armMs         = 0.0;       // when MW last left our code
        // A border crossing: the camera keeps its speed. MW counts the stop one frame late, in one step (measured 12-22:
        // 20 units a picture, then 61), and that step only uses up the camera's lead.
        bool   crossing = false, catchUp = false;
        double owedS = 0.0;               // the stop's time MW has still to count, seconds; 0 = it has, or it never will
        int    owedFrames = 0;            // main's fires since that stop
        double fireMs = 0.0;              // main's last fire
        double mwEye[3] = {}, mwV[3] = {};   // MW's own camera at main's last fire, and its speed per second of MW's clock
        struct Step { float shown; bool keepAlive; float mw; };
        std::vector<Step> steps;          // [motion]: how far each picture moved the camera, around a stop
        double mwStepEye[3] = {}, mwStepDir[2] = {};
        double stepEye[3] = {};
        int    stepsLeft = 0;
        double backMs        = -1.0e9;    // when MW came back from the last stop
        unsigned lastFrames  = 0;         // keep-alive frames of the stop before this Present
        double lagMs         = 0.0;       // normal fire -> present time
        // the last frame main fired
        bool   baseValid = false;
        double baseKickMs = 0.0;
        float  baseVP[16] = {}, baseEye[3] = {}, baseSky[3] = {};
        float  velocity[3] = {};          // world units per second of MW's clock
        std::vector<PlayerPatch>   playerPatch;
        std::vector<std::uint32_t> lightPatch;
        std::uint32_t skyCount = 0;
        double baseEyeAbs[3] = {};
        std::vector<EyeAt> eyes;          // the last fires, newest last
        // the clock shipped to the host (lighting[32]): MW's, or ours while it is ahead
        double mwSim = 0.0, baseSim = 0.0;
        double clockOfs = 0.0;            // ours less MW's: the stops MW left out of its clock
        // the camera of main's fires
        double eyeNow[3] = {}, shownEye[3] = {};   // this fire's, and the newest one that was kicked
        unsigned baseEpoch = 0;
        // this stop
        double shownS = 0.0;              // seconds past the base frame the newest kick shows
        float  moved[3] = {};
        unsigned frames = 0;
        double firstMs = 0.0;
        unsigned stops = 0;
        bool   resume = false;            // main's next fire continues from the keep-alive frames
    };
    KeepAliveState& g_ka = *new KeepAliveState;   // never destroyed: the detached thread waits on it at exit

    // 1.5-ahead: a finished host frame whose RT copy waits for the blit point (see g_copyAtBlit).
    // At most one, and always the newest finished frame: set only by the park collect, drained
    // before any later finish consumes a newer frame (finishAndCopy). Its host RT slot is safe until
    // the host records the frame after next, which needs a finish first — so the drain always wins.
    // Main thread only (the copy is D3D9/DXVK work).
    struct PendingCopy {
        bool          valid = false;
        std::uint64_t frameFence = 0;
        std::uint32_t rtSlot = 0;
        KickState     ks = {};      // the kick it finished, for the [hb] accounting at the copy
        FinishResult  fr = {};
    };
    PendingCopy g_pendingCopy;
    void dropPendingCopy() { g_pendingCopy = PendingCopy{}; }

    // Copy the parked frame into g_mainTex. Called at the blit (its home) and by every backstop:
    // the next finish, collectDeferredFinish (load / reset / non-early / menu-freeze frames), and
    // Present when no UI scene blitted. No-op when nothing is parked. Returns false on a failed copy.
    // An owed menu copy (see copyHostRtToDst "A MENU NEVER WAITS"): land it once its host frame is done.
    // Without the no-wait flag (menu closed) copyHostRtToDst waits for it, as every copy used to.
    void retryOwedCopy() {
        if (!g_owedCopy.valid || !g_initOk) { return; }
        ++g_owedRetries;
        const OwedCopy o = g_owedCopy;
        if (copyHostRtToDst(o.fence, o.rtSlot) && !g_owedCopy.valid) { g_mainTexValid = true; }
    }

    bool drainPendingCopy() {
        retryOwedCopy();
        if (!g_pendingCopy.valid) {
            return true;
        }
        g_pendingCopy.valid = false;
        if (!g_initOk) {
            return false;   // seam torn down under it: nothing to copy into
        }
        MGE_ZoneScopedN("Forge RT copy (at blit)");
        const double t0 = nowMs();
        const bool ok = copyHostRtToDst(g_pendingCopy.frameFence, g_pendingCopy.rtSlot);
        const double copyMs = nowMs() - t0;
        if (!ok) {
            static bool logged = false;
            if (!logged) { LOG::logline("!! [seam] copyHostRtToDst failed (deferred copy)"); logged = true; }
            g_mainTexValid = false;
            return false;
        }
        g_mainTexValid = true;
        if (!g_pendingCopy.ks.keepAlive) {
            const double lag = std::min(nowMs() - g_pendingCopy.ks.tKick, 150.0);
            g_ka.lagMs = g_ka.lagMs > 0.0 ? g_ka.lagMs + 0.1 * (lag - g_ka.lagMs) : lag;
        }
        // The [hb] copy bucket is tCopy - tRender: restamp it to the copy's own wall time, so feed and
        // copy mean what they mean in 1-ahead (the MW work between finish and copy is not the copy).
        FinishResult fr = g_pendingCopy.fr;
        fr.tCopy = fr.tRender + copyMs;
        ++g_hb.atBlitN;
        accumFrameStats(g_pendingCopy.ks, fr, fr.tCopy, true, g_lastBlitMs);
        g_lastBlitMs = 0.0;
        return true;
    }

    bool kaOn() {
        if (g_ka.on < 0) {
            const char* e = std::getenv("MGE_KEEPALIVE");
            g_ka.on = (e && e[0] == '1') ? 1 : 0;
            if (g_ka.on) { LOG::logline(">> [keepalive] ON: the host keeps the picture alive while Morrowind loads"); }
        }
        return g_ka.on == 1;
    }

    bool kaPresenting() { return g_ka.inStep; }

    // Every world frame that reaches the window (copyHostRtToDst). Logs a gap between pictures above two normal frames:
    // the measure of the whole step, with the knob on or off.
    void kaNotePresent() {
        const double now = nowMs();
        const double gap = g_ka.lastPresentMs > 0.0 ? now - g_ka.lastPresentMs : 0.0;
        const double before = g_ka.lastPresentMs;
        g_ka.lastPresentMs = now;
        if (gap <= 0.0) { return; }
        if (g_ka.intervalMs > 0.0 && gap > 2.0 * g_ka.intervalMs) {
            double legs[3] = {};
            if (g_client) { g_client->lastFrameLegs(legs); }
            LOG::logline(">> [present-gap] %.1f ms between pictures (normal %.1f) | shown by %s | finished after %.1f, "
                         "FPS limit %.1f, lock %.1f, copy %.1f, Present %.1f | its request: %.1f until taken up, %.1f in the host, "
                         "%.1f until collected", gap, g_ka.intervalMs,
                         g_ka.inStep ? "keep-alive" : "main", g_pictureReadyMs - before, g_picturePacedMs - g_pictureReadyMs,
                         D3D11Present::presentSplit()[0], D3D11Present::presentSplit()[1], D3D11Present::presentSplit()[2],
                         legs[0], legs[1], legs[2]);
        }
    }

    void kaNoteLoadPicture(double ms) { g_ka.lastPresentMs = ms; }

    // The normal frame time, from MW's own Present cadence (not from the pictures: a keep-alive frame just before main's
    // would halve that, and the shorter time would call the next ordinary frame a stop). Frames after a stop are left out.
    void kaNoteCadence(bool loading) {
        const double now = nowMs();
        const double dt = g_ka.lastCadenceMs > 0.0 ? now - g_ka.lastCadenceMs : 0.0;
        g_ka.lastCadenceMs = (loading || g_ka.lastFrames > 1) ? 0.0 : now;
        g_ka.lastFrames = 0;
        if (dt <= 0.0 || loading) { return; }
        const double s = std::min(dt, g_ka.intervalMs > 0.0 ? 1.5 * g_ka.intervalMs : 50.0);
        g_ka.intervalMs = g_ka.intervalMs > 0.0 ? g_ka.intervalMs + 0.1 * (s - g_ka.intervalMs) : s;
    }

    // MW draws its loading bar every ~50 ms of a slow door load. The old picture stays alive instead, and the bar comes up
    // only when the load passes kBarAfterMs: until then its Presents leave the pipeline with the keep-alive thread.
    const double kBarAfterMs = [] {   // MGE_BARAFTER=<ms>: tests, where no door takes that long
        char v[16] = {};
        return GetEnvironmentVariableA("MGE_BARAFTER", v, sizeof v) ? std::atof(v) : 1500.0;
    }();
    bool kaKeepsBarBack() {
        if (g_ka.on != 1 || !g_ka.armed.load() || nowMs() - g_ka.armMs > kBarAfterMs) { return false; }
        auto* mwb = MWBridge::get();
        return mwb && mwb->IsLoaded() && !LoadPicture::saving() && (mwb->isLoadingBar() || mwb->IsLoadScreen());
    }

    // MW COUNTS THE TIME IT WAS STOPPED ONE FRAME LATE (measured 12-22): its first frame back moves a normal step, the next one
    // the whole stop, 200 ms of it at most. What stays right throughout is how far it moves per second of ITS clock. So after a
    // stop the shown camera goes on from where the keep-alive frames left it, at that speed and by the real time, and its lead is
    // simply the distance to MW's camera: the late step closes it by itself, and the rest is given back at a third of the
    // player's speed at most (the picture slows a little; it never goes back). Called once per fire, before anything reads
    // kaEye() or kaShipClock().
    constexpr double kCarryS = 0.03, kFullS = 0.08;
    double kaTravel(double s) {
        // Outside the cell loader it may be a door: full speed for 80 ms only (a texture load is about that), then 30 ms' worth.
        // (12-23: slowing from the start gave 28 21 8 72 units a picture over a 54 ms stop.)
        if (!g_ka.crossing) { return s < kFullS ? s : kFullS + kCarryS * (1.0 - std::exp(-(s - kFullS) / kCarryS)); }
        // Full speed: MW makes the time good in its next frame. Only a stop past 0.2 s slows the camera, to 0.3 s' worth.
        return s < 0.2 ? s : 0.3 - 0.1 * std::exp(-(s - 0.2) / 0.1);
    }
    // [motion]: one more picture, at `eye`. Four main ones before a stop to ten after it.
    void kaNoteStep(const double eye[3], bool keepAlive) {
        const double dx = eye[0] - g_ka.stepEye[0], dy = eye[1] - g_ka.stepEye[1];
        for (int i = 0; i < 3; ++i) { g_ka.stepEye[i] = eye[i]; }
        const float d = (float)std::sqrt(dx * dx + dy * dy);
        // MW's own step beside it (main's pictures): a step back it made itself is a collision, not our lead.
        float md = 0.0f;
        if (!keepAlive) {
            const double mx = g_ka.mwEye[0] - g_ka.mwStepEye[0], my = g_ka.mwEye[1] - g_ka.mwStepEye[1];
            for (int i = 0; i < 3; ++i) { g_ka.mwStepEye[i] = g_ka.mwEye[i]; }
            md = (float)std::sqrt(mx * mx + my * my);
            if (mx * g_ka.mwStepDir[0] + my * g_ka.mwStepDir[1] < 0.0) { md = -md; }
            if (mx * mx + my * my > 1.0) { g_ka.mwStepDir[0] = mx; g_ka.mwStepDir[1] = my; }
        }
        // Negative = against the way MW moves (not against the step before it: the one after a step back would count too).
        const bool back = dx * g_ka.mwStepDir[0] + dy * g_ka.mwStepDir[1] < 0.0;
        g_ka.steps.push_back({ back ? -d : d, keepAlive, md });
        if (keepAlive) { g_ka.stepsLeft = 20; return; }
        if (!g_ka.stepsLeft) { if (g_ka.steps.size() > 4) { g_ka.steps.erase(g_ka.steps.begin()); } return; }
        if (--g_ka.stepsLeft) { return; }
        std::string s;
        char b[24];
        for (const auto& v : g_ka.steps) {
            if (v.keepAlive) { std::snprintf(b, sizeof b, " K%.1f", v.shown); }
            else { std::snprintf(b, sizeof b, std::fabs(v.shown - v.mw) < 1.0f ? " %.1f" : " %.1f(%.1f)", v.shown, v.mw); }
            s += b;
        }
        LOG::logline(">> [motion] units per picture (MW's own):%s", s.c_str());
        g_ka.steps.clear();
    }
    void kaBeginFire() {
        const double* eye = MGE::ExactPos::eye();
        for (int i = 0; i < 3; ++i) { g_ka.eyeNow[i] = eye[i]; }
        const float mw = MWBridge::get()->simulationTime();
        const double dMw = (double)mw - g_ka.mwSim, fireMs = nowMs(), dFire = std::min((fireMs - g_ka.fireMs) * 0.001, 0.25);
        g_ka.mwSim = mw;
        g_ka.fireMs = fireMs;
        if (dMw > 0.0 && dMw < 0.002) {}   // a sliver of its clock says nothing of its speed: the last one stands
        else if (dMw > 0.0) { for (int i = 0; i < 3; ++i) { g_ka.mwV[i] = (eye[i] - g_ka.mwEye[i]) / dMw; } }
        else if (!(g_ka.resume ? g_ka.crossing : g_ka.catchUp && g_ka.owedS > 0.0)) { g_ka.mwV[0] = g_ka.mwV[1] = g_ka.mwV[2] = 0.0; }   // a pause
        for (int i = 0; i < 3; ++i) { g_ka.mwEye[i] = eye[i]; }
        const bool resume = g_ka.resume;
        g_ka.resume = false;
        if (!kaOn()) {   // (switched off in the panel: nothing of an earlier stop may come back later)
            g_ka.baseValid = g_ka.catchUp = false;
            g_ka.eyes.clear();
            return;
        }
        if (resume) {
            // Real time since the last frame MW fired, and at least a normal frame past the newest keep-alive one: MW often
            // comes back just after that was kicked, and the two would show almost the same instant.
            const double wall = std::max((fireMs - g_ka.baseKickMs) * 0.001, g_ka.shownS + 0.001 * g_ka.intervalMs);
            const bool paused = dMw <= 0.0 && !g_ka.crossing;   // (at a border with MW's loading bar its clock stands too, and the late step follows)
            g_ka.clockOfs = std::max(0.0, g_ka.baseSim + (paused ? g_ka.shownS : wall) - mw);
            const bool same = g_ka.baseEpoch == g_cellEpoch;   // not through a door
            g_ka.owedS = same && !paused ? std::max(0.0, (g_ka.catchUp ? g_ka.owedS : 0.0) + wall - dMw) : 0.0;
            g_ka.owedFrames = 0;
            g_ka.catchUp = same;
            double lead2 = 0.0;
            if (same) {
                for (int i = 0; i < 3; ++i) {
                    g_ka.eyeNow[i] = g_ka.baseEyeAbs[i] + g_ka.velocity[i] * kaTravel(wall);
                    lead2 += (g_ka.eyeNow[i] - eye[i]) * (g_ka.eyeNow[i] - eye[i]);
                }
            }
            LOG::logline(">> [keepalive] MW is back from a %s: its clock moved %.1f ms over %.1f ms | %.1f ms to catch up, %.1f units ahead",
                         !same ? "door" : g_ka.crossing ? "border" : paused ? "pause" : "load", 1000.0 * dMw, 1000.0 * wall,
                         1000.0 * g_ka.owedS, std::sqrt(lead2));
            return;
        }
        if (!g_ka.catchUp || g_ka.baseEpoch != g_cellEpoch) { g_ka.catchUp = false; return; }
        g_ka.clockOfs = std::max(0.0, g_ka.clockOfs - (dMw - dFire));   // the shipped clock: real time as well
        // MW's late step is here, or four frames without it: it is not coming.
        if (dMw - dFire > 0.3 * g_ka.owedS || ++g_ka.owedFrames >= 4) { g_ka.owedS = 0.0; }
        double sp2 = 0.0, lead2 = 0.0, lead[3];
        for (int i = 0; i < 3; ++i) {
            lead[i] = g_ka.shownEye[i] + g_ka.mwV[i] * dFire - eye[i];
            lead2 += lead[i] * lead[i];
            sp2 += g_ka.mwV[i] * g_ka.mwV[i];
        }
        const double sp = std::sqrt(sp2), len = std::sqrt(lead2);
        double give = g_ka.owedS > 0.0 ? 0.0 : 1.0 - std::exp(-dFire / 0.1);
        if (sp > 50.0 && give * len > 0.33 * sp * dFire) { give = 0.33 * sp * dFire / len; }
        if (g_ka.owedS <= 0.0 && len < std::max(0.1, 0.002 * sp)) { g_ka.catchUp = false; return; }   // MW's own again
        for (int i = 0; i < 3; ++i) { g_ka.eyeNow[i] = eye[i] + lead[i] * (1.0 - give); }
    }
    const double* kaEye() { return g_ka.eyeNow; }   // the camera this fire shows: MW's, plus the lead above
    float kaShipClock() { return (float)(MWBridge::get()->simulationTime() + g_ka.clockOfs); }

    // Main has just fired a parked frame: what a keep-alive frame needs to carry on from it.
    void kaNoteFire(const float* viewProj, const float* shadeEye, std::uint32_t skyCount) {
        if (!kaOn()) { return; }
        const double* eye = kaEye();   // the shown path: a second stop carries on from it, lead and all
        for (int i = 0; i < 3; ++i) { g_ka.shownEye[i] = eye[i]; }
        // The speed is MW's own, by its own clock: right through a late step, and free of the lead.
        if (g_ka.eyes.empty() || g_ka.mwSim - g_ka.eyes.back().sim >= 0.002 || g_ka.mwSim < g_ka.eyes.back().sim
            || g_ka.eyes.back().epoch != g_cellEpoch) {
            g_ka.eyes.push_back(EyeAt{ { g_ka.mwEye[0], g_ka.mwEye[1], g_ka.mwEye[2] }, g_ka.mwSim, g_cellEpoch });
        }
        if (g_ka.eyes.size() > 10) { g_ka.eyes.erase(g_ka.eyes.begin()); }
        // Speed over the last three frames; none across a teleport, and none when the newest step disagrees with it by more
        // than half (starting, stopping, a sharp turn, a step up): better a still camera than a wrong one.
        // The height goes by the last ~0.25 s instead: on stairs the camera moves in steps, and three frames on a tread are
        // level (the picture then left the staircase).
        const EyeAt& a = g_ka.eyes[g_ka.eyes.size() > 4 ? g_ka.eyes.size() - 4 : 0];
        const EyeAt& b = g_ka.eyes.back();
        kaNoteStep(eye, false);
        float v[3] = {};
        const double ds = b.sim - a.sim;
        if (g_ka.eyes.size() >= 3 && a.epoch == b.epoch && ds > 0.001) {
            const EyeAt* z = &a;
            for (const EyeAt& e : g_ka.eyes) { if (e.epoch == b.epoch && b.sim - e.sim <= 0.25) { z = &e; break; } }
            const EyeAt& p = g_ka.eyes[g_ka.eyes.size() - 2];
            const double lastDs = std::max(0.001, b.sim - p.sim);
            double off2 = 0.0, all2 = 0.0;
            for (int i = 0; i < 2; ++i) {
                v[i] = (float)((b.eye[i] - a.eye[i]) / ds);
                const double o = (b.eye[i] - p.eye[i]) / lastDs - v[i];
                off2 += o * o;
                all2 += (double)v[i] * v[i];
            }
            v[2] = (float)((b.eye[2] - z->eye[2]) / std::max(0.001, b.sim - z->sim));
            if (off2 > 0.25 * all2) {
                static unsigned s_said = 0;
                if (all2 > 100.0 * 100.0 && s_said++ < 40) {
                    LOG::logline(">> [keepalive] speed in doubt: %.0f over 3 frames, last step off by %.0f (%.1f ms)", std::sqrt(all2), std::sqrt(off2), 1000.0 * lastDs);
                }
            }
            // No upper limit: a jump is caught by the doubt above and by the cell epoch. (A 3000 units/s cut froze the picture at
            // every border for a fast player: 640 K0 622 1262 units.)
            if (off2 > 0.25 * all2) { v[0] = v[1] = v[2] = 0.0f; }
        }
        std::memcpy(g_ka.velocity, v, sizeof(v));
        std::memcpy(g_ka.baseVP, viewProj, sizeof(g_ka.baseVP));
        std::memcpy(g_ka.baseEye, shadeEye, sizeof(g_ka.baseEye));
        std::memcpy(g_ka.baseSky, shadeEye, sizeof(g_ka.baseSky));   // setSkyParkEyeDelta ships this same delta
        for (int i = 0; i < 3; ++i) { g_ka.baseEyeAbs[i] = eye[i]; g_ka.moved[i] = 0.0f; }
        g_ka.playerPatch = g_playerPatch;
        g_ka.lightPatch  = g_playerLightPatch;
        g_ka.skyCount    = skyCount;
        g_ka.baseSim     = g_ka.mwSim + g_ka.clockOfs;
        g_ka.baseEpoch   = g_cellEpoch;
        g_ka.baseKickMs  = nowMs();
        g_ka.shownS      = 0.0;
        g_ka.baseValid   = true;
    }

    // The camera-attached things in the shared lists follow the carried camera: the sky, the 3rd-person body, its torch.
    void kaMoveAttached(const float d[3]) {
        auto add = [&](void* base, std::uint32_t bytes, std::size_t at) {
            if (!base || at + 3 * sizeof(float) > bytes) { return; }
            float* t = reinterpret_cast<float*>(static_cast<std::uint8_t*>(base) + at);
            t[0] += d[0]; t[1] += d[1]; t[2] += d[2];
        };
        std::uint32_t n[4] = {}, ln = 0, sn = 0;
        void* p[4] = { g_drawVec ? g_drawVec->assigned_bytes(n[0]) : nullptr, g_skinnedVec ? g_skinnedVec->assigned_bytes(n[1]) : nullptr,
                       g_multiMapVec ? g_multiMapVec->assigned_bytes(n[2]) : nullptr, g_alphaVec ? g_alphaVec->assigned_bytes(n[3]) : nullptr };
        for (const PlayerPatch& q : g_ka.playerPatch) {
            const unsigned k = q.scratch < 3 ? q.scratch : 3u;
            for (std::uint32_t i = 0; i < q.count; ++i) { add(p[k], n[k], (std::size_t)q.at + (std::size_t)i * 64u); }
        }
        void* lp = g_lightVec ? g_lightVec->assigned_bytes(ln) : nullptr;
        for (std::uint32_t at : g_ka.lightPatch) { add(lp, ln, at); }
        void* sp = (g_skyVec && g_ka.skyCount) ? g_skyVec->assigned_bytes(sn) : nullptr;
        for (std::uint32_t i = 0; i < g_ka.skyCount; ++i) {
            add(sp, sn, (std::size_t)i * sizeof(IPC::SkyDrawWire) + offsetof(IPC::SkyDrawWire, world) + 12u * sizeof(float));
        }
    }

    bool kaKickAgain(double shown);
    // One keep-alive frame (thread, mx held): finish the frame in flight, show it, kick the next.
    void kaStep() {
        MGE_ZoneScopedN("Keep-alive frame");
        double hostMs = 0.0;
        IPC::HostFrameTimings t{};
        std::uint64_t fence = 0;
        std::uint32_t slot = 0;
        const bool ok = g_client->renderSceneFinish(&hostMs, &t, &fence, &slot, /*keepWindow=*/true);
        if (g_hostZoneOpen) { MGE_TracyHostFrameEnd(g_hostZoneCtx); g_hostZoneOpen = false; }
        if (!ok || !g_ka.armed.load()) {
            // MW came back while we waited (or the host failed): main collects this one as an early finish.
            g_kick.rpcPending = false;
            g_kick.rpcEarlyFinished = true;
            g_kick.earlyOk = ok;
            g_kick.earlyHostMs = hostMs;
            g_kick.earlyHostTimings = t;
            g_kick.earlyFenceValue = fence;
            g_kick.earlyRtSlot = slot;
            g_kick.tEarlyFinish = nowMs();
            g_client->closeFrameWindow();
            g_ka.armed.store(false);
            return;
        }
        noteKeptFrame(t, fence, slot);
        g_lastFinishedFence.store(fence);
        g_ka.inStep = true;
        copyHostRtToDst(fence, slot);
        g_ka.inStep = false;
        framePaceNoteKeepAlive();
        const double now = nowMs();
        g_ka.lastStepMs = now;
        if (g_ka.frames++ == 0) { g_ka.firstMs = now; }

        // Past kBarAfterMs it is a long load: our loading screen takes over from here, this frame stays the last one and nothing is
        // left in flight behind it. Only while the player looks at the game: a stop in the background is no load.
        if (now - g_ka.armMs > kBarAfterMs && !LoadPicture::up()) {
            DWORD pid = 0;
            GetWindowThreadProcessId(GetForegroundWindow(), &pid);
            if ((pid == GetCurrentProcessId() || kBarAfterMs != 1500.0) && LoadPicture::begin(g_devHwnd, g_bbW, g_bbH)) {
                g_kick.rpcPending = false;
                g_client->closeFrameWindow();
                g_ka.armed.store(false);
                return;
            }
        }

        // What the next frame shows: its present time less the normal lag, never less than a quarter frame on.
        const double shown = std::max((now + g_ka.intervalMs - g_ka.lagMs - g_ka.baseKickMs) * 0.001,
                                      g_ka.shownS + 0.00025 * g_ka.intervalMs);
        if (g_ka.frames == 1) { g_ka.crossing = MwLine::loaderMs() > 0.0; }
        if (!kaKickAgain(shown)) {
            LOG::logline("!! [keepalive] the last frame could not be kicked again");
            g_client->closeFrameWindow();
            g_ka.armed.store(false);
        }
    }

    // Main, a frame whose own payload is void (the view changed between build and fire): the last frame once more, its camera
    // carried on, so the picture keeps its beat. False = nothing was kicked.
    bool kaRepeatLast(unsigned frame) {
        if (!kaOn() || !g_ka.baseValid || g_ka.baseEpoch != g_cellEpoch || g_ka.resume || g_readbackCopy) { return false; }
        std::lock_guard<std::mutex> l(g_ka.mx);
        g_ka.crossing = false;
        if (!kaKickAgain(std::max((nowMs() - g_ka.baseKickMs) * 0.001, g_ka.shownS))) { return false; }
        g_kick.parkFired = g_kick.early = g_kick.deferFinish = true;
        g_kick.frame = frame;
        return true;
    }

    // The host draws the lists of the last fire again, `shown` seconds past it. mx held.
    bool kaKickAgain(double shown) {
        g_ka.shownS = shown;
        const double travel = kaTravel(shown);
        float d[3], step[3];
        for (int i = 0; i < 3; ++i) {
            d[i] = (float)(g_ka.velocity[i] * travel);
            step[i] = d[i] - g_ka.moved[i];
            g_ka.moved[i] = d[i];
        }
        const double shownEye[3] = { g_ka.baseEyeAbs[0] + d[0], g_ka.baseEyeAbs[1] + d[1], g_ka.baseEyeAbs[2] + d[2] };
        kaNoteStep(shownEye, true);
        if (step[0] != 0.0f || step[1] != 0.0f || step[2] != 0.0f) { kaMoveAttached(step); }

        IPC::Client::AgainPatch a = {};
        std::memcpy(a.viewProj, g_ka.baseVP, sizeof(a.viewProj));
        for (int c = 0; c < 4; ++c) {   // translate(-d) * viewProj (row vectors)
            a.viewProj[12 + c] -= d[0] * a.viewProj[0 + c] + d[1] * a.viewProj[4 + c] + d[2] * a.viewProj[8 + c];
        }
        for (int i = 0; i < 3; ++i) { a.shadeEye[i] = g_ka.baseEye[i] + d[i]; a.skyParkEyeDelta[i] = g_ka.baseSky[i] + d[i]; }
        a.simTime = (float)(g_ka.baseSim + shown);
        a.playerStep[0] = step[0]; a.playerStep[1] = step[1];
        waitCopyForSlotReuse();
        g_kick.rpcPending = g_client->renderSceneAgain(a);
        g_kick.keepAlive = true;
        g_kick.tKick = nowMs();
        if (!g_kick.rpcPending) { return false; }
        MGE_TracyHostFrameBegin(g_hostZoneCtx);
        g_hostZoneOpen = true;
        return true;
    }

    void kaThread() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2 /*CREATE_WAITABLE_TIMER_HIGH_RESOLUTION*/, TIMER_ALL_ACCESS);
        if (!timer) { timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS); }
        for (;;) {
            double wait = 0.0;
            {
                std::unique_lock<std::mutex> l(g_ka.mx);
                g_ka.cv.wait(l, [] { return g_ka.armed.load(); });
                // Half a frame of grace before the first one: MW's ordinary unevenness is not a stop. None when MW is
                // inside its cell loader for longer than an ordinary call: that is a stop, and the picture stays on the beat.
                const double beat = (g_ka.frames ? g_ka.lastStepMs : g_ka.lastPresentMs) + g_ka.intervalMs;
                // Just after a stop the frames carry the new cells' work: a late one is likely, so only 2 ms of grace.
                const double grace = (g_ka.frames || MwLine::loaderMs() > 3.0) ? 0.0
                                   : nowMs() - g_ka.backMs < 300.0 ? 2.0 : 0.5 * g_ka.intervalMs;
                wait = beat + grace - nowMs();
                if (grace > 0.0 && wait > 0.2) { wait = std::max(1.0, beat - nowMs()); }   // look again on the beat, then every ms
                else
                if (wait <= 0.2) {
                    // A modal dialog or a debugger is not a load: leave the picture after 20 s. Not under our loading screen: it carries the
                    // dialog and its cursor (and a load may be longer).
                    if (g_ka.frames && !LoadPicture::up() && nowMs() - g_ka.firstMs > 20000.0) { g_ka.armed.store(false); continue; }
                    kaStep();
                    continue;
                }
            }
            LARGE_INTEGER rel;
            rel.QuadPart = -(LONGLONG)(std::min(wait, 50.0) * 10000.0);
            if (timer && SetWaitableTimer(timer, &rel, 0, nullptr, nullptr, FALSE)) { WaitForSingleObject(timer, 100); }
            else { Sleep(1); }
        }
    }

    // Any thread but the keep-alive one: everything a frame's finish touches is the caller's again on return.
    void kaReclaim() {
        if (!g_ka.started) { return; }
        const double t0 = nowMs();
        g_ka.armed.store(false);
        std::lock_guard<std::mutex> l(g_ka.mx);
        if (g_ka.frames) {
            const double now = nowMs();
            const float* m = g_ka.moved;
            ++g_ka.stops;
            LOG::logline(">> [keepalive] stop #%u: %u frames over %.1f ms (normal frame %.1f, lag %.1f) | camera carried %.1f units | "
                         "hand-back %.2f ms", g_ka.stops, g_ka.frames, now - g_ka.firstMs, g_ka.intervalMs, g_ka.lagMs,
                         std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]), now - t0);
            g_ka.lastFrames = g_ka.frames;
            if (now - g_ka.backMs > 300.0) { g_ka.backMs = now; }   // a stop inside the window does not extend it
            g_ka.frames = 0;
            g_ka.resume = true;
        }
    }

    // Main, at Present's return: MW may stop from here to its next BeginScene(0).
    void kaArm() {
        if (g_ka.armed.load()) { return; }   // still running behind MW's loading bar (kaKeepsBarBack)
        auto* mwb = MWBridge::get();
        kaNoteCadence(!mwb || !mwb->IsLoaded() || mwb->isLoadingBar() || mwb->IsLoadScreen());
        if (!kaOn()) { return; }
        if (g_produceMode != 3 || !D3D11Present::enabled() || !(g_seamProbe & 4u) || !g_initOk || !g_enabled || !g_client
            || !g_ka.baseValid || g_ka.intervalMs <= 0.0 || g_ka.lagMs <= 0.0
            || !g_kick.rpcPending || !g_kick.parkFired || g_pendingCopy.valid || g_keepUiWant || g_readbackCopy
            || g_client->giHold() || g_loadHoldT0   // the picture is being held back on purpose
            || !mwb || !mwb->IsLoaded() || mwb->IsMenu() || mwb->isLoadingBar() || mwb->IsLoadScreen()) {
            return;
        }
        std::lock_guard<std::mutex> l(g_ka.mx);
        if (!g_ka.started) { g_ka.started = true; std::thread(kaThread).detach(); }
        g_ka.armMs = nowMs();
        g_ka.armed.store(true);
        g_ka.cv.notify_one();
    }

    // Cell-change shadow eviction (see g_cellEpoch): bump the epoch on any load-door
    // transition BEFORE buildLightList so the cleared identity map hands every new-cell light a
    // fresh id. Signal = the engine's authoritative interior-cell pointer (covers
    // interior<->interior and interior<->exterior) OR a single-frame eye teleport (covers
    // exterior<->exterior load doors / fast travel, which keep the interior pointer null).
    // Runs once per produced frame: from kickoffBody on the serial/inline paths, from
    // fireParked (main, frame start) in produce mode 3 — never both in one frame.
    void contentProbeWindowEnd(unsigned frame);   // geometry content probe (defined with captureGeometry)

    void checkCellEpochAndPurge(unsigned frame) {
        void* dh = MGE::SceneGraph::getDataHandler();
        const void* interiorCell = dh ? MGE::DataHandlerView::currentInteriorCell(dh) : nullptr;
        const float eye[3] = { DistantLand::eyePos.x, DistantLand::eyePos.y, DistantLand::eyePos.z };
        static const void* s_lastInteriorCell = nullptr;
        static float       s_lastEye[3] = { 1e30f, 1e30f, 1e30f };
        static bool        s_haveEye = false;
        const float ex = eye[0] - s_lastEye[0], ey = eye[1] - s_lastEye[1], ez = eye[2] - s_lastEye[2];
        const bool teleport = s_haveEye && (ex*ex + ey*ey + ez*ez > kCellTeleportDist * kCellTeleportDist);
        // SAVE-GAME RELOAD. Neither signal above fires when you reload a save of where you already
        // are: the interior-cell pointer is unchanged and the eye lands back on the same spot — yet
        // MW tore the scene graph down and rebuilt it, so every cached entry is keyed on a dead
        // shape address while the new scene captures alongside it. That is the reported "reload →
        // frozen duplicate NPCs", and the stale skinned entries (dead bone palettes) are the
        // "broken skinning" in the same report — one root cause, two symptoms.
        //
        // The signal is MW's loading bar, latched for us by frameSetupEarly (see noteLoadingBar):
        // this function runs only on PRODUCED frames and a load produces none, so reading the flag
        // here would never catch it up. g_sawLoadingBar is sticky — consumed, not sampled — so the
        // purge fires on the first produced frame after the load however long that takes.
        //
        // ONCE PER LOADING-BAR EPISODE. A load normally produces no frames while the bar is up, so the flag meets
        // one produced frame. But a modal box MW raises INSIDE a load (a missing-texture warning, 12-14) keeps the
        // bar up while MW renders frames: the flag was set again every frame, every frame purged the scene as a
        // fresh reload, and the host's GI warm hold restarted on each "new space" and skipped every Present, so the
        // screen froze and the box never showed. Re-armed only by a produced frame that saw no bar.
        static bool s_reloadArmed = true;
        const bool reloaded = g_sawLoadingBar && s_reloadArmed;
        s_reloadArmed = !g_sawLoadingBar;
        g_sawLoadingBar = false;
        if (interiorCell != s_lastInteriorCell || teleport || reloaded) {
            ++g_cellEpoch;
            g_lightTracks.clear();   // new-cell lights all take fresh ids (no address-reuse inheritance)
            // The scene graph was torn down with the old cell, but the geometry cache keys on
            // shape ADDRESSES and cannot see that — so the old cell's entries survive and get
            // emitted below for a frame (the one-frame flash of the previous cell's objects/NPCs
            // on a transition). Purge them here, BEFORE buildGeometryDrawLists runs.
            //
            // NOT on the very first evaluation: s_lastInteriorCell starts null, so frame 0 always
            // looks like a "transition" — and purging there would throw away the 1524 entries the
            // startup walk just captured, for nothing. There is no old cell to leave yet. (s_haveEye
            // is false exactly once, which is the same condition the teleport test already uses.)
            const bool firstEval = !s_haveEye;
            LOG::logline(">> [cell-purge] at %.1f ms since launch: epoch=%u frame=%u interiorChanged=%d teleport=%d reloaded=%d first=%d cached=%u",
                         LOG::sinceLaunchMs(), g_cellEpoch, frame, (int)(interiorCell != s_lastInteriorCell), (int)teleport,
                         (int)reloaded, (int)firstEval, (unsigned)MGE::GeometryCache::cache().size());
            if (firstEval) {
                LOG::logline(">> [startup] first world scene at %.1f ms since launch", LOG::sinceLaunchMs());
            }
            g_texSyncFrame = g_frame;   // this build's first sights load full files (see g_texSyncFrame)
            // See g_loadHoldT0. The first load of a session too: MW's loading picture stays up for it.
            g_loadHoldT0 = GetTickCount() | 1u; g_loadHoldFrames = 0;
            g_gridWorkLeft.store(g_gridPrefetchMB != 0 && g_texVec);
            g_loadHoldSettle = firstEval || reloaded; g_loadHoldQuick = 0; g_loadHoldLastMs = 0.0;
            LOG::logline(">> [load-hold] armed at frame %u%s", frame, g_loadHoldSettle ? " (a save load)" : "");
            contentProbeWindowEnd(frame);   // MGE_GEOM_CONTENT_PROBE: the window up to this load
            aliasWindowEnd(frame);          // geometry dedup: the same window
            if (!firstEval) {
                // KEEP THE LAST EXTERIOR (MGE_KEEP_EXTERIOR=0 turns it off). MW keeps the exterior
                // loaded across an interior visit, so on the way in its entries are parked rather than
                // purged (host slots kept), and on the way back out they are restored instead of
                // re-captured shape by shape over a 64-frame window. Interior -> interior keeps them
                // parked (guild hall -> sub-room -> out). The loading-bar flag cannot tell a door from a
                // save load (door hops raise it too), so restoreParked validates every entry against
                // MW's live roots instead and releases whatever was not reattached.
                static int s_keepExt = -1;
                if (s_keepExt < 0) {
                    char e[16] = {};
                    s_keepExt = (GetEnvironmentVariableA("MGE_KEEP_EXTERIOR", e, sizeof(e)) > 0 && e[0] == '0') ? 0 : 1;
                    LOG::logline(">> [park] keep the last exterior across an interior hop: %s "
                                 "(MGE_KEEP_EXTERIOR=0 turns it off)", s_keepExt ? "ON" : "OFF");
                }
                const bool wasExterior = (s_lastInteriorCell == nullptr);
                const bool nowExterior = (interiorCell == nullptr);
                if (s_keepExt && wasExterior && !nowExterior) {
                    // The LAST exterior eye: on this frame `eye` is already inside.
                    MGE::GeometryCache::parkExterior(s_lastEye);
                } else if (!nowExterior && interiorCell == s_lastInteriorCell) {
                    // Reloaded in place inside: the save load tore the parked exterior down too.
                    MGE::GeometryCache::releaseParked("reload");
                }
                MGE::GeometryCache::purgeAll();
                if (nowExterior) {
                    if (!wasExterior) MGE::GeometryCache::restoreParked(dh, eye);
                    else              MGE::GeometryCache::releaseParked("exterior teleport/reload");
                }
                // Then resolve those keys to host slots IMMEDIATELY — do not leave them for the
                // deferred drain in flushGeometry(). The purge just released our engine refs, so
                // the old shapes are freed and the allocator will hand the SAME ADDRESSES to the
                // new cell's shapes; buildGeometryDrawLists (below) then re-captures them under
                // the very same keys and assigns them fresh host slots. A drain running after
                // that would look each evicted key up in g_keySlot, find the NEW slot, and
                // release the object we just uploaded — losing every part of the new cell that
                // landed on a recycled address (measured: ~half a cell, every save load).
                // Draining here resolves the keys to the OLD slots, while they still mean what
                // they meant at purge time.
                drainReleasedSlots();
                // BULK release at a load: the whole old cell, in this build's blob AHEAD of the new
                // cell's parts (the build below appends those). Trickled 64 per flush, the old cell's
                // arena ranges were still held when the new cell uploaded, so the host doubled the
                // arena instead of reusing them (stress: 320 -> 640 MB, 15403 releases queued). The
                // host processes a chunk in order and reclaims parked ranges before it grows
                // (forgerender reclaimArenaRetired), so the new cell lands in the old one's space.
                // A load frame is allowed to be late; the per-release host cost is paid here once.
                {
                    const std::size_t queued = g_pendingReleaseSlots.size();
                    appendBoundedReleaseRecords(queued);
                    LOG::logline("-- [release] load: %zu releases shipped ahead of the new cell", queued);
                }
                texBookkeepingRelease("load");
            } else {
                // First load: no purge, so no post-load residency window either — yet this needs one
                // as much as a transition does. Whatever the pre-seam loading-screen walks left in
                // the cache (see cached= above), from HERE on the cache fills purely from the
                // engine's frustum-limited classify set, so everything behind the camera that those
                // walks missed arrives as first-sight keys on the first 180 turn. Arm the window
                // without purging: there is no old cell to flush, only a new one to make resident.
                MGE::GeometryCache::armPostLoadWalk();
            }
        }
        s_lastInteriorCell = interiorCell;
        s_lastEye[0] = eye[0]; s_lastEye[1] = eye[1]; s_lastEye[2] = eye[2];
        s_haveEye = true;
    }

    void flushAssignAndKick(IDirect3DDevice9* device, unsigned frame,
                            std::uint32_t drawCount, std::uint32_t skinnedCount,
                            std::uint32_t multiMapCount, std::uint32_t lightCount,
                            std::uint32_t skyCount, std::uint32_t alphaCount,
                            IPC::FPFrame& fpFrame, std::uint32_t fpDraws,
                            std::uint32_t fpSkinnedDraws, std::uint32_t fpAlphaDraws,
                            std::uint32_t fpMMDraws, bool fpHave,
                            const double bakeEye[3], bool parkFired,
                            double dtPresent, double tStart, double tBuild);   // fwd (defined below)

    // The produce+RPC-start body (Tier 1a made it D3D9-free). Runs either inline on the MW
    // main thread or, when g_produceOffMain, on the fresh ProduceWorker below. onStage0Composite-
    // Kickoff is the dispatcher that chooses.
    void kickoffBody(IDirect3DDevice9* device) {
        // Phase 0: the previous deferred frame is finished by onStage0CompositeKickoff (the
        // dispatcher, on the MAIN thread) BEFORE this body runs — so g_kick.deferFinish is always
        // cleared on entry. The old in-body backstop (finishAndCopy here) was removed: this body
        // can run on the produce WORKER (OVERLAP mode), and finishAndCopy does a D3D9 RT copy that
        // must never run off the main thread. If a deferred frame ever reached here uncollected it
        // would be a dispatcher bug, not something to paper over with a worker-side D3D9 finish.
        // Whole-frame no-op guarantee: rpcPending stays false on every early-out below, so
        // the paired Finish returns immediately.
        g_park.valid = false;   // mode 3: a serial/inline kickoff supersedes any parked payload
        g_kick = KickState{};
        if (!device || !g_initOk) {
            return;
        }
        // Client-side Forge driving phase, kickoff half: build draw lists → geom flush → tex
        // flush → start the host RenderFrame WITHOUT waiting. The host renders frame N while
        // MW's own frame-N work continues; onStage0CompositeFinish drains the completion and
        // composites. Zoned so the Tracy frame has NO unaccounted gap here.
        MGE_ZoneScopedN("Forge composite kickoff");

        const double tStart = nowMs();
        const double dtPresent = (g_lastPresentMs > 0.0) ? (tStart - g_lastPresentMs) : 0.0;
        g_lastPresentMs = tStart;

        // (Edge-triggered dev-key polls — F11/F12/F9/F8/… — live in pollDevKeys,
        // run once per frame from the frame-ahead collect at BeginScene(0) or from
        // onStage0CompositeFinish, so every per-frame ownership gate, including the
        // frameSetupEarly early-kickoff latch that runs BEFORE this function, sees
        // one consistent value per frame. See the comment there.)
        if (!g_enabled) {
            // Still ship any geometry the cache captured this frame (walk-driven while
            // the composite is off), so the host's mesh store is ready when F11 turns
            // it on.
            MGE_ZoneScopedN("Forge geom flush");
            flushGeometry();
            // AT3 defensive clear: nothing will consume/ship captured alpha while off — drop it so
            // a stale record can't leak in on the next F11-on frame (captures require g_enabled).
            g_capRecs.clear();
            g_capVertScratch.clear();
            g_capIdxScratch.clear();
            g_capTexMemo.clear();
            return;
        }

        const unsigned frame = g_frame++;

        // Normally already run at frame start (epochCheckAtFrameStart), BEFORE this frame's cache
        // walks. Here it is only the fallback for a frame whose frameSetupEarly never got that far.
        if (!g_epochCheckedAtStart) {
            checkCellEpochAndPurge(frame);
        }
        g_epochCheckedAtStart = false;

        // Re-walk the geometry cache to build the host's draw lists (the MGE→Forge feeding cost —
        // Phase 2 makes this GPU-resident so it goes to 0).
        std::uint32_t drawCount, skinnedCount, multiMapCount, lightCount, skyCount, alphaCount;
        IPC::FPFrame fpFrame;
        std::uint32_t fpDraws = 0, fpSkinnedDraws = 0, fpAlphaDraws = 0, fpMMDraws = 0;
        bool fpHave = false;
        {
            MGE_ZoneScopedN("Forge build draw lists");
            markWorkerPhase(WK_BUILD_DRAW);   // ensureLive reads g_cache + LIVE scene graph
            buildGeometryDrawLists(drawCount, skinnedCount, multiMapCount, alphaCount);
            markWorkerPhase(WK_BUILD_LIGHT);
            lightCount = buildLightList();
            markWorkerPhase(WK_BUILD_SKY);
            skyCount = buildSkyDrawList();
            // FP1a: before the geom flush below so first-sight arm meshes (captured by
            // this frame's FP walk) ship in the same flush the pass draws from.
            markWorkerPhase(WK_BUILD_FP);
            fpHave = buildFPFrame(fpFrame, fpDraws, fpSkinnedDraws, fpAlphaDraws, fpMMDraws);
            buildPgiEmitters();        // probe-GI near emitters (captures only), beside the FP lists
        }
        // bakeEye == eyePos here ⇒ the camera restamp inside flushAssignAndKick is the exact identity
        // (byte-identical constants). Read before the scene-read gate opens for main.
        const double* eyeNow = MGE::ExactPos::eye();
        const double bakeEye[3] = { eyeNow[0], eyeNow[1], eyeNow[2] };
        prefetchGridTextures();        // budgeted against this frame's first sights, so before streaming; reads cells
        sceneReadsDone();              // the last live scene read (before the finish gate: no deadlock)
        streamPendingTextures();       // after every resolver of the frame has queued its first sights
        const double tBuild = nowMs();

        // Everything above wrote only client-private scratch; the shared-memory half
        // (gate → flushes → assigns → constants → renderSceneKickoff) is the extracted
        // flushAssignAndKick, shared verbatim with the mode-3 park fire.
        flushAssignAndKick(device, frame, drawCount, skinnedCount, multiMapCount, lightCount,
                           skyCount, alphaCount, fpFrame, fpDraws, fpSkinnedDraws, fpAlphaDraws,
                           fpMMDraws, fpHave, bakeEye, /*parkFired=*/false, dtPresent, tStart, tBuild);
    }

    // The shared-memory half of the produce: gate → flushGeometry → flushTextures → vec
    // assigns (incl. captured-alpha) → frame constants → renderSceneKickoff → populate
    // g_kick. Extracted from kickoffBody so the mode-3 park fire (fireParked, main thread,
    // frame start) can ship a payload the worker built LAST frame. `bakeEye` = the eye the
    // payload was emitted relative to (build-time DistantLand::eyePos); the view restamp
    // below re-aims it with the CURRENT camera. On the serial paths bakeEye == eyePos and
    // every byte matches the pre-extraction code. `parkFired` marks g_kick so the collect
    // keys the finish on state, not the current produce mode.
    void flushAssignAndKick(IDirect3DDevice9* device, unsigned frame,
                            std::uint32_t drawCount, std::uint32_t skinnedCount,
                            std::uint32_t multiMapCount, std::uint32_t lightCount,
                            std::uint32_t skyCount, std::uint32_t alphaCount,
                            IPC::FPFrame& fpFrame, std::uint32_t fpDraws,
                            std::uint32_t fpSkinnedDraws, std::uint32_t fpAlphaDraws,
                            std::uint32_t fpMMDraws, bool fpHave,
                            const double bakeEye[3], bool parkFired,
                            double dtPresent, double tStart, double tBuild) {
        // Drive the host renderer into the shared RT. Async — the host fence-waits before
        // signalling completion, so at renderSceneFinish the draw is GPU-complete and the
        // resource quiescent before our copy.
        bool ok = false;
        kaBeginFire();   // the camera of this fire: MW's, plus what is left of a keep-alive stretch's lead

        // Ship this frame's captured geometry AFTER the build (Cut 2B): on fold frames
        // first-sight parts are captured DURING buildGeometryDrawLists (ensureLive lazy
        // capture), and the host must have the mesh bytes before the RenderFrame RPC
        // draws them — same reason textures flush after the build. Cheap on steady
        // frames (geom+=0KB), spikes on cell loads; goes to ~0 with Phase 2 (resident
        // GPU geometry — nothing to ship).
        const std::uint32_t geomParts = g_pendingParts;            // snapshot (flush clears it)
        const std::size_t   geomBytes = g_pendingBlob.size();

        // ---- END OF THE CLIENT-PRIVATE HALF. Everything above wrote only *Scratch/g_pendingBlob
        // (client memory); everything below writes SHARED memory the host is still reading for
        // frame N-1 — the geometry blob, then the draw/skinned/multiMap/light/sky/alpha vectors,
        // then the RenderFrame params, and finally the one imported host RT.
        //
        // Being a frame ahead means two frames are alive at once, and every resource they share is
        // single-buffered. The kick now runs AHEAD of the finish (that is what recovered the host
        // overlap), so without this gate the worker overwrites frame N's geometry while the host is
        // mid-render on N-1 — visible as alternating good/bad frames, worst on geometry that is
        // re-uploaded every frame (particles: smoke/flames flicker).
        //
        // So the gate sits HERE, not at renderSceneKickoff: the whole ~3-4ms build overlaps the
        // finish (the win), and not one shared byte is touched until main's renderSceneFinish +
        // RT copy have released frame N-1. Expected wait ≈ 0 — the finish is ~1.7ms under a ~3.5ms
        // build. If "Forge kickoff gate ms" starts showing real time, the build got cheaper than
        // the finish and double-buffering the shared vectors is the next move.
        markWorkerPhase(WK_GATE);
        gateOnPrevFinish("kickoff");

        {
            markWorkerPhase(WK_GEOM);
            MGE_ZoneScopedN("Forge geom flush");
            flushGeometry();
        }
        const double tGeomFlush = nowMs();

        // Ship any textures newly referenced this frame BEFORE the scene draw that uses them
        // (buildDrawList queued their DDS via resolveTextureSlot). Lazy: only first-seen textures.
        releaseMorrowindDroppedTextures();   // mirror first: what Morrowind freed goes now
        evictStaleTextures();   // after the geometry flush (see its comment), before the tex flush
        meterMipNeed();         // numbers only (tasks/forge-mip-streaming.md phase 1)
        const std::uint32_t texCount = g_texPendingCount;          // snapshot (flush clears it)
        const std::size_t   texBytes = g_texPendingBytes;
        {
            markWorkerPhase(WK_TEX);
            MGE_ZoneScopedN("Forge tex flush");
            flushTextures();
        }
        const double tTexFlush = nowMs();
        markWorkerPhase(WK_ASSIGN);

        // PARK-LAG CORRECTION — same shape as the sky pre-cancel below, for the same reason, and
        // it must run BEFORE the assigns: everything under here is shared memory the host reads.
        //
        // The camera restamp re-aims the whole payload with THIS frame's camera, which plants every
        // shipped transform at the world position it held at BUILD time. Right for the world, wrong
        // for the player: the camera is welded to them, so their one-frame staleness is the only
        // lag in the frame that is fully correlated with where you are looking — the body slides
        // off centre while you move and slots back when you stop.
        //
        // The delta comes from the player NODE, not the eye. In 3rd person the camera also ORBITS
        // a standing player, and an eye delta would shove the body sideways on a pure mouse-look —
        // a new artifact in place of the old one. Pose is deliberately NOT corrected: the limbs are
        // one frame stale and stay that way, because that error is small and uncorrelated.
        //
        // ⚠ THE DELTA IS THE NODE'S WHOLE RIGID MOTION, NOT ITS TRANSLATION. A 3rd-person mouse turn
        // YAWS the player node while the camera orbits it; translation-only left the body facing
        // where it faced at BUILD time under a camera aimed with the FIRE-time yaw, so every turn
        // showed the body one frame behind the orbit — and with a varying build->fire gap that
        // reads as jitter on rotation (user, 2026-10-03: "player rotation clearly shows the
        // jitter, MW doesn't have it with f11"). Each player-owned matrix W (pos*W) becomes
        // W * Mb^-1 * Mn about the root: rows * D with D = Mb^-1 Mn, and the translation rotated
        // about the root origin, all in the payload's camera-relative space (bakeEye).
        //
        // On the serial paths build and fire are the same instant, so the delta is exactly zero and
        // every byte matches the pre-correction code.
        if ((!g_playerPatch.empty() || !g_playerLightPatch.empty()) && g_playerBakeValid) {
            double now[3];
            float  mn[9];
            if (MGE::GeometryCache::playerRootXform(now, mn)) {
                for (int i = 0; i < 3; ++i) { now[i] += kaEye()[i] - MGE::ExactPos::eye()[i]; }   // the body stays with the camera
                const float dx = static_cast<float>(now[0] - g_playerBake[0]);
                const float dy = static_cast<float>(now[1] - g_playerBake[1]);
                const float dz = static_cast<float>(now[2] - g_playerBake[2]);
                // D = Mb^-1 Mn. Mb = s*Q with Q orthonormal, so Mb^-1 = Mb^T / s^2.
                const float* mb = g_playerBakeM;
                const float  sb2 = mb[0] * mb[0] + mb[1] * mb[1] + mb[2] * mb[2];
                float D[9];
                bool  rotated = false;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        // (Mb^T Mn)[r][c] = sum_k Mb[k][r] * Mn[k][c]
                        float v = mb[0 * 3 + r] * mn[0 * 3 + c] + mb[1 * 3 + r] * mn[1 * 3 + c]
                                + mb[2 * 3 + r] * mn[2 * 3 + c];
                        v = sb2 > 0.0f ? v / sb2 : (r == c ? 1.0f : 0.0f);
                        D[r * 3 + c] = v;
                    }
                }
                for (int i = 0; i < 9; ++i) {
                    if (mb[i] != mn[i]) { rotated = true; break; }
                }
                // The root in the payload's camera-relative space: c = bakeEye - rootBake, so a
                // shipped translation T sits at T + c relative to the root (all small numbers).
                const float cx = static_cast<float>(bakeEye[0] - g_playerBake[0]);
                const float cy = static_cast<float>(bakeEye[1] - g_playerBake[1]);
                const float cz = static_cast<float>(bakeEye[2] - g_playerBake[2]);
                if (rotated || dx != 0.0f || dy != 0.0f || dz != 0.0f) {
                    for (const PlayerPatch& p : g_playerPatch) {
                        std::vector<std::uint8_t>* s =
                            (p.scratch == 0) ? &g_drawScratch     :
                            (p.scratch == 1) ? &g_skinnedScratch  :
                            (p.scratch == 2) ? &g_multiMapScratch : &g_alphaScratch;
                        // A scratch is only rebuilt wholesale, never truncated between build and
                        // fire, so an out-of-range offset would mean the two disagree about the
                        // payload — skip rather than write past it.
                        const std::size_t need = (std::size_t)p.at
                                               + (std::size_t)(p.count - 1) * 64 + 3 * sizeof(float);
                        if (p.count == 0 || need > s->size()) continue;
                        auto* t = reinterpret_cast<float*>(s->data() + p.at);
                        for (std::uint32_t i = 0; i < p.count; ++i) {
                            float* T = t + i * 16;   // translation row (12..14)
                            if (rotated) {
                                // `at` points at row 3, so the 3x3 rows sit 12 floats before it.
                                // The offset is never < 48 bytes: every patched matrix follows a
                                // header (item world, or the skinned item before its palette).
                                float* Rw = T - 12;
                                for (int r = 0; r < 3; ++r) {
                                    const float a = Rw[r * 4 + 0], b = Rw[r * 4 + 1], c = Rw[r * 4 + 2];
                                    Rw[r * 4 + 0] = a * D[0] + b * D[3] + c * D[6];
                                    Rw[r * 4 + 1] = a * D[1] + b * D[4] + c * D[7];
                                    Rw[r * 4 + 2] = a * D[2] + b * D[5] + c * D[8];
                                }
                                const float x = T[0] + cx, y = T[1] + cy, z = T[2] + cz;
                                T[0] = x * D[0] + y * D[3] + z * D[6] - cx + dx;
                                T[1] = x * D[1] + y * D[4] + z * D[7] - cy + dy;
                                T[2] = x * D[2] + y * D[5] + z * D[8] - cz + dz;
                            } else {
                                T[0] += dx;
                                T[1] += dy;
                                T[2] += dz;
                            }
                        }
                    }
                    // The carried torch: a point, moved by the same rigid delta about the root.
                    for (std::uint32_t at : g_playerLightPatch) {
                        if ((std::size_t)at + 3 * sizeof(float) > g_lightScratch.size()) continue;
                        auto* T = reinterpret_cast<float*>(g_lightScratch.data() + at);
                        if (rotated) {
                            const float x = T[0] + cx, y = T[1] + cy, z = T[2] + cz;
                            T[0] = x * D[0] + y * D[3] + z * D[6] - cx + dx;
                            T[1] = x * D[1] + y * D[4] + z * D[7] - cy + dy;
                            T[2] = x * D[2] + y * D[5] + z * D[8] - cz + dz;
                        } else {
                            T[0] += dx;
                            T[1] += dy;
                            T[2] += dz;
                        }
                    }
                }
            }
        }

        const bool haveDraw = g_drawVec && drawCount > 0
            && g_drawVec->assign_bytes(g_drawScratch.data(), (std::uint32_t)g_drawScratch.size());

        IPC::VecId   skinnedId = IPC::InvalidVector;
        std::uint32_t skinnedBytes = 0;
        if (g_skinnedVec && skinnedCount > 0
            && g_skinnedVec->assign_bytes(g_skinnedScratch.data(), (std::uint32_t)g_skinnedScratch.size())) {
            skinnedId    = g_skinnedVec->id();
            skinnedBytes = (std::uint32_t)g_skinnedScratch.size();
        }

        IPC::VecId   multiMapId = IPC::InvalidVector;
        std::uint32_t multiMapBytes = 0;
        if (g_multiMapVec && multiMapCount > 0
            && g_multiMapVec->assign_bytes(g_multiMapScratch.data(), (std::uint32_t)g_multiMapScratch.size())) {
            multiMapId    = g_multiMapVec->id();
            multiMapBytes = (std::uint32_t)g_multiMapScratch.size();
        }

        IPC::VecId   lightId = IPC::InvalidVector;
        std::uint32_t lightBytes = 0;
        if (g_lightVec && lightCount > 0
            && g_lightVec->assign_bytes(g_lightScratch.data(), (std::uint32_t)g_lightScratch.size())) {
            lightId    = g_lightVec->id();
            lightBytes = (std::uint32_t)g_lightScratch.size();
        }

        // The sky is CAMERA-ANCHORED, and that makes it the one payload the camera restamp
        // below gets wrong. buildSkyDrawList shipped each shape as (skyWorld - bakeEye), and
        // the restamp folds (bakeEye - eyeNow) into the view translation — which resolves to
        // (skyWorld - eyeNow), i.e. the sky planted at the world position it occupied at BUILD
        // time. That is exactly right for statics (they really are world-anchored) and exactly
        // wrong here: MW re-centres the sky on the camera every frame, so a mode-3 park fire
        // renders it around last frame's camera and it slides by the frame's camera delta —
        // the sky visibly lagging translation while the world tracks it (reported in-game,
        // 2026-07-23). Re-anchor to the fire-time eye by pre-cancelling the restamp: the
        // shipped (skyWorld - bakeEye) then survives verbatim into view space, which is what
        // "stationary, fixed to the camera" means. Rotation was never affected — the restamp
        // uses R_now for everything, so the sky turns with the current camera either way.
        //
        // On the serial paths bakeEye == eyePos, so the delta is 0 and this is a no-op.
        {
            const double* eyeNow = kaEye();
            const float ex = static_cast<float>(eyeNow[0] - bakeEye[0]);
            const float ey = static_cast<float>(eyeNow[1] - bakeEye[1]);
            const float ez = static_cast<float>(eyeNow[2] - bakeEye[2]);
            // ...and tell the host the same delta. The pre-cancel below makes the sky camera-attached
            // in the MAIN view, but the reflect pass mirrors it about "z = 0 camera-relative" — a
            // plane that, like everything in the payload, is BAKE-relative. The mirror therefore
            // re-introduces this delta DOUBLED (a reflection doubles any plane offset), and the
            // reflected sky steps by 2*ez whenever the camera's height changes between bake and fire:
            // walking a slope, stairs, a jump. Set unconditionally and from the SAME three
            // subtractions the pre-cancel uses, so the host's correction and the client's can never
            // describe different deltas. See bridge.h's skyParkEyeDelta.
            if (g_client) { g_client->setSkyParkEyeDelta(ex, ey, ez); }
        }
        if (skyCount > 0 && !g_skyScratch.empty()) {
            const double* eyeNow = kaEye();
            const float ex = static_cast<float>(eyeNow[0] - bakeEye[0]);
            const float ey = static_cast<float>(eyeNow[1] - bakeEye[1]);
            const float ez = static_cast<float>(eyeNow[2] - bakeEye[2]);
            if (ex != 0.0f || ey != 0.0f || ez != 0.0f) {
                const std::size_t n = g_skyScratch.size() / sizeof(IPC::SkyDrawWire);
                auto* sky = reinterpret_cast<IPC::SkyDrawWire*>(g_skyScratch.data());
                for (std::size_t i = 0; i < n; ++i) {
                    sky[i].world[12] += ex;
                    sky[i].world[13] += ey;
                    sky[i].world[14] += ez;
                }
            }
        }

        IPC::VecId   skyId = IPC::InvalidVector;
        std::uint32_t skyBytes = 0;
        if (g_skyVec && skyCount > 0
            && g_skyVec->assign_bytes(g_skyScratch.data(), (std::uint32_t)g_skyScratch.size())) {
            skyId    = g_skyVec->id();
            skyBytes = (std::uint32_t)g_skyScratch.size();
        }

        IPC::VecId   alphaId = IPC::InvalidVector;
        std::uint32_t alphaBytes = 0;
        if (g_alphaVec && alphaCount > 0
            && g_alphaVec->assign_bytes(g_alphaScratch.data(), (std::uint32_t)g_alphaScratch.size())) {
            alphaId    = g_alphaVec->id();
            alphaBytes = (std::uint32_t)g_alphaScratch.size();
        }

        // FP1a: assign the FP scratches into their vecs; a failed assign just drops that
        // list this frame (fpEnabled derives from the counts inside renderSceneKickoff).
        if (fpHave) {
            if (fpDraws > 0
                && g_fpDrawVec->assign_bytes(g_fpDrawScratch.data(), (std::uint32_t)g_fpDrawScratch.size())) {
                fpFrame.drawList  = g_fpDrawVec->id();
                fpFrame.drawCount = fpDraws;
                fpFrame.drawBytes = (std::uint32_t)g_fpDrawScratch.size();
            }
            if (fpSkinnedDraws > 0
                && g_fpSkinnedVec->assign_bytes(g_fpSkinnedScratch.data(), (std::uint32_t)g_fpSkinnedScratch.size())) {
                fpFrame.skinnedList  = g_fpSkinnedVec->id();
                fpFrame.skinnedCount = fpSkinnedDraws;
                fpFrame.skinnedBytes = (std::uint32_t)g_fpSkinnedScratch.size();
            }
            // FP1c: the blended FP parts (torch flame, enchant glow), client-sorted
            // back-to-front vs the ARM camera in buildFPFrame.
            if (fpAlphaDraws > 0 && g_fpAlphaVec
                && g_fpAlphaVec->assign_bytes(g_fpAlphaScratch.data(), (std::uint32_t)g_fpAlphaScratch.size())) {
                fpFrame.alphaList  = g_fpAlphaVec->id();
                fpFrame.alphaCount = fpAlphaDraws;
                fpFrame.alphaBytes = (std::uint32_t)g_fpAlphaScratch.size();
            }
            // FP1e: the multi-map FP parts (glow/dark/detail siblings on a held weapon).
            if (fpMMDraws > 0 && g_fpMultiMapVec
                && g_fpMultiMapVec->assign_bytes(g_fpMultiMapScratch.data(), (std::uint32_t)g_fpMultiMapScratch.size())) {
                fpFrame.mmList  = g_fpMultiMapVec->id();
                fpFrame.mmCount = fpMMDraws;
                fpFrame.mmBytes = (std::uint32_t)g_fpMultiMapScratch.size();
            }
        }

        // Probe-GI near emitters (buildPgiEmitters): assigned here with the other lists, stamped
        // into this kick by setNextPgiEmitters below. A failed assign drops that list this frame.
        IPC::VecId    pgiEmitId = IPC::InvalidVector, pgiEmitMMId = IPC::InvalidVector;
        std::uint32_t pgiEmitN = 0, pgiEmitMMN = 0;
        if (g_pgiEmitVec && !g_pgiEmitScratch.empty()
            && g_pgiEmitVec->assign_bytes(g_pgiEmitScratch.data(), (std::uint32_t)g_pgiEmitScratch.size())) {
            pgiEmitId = g_pgiEmitVec->id();
            pgiEmitN  = (std::uint32_t)(g_pgiEmitScratch.size() / sizeof(IPC::DrawItemWire));
        }
        if (g_pgiEmitMMVec && !g_pgiEmitMMScratch.empty()
            && g_pgiEmitMMVec->assign_bytes(g_pgiEmitMMScratch.data(), (std::uint32_t)g_pgiEmitMMScratch.size())) {
            pgiEmitMMId = g_pgiEmitMMVec->id();
            pgiEmitMMN  = (std::uint32_t)(g_pgiEmitMMScratch.size() / sizeof(IPC::MultiMapDrawWire));
        }

        // AT3 captured-alpha: ship the geometry buildGeometryDrawLists left in the scratch
        // (referenced by the sentinel-slot AlphaDrawWire items just packed). One 1-chunk vec
        // holds [verts (GeomVertexWire)][indices (uint16)] contiguously — indices begin at
        // capturedVertBytes. Then clear the scratch so this frame's fresh captures start at base 0
        // (the wire bases match the shipped layout because we ship the whole scratch verbatim).
        IPC::VecId   capturedId = IPC::InvalidVector;
        std::uint32_t capVertBytes = 0, capIdxBytes = 0;
        if (g_capturedVec && !g_capVertScratch.empty()) {
            capVertBytes = (std::uint32_t)(g_capVertScratch.size() * sizeof(IPC::GeomVertexWire));
            capIdxBytes  = (std::uint32_t)(g_capIdxScratch.size() * sizeof(std::uint16_t));
            static std::vector<std::uint8_t> capBlob;   // reused staging blob (contiguous verts+indices)
            capBlob.resize((std::size_t)capVertBytes + capIdxBytes);
            memcpy(capBlob.data(), g_capVertScratch.data(), capVertBytes);
            if (capIdxBytes) { memcpy(capBlob.data() + capVertBytes, g_capIdxScratch.data(), capIdxBytes); }
            if (g_capturedVec->assign_bytes(capBlob.data(), (std::uint32_t)capBlob.size())) {
                capturedId = g_capturedVec->id();
            } else {
                capVertBytes = capIdxBytes = 0;   // over one window (shouldn't happen at these caps)
            }
        }
        g_capVertScratch.clear();
        g_capIdxScratch.clear();
        const double tAssign = nowMs();

        // The MGE→Forge FEEDING cost (the bulk of the "unaccounted" client gap): every frame MGE
        // walks its scene-graph cache to rebuild the host's draw lists + uploads geom/tex over IPC.
        // This is exactly the dependence to drive toward 0 — a resident flat GPU scene (Phase 2) lets
        // the host keep geometry across frames and the GPU cull build draw lists, removing both.
        // Cut 2B bucket order: build runs FIRST now (geom flush moved after it), and on
        // fold frames the build bucket includes the ensureLive cost that used to bill
        // to buildFrustumVisibleSet (cross-run comparison caveat).
        MGE_TracyPlot("Forge prep: buildLists ms", tBuild - tStart);
        MGE_TracyPlot("Forge prep: geomFlush ms", tGeomFlush - tBuild);
        MGE_TracyPlot("Forge prep: texFlush ms", tTexFlush - tGeomFlush);
        MGE_TracyPlot("Forge prep: assign ms", tAssign - tTexFlush);

        // Only drive + composite the host when there's actual scene data this frame. With no
        // draw list (loading doors, menus, empty cells) we must NOT fall back to the bring-up
        // triangle and composite it — that flashes the debug triangle over MW's loading/menu
        // frame. Skip the seam entirely and let MW present its own (fixed-function) frame.
        //
        // THE ARMS ARE SCENE DATA. This listed only the WORLD payloads, so standing where no world
        // geometry is in view — out past the last object, looking into flat fog — emptied all five
        // and skipped the seam. "Let MW present its own frame" is not a safe fallback there: MW's
        // world draws are suppressed at the reject gate AND FP1b force-culls the arm root, so what
        // MW presents is a frame with no arms in it, while the composite stops advancing. That is
        // the reported freeze — the world stops, the arms vanish, and MW goes on animating a
        // first-person skeleton nobody draws. A frame holding nothing but arms is a real frame.
        const bool haveFP = fpHave && (fpDraws > 0 || fpSkinnedDraws > 0 || fpAlphaDraws > 0
                                       || fpMMDraws > 0);
        if (!haveDraw && skinnedId == IPC::InvalidVector && multiMapId == IPC::InvalidVector
            && skyId == IPC::InvalidVector && alphaId == IPC::InvalidVector && !haveFP) {
            // Silent until now, which is why an empty-payload skip and a genuinely stalled produce
            // looked identical from the log. Run-length: a skip lasting one frame is a load door,
            // a skip lasting hundreds is a player standing in the void.
            ++g_seamSkipRun;
            if (g_seamSkipRun == 1 || (g_seamSkipRun % 60) == 0) {
                LOG::logline(">> [seam] skip %u: no payload (draw=%u skin=%u mm=%u sky=%u alpha=%u fp=%u)",
                             g_seamSkipRun, drawCount, skinnedCount, multiMapCount, skyCount,
                             alphaCount, fpDraws + fpSkinnedDraws + fpAlphaDraws + fpMMDraws);
            }
            return;
        }
        if (g_seamSkipRun > 0) {
            LOG::logline(">> [seam] resumed after %u skipped frame(s)", g_seamSkipRun);
            g_seamSkipRun = 0;
        }

        // CAMERA-RELATIVE viewProj: the payload's world translations are pre-shifted by -bakeEye
        // (the eye at BUILD time), so the view translation row must be (bakeEye - eyeNow)·R_now:
        // v_view = (v_rel + bakeEye - eyeNow)·R_now. On the serial paths bakeEye == eyePos, the
        // delta is 0 and this reduces to the original "zero the translation row" (eyePos ==
        // inverse(mwView)·origin, hence mwView's translation row == -eye·R — the cancellation is
        // exact). Mode-3 park fires re-aim last frame's payload with THIS frame's rotation +
        // position — one adjusted matrix covers the whole payload, which is emitted relative to
        // bakeEye throughout (statics/multimap/alpha/lights/captures). Keeps the vertex pipeline
        // near the origin (no float32 large-world stretching) in every mode.
        D3DXMATRIX viewRel = DistantLand::mwView;
        {
            const double* eyeNow = kaEye();
            const float dx = static_cast<float>(bakeEye[0] - eyeNow[0]);
            const float dy = static_cast<float>(bakeEye[1] - eyeNow[1]);
            const float dz = static_cast<float>(bakeEye[2] - eyeNow[2]);
            viewRel._41 = dx * viewRel._11 + dy * viewRel._21 + dz * viewRel._31;
            viewRel._42 = dx * viewRel._12 + dy * viewRel._22 + dz * viewRel._32;
            viewRel._43 = dx * viewRel._13 + dy * viewRel._23 + dz * viewRel._33;
        }

        // UNIFIED FAR PROJECTION (Phase 1a/1b): push the far plane out to the distant-land draw
        // distance so near opaque + host-owned DL share ONE reverse-Z depth mapping (statics get
        // occluded behind distant terrain in the shared depth). Near geometry is unaffected — only
        // the far plane moves; reverse-Z keeps near precision. mwProj is the NEAR projection; recover
        // its near plane (zn = -_43/_33 for a standard D3D perspective) and re-edit only z.
        //
        // EXTERIORS ONLY — the far extension exists solely for host-owned DL, which is itself
        // gated on isExterior (lighting[27]). In ANY interior (weather or not: showcase mod
        // interiors fly a full sky) MW hardware-clips at its own far plane (~view distance):
        // giant meshes spanning the cell get most of their triangles clipped for free, and
        // everything past the fog wall is simply absent. Extending the far plane there made the
        // host rasterize + shade ALL of it — huge fill cost, and the beyond-fog geometry shades
        // to solid fogColNear (black in dark interiors), walling the view where MW shows
        // nothing. Keeping mwProj untouched clips exactly where MW clips; interior sky geometry
        // is walked from MW's own skyRoot, which MW renders inside mwProj by construction.
        const bool isExterior = MWBridge::get()->IsExterior();
        D3DXMATRIX farProj = DistantLand::mwProj;
        // S3.6: the far plane is at INFINITY, not at the draw distance. The land still stops at
        // DrawDist (the host's terrain and statics culls own that), but the sea does not: the water
        // mesh's outer ring reaches 8x past it, and a far plane at DrawDist cut it there, leaving a
        // fog-coloured wall between the waterline and the true horizon that grew with eye height
        // (atan(h / fogEnd); 11 deg from 325 m). zf -> inf of editProjectionZ: _33 = 1, _43 = -zn.
        // Exact rather than a large finite far, whose zf/(zf-zn) is 1 within a few float ulps and
        // whose slope the host's reverse-Z flip (col3 - col2) would then lose.
        if (isExterior) {
            const float zn = (farProj._33 != 0.0f) ? (-farProj._43 / farProj._33) : 4.0f;
            farProj._33 = 1.0f;
            farProj._43 = -zn;
        }
        D3DXMATRIX viewProj;
        D3DXMatrixMultiply(&viewProj, &viewRel, &farProj);

        // Tier 1 lighting (6 × float4): MW sun/ambient/fog for this frame, uploaded into the
        // host gFrameData after viewProj. sunVec is the world-space sun TRAVEL direction (the
        // shader does dot(N, -sunDir)); fogParams = (fogNearStart, fogNearEnd); dist for fog is
        // |worldPos - eyePos| in-shader.
        //
        // Sun/ambient use the CANONICAL MGE PPL/DL formula (distantland.cpp:780-792, :1141):
        //   sun     = lightSunMult * sunCol
        //   ambient = lightAmbMult * (sunAmb + ambCol)   // ambCol alone == globalAmbient, often
        //                                                 // ~0 in exteriors; the ambient fill is
        //                                                 // mostly the sun light's sunAmb term.
        RGBVECTOR sunColEff = DistantLand::lightSunMult * DistantLand::sunCol;
        RGBVECTOR ambColEff = DistantLand::lightAmbMult * (DistantLand::sunAmb + DistantLand::ambCol);
        D3DXVECTOR4 sunVecEff = DistantLand::sunVec;
        // ─── ...AND THE SAME PAIR WITH MGE'S OWN PER-WEATHER LOOK MULTIPLIERS LEFT OUT ──────────
        //
        // ⚠ Configuration.Lighting.SunMult/AmbMult ("Cloudy Sun Brightness" and its nine siblings,
        // MGEgui's Per Pixel Lighting page) are a LOOK, not a measurement — a legacy DX9-era dial
        // for shaping how bright each weather reads. They belong on the LIGHT, which is what the
        // DX9 path draws with and what the host still lights the NIGHT from. They must never reach
        // the host's EXPOSURE SETPOINT, which asks a different question: "how much light did MW put
        // in this frame?" A look dial answering a measurement question is a camera that re-exposes
        // itself every time the weather changes.
        //
        // ⚠⚠ AND IT DID EXACTLY THAT, FOR AS LONG AS THE MW-REFERRED SETPOINT HAS EXISTED. This
        // install ships Cloudy at sun 1.60 / amb 1.35 and every other non-clear weather at sun 0.00.
        // The host's reference (forgerender.cpp, mwRefLevel) latched the PRODUCT off lighting[4..10],
        // so the servo aimed 1.435x day in Cloudy and 0.398x in Overcast against 0.996x in Clear —
        // 1.5 stops of weather-driven exposure swing, off an ini table that no longer draws a single
        // pixel in the Forge path (the physical sky overwrites sunCol/ambCol wholesale at
        // blend=1/ramp=1). "clear weather is acceptable, but cloudy is so washed out" and "overcast
        // is so dark" are three rows of that table, and clear was acceptable because its two entries
        // are 1.00.
        //
        // ⚠ THE UNSCALED PAIR MUST BE CARRIED, NOT DIVIDED BACK OUT ON THE HOST. SunMult is 0.00 for
        // eight of this install's ten weathers, and a product with a zero in it does not remember
        // its other factor. So the reference rides its own two lanes ([38..39]).
        RGBVECTOR sunColRef = DistantLand::sunCol;
        RGBVECTOR ambColRef = DistantLand::sunAmb + DistantLand::ambCol;
        // INTERIORS: don't trust the proxy-captured sun/ambient — the capture only refreshes
        // when MW re-programs light state (SetLight(6) / D3DRS_AMBIENT), which happens on
        // light-set churn, not per frame. Exteriors churn constantly (the sun MOVES, geometry
        // streams), but a static interior under full Forge ownership can go untouched for
        // MINUTES: on first load the crossing kept the previous cell's sun/ambient until
        // movement or a weapon raise dirtied the light state ("stuck ambient/sun"). Read the
        // authoritative live values instead: the scene-graph sunlight (TES3DataHandler
        // sgSunlight — the NiDirectionalLight MW programs light 6 FROM; the weather
        // controller drives it in weather-flying interiors too) and, in weatherless
        // interiors, the cell record's ambient (what MW feeds D3DRS_AMBIENT; the sun light's
        // own ambient rides along live and is ~0 there — same split OpenMW uses).
        // EXTERIORS TOO (2026-07-14): the capture starves in exteriors as well, whenever MW draws no
        // lit geometry. Start the game high in the sky, outside MW's own draw range, and it programs
        // no light state at all — so sun/ambient stay FROZEN at whatever was last captured, then snap
        // the moment you drop back into range and MW re-sends light 6 ("doesn't update in the sky,
        // updates instantly when I move close"). The premise above — that exteriors churn constantly —
        // holds only while MW is actually drawing something. sgSunlight is what MW programs light 6
        // FROM and the weather controller animates it every frame regardless of what's on screen, so
        // read it live in BOTH cases. Only the STALE sunVec/sunCol/sunAmb are replaced; the exterior
        // ambient composition (sun ambient + the D3DRS_AMBIENT global) is preserved as-is.
        {
            float sdir[3], sdif[3], samb[3], sdim = 1.0f;
            if (MWBridge::get()->getSceneSunlight(sdir, sdif, samb, &sdim)) {
                D3DXVECTOR3 sd(sdir[0], sdir[1], sdir[2]);
                D3DXVec3Normalize(&sd, &sd);
                sunVecEff = D3DXVECTOR4(sd.x, sd.y, sd.z, 1.0f);
                const RGBVECTOR liveSun(sdif[0] * sdim, sdif[1] * sdim, sdif[2] * sdim);
                const RGBVECTOR liveSunAmb(samb[0] * sdim, samb[1] * sdim, samb[2] * sdim);
                sunColEff = DistantLand::lightSunMult * liveSun;
                sunColRef = liveSun;                       // ...unscaled; see the decl
                // sgSunlight.ambient ALREADY carries the cell ambient in interiors (in-game
                // verified: it equals the cell record's ambientColor byte-for-byte), so there it IS
                // the whole ambient term and adding the cell record on top would double it. Exteriors
                // keep their existing composition (sun ambient + the D3DRS_AMBIENT global ambCol) —
                // same formula as the captured path, just with a live sun ambient.
                ambColEff = isExterior ? (DistantLand::lightAmbMult * (liveSunAmb + DistantLand::ambCol))
                                       : (DistantLand::lightAmbMult * liveSunAmb);
                ambColRef = isExterior ? (liveSunAmb + DistantLand::ambCol) : liveSunAmb;
                // Periodic live-vs-captured compare (mapping oracle): after movement/weapon
                // churn refreshes the captures, fresh captured ambCol tells whether interior
                // D3DRS_AMBIENT really is ~0 (assumed above). cellAmb logged for reference.
                static std::uint32_t s_lightLogEpoch = ~0u;
                static unsigned s_lightLogN = 0;
                const bool epochEdge = (g_cellEpoch != s_lightLogEpoch);
                if (epochEdge || (s_lightLogN++ % 900 == 0)) {
                    s_lightLogEpoch = g_cellEpoch;
                    const BYTE* ca = MWBridge::get()->CellHasWeather() ? nullptr : MWBridge::get()->getInteriorAmb();
                    LOG::logline(">> [light] %s live: sun=(%.3f %.3f %.3f) sunAmb=(%.3f %.3f %.3f) cellAmb=(%.3f %.3f %.3f) dir=(%.2f %.2f %.2f) dim=%.2f",
                                 isExterior ? "exterior" : "interior",
                                 liveSun.r, liveSun.g, liveSun.b, liveSunAmb.r, liveSunAmb.g, liveSunAmb.b,
                                 ca ? ca[0] / 255.0f : -1.0f, ca ? ca[1] / 255.0f : -1.0f, ca ? ca[2] / 255.0f : -1.0f,
                                 sd.x, sd.y, sd.z, sdim);
                    LOG::logline(">> [light] captured (stale if MW drew nothing lit): sun=(%.3f %.3f %.3f) sunAmb=(%.3f %.3f %.3f) ambCol=(%.3f %.3f %.3f) dir=(%.2f %.2f %.2f)",
                                 DistantLand::sunCol.r, DistantLand::sunCol.g, DistantLand::sunCol.b,
                                 DistantLand::sunAmb.r, DistantLand::sunAmb.g, DistantLand::sunAmb.b,
                                 DistantLand::ambCol.r, DistantLand::ambCol.g, DistantLand::ambCol.b,
                                 DistantLand::sunVec.x, DistantLand::sunVec.y, DistantLand::sunVec.z);
                }
            } else {
                // The SILENT branch, and the one that matters here: with no live sgSunlight the sun
                // and ambient stay on the CAPTURED values, which refresh only on SetLight(6) /
                // D3DRS_AMBIENT — i.e. only while MW is drawing something lit. A static interior
                // reached from another interior can starve that capture completely, leaving the
                // whole frame lit by whatever was last captured, or by nothing at all. Geometry lit
                // by nothing is geometry you cannot see, which is why dropping a light into the
                // room "brings the missing pieces back": they were never missing, they were black.
                static std::uint32_t s_noSunEpoch = ~0u;
                static unsigned s_noSunN = 0;
                if (g_cellEpoch != s_noSunEpoch || (s_noSunN++ % 900 == 0)) {
                    s_noSunEpoch = g_cellEpoch;
                    LOG::logline("!! [light] getSceneSunlight FAILED (%s) — falling back to CAPTURED: "
                                 "sun=(%.3f %.3f %.3f) sunAmb=(%.3f %.3f %.3f) ambCol=(%.3f %.3f %.3f) "
                                 "-> ambient=(%.3f %.3f %.3f)",
                                 isExterior ? "exterior" : "interior",
                                 DistantLand::sunCol.r, DistantLand::sunCol.g, DistantLand::sunCol.b,
                                 DistantLand::sunAmb.r, DistantLand::sunAmb.g, DistantLand::sunAmb.b,
                                 DistantLand::ambCol.r, DistantLand::ambCol.g, DistantLand::ambCol.b,
                                 ambColEff.r, ambColEff.g, ambColEff.b);
                }
            }
        }
        // UNDERWATER IN A WEATHERLESS INTERIOR, MW TINTS sgSunlight TOO (user 2026-11-15: "lighting is
        // green when camera is underwater, it affects probes too then light pop when I emerge"). Measured
        // in a cell with zero sun and ambient: diving set BOTH to exactly UnderwaterColor x 0.85 =
        // (0.040 0.100 0.123), surfacing put them back. The host's un-blend skips weatherless cells (it
        // assumes MW never tints there), so that green lit every surface and every probe capture. The
        // cell record holds the untinted values MW shows above water; take those while submerged. The
        // physical depth falloff is waterLightTransmit's job, per fragment, not this global's.
        if (!isExterior && !MWBridge::get()->CellHasWeather()
            && MWBridge::get()->IsUnderwater(DistantLand::eyePos.z)) {
            const BYTE* ca = MWBridge::get()->getInteriorAmb();
            const BYTE* cs = MWBridge::get()->getInteriorSun();
            if (ca && cs) {
                const RGBVECTOR cellSun(cs[0] / 255.0f, cs[1] / 255.0f, cs[2] / 255.0f);
                const RGBVECTOR cellAmb(ca[0] / 255.0f, ca[1] / 255.0f, ca[2] / 255.0f);
                static std::uint32_t s_uwCellEpoch = ~0u;
                if (g_cellEpoch != s_uwCellEpoch) {
                    s_uwCellEpoch = g_cellEpoch;
                    LOG::logline(">> [light] submerged weatherless interior: MW-tinted sun=(%.3f %.3f %.3f) amb=(%.3f %.3f %.3f)"
                                 " replaced by the cell record sun=(%.3f %.3f %.3f) amb=(%.3f %.3f %.3f)",
                                 sunColRef.r, sunColRef.g, sunColRef.b, ambColRef.r, ambColRef.g, ambColRef.b,
                                 cellSun.r, cellSun.g, cellSun.b, cellAmb.r, cellAmb.g, cellAmb.b);
                }
                sunColEff = DistantLand::lightSunMult * cellSun;
                sunColRef = cellSun;
                ambColEff = DistantLand::lightAmbMult * cellAmb;
                ambColRef = cellAmb;
            }
        }
        // ─── THE SUN THAT SETS (tasks/forge-physical-sky.md P2) ──────────────────────────────────
        // ⚠ MW HAS TWO SUNS AND THEY ARE NOT THE SAME SUN. They share an AZIMUTH exactly and run
        // DIFFERENT ELEVATION ARCS, so the split is signed, varies through the day, and passes
        // through zero — one frame can therefore "disprove" it by accident. A full session traced
        // (2026-08-20, the user's own play log; raw disc elevation, i.e. before the set-correction):
        //
        //     LIGHT elev   41.09  19.92  13.88  14.24  17.25  21.42  44.72  15.34  17.86
        //     DISC  elev   69.89  25.96   0.32   1.91  15.09  31.52  73.10   6.78  17.66
        //     split       +28.80  +6.04 -13.56 -12.33  -2.16 +10.10 +28.38  -8.56  -0.20
        //
        // The LIGHT never leaves 13.8..53.1 degrees, which is exactly the range of MW's fixed sun
        // transit (-400*orbit, 75, 100): its horizontal term can never fall below 75, so the light
        // is CLAMPED to a shallow arc by construction and physically cannot rise higher or set. The
        // DISC sweeps 73 degrees on both sides of the horizon. They are two different curves that
        // happen to CROSS twice a day, and a measurement taken at a crossing (the -0.20 above, from
        // an hour-4.76 harness run) says nothing about the rest of it.
        //
        // For a physical sky the DISC is authoritative: Hosek-Wilkie is parameterised by solar
        // elevation and its circumsolar brightening has to be centred on the sun you can actually
        // SEE, or the bright region of the sky sits tens of degrees away from the sun drawn in it.
        // The `split=` field on the line below keeps this a measured quantity rather than a
        // remembered one.
        //
        // ✅ AND THE SAME TRACE SETTLES THE DUSK QUESTION THIS PORT COULD NOT ANSWER FROM SOURCE.
        // The raw disc elevation reaches 0.32 degrees and then turns back up (0.32 -> 1.91) — MW
        // bounces the DISC at the horizon too, and the correction below un-bounces it. Because the
        // turning point IS the horizon, the correction acts on an elevation of ~0 and the sky does
        // NOT snap: measured 0.32deg at the last frame before the flip, 1.91deg at the first frame
        // after. Continuous to within a couple of degrees, which the night ramp then covers.
        //
        // ⚠⚠ AND MW'S SUN LIGHT DOES NOT SET — IT BOUNCES AT THE HORIZON. Once the sun goes down MW
        // mirrors the light direction back above the horizon, deliberately, so night lighting comes
        // from a plausible direction instead of from underground. Its reported elevation therefore
        // stays POSITIVE all night, which for a model parameterised by elevation means a DAYTIME sky
        // at midnight. Reported from play as "MW's sun doesn't set, so it is daytime all the time".
        //
        // MGE has always carried the SHAPE of the fix, in two lines of DistantLand::setView — keep
        // the LIGHT source bouncing exactly as MW intends (that is the look P2's lighting blend
        // interpolates against, and it must not move) and carry a SECOND direction that actually
        // sets, by mirroring the disc's z once the sun is down:
        //     sunVis = GetSunVis() / 255;   if (sunVis == 0) sunPos.z = -sunPos.z;
        //
        // ⚠⚠⚠ BUT `sunVis` IS NOT A NIGHT TEST. It is the sun disc's own MATERIAL ALPHA
        // (MWBridge::eSunVis walks shTriSunBase -> property -> material colours, +3 for the alpha
        // byte; mwbridge.h calls it "sun(glare) alpha value" and means it literally). MW fades that
        // alpha to zero whenever it stops drawing the disc — and OVERCAST, RAIN, THUNDER, ASH,
        // BLIGHT and BLIZZARD are all exactly that. So the test fires at NOON IN THE RAIN, the z
        // mirrors while the sun is high, and a physical sky parameterised by solar elevation goes to
        // NIGHT in daylight. Reported from play as "overcast/rainy weathers are also black".
        //
        // It stayed invisible in the DX9 path for twenty years because every DX9 consumer of the
        // corrected sunPos is itself gated on sunVis (distantland.cpp:966 `if (sunVis >= 0.001)`,
        // :1039 multiplies EV_sunvis in), so the frames where the correction is wrong are precisely
        // the frames nothing reads it. This is the first consumer that does not gate on sunVis, and
        // it is therefore the first thing that could ever see the fault.
        //
        // THE NIGHT TEST IS THE CLOCK, not anything weather touches:
        //     nightStart = sunsetHour + sunsetDuration     nightEnd = sunriseHour
        // which is the very window MW itself uses to pick which branch of the sun's fixed transit to
        // place the disc on, so the sign we impose and the position MW drew agree by construction.
        // Read through MGE::WorldControllerView::sunAboveHorizon(), which owns the arithmetic; see
        // the ⚠ block there for the offsets and the OpenMW cross-reference. An elevation threshold
        // still cannot substitute, for the original reason: the bounce makes "+5 degrees" mean
        // either dawn or dusk-plus-five with nothing to separate them.
        //
        // The RAW GetSunDir() is re-read here rather than DistantLand::sunPos, so that MGE's own
        // (wrong) correction is never in the chain — and DistantLand::sunPos is deliberately LEFT
        // ALONE, because MW's atmospheric-scattering fog adjustment reads its z unguarded
        // (distantland.cpp:873-885) and writes the result back into MW's scenegraph fog colour,
        // which this client then ships as fogColNear. Fixing it there would move the F11 DX9
        // baseline AND the host's fog in one step, on a frame that is supposed to be a control.
        //
        // ⚠ SHIPPED AS ELEVATION + AZIMUTH, NOT AS A VECTOR, because the wire has exactly two free
        // padding floats (sunDir.w and ambCol.w, neither read by any FSL) and a direction needs
        // three. Two ANGLES are exact and reconstruct without ambiguity, where two of three
        // components would leave the third's SIGN underdetermined — and the sign of z is precisely
        // the day/night bit this whole block exists to carry. The host rebuilds
        // (cos(az)*r, sin(az)*r, z), r = sqrt(1 - z*z).
        MWBridge* mwb = MWBridge::get();
        D3DXVECTOR4 sp = DistantLand::sunPos;   // fallback: weatherless cells, pre-load, no schedule
        bool sunUp = false;
        float schedHour = 0.0f, schedNightEnd = 0.0f, schedNightStart = 0.0f;
        const bool haveSched = MGE::WorldControllerView::sunAboveHorizon(
            sunUp, &schedHour, &schedNightEnd, &schedNightStart);
        float sunDiscRawZ = std::max(-1.0f, std::min(1.0f, sp.z));
        if (haveSched && mwb->IsLoaded() && mwb->CellHasWeather()) {
            D3DXVECTOR3 raw;
            mwb->GetSunDir(raw.x, raw.y, raw.z);
            D3DXVec3Normalize(&raw, &raw);
            sunDiscRawZ = std::max(-1.0f, std::min(1.0f, raw.z));
            // Make the SIGN agree with the clock, rather than forcing it — `raw.z = sunUp ? |z| :
            // -|z|` would erase a genuine below-horizon dip in the minutes the schedule still calls
            // day, which is exactly the region where a step would show.
            if (sunUp != (raw.z >= 0.0f)) { raw.z = -raw.z; }
            sp = D3DXVECTOR4(raw.x, raw.y, raw.z, 1.0f);
        }
        const float sunDiscZ  = std::max(-1.0f, std::min(1.0f, sp.z));
        const float sunDiscAz = std::atan2(sp.y, sp.x);
        {
            // Both suns and the window that separates day from night, on one line every 900 frames:
            // the 29-degree elevation split above is a property of MW and this is what keeps it a
            // MEASURED one. `vis` stays on the line as a WITNESS, not as an input — watching it fall
            // to 0 while `up=1` is what a rainstorm looks like from here, and it is the reason this
            // block no longer believes it.
            //
            // ⚠ WHAT THIS STILL HAS TO CONFIRM: that the CLOCK boundary lands on the disc's turning
            // point. MW's own `vis` test empirically did (0.32deg before the flip, 1.91deg after),
            // and that is why the transition was continuous; the clock is a different boundary and
            // only coincides if `sunsetHour + sunsetDuration` is where MW bottoms the arc out. If it
            // is early or late, `disc elev` steps by twice whatever it had left and the sky snaps —
            // so the flip line wants |elev| within a degree or two of 0 on both sides.
            // A once-per-900-frames line cannot photograph a transition that lasts one frame, so the
            // throttle FOLLOWS the question: dense inside a quarter game-hour of either boundary,
            // and edge-triggered on the sign change itself so the flip frame is in the log whatever
            // the counter is doing. Everywhere else it stays a background heartbeat.
            static unsigned s_sunSetLogN = 0;
            static int s_sunUpPrev = -1;
            const int upNow = sunUp ? 1 : 0;
            const bool flipped = (s_sunUpPrev >= 0 && upNow != s_sunUpPrev);
            s_sunUpPrev = upNow;
            // The dense window is measured in ELEVATION, not in game hours, for two reasons: it does
            // not assume the boundary is where the schedule says (which is half of what is being
            // checked), and it is independent of the TIMESCALE — this install runs at ~1, where a
            // quarter game-hour is a quarter of a REAL hour and an hour-based window would emit tens
            // of thousands of lines.
            const bool nearEdge = (std::abs(sunDiscRawZ) < 0.052f);   // |elevation| < 3 degrees
            const unsigned every = nearEdge ? 120u : 900u;
            if (flipped || (s_sunSetLogN++ % every) == 0) {
                const float elevLight = std::asin(std::max(-1.0f, std::min(1.0f, -sunVecEff.z))) * 57.29578f;
                const float elevDisc = std::asin(sunDiscZ) * 57.29578f;
                // `raw` is MW's disc BEFORE the set-correction and `split` is measured against it,
                // because the two-suns question is about the arcs MW itself runs — folding our own
                // sign flip into the difference would make the split jump 2x at every dusk and
                // report the correction back to us as if it were engine behaviour. `raw` reaching 0
                // at the FLIP line is also exactly the continuity check.
                const float elevRaw = std::asin(sunDiscRawZ) * 57.29578f;
                LOG::logline(">> [sun-set]%s hour=%.3f window=[%.2f..%.2f] up=%d sched=%d vis=%.3f"
                             " | LIGHT -sunVec=(%.3f %.3f %.3f) elev=%.2fdeg"
                             " | DISC sunPos=(%.3f %.3f %.3f) elev=%.2fdeg raw=%.2fdeg"
                             " (split=%.2fdeg) -> shipped z=%.4f az=%.2fdeg",
                             flipped ? " FLIP" : "",
                             schedHour, schedNightEnd, schedNightStart, upNow,
                             haveSched ? 1 : 0,
                             mwb->IsLoaded() ? (mwb->GetSunVis() / 255.0f) : 0.0f,
                             -sunVecEff.x, -sunVecEff.y, -sunVecEff.z, elevLight,
                             sp.x, sp.y, sp.z, elevDisc, elevRaw, elevRaw - elevLight,
                             sunDiscZ, sunDiscAz * 57.29578f);
            }
        }

        // Host-computed sky dome (C2): the current interpolated ZENITH sky colour MW already blended
        // this frame from the Weather_*_Sky_*_Color ini keys (getCurrentWeatherSkyCol; MW does the
        // time-of-day blend internally). The host colours the dome with a vertical gradient
        // fogColNear(horizon) -> skyZenith(zenith), so we ship ONLY this colour — the dome geometry
        // itself no longer re-uploads (see scenegraph_geometry_cache SK1). Null-guarded to black.
        // Guard on CellHasWeather like DistantLand::update (the weather-struct pointer is only valid
        // then); fall back to the horizon (nearFogCol) so a no-weather cell yields a flat dome. The
        // dome only draws in weather exteriors anyway, so skyZenith is otherwise unconsumed.
        const RGBVECTOR* skyColPtr = mwb->CellHasWeather() ? mwb->getCurrentWeatherSkyCol() : nullptr;
        const float skyZenithR = skyColPtr ? skyColPtr->r : DistantLand::nearFogCol.r;
        const float skyZenithG = skyColPtr ? skyColPtr->g : DistantLand::nearFogCol.g;
        const float skyZenithB = skyColPtr ? skyColPtr->b : DistantLand::nearFogCol.b;
        // Wind VECTOR (lighting[36..37]). Two consumers now, and that is why the whole vector ships
        // rather than the magnitude it used to: the host's flame-flicker rate wants |wind| only (the
        // flicker is isotropic), but G1 grass sways ALONG the wind, so it needs the direction. The
        // host derives the magnitude back off this — one wind on the wire, so the flicker and the
        // grass cannot end up describing different weather. MW's raw vector is very noisy, so it is
        // smoothed the same way DistantLand::update does (EWMA f=0.02).
        // Exterior + weather-cell gated CLIENT-side (IsExterior is authoritative here), so an
        // interior always ships (0,0) and the host needs no exterior gate of its own.
        //
        // ⚠ The EWMA state must NOT be reset when the gate closes: walking into an inn for ten
        // seconds and back out would otherwise restart the filter from zero, and the field would
        // spend the next few seconds accelerating from dead calm into whatever the weather is.
        // Freezing it (the `if` guards the update, not the state) means the wind is simply where it
        // was, which is also what MW's own weather does across a load door.
        static float s_smoothWind[2] = {};
        if (isExterior && mwb->CellHasWeather() && !mwb->IsMenu()) {
            const float* wind = mwb->GetWindVector();
            s_smoothWind[0] += 0.02f * (wind[0] - s_smoothWind[0]);
            s_smoothWind[1] += 0.02f * (wind[1] - s_smoothWind[1]);
        }
        // ⚠⚠ AND THE SHIPPED VALUE DROPS `!IsMenu()`, WHICH THE COMMENT ABOVE ALREADY ARGUED FOR
        // AND THE LINE BELOW IT THREW AWAY. Freezing the EWMA *state* is worth nothing if the value
        // on the wire is zeroed anyway: reported from play as *"grass ambient animation seems to
        // reset position when menu paused"*, which is exactly what a wind of (0,0) looks like — the
        // sway amplitude collapses and every blade springs back to its rest pose, mid-gust.
        //
        // The two halves of the old gate are DIFFERENT QUESTIONS and only look alike:
        //   isExterior && CellHasWeather — "is there any wind here at all". An interior genuinely
        //                                  has none, so (0,0) is the right answer and stays.
        //   !IsMenu()                    — "is the world running". The wind has not gone away
        //                                  because a menu is open; it has stopped CHANGING, which
        //                                  is what freezing the EWMA update above already says.
        // A guard whose fallback is the wrong answer reads exactly like a working guard
        // ([[feedback_guard_fallback_is_the_bug]]). The host holds up its end: the grass harmonics
        // run on MW's sim clock, so a frozen wind and a frozen clock hold the bent pose still.
        const bool  windLive = isExterior && mwb->CellHasWeather();
        const float windVecX = windLive ? s_smoothWind[0] : 0.0f;
        const float windVecY = windLive ? s_smoothWind[1] : 0.0f;
        // Glow in the Dahrk distant windows (lighting[35]): hours into the period where GitD shows a
        // window mesh's lit "on" child (>0 lit, <0 dark). The host adds a per-instance stagger and
        // uses the sign to pick the night or day variant of a distant window subset. Before a world
        // exists there is nothing to light and no distant land either, so fall back to a value that
        // is unambiguously "day" rather than to 0, which sits exactly on the switch boundary.
        float glowMargin = -24.0f;
        MGE::WorldControllerView::glowLitMargin(glowMargin);
        // Enchanted-item glow (lighting[31]): the bindless slot of the caustic frame MW's shared
        // enchant NiTextureEffect is showing RIGHT NOW. The engine cycles magicitem\caust00..31.dds
        // itself, so this is re-resolved every frame; the 32 frames cost 32 of ~870 residency slots
        // once and never churn after that. 0 = nothing enchanted on screen, which is also what the
        // shader reads as "no glow" — so a scene with no enchanted items pays nothing and a failed
        // texture load degrades to the current (glow-less) image rather than to garbage.
        // Warm EVERY frame of the caustic book the first time it appears (and again if MW ever
        // reallocates it — the generation says so). Resolving only the frame currently on screen
        // works, but first-sights all 32 one at a time as the animation plays, and a slot whose DDS
        // upload has not landed yet samples empty — the few-second flicker at load. 32 textures at
        // 32x32 DXT1 is ~21 KB of residency, paid once.
        // And keep the whole book warm WHILE a glow is on screen: stale-texture eviction
        // (evictStaleTextures) releases frames nothing has resolved for a while, and resolving only
        // the frame on screen would first-sight them one at a time again after an absence. 32
        // lookups a frame, only while something enchanted is visible.
        const char* const glowTex = MGE::GeometryCache::enchantGlowTexture();
        {
            const char* const* book = nullptr;
            uint32_t gen = 0;
            const int n = MGE::GeometryCache::enchantGlowBook(book, gen);
            static uint32_t s_warmedGen = 0;
            if (n > 0 && (gen != s_warmedGen || glowTex)) {
                const bool firstSight = gen != s_warmedGen;
                s_warmedGen = gen;
                for (int i = 0; i < n; ++i) resolveTextureSlot(book[i]);
                if (firstSight) {
                    LOG::logline(">> [enchant] warmed %d caustic frames into bindless residency", n);
                }
            }
        }
        const float enchantSlot = float(resolveTextureSlot(glowTex));
        // [7] = "MW's WeatherController tinted these lights underwater" (sunCol.w, a padding slot no
        // FSL reads). The host undoes MW's underwater blend on sun/ambient, and that inverse is only
        // defined where the forward blend was applied — which is a weather operation. A weatherless
        // interior takes sun/ambient straight from sgSunlight (see the live-light block above), so
        // MW never tinted them, and un-blending an untinted value lifts red 5x, or clamps all three
        // to zero in a dark room and freezes the in-scatter at black. Same weather predicate the
        // interior-ambient and skyZenith paths already gate on. Fog is NOT covered by this flag: MW
        // overrides fog underwater weather or not, so the host keeps un-blending that lane ungated.
        const float mwTintsUnderwater = mwb->CellHasWeather() ? 1.0f : 0.0f;
        // [38..39]: the reference pair as ONE LUMA each, because only its ratio to a fixed anchor is
        // ever used (forgerender.cpp, g_mwSunCode: "Latched as ONE luma each"). Rec.709 — these
        // three constants and the host's SceneCal::luma709 are one number in two processes, and a
        // disagreement between them moves the exposure setpoint.
        // ─── THE SURFACE BAND (user 2026-11-15: "at surface height fog comes closer", "underwater
        // ambient, it is applying above too") ───────────────────────────────────────────────────────
        // MW turns its underwater overrides on at eye < WaterLevel (its own state, WeatherController
        // +0x199); MGE's IsUnderwater, which the host renders by, waits until WaterLevel - 1. [uwband]
        // logged every crossing: MW under from eye-W ~ -0.05, MGE from ~ -1.0. In between, MW is
        // already shipping its underwater fog range (-14336..7168) and tinted sun/ambient while the host
        // draws the air side with them as-is. So inside that band the lighting MW overrode is held at
        // its last above-water values; once MGE is under too, the existing underwater handling runs.
        RGBVECTOR fogColShip   = DistantLand::nearFogCol;
        float     fogStartShip = DistantLand::fogNearStart;
        float     fogEndShip   = DistantLand::fogNearEnd;
        {
            struct AboveLight { RGBVECTOR sunEff, ambEff, sunRef, ambRef, fogCol; float fogS, fogE; bool valid; };
            static AboveLight s_above = {};
            static std::uint32_t s_aboveEpoch = ~0u;
            if (g_cellEpoch != s_aboveEpoch) { s_aboveEpoch = g_cellEpoch; s_above.valid = false; }
            const int  mwUnder  = mwb->mwUnderwaterState();
            const bool mgeUnder = mwb->IsUnderwater(DistantLand::eyePos.z);
            if (mwUnder == 0) {
                s_above = { sunColEff, ambColEff, sunColRef, ambColRef, DistantLand::nearFogCol,
                            DistantLand::fogNearStart, DistantLand::fogNearEnd, true };
            } else if (mwUnder == 1 && !mgeUnder && s_above.valid) {
                sunColEff = s_above.sunEff;  ambColEff = s_above.ambEff;
                sunColRef = s_above.sunRef;  ambColRef = s_above.ambRef;
                fogColShip = s_above.fogCol; fogStartShip = s_above.fogS; fogEndShip = s_above.fogE;
            }
            // FULLY UNDER in a weatherless interior: the host un-blends the fog lane,
            // (fog' - uwCol*w)/(1-w), and that divide magnifies MW's 8-bit fog quantisation 6.7x. With
            // a black cell fog, MW's (0.039 0.102 0.122) un-blended to (0, 0.013, 0): a PURE GREEN fog
            // the probe relight and the main view fogged toward, at the interior's max exposure (GI
            // capture 2026-11-15: probes 0 above water, (0, 1e-5, 0) under). Ship the fog the host's
            // un-blend maps EXACTLY back to the cell's own: the last above-water value, else the cell
            // record, re-blended with MW's own operands (the host's ini pair is the same numbers).
            float uwC[3], uwW = 0.0f;
            if (mgeUnder && !isExterior && !mwb->CellHasWeather() && mwb->mwUnderwaterBlend(uwC, uwW)
                && uwW > 0.0f && uwW < 1.0f) {
                RGBVECTOR base = s_above.fogCol;
                if (!s_above.valid) {
                    const BYTE* cf = mwb->getInteriorFog();
                    base = cf ? RGBVECTOR(cf[0] / 255.0f, cf[1] / 255.0f, cf[2] / 255.0f) : RGBVECTOR(0.0f, 0.0f, 0.0f);
                }
                fogColShip = RGBVECTOR(base.r * (1.0f - uwW) + uwC[0] * uwW,
                                       base.g * (1.0f - uwW) + uwC[1] * uwW,
                                       base.b * (1.0f - uwW) + uwC[2] * uwW);
            }
        }
        float sunCodeRef = 0.2126f * sunColRef.r + 0.7152f * sunColRef.g + 0.0722f * sunColRef.b;
        float ambCodeRef = 0.2126f * ambColRef.r + 0.7152f * ambColRef.g + 0.0722f * ambColRef.b;

        // ─── ...NORMALISED BY THIS WEATHER'S OWN DAY ROW ─────────────────────────────────────────
        //
        // *"overcast must be perfect exposure. Day reads dark otherwise."* — user, 2026-09-09, after
        // the look-multiplier fix above landed Overcast at 0.674x day and Cloudy at 0.990x.
        //
        // ⚠ MW AUTHORS A PER-WEATHER LEVEL **BECAUSE MW HAS NO EXPOSURE**. Its whole delivered image
        // is `texCode * (ambCode + sunCode * N.L)` in gamma space with no camera anywhere, so the
        // only way MW can say "it is duller under cloud" is to author the light dimmer. We have a
        // camera AND a physical sky that already delivers the dimming (Overcast measures
        // sunNormal=83 lx against Clear's 109,917) — so tracking MW's weather level on top of that
        // counts it TWICE, and the second count is the one the player sees as "day reads dark".
        //
        // ⚠ THE HOUR IS A DIFFERENT QUESTION AND IT KEEPS TRACKING MW. Dusk genuinely should read
        // dimmer, the eye does not fully adapt across it, and play signed that off explicitly
        // (*"still too bright sunset and sunrise"* -> fixed by exactly this tracking). Weather and
        // hour both come out of the same four authored colours — the weather picks WHICH ROW, the
        // hour picks WHERE IN IT — so they are separable, and this separates them: divide the
        // reference by the CURRENT WEATHER'S OWN DAY ROW and every weather's noon becomes the unit
        // while every dawn and dusk curve inside that weather is untouched.
        //
        // ⚠ SCALED TO THE CLEAR DAY ROW, NOT TO 1, so the host needs no change and CLEAR STAYS
        // BIT-IDENTICAL: for Clear the two ratios are 1.0000 exactly, the expression is the
        // identity, and `calMwDayRef()` on the far side still divides by the same anchor it always
        // has. These two constants ARE `kCalMwAmbDay` / `kCalMwSunDay` in forgerender.cpp — MW's
        // authored [Weather Clear] Ambient/Sun Day Color — and the two copies must agree or noon
        // stops landing on 1.00x. They are written here rather than derived so that the
        // cancellation is visible at both ends.
        //
        // ⚠ GATED ON A LIVE EXTERIOR WEATHER. Interiors have no weather row to normalise by and
        // must not be touched (their multipliers are 1.0 and their setpoint is a different rule
        // entirely); a failed read leaves the pair exactly as computed above.
        {
            constexpr float kMwAmbDayClear = 0.552182f;   // luma of 137,140,160
            constexpr float kMwSunDayClear = 0.986772f;   // luma of 255,252,238
            MWBridge* const mwbRef = MWBridge::get();
            MWBridge::WeatherState wsRef;
            if (isExterior && mwbRef->CellHasWeather() && mwbRef->getWeatherState(wsRef)) {
                const float aDay = 0.2126f * wsRef.ambDayCol.r + 0.7152f * wsRef.ambDayCol.g
                                 + 0.0722f * wsRef.ambDayCol.b;
                const float sDay = 0.2126f * wsRef.sunDayCol.r + 0.7152f * wsRef.sunDayCol.g
                                 + 0.0722f * wsRef.sunDayCol.b;
                // A floor, not a branch-per-channel: a weather whose authored day row is black
                // would otherwise divide the setpoint to infinity. Nothing in vanilla is near it.
                if (aDay > 1.0e-3f) { ambCodeRef *= kMwAmbDayClear / aDay; }
                if (sDay > 1.0e-3f) { sunCodeRef *= kMwSunDayClear / sDay; }
            }
        }

        // THE SHADING EYE in the payload's space. The payload is relative to bakeEye; under a mode-3
        // park fire the camera is restamped to eyeNow, so it sits at (eyeNow - bakeEye), not at the
        // origin. gFrameData.eyePos is every shader's view origin: parallax / PBR view direction,
        // terrain displacement's eye ray, morph and fade distances, fog distance, AO, specvis. Shipped
        // as 0 it put all of them one frame of camera motion behind the picture while moving (user
        // 2026-11-17: "the delay can be seen in other debug modes without reflections, like waterbed
        // is delayed"; a rock's surroundings smeared on the water while climbing, settled a frame
        // after stopping, FENCED cured it). 0 on the serial paths, where bakeEye == eyeNow.
        float shadeEye[3];
        {
            const double* eyeNow = kaEye();
            for (int i = 0; i < 3; ++i) { shadeEye[i] = static_cast<float>(eyeNow[i] - bakeEye[i]); }
        }
        const float lighting[40] = {
            // [3] = the SUN DISC's elevation sine, MGE's bounce-corrected DistantLand::sunPos.z —
            // a sun that actually SETS, unlike sunVec.xyz beside it, which keeps bouncing because
            // that is the lighting MW intends. Its azimuth rides [11]. Both are padding slots no FSL
            // reads; the host consumes them CPU-side when cooking the physical sky. See above.
            sunVecEff.x,               sunVecEff.y,               sunVecEff.z,               sunDiscZ,
            sunColEff.r,               sunColEff.g,               sunColEff.b,               mwTintsUnderwater,
            // [11] = the sun DISC's azimuth (radians, atan2(y,x)); pairs with [3] to reconstruct the
            // whole direction exactly. Two ANGLES rather than two COMPONENTS because the sign of z
            // is the day/night bit and components would leave it underdetermined.
            ambColEff.r,               ambColEff.g,               ambColEff.b,               sunDiscAz,
            fogColShip.r,              fogColShip.g,              fogColShip.b,              0.0f,
            // [18] RETIRED (was the smoothed wind MAGNITUDE — G1 moved the wind to [36..37] as a
            // vector and the host derives |wind| from it); [19] = cell epoch. Both land in
            // fogParams.zw, which no shader reads — the host consumes them CPU-side (epoch change →
            // evict all shadow slots + caster records).
            fogStartShip,              fogEndShip,                0.0f,                      float(g_cellEpoch),
            // CAMERA-RELATIVE: WorldPos reaches the shader relative to bakeEye, so the eye is
            // (eyeNow - bakeEye): the origin on the serial paths, one frame of motion off it on a
            // park fire (see shadeEye above).
            shadeEye[0],               shadeEye[1],               shadeEye[2],               0.0f,
            // Phase 1a/1b: the absolute camera eye the payload is RELATIVE to (host shifts
            // resident DL by -this eye — it must match the payload's relative space, so on a
            // mode-3 park fire this is the BUILD-time eye, not the current one; serial paths
            // pass bakeEye == eyePos) + isExterior gate (1 = feed host-owned DL).
            (float)bakeEye[0],         (float)bakeEye[1],         (float)bakeEye[2],         isExterior ? 1.0f : 0.0f,
            // C2 skyZenith (float4 28..31): zenith sky colour for the host dome gradient. Host reads
            // it into FrameData.skyZenith; only sky.frag (dome branch) consumes it.
            // [31] = skyZenith.w, which the dome never used: the enchanted-item glow's caustic
            // bindless slot. It rides HERE because the host already copies floats 28..31 straight
            // into FrameData.skyZenith AND carries that block into the reflection and first-person
            // frame cbuffers — so an enchanted sword glows in its own reflection and in the player's
            // hands off one write, with no wire growth and no new cbuffer field.
            skyZenithR,                skyZenithG,                skyZenithB,                enchantSlot,
            // [32] MW SIMULATION time (seconds this session, frozen in menus) — drives the UV scroll
            // of UV-animated distant statics (ghostfence) in statics.vert. This is the SAME clock MGE's
            // DX9 path feeds its `time` uniform (distantland.cpp:987), so the Forge and MGE fences
            // scroll in step under an F11 A/B. NOT a host wall clock: that keeps running in menus and,
            // being steady_clock-since-BOOT, quantizes to 0.02-0.13s steps once cast to float32 (the
            // bug that made the host's water normals judder — see forgerender.cpp:9150).
            // [33]/[34] Part A upload cost: THIS frame's total host-geom reship KB + part count,
            // surfaced on the host perf panel. Filled from g_upFrame just below (the array is const,
            // so a non-const alias writes the two slots after the aggregate is computed).
            // [35] GitD night signal -> FrameData.timeParams.z (statics.vert day/night window clip).
            kaShipClock(),             0.0f,                      0.0f,               glowMargin,
            // [36..37] G1: MW's WIND VECTOR, EWMA-smoothed above. Drives the host grass lane's four
            // wind harmonics (gShadowParams.grassParams.xy) AND — via the magnitude the host derives
            // from it — the flame-flicker rate that [18] used to carry. One wind, one wire.
            // [38..39] THE EXPOSURE REFERENCE'S OWN LIGHT: sun and ambient as MW authored them,
            // WITHOUT MGE's per-weather look multipliers. Two lanes rather than a divisor because
            // SunMult is 0.00 in eight weathers here — see sunColRef at the top of this function.
            windVecX,                  windVecY,                  sunCodeRef,                ambCodeRef,
        };

        // Part A: aggregate this frame's per-category upload cost, publish the total to the host
        // (lighting[33]=KB, [34]=parts), fold the window sum for the [uploads] heartbeat, then zero
        // the frame accumulator for the next walk.
        {
            float* lightingW = const_cast<float*>(lighting);
            std::uint64_t frameBytes = 0; std::uint32_t frameParts = 0;
            for (int c = 0; c < RenderProcess::kUpCount; ++c) {
                frameBytes += g_upFrame.bytes[c]; frameParts += g_upFrame.parts[c];
                g_upHb.bytes[c] += g_upFrame.bytes[c]; g_upHb.parts[c] += g_upFrame.parts[c];
            }
            lightingW[33] = float(frameBytes) * (1.0f / 1024.0f);   // KB this frame
            lightingW[34] = float(frameParts);
            g_upFrame = UploadAccum{};
        }

        // Dev overlay input (Stage 2): poll the mouse in MW client-space pixels (1:1 with the host
        // render target) + L/R/M buttons, and forward with the F9 visibility flag. Only meaningful
        // when the panel is up; otherwise uiVisible=0 leaves the host overlay hidden/inert.
        IPC::DevInput devInput;
        devInput.uiVisible = g_devUiVisible ? 1u : 0u;
        // F8 one-shot host compute-shader hot-reload: the edge poll happens at composite
        // finish (see there); consume the latched request into THIS frame's DevInput.
        if (g_reloadShadersPending) {
            devInput.reloadShaders = 1u;
            g_reloadShadersPending = false;
        }
        if (g_distLightsTogglePending) {
            devInput.distLightsToggle = 1u;
            g_distLightsTogglePending = false;
        }
        // Numpad 0: one-shot host-bracketed RenderDoc capture. Latched at the edge and consumed
        // here so the arm reaches the host BEFORE the renderScene it is meant to capture.
        if (g_gpuCapturePending) {
            devInput.gpuCapture = g_gpuCapturePending;
            g_gpuCapturePending = 0;
        }
        // Numpad 1: one-shot linear scene-target dump (EXR + TGA). Same latch-then-consume as above.
        if (g_hdrDumpPending) {
            devInput.dumpHdr = 1u;
            g_hdrDumpPending = false;
        }
        // Frame-ahead observability → host Stats panel: last frame's collect wait and
        // mwstart (1-frame skew, panel only) + this frame's dt and the live toggle.
        devInput.frameAhead     = g_frameAheadLive ? 1u : 0u;
        devInput.clientWaitMs   = (float)g_lastWaitMsStat;
        devInput.clientDtMs     = (float)dtPresent;
        devInput.clientMwStartMs = (float)g_lastMwStartStat;
        // MW's window, fetched ONCE whatever the panel state: the [focus] / [watchdog] / [lowfps]
        // probes need it too, and it used to be read only while the dev UI was open (hz=0 otherwise).
        if (!g_devHwnd) {
            D3DDEVICE_CREATION_PARAMETERS cp = {};
            if (SUCCEEDED(device->GetCreationParameters(&cp))) {
                g_devHwnd = cp.hFocusWindow;
            }
        }
        if (g_devUiVisible) {
            POINT p;
            if (GetCursorPos(&p) && g_devHwnd && ScreenToClient(g_devHwnd, &p)) {
                devInput.x = p.x;
                devInput.y = p.y;
            }
            if (GetAsyncKeyState(VK_LBUTTON) & 0x8000) devInput.buttons |= 0x1u;
            if (GetAsyncKeyState(VK_RBUTTON) & 0x8000) devInput.buttons |= 0x2u;
            if (GetAsyncKeyState(VK_MBUTTON) & 0x8000) devInput.buttons |= 0x4u;
            // PANEL TYPING (user 2026-11-08): the host has no keyboard. Keys that went DOWN since the last frame, while MW's
            // window has focus: letters (lower case), digits, space, '-', '.', '_' (shift + '-'), and backspace / delete.
            static bool s_keyDown[256] = {};
            // Focus = ANY window of this process in front (MW's focus HWND need not be the foreground one).
            DWORD fgPid = 0;
            GetWindowThreadProcessId(GetForegroundWindow(), &fgPid);
            const bool focused = fgPid == GetCurrentProcessId();
            // Two sources: the OS key state, and what MW itself read through MGE's DirectInput proxy. MW holds the keyboard in
            // DirectInput (user 2026-11-08: "I can't work multimedia keys either"), where the OS state may not move.
            auto dikOf = [](int vk) -> unsigned {
                static const unsigned char kLetter[26] = { 0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32,
                                                           0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C };
                if (vk >= 'A' && vk <= 'Z') { return kLetter[vk - 'A']; }
                if (vk >= '1' && vk <= '9') { return 0x02u + (unsigned)(vk - '1'); }
                switch (vk) {
                case '0': return 0x0B; case VK_SPACE: return 0x39; case VK_OEM_MINUS: return 0x0C; case VK_OEM_PERIOD: return 0x34;
                case VK_BACK: return 0x0E; case VK_DELETE: return 0xD3; default: return 0u;
                }
            };
            const bool shift = (GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0 || MGEDInputKeyDown(0x2A) || MGEDInputKeyDown(0x36);
            auto edge = [&](int vk) {
                const unsigned dik = dikOf(vk);
                const bool d = focused && ((GetAsyncKeyState(vk) & 0x8000) != 0 || (dik && MGEDInputKeyDown(dik)));
                const bool e = d && !s_keyDown[vk];
                s_keyDown[vk] = d;
                return e;
            };
            auto put = [&](char ch) { if (devInput.textLen < sizeof(devInput.text)) { devInput.text[devInput.textLen++] = ch; } };
            for (int vk = 'A'; vk <= 'Z'; ++vk) { if (edge(vk)) { put((char)(vk - 'A' + 'a')); } }
            for (int vk = '0'; vk <= '9'; ++vk) { if (edge(vk)) { put((char)vk); } }
            if (edge(VK_SPACE)) { put(' '); }
            if (edge(VK_OEM_MINUS)) { put(shift ? '_' : '-'); }
            if (edge(VK_OEM_PERIOD)) { put('.'); }
            if (edge(VK_BACK)) { devInput.keys |= 1u; }
            if (edge(VK_DELETE)) { devInput.keys |= 2u; }
            static unsigned s_typedLog = 0;
            if ((devInput.textLen || devInput.keys) && s_typedLog < 8u) {
                ++s_typedLog;
                LOG::logline("-- [devui] panel typing: sent %u char(s) '%.*s' keys %u", devInput.textLen, (int)devInput.textLen, devInput.text, devInput.keys);
            }
        }

        // WT1 Forge water: per-frame surface params (no geometry — the host generates the
        // geo-clipmap mesh). waterOn gates the host water pass. depthBaseColor mirrors XE Mod
        // Water.fx:24 using available DistantLand colours as the skyCol/fogColFar proxies; windFactor
        // is a calm constant (windVec isn't exposed to MGE — tune later). camFwd = mwView's 3rd column
        // (world-space view forward) for the slant→perpendicular shoreline depth correction.
        // ⚠ MUST match bridge.h's waterParams[] exactly — client.cpp memcpy's sizeof(destination).
        float waterParams[14] = {};
        // CellHasWater: waterless interiors (most of them) must not draw the host water —
        // MGE's own water path always gated on this and the Forge crossing lost it, so the
        // host drew the geo-clipmap at a stale WaterLevel() in dry cells. Per-frame cell
        // state gates only THIS wire flag (host skips water + its reflection pass);
        // forgeOwnsFrame() stays the mode gate (forgeOwnsDepth / fold / WT3 suppression
        // must not flip per cell). Exteriors always have water (CellHasWater true there).
        const std::uint32_t waterOn =
            (forgeOwnsFrame() && MWBridge::get()->CellHasWater()) ? 1u : 0u;
        if (waterOn) {
            MWBridge* mw = MWBridge::get();
            const float sunlightFactor = 1.0f - (1.0f - DistantLand::sunVis) * (1.0f - DistantLand::sunVis);
            const RGBVECTOR sunAdj = sunlightFactor * DistantLand::sunCol;
            const RGBVECTOR skyC = DistantLand::horizonCol;     // skyCol proxy
            const RGBVECTOR fogF = DistantLand::nearFogCol;     // fogColFar proxy
            waterParams[0]  = mw->WaterLevel();
            waterParams[1]  = 0.013f;                            // windFactor (calm; tune later)
            waterParams[2]  = 24.0f;                             // shoreDepthBias (XE Mod Water.fx:27)
            waterParams[3]  = sunAdj.r * 0.03f + (2.0f * skyC.r + fogF.r) * 0.075f;
            waterParams[4]  = sunAdj.g * 0.04f + (2.0f * skyC.g + fogF.g) * 0.080f;
            waterParams[5]  = sunAdj.b * 0.05f + (2.0f * skyC.b + fogF.b) * 0.085f;
            waterParams[6]  = DistantLand::nearViewRange;
            waterParams[7]  = mw->IsUnderwater(DistantLand::eyePos.z) ? 1.0f : 0.0f;
            waterParams[8]  = DistantLand::mwView._13;
            waterParams[9]  = DistantLand::mwView._23;
            waterParams[10] = DistantLand::mwView._33;
            // [11] MW's GameHour — the host's unified water fog picks its extinction density from
            // MW's own [Water] Underwater*Fog time-of-day values, and the host has no clock that
            // can stand in for this one: FrameData.timeParams.x is sim time wrapped to [0, 12.5)
            // for a UV scroll and .z is the Glow-in-the-Dahrk margin. This lane was the water
            // block's reserved slot, so it costs no wire growth — and it belongs here rather than
            // on a lighting lane because the block is already gated on the cell having water,
            // which is exactly when a water-fog density matters.
            waterParams[11] = mw->getGameHour();
            // [12]/[13] R1 impulse ripples: MW's own live precipitation counters. The engine ramps
            // these across a weather TRANSITION, which is the whole reason to read them rather than
            // the weather TYPE — a type is a step and rain arriving as a step looks like a bug.
            // Sent RAW; the host maps count -> density, because the reference count can only be
            // found by watching a real storm with the dev panel open.
            // Zeroed in interiors: the counters are exterior-only state and a stale one would rain
            // indoors, which is exactly the class of bug [[project_forge_interior_stale_terrain]]
            // was — an ungated lane still reporting the last exterior frame.
            MWBridge::WeatherState ws;
            if (mw->IsExterior() && mw->getWeatherState(ws)) {
                waterParams[12] = (float)ws.rainParticles;
                waterParams[13] = (float)ws.snowParticles;
            }
        }

        // R2: actor ripples straight out of MW's pool. The engine already switches a decal on for
        // every actor moving in water — player, NPC, creature — so this needs no actor detection;
        // it is a read of a list MW maintains anyway. ~1-2us for the whole 75-slot walk.
        //
        // Nearest-to-eye selection rather than a distance CUTOFF: a hard radius makes a wake pop
        // out of existence at the boundary, while taking the closest N degrades by dropping the
        // ripple that was already the smallest on screen. Insertion into a sorted array — N is 32
        // and the input is 75, so the obvious O(n*N) is cheaper than setting up anything cleverer.
        std::uint32_t rippleCount = 0;
        float ripplePack[IPC::kMaxActorRipples * 4] = {};
        {
            MWBridge::RippleState rs;
            MWBridge::RippleSource rsrc[128];
            if (MWBridge::get()->getRippleState(rs, rsrc, 128) && rs.count > 0) {
                float bestD2[IPC::kMaxActorRipples];
                int   bestIx[IPC::kMaxActorRipples];
                for (int i = 0; i < rs.count; ++i) {
                    const float dx = rsrc[i].x - DistantLand::eyePos.x;
                    const float dy = rsrc[i].y - DistantLand::eyePos.y;
                    const float d2 = dx * dx + dy * dy;
                    if (rippleCount == IPC::kMaxActorRipples && d2 >= bestD2[rippleCount - 1]) {
                        continue;
                    }
                    std::uint32_t at = rippleCount;
                    if (at == IPC::kMaxActorRipples) { at = rippleCount - 1; }
                    else { ++rippleCount; }
                    while (at > 0 && bestD2[at - 1] > d2) {
                        bestD2[at] = bestD2[at - 1];
                        bestIx[at] = bestIx[at - 1];
                        --at;
                    }
                    bestD2[at] = d2;
                    bestIx[at] = i;
                }
                // BIRTH DETECTION, riding the `w` lane that used to carry MW's decal scale.
                //
                // The wave sim needs an IMPULSE — a displacement applied once, at the instant a
                // ripple appears. Feeding it every live ripple every frame would drive the surface
                // continuously instead, and the field would saturate into a permanent mound
                // following the actor rather than waves leaving it behind.
                //
                // Detected here and not host-side because identity is a POOL SLOT and only this
                // side has it: the host receives the list already reordered by distance every
                // frame, so it cannot tell "slot 7 was recycled into a new ripple" from "the list
                // shifted". A birth is a slot going inactive->active, or its age running BACKWARDS
                // (MW recycles a live slot straight into a new ripple, which reads as the same
                // ripple getting younger). Same test the [ripl+] probe uses; 0.02 of normalised age
                // is well under one frame of a 3 s life, so it cannot fire on ordinary ageing.
                //
                // scale is not lost by this: it is lerp(0.15, 6.5, age), verified live, so age
                // already carries it.
                constexpr int kRipSlots = 256;
                static float s_age[kRipSlots] = {};
                static bool  s_act[kRipSlots] = {};
                static bool  s_seen[kRipSlots];
                for (int i = 0; i < kRipSlots; ++i) { s_seen[i] = false; }
                for (std::uint32_t k = 0; k < rippleCount; ++k) {
                    const MWBridge::RippleSource& s = rsrc[bestIx[k]];
                    bool born = true;
                    if (s.slot >= 0 && s.slot < kRipSlots) {
                        s_seen[s.slot] = true;
                        born = !s_act[s.slot] || (s.age + 0.02f < s_age[s.slot]);
                        s_act[s.slot] = true;
                        s_age[s.slot] = s.age;
                    }
                    ripplePack[k * 4 + 0] = s.x;
                    ripplePack[k * 4 + 1] = s.y;
                    ripplePack[k * 4 + 2] = s.age;
                    ripplePack[k * 4 + 3] = born ? 1.0f : 0.0f;
                }
                // ⚠ Only slots we actually SHIPPED were refreshed above, and the nearest-N cut
                // drops the far ones — so clear liveness for everything in the POOL that is gone,
                // not just for what made the wire. Otherwise a ripple that fell out of the nearest
                // set and came back would not register as a birth, and one that genuinely died in
                // a slot we stopped shipping would keep its stale age forever.
                for (int i = 0; i < rs.count; ++i) {
                    if (rsrc[i].slot >= 0 && rsrc[i].slot < kRipSlots) { s_seen[rsrc[i].slot] = true; }
                }
                for (int i = 0; i < kRipSlots; ++i) { if (!s_seen[i]) { s_act[i] = false; } }
            }
        }

        // G7 GRASS PLASTICITY: the player's crush disc. The host builds a world-locked clearance
        // field that every skinned bone presses into — a corpse flattens its own silhouette, an NPC
        // presses at the ankles — but the PLAYER has to ride the wire, because IN FIRST PERSON MW
        // submits no skinned draws for the body at all. That is exactly the view where a missing
        // footprint is most obvious, and it is the one case the host's own harvest cannot see.
        //
        // MW's reference point is the actor's FEET, which is the surface we want: the field stores
        // "how low is the lowest occupant surface", and for a walking player that is the ground it
        // is standing on. Radius 0 (the default) means "no disc" — interiors and menus, where there
        // is no grass to press. Harmless double cover in third person: the field is built by `min`,
        // so a second disc over the same ground changes nothing.
        // ⚠ THE CLIENT SAYS WHERE, THE HOST SAYS HOW WIDE. The disc radius is a look and it is
        // already a host knob beside every other crush dial; a second copy here would be the same
        // tuning number on both sides of an IPC boundary.
        if (g_client) {
            // ⚠ SAME SPLIT, SAME REASON, AND IT IS THE SAME BUG ONE SYSTEM OVER. The old gate read
            // `isExterior && !IsMenu()` and the comment above justified it as "interiors and menus,
            // where there is no grass to press" — but a menu is not an interior. The player is
            // still standing on the same grass; they have merely stopped moving. Dropping the disc
            // let the blades under their feet spring upright the moment a menu opened, and the
            // crush field's healing is frozen now, so nothing put them back down.
            const bool crushHere = isExterior;
            g_client->setPlayerCrush(crushHere ? mwb->PlayerPositionX() : 0.0f,
                                     crushHere ? mwb->PlayerPositionY() : 0.0f,
                                     crushHere ? mwb->PlayerPositionZ() : 0.0f,
                                     crushHere);
        }

        // S1 ATMOSPHERE — MW'S WEATHER REACHES THE HOST (tasks/forge-atmosphere.md).
        //
        // ⚠ THIS IS THE MISSING WIRE, not a new feature. MGE has read the weather controller for
        // years and thrown all of it away but two particle counts (see the waterParams block
        // above); the physical sky therefore generates a CLEAR sky from a fixed turbidity slider no
        // matter what the game thinks the weather is, which is the single defect behind "overcast
        // sky is gray from the clouds texture, horizon has hosek's bluer sky". Nothing here changes
        // a pixel — the host reports the row and does not yet render from it.
        //
        // ⚠ THE AUTHORED SCALARS ARE INTERPOLATED HERE, ON PURPOSE. MW blends its weather COLOURS
        // across a transition but reads cloud cover, fog depth and wind off `currentWeather` alone,
        // so those three step at the instant of the swap. The lerp needs BOTH Weather objects and
        // only this side has them (the wire carries one row), so it happens here. The weather INDEX
        // pair rides untouched — the host's per-weather physics table is lerped by the same
        // `transition` on the far side, which is what makes a weather change a continuous walk
        // through parameter space rather than a cross-fade between two pictures.
        //
        // Gated on a real exterior weather cell and not on a menu: `valid = 0` is the interior
        // answer and zeroes the row, the same idiom the sun, the sky-AO and the sky ambient lanes
        // already use, so the host needs no exterior gate of its own and a stale exterior row can
        // never rain indoors.
        if (g_client) {
            IPC::WeatherWire ww = {};
            MWBridge::WeatherState ws;
            if (isExterior && mwb->CellHasWeather() && mwb->getWeatherState(ws)) {
                const float t = std::max(0.0f, std::min(1.0f, ws.transition));
                const auto mix = [t](float a, float b) { return a + t * (b - a); };
                ww.valid            = 1;
                ww.cur              = ws.curWeather;
                ww.next             = ws.nextWeather;
                ww.transition       = t;
                ww.cloudsMaxPercent = mix(ws.cloudsMaxPercent, ws.nextCloudsMaxPercent);
                ww.cloudsSpeed      = mix(ws.cloudsSpeed,      ws.nextCloudsSpeed);
                ww.windSpeed        = mix(ws.windSpeed,        ws.nextWindSpeed);
                ww.landFogDay       = mix(ws.landFogDay,       ws.nextLandFogDay);
                ww.landFogNight     = mix(ws.landFogNight,     ws.nextLandFogNight);
                ww.thunderFlash     = ws.thunderFlash;
                ww.sunglareVis      = ws.sunglareVis;
                ww.sunOccluded      = ws.sunOccluded ? 1 : 0;
                // ⚠ REFERENCES, NEVER DRIVERS — see bridge.h. MW's authored display codes, already
                // blended for the hour and the transition, ride so the host can REPORT how far the
                // generated atmosphere has drifted from MW's intent. A shader reading these is the
                // bug [[project_forge_sky_is_a_display_code]] describes.
                ww.skyColRef[0] = ws.skyCol.r; ww.skyColRef[1] = ws.skyCol.g; ww.skyColRef[2] = ws.skyCol.b;
                ww.fogColRef[0] = ws.fogCol.r; ww.fogColRef[1] = ws.fogCol.g; ww.fogColRef[2] = ws.fogCol.b;
                // MOONLIGHT P1: both moons as MW drew them (see weatherwire.h).
                for (int i = 0; i < 2; ++i) {
                    float* lane = (i == 0) ? ww.secunda : ww.masser;
                    MGE::GeometryCache::MoonState ms;
                    const bool ok = MGE::GeometryCache::readMoon(mwb->moonObject(i), ms);
                    lane[0] = ms.dir[0]; lane[1] = ms.dir[1]; lane[2] = ms.dir[2];
                    lane[3] = (ok && ms.shown) ? (float)ms.phase : -1.0f;
                    if (ms.red) { ww.moonFlags |= (1 << i); }
                }
            } else {
                ww.cur = ww.next = -1;
            }
            g_client->setWeather(ww);
        }
        g_client->setDevGpuBurn(::g_testHostBurn);   // TEST ONLY: MGE_STALL_TEST's host GPU burn; 0 outside it
        g_client->setNextKeepFrame(!(g_seamProbe & 4u) ? 0u
                                   : g_keepUiWant ? 2u : g_keepFrameWant.load(std::memory_order_relaxed) ? 1u : 0u);   // P3.1

        // Statics near/far handover (snapNearCells): the park's BUILD-time snapshot when this is a
        // parked fire, otherwise a fresh one — built and fired in the same frame, the two agree.
        const NearCellsSnap nc = parkFired ? g_park.nearCells : snapNearCells();
        g_client->setNextNearCells(nc.x, nc.y, nc.mask, nc.reach, nc.refsVersion, nc.fwd);
        g_client->setNextPgiEmitters(pgiEmitId, pgiEmitN, pgiEmitN ? (std::uint32_t)g_pgiEmitScratch.size() : 0u,
                                     pgiEmitMMId, pgiEmitMMN,
                                     pgiEmitMMN ? (std::uint32_t)g_pgiEmitMMScratch.size() : 0u);

        // Async kickoff: copy the frame params into shared memory and start the host, then
        // RETURN — the host renders while MW's frame-N work continues. All the pointer args
        // (viewProj/lighting/devInput/waterParams) are memcpy'd into the IPC block before
        // renderSceneKickoff returns, so these stack locals can die here.
        {
            markWorkerPhase(WK_KICKOFF);
            MGE_ZoneScopedN("Forge renderSceneKickoff");
            shipUiList();
            {
                MGE_ZoneScopedN("kick:copyReuseWait");
                waitCopyForSlotReuse();   // F-2's RT copy must have EXECUTED before F may redraw it
            }
            {
                MGE_ZoneScopedN("kick:rpc");
                g_client->setNextFogMaps(g_fogMapCount, g_fogMapTable);   // NIF fog maps of THIS payload
                ok = g_client->renderSceneKickoff(frame, (const float*)&viewProj, lighting,
                         haveDraw ? g_drawVec->id() : IPC::InvalidVector,
                         haveDraw ? drawCount : 0,
                         haveDraw ? (std::uint32_t)g_drawScratch.size() : 0,
                         skinnedId, skinnedCount, skinnedBytes,
                         multiMapId, (multiMapId != IPC::InvalidVector) ? multiMapCount : 0, multiMapBytes,
                         lightId, (lightId != IPC::InvalidVector) ? lightCount : 0, lightBytes,
                         skyId, (skyId != IPC::InvalidVector) ? skyCount : 0, skyBytes,
                         alphaId, (alphaId != IPC::InvalidVector) ? alphaCount : 0, alphaBytes,
                         capturedId, capVertBytes, capIdxBytes,
                         (std::uint32_t)g_debugMode, &devInput, waterParams, waterOn,
                         fpHave ? &fpFrame : nullptr,
                         ripplePack, rippleCount);
            }
        }
        if (!ok) {
            return;     // rpcPending stays false → Finish no-ops
        }

        if (parkFired) { kaNoteFire((const float*)&viewProj, shadeEye, skyId != IPC::InvalidVector ? skyCount : 0); }

        // Hand everything the finish half needs across the overlap window.
        // Host-inflight lane start (paired 0.0 in finishAndCopy): from here until the
        // collect/finish drains the completion, the host owns the frame.
        MGE_TracyPlot("Forge host inflight", 1.0);
        // ...and the GPU half of it. Tier 1 took the host GPU OUT of the inflight box (the host
        // replies before its fence signals), so the box width answers "how long was the RPC" and
        // this step answers "how long was the GPU still drawing" — dropped to 0.0 the moment
        // copyHostRtToDst's semaphore wait clears. Read the two together: where this step extends
        // past the box is exactly the GPU time the client cannot overlap with.
        MGE_TracyPlot("Forge host GPU inflight", 1.0);
        // Open the host-frame fiber zone (box on the "Forge Host Frame (inflight)" lane) — spans until the
        // finish drains the completion. Begins here on whichever thread issued the kickoff (the
        // produce worker in OVERLAP/FENCED mode, else the main thread).
        MGE_TracyHostFrameBegin(g_hostZoneCtx);
        g_hostZoneOpen = true;
        g_kick.rpcPending    = true;
        g_kick.parkFired     = parkFired;   // mode 3: collect closes this window keyed on state
        g_kick.early         = DistantLand::earlyForgeKickoff || parkFired;  // BeginScene(0)/frame-start site vs late (EndScene)
        // Frame-ahead pipelining: defer the finish to the NEXT frame's BeginScene(0)
        // collect — but ONLY on early-kickoff frames. The earlyForgeKickoff latch is
        // exactly the "whole MW frame is IPC-free on both channels" predicate (statics
        // cull gated off, grass hoisted, reflection/shadow RPCs suppressed under
        // forgeOwnsFrame), so widening the window from scene 0 to the whole frame is
        // safe precisely there. Late frames (F11-off / seam down) keep the same-frame finish.
        // Since S2 retired the warm-up latch there is no longer a guaranteed serial frame ahead
        // of the first deferred blit, so g_mainTex may still be unprimed then — onFrameAheadBlit
        // self-gates on g_mainTexValid, costing at most one unblitted frame at startup.
        g_kick.deferFinish   = (g_frameAheadLive && DistantLand::earlyForgeKickoff) || parkFired;
        g_kick.frame         = frame;
        g_kick.drawCount     = drawCount;
        g_kick.skinnedCount  = skinnedCount;
        g_kick.multiMapCount = multiMapCount;
        g_kick.lightCount    = lightCount;
        g_kick.skyCount      = skyCount;
        g_kick.alphaCount    = alphaCount;
        g_kick.capturedCount = g_capturedEmitted;
        g_kick.geomParts     = geomParts;
        g_kick.texCount      = texCount;
        g_kick.geomBytes     = geomBytes;
        g_kick.texBytes      = texBytes;
        g_kick.dtPresent     = dtPresent;
        g_kick.tStart        = tStart;
        g_kick.tGeomFlush    = tGeomFlush;
        g_kick.tBuild        = tBuild;
        g_kick.tTexFlush     = tTexFlush;
        g_kick.tAssign       = tAssign;
        g_kick.tKick         = nowMs();
        g_kick.bEnsure       = g_lastBuildEnsureLiveMs;   // Phase 0 build-split (skew-free w/ tBuild)
        g_kick.bEmit         = g_lastBuildEmitMs;
        g_kick.bTail         = g_lastBuildTailMs;
        g_kick.bTailEnsure   = g_lastBuildTailEnsureMs;
        g_kick.bTailScan     = g_lastBuildTailScanMs;
        g_kick.bTailAlpha    = g_lastBuildTailAlphaMs;
        g_kick.bKeys         = g_lastBuildKeys;
        g_kick.bCaptures     = g_lastBuildCaptures;
    }

    // Mode 3 worker body: build frame N's payload into the client-private scratch and PARK it —
    // no gate, no flush, no assign, no RPC, and NEVER a g_kick touch (g_kick belongs to the
    // main thread's in-flight fire in this mode). The main thread fires the park at the START
    // of frame N+1 (fireParked) with a restamped camera. g_frame is NOT minted here — the fire
    // mints it; the build's LRU/light-track uses of g_frame tolerate the ±1. The worker never
    // enters WK_GATE/WK_GEOM/... in this mode, so no watchdog variant is needed.
    void buildOnlyBody(IDirect3DDevice9* device) {
        g_park.valid = false;   // stale park never survives a new build attempt
        if (!device || !g_initOk || !g_enabled) {
            return;             // park stays invalid; the fire drops cleanly
        }
        MGE_ZoneScopedN("Forge produce build-only (park)");
        const double t0 = nowMs();
        std::uint32_t drawCount, skinnedCount, multiMapCount, lightCount, skyCount, alphaCount;
        IPC::FPFrame fpFrame;
        std::uint32_t fpDraws = 0, fpSkinnedDraws = 0, fpAlphaDraws = 0, fpMMDraws = 0;
        bool fpHave = false;
        {
            MGE_ZoneScopedN("Forge build draw lists");
            markWorkerPhase(WK_BUILD_DRAW);   // ensureLive reads g_cache + LIVE scene graph
            buildGeometryDrawLists(drawCount, skinnedCount, multiMapCount, alphaCount);
            markWorkerPhase(WK_BUILD_LIGHT);
            lightCount = buildLightList();
            markWorkerPhase(WK_BUILD_SKY);
            skyCount = buildSkyDrawList();
            markWorkerPhase(WK_BUILD_FP);
            fpHave = buildFPFrame(fpFrame, fpDraws, fpSkinnedDraws, fpAlphaDraws, fpMMDraws);
            buildPgiEmitters();        // probe-GI near emitters (captures only), beside the FP lists
            g_park.bake3rd         = MWBridge::get()->is3rdPerson();
            g_park.bakeEye[0]      = MGE::ExactPos::eye()[0];
            g_park.bakeEye[1]      = MGE::ExactPos::eye()[1];
            g_park.bakeEye[2]      = MGE::ExactPos::eye()[2];
            prefetchGridTextures();    // same place as the serial kickoff (see its comment); reads DataHandler cells
            sceneReadsDone();          // the last live scene read: main may hand control back to MW
            streamPendingTextures();   // worker-side, like the resolvers above (see its comment)
        }
        g_park.epoch           = g_cellEpoch;
        g_park.nearCells       = snapNearCells();
        g_park.drawCount       = drawCount;
        g_park.skinnedCount    = skinnedCount;
        g_park.multiMapCount   = multiMapCount;
        g_park.lightCount      = lightCount;
        g_park.skyCount        = skyCount;
        g_park.alphaCount      = alphaCount;
        g_park.fpFrame         = fpFrame;      // shipped verbatim at fire (pose N + arm-cam N bundle)
        g_park.fpDraws         = fpDraws;
        g_park.fpSkinnedDraws  = fpSkinnedDraws;
        g_park.fpAlphaDraws    = fpAlphaDraws;
        g_park.fpMMDraws       = fpMMDraws;
        g_park.fpHave          = fpHave;
        g_park.capturedEmitted = g_capturedEmitted;
        g_park.tBuildEnd       = nowMs();
        g_park.buildMs         = g_park.tBuildEnd - t0;
        g_park.valid           = true;
    }

    // Mode-3 park telemetry, logged every ~300 fires alongside [produce]: the fire's own
    // main-thread cost split + park age + drop causes. Fire ≤ ~1ms and parkAge ≈ one frame
    // are the design targets; drops should appear only at cell transitions.
    struct ParkStats {
        unsigned fires = 0, dropEpoch = 0, dropInvalid = 0, dropPov = 0;
        double fireMs = 0.0, geomF = 0.0, texF = 0.0, assign = 0.0, kick = 0.0;
        double parkAge = 0.0, buildMs = 0.0;
    };
    ParkStats g_parkStats;

    // ---- Tier 1b: fresh produce worker ------------------------------------------------------
    // A single dedicated std::thread that runs kickoffBody() off the MW main thread. Deliberately
    // NOT the old MGE::RenderThread (deleted in S5a) — that worker owned a D3D9 device lock +
    // a D3DCREATE_MULTITHREADED device and proved crashy; this one touches NO D3D9 (the produce
    // path is D3D9-free after Tier 1a), so it needs no device lock. For Tier 1b the caller kicks then wait()s immediately
    // (fully serial, zero race); Tier 2 will drop that fence to overlap MW's frame. The mutex the
    // kick/wait handshake takes also publishes every write the worker made to g_kick + the cache
    // globals back to the main thread (happens-before) before the finish half reads them.
    class ProduceWorker {
    public:
        void ensure() {
            if (m_thread.joinable()) return;
            m_stop = false;
            m_thread = std::thread([this] { run(); });
        }
        // buildOnly (mode 3): run buildOnlyBody (park, no RPC) instead of kickoffBody.
        void kick(IDirect3DDevice9* device, bool buildOnly = false) {
            MGE::GeometryCache::adoptVisiblePins();   // this job's classify set stays alive until wait()
            sceneReadsBegin();                         // closed by the body after its last scene read
            MGE::ExactPos::latchEye();                 // the build's one eye (published by m_mx below)
            {
                std::lock_guard<std::mutex> lk(m_mx);
                m_device = device;
                m_buildOnly = buildOnly;
                m_hasJob = true;
            }
            m_cvJob.notify_one();
        }
        void wait() {
            {
                std::unique_lock<std::mutex> lk(m_mx);
                m_cvDone.wait(lk, [this] { return !m_hasJob; });
            }
            MGE::GeometryCache::releaseAdoptedPins();   // main thread, job done: nothing reads them now
        }
        void stop() {
            if (!m_thread.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(m_mx);
                m_stop = true;
            }
            m_cvJob.notify_one();
            m_thread.join();
        }
    private:
        void run() {
            MGE_TracyNameThread("Forge Produce Worker");   // labels the worker's lane in Tracy
            // Identify this thread to waitFinishGate — only the produce worker blocks on the gate.
            g_produceThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
            MGE::ExactPos::useLatchedEye();   // every ExactPos::eye() on this thread = the kick's latch
            for (;;) {
                IDirect3DDevice9* device;
                bool buildOnly;
                {
                    std::unique_lock<std::mutex> lk(m_mx);
                    m_cvJob.wait(lk, [this] { return m_hasJob || m_stop; });
                    if (m_stop) return;
                    device = m_device;
                    buildOnly = m_buildOnly;
                }
                const double t0 = nowMs();
                if (buildOnly) {
                    buildOnlyBody(device);           // mode 3: park only, no shared memory, no g_kick
                } else {
                    kickoffBody(device);
                }
                markWorkerPhase(WK_IDLE);            // body returned (covers every body exit path)
                sceneReadsDone();                    // backstop: an early return never left the gate shut
                g_produceWorkerMs = nowMs() - t0;   // published under the lock below (happens-before)
                {
                    std::lock_guard<std::mutex> lk(m_mx);
                    m_hasJob = false;
                }
                m_cvDone.notify_one();
            }
        }
        DetachingThread          m_thread;   // stop() joins; an exit that skipped shutdown detaches
        std::mutex               m_mx;
        std::condition_variable  m_cvJob, m_cvDone;
        IDirect3DDevice9*        m_device = nullptr;
        bool                     m_hasJob = false;
        bool                     m_buildOnly = false;   // mode 3: this job parks, doesn't fire
        bool                     m_stop   = false;
    };
    ProduceWorker g_produceWorker;

    void doDeferredFinish(bool allowCopyDefer = false);   // fwd (defined below); Phase 0 deferred wait
    void finishUndeferred(const char* where, bool atCollect);   // fwd (defined below); frame-ahead OFF
    void stashDeferredFinish();   // fwd (defined below); move g_kick's finish state to the holder

    // Drain an in-flight async (mode 2) produce. Idempotent + cheap when none is pending, so it can
    // be called unconditionally at the finish boundary. Records how long the main thread actually
    // blocked (0 == the produce was fully hidden under scene 0). MUST be called before any code
    // reads g_kick or kickoffPending()/finishDeferred() for control flow.
    void waitProduce() {
        if (!g_produceInFlight) return;
        // DEADLOCK INVARIANT: main must never block on the worker while the finish gate is shut.
        // The gate is armed at the kick (kickProduceEarly, inside frameSetupEarly) and opened by
        // doDeferredFinish in the dispatcher moments later — but any main-thread waitProduce()
        // landing in that window would park main on a worker that is itself parked on a gate only
        // main can open. That is the load freeze: initOnLoad -> collectDeferredFinish ->
        // waitProduce, reached without ever passing the dispatcher.
        //
        // Doing the pending finish here is not just the unwedge, it is the correct action: the
        // finish is precisely what the worker is waiting for, and it has to happen before the
        // frame can advance anyway. No-op once the dispatcher has already run it.
        doDeferredFinish();
        markMainPhase(MP_WAIT_PRODUCE);
        const double t0 = nowMs();
        g_produceWorker.wait();
        g_produceBlockedMs = nowMs() - t0;
        g_produceInFlight = false;
        // Periodic overlap read: workerRun = the produce's wall time on the worker; blocked = the
        // slice scene 0 could NOT hide (main stalled for it). blocked≈0 ⇒ produce fully overlapped.
        static unsigned s_n = 0;
        if (++s_n % 300 == 0) {
            LOG::logline(">> [produce] overlap: workerRun=%.2f blocked=%.2f ms (hidden=%.2f)",
                         g_produceWorkerMs, g_produceBlockedMs,
                         g_produceWorkerMs - g_produceBlockedMs);
        }
    }


    // Dispatcher: route the produce onto the fresh worker per g_produceMode.
    // Mode 2 (OVERLAP) only defers the wait on early-kickoff
    // frames — there the kick fires at BeginScene(0) and the paired waitProduce() runs at
    // EndScene(0); every other frame fences here so g_kick is complete on return exactly as inline.
    void onStage0CompositeKickoff(IDirect3DDevice9* device) {
        markMainPhase(MP_KICKOFF);
        // Frame-start kick already dispatched this frame's produce: the ONLY thing left here is the
        // N-1 finish, which runs under the worker's build. Returning early is essential, not an
        // optimisation — the waitProduce() below would drain the produce we just kicked (blocking
        // main for the whole build) and clear g_produceInFlight, after which the kick guard would
        // read "nothing in flight" and dispatch a SECOND kickoffBody. That was two composite
        // kickoffs and two blocking waits in one frame (~24ms).
        if (g_earlyKicked) {
            doDeferredFinish();
            return;
        }

        // Never kick while a previous async produce is still in flight (would race m_device); the
        // normal EndScene waitProduce already drained it, this is a belt-and-braces no-op there.
        waitProduce();
        // Non-early dispatch (mode 0 inline / mode 1 fenced / mode 2 non-early): hand main's captured
        // alpha to the consume side now, worker drained. (The g_earlyKicked path returned above already
        // swapped in kickProduceEarly — never swap twice in one frame.)
        swapCaptureBuffers();

        // Phase 0 deferred wait: finish the PREVIOUS deferred frame HERE (main thread, late) — on
        // early-kickoff frames the BeginScene collect skipped it, so the host had the whole
        // BeginScene window to finish and this wait collapses to ~0. MUST precede kickoffBody's
        // g_kick reset (it consumes N-1's g_kick state) AND the worker dispatch (finishAndCopy is
        // D3D9, main-only). On non-early frames this is a no-op — collectDeferredFinish already ran.
        if (g_produceMode == 0) {
            doDeferredFinish();
            kickoffBody(device);
            return;
        }
        g_produceWorker.ensure();
        if (g_produceMode == 2 && DistantLand::earlyForgeKickoff) {
            // KICK FIRST, FINISH SECOND. The old order (finish N-1, then kick N) put the whole
            // deferred finish — host wait + Forge RT copy — in front of the worker, which fed a
            // loop: a late kick issues the host RPC late, so the host gets less overlap, so the
            // next finish waits longer, so the next kick is later still ([hb] render 1.4 -> 5.3,
            // overlap 8.1 -> 2.6). Kicking first breaks it: the ~3.5ms build now runs UNDER the
            // finish+copy instead of after it, and the host RPC goes out ~5ms earlier.
            //
            // Hand-off: the worker resets g_kick on entry, so N-1's finish state must be moved to
            // g_pendingFinish BEFORE the kick. The shared-RT ordering (host must not start frame N
            // until the copy released the RT) is held by the finish gate, which the worker waits on
            // immediately before renderSceneKickoff.
            // frameSetupEarly may already have kicked at the earliest possible point (see
            // kickProduceEarly) — then only the finish is left to do here.
            if (!g_produceInFlight) {
                stashDeferredFinish();
                armFinishGate();
                g_produceKickMs   = nowMs();
                g_produceInFlight = true;
                g_produceWorker.kick(device);    // async — drained at the NEXT frame's collect
            }
            doDeferredFinish();                  // runs under the worker's build; opens the gate
            return;
        }
        doDeferredFinish();
        // Mode 1 (FENCED) or mode 2/3 on a non-early frame: kick + wait immediately (serial).
        // For mode 3 this IS the priming/fallback path (menus, transitions, warm-up latch):
        // kickoffBody drops any parked payload at entry and finishes same-frame, exactly like
        // mode 2 non-early — the latch needs 2 eligible frames, so a serial frame always
        // precedes the first park fire and primes g_mainTex for the deferred blit.
        g_produceWorker.kick(device);
        g_produceWorker.wait();
    }

    // Kick the produce at FRAME START — the earliest point in the frame where its inputs exist.
    // Called from frameSetupEarly the instant the geometry-cache walk + frustum-visible set are
    // built (and after the grass cull, the one remaining scene-0 RPC), rather than waiting for
    // frameSetupEarly to return and the dispatcher to run. Everything the produce needs is ready
    // there; the rest of frameSetupEarly (render-thread kick, return path) is pure main-thread work
    // that now overlaps the build instead of delaying it.
    //
    // The N-1 finish deliberately does NOT run first: the host frame is a full frame ahead and ends
    // well before the worker's ~3.5ms build reaches shared memory. onStage0CompositeKickoff does
    // the finish moments later, under the build. gateOnPrevFinish is the proof — if the previous
    // frame ever does NOT end in time, it shows up as "Forge kickoff gate ms" in Tracy instead of
    // as corruption.
    void kickProduceEarly(IDirect3DDevice9* device) {
        // Mode 3 (PARK) requires frame-ahead: with it off nothing would ever fire the park
        // (fireParked guards on it), so decline here and let the dispatcher run the serial
        // fenced path — the same degradation mode 2 has on non-early frames.
        const bool mode3 = (g_produceMode == 3 && g_frameAheadLive);
        if ((g_produceMode != 2 && !mode3) || !DistantLand::earlyForgeKickoff) {
            return;   // every other path is main-thread-serial and kicks from the dispatcher
        }
        waitProduce();          // belt-and-braces: never kick over an in-flight produce
        // POSE SNAPSHOT (worker idle, the scene graph still the one MW is about to draw): the worker's
        // ensureLive reads these poses, not the live nodes MW's next frame rewrites under it (the
        // animated-dialogue head shake). See MGE::GeometryCache::snapshotMoverPoses.
        {
            const double ts0 = nowMs();
            const std::uint32_t snapped = MGE::GeometryCache::snapshotMoverPoses();
            static double s_ms = 0.0, s_max = 0.0; static std::uint32_t s_cnt = 0, s_n = 0;
            const double ms = nowMs() - ts0;
            s_ms += ms; s_max = std::max(s_max, ms); s_cnt += snapped;
            if (++s_n % 300u == 0u) {
                LOG::logline(">> [produce] pose snapshot: avg %.3f max %.3f ms, %.0f movers/frame (300 frames)",
                             s_ms / 300.0, s_max, (double)s_cnt / 300.0);
                s_ms = s_max = 0.0; s_cnt = 0;
            }
        }
        // Capture swap point is the same in both modes: in mode 3 the fire (frame start, before
        // this) already shipped + cleared the previous consume-side captures, so the swap hands
        // the worker exactly one frame of main-thread captures — invariants unchanged.
        // PLAYER BAKE SNAPSHOT, same reason and same instant as the poses above (see g_playerSnap).
        g_playerSnap.taken = true;
        g_playerSnap.frame = MGE::GeometryCache::currentFrame();
        g_playerSnap.valid = MGE::GeometryCache::playerRootXform(g_playerSnap.t, g_playerSnap.m);
        swapCaptureBuffers();   // hand main's captured alpha to the consume side; fresh incoming for this frame
        g_earlyKicked = true;   // tells the dispatcher this frame is already dispatched
        g_produceWorker.ensure();
        if (mode3) {
            // PARK build: the worker never touches shared memory or g_kick, so there is no
            // finish state to stash (the frame-start fire owns g_kick; the collect already
            // consumed N-1's) and no gate to arm (it stays trivially open).
            g_produceKickMs   = nowMs();
            g_produceInFlight = true;
            g_produceWorker.kick(device, /*buildOnly=*/true);
            return;
        }
        stashDeferredFinish();  // hand N-1's finish state over before the worker resets g_kick
        armFinishGate();
        g_produceKickMs   = nowMs();
        g_produceInFlight = true;
        g_produceWorker.kick(device);
    }

    // THE PURGE MUST PRECEDE THE WALKS. checkCellEpochAndPurge empties the cache, and the sky and
    // first-person entries are only ever (re)captured by onFrameReady's walks at BeginScene(0). The
    // park fire runs its check at frame start, ahead of them. The serial path ran it inside
    // kickoffBody, AFTER them, so a serial frame that purged built from a cache with no sky and no
    // arms in it: `sky=0` in the composite, or `[seam] skip: no payload` (MW's suppressed frame
    // shown instead), the "sky flickers / rarely the whole screen" on long exterior crossings
    // (2026-10-05). It became reachable when 315a1fef sent the first frame after every loading bar
    // down the serial path. Called from frameSetupEarly right before fireParked, on main, with the
    // previous produce already drained by the BeginScene collect (the same point fireParked owns).
    void epochCheckAtFrameStart(IDirect3DDevice9* device) {
        g_epochCheckedAtStart = false;
        if (!g_initOk || !g_enabled || !device) {
            return;
        }
        if (g_produceMode == 3 && g_frameAheadLive && DistantLand::earlyForgeKickoff) {
            return;   // a park-fire frame: fireParked runs the check at this same point
        }
        checkCellEpochAndPurge(g_frame);   // the frame number kickoffBody mints for this frame
        g_epochCheckedAtStart = true;
    }

    // Mode 3 PARK-AND-FIRE: fire the payload the worker parked LAST frame, at the START of
    // this frame (frameSetupEarly — camera fresh, latch decided, window closed by the collect,
    // channel free after the grass cull, classify/walk/build all still ahead). The host then
    // owns essentially the whole client frame: frame time = max(client CPU, host wall), not
    // the sum. The restamp inside flushAssignAndKick pairs frame-N geometry with the frame-N+1
    // camera, so there is no added camera/input latency — only 1-frame pose/frustum staleness.
    void fireParked(IDirect3DDevice9* device) {
        if (g_produceMode != 3 || !g_frameAheadLive
            || !g_initOk || !g_enabled || !DistantLand::earlyForgeKickoff || !device) {
            return;
        }
        MGE_ZoneScopedN("Forge park fire");
        const double tStart = nowMs();
        const double dtPresent = (g_lastPresentMs > 0.0) ? (tStart - g_lastPresentMs) : 0.0;
        g_lastPresentMs = tStart;
        // The collect already consumed the previous fire (window closed, state stashed), so
        // g_kick is main-owned and stale here — reset it exactly as kickoffBody would, so a
        // dropped park below leaves a clean whole-frame no-op (rpcPending false).
        g_kick = KickState{};
        const unsigned frame = g_frame++;
        checkCellEpochAndPurge(frame);
        if (!g_park.valid) {
            ++g_parkStats.dropInvalid;   // build declined / already consumed / serial superseded
            return;
        }
        if (g_park.epoch != g_cellEpoch) {
            // Teleport / load door between build and fire: the parked payload is the OLD cell.
            // Drop it — one repeated composite frame, masked by the transition itself.
            g_park.valid = false;
            ++g_parkStats.dropEpoch;
            LOG::logline(">> [park] drop: epoch %u -> %u at frame %u (transition between build and fire)",
                         g_park.epoch, g_cellEpoch, frame);
            return;
        }
        if (g_park.bake3rd != MWBridge::get()->is3rdPerson()) {
            // POV flipped between build and fire (see ParkedPayload::bake3rd). Same treatment as a
            // teleport, for the same reason: the payload's visibility set was decided against a
            // camera that no longer exists.
            g_park.valid = false;
            ++g_parkStats.dropPov;
            const bool again = kaRepeatLast(frame);
            LOG::logline(">> [park] drop: POV %s at frame %u (switch between build and fire)%s",
                         g_park.bake3rd ? "3rd -> 1st" : "1st -> 3rd", frame, again ? " | the old view once more" : "");
            return;
        }
        const double parkAge = tStart - g_park.tBuildEnd;
        g_capturedEmitted = g_park.capturedEmitted;   // restore the build-time AT3 count for g_kick
        // tBuild == tStart: the build cost lives in the park ([park] build=), not this frame's
        // [hb] build bucket — the fire's own cost is exactly the geomF/texF/assign/kick split.
        flushAssignAndKick(device, frame, g_park.drawCount, g_park.skinnedCount,
                           g_park.multiMapCount, g_park.lightCount, g_park.skyCount,
                           g_park.alphaCount, g_park.fpFrame, g_park.fpDraws,
                           g_park.fpSkinnedDraws, g_park.fpAlphaDraws, g_park.fpMMDraws,
                           g_park.fpHave,
                           g_park.bakeEye, /*parkFired=*/true, dtPresent, tStart, tStart);
        g_park.valid = false;   // consumed (fired, or skipped as empty — rebuilt this frame either way)
        if (g_kick.rpcPending) {   // pacing: this frame's fire, and how long MW's frame start + our setup took to reach it
            g_pace.fired = true;
            g_pace.fireQpc = FrameTrace::qpcMs();
            if (g_pace.presentRetQpc > 0.0) {
                const double lead = g_pace.fireQpc - g_pace.presentRetQpc - g_pace.finishWaitMs;
                if (lead > 0.0 && lead < 100.0) {
                    g_pace.clientLeadMs = (g_pace.clientLeadMs <= 0.0) ? lead : g_pace.clientLeadMs + 0.1 * (lead - g_pace.clientLeadMs);
                }
            }
        }
        // [park] telemetry from the stamps flushAssignAndKick just wrote (0 on an empty-payload
        // skip — those frames ship nothing and cost ~nothing, so folding them in is honest).
        g_parkStats.fireMs  += nowMs() - tStart;
        g_parkStats.parkAge += parkAge;
        g_parkStats.buildMs += g_park.buildMs;
        if (g_kick.rpcPending) {
            g_parkStats.geomF  += g_kick.tGeomFlush - g_kick.tBuild;
            g_parkStats.texF   += g_kick.tTexFlush - g_kick.tGeomFlush;
            g_parkStats.assign += g_kick.tAssign - g_kick.tTexFlush;
            g_parkStats.kick   += g_kick.tKick - g_kick.tAssign;
        }
        if (++g_parkStats.fires >= 300) {
            const double inv = 1.0 / g_parkStats.fires;
            LOG::logline(">> [park] %u fires avg: fire=%.2f (geomF=%.2f texF=%.2f assign=%.2f kick=%.2f) "
                         "parkAge=%.2f build=%.2f ms | drops epoch=%u invalid=%u pov=%u",
                         g_parkStats.fires, g_parkStats.fireMs * inv, g_parkStats.geomF * inv,
                         g_parkStats.texF * inv, g_parkStats.assign * inv, g_parkStats.kick * inv,
                         g_parkStats.parkAge * inv, g_parkStats.buildMs * inv,
                         g_parkStats.dropEpoch, g_parkStats.dropInvalid, g_parkStats.dropPov);
            g_parkStats = ParkStats{};
        }
    }

    void onStage0CompositeFinish(IDirect3DDevice9* device) {
        markMainPhase(MP_COMPOSITE_FINISH);
        // Dev-key poll: once per display frame, at a stable point BEFORE the finish
        // consumers — normally the BeginScene(0) collect already polled (it runs first
        // in frame order and pollDevKeys dedups on the Present serial); this call only
        // wins on frames without a scene-0 collect. One consistent value per frame for
        // every ownership gate, including the frameSetupEarly early-kickoff latch.
        pollDevKeys();

        if (!g_kick.rpcPending && !g_kick.rpcEarlyFinished) {
            return;
        }
        MGE_ZoneScopedN("Forge composite finish");

        const FinishResult fr = finishAndCopy(g_kick);
        if (!fr.ok) {
            return;
        }
        compositeBlitMainTex(device);
        accumFrameStats(g_kick, fr, nowMs(), false, 0.0);
    }

    bool kickoffPending() {
        // g_produceInFlight covers the mode-2 window between the BeginScene(0) async kick and the
        // EndScene(0) waitProduce, so the late-kick guard never double-kicks before g_kick is set.
        return g_kick.rpcPending || g_produceInFlight;
    }

    // A deferred finish is pending in the HOLDER (stashDeferredFinish moved it there). Reads no
    // worker-owned state, so it is safe while a produce is in flight.
    bool finishDeferred() {
        return g_pendingFinish.deferFinish
            && (g_pendingFinish.rpcPending || g_pendingFinish.rpcEarlyFinished);
    }

    // Move this frame's deferred finish out of g_kick into the holder. MUST run on the main thread
    // before the produce worker is kicked (kickoffBody resets g_kick). No-op on non-deferred frames.
    void stashDeferredFinish() {
        if (!g_kick.deferFinish || (!g_kick.rpcPending && !g_kick.rpcEarlyFinished)) {
            return;
        }
        g_pendingFinish = g_kick;
        g_kick.deferFinish = g_kick.rpcPending = g_kick.rpcEarlyFinished = false;
    }

    void onFramePresented() {
        ++g_frameSerial;
        if (kaKeepsBarBack()) { return; }   // nothing of main's is pending: the last fire is the keep-alive thread's
        kaReclaim();
        // Present backstop for a copy the collect parked when no UI scene came to blit it (the
        // race menu's extra scene, a frame with no main view). Never leave it across the boundary.
        drainPendingCopy();
    }

    void noteEnginePresentReturn() {
        // The scene-read gate (see g_sceneReading): MW must not start mutating the scene graph while the
        // produce worker is still reading it.
        {
            const double tw0 = nowMs();
            std::unique_lock<std::mutex> l(g_sceneReadMx);
            if (g_sceneReading) {
                markMainPhase(MP_WAIT_PRODUCE);
                g_sceneReadCv.wait(l, [] { return !g_sceneReading; });
            }
            l.unlock();
            const double w = nowMs() - tw0;
            g_sceneReadWaitMs += w;
            g_sceneReadWaitMax = std::max(g_sceneReadWaitMax, w);
            if (sceneReadGateOn() && ++g_sceneReadWaitN % 300u == 0u) {
                LOG::logline(">> [produce] scene-read gate at Present: wait avg %.3f max %.3f ms (300 frames)",
                             g_sceneReadWaitMs / 300.0, g_sceneReadWaitMax);
                g_sceneReadWaitMs = g_sceneReadWaitMax = 0.0;
            }
        }
        // HOST DEATH. A host that exits mid-session left MW running behind the host's last presented frame:
        // the window froze while the game went on (MW's draws suppressed, its Present skipped in the
        // takeover). Release the seam the way the game's exit does, so forgeOwnsFrame() falls and MW draws
        // and presents vanilla through DXVK again. Once per session; the check is one zero-timeout wait.
        if (g_initOk && g_client && g_client->serverExited()) {
            LOG::logline("!! [seam] host process EXITED mid-session (frame %u) — releasing the takeover, MW renders vanilla",
                         g_frame);
            g_pace.on = false;   // its host numbers are gone with the host
            shutdown();
            return;
        }
        {   // LATENCY PACING (see PaceState)
            static const bool s_init = [] {
                // Default ON in the full takeover (MGE_HOST_UI=1); MGE_PACE=0 turns it off, MGE_PACE=1 forces it on.
                const char* e = std::getenv("MGE_PACE");
                const char* ui = std::getenv("MGE_HOST_UI");
                g_pace.on = e ? (e[0] == '1') : (ui && ui[0] == '1');
                if (const char* m = std::getenv("MGE_PACE_MARGIN")) { g_pace.marginMs = std::max(0.0, std::atof(m)); }
                if (g_pace.on) { LOG::logline(">> [pace] latency pacing ON (margin %.2f ms)", g_pace.marginMs); }
                return true;
            }();
            (void)s_init;
            double slept = 0.0;
            if (g_pace.on && g_pace.fired && g_pace.haveHost && g_pace.clientLeadMs > 0.0) {
                const double idleF  = std::max(g_pace.fireQpc + g_pace.hostLeadMs, g_pace.idlePrev) + g_pace.gpuMs;
                const double wakeAt = idleF - g_pace.marginMs - g_pace.hostLeadMs - g_pace.clientLeadMs;
                const double t0 = FrameTrace::qpcMs();
                const double cap = std::min(1.5 * g_pace.gpuMs, 40.0);
                const double until = std::min(wakeAt, t0 + cap);
                if (until > t0 + 0.05) {
                    MGE_ZoneScopedN("latency pace");
                    markMainPhase(MP_WAIT_PRODUCE);
                    for (;;) {
                        const double left = until - FrameTrace::qpcMs();
                        if (left <= 0.0) { break; }
                        if (left > 2.0) { Sleep((DWORD)(left - 1.5)); } else { YieldProcessor(); }
                    }
                    slept = FrameTrace::qpcMs() - t0;
                    ++g_pace.nHeld;
                }
            }
            if (g_pace.on && g_pace.fired) {
                g_pace.sumSleep += slept; g_pace.maxSleep = std::max(g_pace.maxSleep, slept);
                g_pace.sumWait += g_pace.finishWaitMs; g_pace.sumLead += g_pace.clientLeadMs;
                if (++g_pace.n >= 300u) {
                    LOG::logline(">> [pace] client: hold avg %.2f max %.2f ms (%u/%u frames held) | collect wait avg %.2f | client lead %.2f"
                                 " | host lead %.2f | gpu %.2f",
                                 g_pace.sumSleep / g_pace.n, g_pace.maxSleep, g_pace.nHeld, g_pace.n, g_pace.sumWait / g_pace.n,
                                 g_pace.sumLead / g_pace.n, g_pace.hostLeadMs, g_pace.gpuMs);
                    g_pace.sumSleep = g_pace.maxSleep = g_pace.sumWait = g_pace.sumLead = 0.0; g_pace.n = g_pace.nHeld = 0;
                }
            }
            g_pace.fired = false;
            g_pace.presentRetQpc = FrameTrace::qpcMs();
        }
        g_presentReturnMs = nowMs();
        // Main now leaves our code and runs MW's un-zoned between-frame work (input/sim/AI/anim)
        // until the next BeginScene(0). A stall breadcrumbed here == wedged in MW itself (or MW
        // paused on focus loss), NOT in our pipeline — the key alt-tab discriminator.
        markMainPhase(MP_MW_FRAME);
        kaArm();
    }

    void notePresentTiming(double paceMs, double presentMs) {
        g_lfPace = paceMs; g_lfPresent = presentMs;
        g_lfPaceSum += paceMs; g_lfPresSum += presentMs;
        g_lfPresMax = (presentMs > g_lfPresMax) ? presentMs : g_lfPresMax;
        ++g_lfPresN;
    }

    void onFrameAheadCollect(IDirect3DDevice9* /*device*/) {
        // BeginScene(0), BEFORE frameSetupEarly: poll the dev keys first so the
        // earlyForgeKickoff latch and every suppression gate this frame see the fresh
        // values, then consume the PREVIOUS frame's deferred host render (finish + RT
        // copy). This closes the IPC window before any of the new frame's RPCs
        // (setWorldSpace, grass cull, geom/tex flushes) need the channel. The residual
        // wait here is ~0 whenever the MW frame outlasts the host frame — the success
        // metric of the whole pipeline (the [hb] render= bucket).
        //
        // A0 Cut-4 probe: close the Present→BeginScene(0) span (MW's un-zoned frame
        // start — input/sim/AI/animation) before anything else this frame runs.
        kaReclaim();                // the keep-alive thread stops here: every frame below is main's
        startWedgeWatchdog();       // idempotent; arms the main-thread freeze watchdog once
        probeFocusTransition();     // log alt-tab focus changes for freeze correlation
        markMainPhase(MP_FRAME_COLLECT);
        if (g_presentReturnMs > 0.0) {
            g_pendingMwStart = nowMs() - g_presentReturnMs;
            g_presentReturnMs = 0.0;
            g_lastMwStartStat = g_pendingMwStart;   // → host Stats panel next kickoff
            MGE_TracyPlot("MW frame start ms", g_pendingMwStart);
        }
        pollDevKeys();
        g_earlyKicked = false;   // new frame: no frame-start kick has fired yet
        // THE produce drain point (mode 2). The previous frame kicked the worker at its
        // BeginScene(0) and nothing in that frame waited for it, so it has had all of frame
        // N-1's tail + Present + MW's un-zoned frame start (mwstart, ~5.5ms of engine
        // input/sim/AI/animation) to run — the only overlap window left once Phase 2 emptied
        // MW's scenes. Waiting here also fixes the ordering: it precedes frameSetupEarly (which
        // rewalks the geometry cache + rebuilds the visible set the worker reads) and every
        // downstream reader of g_kick (doDeferredFinish consumes N-1's state; kickoffBody resets
        // it). No-op in modes 0/1 and on non-early frames, which fence at the kickoff.
        //
        // NI-read note: the worker reads the live scene graph, so it now spans mwstart(N), where
        // the engine mutates it. Accepted deliberately (we are a frame ahead and the host owns
        // the draw); g_produceMode 1 (FENCED) is the instant A/B back to an in-frame fence.
        waitProduce();
        // Backstop: an early frame with frame-ahead OFF that never reached its blit left its host
        // render unfinished (see finishUndeferred). Close it before anything reuses the channel.
        finishUndeferred("next collect (blit missed)", /*atCollect=*/true);
        // Phase 0: the previous frame's deferred finish NO LONGER runs here. It moves to
        // collectDeferredFinish (non-early / not-ready frames, after frameSetupEarly latches the
        // gate) or to onStage0CompositeKickoff (early frames, run late). See collectDeferredFinish.
        //
        // EXCEPT mode-3 park fires: their window MUST close HERE, before frameSetupEarly's RPCs
        // (setWorldSpace, grass) need the channel — the next fire happens right after those, at
        // the frame start. The host had fire → collect ≈ a whole frame + present + mwstart to
        // render, so the residual wait here is ~0 (the [hb] render= bucket). stash moves the
        // fire's g_kick state to the holder first (waitProduce above re-published g_kick if a
        // drain-side early finish touched it on the worker).
        //
        // Guard on `mode == 3` OR the parkFired state — NOT parkFired alone. The mode==3 arm is
        // the FREEZE FIX for a live 2->3 switch (panel/NUMPAD8): the just-drained frame carries a
        // mode-2 kickoff's deferred finish in g_kick with parkFired=FALSE. Keyed on parkFired only,
        // this block skipped it, then fireParked's `g_kick = KickState{}` DISCARDED that finish —
        // orphaning the host's open IPC window forever (host frame vanishes, client keeps running).
        // Draining any stranded deferred finish here closes the window before fireParked resets
        // g_kick. The parkFired arm still covers the reverse 3->2 switch (a mode-3 fire's finish
        // stranded in g_kick after the mode flips away). stash/finish are no-ops when g_kick holds
        // nothing deferred (priming frames), so the mode==3 arm is harmless in steady state.
        // Modes 0/1 (OFF / FENCED) take the same close: with frame-ahead on their serial kickoff still
        // DEFERS the host finish, which otherwise ran only at the next frame's composite kickoff, after
        // frameSetupEarly's RPCs had all been refused inside the open window ("IPC RPC attempted inside
        // the async RenderFrame window" every frame, geometry never uploaded: the world froze in FENCED).
        if (g_produceMode == 3 || g_produceMode <= 1 || g_kick.parkFired || g_pendingFinish.parkFired) {
            stashDeferredFinish();
            doDeferredFinish(/*allowCopyDefer=*/g_produceMode == 3);   // 1.5-ahead: park's copy waits for the blit
            g_kick.parkFired = g_pendingFinish.parkFired = false;   // consumed — reset the keyed state
        }
        // MGE_PRODUCE_MODE=<0..3> (harness): request that mode once, 600 frames in, so a run exercises the LIVE
        // switch below exactly as the panel does.
        {
            static int s_envMode = [] { const char* e = std::getenv("MGE_PRODUCE_MODE");
                                        return (e && e[0] >= '0' && e[0] <= '3') ? (e[0] - '0') : -1; }();
            if (s_envMode >= 0 && g_frame >= 600u) {
                g_produceModeReq = s_envMode;
                s_envMode = -1;
            }
        }
        // A REQUESTED produce-mode switch lands here, at the frame boundary, after the old mode's own drain:
        // the worker idle, every deferred finish and parked copy closed (collectDeferredFinish is the device
        // reset's quiesce), an undeferred kick finished, and a parked payload dropped (one repeated frame).
        if (g_produceModeReq >= 0) {
            const int m = g_produceModeReq;
            g_produceModeReq = -1;
            if (m != g_produceMode && m >= 0 && m <= 3) {
                collectDeferredFinish(nullptr);
                finishUndeferred("produce mode switch", /*atCollect=*/true);
                g_kick.parkFired = g_pendingFinish.parkFired = false;
                g_park.valid = false;
                static const char* kNames[] = { "OFF (inline)", "FENCED (Tier 1b)", "OVERLAP (Tier 2)",
                                                "PARK (fire-at-frame-start)" };
                LOG::logline(">> [seam] produce worker: %s -> %s (drained at the frame boundary)",
                             kNames[g_produceMode], kNames[m]);
                g_produceMode = m;
            }
        }
    }

    // Finish + copy the previous deferred host frame (frame-ahead). Main thread ONLY — finishAndCopy
    // does a D3D9 RT copy. Shared by collectDeferredFinish and onStage0CompositeKickoff. No-op unless
    // a deferred finish is pending; consumes g_kick's N-1 state, so it MUST run before kickoffBody
    // resets g_kick for the new frame.
    //
    // allowCopyDefer: only the frame-start collect passes true. A park-fired frame then finishes
    // here but copies at the blit (1.5-ahead, g_copyAtBlit). Every other caller is a backstop or a
    // non-park path, which must leave g_mainTex current before it returns.
    void doDeferredFinish(bool allowCopyDefer) {
        markMainPhase(MP_DEFERRED_FINISH);
        if (!finishDeferred()) {
            // Nothing to release, but the worker may be parked on the gate (armed unconditionally
            // at the kick) — open it or the host RPC never goes out.
            openFinishGate();
            return;
        }
        MGE_ZoneScopedN("Forge deferred finish");
        g_pendingFinish.deferFinish = false;
        // Park frames only: they arm no finish gate (the gate is mode 2's, and it still means "the
        // copy is done"), and their next kick is the frame-start fire, which the RT pair makes safe.
        const bool deferCopy = allowCopyDefer && g_copyAtBlit && g_pendingFinish.parkFired;
        const FinishResult fr = finishAndCopy(g_pendingFinish, deferCopy);
        // The shared host RT is released the moment finishAndCopy returns (success or not) — the
        // copy is the last thing that reads it. Let the worker issue frame N's kickoff now.
        openFinishGate();
        if (!fr.ok) {
            // Host death / copy failure: g_mainTexValid is already down, so the next
            // deferred blit skips — the same empty-world frame as today's finish-failure
            // path; ownership gates release via g_initOk/ServerLost as before.
            LOG::logline("!! [pipe] deferred finish failed (host dead?) — composite skipped until recovery");
            g_lastBlitMs = 0.0;
            return;
        }
        if (fr.copyDeferred) {
            // [hb] accounting happens at the copy, where the frame's figures are complete.
            g_pendingCopy.valid      = true;
            g_pendingCopy.frameFence = fr.frameFence;
            g_pendingCopy.rtSlot     = fr.rtSlot;
            g_pendingCopy.ks         = g_pendingFinish;
            g_pendingCopy.fr         = fr;
            return;
        }
        accumFrameStats(g_pendingFinish, fr, nowMs(), true, g_lastBlitMs);
        g_lastBlitMs = 0.0;
    }

    void collectDeferredFinish(IDirect3DDevice9* /*device*/) {
        // Non-early / not-ready frames: finish the previous deferred frame NOW, at BeginScene,
        // before the MGE pipeline (selectDistantCell/culls/depth) reuses the IPC channel. Early
        // frames skip this and defer to the kickoff. See doDeferredFinish.
        //
        // A produce can still be in flight here now that the wait spans the frame boundary — the
        // load/reset backstop (initOnLoad) reaches this without passing onFrameAheadCollect. Drain
        // it first, then stash: these paths never went through the kick-first dispatcher, so a
        // deferred finish may still be sitting in g_kick rather than the holder.
        kaReclaim();
        waitProduce();
        stashDeferredFinish();
        doDeferredFinish();
        // A copy the collect parked (1.5-ahead) lands here on every path that will not reach the
        // blit this frame as a park frame: load, reset, non-early and menu-freeze frames.
        drainPendingCopy();
    }

    // An early-kickoff frame whose kick did NOT defer its finish: frame-ahead OFF (numpad-*) with the
    // early latch still up. The dispatcher then kicks serially at BeginScene(0) and nothing else
    // finishes it — EndScene(0)'s finish only runs on non-early frames, and the collect only takes
    // deferred ones. Left alone the host's RPC window stays open for good: every later RPC is refused
    // ("attempted inside the async RenderFrame window", geomUpload built 0/N) and the world freezes.
    // Finish + copy it here instead. Main thread only.
    //
    // atCollect: the next frame's collect, a backstop for a frame that never reached the blit. There
    // the produce is already drained and an undeferred pending kick is orphaned by definition (non-early
    // frames finish at their own EndScene(0)), so the state alone decides — the flag may have just
    // flipped back ON in this collect's key poll. At the blit the flag gates first, so frame-ahead ON
    // never pays a waitProduce there (mode 2 keeps its worker in flight until the next collect).
    void finishUndeferred(const char* where, bool atCollect) {
        if ((!atCollect && g_frameAheadLive) || g_kick.deferFinish) {
            return;   // deferred frames belong to the next collect
        }
        waitProduce();   // mode 2 may still own g_kick on the worker
        if (!g_kick.rpcPending && !g_kick.rpcEarlyFinished) {
            return;
        }
        MGE_ZoneScopedN("Forge undeferred finish");
        const FinishResult fr = finishAndCopy(g_kick);
        if (fr.ok) {
            accumFrameStats(g_kick, fr, nowMs(), false, 0.0);
        }
        static unsigned s_logged = 0;
        if (s_logged < 4) {
            ++s_logged;
            LOG::logline(">> [pipe] frame-ahead OFF: finished the early frame's host render at the %s", where);
        }
    }

    void onFrameAheadBlit(IDirect3DDevice9* device) {
        markMainPhase(MP_BLIT);
        // Frame-ahead OFF on an early frame: this frame's own host render, finished at the latest point
        // that is still before the blit (the whole MW frame is IPC-free by the early latch).
        finishUndeferred("blit", /*atCollect=*/false);
        // 1.5-ahead: the collect finished the previous host frame but left its RT copy for here, so
        // the host could start the next frame while its GPU was still drawing this one. Copy it now
        // (the wait for the host GPU lands here, under MW's frame instead of ahead of the fire).
        drainPendingCopy();
        // EndScene(0) composite point on a deferred frame: no finish, no IPC, no wait —
        // just lay the PREVIOUS host frame (still valid in g_mainTex; the composite
        // never reads the shared RT directly) over MW's backbuffer. Skipped while
        // g_mainTexValid is down (host death / copy failure) — the same empty-world
        // frame as today's finish-failure path.
        if (!g_mainTexValid) {
            g_lastBlitMs = 0.0;
            return;
        }
        g_lastBlitMs = compositeBlitMainTex(device);
    }

    bool wantsGeometryCapture() {
        return g_initOk && g_geomVec.has_value();
    }

    void setWindowCapture(bool on) {
        g_windowCapture = on;
        if (on) {
            g_coldHoldFrame = g_frame;   // dedup phase 2: hold the cold-block trim (enforceColdCap)
        }
    }

    bool registerFlipBook(const char* const* names, std::uint32_t count) {
        return registerFlipBookImpl(names, count);
    }

    void openCaptureGrace(unsigned frames) {
        const unsigned until = g_frame + frames;
        if ((int)(until - g_captureGraceUntil) > 0) g_captureGraceUntil = until;
    }

    // ─── HOST-DRAWN UI (tasks/forge-host-ui.md P1) ─────────────────────────────────────────────
    // MW's UI-stage DIPs, captured instead of drawn while the host presents. Each is turned into
    // clip-space, fixed-function-LIT vertices here (the P0 census: one texture stage, model-space XYZ
    // under the menu camera, lighting on with material/vertex colour, SRCALPHA blending), so the host
    // needs one trivial pipeline and no FFP emulation. Textures go up as DATA (UNORM) DDS built from
    // the locked surface, one slot per IDirect3DTexture9 (held by a ref so the address cannot be
    // recycled under the memo). Main thread only: capture at the UI stage, swap at Present, ship at
    // the next kick (which also runs on main).

    bool devUiVisible() { return g_devUiVisible; }

    bool hostUiActive() {
        if (g_hostUiEnv < 0) {
            char v[4] = {};
            g_hostUiEnv = (GetEnvironmentVariableA("MGE_HOST_UI", v, sizeof(v)) > 0 && v[0] == '1') ? 1 : 0;
            if (g_hostUiEnv) { LOG::logline(">> [hostui] MGE_HOST_UI=1: MW's UI is captured and drawn by the host"); }
        }
        return g_hostUiEnv == 1 && forgeOwnsFrame() && g_uiVec.has_value();
    }

    // Every mip of a DEFAULT-pool texture as 32-bit BGRA, read back through D3D9 itself: Morrowind fills these from
    // SYSTEMMEM twins it then drops, so there is nothing left to Lock, and D3D9 cannot read a texture that is not a
    // render target. So each level is DRAWN 1:1 (point sampling, MAXMIPLEVEL = the level) into a render target and
    // read with GetRenderTargetData. Works on DXVK and native D3D9 alike (no Vulkan; the takeover's step 3). A BC
    // texture comes back decoded. Synchronous: first sight of a UI texture, a few per session.
    bool readbackTexDraw(IDirect3DTexture9* tex, std::vector<std::uint8_t>& bytes) {
        IDirect3DDevice9* dev = nullptr;
        if (FAILED(tex->GetDevice(&dev)) || !dev) { return false; }
        IDirect3DStateBlock9* sb = nullptr;
        IDirect3DSurface9* oldRt = nullptr;
        IDirect3DSurface9* oldDs = nullptr;
        bool ok = SUCCEEDED(dev->CreateStateBlock(D3DSBT_ALL, &sb)) && sb;
        ok = ok && SUCCEEDED(dev->GetRenderTarget(0, &oldRt));
        dev->GetDepthStencilSurface(&oldDs);   // may be none
        const bool ownScene = ok && SUCCEEDED(dev->BeginScene());   // fails when MW is mid-scene: draw in its scene
        if (ok) {
            dev->SetDepthStencilSurface(nullptr);
            dev->SetVertexShader(nullptr); dev->SetPixelShader(nullptr);
            dev->SetFVF(D3DFVF_XYZRHW | D3DFVF_TEX1);
            const DWORD rs[][2] = {
                { D3DRS_ZENABLE, FALSE }, { D3DRS_ZWRITEENABLE, FALSE }, { D3DRS_ALPHABLENDENABLE, FALSE },
                { D3DRS_ALPHATESTENABLE, FALSE }, { D3DRS_CULLMODE, D3DCULL_NONE }, { D3DRS_LIGHTING, FALSE },
                { D3DRS_FOGENABLE, FALSE }, { D3DRS_STENCILENABLE, FALSE }, { D3DRS_SCISSORTESTENABLE, FALSE },
                { D3DRS_COLORWRITEENABLE, 0xFu }, { D3DRS_SRGBWRITEENABLE, FALSE }, { D3DRS_CLIPPING, FALSE },
            };
            for (const auto& r : rs) { dev->SetRenderState((D3DRENDERSTATETYPE)r[0], r[1]); }
            dev->SetTexture(0, tex);
            dev->SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1);
            dev->SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
            dev->SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1);
            dev->SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
            dev->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0);
            dev->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
            dev->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_DISABLE);
            dev->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_DISABLE);
            dev->SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT);
            dev->SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT);
            dev->SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_POINT);
            dev->SetSamplerState(0, D3DSAMP_MIPMAPLODBIAS, 0);
            dev->SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
            dev->SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
            dev->SetSamplerState(0, D3DSAMP_SRGBTEXTURE, FALSE);
        }
        const DWORD levels = tex->GetLevelCount();
        bytes.clear();
        for (DWORD lv = 0; ok && lv < levels; ++lv) {
            D3DSURFACE_DESC d = {};
            tex->GetLevelDesc(lv, &d);
            IDirect3DSurface9* rt = nullptr;
            IDirect3DSurface9* sys = nullptr;
            ok = SUCCEEDED(dev->CreateRenderTarget(d.Width, d.Height, D3DFMT_A8R8G8B8, D3DMULTISAMPLE_NONE, 0, FALSE, &rt, nullptr))
              && SUCCEEDED(dev->CreateOffscreenPlainSurface(d.Width, d.Height, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &sys, nullptr));
            if (ok) {
                dev->SetRenderTarget(0, rt);   // also sets the viewport to the level
                dev->SetSamplerState(0, D3DSAMP_MAXMIPLEVEL, lv);
                // D3D9 pixel centres are at integers: the quad's edges at -0.5 put texel i on pixel i.
                const float x1 = (float)d.Width - 0.5f, y1 = (float)d.Height - 0.5f;
                const float q[4][6] = { { -0.5f, -0.5f, 0.f, 1.f, 0.f, 0.f }, { x1, -0.5f, 0.f, 1.f, 1.f, 0.f },
                                        { -0.5f, y1, 0.f, 1.f, 0.f, 1.f }, { x1, y1, 0.f, 1.f, 1.f, 1.f } };
                ok = SUCCEEDED(dev->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2, q, sizeof(q[0])))
                  && SUCCEEDED(dev->GetRenderTargetData(rt, sys));
            }
            D3DLOCKED_RECT lr = {};
            if (ok && SUCCEEDED(sys->LockRect(&lr, nullptr, D3DLOCK_READONLY))) {
                for (UINT y = 0; y < d.Height; ++y) {
                    const std::uint8_t* row = (const std::uint8_t*)lr.pBits + (size_t)y * lr.Pitch;
                    bytes.insert(bytes.end(), row, row + (size_t)d.Width * 4u);
                }
                sys->UnlockRect();
            } else {
                ok = false;
            }
            if (sys) { sys->Release(); }
            if (rt) { rt->Release(); }
        }
        if (oldRt) { dev->SetRenderTarget(0, oldRt); oldRt->Release(); }
        dev->SetDepthStencilSurface(oldDs);
        if (oldDs) { oldDs->Release(); }
        if (sb) { sb->Apply(); sb->Release(); }   // after SetRenderTarget: that reset the viewport the block restores
        if (ownScene) { dev->EndScene(); }
        dev->Release();
        return ok;
    }

    // A DDS the host's parseDds reads: DXT1/3/5 passed through, everything else expanded to 32-bit
    // BGRA (its only uncompressed format). Every mip level. False = a format or pool we cannot read.
    bool buildUiDds(IDirect3DTexture9* tex, std::vector<std::uint8_t>& out) {
        D3DSURFACE_DESC d0 = {};
        if (FAILED(tex->GetLevelDesc(0, &d0))) { return false; }
        const DWORD levels = tex->GetLevelCount();
        const bool dxt = d0.Format == D3DFMT_DXT1 || d0.Format == D3DFMT_DXT3 || d0.Format == D3DFMT_DXT5;
        const std::uint32_t blockBytes = (d0.Format == D3DFMT_DXT1) ? 8u : 16u;
        out.assign(128, 0);
        auto w32 = [&](size_t off, std::uint32_t v) { std::memcpy(out.data() + off, &v, 4); };
        w32(0, 0x20534444u);                     // 'DDS '
        w32(4, 124u);
        w32(8, 0x1u | 0x2u | 0x4u | 0x1000u | 0x20000u);   // CAPS|HEIGHT|WIDTH|PIXELFORMAT|MIPMAPCOUNT
        w32(12, d0.Height);
        w32(16, d0.Width);
        w32(28, levels);
        w32(76, 32u);                            // pixel format size
        if (dxt) {
            w32(80, 0x4u);                       // DDPF_FOURCC
            w32(84, d0.Format == D3DFMT_DXT1 ? 0x31545844u : d0.Format == D3DFMT_DXT3 ? 0x33545844u : 0x35545844u);
        } else {
            w32(80, 0x40u | 0x1u);               // DDPF_RGB | DDPF_ALPHAPIXELS
            w32(88, 32u);
            w32(92, 0x00FF0000u); w32(96, 0x0000FF00u); w32(100, 0x000000FFu); w32(104, 0xFF000000u);
        }
        w32(108, 0x1000u | 0x400000u | 0x8u);    // TEXTURE | MIPMAP | COMPLEX
        if (d0.Pool == D3DPOOL_DEFAULT) {
            if (!dxt && d0.Format != D3DFMT_A8R8G8B8 && d0.Format != D3DFMT_X8R8G8B8) { return false; }
            std::vector<std::uint8_t> raw;
            if (!readbackTexDraw(tex, raw)) { return false; }
            if (dxt) {   // decoded by the draw: rewrite the header's pixel format to 32-bit BGRA
                w32(80, 0x40u | 0x1u);
                w32(84, 0u);
                w32(88, 32u);
                w32(92, 0x00FF0000u); w32(96, 0x0000FF00u); w32(100, 0x000000FFu); w32(104, 0xFF000000u);
            }
            out.insert(out.end(), raw.begin(), raw.end());
            w32(20, d0.Width * 4u);
            return true;
        }
        for (DWORD lv = 0; lv < levels; ++lv) {
            D3DSURFACE_DESC d = {};
            tex->GetLevelDesc(lv, &d);
            D3DLOCKED_RECT lr = {};
            if (FAILED(tex->LockRect(lv, &lr, nullptr, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) { return false; }
            const std::uint8_t* src = (const std::uint8_t*)lr.pBits;
            bool ok = true;
            if (dxt) {
                const UINT bw = std::max(1u, (d.Width + 3) / 4), bh = std::max(1u, (d.Height + 3) / 4);
                for (UINT y = 0; y < bh; ++y) {
                    out.insert(out.end(), src + (size_t)y * lr.Pitch, src + (size_t)y * lr.Pitch + (size_t)bw * blockBytes);
                }
            } else {
                for (UINT y = 0; y < d.Height && ok; ++y) {
                    const std::uint8_t* row = src + (size_t)y * lr.Pitch;
                    for (UINT x = 0; x < d.Width; ++x) {
                        std::uint32_t c;   // A8R8G8B8
                        switch (d.Format) {
                            case D3DFMT_A8R8G8B8: c = ((const std::uint32_t*)row)[x]; break;
                            case D3DFMT_X8R8G8B8: c = ((const std::uint32_t*)row)[x] | 0xFF000000u; break;
                            case D3DFMT_A4R4G4B4: { const std::uint32_t p = ((const std::uint16_t*)row)[x];
                                c = (((p >> 12) & 15u) * 17u << 24) | (((p >> 8) & 15u) * 17u << 16) | (((p >> 4) & 15u) * 17u << 8) | ((p & 15u) * 17u); break; }
                            case D3DFMT_A1R5G5B5: case D3DFMT_X1R5G5B5: { const std::uint32_t p = ((const std::uint16_t*)row)[x];
                                const std::uint32_t a = (d.Format == D3DFMT_X1R5G5B5 || (p & 0x8000u)) ? 255u : 0u;
                                c = (a << 24) | ((((p >> 10) & 31u) * 255u / 31u) << 16) | ((((p >> 5) & 31u) * 255u / 31u) << 8) | ((p & 31u) * 255u / 31u); break; }
                            case D3DFMT_R5G6B5: { const std::uint32_t p = ((const std::uint16_t*)row)[x];
                                c = 0xFF000000u | ((((p >> 11) & 31u) * 255u / 31u) << 16) | ((((p >> 5) & 63u) * 255u / 63u) << 8) | ((p & 31u) * 255u / 31u); break; }
                            case D3DFMT_A8: c = (std::uint32_t)row[x] << 24 | 0x00FFFFFFu; break;
                            case D3DFMT_L8: c = 0xFF000000u | row[x] * 0x010101u; break;
                            case D3DFMT_A8L8: { const std::uint16_t p = ((const std::uint16_t*)row)[x];
                                c = ((std::uint32_t)(p >> 8) << 24) | (p & 0xFFu) * 0x010101u; break; }
                            default: ok = false; c = 0; break;
                        }
                        if (!ok) { break; }
                        const std::uint8_t* b = (const std::uint8_t*)&c;   // little endian: B G R A
                        out.insert(out.end(), b, b + 4);
                    }
                }
            }
            tex->UnlockRect(lv);
            if (!ok) { return false; }
        }
        w32(20, dxt ? std::max(1u, (d0.Width + 3) / 4) * std::max(1u, (d0.Height + 3) / 4) * blockBytes : d0.Width * 4u);
        return true;
    }

    std::uint32_t uiTextureSlot(IDirect3DTexture9* tex) {
        if (!tex) { return 0; }
        auto it = g_uiTex.find(tex);
        if (it != g_uiTex.end()) {
            // The memo skips stageFirstSight, which is what stamps a slot's LRU age, so it stamps the
            // age itself: an unstamped UI slot reads as cold and the world's eviction frees it (the
            // HUD drew WHITE). A slot that no longer carries our name was evicted or recycled anyway
            // (a purge, an LRU wrap): forget it and stage the texture again below.
            const UiTex& u = it->second;
            // Morrowind wrote it since the snapshot (the local map is redrawn as the player walks, a video
            // tile every video frame): read it again, into the same slot (below).
            const bool fresh = proxyTexWriteSerial(tex) == u.serial;
            if (!u.slot && fresh) { return 0; }
            if (!fresh) {
                static std::uint32_t s_reread = 0;
                if (s_reread++ < 32) {
                    LOG::logline(">> [hostui-tex] %p rewritten (serial %u -> %u): re-read", (void*)tex, u.serial,
                                 proxyTexWriteSerial(tex));
                }
            }
            if (fresh) {
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                if (u.slot < g_slotName.size() && g_slotName[u.slot] == u.name) {
                    g_slotLastUsed[u.slot] = g_frame;
                    return u.slot;
                }
            } else if (u.slot) {
                // REWRITTEN: re-upload into the SAME slot (the host retires the old texture once no frame in flight
                // names it). A new name per rewrite took a new slot each time and left the old one to age out, but
                // the age (g_frame) only moves on world frames: MW's intro video (a mosaic of ~20 dynamic tiles,
                // rewritten every video frame, all in UI-only frames) used up the slot range in ~15 s, and the LRU
                // then recycled slots still in use: the video went "tiled and zoomed in".
                std::vector<std::uint8_t> dds;
                if (buildUiDds(tex, dds)) {
                    std::lock_guard<std::mutex> lk(g_texResidencyMx);
                    if (u.slot < g_slotName.size() && g_slotName[u.slot] == u.name) {
                        const IPC::TexUploadWire hdr{ u.slot | IPC::kTexUploadData | coldBit(u.slot),
                                                      (std::uint32_t)dds.size(), 0u };
                        if (stageTexUpload(hdr, dds.data(), (unsigned)dds.size())) {
                            g_slotLastUsed[u.slot] = g_frame;
                            g_slotBytes[u.slot] = (std::uint32_t)dds.size();
                            it->second.serial = proxyTexWriteSerial(tex);
                            return u.slot;
                        }
                    }
                }
            }
            it->first->Release();
            g_uiTex.erase(it);
        }
        if (g_uiTex.size() >= 4096) {
            // Bound what the refs keep alive. Every entry re-uploads on next sight (a new name).
            for (auto& kv : g_uiTex) { kv.first->Release(); }
            g_uiTex.clear();
        }
        D3DSURFACE_DESC d = {};
        tex->GetLevelDesc(0, &d);
        std::uint32_t slot = 0;
        const std::uint32_t serial = proxyTexWriteSerial(tex);
        std::vector<std::uint8_t> dds;
        std::string staged;
        // Render targets too (P3.0): the map's fog of war (64x64) and the inventory doll are textures MW draws into.
        // They are re-read when MW draws into them again (the write serial: MGEProxyDevice::SetRenderTarget).
        if (buildUiDds(tex, dds)) {
            char name[64];
            std::snprintf(name, sizeof(name), "@ui/%p/%u", (void*)tex, ++g_uiTexSerial);
            FirstSightBytes r;
            r.size = (unsigned)dds.size();
            r.data = std::malloc(r.size);
            if (r.data) {
                std::memcpy(r.data, dds.data(), r.size);
                r.found = true;
                slot = stageFirstSight(name, r, /*dataTexture=*/true, /*quietMiss=*/false);
                staged = name;
            }
        } else if (g_uiRejects++ < 16) {
            LOG::logline("!! [hostui] texture %p %ux%u fmt=0x%X usage=0x%X pool=%u not readable — white",
                         (void*)tex, d.Width, d.Height, (unsigned)d.Format, (unsigned)d.Usage, (unsigned)d.Pool);
        }
        tex->AddRef();
        {
            static std::uint32_t s_texDiag = 0;
            static const bool s_dumpTex = [] { char v[4] = {}; return GetEnvironmentVariableA("MGE_HOSTUI_DUMPTEX", v, sizeof(v)) > 0 && v[0] == '1'; }();
            if (s_dumpTex && slot && !dds.empty()) {   // diagnostic: the exact DDS the host was given
                char path[160];
                std::snprintf(path, sizeof(path), "C:\\mgem\\agentscratch\\uitex\\%u_%ux%u.dds", slot, d.Width, d.Height);
                if (FILE* f = std::fopen(path, "wb")) { std::fwrite(dds.data(), 1, dds.size(), f); std::fclose(f); }
            }
            if (s_texDiag++ < 400) {
                LOG::logline(">> [hostui-tex] %p %ux%u fmt=0x%X usage=0x%X pool=%u serial=%u -> slot %u",
                             (void*)tex, d.Width, d.Height, (unsigned)d.Format, (unsigned)d.Usage, (unsigned)d.Pool,
                             serial, slot);
            }
        }
        g_uiTex.emplace(tex, UiTex{ slot, std::move(staged), serial });
        return slot;
    }

    DWORD g_uiTexAddr[2][2] = { { D3DTADDRESS_WRAP, D3DTADDRESS_WRAP }, { D3DTADDRESS_WRAP, D3DTADDRESS_WRAP } };
    void noteUiTexAddress(unsigned stage, bool v, unsigned mode) {
        if (stage < 2) { g_uiTexAddr[stage][v ? 1 : 0] = mode; }
    }
    struct UiViewport { unsigned x = 0, y = 0, w = 0, h = 0; float minZ = 0.0f, maxZ = 1.0f; } g_uiVp;
    void noteUiViewport(unsigned x, unsigned y, unsigned w, unsigned h, float minZ, float maxZ) {
        g_uiVp.x = x; g_uiVp.y = y; g_uiVp.w = w; g_uiVp.h = h; g_uiVp.minZ = minZ; g_uiVp.maxZ = maxZ;
    }
    D3DMATRIX g_uiTexMatrix[2] = {};
    void noteUiTexMatrix(unsigned stage, const D3DMATRIX* m) {
        if (stage < 2 && m) { g_uiTexMatrix[stage] = *m; }
    }
    // A 2D texture transform (D3DTTFF_COUNT2): (u, v, 1) times the matrix, translation in the third row, the layout
    // fixed-function D3D uses for 2D coordinates. Returns false when the stage has no transform on.
    bool uiTexTransform(unsigned stage, DWORD flags, float& u, float& v) {
        if ((flags & ~D3DTTFF_PROJECTED) == D3DTTFF_DISABLE || stage >= 2) { return false; }
        const D3DMATRIX& m = g_uiTexMatrix[stage];
        const float tu = u * m._11 + v * m._21 + m._31;
        const float tv = u * m._12 + v * m._22 + m._32;
        u = tu; v = tv;
        return true;
    }
    // Clamp only when both axes clamp: MW's tiles set both; a half-clamped draw keeps today's wrap.
    bool uiStageClamps(unsigned stage) {
        return g_uiTexAddr[stage][0] == D3DTADDRESS_CLAMP && g_uiTexAddr[stage][1] == D3DTADDRESS_CLAMP;
    }

    // One UI draw's geometry, whatever call MW made (P3.5): DrawIndexedPrimitive from buffers, DrawPrimitive, and the
    // user-pointer DrawPrimitiveUP / DrawIndexedPrimitiveUP the main menu, loading screens, cursor and videos use.
    struct UiSrc {
        const BYTE*      verts = nullptr;     // vertex 0 of the draw's index space
        UINT             stride = 0;
        UINT             minIndex = 0, vertCount = 0;   // the vertex range the draw references
        const void*      idx = nullptr;       // null = not indexed: element e is vertex minIndex + e
        bool             is16 = true;
        UINT             startIndex = 0;
        D3DPRIMITIVETYPE prim = D3DPT_TRIANGLELIST;
        UINT             primCount = 0;
        const char*      call = "DIP";
    };
    // Vertices a non-indexed draw of `primCount` primitives reads.
    UINT uiPrimVerts(D3DPRIMITIVETYPE prim, UINT primCount) {
        switch (prim) {
            case D3DPT_TRIANGLELIST:  return primCount * 3;
            case D3DPT_TRIANGLESTRIP: case D3DPT_TRIANGLEFAN: return primCount ? primCount + 2 : 0;
            default: return 0;
        }
    }

    void captureUiCore(const RenderedState* rs, const FragmentState* frs, const LightState* lrs,
                       const D3DMATRIX* proj, const UiSrc& src) {
        auto reject = [&](const char* why) {
            if (g_uiRejects++ < 48) {
                LOG::logline("!! [hostui] draw dropped (%s): %s prim=%d fvf=0x%X vc=%u tri=%u blend=%u(%u,%u)", why, src.call,
                             (int)src.prim, (unsigned)rs->fvf, src.vertCount, src.primCount,
                             (unsigned)rs->blendEnable, (unsigned)rs->srcBlend, (unsigned)rs->destBlend);
            }
        };
        if (src.prim != D3DPT_TRIANGLELIST && src.prim != D3DPT_TRIANGLESTRIP && src.prim != D3DPT_TRIANGLEFAN) {
            reject("primtype"); return;
        }
        if (!src.verts || src.stride == 0) { reject("no vertices"); return; }
        const DWORD posType = rs->fvf & D3DFVF_POSITION_MASK;
        const bool rhw = posType == D3DFVF_XYZRHW;   // pre-transformed screen pixels: no matrices, no lighting
        if (posType != D3DFVF_XYZ && !rhw) { reject("fvf"); return; }
        if (src.vertCount == 0 || src.primCount == 0) { return; }
        const std::uint32_t idxCount = src.primCount * 3;
        if (g_uiIn.size() + src.vertCount > IPC::kMaxUiVerts || g_uiInIdx.size() + idxCount > IPC::kMaxUiIndices) {
            reject("cap"); return;
        }
        {
            static std::uint32_t s_callDiag = 0;
            if (src.idx == nullptr || src.prim != D3DPT_TRIANGLELIST || rhw) {
                if (s_callDiag++ < 24) {
                    LOG::logline(">> [hostui] %s draw: prim=%d fvf=0x%X stride=%u verts=%u tris=%u%s", src.call, (int)src.prim,
                                 (unsigned)rs->fvf, src.stride, src.vertCount, src.primCount, rhw ? " (XYZRHW)" : "");
                }
            }
        }
        if (rs->blendEnable && !(rs->srcBlend == D3DBLEND_SRCALPHA && rs->destBlend == D3DBLEND_INVSRCALPHA)) {
            reject("blend (drawn as SRCALPHA/INVSRCALPHA)");
        }

        // Stage 0 ops -> mode bits.
        const std::uint32_t slot = uiTextureSlot(rs->texture);
        const auto& st = frs->stage[0];
        std::uint32_t mode = slot & 0xFFFFu;
        auto opBits = [&](BYTE op, BYTE a1, BYTE a2, std::uint32_t texOnly, std::uint32_t diffOnly) -> std::uint32_t {
            if (!rs->texture || op == D3DTOP_DISABLE) { return diffOnly; }
            if (op == D3DTOP_SELECTARG1 || op == D3DTOP_SELECTARG2) {
                const BYTE arg = (op == D3DTOP_SELECTARG1 ? a1 : a2) & D3DTA_SELECTMASK;
                return arg == D3DTA_TEXTURE ? texOnly : diffOnly;
            }
            return 0u;   // MODULATE (and anything unmodelled)
        };
        mode |= opBits(st.colorOp, st.colorArg1, st.colorArg2, IPC::kUiColorTexOnly, IPC::kUiColorDiffOnly);
        mode |= opBits(st.alphaOp, st.alphaArg1, st.alphaArg2, IPC::kUiAlphaTexOnly, IPC::kUiAlphaDiffOnly);
        if (!rs->blendEnable) { mode |= IPC::kUiOpaque; }
        if (rs->alphaTest) { mode |= IPC::kUiAlphaTest | ((std::uint32_t)rs->alphaRef << 24); }
        if (uiStageClamps(0)) { mode |= IPC::kUiClamp; }
        // Depth-tested 3D inside the UI (the race menu's head): without depth its back faces drew over its front.
        if (rs->zEnable && rs->zFunc != D3DCMP_ALWAYS && !rhw) { mode |= IPC::kUiDepth; }
        std::uint32_t pad = (rs->zEnable && rs->zWrite && !rhw) ? IPC::kUiPadZWrite : 0u;
        // Its viewport: MW draws it into a sub-rectangle of the back buffer; the host's UI pass covers the whole screen.
        const bool vpSub = !rhw && g_bbW && g_bbH && g_uiVp.w && g_uiVp.h
                        && (g_uiVp.x != 0 || g_uiVp.y != 0 || g_uiVp.w != g_bbW || g_uiVp.h != g_bbH
                            || g_uiVp.minZ != 0.0f || g_uiVp.maxZ != 1.0f);
        if (vpSub) {
            // D3D clips a draw to its viewport: the host scissors it to the same rect (pad = 1-based rect index).
            const std::uint16_t r[4] = { (std::uint16_t)g_uiVp.x, (std::uint16_t)g_uiVp.y,
                                         (std::uint16_t)g_uiVp.w, (std::uint16_t)g_uiVp.h };
            const std::size_t n = g_uiInRects.size() / 4;
            std::size_t found = n;
            for (std::size_t k = n; k-- > 0;) {
                if (std::memcmp(&g_uiInRects[k * 4], r, sizeof(r)) == 0) { found = k; break; }
            }
            if (found == n && n < IPC::kMaxUiRects) { g_uiInRects.insert(g_uiInRects.end(), r, r + 4); }
            if (found < IPC::kMaxUiRects) { pad |= (std::uint32_t)(found + 1); }
        }
        {
            static std::uint32_t s_vpDiag = 0;
            if ((vpSub || (pad & IPC::kUiPadZWrite)) && s_vpDiag++ < 16) {
                LOG::logline(">> [hostui] 3D UI draw: viewport %u,%u %ux%u z %.2f..%.2f (bb %ux%u) depth=%u zw=%u cull=%u verts=%u",
                             g_uiVp.x, g_uiVp.y, g_uiVp.w, g_uiVp.h, g_uiVp.minZ, g_uiVp.maxZ, g_bbW, g_bbH,
                             (mode & IPC::kUiDepth) ? 1u : 0u, (unsigned)rs->zWrite, (unsigned)rs->cullMode, src.vertCount);
            }
        }

        // Stage 1 (the map menu's fog of war): MODULATE by its texture, or a pass-through of CURRENT. Anything
        // else is logged and left out, which is what the replay did for every stage-1 op before.
        std::uint32_t mode1 = 0, uvSet1 = 0;
        {
            const auto& s1 = frs->stage[1];
            IDirect3DTexture9* t1 = rs->stageTexture[1];
            auto isMod = [](BYTE op, BYTE a1, BYTE a2) {
                const BYTE x = a1 & D3DTA_SELECTMASK, y = a2 & D3DTA_SELECTMASK;
                return op == D3DTOP_MODULATE && ((x == D3DTA_TEXTURE && y == D3DTA_CURRENT) || (x == D3DTA_CURRENT && y == D3DTA_TEXTURE));
            };
            auto isPass = [](BYTE op, BYTE a1, BYTE a2) {
                return op == D3DTOP_DISABLE
                    || (op == D3DTOP_SELECTARG1 && (a1 & D3DTA_SELECTMASK) == D3DTA_CURRENT)
                    || (op == D3DTOP_SELECTARG2 && (a2 & D3DTA_SELECTMASK) == D3DTA_CURRENT);
            };
            if (s1.colorOp != D3DTOP_DISABLE && t1) {
                const bool cMod = isMod(s1.colorOp, s1.colorArg1, s1.colorArg2);
                const bool aMod = isMod(s1.alphaOp, s1.alphaArg1, s1.alphaArg2);
                const bool known = (cMod || isPass(s1.colorOp, s1.colorArg1, s1.colorArg2))
                                && (aMod || isPass(s1.alphaOp, s1.alphaArg1, s1.alphaArg2))
                                && (s1.texcoordIndex >> 16) == 0;
                static std::uint32_t s_s1diag = 0;
                if (s_s1diag++ < 16) {
                    D3DSURFACE_DESC d1 = {};
                    t1->GetLevelDesc(0, &d1);
                    LOG::logline(">> [hostui] stage-1 draw: tex %ux%u fmt=0x%X usage=0x%X op=%u(%u,%u) aop=%u(%u,%u) tci=%u "
                                 "ttff=%u addr0=%u/%u addr1=%u/%u fvf=0x%X -> %s", d1.Width, d1.Height, (unsigned)d1.Format,
                                 (unsigned)d1.Usage, s1.colorOp, s1.colorArg1, s1.colorArg2, s1.alphaOp, s1.alphaArg1,
                                 s1.alphaArg2, (unsigned)s1.texcoordIndex, (unsigned)s1.texTransformFlags, (unsigned)g_uiTexAddr[0][0],
                                 (unsigned)g_uiTexAddr[0][1], (unsigned)g_uiTexAddr[1][0], (unsigned)g_uiTexAddr[1][1],
                                 (unsigned)rs->fvf, known ? "replayed" : "UNMODELLED, left out");
                }
                if (known && (cMod || aMod)) {
                    mode1 = uiTextureSlot(t1) & 0xFFFFu;
                    if (mode1) {
                        if (cMod) { mode1 |= IPC::kUi1ColorMod; }
                        if (aMod) { mode1 |= IPC::kUi1AlphaMod; }
                        if (uiStageClamps(1)) { mode1 |= IPC::kUi1Clamp; }
                        uvSet1 = s1.texcoordIndex & 0xFFFFu;
                    }
                }
            }
        }

        // world x view x proj (D3DX row vectors: v * M).
        D3DXMATRIX wvp;
        D3DXMatrixMultiply(&wvp, &rs->worldViewTransforms[0], (const D3DXMATRIX*)proj);
        const D3DXMATRIX& world = rs->worldTransforms[0];
        // D3D9 -> D3D10+ rasterisation: D3D9 puts pixel i's centre at i, D3D10+ at i + 0.5, so a D3D9 position x draws
        // where D3D10+ draws x + 0.5: half a pixel RIGHT and DOWN (+hx, -hy in NDC). The opposite sign (12-16) drew the
        // whole UI one pixel up-left and left the last column and row uncovered (a loading screen's right/bottom edge).
        const float hx = g_bbW ? 1.0f / (float)g_bbW : 0.0f, hy = g_bbH ? 1.0f / (float)g_bbH : 0.0f;

        const UINT stride = src.stride;
        UINT off = rhw ? 16u : 12u;
        const bool hasNorm = (rs->fvf & D3DFVF_NORMAL) != 0;  const UINT normOff = off; if (hasNorm) off += 12;
        if (rs->fvf & D3DFVF_PSIZE) off += 4;
        const bool hasCol = (rs->fvf & D3DFVF_DIFFUSE) != 0;  const UINT colOff = off; if (hasCol) off += 4;
        if (rs->fvf & D3DFVF_SPECULAR) off += 4;
        const UINT nUV = (rs->fvf & D3DFVF_TEXCOUNT_MASK) >> D3DFVF_TEXCOUNT_SHIFT;
        const bool hasUV = nUV >= 1;  const UINT uvOff = off;
        // Stage 1's UV set (2D sets: MW's FVFs declare no TEXCOORDSIZE bits); a set the vertex lacks falls back to 0.
        const UINT uv1Off = uvOff + 8u * (uvSet1 < nUV ? uvSet1 : 0u);

        const FragmentState::Material& m = frs->material;
        const std::size_t vBase = g_uiIn.size();
        for (UINT j = 0; j < src.vertCount; ++j) {
            const BYTE* v = src.verts + (size_t)(src.minIndex + j) * stride;
            IPC::UiVertexWire o;
            const D3DXVECTOR3 p(((const float*)v)[0], ((const float*)v)[1], ((const float*)v)[2]);   // object space (XYZ)
            if (rhw) {
                // Screen pixels with D3D9's integer pixel centres -> clip space, the same half-pixel shift the XYZ path
                // applies (hx, hy are one pixel's half-width in NDC). w = 1/rhw keeps the interpolation perspective.
                const float* f = (const float*)v;
                const float w = (f[3] != 0.0f) ? 1.0f / f[3] : 1.0f;
                const float nx = (g_bbW ? f[0] * 2.0f / (float)g_bbW : 0.0f) - 1.0f + hx;
                const float ny = 1.0f - (g_bbH ? f[1] * 2.0f / (float)g_bbH : 0.0f) - hy;
                o.x = nx * w; o.y = ny * w; o.z = f[2] * w; o.w = w;
            } else {
                D3DXVECTOR4 c4;
                D3DXVec3Transform(&c4, &p, &wvp);
                if (vpSub) {
                    // Viewport rect -> full screen, in clip space (w kept): px = vpX + (ndc+1)/2 vpW, ndc' = 2px/W - 1.
                    const float W = (float)g_bbW, H = (float)g_bbH;
                    const float x = c4.x, y = c4.y, z = c4.z, w = c4.w;
                    c4.x = (2.0f * (float)g_uiVp.x * w + (x + w) * (float)g_uiVp.w) / W - w;
                    c4.y = w - (2.0f * (float)g_uiVp.y * w + (w - y) * (float)g_uiVp.h) / H;
                    c4.z = g_uiVp.minZ * w + z * (g_uiVp.maxZ - g_uiVp.minZ);
                }
                o.x = c4.x + c4.w * hx; o.y = c4.y - c4.w * hy; o.z = c4.z; o.w = c4.w;   // D3D9 half pixel
            }
            const std::uint32_t vc = hasCol ? *(const std::uint32_t*)(v + colOff) : 0xFFFFFFFFu;
            if (rs->useLighting && !rhw) {
                const float vr = ((vc >> 16) & 255u) / 255.0f, vg = ((vc >> 8) & 255u) / 255.0f, vb = (vc & 255u) / 255.0f,
                            va = (vc >> 24) / 255.0f;
                // A material source names the vertex colour only when D3DRS_COLORVERTEX is on.
                const bool cv   = hasCol && rs->colorVertex;
                const bool difV = cv && rs->matSrcDiffuse == D3DMCS_COLOR1;
                const bool emiV = cv && rs->matSrcEmissive == D3DMCS_COLOR1;
                const bool ambV = cv && rs->matSrcAmbient == D3DMCS_COLOR1;
                const float dr = difV ? vr : m.diffuse.r, dg = difV ? vg : m.diffuse.g, db = difV ? vb : m.diffuse.b,
                            da = difV ? va : m.diffuse.a;
                const float ar = ambV ? vr : m.ambient.r, ag = ambV ? vg : m.ambient.g, ab = ambV ? vb : m.ambient.b;
                float r = (emiV ? vr : m.emissive.r) + ar * lrs->deviceAmbient.r;
                float g = (emiV ? vg : m.emissive.g) + ag * lrs->deviceAmbient.g;
                float b = (emiV ? vb : m.emissive.b) + ab * lrs->deviceAmbient.b;
                if (hasNorm && !lrs->active.empty()) {
                    D3DXVECTOR3 n(((const float*)(v + normOff))[0], ((const float*)(v + normOff))[1], ((const float*)(v + normOff))[2]);
                    D3DXVec3TransformNormal(&n, &n, &world);
                    D3DXVec3Normalize(&n, &n);
                    D3DXVECTOR3 wp;
                    D3DXVec3TransformCoord(&wp, &p, &world);
                    for (DWORD li : lrs->active) {
                        auto lit = lrs->lights.find(li);
                        if (lit == lrs->lights.end()) { continue; }
                        const LightState::Light& L = lit->second;
                        D3DXVECTOR3 ld; float att = 1.0f;
                        if (L.type == D3DLIGHT_DIRECTIONAL) {
                            ld = -*(const D3DXVECTOR3*)&L.position;
                            r += ar * L.ambient.x; g += ag * L.ambient.y; b += ab * L.ambient.z;
                        } else {
                            ld = *(const D3DXVECTOR3*)&L.position - wp;
                            const float dist = D3DXVec3Length(&ld);
                            if (dist > 0.0f) { ld /= dist; }
                            const float den = L.falloff.x + L.falloff.y * dist + L.falloff.z * dist * dist;
                            att = den > 0.0f ? 1.0f / den : 1.0f;
                        }
                        const float nl = std::max(0.0f, D3DXVec3Dot(&n, &ld)) * att;
                        r += dr * L.diffuse.r * nl; g += dg * L.diffuse.g * nl; b += db * L.diffuse.b * nl;
                    }
                }
                auto u8 = [](float x) { return (std::uint32_t)(std::min(1.0f, std::max(0.0f, x)) * 255.0f + 0.5f); };
                o.color = (u8(da) << 24) | (u8(r) << 16) | (u8(g) << 8) | u8(b);
            } else {
                o.color = vc;
            }
            if (hasUV) { o.u = ((const float*)(v + uvOff))[0]; o.v = ((const float*)(v + uvOff))[1]; }
            else { o.u = 0.0f; o.v = 0.0f; }
            o.texMode = mode;
            if (mode1 && hasUV) { o.u1 = ((const float*)(v + uv1Off))[0]; o.v1 = ((const float*)(v + uv1Off))[1]; }
            else { o.u1 = o.u; o.v1 = o.v; }
            // Texture transforms (P3.5: MW's video is a mosaic of power-of-two tiles; untransformed UVs showed it
            // zoomed in and tiled).
            if (hasUV) {
                const bool t0 = uiTexTransform(0, frs->stage[0].texTransformFlags, o.u, o.v);
                if (mode1) { uiTexTransform(1, frs->stage[1].texTransformFlags, o.u1, o.v1); }
                static std::uint32_t s_ttDiag = 0;
                if (t0 && j == 0 && s_ttDiag++ < 12) {
                    const D3DMATRIX& tm = g_uiTexMatrix[0];
                    LOG::logline(">> [hostui] stage-0 texture transform: flags=%u tci=0x%X m=[%.3f %.3f | %.3f %.3f | %.3f %.3f | %.3f %.3f]"
                                 " uv0 -> (%.3f, %.3f)", (unsigned)frs->stage[0].texTransformFlags,
                                 (unsigned)frs->stage[0].texcoordIndex, tm._11, tm._12, tm._21, tm._22, tm._31, tm._32,
                                 tm._41, tm._42, o.u, o.v);
                }
            }
            o.texMode1 = hasUV ? mode1 : 0u;
            o.pad = pad;
            g_uiIn.push_back(o);
        }
        {
            // [hostui-diag] the inputs of the colour, for the first draws of the session.
            static std::uint32_t s_diag = 0;
            if (s_diag < 24 && src.vertCount > 0) {
                ++s_diag;
                const IPC::UiVertexWire& o0 = g_uiIn[vBase];
                LOG::logline(">> [hostui-diag] slot=%u mode=0x%08X lit=%u srcD=%u srcE=%u srcA=%u cv=%u fvf=0x%X matD=(%.2f,%.2f,%.2f,%.2f) "
                             "matA=(%.2f,%.2f,%.2f) matE=(%.2f,%.2f,%.2f) amb=(%.2f,%.2f,%.2f) lights=%zu ops=%u/%u args=%u,%u "
                             "v0 clip=(%.3f,%.3f,%.3f,%.3f) col=0x%08X uv=(%.3f,%.3f)",
                             slot, mode, (unsigned)rs->useLighting, (unsigned)rs->matSrcDiffuse, (unsigned)rs->matSrcEmissive,
                             (unsigned)rs->matSrcAmbient, (unsigned)rs->colorVertex,
                             (unsigned)rs->fvf, m.diffuse.r, m.diffuse.g, m.diffuse.b, m.diffuse.a,
                             m.ambient.r, m.ambient.g, m.ambient.b, m.emissive.r, m.emissive.g, m.emissive.b,
                             lrs->deviceAmbient.r, lrs->deviceAmbient.g, lrs->deviceAmbient.b, lrs->active.size(),
                             (unsigned)st.colorOp, (unsigned)st.alphaOp, (unsigned)st.colorArg1, (unsigned)st.colorArg2,
                             o0.x, o0.y, o0.z, o0.w, o0.color, o0.u, o0.v);
            }
        }
        // A blended draw whose alpha comes from the vertex colour and is 0 at every vertex changes no
        // pixel (SRCALPHA / INVSRCALPHA with a = 0): Morrowind's full-screen fader sits at alpha 0 in
        // play, and drawn anyway it was ~0.1 ms of blending at 2560x1600. Dropped here, uploaded never.
        if (!(mode & IPC::kUiOpaque) && !(mode & IPC::kUiAlphaTexOnly)) {
            bool allZero = true;
            for (std::size_t j = vBase; j < g_uiIn.size() && allZero; ++j) { allZero = (g_uiIn[j].color >> 24) == 0u; }
            if (allZero) {
                g_uiIn.resize(vBase);
                static std::uint32_t s_skips = 0;
                if (s_skips++ < 4) {
                    LOG::logline(">> [hostui] alpha-0 draw skipped (%u verts, %u tris)", src.vertCount, src.primCount);
                }
                return;
            }
        }
        bool bad = false;
        const std::size_t iBase = g_uiInIdx.size();
        for (UINT i = 0; i < idxCount; ++i) {
            // Corner i of the triangle list -> element of MW's topology (the UI pipeline culls nothing, so a strip's
            // alternating winding needs no flip).
            const UINT k = i / 3, c = i % 3;
            const UINT e = (src.prim == D3DPT_TRIANGLELIST) ? i
                         : (src.prim == D3DPT_TRIANGLESTRIP) ? k + c
                         : (c == 0 ? 0u : k + c);   // fan
            const UINT raw = !src.idx ? src.minIndex + e
                           : src.is16 ? ((const WORD*)src.idx)[src.startIndex + e] : ((const DWORD*)src.idx)[src.startIndex + e];
            const long rel = (long)raw - (long)src.minIndex;
            const long abs = rel + (long)vBase;
            if (rel < 0 || rel >= (long)src.vertCount || abs > 0xFFFF) { bad = true; break; }
            g_uiInIdx.push_back((std::uint16_t)abs);
        }
        if (bad) { g_uiIn.resize(vBase); g_uiInIdx.resize(iBase); reject("index range"); }
    }

    void captureUiDraw(const RenderedState* rs, const FragmentState* frs, const LightState* lrs,
                       const D3DMATRIX* proj) {
        const UiCapTimer uiCapTimer;
        if (!rs->vb || !rs->ib || rs->vbStride == 0) {
            if (g_uiRejects++ < 48) { LOG::logline("!! [hostui] draw dropped (no vb/ib): DIP"); }
            return;
        }
        void* pVerts = nullptr;
        if (FAILED(rs->vb->Lock(rs->vbOffset, 0, &pVerts, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) { return; }
        void* pIdx = nullptr;
        if (FAILED(rs->ib->Lock(0, 0, &pIdx, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) { rs->vb->Unlock(); return; }
        D3DINDEXBUFFER_DESC ibd; rs->ib->GetDesc(&ibd);
        UiSrc src;
        src.verts = (const BYTE*)pVerts + (size_t)rs->baseIndex * rs->vbStride;
        src.stride = rs->vbStride;
        src.minIndex = rs->minIndex; src.vertCount = rs->vertCount;
        src.idx = pIdx; src.is16 = (ibd.Format == D3DFMT_INDEX16); src.startIndex = rs->startIndex;
        src.prim = rs->primType; src.primCount = rs->primCount;
        captureUiCore(rs, frs, lrs, proj, src);
        rs->ib->Unlock();
        rs->vb->Unlock();
    }

    void captureUiDrawPrim(const RenderedState* rs, const FragmentState* frs, const LightState* lrs, const D3DMATRIX* proj,
                           D3DPRIMITIVETYPE prim, UINT startVertex, UINT primCount) {
        const UiCapTimer uiCapTimer;
        if (!rs->vb || rs->vbStride == 0) { return; }
        void* pVerts = nullptr;
        if (FAILED(rs->vb->Lock(rs->vbOffset, 0, &pVerts, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) { return; }
        UiSrc src;
        src.verts = (const BYTE*)pVerts; src.stride = rs->vbStride;
        src.minIndex = startVertex; src.vertCount = uiPrimVerts(prim, primCount);
        src.prim = prim; src.primCount = primCount; src.call = "DP";
        captureUiCore(rs, frs, lrs, proj, src);
        rs->vb->Unlock();
    }

    void captureUiDrawUP(const RenderedState* rs, const FragmentState* frs, const LightState* lrs, const D3DMATRIX* proj,
                         D3DPRIMITIVETYPE prim, UINT primCount, const void* verts, UINT stride) {
        const UiCapTimer uiCapTimer;
        UiSrc src;
        src.verts = (const BYTE*)verts; src.stride = stride;
        src.minIndex = 0; src.vertCount = uiPrimVerts(prim, primCount);
        src.prim = prim; src.primCount = primCount; src.call = "DPUP";
        captureUiCore(rs, frs, lrs, proj, src);
    }

    void captureUiDrawIndexedUP(const RenderedState* rs, const FragmentState* frs, const LightState* lrs,
                                const D3DMATRIX* proj, D3DPRIMITIVETYPE prim, UINT minIndex, UINT numVerts,
                                UINT primCount, const void* idx, bool is16, const void* verts, UINT stride) {
        const UiCapTimer uiCapTimer;
        UiSrc src;
        src.verts = (const BYTE*)verts; src.stride = stride;
        src.minIndex = minIndex; src.vertCount = numVerts;
        src.idx = idx; src.is16 = is16;
        src.prim = prim; src.primCount = primCount; src.call = "DIPUP";
        captureUiCore(rs, frs, lrs, proj, src);
    }

    // Takes the backdrop out of Morrowind's captured interface: every run of a few triangles with one texture over half the
    // screen or more (a loading screen's splash, the main menu's picture). False = nothing else is left.
    // `gone` 0..255 = keep it instead, with that much of it dissolved (kUi1Dissolve).
    static bool dropBackdrop(const char* who, std::uint32_t& said, int gone = -1) {
        static std::vector<std::uint16_t> s_keep;
        s_keep.clear();
        const std::size_t n = g_uiReadyIdx.size() / 3u;
        const bool say = said < 6 && n;
        if (say) { ++said; }
        for (std::size_t t = 0; t < n; ) {
            const std::uint32_t slot = g_uiReady[g_uiReadyIdx[t * 3u]].texMode & 0xFFFFu;
            float x0 = 1.0f, y0 = 1.0f, x1 = -1.0f, y1 = -1.0f;
            std::size_t e = t;
            for (; e < n && (g_uiReady[g_uiReadyIdx[e * 3u]].texMode & 0xFFFFu) == slot; ++e) {
                for (int k = 0; k < 3; ++k) {
                    const IPC::UiVertexWire& v = g_uiReady[g_uiReadyIdx[e * 3u + k]];
                    const float w = v.w != 0.0f ? 1.0f / v.w : 1.0f, x = std::clamp(v.x * w, -1.0f, 1.0f), y = std::clamp(v.y * w, -1.0f, 1.0f);
                    x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
                }
            }
            const float part = 0.25f * std::max(0.0f, x1 - x0) * std::max(0.0f, y1 - y0);
            const bool backdrop = part >= 0.5f && e - t <= 16u, drop = backdrop && gone < 0;
            if (backdrop && gone > 0) {
                for (std::size_t i = t * 3u; i < e * 3u; ++i) {
                    IPC::UiVertexWire& v = g_uiReady[g_uiReadyIdx[i]];
                    v.texMode1 = (v.texMode1 & 0x00FFFFFFu) | IPC::kUi1Dissolve | ((std::uint32_t)gone << 24);
                }
            }
            if (say) { LOG::logline("   [%s] interface: slot %u, %zu triangles, %.0f%% of the screen%s", who, slot, e - t, 100.0f * part, drop ? " (left out)" : ""); }
            if (!drop) { s_keep.insert(s_keep.end(), g_uiReadyIdx.begin() + (std::ptrdiff_t)(t * 3u), g_uiReadyIdx.begin() + (std::ptrdiff_t)(e * 3u)); }
            t = e;
        }
        if (s_keep.empty()) { return false; }
        g_uiReadyIdx.swap(s_keep);
        return true;
    }

    // Morrowind's bar, its text and its message boxes over our loading screen: its interface as it drew it, less the splash.
    static void showLoadInterface() {
        static std::uint32_t s_said = 0;
        if (!dropBackdrop("loadscreen", s_said)) { return; }   // nothing but the splash: what is over the picture stays
        flushTextures();
        packUiList();
        D3D11Present::configureHost(g_hostHandle[0], g_hostHandle[1], g_fenceHandle, g_rw, g_rh);
        D3D11Present::waitAllCopies();
        if (g_client->renderUiOnlyBlocking(IPC::kUiClearNothing)) { D3D11Present::setLoadOverlay(true); }
    }

    // MAIN MENU VISTA (vista.h): one world frame of distant land alone, Morrowind's menu over it. Main thread, at the menu's
    // Present, with no world frame in flight. False = not shown, the plain menu goes out.
    static unsigned meshHash(const std::vector<std::uint8_t>& b) {
        unsigned h = 2166136261u;
        for (std::uint8_t x : b) { h = (h ^ x) * 16777619u; }
        return h;
    }
    static const Vista::View* s_vista = nullptr;
    static double s_vistaT0 = 0.0;
    // Seconds after it came up: it warms up unseen under the menu's own picture, which dissolves into the drawing; the colour
    // comes over the drawing from near to far; then it moves.
    constexpr double kVistaHidden = 1.5, kVistaInk = 4.5, kVistaColour = 6.5, kVistaFull = 13.0, kVistaAlive = 9.5;
    // Then the way back: the colour goes, then the drawing, and on the bare sheet the next view takes its place. Nothing stays on
    // the screen for long (burn-in); Morrowind's menu itself moves by a few pixels for the same reason.
    constexpr double kVistaUncolour = 5.0, kVistaRest = 1.0, kVistaUndraw = 2.0;
    constexpr double kVistaBlank = 0.76;   // `bare` from which no stroke is left; the page is empty for under half a second between two drawings
    static double s_vistaStay = 60.0;    // seconds in full colour; MGE_VISTA_STAY
    static bool s_vistaNext = false;     // not the menu's first one: it starts from the bare sheet, the menu's own picture is long gone
    static double s_vistaFirst = 0.0;    // when the first one came up
    static float s_vistaSeed = 0.0f;
    static double s_vistaMoved = 0.0;    // seconds the camera has been moving, in real time
    // A CLICK BESIDE THE MENU: this view goes and the next one comes, both faster. The timeline above runs faster meanwhile.
    static std::atomic<bool> s_vistaClick{ false };
    static bool s_vistaSeen = false;     // the last picture was a vista, with (nearly) nothing left of the menu's own over it
    static bool s_vistaRush = false;
    constexpr double kRushAway = 6.0, kRushHere = 2.5;
    void vistaClick() { s_vistaClick = true; }
    static double vistaEnd() { return kVistaFull + s_vistaStay + kVistaUncolour + kVistaRest + kVistaUndraw; }
    static std::unordered_map<std::string, std::uint32_t> s_vistaMesh;   // sky mesh file -> host slot
    struct SkyKept { std::vector<std::uint8_t> bytes; std::uint32_t vc, ic; };
    static std::unordered_map<std::uint32_t, SkyKept> s_skyKept;         // geometry key -> its upload
    static const bool s_vistaDir = GetFileAttributesA("mge3\\vistas") != INVALID_FILE_ATTRIBUTES;

    void keepSkyMesh(std::uint32_t key, const void* verts, std::uint32_t vc, const std::uint16_t* indices, std::uint32_t ic) {
        if (!s_vistaDir) { return; }
        SkyKept& k = s_skyKept[key];
        k.vc = vc; k.ic = ic;
        k.bytes.resize(vc * sizeof(IPC::GeomVertexWire) + ic * 2u);
        std::memcpy(k.bytes.data(), verts, vc * sizeof(IPC::GeomVertexWire));
        std::memcpy(k.bytes.data() + vc * sizeof(IPC::GeomVertexWire), indices, ic * 2u);
    }

    // A vista's sky mesh on the host, uploaded once; 0xFFFFFFFF = no such file.
    static std::uint32_t vistaMeshSlot(const std::string& name) {
        const auto it = s_vistaMesh.find(name);
        if (it != s_vistaMesh.end()) { return it->second; }
        std::uint32_t slot = 0xFFFFFFFFu, n[2] = {};
        if (FILE* f = std::fopen(name.c_str(), "rb")) {
            if (std::fread(n, 4, 2, f) == 2 && n[0] && n[1] && n[0] < 65536u && n[1] < 400000u) {
                std::vector<std::uint8_t> b(n[0] * sizeof(IPC::GeomVertexWire) + n[1] * 2u);
                if (std::fread(b.data(), 1, b.size(), f) == b.size()) {
                    slot = g_nextSlot++;
                    IPC::GeomPartWire hdr = {};
                    hdr.slot = slot; hdr.revisionID = 1; hdr.vertexCount = n[0]; hdr.indexCount = n[1];
                    const std::size_t at = g_pendingBlob.size();
                    g_pendingBlob.resize(at + sizeof(hdr) + b.size());
                    std::memcpy(g_pendingBlob.data() + at, &hdr, sizeof(hdr));
                    std::memcpy(g_pendingBlob.data() + at + sizeof(hdr), b.data(), b.size());
                    ++g_pendingParts;
                }
            }
            std::fclose(f);
        }
        if (slot == 0xFFFFFFFFu) { LOG::logline("!! [vista] no sky mesh %s", name.c_str()); }
        s_vistaMesh.emplace(name, slot);
        return slot;
    }

    // The vista is over: its sky meshes go with the next geometry flush.
    static void vistaRelease() {
        for (const auto& m : s_vistaMesh) { if (m.second != 0xFFFFFFFFu) { g_pendingReleaseSlots.push_back(m.second); } }
        if (s_vista) { LOG::logline(">> [vista] over, %zu sky meshes let go", s_vistaMesh.size()); }
        s_vistaMesh.clear();
        s_vista = nullptr;
    }

    // Morrowind's sky as saved, for this frame's camera; clouds drift on. Returns the item count, the list is in g_skyVec.
    static std::uint32_t vistaSky(const Vista::View& v, double alive) {
        static std::vector<IPC::SkyDrawWire> s_items;
        s_items.clear();
        for (const Vista::View::Sky& s : v.sky) {
            IPC::SkyDrawWire d = s.draw;
            d.slot = vistaMeshSlot(s.mesh);
            if (d.slot == 0xFFFFFFFFu) { continue; }
            d.texIndex = s.texture.empty() ? 0u : resolveTextureSlot(s.texture.c_str());
            if (d.skyClass == IPC::kSkyClassCloud) { d.uvOffset[1] += (float)(alive * 0.003 * v.weather.cloudsSpeed); }
            if (d.isSunDisc) {   // faces the camera
                const float* axis[3] = { v.right, v.up, v.fwd };
                for (int a = 0; a < 3; ++a) {
                    float* m = d.world + 4 * a;
                    const float len = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) * (a == 2 ? -1.0f : 1.0f);
                    for (int i = 0; i < 3; ++i) { m[i] = axis[a][i] * len; }
                }
            }
            s_items.push_back(d);
        }
        flushGeometry();
        if (!s_items.empty()) { g_skyVec->assign_bytes(s_items.data(), (std::uint32_t)(s_items.size() * sizeof(IPC::SkyDrawWire))); }
        return (std::uint32_t)s_items.size();
    }

    // How far the menu is hidden, 0..1: nobody touched it for a while (nothing in it changed: the cursor is a part of it). Any
    // change brings it back at once. Not while something else than the bare menu is open (Options, the list of saved games).
    static float menuHidden(double t) {
        constexpr double kIdle = 15.0, kAway = 2.0, kBack = 0.25;
        static std::uint64_t s_last = 0;
        static std::size_t s_bare = 0;
        static double s_touched = 0.0, s_then = 0.0;
        static float s_hidden = 0.0f;
        std::uint64_t h = g_uiReadyIdx.size();
        for (std::uint16_t i : g_uiReadyIdx) {
            std::uint32_t w[3] = { g_uiReady[i].color, 0, 0 };
            std::memcpy(&w[1], &g_uiReady[i].x, 8);
            for (std::uint32_t x : w) { h = (h ^ x) * 1099511628211ull; }
        }
        const double now = nowMs() * 0.001, dt = std::min(0.1, now - s_then);
        s_then = now;
        if (!s_vistaNext && t < kVistaAlive) { s_bare = g_uiReadyIdx.size(); s_touched = now; }
        if (h != s_last || g_uiReadyIdx.size() > s_bare + 24) { s_last = h; s_touched = now; }
        const bool hide = now - s_touched > kIdle;
        static bool s_was = false;
        if (hide != s_was) { s_was = hide; LOG::logline(">> [vista] menu %s", hide ? "hidden" : "back"); }
        return s_hidden = std::clamp(s_hidden + (float)(hide ? dt / kAway : -dt / kBack), 0.0f, 1.0f);
    }

    // Nothing of a menu lies under the cursor (the last thing drawn; its tip is the upper left corner).
    static bool clickOnNothing() {
        const std::size_t n = g_uiReadyIdx.size();
        if (n < 6) { return true; }
        auto box = [](std::size_t from, std::size_t count, float (&b)[4]) {
            b[0] = b[1] = 1e9f; b[2] = b[3] = -1e9f;
            for (std::size_t i = from; i < from + count; ++i) {
                const IPC::UiVertexWire& u = g_uiReady[g_uiReadyIdx[i]];
                const float w = u.w != 0.0f ? u.w : 1.0f, x = u.x / w, y = u.y / w;
                b[0] = std::min(b[0], x); b[1] = std::min(b[1], y); b[2] = std::max(b[2], x); b[3] = std::max(b[3], y);
            }
        };
        float tip[4], b[4];
        box(n - 6, 6, tip);
        for (std::size_t i = 0; i + 9 <= n; i += 3) {
            box(i, 3, b);
            if (tip[0] >= b[0] && tip[0] <= b[2] && tip[3] >= b[1] && tip[3] <= b[3]) { return false; }
        }
        return true;
    }

    // From wherever the view is in its coming, to the same place in its going: the picture does not jump.
    static void vistaSkip(double t) {
        s_vistaRush = true;
        double back = t - kVistaFull - s_vistaStay;
        if (back >= 0.0) { return; }
        const double colour = std::clamp((t - kVistaColour) / (kVistaFull - kVistaColour), 0.0, 1.0);
        const double undrawn = s_vistaNext ? std::clamp(1.0 - (t - kVistaHidden) / (kVistaInk - kVistaHidden), 0.0, 1.0) : 0.0;
        back = undrawn > 0.0 ? kVistaUncolour + kVistaRest + undrawn * kVistaUndraw : (1.0 - colour) * kVistaUncolour;
        s_vistaT0 = nowMs() - 1000.0 * (kVistaFull + s_vistaStay + back);
    }

    static bool vistaFrame() {
        static double s_then = 0.0;
        const double now = nowMs(), dt = std::clamp((now - s_then) * 0.001, 0.0, 0.25);
        s_then = now;
        if (s_vistaRush) {
            const double r = (now - s_vistaT0) * 0.001, back = r - kVistaFull - s_vistaStay;
            if (r >= kVistaFull && back < 0.0) { s_vistaRush = false; }   // all here
            else { s_vistaT0 -= 1000.0 * dt * ((back >= 0.0 ? kRushAway : kRushHere) - 1.0); }
        }
        double t = (now - s_vistaT0) * 0.001;
        if (t >= kVistaAlive) { s_vistaMoved += dt; }
        double alive = s_vistaMoved;
        alive = alive < 4.0 ? alive * alive / 8.0 : alive - 2.0;   // starts from rest
        Vista::View v;
        float vp[16];
        const float aspect = (float)g_rw / (float)std::max(1u, (unsigned)g_rh);
        Vista::at(*s_vista, alive, aspect, v, vp);
        static std::uint32_t s_said = 0;
        const int gone = s_vistaNext ? -1 : t < kVistaHidden ? 0 : t < kVistaInk ? 1 + (int)(253.0 * (t - kVistaHidden) / (kVistaInk - kVistaHidden)) : -1;
        const bool haveUi = dropBackdrop("vista", s_said, gone);
        if (s_vistaClick.exchange(false) && gone < 0) {
            const bool empty = clickOnNothing();
            LOG::logline(">> [vista] a click %s at %.1f s", empty ? "beside the menu: the next view," : "on the menu", t);
            if (empty) { vistaSkip(t); t = (now - s_vistaT0) * 0.001; }
        }
        const float hidden = haveUi && gone < 0 ? menuHidden(t) : 0.0f;
        if (hidden > 0.0f) {
            for (IPC::UiVertexWire& u : g_uiReady) { u.color = (u.color & 0x00FFFFFFu) | (std::uint32_t)((u.color >> 24) * (1.0f - hidden)) << 24; }
        }
        if (gone < 0 && g_bbW && g_bbH) {   // whole pixels, the cursor with it: what is clicked is what is seen
            const double m = (nowMs() - s_vistaFirst) * 0.001 - kVistaInk;
            const float dx = 2.0f * (float)std::lround(6.0 * std::sin(m * 6.2831853 / 420.0)) / (float)g_bbW;
            const float dy = 2.0f * (float)std::lround(4.0 * std::sin(m * 6.2831853 / 300.0)) / (float)g_bbH;
            for (IPC::UiVertexWire& u : g_uiReady) { const float w = u.w != 0.0f ? u.w : 1.0f; u.x += dx * w; u.y += dy * w; }
        }
        if (!g_skyVec) { return false; }
        const std::uint32_t skyCount = vistaSky(v, alive);
        {
            const double back = t - kVistaFull - s_vistaStay;   // > 0: on the way back
            const float ink = (float)std::min(std::clamp((t - kVistaColour) / (kVistaFull - kVistaColour), 0.0, 1.0),
                                              std::clamp(1.0 - back / kVistaUncolour, 0.0, 1.0));
            const float bare = (float)std::max(s_vistaNext ? kVistaBlank * std::pow(std::clamp(1.0 - (t - kVistaHidden) / (kVistaInk - kVistaHidden), 0.0, 1.0), 1.5) : 0.0,
                                               kVistaBlank * std::pow(std::clamp((back - kVistaUncolour - kVistaRest) / kVistaUndraw, 0.0, 1.0), 1.5));   // (fast at the empty end)
            float w[16] = { ink, 1.0f + hidden, s_vistaSeed, v.zNear, 0, 0, 0, v.water[0] - v.eye[2], 0, 0, 0, 0, v.fwd[0], v.fwd[1], v.fwd[2], bare };
            for (int i = 0; i < 3; ++i) { w[4 + i] = v.right[i] * aspect / v.scaleY; w[8 + i] = v.up[i] / v.scaleY; }
            g_client->setNextVista(w);
        }
        flushTextures();
        if (haveUi) { packUiList(); }
        waitCopyForSlotReuse();
        v.light[19] = (float)g_cellEpoch;
        v.light[27] = 1.0f;
        v.light[31] = v.light[33] = v.light[34] = 0.0f;
        v.light[32] = (float)alive;
        const float still[3] = { 0.0f, 0.0f, 0.0f };
        // A near set that is on (the centre cell) but reaches nothing: the distant land draws everything itself.
        g_client->setNextNearCells((std::int32_t)std::floor(v.eye[0] / 8192.0f), (std::int32_t)std::floor(v.eye[1] / 8192.0f),
                                   1u << 4, 1.0f, 0u, v.fwd);
        g_client->setNextFogMaps(0, nullptr);
        g_client->setNextPgiEmitters(IPC::InvalidVector, 0, 0, IPC::InvalidVector, 0, 0);
        g_client->setSkyParkEyeDelta(still[0], still[1], still[2]);
        g_client->setPlayerCrush(0.0f, 0.0f, 0.0f, false);
        g_client->setWeather(v.weather);
        g_client->setNextKeepFrame(0u);
        const auto none = IPC::InvalidVector;
        // The (empty) sky list makes it a world frame for the host.
        if (!g_client->renderSceneKickoff(g_frame, vp, v.light, none, 0, 0, none, 0, 0, none, 0, 0, none, 0, 0,
                                                       g_skyVec->id(), skyCount, skyCount * (std::uint32_t)sizeof(IPC::SkyDrawWire),
                                                       none, 0, 0, none, 0, 0, 0, nullptr, v.water, v.waterOn)) { return false; }
        double hostMs = 0.0;
        IPC::HostFrameTimings ht{};
        std::uint64_t fence = 0;
        std::uint32_t slot = 0;
        if (!g_client->renderSceneFinish(&hostMs, &ht, &fence, &slot)) { return false; }
        g_lastFinishedFence.store(fence);
        D3D11Present::configureHost(g_hostHandle[0], g_hostHandle[1], g_fenceHandle, g_rw, g_rh);
        D3D11Present::nextKind(D3D11Present::Kind::Other);
        framePacePicture();
        D3D11Present::presentHostFrame(g_devHwnd, g_bbW, g_bbH, fence, slot);
        s_vistaSeen = gone < 0 || gone > 160;
        static std::uint32_t s_n = 0;
        if (s_n++ % 120 == 0) { LOG::logline(">> [vista] \"%s\" frame %u at %.1f s: host %.1f ms", v.name.c_str(), s_n, t, hostMs); }
        return true;
    }

    // The menu's Present: is it time for a vista, and which one?
    static bool vistaAtMenu(bool inPlayOnce) {
        static int s_on = -1;
        static char s_want[64] = {};
        static bool s_sheet = false;   // MGE_VISTA=sheet: every view for a few seconds, each saved as mge3\\vistas\\<name>.bmp; sheet:<text>: those with it in their name
        static bool s_reveal = false;  // MGE_VISTA=reveal:<name>: the reveal's pictures as mge3\\vistas\\reveal<k>.bmp
        if (s_on < 0) {
            GetEnvironmentVariableA("MGE_VISTA", s_want, sizeof s_want);
            s_on = std::strcmp(s_want, "0") != 0 && D3D11Present::enabled();
            s_sheet = std::strncmp(s_want, "sheet", 5) == 0;
            s_reveal = std::strncmp(s_want, "reveal:", 7) == 0;
            char stay[16] = {};
            if (GetEnvironmentVariableA("MGE_VISTA_STAY", stay, sizeof stay)) { s_vistaStay = std::atof(stay); }
            if (s_reveal) { std::memmove(s_want, s_want + 7, sizeof(s_want) - 7); }
        }
        auto* mwb = MWBridge::get();
        if (!s_on || !mwb) { return false; }
        static unsigned s_rev = 0;   // the mod named other folders (or none): the view on screen is gone
        if (s_rev != Vista::revision()) { s_rev = Vista::revision(); vistaRelease(); }
        const bool loaded = mwb->IsLoaded(), busy = loaded && mwb->isLoadingBar();
        const int state = (int)inPlayOnce | (int)loaded << 1 | (int)busy << 2 | (int)DistantLand::ready << 3 | (int)(loaded && mwb->IsMenu()) << 4;
        static int s_state = -1;
        if (state != s_state) {
            s_state = state;
            LOG::logline("   [vista] played %d, loaded %d, loading %d, distant land %d, menu flag %d", (int)inPlayOnce, (int)loaded, (int)busy, (int)DistantLand::ready, state >> 4);
        }
        if (inPlayOnce || busy) { vistaRelease(); s_vistaNext = false; }
        if (inPlayOnce || !loaded || busy || !DistantLand::ready) { return false; }
        if (Vista::views().empty()) { return false; }
        static std::vector<Vista::View> all;   // (s_vista points into it: made anew only while there is none)
        if (!s_vista) {
            // The menu's own start plays out first: its draws stand still for 1.5 s (the last one is the cursor), 10 s at most.
            static double s_since = 0.0, s_first = 0.0;
            static std::uint64_t s_last = 0;
            std::uint64_t h = g_uiReadyIdx.size();
            for (std::size_t i = 0; i + 6 < g_uiReadyIdx.size(); ++i) {
                const IPC::UiVertexWire& v = g_uiReady[g_uiReadyIdx[i]];
                std::uint32_t w[4] = { v.color, v.texMode, 0, 0 };
                std::memcpy(&w[2], &v.x, 8);
                for (std::uint32_t x : w) { h = (h ^ x) * 1099511628211ull; }
            }
            const double now = nowMs();
            if (s_first <= 0.0) { s_first = now; }
            if (h != s_last || g_uiReadyIdx.empty()) { s_last = h; s_since = now; }
            if (!s_vistaNext && now - s_since < 1500.0 && now - s_first < 10000.0) { return false; }
            // One of them by chance, not last time's.
            static std::vector<std::string> s_seen;
            char last[64] = {};
            if (FILE* f = std::fopen("mge3\\lastvista.txt", "r")) { if (std::fscanf(f, "%63s", last) != 1) { last[0] = 0; } std::fclose(f); }
            LARGE_INTEGER tick;
            QueryPerformanceCounter(&tick);
            const unsigned chance = (unsigned)((std::uint64_t)tick.QuadPart * 2654435761ull >> 16);
            if (s_seen.empty() && *last) { s_seen.push_back(last); }
            if (!s_vistaNext || all.empty()) { all = Vista::withPlaces(LoadPicture::places(), s_sheet ? 1u : chance); }
            if (s_sheet && s_want[5] == ':') { std::erase_if(all, [](const Vista::View& v) { return v.name.find(s_want + 6) == std::string::npos; }); }
            if (all.empty()) { s_on = 0; LOG::logline(">> [vista] none: no view fits the installed land"); return false; }
            std::size_t k = Vista::pick(all, s_seen, chance);
            if (s_sheet) { k = 0; }
            if (!s_vistaNext) for (std::size_t i = 0; i < all.size(); ++i) { if (all[i].name == s_want || (*s_want && all[i].name.rfind(std::string(s_want) + "@", 0) == 0)) { k = i; } }
            s_vista = &all[k];
            s_seen.push_back(s_vista->name);
            if (!s_vistaNext) { s_vistaFirst = now; }
            s_vistaT0 = s_sheet ? now - 1000.0 * kVistaFull : s_vistaNext ? now - 1000.0 * kVistaHidden : now;   // the next one is drawn at once
            if (!s_sheet && !s_reveal) { if (FILE* f = std::fopen("mge3\\lastvista.txt", "w")) { std::fprintf(f, "%s\n", s_vista->name.c_str()); std::fclose(f); } }
            s_vistaSeed = (float)((std::uint32_t)now % 997u) / 997.0f;
            s_vistaMoved = 0.0;
            s_vistaClick = false;
            LOG::logline(">> [vista] \"%s\" up, %.1f s after the menu's first picture", s_vista->name.c_str(), (now - s_first) * 0.001);
        }
        if (s_sheet) {
            const double t = nowMs() - s_vistaT0 - 1000.0 * kVistaFull;
            static const Vista::View* s_saved = nullptr;
            if (t > 3500.0 && s_saved != s_vista) {
                s_saved = s_vista;
                D3D11Present::saveNextPicture(("mge3\\vistas\\" + s_vista->name + ".bmp").c_str());
            } else if (t > 4000.0) {
                if (s_vista == &all.back()) { static bool s_done = false; if (!s_done) { s_done = true; LOG::logline(">> [vista] sheet done"); } }
                else { ++s_vista; s_vistaT0 = nowMs() - 1000.0 * kVistaFull; }
            }
        }
        if (s_reveal) {
            static const float kAt[] = { 1.2f, 2.4f, 3.4f, 5.8f, 7.6f, 8.4f, 9.2f, 10.0f, 10.8f, 11.6f, 14.0f,   // and with MGE_VISTA_STAY=10 the change to the next one
                                          22.0f, 24.5f, 26.0f, 27.0f, 28.6f, 30.0f, 30.5f, 30.7f, 30.9f, 31.1f, 31.3f, 31.5f, 31.7f, 32.0f, 33.0f, 36.0f, 38.0f, 40.0f, 44.0f, 50.0f };
            static double s_shot = 0.0;   // and the way a click takes, close together
            static int s_rushed = 0;
            if (s_vistaRush && s_rushed < 40 && nowMs() - s_shot >= 250.0) { s_shot = nowMs(); D3D11Present::saveNextPicture(("mge3\\vistas\\rush" + std::to_string(10 + s_rushed++) + ".bmp").c_str()); }
            static std::size_t s_k = 0;
            if (s_k < std::size(kAt) && (nowMs() - s_vistaFirst) * 0.001 >= kAt[s_k]) {
                D3D11Present::saveNextPicture(("mge3\\vistas\\reveal" + std::to_string(10 + s_k) + ".bmp").c_str());
                if (++s_k == std::size(kAt)) { LOG::logline(">> [vista] sheet done"); }
            }
        }
        if (!s_sheet && all.size() > 1 && (nowMs() - s_vistaT0) * 0.001 >= vistaEnd()) {   // on the bare sheet: the next one
            vistaRelease();
            s_vistaNext = true;
            return vistaAtMenu(inPlayOnce);
        }
        return vistaFrame();
    }

    // Saves the running game's newest frame as a vista: mge3\\vistas\\capture.txt holds the name (tools/mwse-dev-mods/vistashot).
    static void vistaCapture() {
        static double s_next = 0.0;
        static const bool s_dir = GetFileAttributesA("mge3\\vistas") != INVALID_FILE_ATTRIBUTES;
        if (!s_dir || !g_client || nowMs() < s_next || Vista::folder().empty()) { return; }
        s_next = nowMs() + 500.0;
        const char* const file = "mge3\\vistas\\capture.txt";
        if (GetFileAttributesA(file) == INVALID_FILE_ATTRIBUTES) { return; }
        const IPC::RenderFrameParameters* p = g_client->lastFrame();
        // name [eye x y z, target x y z]: with a camera the view looks from there, the horizon level.
        char name[64] = {};
        float cam[6] = {};
        int got = 0;
        if (FILE* f = std::fopen(file, "r")) { got = std::fscanf(f, "%63s %f %f %f %f %f %f", name, cam, cam + 1, cam + 2, cam + 3, cam + 4, cam + 5); std::fclose(f); }
        if (!name[0] || !p) { return; }   // still being written
        DeleteFileA(file);
        Vista::View v;
        v.name = name;
        v.folder = Vista::folder();
        Vista::fromViewProj(v, p->viewProj);
        std::memcpy(v.light, p->lighting, sizeof v.light);
        std::memcpy(v.water, p->waterParams, sizeof v.water);
        for (int i = 0; i < 3; ++i) { v.eye[i] = p->lighting[24 + i] + p->lighting[20 + i]; }
        v.waterOn = p->waterEnabled;
        v.weather = p->weather;
        if (got == 7) { Vista::lookAt(v, cam, cam + 3); }
        // The sky as it was drawn last; the gradient dome stays out, the host has its own sky.
        for (std::size_t at = 0; at + sizeof(IPC::SkyDrawWire) <= g_skyScratch.size(); at += sizeof(IPC::SkyDrawWire)) {
            Vista::View::Sky s;
            std::memcpy(&s.draw, g_skyScratch.data() + at, sizeof(s.draw));
            if (s.draw.skyClass == IPC::kSkyClassDome) { continue; }
            for (const auto& ks : g_keySlot) {
                if (ks.second.slot != s.draw.slot) { continue; }
                const auto k = s_skyKept.find(ks.first);
                if (k == s_skyKept.end()) { break; }
                char file2[32];
                std::snprintf(file2, sizeof file2, "sky_%08x.mesh", meshHash(k->second.bytes));
                s.mesh = v.folder + "\\" + file2;
                if (FILE* f = std::fopen(s.mesh.c_str(), "wb")) {
                    std::fwrite(&k->second.vc, 4, 1, f); std::fwrite(&k->second.ic, 4, 1, f);
                    std::fwrite(k->second.bytes.data(), 1, k->second.bytes.size(), f);
                    std::fclose(f);
                }
                break;
            }
            if (s.mesh.empty()) { LOG::logline("   [vista] a sky shape without its mesh (class %u)", s.draw.skyClass); continue; }
            if (s.draw.texIndex) {
                std::lock_guard<std::mutex> lk(g_texResidencyMx);
                if (s.draw.texIndex < g_slotName.size()) { s.texture = g_slotName[s.draw.texIndex]; }
                if (s.texture.empty()) { LOG::logline("   [vista] a sky shape without a texture name (class %u, slot %u)", s.draw.skyClass, s.draw.texIndex); continue; }
            }
            v.sky.push_back(s);
        }
        Vista::append(v);
    }

    void endUiFrame() {
        if (g_hostUiEnv != 1) { return; }
        g_uiReady.swap(g_uiIn);
        g_uiReadyIdx.swap(g_uiInIdx);
        g_uiReadyRects.swap(g_uiInRects);
        g_uiIn.clear();
        g_uiInIdx.clear();
        g_uiInRects.clear();
        // P3.5 THE UI-ONLY FRAME. With the host UI on, every in-game frame kicks a world frame (menu freeze is off for
        // it), so a Present with no kick since the last one has no world behind it: a loading screen, the load menu,
        // the main menu before a game. MW's own Present is skipped in takeover mode, so without this the screen held
        // the last world frame until the game loaded. Ship this frame's UI now and have the host present it over
        // black. Blocking, on main, after settling every in-flight world RPC (a load is not a hot path).
        {
            static std::uint32_t s_keepTick = 0;
            auto* mwb = MWBridge::get();
            const bool menu = mwb && mwb->IsLoaded() && mwb->IsMenu();
            g_keepFrameWant.store(menu || (++s_keepTick % 8u) == 0u, std::memory_order_relaxed);
        }
        const bool kicked = g_worldKickSincePresent.exchange(false, std::memory_order_acq_rel);
        static bool s_inPlay = false;   // the last picture was play, not a menu
        if (kicked || !g_client) {
            auto* mwb = MWBridge::get();
            s_inPlay = mwb && mwb->IsLoaded() && !mwb->IsMenu();
        }
        static bool s_everInPlay = false;
        if (kicked) {
            if (!s_everInPlay) { s_everInPlay = true; vistaRelease(); }
            vistaCapture();
        }
        static bool s_prevKicked = false;
        static bool s_barWasHeld = false;   // the keep-alive thread already gave this load its 1.5 s
        static double s_loadSince = 0.0;    // the load in progress: its first Present without a world
        if (kicked) {
            s_barWasHeld = false;
            s_loadSince = 0.0;
            LoadPicture::noteWorldFrame();
        }
        if (kaKeepsBarBack()) {
            auto* mwb = MWBridge::get();
            if (!s_barWasHeld) { LOG::logline(">> [loadscreen] a load begins in play: bar %d, load screen %d", (int)mwb->isLoadingBar(), (int)mwb->IsLoadScreen()); }
            if (s_loadSince <= 0.0) { s_loadSince = nowMs(); }
            s_barWasHeld = true; s_prevKicked = false; g_mwBackClear = 0; return; }   // MW's loading bar, not shown yet
        const std::uint32_t mwClear = g_mwBackClear;   // this Present's frame; the next one starts uncleared
        g_mwBackClear = 0;
        {   // HUD COST report (UiCost): world frames only, HUD (no menu) and menu frames apart.
            struct Acc { double cap = 0.0, capMax = 0.0, pack = 0.0; std::uint64_t draws = 0, verts = 0; std::uint32_t n = 0; };
            static Acc s_acc[2];   // [0] HUD, [1] a menu is open
            static std::uint32_t s_frames = 0;
            if (kicked) {
                auto* mwbr = MWBridge::get();
                Acc& a = s_acc[(mwbr && mwbr->IsLoaded() && mwbr->IsMenu()) ? 1 : 0];
                a.cap += g_uiCostFrame.capMs; a.capMax = std::max(a.capMax, g_uiCostFrame.capMs);
                a.pack += g_uiCostFrame.packMs; a.draws += g_uiCostFrame.draws; a.verts += g_uiReady.size(); ++a.n;
                if (++s_frames >= 300u) {
                    char part[2][160] = {};
                    for (int k = 0; k < 2; ++k) {
                        const Acc& c = s_acc[k];
                        if (c.n) {
                            std::snprintf(part[k], sizeof(part[k]), "%u frames: capture avg %.3f max %.3f ms, pack %.3f ms, %.0f draws %.0f verts",
                                          c.n, c.cap / c.n, c.capMax, c.pack / c.n, (double)c.draws / c.n, (double)c.verts / c.n);
                        } else {
                            std::snprintf(part[k], sizeof(part[k]), "none");
                        }
                    }
                    LOG::logline(">> [hud] client UI cost per world frame | HUD: %s | menu: %s", part[0], part[1]);
                    s_acc[0] = s_acc[1] = Acc{};
                    s_frames = 0;
                }
            }
            g_uiCostFrame = UiCost{};
        }
        // A Present with no kick RIGHT AFTER one with a kick is not a loading screen: it is a single frame MW presents
        // without rendering the world (one follows the first world frames of a load). Drawn as a UI-only frame it
        // showed the last KEPT frame, which can be many frames old (after a load: the first world frame, before MW
        // had classified the near buildings). Present nothing instead, so the screen holds the newest world frame.
        // A real loading screen only loses its first frame to this; the ones after it are UI-only as before.
        const bool strayAfterWorld = !kicked && s_prevKicked;
        s_prevKicked = kicked;
        if (forgeOwnsFrame() && D3D11Present::enabled()) { LoadPicture::note(g_devHwnd, g_bbW, g_bbH); }
        if (kicked || strayAfterWorld || !forgeOwnsFrame() || !g_uiVec || !g_client || !(g_seamProbe & 4u)) { return; }
        // OUR LOADING SCREEN instead of Morrowind's (loadpicture.h). Straight from a menu it is a save load: up at once. In play it
        // may be a door whose old picture nothing keeps alive: that picture stands for half a second first. Out in the open it is a fast
        // player's border, no load to the player: nothing before kBarAfterMs.
        {
            static int s_quiet = 0;
            auto* mwb = MWBridge::get();
            // The load-screen flag is also up at the main menu, so before the first world only the bar means a load (or a
            // moment without one, between two of its bars).
            static double s_lastBar = -1e9;
            const bool bar = mwb && mwb->IsLoaded() && mwb->isLoadingBar();
            if (bar) { s_lastBar = nowMs(); }
            const bool loading = bar || (mwb && mwb->IsLoaded() && mwb->IsLoadScreen()
                                         && (s_everInPlay || (LoadPicture::up() && nowMs() - s_lastBar < 3000.0)));
            if (loading && !LoadPicture::saving() && D3D11Present::enabled() && LoadPicture::ready()) {
                s_quiet = 0;
                if (LoadPicture::up()) {
                    // Between two of its bars Morrowind draws the main menu's words once more: not over our screen. What stands there
                    // longer is a message that wants an answer.
                    static double s_noBar = 0.0;
                    if (bar || s_everInPlay) { s_noBar = 0.0; } else if (s_noBar <= 0.0) { s_noBar = nowMs(); }
                    if (s_noBar <= 0.0 || nowMs() - s_noBar > 300.0) { showLoadInterface(); }
                    return;
                }
                if (s_loadSince <= 0.0) { s_loadSince = nowMs(); }
                const bool border = MwLine::inCrossing();
                const double waited = nowMs() - s_loadSince;
                const bool play = s_inPlay && s_everInPlay;   // (before the first world: the main menu, or a save the game starts with)
                if (play && (border ? waited < kBarAfterMs : !s_barWasHeld && waited < 500.0)) { return; }
                LOG::logline(">> [loadscreen] wanted %.0f ms into the load: %s", waited, border ? "a border" : play ? "a door" : "from a menu");
                // The frames from before the load go out first: one arriving later would take the loading screen down.
                kaReclaim();
                collectDeferredFinish(nullptr);
                drainPendingCopy();
                if (LoadPicture::begin(g_devHwnd, g_bbW, g_bbH, s_vistaSeen)) { s_vistaSeen = false; showLoadInterface(); return; }
            } else {
                s_loadSince = 0.0;
                // The load is over and no world came: the main menu, a video. One such Present alone may still be the load's.
                if (LoadPicture::up()) {
                    if (LoadPicture::waits() || ++s_quiet < 3) { return; }
                    LoadPicture::end("no world to show");
                }
            }
        }
        collectDeferredFinish(nullptr);
        if (vistaAtMenu(s_everInPlay)) { return; }
        s_vistaSeen = false;
        flushTextures();   // the UI's first-sight textures (a loading screen's splash) before the frame names them
        if (!g_uiReady.empty() && !g_uiReadyIdx.empty()) { packUiList(); }
        // D3D11 present (d3d11present.h): the host draws this frame into shared slot 0 and finishes before the RPC
        // returns, so every earlier copy out of it must have executed first, and it is presented with no fence wait.
        const bool d3d11 = D3D11Present::enabled();
        if (d3d11) { D3D11Present::waitAllCopies(); }
        {
            static std::uint32_t s_lastBg = 1;   // neither 0 nor a clear value: the first UI-only frame logs
            static std::uint32_t s_said = 0;
            if (mwClear != s_lastBg && s_said < 64) {
                ++s_said;
                if (mwClear) { LOG::logline(">> [hostui] UI-only background: MW cleared its back buffer to %06X", mwClear & 0xFFFFFFu); }
                else         { LOG::logline(">> [hostui] UI-only background: MW did not clear: the newest kept world"); }
            }
            s_lastBg = mwClear;
        }
        const bool ok = g_client->renderUiOnlyBlocking(mwClear);
        if (ok && d3d11) {
            D3D11Present::configureHost(g_hostHandle[0], g_hostHandle[1], g_fenceHandle, g_rw, g_rh);
            D3D11Present::nextKind(D3D11Present::Kind::Other);
            D3D11Present::presentHostFrame(g_devHwnd, g_bbW, g_bbH, 0, 0);
        }
        static std::uint32_t s_n = 0;
        if (s_n++ % 120 == 0) {
            LOG::logline(">> [hostui] UI-only frame #%u (no world kick since the last Present): %zu verts, %s",
                         s_n, g_uiReady.size(), ok ? "presented" : "RPC FAILED");
        }
    }


    unsigned seamProbe() { return g_seamProbe; }

    bool keptUiReady() {
        if (!forgeOwnsFrame() || !(g_seamProbe & 4u)) { return true; }   // not the takeover: the back buffer has it
        if (!g_keepUiWant) { g_keepUiWant = true; g_keepUiReqFrame = g_frame; return false; }
        if (g_lastKeptUi.valid && g_lastKeptUi.frame > g_keepUiReqFrame + 1u) { return true; }
        if (g_frame - g_keepUiReqFrame > 30u) {   // never came (host not presenting?): take what there is
            LOG::logline("!! [readback] no frame with UI came back in 30 frames: the screenshot uses the newest kept frame");
            return true;
        }
        return false;
    }

    // D3D11 present: a host picture (slot 2 = the kept-frame texture, the clean world; 0/1 = a frame with its UI) into a
    // D3D9 texture the readback stretches from. CPU path (D3D11 staging -> a SYSTEMMEM texture -> UpdateTexture): it
    // runs on a save or a screenshot, never per frame, and touches no Vulkan.
    IDirect3DTexture9* keptTextureD3D11(IDirect3DDevice9* dev, std::uint64_t fence, std::uint32_t slot) {
        IDirect3DTexture9*& s_sys = g_keptSys;
        IDirect3DTexture9*& s_def = g_keptDef;
        UINT& s_w = g_keptW;
        UINT& s_h = g_keptH;
        const UINT w = g_rw, h = g_rh;
        if (!w || !h) { return nullptr; }
        if (!s_sys || !s_def || s_w != w || s_h != h) {
            if (s_sys) { s_sys->Release(); s_sys = nullptr; }
            if (s_def) { s_def->Release(); s_def = nullptr; }
            if (FAILED(dev->CreateTexture(w, h, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_SYSTEMMEM, &s_sys, nullptr))
                || FAILED(dev->CreateTexture(w, h, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_DEFAULT, &s_def, nullptr))) {
                LOG::logline("!! [readback] kept-frame D3D9 textures %ux%u FAILED", w, h);
                return nullptr;
            }
            s_w = w; s_h = h;
        }
        D3DLOCKED_RECT lr = {};
        if (FAILED(s_sys->LockRect(0, &lr, nullptr, 0))) { return nullptr; }
        const bool ok = D3D11Present::readSlot(slot, fence, w, h, lr.pBits, (UINT)lr.Pitch);
        s_sys->UnlockRect(0);
        if (!ok || FAILED(dev->UpdateTexture(s_sys, s_def))) { return nullptr; }
        return s_def;
    }

    bool fillBackBufferFromHost(IDirect3DDevice9* dev, bool withUi) {
        return fillSurfaceFromHost(dev, nullptr, withUi, false);
    }

    bool fillSurfaceFromHost(IDirect3DDevice9* dev, IDirect3DSurface9* target, bool withUi, bool squareCrop) {
        if (!dev || !forgeOwnsFrame() || !(g_seamProbe & 4u)) { return false; }
        collectDeferredFinish(nullptr);   // every in-flight world RPC settled; the kept frame's fence is reachable
        const KeptFrame kf = (withUi && g_lastKeptUi.valid) ? g_lastKeptUi : g_lastKept;
        if (withUi) { g_keepUiWant = false; }
        if (!kf.valid) {
            LOG::logline("!! [readback] MW read its back buffer but the host has kept no frame yet: black");
            return false;
        }
        // The copy path the composite used (probe bit 0 skips it in takeover mode): host slot -> g_dstTex.
        const unsigned probe = g_seamProbe;
        const bool noWait = g_menuCopyNoWait;
        const unsigned skip = g_unpinSkipLeft;
        g_seamProbe &= ~1u; g_menuCopyNoWait = false; g_unpinSkipLeft = 0;
        IDirect3DTexture9* src = nullptr;
        if (D3D11Present::enabled()) {
            src = keptTextureD3D11(dev, kf.fence, kf.rtSlot);   // D3D11 present: kept texture (2) or the frame's slot
        } else {
            g_readbackCopy = true;
            const bool copied = copyHostRtToDst(kf.fence, kf.rtSlot);
            g_readbackCopy = false;
            src = copied ? compositeSource() : nullptr;
        }
        g_seamProbe = probe; g_menuCopyNoWait = noWait; g_unpinSkipLeft = skip;
        IDirect3DSurface9* s0 = nullptr;
        IDirect3DSurface9* bb = nullptr;
        bool ok = false;
        if (target) { bb = target; bb->AddRef(); }
        if (src && SUCCEEDED(src->GetSurfaceLevel(0, &s0)) && (bb || SUCCEEDED(dev->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)))) {
            RECT crop = {};
            const RECT* srcRect = nullptr;
            D3DSURFACE_DESC sd = {};
            if (squareCrop && SUCCEEDED(s0->GetDesc(&sd)) && sd.Width > sd.Height) {
                // The save picture is square: the centre square of the frame, not the whole view squashed.
                crop.left = (LONG)((sd.Width - sd.Height) / 2); crop.right = crop.left + (LONG)sd.Height;
                crop.top = 0; crop.bottom = (LONG)sd.Height;
                srcRect = &crop;
            }
            ok = SUCCEEDED(dev->StretchRect(s0, srcRect, bb, nullptr, D3DTEXF_LINEAR));
        }
        if (s0) { s0->Release(); }
        if (bb) { bb->Release(); }
        static std::uint32_t s_n = 0;
        if (s_n++ < 32) {
            LOG::logline(">> [readback] %s read served from the host frame kept %u frames ago (slot %u, %s): %s",
                         target ? "save-picture" : "back-buffer", g_frame - kf.frame, kf.rtSlot,
                         (withUi && g_lastKeptUi.valid) ? "with UI" : "no UI", ok ? "filled" : "FAILED");
        }
        return ok;
    }

    bool compositedThisFrame() { return g_compositedThisFrame; }
    void clearCompositedThisFrame() { g_compositedThisFrame = false; }

    bool forgeOwnsFrame() {
        // The one mode predicate — see the header. Seam live + composite ON (F11) means the host
        // owns opaque world, distant land, sky, water and depth; MW's own draws for all of it are
        // overwritten by the composite, so MGE suppresses them. F11 off (or a dead host / failed
        // seam → g_initOk false) releases every suppression and MW renders vanilla.
        return g_initOk && g_enabled;
    }

    bool parkFiresLater() {
        return forgeOwnsFrame() && g_produceMode == 3;
    }

    IDirect3DTexture9* sunDX9Texture() {
        return g_sunDX9Texture;
    }

    bool hasCompositeFrame() {
        return g_mainTexValid;
    }

    void setMenuCopyNoWait(bool on) {
        if (on == g_menuCopyNoWait) { return; }
        g_menuCopyNoWait = on;
        if (!on && (g_owedCopies || g_owedRetries)) {
            static unsigned s_logged = 0;
            if (s_logged++ < 32) {
                LOG::logline(">> [menu] closed: %u copies were owed instead of waited for, %u non-blocking retries%s",
                             g_owedCopies, g_owedRetries, g_owedCopy.valid ? " (one still owed: lands at the next drain)" : "");
            }
        }
        if (on) { g_owedCopies = g_owedRetries = 0; }
    }

    bool menuCopyOwed() {
        return g_owedCopy.valid;
    }

    float lastHostGpuFrameMs() {
        return g_lastHostTimings.gpuFrameMs;
    }

    void noteLoadingBar(bool loading) {
        if (loading) { MGE::GeometryCache::noteActorsUnloaded(); }
        // Set only — cleared by checkCellEpochAndPurge when it acts on it. A load spans many
        // frames and the purge may not get a produced frame until well after the bar drops, so
        // sampling the edge here and hoping the consumer is listening would lose it.
        // Rising-edge log: this arming step is invisible in [cell-purge] when it fails (the purge
        // simply reports reloaded=0, which is also what a working latch prints when there was no
        // load), and two fixes have already been shipped blind on exactly that ambiguity. One line
        // per load says whether the flag was ever seen at all.
        // A bar MW raises inside its cell loader is a fast player's border: it waits for the next cells there, and nothing is
        // torn down. (12-22: every such border threw the whole scene away and held the picture 125-470 ms.)
        if (loading && MwLine::inCrossing()) {
            static unsigned s_said = 0;
            if (s_said++ < 32) { LOG::logline(">> [loadbar] at a border: no purge"); }
            return;
        }
        static bool s_prev = false;
        if (loading && !s_prev) {
            LOG::logline(">> [loadbar] up — reload purge ARMED");
        }
        s_prev = loading;
        if (loading) { g_sawLoadingBar = true; g_quietEpisode = true; }
    }

    bool loadPending() {
        return g_sawLoadingBar;
    }

    void discardPendingCaptures() {
        g_quietEpisode = true;   // a menu freeze: the next produced frame may trim (evictStaleTextures)
        // Menu freeze: no produce runs, so swapCaptureBuffers() — the ONLY place the incoming
        // capture buffers are cleared — never fires, while captureAlphaDraw keeps appending for
        // every blended world DIP MW still issues behind the menu. Left alone these grow for as
        // long as the menu is open. Nothing will consume them (the frame they belong to is never
        // built), so drop them. Called once per freeze frame, before that frame's appends, which
        // bounds the capture side to a single frame's worth.
        //
        // Deliberately NOT swapCaptureBuffers(): that would also rotate the alpha-dedup sets, and
        // the worker is not running to rebuild them.
        g_capInVerts.clear();
        g_capInIdx.clear();
        g_capInRecs.clear();
        g_capInTexMemo.clear();
    }

    bool wantsFPCapture() {
        // FP1a: seam live + geometry capture up + composite ON (F11) + FIRST person.
        // Gates the cache's armCamera-root walk, the FP draw-list build and the fp wire crossing.
        return g_initOk && g_geomVec.has_value() && g_enabled
            && !MWBridge::get()->is3rdPerson();
    }

    bool wantsFPSuppression() {
        // FP1b: suppress MW's own arm draws ONLY while the host FP pass is actually able
        // to ship them (capture live + camera math validated) — the arms must never
        // vanish without a replacement. g_fpSuppressLive is on by default and flips live
        // on numpad-/ for the A/B.
        return wantsFPCapture() && g_fpSuppressLive && g_fpCamValid;
    }

    // FP camera diag latch (see the g_fpDiag* block above): the proxy calls these from
    // Clear (z-only clear in scenes >= 1 → arm) and SetTransform (first view+proj submitted
    // while armed → latch, disarm when both landed). Self-gates on wantsFPCapture so it's
    // inert unless the FP pass is live.
    void noteBackBufferClear(D3DCOLOR colour) { g_mwBackClear = 0xFF000000u | (colour & 0xFFFFFFu); }

    void noteFPZClear() {
        if (!wantsFPCapture()) {
            return;
        }
        g_fpDiagArmed = true;
        g_fpDiagHaveView = false;
        g_fpDiagHaveProj = false;
    }

    void noteFPSceneTransform(bool isProj, const D3DMATRIX* m) {
        if (!g_fpDiagArmed || !m) {
            return;
        }
        if (isProj && !g_fpDiagHaveProj) {
            g_fpDiagProj = *m;
            g_fpDiagHaveProj = true;
        } else if (!isProj && !g_fpDiagHaveView) {
            g_fpDiagView = *m;
            g_fpDiagHaveView = true;
        }
        if (g_fpDiagHaveView && g_fpDiagHaveProj) {
            g_fpDiagArmed = false;
            g_fpDiagAge = 0;
        }
    }

    void noteScene0Blend(const RenderedState* rs) {
        static std::unordered_set<const void*> s_seen;
        if (!rs || s_seen.size() >= 256 || !s_seen.insert(rs->texture).second) return;
        const char* nm = MGE::GeometryCache::resolveTextureName(rs->texture);
        LOG::logline("!! [scene0-blend] tex=%s prim=%d fvf=0x%X vc=%u tri=%u blend=%u/%u zw=%d",
                     nm ? nm : "(unnamed)", (int)rs->primType, (unsigned)rs->fvf,
                     rs->vertCount, rs->primCount, (unsigned)rs->srcBlend, (unsigned)rs->destBlend,
                     (int)rs->zWrite);
    }

    void captureAlphaDraw(const RenderedState* rs, const FragmentState* frs, const LightState* lightrs) {
        if (!g_initOk || !g_enabled || !g_capturedVec) return;
        if (!rs || !frs) return;
        // [cap-reject] flame/particle triage: one line per (texture, reason) the guards below
        // refuse, so a blended DIP that silently never reaches the host has a name in the log.
        auto rejectOnce = [&](const char* why) {
            static std::unordered_set<std::uint64_t> s_seen;
            const std::uint64_t key = ((std::uint64_t)(std::uintptr_t)rs->texture << 8) ^ (std::uint64_t)(std::uintptr_t)why;
            if (s_seen.size() < 256 && s_seen.insert(key).second) {
                const char* nm = MGE::GeometryCache::resolveTextureName(rs->texture);
                LOG::logline("!! [cap-reject] %s tex=%s prim=%d fvf=0x%X vbs=%u vc=%u tri=%u blend=%u/%u",
                             why, nm ? nm : "(unnamed)", (int)rs->primType, (unsigned)rs->fvf,
                             (unsigned)rs->vertexBlendState, rs->vertCount, rs->primCount,
                             (unsigned)rs->srcBlend, (unsigned)rs->destBlend);
            }
        };
        // HW-skinned blends (ghosts) excluded — the bind-pose VB here is the wrong pose (a
        // separate follow-up). Need an indexed TRIANGLELIST with a real stride (TRISTRIP/FAN and
        // non-indexed particle DIPs are dropped; a counter would reveal if MW emits any).
        if (rs->vertexBlendState != 0) { rejectOnce("skinned"); return; }
        if (rs->primType != D3DPT_TRIANGLELIST) { rejectOnce("primtype"); return; }
        if (!rs->vb || !rs->ib || rs->vbStride == 0) { rejectOnce("no-vb-ib"); return; }
        if ((rs->fvf & D3DFVF_POSITION_MASK) != D3DFVF_XYZ) { rejectOnce("fvf-pos"); return; }   // untransformed XYZ only
        if (rs->vertCount == 0 || rs->primCount == 0) return;

        // Texture slot: rs->texture is the proxy realTexture pointer, identical to the GPU texture
        // the cache walk registered in g_textureNameMap. Resolve name -> bindless slot (per-frame
        // memo). No name -> slot 0 (host default white): a visible white particle beats an invisible
        // one, and NiFlipController textures self-correct after the first walk registers them.
        // Resolved BEFORE the dedup below because the dedup keys on this slot, not the pointer.
        auto slotOfStageTexture = [&](IDirect3DTexture9* tex, bool warnUnnamed) -> std::uint32_t {
            auto mit = g_capInTexMemo.find(tex);
            if (mit != g_capInTexMemo.end()) {
                return mit->second;
            }
            const char* name = MGE::GeometryCache::resolveTextureName(tex);
            const std::uint32_t slot = name ? resolveTextureSlot(name) : 0u;
            if (!name && warnUnnamed && g_capNoName++ < 20) {
                LOG::logline("!! [alpha-cap] no source name for tex=%p (white)", (void*)tex);
            }
            g_capInTexMemo.emplace(tex, slot);
            return slot;
        };
        const std::uint32_t texIndex = slotOfStageTexture(rs->texture, /*warnUnnamed=*/true);

        // Old-msoc double-draw guard: this DIP is a duplicate iff the host already draws a cached
        // blended shape with the same (bindless slot, vertexCount) — the cache draws from its own VB
        // copies so rs->vb never matches, but (slot, vertCount) does (the vertCount term kills the
        // shared-texture false positive — particle counts vary). Read the ACTIVE (prev-frame) set,
        // NOT g_alphaDedup — the worker is concurrently rebuilding g_alphaDedup and reading it here
        // raced (glow-window white/orange flicker). swapCaptureBuffers hands over a stable snapshot.
        // See alphaDedupKey for why the key is the SLOT and not the GPU texture pointer.
        if (texIndex != 0u) {
            const std::uint64_t dedupKey = alphaDedupKey(texIndex, rs->vertCount);
            if (g_alphaDedupActive.find(dedupKey) != g_alphaDedupActive.end()) {
                // [alpha-dedup] probe: log the first few victims with enough identity to tell a real
                // cached-blend duplicate from an aliased particle draw (a particle's vertCount moves
                // frame to frame; a cached blend's does not).
                static std::uint32_t s_logged = 0;
                if (s_logged < 48) {
                    ++s_logged;
                    const char* nm = MGE::GeometryCache::resolveTextureName(rs->texture);
                    LOG::logline("!! [alpha-dedup] dropped DIP tex=%s vc=%u tri=%u (key collision)",
                                 nm ? nm : "(unnamed)", rs->vertCount, rs->primCount);
                }
                ++g_capDedupDrops;
                return;
            }
        } else if (g_alphaDedupActive.count(alphaDedupUnnamedFlipKey(rs->primCount, rs->vertCount)) != 0) {
            // A cached flip book's frame MW is binding for the first time (see alphaDedupUnnamedFlipKey):
            // the host already draws that frame from the book's array, so this white copy is a duplicate.
            static std::uint32_t s_flipLogged = 0;
            if (s_flipLogged < 8) {
                ++s_flipLogged;
                LOG::logline("!! [alpha-dedup] dropped unnamed DIP vc=%u tri=%u (unregistered frame of a cached flip book)",
                             rs->vertCount, rs->primCount);
            }
            ++g_capDedupDrops;
            return;
        }

        // Caps: keep the shared captured buffers within their single-chunk budget. Drop WHOLE
        // (never partial) on overflow so an index range can't dangle past the shipped vertex window.
        const std::uint32_t idxCount = rs->primCount * 3;
        if (g_capInRecs.size() >= IPC::kMaxCapturedAlphaDraws
            || g_capInVerts.size() + rs->vertCount > IPC::kMaxCapturedAlphaVerts
            || g_capInIdx.size() + idxCount > IPC::kMaxCapturedAlphaIndices) {
            if (g_capDropCap++ == 0) {
                LOG::logline("!! [alpha-cap] captured-alpha cap hit (draws/verts/indices) — dropping rest this session-window");
            }
            return;
        }

        // FFE stages BEYOND the base map. MW folds a shape's dark/detail/glow siblings into extra
        // stages of this same DIP, so reading stage 0 alone draws it at full base brightness —
        // exactly the "too bright" kurp VFX (every one pairs its base with a blackmip*/darkmap*
        // MODULATE layer). Walk forward and stop at the first DISABLE, which is precisely how D3D
        // terminates the FFE chain: MW leaves stale COLOROPs in later stages (stageOps=[4,1,4,1]
        // is ONE effective stage, not two), so scanning all four would resurrect dead state.
        std::uint32_t capStageCount = 0;
        std::uint32_t capStages[3] = { 0, 0, 0 };
        for (std::uint32_t s = 1; s < 4 && capStageCount < 3; ++s) {
            const auto& st = frs->stage[s];
            if (st.colorOp == D3DTOP_DISABLE) break;
            std::uint32_t op;
            if (st.colorOp == D3DTOP_MODULATE)        op = IPC::kMMOpMod;
            else if (st.colorOp == D3DTOP_MODULATE2X) op = IPC::kMMOpMod2X;
            else if (st.colorOp == D3DTOP_ADD)        op = IPC::kMMOpAdd;
            else break;   // BLENDTEXTUREALPHA/DOTPRODUCT3/... — unmodelled, stop rather than guess
            IDirect3DTexture9* stex = rs->stageTexture[s];
            if (!stex) break;                       // op with no texture bound: nothing to fold
            // The captured VB carries ONE UV set (GeomVertexWire, shared with every cached mesh and
            // with the alpha PSO input layout), so a stage sampling set 1+ cannot be honoured. DROP
            // it — sampling the wrong coordinates would be worse than the pre-existing base-only
            // look. Those shapes are cached/Route-C-owned in every case measured (see
            // tasks/forge-at3-darkmap.md); the counter says if that ever stops being true.
            if (st.texcoordIndex != 0) {
                if (g_capStageUVDrop++ == 0) {
                    const char* nm = MGE::GeometryCache::resolveTextureName(stex);
                    LOG::logline("!! [cap-stage] stage %u on UV set %u dropped (captured VB is single-UV) tex=%s",
                                 s, (unsigned)st.texcoordIndex, nm ? nm : "(unnamed)");
                }
                break;
            }
            const std::uint32_t sslot = slotOfStageTexture(stex, /*warnUnnamed=*/false);
            if (sslot == 0u) break;                 // unnamed → white → MODULATE by white = no-op
            // clampMode: RenderedState carries no sampler address state at all, per stage or
            // otherwise — the captured base map ships MW's default for the same reason
            // (emitCapturedAlphaDraw's disclosed scope gap). Match it.
            capStages[capStageCount++] = IPC::packMMStage(sslot, 0u, op, IPC::kTexWrapSWrapT);
        }
        if (capStageCount) {
            static std::uint32_t s_stageLogged = 0;
            if (s_stageLogged < 8) {
                ++s_stageLogged;
                const char* nm = MGE::GeometryCache::resolveTextureName(rs->texture);
                LOG::logline(">> [cap-stage] %s + %u stage(s) ops=[%d,%d,%d,%d]",
                             nm ? nm : "(unnamed)", capStageCount,
                             (int)frs->stage[0].colorOp, (int)frs->stage[1].colorOp,
                             (int)frs->stage[2].colorOp, (int)frs->stage[3].colorOp);
            }
        }

        // FVF offsets within the source stride (XYZ at 0; then NORMAL, PSIZE, DIFFUSE, SPECULAR,
        // TEX in D3D order). We read pos/normal/diffuse/UV0.
        const UINT stride = rs->vbStride;
        UINT off = 12;   // past XYZ
        const bool hasNorm = (rs->fvf & D3DFVF_NORMAL) != 0; const UINT normOff = off; if (hasNorm) off += 12;
        if (rs->fvf & D3DFVF_PSIZE) off += 4;
        const bool hasCol = (rs->fvf & D3DFVF_DIFFUSE) != 0;  const UINT colOff = off; if (hasCol) off += 4;
        if (rs->fvf & D3DFVF_SPECULAR) off += 4;
        const UINT texCount = (rs->fvf & D3DFVF_TEXCOUNT_MASK) >> D3DFVF_TEXCOUNT_SHIFT;
        const bool hasUV = texCount >= 1; const UINT uvOff = off;

        // vColSource forward map (inverse proven at rendercachedcolor.cpp:141-142). The captured
        // frag reads real vertex color for source 1 and vertex alpha for any nonzero source, so we
        // write the REAL captured D3DCOLOR whenever vColSource != 0 (particles fade via vertex alpha).
        std::uint32_t vColSource = 0;
        if (hasCol) {
            if (rs->matSrcDiffuse == D3DMCS_COLOR1) vColSource = 2;
            else if (rs->matSrcEmissive == D3DMCS_COLOR1) vColSource = 1;
        }

        // TEMP AT3 lighting-mismatch diagnostic (remove after triage): dump each first-seen captured
        // source-name's full state — FVF layout (rule out a wrong normal offset), lighting/vColSource/
        // material (the frag's lit path), and whether stage 1+ carries a texture (multi-map: the frag
        // only samples the BASE map, so a dark/detail/glow blend renders wrong). Keyed on the name ptr.
        {
            static std::unordered_set<const void*> s_capDiagSeen;
            const char* dname = MGE::GeometryCache::resolveTextureName(rs->texture);
            const void* dkey = dname ? (const void*)dname : (const void*)rs->texture;
            if (s_capDiagSeen.insert(dkey).second && s_capDiagSeen.size() <= 256) {
                const int st1 = (int)frs->stage[1].colorOp, st2 = (int)frs->stage[2].colorOp, st3 = (int)frs->stage[3].colorOp;
                LOG::logline(">> [cap-diag] %s fvf=0x%X stride=%u norm=%d@%u col=%d@%u uv=%d@%u "
                             "vcs=%u lit=%u matD=(%.2f,%.2f,%.2f) matA=%.2f matE=(%.2f,%.2f,%.2f) "
                             "srcD=%u srcE=%u blend=%u/%u slot=%u stageOps=[%d,%d,%d,%d] z=%u/%u/%u cull=%u",
                             dname ? dname : "(null)", (unsigned)rs->fvf, (unsigned)stride,
                             (int)hasNorm, (unsigned)normOff, (int)hasCol, (unsigned)colOff, (int)hasUV, (unsigned)uvOff,
                             vColSource, (unsigned)rs->useLighting,
                             frs->material.diffuse.r, frs->material.diffuse.g, frs->material.diffuse.b,
                             frs->material.diffuse.a,
                             frs->material.emissive.r, frs->material.emissive.g, frs->material.emissive.b,
                             (unsigned)rs->matSrcDiffuse, (unsigned)rs->matSrcEmissive,
                             (unsigned)rs->srcBlend, (unsigned)rs->destBlend, texIndex,
                             (int)frs->stage[0].colorOp, st1, st2, st3,
                             (unsigned)rs->zEnable, (unsigned)rs->zFunc, (unsigned)rs->zWrite, (unsigned)rs->cullMode);
            }
        }

        // Lock VB whole-remainder from vbOffset + IB (computeBoundingBox's exact flags); graceful drop.
        void* pVerts = nullptr;
        if (FAILED(rs->vb->Lock(rs->vbOffset, 0, &pVerts, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) {
            if (g_capDropLock++ == 0) LOG::logline("!! [alpha-cap] VB lock failed — dropping");
            return;
        }
        void* pIdx = nullptr;
        if (FAILED(rs->ib->Lock(0, 0, &pIdx, D3DLOCK_READONLY | D3DLOCK_NOSYSLOCK))) {
            rs->vb->Unlock();
            if (g_capDropLock++ == 0) LOG::logline("!! [alpha-cap] IB lock failed — dropping");
            return;
        }
        D3DINDEXBUFFER_DESC ibd; rs->ib->GetDesc(&ibd);
        const bool is16 = (ibd.Format == D3DFMT_INDEX16);

        // Copy the vertex window [baseIndex+minIndex, +vertCount) → captured VB, building the
        // model-space bbox for the centroid. (The host adds vertexBase to each index, so indices
        // are rebased to 0 within this window below.)
        const std::uint32_t vBase = (std::uint32_t)g_capInVerts.size();
        const UINT srcVBase = rs->baseIndex + rs->minIndex;
        float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
        for (UINT j = 0; j < rs->vertCount; ++j) {
            const BYTE* v = (const BYTE*)pVerts + (size_t)(srcVBase + j) * stride;
            const float* p = (const float*)v;
            IPC::GeomVertexWire out;
            out.px = p[0]; out.py = p[1]; out.pz = p[2];
            if (hasNorm) { const float* n = (const float*)(v + normOff); out.nx = n[0]; out.ny = n[1]; out.nz = n[2]; }
            else { out.nx = 0.0f; out.ny = 0.0f; out.nz = 1.0f; }
            out.color = (vColSource != 0) ? *(const std::uint32_t*)(v + colOff) : 0xFFFFFFFFu;
            if (hasUV) { const float* t = (const float*)(v + uvOff); out.u = t[0]; out.v = t[1]; }
            else { out.u = 0.0f; out.v = 0.0f; }
            g_capInVerts.push_back(out);
            for (int c = 0; c < 3; ++c) { mn[c] = std::min(mn[c], p[c]); mx[c] = std::max(mx[c], p[c]); }
        }

        // Copy primCount*3 indices from startIndex, rebased by -minIndex → [0, vertCount). Any
        // rebased value out of uint16 → drop the whole record (roll back the pushed verts+indices).
        const std::uint32_t iBase = (std::uint32_t)g_capInIdx.size();
        bool idxDrop = false;
        for (UINT i = 0; i < idxCount; ++i) {
            const UINT raw = is16 ? ((const WORD*)pIdx)[rs->startIndex + i]
                                  : ((const DWORD*)pIdx)[rs->startIndex + i];
            const long rebased = (long)raw - (long)rs->minIndex;
            if (rebased < 0 || rebased > 0xFFFF) { idxDrop = true; break; }
            g_capInIdx.push_back((std::uint16_t)rebased);
        }
        rs->ib->Unlock();
        rs->vb->Unlock();

        if (idxDrop) {
            g_capInVerts.resize(vBase);
            g_capInIdx.resize(iBase);
            if (g_capDropIdx32++ == 0) LOG::logline("!! [alpha-cap] index rebase out of uint16 — dropping");
            return;
        }
        if (mn[0] > mx[0]) { g_capInVerts.resize(vBase); g_capInIdx.resize(iBase); return; }

        // World-space centroid via worldTransforms[0] (model-space bbox center → world). The
        // camera-relative subtraction is applied at emit with the CURRENT eyePos (no swim).
        const float cx = 0.5f * (mn[0] + mx[0]), cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
        const D3DXMATRIX& w = rs->worldTransforms[0];

        CapturedAlphaRec rec;
        rec.vertexBase = vBase; rec.vertexCount = rs->vertCount;
        rec.indexBase = iBase;  rec.indexCount = idxCount;
        memcpy(rec.world, &w, 16 * sizeof(float));   // D3DXMATRIX is row-major (host convention)
        rec.centroid[0] = cx * w._11 + cy * w._21 + cz * w._31 + w._41;
        rec.centroid[1] = cx * w._12 + cy * w._22 + cz * w._32 + w._42;
        rec.centroid[2] = cx * w._13 + cy * w._23 + cz * w._33 + w._43;
        rec.texIndex = texIndex;
        rec.srcBlend = rs->srcBlend; rec.destBlend = rs->destBlend;
        rec.alphaRef = rs->alphaTest
            ? (float)(rs->alphaRef + (rs->alphaFunc == D3DCMP_GREATER ? 1 : 0)) / 255.0f : 0.0f;
        rec.vColSource = vColSource;
        // FFP-unlit approximation (verify in-game): unlit draws (particles) get zero diffuse/ambient
        // + white emissive so the frag emits texture * vcol; lit draws pass the material through.
        const bool vfxLit = rs->useLighting != 0 && lightrs && lightrs->deviceAmbient.r >= 1.0f
                         && lightrs->deviceAmbient.g >= 1.0f && lightrs->deviceAmbient.b >= 1.0f;
        if (rs->useLighting == 0) {
            rec.matDiffuse[0] = rec.matDiffuse[1] = rec.matDiffuse[2] = 0.0f;
            rec.matAmbient[0] = rec.matAmbient[1] = rec.matAmbient[2] = 0.0f;
            rec.matEmissive[0] = rec.matEmissive[1] = rec.matEmissive[2] = 1.0f;
        } else if (vfxLit) {
            // MW's VFX LIGHTING. Spell effects (WorldVFXRoot: the Shield capsule, its sparks, cast
            // glows) are drawn under a pure-WHITE device ambient with only the dim sun light active
            // (measured, Telvanni interior), so MW's fixed function gives saturate(emissive +
            // matAmbient) — the sparks (emissive 0, ambient 1) at full texture brightness, the capsule
            // (emissive ~1 + purple ambient) saturated white. The host's real, dark room ambient made
            // them dim and the lights over-bright. Fold MW's own result into the emissive and draw
            // them as the unlit flames are drawn. The sun's diffuse term is dropped: it is dim and
            // saturate() swallows it in every case measured. Scene draws (smoke: ambient 0, real
            // point lights) never see a white device ambient and keep the lit path. The record is
            // flagged kAlphaFfpFolded so the host also drops its vertex-colour x light term.
            const D3DCOLORVALUE& da = lightrs->deviceAmbient;
            auto sat = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
            rec.matDiffuse[0] = rec.matDiffuse[1] = rec.matDiffuse[2] = 0.0f;
            rec.matAmbient[0] = rec.matAmbient[1] = rec.matAmbient[2] = 0.0f;
            rec.matEmissive[0] = sat(frs->material.emissive.r + frs->material.ambient.r * da.r);
            rec.matEmissive[1] = sat(frs->material.emissive.g + frs->material.ambient.g * da.g);
            rec.matEmissive[2] = sat(frs->material.emissive.b + frs->material.ambient.b * da.b);
        } else {
            rec.matDiffuse[0]  = frs->material.diffuse.r;  rec.matDiffuse[1]  = frs->material.diffuse.g;  rec.matDiffuse[2]  = frs->material.diffuse.b;
            rec.matAmbient[0]  = frs->material.ambient.r;  rec.matAmbient[1]  = frs->material.ambient.g;  rec.matAmbient[2]  = frs->material.ambient.b;
            rec.matEmissive[0] = frs->material.emissive.r; rec.matEmissive[1] = frs->material.emissive.g; rec.matEmissive[2] = frs->material.emissive.b;
        }
        rec.matAlpha = frs->material.diffuse.a;
        rec.stageCount = capStageCount;
        rec.stages[0] = capStages[0]; rec.stages[1] = capStages[1]; rec.stages[2] = capStages[2];
        // The cull mode MW rasterized this DIP with: NONE = two-sided; CW = MW's ORDINARY
        // single-sided state (measured: the Shield capsule, flames and spell glows all draw CW;
        // smoke draws NONE) = the host's unmirrored back-cull; CCW = MW's flip for a mirrored
        // transform. Copying it (rather than pinning two-sided) is what keeps a closed additive
        // shell — the Shield capsule — to one layer. A quad MW showed stays shown.
        rec.cullFlags = (rs->cullMode == D3DCULL_NONE) ? IPC::kAlphaCullTwoSided
                      : (rs->cullMode == D3DCULL_CCW)  ? IPC::kAlphaCullMirrored : 0u;
        if (vfxLit) rec.cullFlags |= IPC::kAlphaFfpFolded;
        g_capInRecs.push_back(rec);
    }

    // Part A upload accounting: the geometry cache tags each host geom reship by cause.
    void noteUpload(std::uint8_t cat, std::uint32_t bytes) {
        if (cat >= kUpCount) cat = kUpOther;
        g_upFrame.parts[cat] += 1; g_upFrame.bytes[cat] += bytes;
    }

    // ---- Geometry CONTENT probe (MGE_GEOM_CONTENT_PROBE=1) -----------------------------------------
    // MEASUREMENT for a content-keyed host mesh cache ("DL is same meshes, maybe that cache can be
    // reused for cell loads"). Uploads are keyed per INSTANCE (cache key = shape) and the host drops
    // them at every load, so each copy of a rock uploads its own geometry, and a revisit or a cell
    // built from the same kit re-uploads all of it. This hashes every shipped part's vertex+index
    // bytes and, per window between two loads, sorts the bytes into:
    //   new      content never shipped before this session
    //   earlier  shipped in an EARLIER window (the host had it, the load threw it away)
    //   repeat   shipped earlier in THIS window by ANOTHER instance (another copy of the same mesh)
    //   resend   shipped earlier in this window by the SAME instance (a re-upload, not instancing)
    // earlier + repeat is what a content-keyed cache would not have to upload; resend is a separate
    // problem (the per-instance dedup missing its own earlier copy). Off by default: the hash reads
    // every uploaded byte once (~32 MB on a load).
    // A fifth class, aliased, counts what GEOMETRY DEDUP did NOT ship: instances sent as a header-only
    // kGeomFlagAlias record (their bytes are what would otherwise have landed in repeat).
    struct ContentWindow {
        std::uint64_t bytes[3][5] = {};   // [kind: static, skinned, multimap][new, earlier, repeat, resend, aliased]
        std::uint32_t parts[3][5] = {};
    };
    struct ContentSeen {
        std::uint32_t window;
        std::uint32_t key;      // the instance that shipped it last
    };
    ContentWindow                                  g_contentWin;
    std::unordered_map<std::uint64_t, ContentSeen> g_contentSeen;   // content hash -> last window / key
    std::uint32_t                                  g_contentWindowId = 0;

    bool contentProbeOn() {
        static const bool on = [] {
            const char* e = std::getenv("MGE_GEOM_CONTENT_PROBE");
            return e && e[0] == '1';
        }();
        return on;
    }

    std::uint64_t hashBytes(const void* p, std::size_t n, std::uint64_t h) {
        const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t w;
            memcpy(&w, b + i, 8);
            h ^= w;
            h *= 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        for (; i < n; ++i) {
            h ^= b[i];
            h *= 0x100000001B3ull;
        }
        return h ^ (std::uint64_t)n;
    }

    // GEOMETRY DEDUP content hash, built for THIS client: it is 32-bit x86, where hashBytes' 64-bit
    // multiply is emulated (three imuls) and every step waits on the last — 3.2 GB/s, ~22 ms for one
    // exterior's first sights. xxHash32's round instead: four INDEPENDENT 32-bit lanes over 16-byte
    // stripes, so the multiplies overlap. The 128-bit state folds to 64 bits through two different
    // projections; the dedup key also requires equal vertex and index counts, and each buffer's tail
    // is mixed with its length known from those counts, so the two-buffer stream is unambiguous.
    struct ContentHasher {
        static constexpr std::uint32_t P1 = 2654435761u, P2 = 2246822519u, P3 = 3266489917u,
                                       P4 = 668265263u,  P5 = 374761393u;
        static std::uint32_t rotl(std::uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }
        static std::uint32_t avalanche(std::uint32_t h) {
            h ^= h >> 15; h *= P2; h ^= h >> 13; h *= P3; h ^= h >> 16;
            return h;
        }
        std::uint32_t v[4] = { P1 + P2, P2, 0u, 0u - P1 };

        void update(const void* p, std::size_t n) {
            const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
            std::uint32_t a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
            std::size_t i = 0;
            for (; i + 16 <= n; i += 16) {
                std::uint32_t w[4];
                memcpy(w, b + i, 16);
                a0 = rotl(a0 + w[0] * P2, 13) * P1;
                a1 = rotl(a1 + w[1] * P2, 13) * P1;
                a2 = rotl(a2 + w[2] * P2, 13) * P1;
                a3 = rotl(a3 + w[3] * P2, 13) * P1;
            }
            for (; i + 4 <= n; i += 4) {
                std::uint32_t w;
                memcpy(&w, b + i, 4);
                a0 = rotl(a0 + w * P3, 17) * P4;
            }
            for (; i < n; ++i) {
                a1 = rotl(a1 + b[i] * P5, 11) * P1;
            }
            v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
        }

        std::uint64_t finish() const {
            const std::uint32_t lo = avalanche(rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18));
            const std::uint32_t hi = avalanche((v[0] * P3) ^ rotl(v[1], 9)) + avalanche((v[2] * P4) ^ rotl(v[3], 23));
            return ((std::uint64_t)hi << 32) | lo;
        }
    };

    void noteContent(int kind, std::uint32_t key, const void* verts, std::size_t vbBytes, const void* indices, std::size_t ibBytes) {
        if (!contentProbeOn()) {
            return;
        }
        const std::uint64_t h = hashBytes(indices, ibBytes, hashBytes(verts, vbBytes, 0xCBF29CE484222325ull + (std::uint64_t)kind));
        const std::uint64_t bytes = vbBytes + ibBytes;
        auto it = g_contentSeen.find(h);
        int cls;
        if (it == g_contentSeen.end()) {
            cls = 0;
            g_contentSeen.emplace(h, ContentSeen{ g_contentWindowId, key });
        } else {
            if (it->second.window != g_contentWindowId) {
                cls = 1;
            } else {
                cls = (it->second.key == key) ? 3 : 2;
            }
            it->second = ContentSeen{ g_contentWindowId, key };
        }
        g_contentWin.bytes[kind][cls] += bytes;
        ++g_contentWin.parts[kind][cls];
    }

    // 1b-0 SOURCE-SHARING probe (tasks/forge-geometry-dedup.md, rides MGE_GEOM_CONTENT_PROBE). The
    // per-source memo plan assumes the placed copies of one NIF share their NiTriShapeData (modelId).
    // Per window, over the first uploads the dedup hash runs on: distinct sources {modelId, vc} against
    // distinct content keys; instances whose source was already seen with the SAME key (the hashes a
    // memo would skip, and how many of those land on a live block, skipping the wire build too); and
    // sources that produced MORE than one key — per-instance wire inputs (baseUV, vcol routing, sky
    // unblend) or a pointer freed and recycled inside the window. Those are what a memo would get WRONG.
    struct SrcSeen { ContentKey ck; std::uint32_t instances; bool multi; };
    struct SrcProbe {
        std::unordered_map<std::uint64_t, SrcSeen>               bySrc;
        std::unordered_set<ContentKey, ContentKeyHash>           keys;
        std::uint32_t hashed = 0, memoHits = 0, memoOnBlock = 0, multiSrc = 0;
        std::uint64_t hashedBytes = 0, memoBytes = 0;
        double        hashMs = 0.0, memoHashMs = 0.0;
        double        gateFirstMs = 0.0, gateRepeatMs = 0.0, wireMs = 0.0;
        std::uint32_t gateFirstN = 0, gateRepeatN = 0, wireN = 0;
    };
    SrcProbe      g_srcProbe;
    std::uint32_t g_srcMultiLogged = 0;   // session-wide cap on the per-source examples

    double contentProbeClockMs() { return nowMs(); }

    void noteCaptureCostMs(bool firstSight, double gateHashMs, double wireBuildMs) {
        if (firstSight) { g_srcProbe.gateFirstMs += gateHashMs; ++g_srcProbe.gateFirstN; }
        else            { g_srcProbe.gateRepeatMs += gateHashMs; ++g_srcProbe.gateRepeatN; }
        if (wireBuildMs >= 0.0) { g_srcProbe.wireMs += wireBuildMs; ++g_srcProbe.wireN; }
    }

    void noteSrcProbe(std::uint32_t key, std::uint32_t modelId, const ContentKey& ck, double hashMs,
                      bool blockLive, std::size_t bytes) {
        if (!contentProbeOn()) {
            return;
        }
        SrcProbe& p = g_srcProbe;
        ++p.hashed;
        p.hashedBytes += bytes;
        p.hashMs += hashMs;
        p.keys.insert(ck);
        const std::uint64_t src = ((std::uint64_t)modelId << 32) | ck.vc;
        auto it = p.bySrc.find(src);
        if (it == p.bySrc.end()) {
            p.bySrc.emplace(src, SrcSeen{ ck, 1u, false });
            return;
        }
        ++it->second.instances;
        if (it->second.ck == ck) {
            ++p.memoHits;
            p.memoBytes += bytes;
            p.memoHashMs += hashMs;
            if (blockLive) { ++p.memoOnBlock; }
            return;
        }
        if (!it->second.multi) {
            it->second.multi = true;
            ++p.multiSrc;
        }
        if (g_srcMultiLogged < 16) {
            ++g_srcMultiLogged;
            LOG::logline("   [geom-src] multi-key source data=%08X vc=%u ic %u vs %u, hash %016llX vs %016llX, key=%08X (instance %u)",
                         modelId, ck.vc, it->second.ck.ic, ck.ic,
                         (unsigned long long)it->second.ck.hash, (unsigned long long)ck.hash, key,
                         it->second.instances);
        }
    }

    void srcProbeWindowEnd() {
        const SrcProbe& p = g_srcProbe;
        LOG::logline(">> [geom-src] window %u: dedup hash %u first sights %.1f MB %.2f ms | sources %zu, content keys %zu, multi-key sources %u | memo would skip %u hashes (%.1f MB, %.2f ms), %u onto a live block | gate hash %.2f ms / %u first sights, %.2f ms / %u re-uploads | wire build %.2f ms / %u",
                     g_contentWindowId, p.hashed, p.hashedBytes / 1048576.0, p.hashMs,
                     p.bySrc.size(), p.keys.size(), p.multiSrc,
                     p.memoHits, p.memoBytes / 1048576.0, p.memoHashMs, p.memoOnBlock,
                     p.gateFirstMs, p.gateFirstN, p.gateRepeatMs, p.gateRepeatN, p.wireMs, p.wireN);
        g_srcProbe = SrcProbe{};
    }

    void noteContentAliased(std::uint8_t kind, std::size_t bytes) {
        if (!contentProbeOn()) {
            return;
        }
        g_contentWin.bytes[kind][4] += bytes;
        ++g_contentWin.parts[kind][4];
    }

    // One line per window, at the load that ends it.
    void contentProbeWindowEnd(unsigned frame) {
        if (!contentProbeOn()) {
            return;
        }
        static const char* kKind[3] = { "static", "skinned", "multimap" };
        std::uint64_t tot[5] = {};
        for (int k = 0; k < 3; ++k) {
            for (int c = 0; c < 5; ++c) {
                tot[c] += g_contentWin.bytes[k][c];
            }
        }
        const std::uint64_t all = tot[0] + tot[1] + tot[2] + tot[3];
        LOG::logline(">> [geom-content] window %u ending at frame %u: %.1f MB shipped = new %.1f | earlier %.1f | repeat %.1f | resend %.1f MB  (content cache saves %.0f%%, unique hashes this session %zu) | aliased (not shipped) %.1f MB",
                     g_contentWindowId, frame, all / 1048576.0, tot[0] / 1048576.0, tot[1] / 1048576.0,
                     tot[2] / 1048576.0, tot[3] / 1048576.0, all ? 100.0 * (tot[1] + tot[2]) / all : 0.0,
                     g_contentSeen.size(), tot[4] / 1048576.0);
        for (int k = 0; k < 3; ++k) {
            const std::uint64_t kb = g_contentWin.bytes[k][0] + g_contentWin.bytes[k][1] + g_contentWin.bytes[k][2] + g_contentWin.bytes[k][3];
            if (kb == 0 && g_contentWin.bytes[k][4] == 0) {
                continue;
            }
            LOG::logline("   [geom-content]   %-8s %.1f MB in %u parts: new %.1f MB/%u | earlier %.1f MB/%u | repeat %.1f MB/%u | resend %.1f MB/%u | aliased %.1f MB/%u",
                         kKind[k], kb / 1048576.0,
                         g_contentWin.parts[k][0] + g_contentWin.parts[k][1] + g_contentWin.parts[k][2] + g_contentWin.parts[k][3],
                         g_contentWin.bytes[k][0] / 1048576.0, g_contentWin.parts[k][0],
                         g_contentWin.bytes[k][1] / 1048576.0, g_contentWin.parts[k][1],
                         g_contentWin.bytes[k][2] / 1048576.0, g_contentWin.parts[k][2],
                         g_contentWin.bytes[k][3] / 1048576.0, g_contentWin.parts[k][3],
                         g_contentWin.bytes[k][4] / 1048576.0, g_contentWin.parts[k][4]);
        }
        srcProbeWindowEnd();
        g_contentWin = ContentWindow{};
        ++g_contentWindowId;
    }

    static_assert(kContentStatic == kGeomStatic && kContentSkinned == kGeomSkinned &&
                  kContentMultiMap == kGeomMultiMap, "cache-side GeomKind must match kContent*");

    // The prologue every capture shares. False: the key already holds this exact identity, nothing
    // to ship. Otherwise assigns the key's stable host slot (reused on re-upload so the host frees and
    // rebuilds in place), latches whether this is the key's first upload, drains the staging blob if
    // full and drops the slot's block ref, so the dedup lookup that follows sees the post-flush table.
    bool beginCapture(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                      std::uint32_t vertexCount, bool forceReupload,
                      std::uint32_t& slot, bool& firstUpload) {
        // Skip only if the SAME object (modelId), same shape (vertexCount) and same revision
        // was already shipped. Keying on revision alone aliased recycled NiTriShape* keys (a
        // freed object's key+slot inherited by a new mesh with a colliding revisionID).
        // forceReupload (SK1 sky dome) bypasses this — its vertex colours change every frame
        // without a revisionID bump, so the dedup would otherwise freeze the gradient.
        auto rev = g_uploadedRev.find(key);
        if (!forceReupload && rev != g_uploadedRev.end() && rev->second.id == modelId &&
            rev->second.vc == vertexCount && rev->second.rev == revision) {
            return false;
        }
        auto ks = g_keySlot.find(key);
        if (ks != g_keySlot.end()) {
            slot = ks->second.slot;
        } else {
            slot = g_nextSlot++;
            g_keySlot.emplace(key, SlotInfo{ slot });
        }
        // Latched BEFORE drainPendingIfFull: that can run a whole flushGeometry, whose eviction drain
        // erases g_uploadedRev entries (and with them, possibly, `rev`).
        firstUpload = (rev == g_uploadedRev.end());
        drainPendingIfFull();
        // GEOMETRY DEDUP. A re-upload of a slot that holds a block ref drops it first — the host's
        // rebuild path releases the slot's range the same way — and ships plain (block 0), so a
        // morphing mesh keeps the sameShape/streak path it always had. Only a key's FIRST upload
        // (no prior g_uploadedRev entry) may share. A recycled key's slot may hold a block too.
        dropBlockRef(slot);
        return true;
    }

    // Ship `slot` as a header-only ALIAS onto block `bc` (live, or cold and revived here).
    void emitAlias(std::uint8_t kind, std::uint32_t key, std::uint32_t slot, std::uint16_t revision,
                   std::uint32_t modelId, std::uint32_t vertexCount,
                   std::unordered_map<ContentKey, BlockRef, ContentKeyHash>::iterator bc) {
        BlockRef& b = bc->second;   // b.bytes = this part's vertex + index bytes (same vc, ic, kind)
        IPC::GeomPartWire ah = {};
        ah.slot       = slot;
        ah.revisionID = revision;
        ah.flags      = IPC::kGeomFlagAlias;   // vertexCount = indexCount = 0 -> header-only
        ah.block      = b.block;
        const std::size_t at = g_pendingBlob.size();
        g_pendingBlob.resize(at + sizeof(ah));
        memcpy(g_pendingBlob.data() + at, &ah, sizeof(ah));
        ++g_pendingParts;
        noteWindowPart(sizeof(ah));
        if (b.cold) {
            // Kept across a load (phase 2): the host still holds it under its pin.
            g_coldBlocks.erase(b.coldIt);
            g_coldBytes -= b.bytes;
            b.cold = false;
            ++g_aliasStats.revived;
            g_aliasStats.revivedBytes += b.bytes;
        }
        ++b.refs;
        g_slotBlock.emplace(slot, bc->first);
        g_uploadedRev[key] = { modelId, vertexCount, revision };
        ++g_aliasStats.aliases;
        g_aliasStats.aliasedBytes += b.bytes;
        ++g_aliasStats.kindAliases[kind];
        g_aliasStats.kindAliasedBytes[kind] += b.bytes;
        noteContentAliased(kind, b.bytes);
    }

    // GEOMETRY DEDUP, every kind: hash the part's content and either ship a header-only ALIAS onto the
    // live (or cold) block holding it — returns true, the caller ships nothing more — or make this
    // upload the block's owner (hdr.block + kGeomFlagPinned set; the caller ships the payload). The
    // caller decides eligibility (a key's first upload, no uvAnim, not forced) and must already have
    // run beginCapture, so the lookup sees the post-flush block table. `hashOut` gets the hash.
    bool aliasOrRegister(std::uint8_t kind, std::uint32_t key, std::uint32_t slot,
                         std::uint16_t revision, std::uint32_t modelId,
                         const void* verts, std::size_t vbBytes,
                         const std::uint16_t* indices, std::size_t ibBytes,
                         std::uint32_t vertexCount, std::uint32_t indexCount,
                         IPC::GeomPartWire& hdr, std::uint64_t* hashOut) {
        if (!geomAliasKindOn(kind)) {
            return false;
        }
        const double tHash0 = nowMs();
        ContentKey ck;
        {
            MGE_ZoneScopedN("geom:contentHash");
            ContentHasher hasher;
            hasher.update(verts, vbBytes);
            hasher.update(indices, ibBytes);
            ck = ContentKey{ hasher.finish(), vertexCount, indexCount, kind };
        }
        const double hashMs = nowMs() - tHash0;
        g_aliasStats.hashMs += hashMs;
        if (hashOut) {
            *hashOut = ck.hash;
        }
        auto bc = g_blockByContent.find(ck);
        noteSrcProbe(key, modelId, ck, hashMs, bc != g_blockByContent.end(), vbBytes + ibBytes);
        if (bc != g_blockByContent.end()) {
            emitAlias(kind, key, slot, revision, modelId, vertexCount, bc);
            return true;
        }
        hdr.block = ++g_nextBlock;
        const bool pin = geomKeepBytes() != 0;
        if (pin) {
            hdr.flags |= IPC::kGeomFlagPinned;
        }
        g_blockByContent.emplace(ck, BlockRef{ hdr.block, 1u, (std::uint32_t)(vbBytes + ibBytes),
                                               pin, false, {} });
        g_slotBlock.emplace(slot, ck);
        ++g_aliasStats.blocks;
        ++g_aliasStats.kindBlocks[kind];
        return false;
    }

    void captureGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                         const IPC::GeomVertexWire* verts, std::uint32_t vertexCount,
                         const std::uint16_t* indices, std::uint32_t indexCount,
                         bool forceReupload,
                         const std::uint8_t* uvAnim, std::uint16_t uvAnimBytes,
                         std::uint64_t* hashOut) {
        if (!wantsGeometryCapture() || !verts || !indices || !vertexCount || !indexCount) {
            return;
        }
        std::uint32_t slot;
        bool firstUpload;
        if (!beginCapture(key, revision, modelId, vertexCount, forceReupload, slot, firstUpload)) {
            return;
        }

        IPC::GeomPartWire hdr = {};
        hdr.slot        = slot;
        hdr.revisionID  = revision;
        hdr.vertexCount = vertexCount;
        hdr.indexCount  = indexCount;
        if (uvAnim && uvAnimBytes) {
            hdr.flags      |= IPC::kGeomFlagUVAnim;
            hdr.uvAnimBytes = uvAnimBytes;
        }
        const std::size_t vbBytes = (std::size_t)vertexCount * sizeof(IPC::GeomVertexWire);
        const std::size_t ibBytes = (std::size_t)indexCount * sizeof(std::uint16_t);

        // GEOMETRY DEDUP: a block is plain, unanimated static content.
        if (firstUpload && !forceReupload && !hdr.uvAnimBytes &&
            aliasOrRegister(kContentStatic, key, slot, revision, modelId, verts, vbBytes,
                            indices, ibBytes, vertexCount, indexCount, hdr, hashOut)) {
            return;
        }

        const std::size_t at = g_pendingBlob.size();
        g_pendingBlob.resize(at + sizeof(hdr) + vbBytes + ibBytes + hdr.uvAnimBytes);
        std::uint8_t* dst = g_pendingBlob.data() + at;
        memcpy(dst, &hdr, sizeof(hdr));            dst += sizeof(hdr);
        memcpy(dst, verts, vbBytes);               dst += vbBytes;
        memcpy(dst, indices, ibBytes);             dst += ibBytes;
        if (hdr.uvAnimBytes) { memcpy(dst, uvAnim, hdr.uvAnimBytes); }

        ++g_pendingParts;
        noteWindowPart(sizeof(hdr) + vbBytes + ibBytes + hdr.uvAnimBytes);
        g_uploadedRev[key] = { modelId, vertexCount, revision };
        noteContent(0, key, verts, vbBytes, indices, ibBytes);
    }

    void captureSkinnedGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                                const IPC::SkinnedVertexWire* verts, std::uint32_t vertexCount,
                                const std::uint16_t* indices, std::uint32_t indexCount,
                                std::uint32_t numBones, std::uint64_t* hashOut) {
        if (!wantsGeometryCapture() || !verts || !indices || !vertexCount || !indexCount || numBones == 0) {
            return;
        }
        std::uint32_t slot;
        bool firstUpload;
        if (!beginCapture(key, revision, modelId, vertexCount, false, slot, firstUpload)) {
            return;
        }

        IPC::GeomPartWire hdr = {};
        hdr.slot        = slot;
        hdr.revisionID  = revision;
        hdr.flags       = IPC::kGeomFlagSkinned;
        hdr.vertexCount = vertexCount;
        hdr.indexCount  = indexCount;
        hdr.numBones    = static_cast<std::uint16_t>(numBones);
        const std::size_t vbBytes = (std::size_t)vertexCount * sizeof(IPC::SkinnedVertexWire);
        const std::size_t ibBytes = (std::size_t)indexCount * sizeof(std::uint16_t);
        // GEOMETRY DEDUP phase 3: the bind-pose VB+IB is per-mesh content (bone count and palette
        // travel per DRAW), so every NPC wearing the same part shares one host buffer pair.
        if (firstUpload &&
            aliasOrRegister(kContentSkinned, key, slot, revision, modelId, verts, vbBytes,
                            indices, ibBytes, vertexCount, indexCount, hdr, hashOut)) {
            return;
        }
        const std::size_t at = g_pendingBlob.size();
        g_pendingBlob.resize(at + sizeof(hdr) + vbBytes + ibBytes);
        std::uint8_t* dst = g_pendingBlob.data() + at;
        memcpy(dst, &hdr, sizeof(hdr));            dst += sizeof(hdr);
        memcpy(dst, verts, vbBytes);               dst += vbBytes;
        memcpy(dst, indices, ibBytes);

        ++g_pendingParts;
        noteWindowPart(sizeof(hdr) + vbBytes + ibBytes);
        g_uploadedRev[key] = { modelId, vertexCount, revision };
        noteContent(1, key, verts, vbBytes, indices, ibBytes);
    }

    void captureMultiMapGeometry(std::uint32_t key, std::uint16_t revision, std::uint32_t modelId,
                                 const IPC::GeomVertexWireMM* verts, std::uint32_t vertexCount,
                                 const std::uint16_t* indices, std::uint32_t indexCount,
                                 const std::uint8_t* uvAnim, std::uint16_t uvAnimBytes,
                                 std::uint64_t* hashOut) {
        if (!wantsGeometryCapture() || !verts || !indices || !vertexCount || !indexCount) {
            return;
        }
        std::uint32_t slot;
        bool firstUpload;
        if (!beginCapture(key, revision, modelId, vertexCount, false, slot, firstUpload)) {
            return;
        }

        IPC::GeomPartWire hdr = {};
        hdr.slot        = slot;
        hdr.revisionID  = revision;
        hdr.flags       = IPC::kGeomFlagMultiMap;
        hdr.vertexCount = vertexCount;
        hdr.indexCount  = indexCount;
        if (uvAnim && uvAnimBytes) {
            hdr.flags      |= IPC::kGeomFlagUVAnim;
            hdr.uvAnimBytes = uvAnimBytes;
        }
        const std::size_t vbBytes = (std::size_t)vertexCount * sizeof(IPC::GeomVertexWireMM);
        const std::size_t ibBytes = (std::size_t)indexCount * sizeof(std::uint16_t);
        // GEOMETRY DEDUP phase 3 — uvAnim parts stay private, as uvAnim statics do.
        if (firstUpload && !hdr.uvAnimBytes &&
            aliasOrRegister(kContentMultiMap, key, slot, revision, modelId, verts, vbBytes,
                            indices, ibBytes, vertexCount, indexCount, hdr, hashOut)) {
            return;
        }
        const std::size_t at = g_pendingBlob.size();
        g_pendingBlob.resize(at + sizeof(hdr) + vbBytes + ibBytes + hdr.uvAnimBytes);
        std::uint8_t* dst = g_pendingBlob.data() + at;
        memcpy(dst, &hdr, sizeof(hdr));            dst += sizeof(hdr);
        memcpy(dst, verts, vbBytes);               dst += vbBytes;
        memcpy(dst, indices, ibBytes);             dst += ibBytes;
        if (hdr.uvAnimBytes) { memcpy(dst, uvAnim, hdr.uvAnimBytes); }

        ++g_pendingParts;
        noteWindowPart(sizeof(hdr) + vbBytes + ibBytes + hdr.uvAnimBytes);
        g_uploadedRev[key] = { modelId, vertexCount, revision };
        noteContent(2, key, verts, vbBytes, indices, ibBytes);
    }

    // Dedup 1b-1: a repeat instance of a source whose content hash the cache memoised. Alias it onto
    // the block without building or hashing anything. Only a key's FIRST upload is eligible, as in
    // the captures; anything else returns false before touching state so the capture runs as usual.
    bool captureAliasKnown(std::uint8_t kind, std::uint32_t key, std::uint16_t revision,
                           std::uint32_t modelId, std::uint32_t vertexCount, std::uint32_t indexCount,
                           std::uint64_t hash) {
        if (!wantsGeometryCapture() || !vertexCount || !indexCount || !geomAliasKindOn(kind)) {
            return false;
        }
        auto rev = g_uploadedRev.find(key);
        if (rev != g_uploadedRev.end()) {
            // Already shipped: the capture's identity early-out, or a re-upload (ships plain).
            return rev->second.id == modelId && rev->second.vc == vertexCount && rev->second.rev == revision;
        }
        std::uint32_t slot;
        bool firstUpload;
        beginCapture(key, revision, modelId, vertexCount, false, slot, firstUpload);
        auto bc = g_blockByContent.find(ContentKey{ hash, vertexCount, indexCount, kind });
        if (bc == g_blockByContent.end()) {
            // The block died inside the window. The capture re-runs beginCapture, which is a no-op
            // now (no g_uploadedRev entry, slot assigned, staging just drained, no block ref held),
            // then hashes and owns a new block.
            ++g_aliasStats.memoMisses;
            return false;
        }
        emitAlias(kind, key, slot, revision, modelId, vertexCount, bc);
        ++g_aliasStats.memoAliases;
        return true;
    }

    void shutdown() {
        kaReclaim();
        g_ka.baseValid = false;
        // Tier 1b: stop the produce worker BEFORE draining/releasing anything it may touch —
        // no-op if it was never started (produce-off-main stayed OFF the whole session).
        g_produceWorker.stop();
        g_texIo.stop();   // after the produce worker (its only submitter besides main): reads in flight finish
        // Never tear down with a host RenderFrame still pending (deferred or not):
        // drain it so the host isn't mid-frame and the window guard isn't latched
        // if the seam comes back up.
        if (g_client && g_kick.rpcPending) {
            g_client->renderSceneFinish(nullptr);
        }
        if (g_hostZoneOpen) { MGE_TracyHostFrameEnd(g_hostZoneCtx); g_hostZoneOpen = false; }
        g_kick = KickState{};
        dropPendingCopy();   // a parked copy has nothing to copy into once this releases
        // The stream lane's window is the host worker's until its batch completes.
        if (g_client) { g_client->streamUploadDrain(); }
        {
            std::lock_guard<std::mutex> lk(g_texResidencyMx);
            g_texStreamFlight.clear();
        }
        releaseAll();
        g_geomVec.reset();
        g_drawVec.reset();
        g_skinnedVec.reset();
        g_multiMapVec.reset();
        g_lightVec.reset();
        g_skyVec.reset();
        g_alphaVec.reset();
        g_fpDrawVec.reset();
        g_fpSkinnedVec.reset();
        g_fpAlphaVec.reset();
        g_fpMultiMapVec.reset();
        g_pgiEmitVec.reset();
        g_pgiEmitMMVec.reset();
        g_texVec.reset();
        g_texStreamVec.reset();
        g_pendingBlob.clear();
        g_pendingBlob.shrink_to_fit();
        g_drawScratch.clear();
        g_drawScratch.shrink_to_fit();
        g_skinnedScratch.clear();
        g_skinnedScratch.shrink_to_fit();
        g_multiMapScratch.clear();
        g_multiMapScratch.shrink_to_fit();
        g_lightScratch.clear();
        g_lightScratch.shrink_to_fit();
        g_lightGoboScratch.clear();
        g_lightGoboScratch.shrink_to_fit();
        g_skyScratch.clear();
        g_skyScratch.shrink_to_fit();
        g_alphaScratch.clear();
        g_alphaScratch.shrink_to_fit();
        g_fpDrawScratch.clear();
        g_fpDrawScratch.shrink_to_fit();
        g_fpSkinnedScratch.clear();
        g_fpSkinnedScratch.shrink_to_fit();
        g_fpAlphaScratch.clear();
        g_fpAlphaScratch.shrink_to_fit();
        g_fpMultiMapScratch.clear();
        g_fpMultiMapScratch.shrink_to_fit();
        g_pgiEmitScratch.clear();
        g_pgiEmitScratch.shrink_to_fit();
        g_pgiEmitMMScratch.clear();
        g_pgiEmitMMScratch.shrink_to_fit();
        g_texPendingEntries.clear();
        g_texPendingEntries.shrink_to_fit();
        g_texPendingBytes = 0;
        g_pendingParts = 0;
        g_texPendingCount = 0;
        g_keySlot.clear();
        g_uploadedRev.clear();
        clearBlocks();
        g_texSlot.clear();
        g_slotName.clear();
        g_slotLastUsed.clear();
        g_slotBytes.clear();
        g_texFreeSlots.clear();
        g_texStreamQueue.clear();
        g_texRetireSlots.clear();
        g_gridTexQueue.clear();
        g_gridTexPins.clear();
        g_nextSlot = 0;
        g_nextTexSlot = 1;
        g_initOk = false;
        g_enabled = false;
    }
}

// ---------------------------------------------------------------------------
// Client-side Dear ImGui dev panel — drawn by ImGuiWater::onPresent under the F10
// overlay, alongside the Water/Foam panel. Replaces the hardware-key seam A/B
// toggles with clickable controls (some keys, e.g. Scroll Lock for host-cull, are
// missing on compact keyboards). Defined here (not imgui_panels.cpp) so it can reach
// the file-static seam state + DistantLand::hostCullOnly directly; declared extern
// in imgui_panels.cpp. Each control mirrors the equivalent [seam] key in pollDevKeys,
// logging on change so the log reads the same whether toggled by key or click.
// ---------------------------------------------------------------------------
void DrawForgeDevPanel() {
    if (!ImGui::Begin("Forge Dev")) { ImGui::End(); return; }

    // Flip a bool AND log on change (matches the key handlers' >> [seam] lines).
    auto logCheck = [](const char* label, bool& v, const char* msg) {
        if (ImGui::Checkbox(label, &v))
            LOG::logline(">> [seam] %s %s", msg, v ? "ON" : "OFF");
    };

    // GPU capture. This panel exists because some seam keys are missing on compact keyboards,
    // and NUMPAD0 is exactly that kind of key — it was the one A/B with no clickable twin, so a
    // capture simply could not be armed without a numpad. Same latch the key sets, so the host
    // path (armGpuCapture -> StartFrameCapture at the next renderScene) is untouched.
    ImGui::Separator();
    ImGui::Text("GPU capture (RenderDoc)");
    if (ImGui::Button("Capture next host frame")) {
        g_gpuCapturePending = 1u;
        LOG::logline(">> [seam] GPU frame capture requested (panel) — see mgeHost64.log");
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Arms ONE host frame, bracketed by the host itself (mgeHost64 has no Present of\n"
            "its own, so RenderDoc's hotkey would capture a Morrowind frame instead).\n"
            "Needs renderdoc.dll in the HOST process: launch under the RenderDoc UI with\n"
            "'capture child processes', or set MGE_RDOC=1. Writes forge_frame_frameNNN.rdc\n"
            "next to mgeHost64.exe; mgeHost64.log says ARMED / STARTED / WRITTEN.\n"
            "Equivalent to numpad 0.");

    ImGui::Separator();
    logCheck("Frame graph", D3D11Present::frameGraph(), "frame graph");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Time between pictures, one bar each, measured at the present (DXVK_HUD=frametimes turns it on at launch).\n"
            "Grey = Morrowind's frame, blue = keep-alive frame, yellow = loading screen, red = over 1.5x the median.\n"
            "Lines at 16.7 and 33.3 ms; the text is fps, median and worst of the bars shown.");
    {
        bool on = RenderProcess::kaOn();
        if (ImGui::Checkbox("Keep the picture alive while Morrowind loads", &on)) {
            RenderProcess::g_ka.on = on ? 1 : 0;
            LOG::logline(">> [seam] keep-alive frames %s", on ? "ON" : "OFF");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Cell crossings and doors: while Morrowind's own thread is stopped, the host draws the last\n"
                "frame's world again with the clock and the camera carried on (MGE_KEEPALIVE=1 at launch).\n"
                "Off = the picture stands still until Morrowind is back.");
    }

    ImGui::Separator();
    ImGui::Text("Phase 1 - MW-only pipeline");
    logCheck("Host-cull only (frustum set)", DistantLand::hostCullOnly,
             "host-cull-only (Phase 1, frustum set)");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "ON: the Forge produce feeds off the self-contained frustum set (full refresh\n"
            "walk + whole-cache frustum cull); the host Hi-Z GPU cull owns occlusion. The\n"
            "engine MSOC classify is bypassed (was Scroll Lock).\n"
            "OFF: known-good MSOC / live-draw-build path.");

    // MW-ONLY-UI: how much of MW's world the ENGINE is forbidden to traverse. Phase 2 stopped
    // MGE drawing and the proxy rejects MW's draws one by one, but MW still walks its whole
    // scene graph and issues every call first — that traversal is the mwsky/mwdraws time.
    // A combo, not a key: the level must be READABLE. It was invisible before, a level-1
    // session got read as level 3, and the conclusion drawn from it was wrong.
    // INDEPENDENT checkboxes, not a ladder: a cumulative level cannot attribute a symptom to a
    // root. "Smoke vanished at level 2" only ever implied pick, because level 2 culled landscape
    // AND pick together — the conclusion was an inference, not an observation. One box per root
    // makes each answer direct.
    ImGui::Separator();
    ImGui::Text("MW world traversal (appCulled roots)");
    {
        int m = DistantLand::mwWorldSuppress;
        auto bit = [&](const char* label, int flag) {
            bool on = (m & flag) != 0;
            if (ImGui::Checkbox(label, &on)) {
                m = on ? (m | flag) : (m & ~flag);
                DistantLand::mwWorldSuppress = m;
                LOG::logline(">> [seam] MW world suppression mask -> %d (land=%d pick=%d obj=%d)",
                             m, (m & MGE::GeometryCache::kSuppressLand)    ? 1 : 0,
                                (m & MGE::GeometryCache::kSuppressPick)    ? 1 : 0,
                                (m & MGE::GeometryCache::kSuppressObjects) ? 1 : 0);
            }
        };
        bit("suppress landscape", MGE::GeometryCache::kSuppressLand);
        bit("suppress pick objects", MGE::GeometryCache::kSuppressPick);
        bit("suppress world objects", MGE::GeometryCache::kSuppressObjects);
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Forbids the ENGINE from traversing a world root, so it stops walking that\n"
            "subtree and issuing draws the proxy would only reject.\n"
            "Content reaching the host via captureAlphaDraw (world particles, blended fire)\n"
            "exists ONLY because MW really issues the draw - suppressing its root removes it.\n"
            "Toggle ONE at a time to attribute a missing effect to a specific root.\n"
            "Weather/VFX/projectile/spell roots are worldRoot siblings, never suppressed.");

    ImGui::Separator();
    ImGui::Text("Produce worker (NUMPAD8)");
    const char* modes[] = { "OFF (inline)", "FENCED (Tier 1b)", "OVERLAP (Tier 2)",
                            "PARK (fire-at-frame-start)" };
    int mode = (g_produceModeReq >= 0) ? g_produceModeReq : g_produceMode;
    if (ImGui::Combo("produce mode", &mode, modes, 4)) {
        g_produceModeReq = mode;   // applied at the next frame boundary, after a full drain
    }

    ImGui::Separator();
    ImGui::Text("Seam A/B");
    logCheck("Forge composite (F11)", g_enabled, "composite");
    {   // One control for the one mode numpad-* cycles (it used to be two checkboxes, both "numpad *").
        ImGui::Text("Pipelining (numpad *):");
        const int cur = pipeMode();
        for (int m = kPipeOff; m <= kPipeAhead15; ++m) {
            ImGui::SameLine();
            if (ImGui::RadioButton(m == kPipeOff ? "OFF" : m == kPipeAhead1 ? "1-ahead" : "1.5-ahead",
                                   cur == m) && cur != m) {
                setPipeMode(m);
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "OFF: the host frame is finished and copied inside the same MW frame (serial).\n"
                "1-ahead: finish + RT copy at the next frame's start; the host overlaps MW's frame.\n"
                "1.5-ahead: finish at the next frame's start, RT copy at the blit; the host also\n"
                "records its next frame while its GPU draws this one (tasks/forge-pipeline-depth.md).");
    }
    logCheck("FP arm suppression (numpad /)", g_fpSuppressLive, "FP suppression (FP1b)");

    // Live render-scale (supersampling). The host renders into a g_rw x g_rh sub-rect of the fixed
    // g_w x g_h allocation (ceiling x backbuffer); the slider just restamps the render size — no
    // reallocation, no host re-init. 1.0 = native (identical to the pre-feature path).
    {
        float s = g_renderScale;
        // ⚠ The slider's MAX is the live ceiling, not the hard cap. With SSAA off the allocation IS
        // the backbuffer, so there is no sub-rect to grow into and offering 2.0x here would be a
        // control that silently does nothing (ImGui would clamp on the way back in, and the user
        // would be left reading a slider that disagrees with the image).
        const bool ssaaOff = (g_maxRenderScale <= kMinRenderScale);
        ImGui::BeginDisabled(ssaaOff);
        if (ImGui::SliderFloat("Render scale (SSAA)", &s, kMinRenderScale, g_maxRenderScale, "%.2fx")) {
            g_renderScale = s;
            recomputeRenderSize();
            LOG::logline(">> [seam] render scale %.2fx -> render %ux%u (alloc %ux%u, bb %ux%u)",
                         g_renderScale, g_rw, g_rh, g_w, g_h, g_bbW, g_bbH);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered()) {
            if (ssaaOff) {
                ImGui::SetTooltip(
                    "SSAA is OFF (default). The allocation is exactly the backbuffer, which is what\n"
                    "keeps the host's fixed VRAM footprint down — a 2.0x ceiling is 4x the AREA on\n"
                    "17 render targets, reserved whether or not supersampling ever runs, and it is\n"
                    "what pushed this machine over the DXGI budget into driver paging.\n"
                    "To enable: set MGE_RENDER_SCALE=1.5 (up to %.2f) before launch. It has to be a\n"
                    "startup setting because the shared RT is created at the allocation size.",
                    kRenderScaleHardCap);
            } else {
                ImGui::SetTooltip(
                    "Supersampling: host renders the world at scale x backbuffer, downfiltered on\n"
                    "composite. VRAM is fixed at the ceiling (%.2fx) that MGE_RENDER_SCALE asked for;\n"
                    "this only moves the per-frame viewport. UI stays at native res.\n"
                    "1.0x is byte-identical to the native path.",
                    g_maxRenderScale);
            }
        }
        ImGui::SameLine();
        ImGui::Text("(%ux%u)", g_rw, g_rh);
    }

    // EMISSIVE LEVEL (S3 calibration). Multiplies the flux/area gain at draw-list build, so it is
    // live — the per-entry gain itself is computed once at cache-fill and a constant change there
    // needs a rebuild AND a full cache re-walk. See emissiveForDraw() for the model.
    //
    // 1.0 puts the reference paper lantern at k_eff = 2.2 (what the LDR-era constant always aimed at
    // and never reached, because area_ref was a 3.1x underestimate — fixed 2026-08-18 from the
    // measured area=1883.5 logline). 2.05 reaches the MEASURED k_ref of 4.5, which HDR has now made
    // expressible; that is the number to try first.
    {
        // PHYSICAL flux (12-17): a fixture's own light, colour/q in the far tail, carried by its measured
        // emissive area: radiance 4pi*colour/(q*A). Same rule as the far glow core, so near and far lamps
        // agree at the handover. OFF = the 07-16 constant flux (kEmissiveFlux, radius not an input).
        ImGui::Checkbox("Emissive: physical flux of own light (4pi colour/q / area)", &MGE::GeometryCache::g_emissivePhysical);
        float es = MGE::GeometryCache::g_emissiveScale;
        if (ImGui::SliderFloat("Emissive level (x flux/area gain)", &es, 0.0f, 6.0f, "%.2fx")) {
            MGE::GeometryCache::g_emissiveScale = es;
            LOG::logline(">> [emissive] level %.2fx (paper-lantern k_eff %.2f; 2.05x = the measured 4.5)",
                         es, 2.2f * es);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Scales every fixture whose emission came from its own light\n"
                "(emissive = authored x k x lightColour / meshArea). Class RATIOS come from\n"
                "the meshes and do not move; this is the absolute level only.\n\n"
                "1.00x = reference paper lantern at k_eff 2.2\n"
                "2.05x = the MEASURED k_ref of 4.5 (try this first)\n\n"
                "WARNING: pair with Exposure 'Meter statistic' = p90. A single lantern can be\n"
                "69%% of a frame's light energy in 0.23%% of its area (measured), so a frame-MEAN\n"
                "meter chases it and the ROOM goes dark while the lantern looks unchanged.\n"
                "Vanilla candles are unaffected: their meshes author no emissive material at all,\n"
                "so they have no gain to scale.");

        // CEILING on k_eff. flux/area double-counts whenever a fixture has several emissive shapes
        // sharing one light: each claims the FULL flux and divides by its own area, so the smallest
        // wins hardest. light_de_lantern_02 has 8 emissive shapes — glass k_eff 26, flame 402.
        float mk = MGE::GeometryCache::g_emissiveMaxK;
        if (ImGui::SliderFloat("Emissive ceiling (max k_eff)", &mk, 0.0f, 256.0f, "%.0f")) {
            MGE::GeometryCache::g_emissiveMaxK = mk;
            LOG::logline(">> [emissive] ceiling k_eff <= %.0f (%s)", mk,
                         (mk <= 0.0f) ? "OFF - raw flux/area" : "hue-preserving scalar clamp");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip(
                "Bounds flux/area's small-area limit, where it stops being trustworthy:\n"
                " - a fixture with N emissive shapes gives EACH the full flux (light_de_lantern_02\n"
                "   has 8), so the smallest shape wins hardest;\n"
                " - a flame BILLBOARD is a sprite standing in for a volume, so its triangle area\n"
                "   was never an emitting area.\n\n"
                "DEFAULT 0 = OFF, and it should stay off: this was a band-aid for flux\n"
                "double-counting, and the fixture GROUPING fixed that properly (glass shade\n"
                "k_eff 26.05 -> 3.26 on its own). At 32 it was suppressing the flame 12.6x -\n"
                "k_eff 402 clamped to 32 - i.e. throttling the brightest thing in the room.\n\n"
                "Measured reference points: paper lantern k_eff 2.2, glass shade 3.3, flame 403.\n"
                "Check grpArea/pieces in the [emissive] log before reaching for this: pieces=1\n"
                "on a fixture that plainly has many means the GROUPING is broken instead.\n\n"
                "Hue-preserving: ONE scalar over all three channels. Per-channel clipping would\n"
                "snap R:G:B toward 1:1:1 and read as hot cream - the LDR-era bug.");
    }

    // Build-shrink toggles (Stages 0-2a). Panel-only, no keys: the free numpad keys collide
    // with the water-flow handlers' edge-triggered polls when UseWaterFlowMap is on.
    ImGui::Separator();
    ImGui::Text("Build draw lists (shrink)");
    logCheck("[bspike] build-spike log", g_buildSpikeLog, "build-spike log [bspike]");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Logs one !! [bspike] line when a buildGeometryDrawLists frame runs\n"
            "> max(1.5x EMA, 1.2ms), naming which component carried it (ensure/emit/\n"
            "scan/alpha) + captures/movers/cacheSize/sweepAge. Hard-throttled >=1s\n"
            "apart, 64 lines/session — hot-path logging has collapsed the frame before.");
    logCheck("sky/FP membership validation", g_membershipValidate, "sky/FP membership validation");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Runs the old full-cache sky/FP scans alongside the g_skyKeys/g_fpKeys\n"
            "set consumers every frame. Any !! [memb-cmp] line = set-maintenance bug;\n"
            "must stay silent across city / interior / weather / moon rise / POV\n"
            "switch / cell transitions. Costs a full-map scan per frame while on.");
    {
        bool capped = g_captureBudgetOn;
        if (ImGui::Checkbox("first-sight capture budget", &capped)) {
            g_captureBudgetOn = capped;
            LOG::logline(">> [seam] first-sight capture budget %s (cap=%d/frame)",
                         g_captureBudgetOn ? "CAPPED" : "UNLIMITED", kCaptureBudgetPerFrame);
        }
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "ON (default): ensureLive defers first-sight lazy captures past %d per build,\n"
            "spreading reveal bursts over frames (deferred keys re-arrive via the next\n"
            "classify — 1-2 frame late pop-in at reveal edges is the trade).\n"
            "OFF: old behavior — a burst captures whole in one frame's build (the spike).\n"
            "Unlimited either way on cell transitions and an empty cache.",
            kCaptureBudgetPerFrame);

    ImGui::End();
}
