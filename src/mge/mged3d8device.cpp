
#include "mged3d8device.h"
#include "framepace.h"
#include "maptiles.h"
#include "mwstall.h"
#include "proxydx/d3d8texture.h"
#include "proxydx/d3d8surface.h"
#include "proxydx/devicelock.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include <tlhelp32.h>
#include "mgeversion.h"
#include "d3d11present.h"
#include "loadpicture.h"
#include "configuration.h"
#include "distantland.h"
#include "mwbridge.h"
#include "statusoverlay.h"
#include "ffeshader.h"
#include "userhud.h"
#include "videobackground.h"
#include "imgui_panels.h"
#include "renderprocess.h"
#include "scenegraph_geometry_cache.h"   // restoreWorldSuppression (MW-ONLY-UI)
#include "scenegraph.h"
#include "mge_tracy.h"
#include "drawstats.h"
#include "swgamma.h"
#include "support/timing.h"
#include "support/log.h"
#include "support/xespaths.h"

bool g_tracyActive = false;

// [ui-census] (tasks/forge-host-ui.md P0, measurement only; MGE_UI_CENSUS=1): every draw MW issues in
// the UI stage (past the Forge composite), aggregated by the signature a host-side replay would have
// to reproduce, logged every 300 frames. Answers "what does the host have to draw to own the UI".
namespace {
    int g_uiCensusOn = -1;   // -1 = env not read yet
    std::map<std::string, unsigned> g_uiCensus;
    unsigned g_uiCensusFrames = 0, g_uiCensusDraws = 0, g_uiCensusPrims = 0;

    bool uiCensusOn() {
        if (g_uiCensusOn < 0) {
            char v[4] = {};
            g_uiCensusOn = (GetEnvironmentVariableA("MGE_UI_CENSUS", v, sizeof(v)) > 0 && v[0] == '1') ? 1 : 0;
        }
        return g_uiCensusOn == 1;
    }

    void uiCensusRecord(const RenderedState& rs, const FragmentState& frs, bool mainView, bool rtNormal) {
        char key[320];
        unsigned tw = 0, th = 0, tf = 0, tlev = 0;
        if (rs.texture) {
            D3DSURFACE_DESC d = {};
            if (SUCCEEDED(rs.texture->GetLevelDesc(0, &d))) { tw = d.Width; th = d.Height; tf = d.Format; }
            tlev = rs.texture->GetLevelCount();
            if (d.Usage & D3DUSAGE_RENDERTARGET) { tf |= 0x80000000u; }   // a texture MW renders into
        }
        unsigned nStages = 0;
        while (nStages < 8 && frs.stage[nStages].colorOp != D3DTOP_DISABLE) { ++nStages; }
        std::snprintf(key, sizeof(key),
            "prim=%u fvf=0x%X stride=%u tex=%ux%u fmt=0x%X lv=%u stages=%u op0=%u/%u blend=%u(%u,%u) atest=%u(%u,%u) "
            "light=%u fog=%u zw=%u view=%s rt=%s",
            (unsigned)rs.primType, (unsigned)rs.fvf, rs.vbStride, tw, th, tf, tlev, nStages,
            frs.stage[0].colorOp, frs.stage[0].alphaOp,
            rs.blendEnable, rs.srcBlend, rs.destBlend, rs.alphaTest, rs.alphaFunc, rs.alphaRef,
            rs.useLighting, rs.useFog, (unsigned)rs.zWrite,
            mainView ? "main" : "OTHER", rtNormal ? "backbuffer" : "OFFSCREEN");
        ++g_uiCensus[key];
        ++g_uiCensusDraws;
        g_uiCensusPrims += rs.primCount;
    }

    void uiCensusFrame() {
        if (!uiCensusOn()) { return; }
        if (++g_uiCensusFrames < 300) { return; }
        std::vector<std::pair<unsigned, std::string>> rows;
        for (auto& kv : g_uiCensus) { rows.push_back({ kv.second, kv.first }); }
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.first > b.first; });
        LOG::logline(">> [ui-census] %u frames: %.1f UI draws/frame, %.1f prims/frame, %zu signatures",
                     g_uiCensusFrames, g_uiCensusDraws / (double)g_uiCensusFrames,
                     g_uiCensusPrims / (double)g_uiCensusFrames, rows.size());
        for (size_t i = 0; i < rows.size() && i < 40; ++i) {
            LOG::logline(">> [ui-census]   %7.2f/frame  %s", rows[i].first / (double)g_uiCensusFrames, rows[i].second.c_str());
        }
        g_uiCensus.clear();
        g_uiCensusFrames = g_uiCensusDraws = g_uiCensusPrims = 0;
    }

    // [gpu-census] (tasks/forge-host-ui.md P3.0, MGE_GPU_CENSUS=1, measurement only): per 300 frames, every draw and
    // device operation that still reached the real device, by stage, plus how many frames carried any (a crossing's
    // local-map tiles show as a few frames with offscreen draws, a steady leak as every frame).
    int g_gpuCensusOn = -1;
    unsigned g_gcFrames = 0, g_gcFramesWithDraws = 0, g_gcFramesOff = 0, g_gcMaxDraws = 0;
    std::uint64_t g_gcCalls[DrawStats::COUNT] = {}, g_gcPrims[DrawStats::COUNT] = {}, g_gcOps[DrawStats::OP_COUNT] = {};
    std::uint64_t g_gcOffCalls = 0, g_gcOffPrims = 0;

    void gpuCensusFrame() {
        using namespace DrawStats;
        if (g_gpuCensusOn < 0) {
            char v[4] = {};
            g_gpuCensusOn = (GetEnvironmentVariableA("MGE_GPU_CENSUS", v, sizeof(v)) > 0 && v[0] == '1') ? 1 : 0;
            if (g_gpuCensusOn) { LOG::logline(">> [gpu-census] MGE_GPU_CENSUS=1: logging real-device work every 300 frames"); }
        }
        if (g_gpuCensusOn != 1) { return; }
        unsigned frameDraws = 0;
        for (int i = 0; i < COUNT; ++i) { g_gcCalls[i] += g_calls[i]; g_gcPrims[i] += g_prims[i]; frameDraws += g_calls[i]; }
        for (int i = 0; i < OP_COUNT; ++i) { g_gcOps[i] += g_ops[i]; }
        g_gcOffCalls += g_offCalls; g_gcOffPrims += g_offPrims;
        g_gcFramesWithDraws += frameDraws ? 1u : 0u;
        g_gcFramesOff += g_offCalls ? 1u : 0u;
        g_gcMaxDraws = std::max(g_gcMaxDraws, frameDraws);
        if (++g_gcFrames < 300) { return; }
        char stages[1024] = {}; size_t at = 0;
        for (int i = 0; i < COUNT && at < sizeof(stages) - 64; ++i) {
            if (g_gcCalls[i]) {
                at += std::snprintf(stages + at, sizeof(stages) - at, " %s=%.2f(%.0fp)", name((Stage)i),
                                    g_gcCalls[i] / (double)g_gcFrames, g_gcPrims[i] / (double)g_gcFrames);
            }
        }
        LOG::logline(">> [gpu-census] %u frames: %u with draws (max %u/frame), %u with OFFSCREEN draws (%.2f draws %.0f prims"
                     "/frame) | per frame:%s | clear %.2f (offscreen %.2f), rt->offscreen %.2f, CopyRects %.2f, UpdateTexture"
                     " %.2f, CreateImageSurface %.2f, Present %.2f",
                     g_gcFrames, g_gcFramesWithDraws, g_gcMaxDraws, g_gcFramesOff, g_gcOffCalls / (double)g_gcFrames,
                     g_gcOffPrims / (double)g_gcFrames, at ? stages : " none",
                     g_gcOps[OpClear] / (double)g_gcFrames, g_gcOps[OpClearOff] / (double)g_gcFrames,
                     g_gcOps[OpRtOff] / (double)g_gcFrames, g_gcOps[OpCopyRects] / (double)g_gcFrames,
                     g_gcOps[OpUpdateTexture] / (double)g_gcFrames, g_gcOps[OpImageSurface] / (double)g_gcFrames,
                     g_gcOps[OpPresent] / (double)g_gcFrames);
        g_gcFrames = g_gcFramesWithDraws = g_gcFramesOff = g_gcMaxDraws = 0;
        for (auto& c : g_gcCalls) { c = 0; }
        for (auto& c : g_gcPrims) { c = 0; }
        for (auto& c : g_gcOps) { c = 0; }
        g_gcOffCalls = g_gcOffPrims = 0;
    }
}

// Per-stage draw-call breakdown. Emits a Tracy plot per stage every frame and a
// 60-frame summary line to mgexe.log (gated on LogDistantPipeline) so the totals
// can be eyeballed against the single draw-call number DXVK reports. Counters are
// reset here for the next frame. Called from Present, after all draws complete.
void DrawStats::logFrame() {
    using namespace DrawStats;

    std::uint32_t totalCalls = 0, totalPrims = 0;
    for (int i = 0; i < COUNT; ++i) { totalCalls += g_calls[i]; totalPrims += g_prims[i]; }
    uiCensusFrame();
    gpuCensusFrame();

#ifdef TRACY_ENABLE
    if (g_tracyActive) {
        for (int i = 0; i < COUNT; ++i) {
            TracyPlot(plotName((Stage)i), (int64_t)g_calls[i]);
        }
        TracyPlot("draws:TOTAL", (int64_t)totalCalls);
    }
#endif

    static int s_frame = 0;
    if (Configuration.LogDistantPipeline && (s_frame++ % 60) == 0) {
        // scene = scene0+1+2+UI, pre = depth(all)+shadow+refl(all), DL = land+statics+grass+water+sky
        const std::uint32_t scene = g_calls[Scene0] + g_calls[Scene1] + g_calls[Scene2] + g_calls[UI]
                                  + g_calls[CacheOpaque] + g_calls[CacheTerrain];
        const std::uint32_t depth = g_calls[Depth] + g_calls[DepthCache] + g_calls[DepthLand]
                                  + g_calls[DepthStatics] + g_calls[DepthGrass];
        const std::uint32_t shadow = g_calls[Shadow] + g_calls[ShadowCache] + g_calls[ShadowDL] + g_calls[ShadowRecv];
        const std::uint32_t reflCache = g_calls[ReflCacheColor] + g_calls[ReflCacheShadow] + g_calls[ReflCacheTerrain];
        const std::uint32_t refl  = g_calls[Reflection] + g_calls[ReflStatics] + reflCache;
        const std::uint32_t pre   = depth + shadow + refl;
        const std::uint32_t dl    = g_calls[Land] + g_calls[Statics] + g_calls[Grass] + g_calls[Water] + g_calls[Sky];
        LOG::logline(
            "-- draws: TOTAL=%u  scene=%u(s0=%u s1=%u s2=%u ui=%u c.opq=%u c.terr=%u)  pre=%u "
            "depth=%u(cache=%u land=%u stat=%u grass=%u misc=%u) "
            "shadow=%u(cache=%u dl=%u recv=%u misc=%u) "
            "refl=%u(dl.stat=%u cache=%u[color=%u shadow=%u terr=%u] misc=%u)  "
            "DL=%u(land=%u statics=%u grass=%u water=%u sky=%u)  post=%u dbg=%u other=%u  "
            "cacheOccCull=%u",
            totalCalls,
            scene, g_calls[Scene0], g_calls[Scene1], g_calls[Scene2], g_calls[UI],
            g_calls[CacheOpaque], g_calls[CacheTerrain], pre,
            depth, g_calls[DepthCache], g_calls[DepthLand], g_calls[DepthStatics], g_calls[DepthGrass], g_calls[Depth],
            shadow, g_calls[ShadowCache], g_calls[ShadowDL], g_calls[ShadowRecv], g_calls[Shadow],
            refl, g_calls[ReflStatics], reflCache,
            g_calls[ReflCacheColor], g_calls[ReflCacheShadow], g_calls[ReflCacheTerrain], g_calls[Reflection],
            dl, g_calls[Land], g_calls[Statics], g_calls[Grass], g_calls[Water], g_calls[Sky],
            g_calls[Post], g_calls[Debug], g_calls[Other],
            DistantLand::lastRefineCulled());
    }

    reset();
}

// timeBeginPeriod for Sleep granularity in the frame limiter.
#pragma comment(lib, "winmm.lib")

// MGE-owned frame limiter. Replaces Morrowind's built-in Max-FPS pacer (which
// anchors to a pre-sleep timestamp, so it releases ~twice per intended period
// with an alternating short/long beat). This paces in Present() with a QPC
// accumulator: the next-present deadline advances by exactly one period
// (deadline += period) rather than re-anchoring to "now", which is what kills
// the beat. Hybrid wait — Sleep() to ~1ms short, then spin to the mark — for
// accuracy without burning a core. Target comes from Configuration.FPSLimit
// (MGE.ini "FPS Limit"); 0 = off. The engine's own limiter is neutralized by
// MGEgui forcing Morrowind.ini "Max FPS" high so it never triggers.
//
// The host's picture reaches the window in the middle of the NEXT frame, after MW's own work (11-20 ms, uneven): paced
// only in Present, the pictures inherited that unevenness (12-22: 29-38 ms at a 30 fps limit, standing still). So the
// deadline belongs to the picture (framePacePicture), and Present only holds MW back until `lead` before it, the span
// MW has recently needed: MW's input is read as late as that allows. A frame that showed no picture (menu, load, hold)
// waits in Present for the whole period, as before.
static double s_paceLead = 0.0, s_paceWake = 0.0;   // QPC ticks
static bool s_picturePaced = false;
static double s_paceWaited = 0.0;                   // QPC ticks held here since framePaceTakeWaited
static std::atomic<LONGLONG> s_paceKeepAlive{ 0 };  // QPC of the newest keep-alive picture, 0 = none since the last wait

static void framePaceWait(bool picture) {
    // MGE_FPSLIMIT = a test run's own limit (0 = none), without touching the user's MGE.ini.
    static const int s_env = [] { char v[8] = {}; return GetEnvironmentVariableA("MGE_FPSLIMIT", v, sizeof v) ? std::atoi(v) : -1; }();
    const int target = s_env >= 0 ? s_env : Configuration.FPSLimit;

    static LARGE_INTEGER freq = {};
    static double nextTick = 0.0;     // QPC ticks: deadline for the current present
    static bool periodSet = false;

    if (target <= 0) { nextTick = 0.0; return; }   // off; reset so re-enabling resyncs

    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    if (!periodSet) { timeBeginPeriod(1); periodSet = true; }

    const double period = double(freq.QuadPart) / double(target);

    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (nextTick == 0.0) {            // first paced frame: seed the deadline
        nextTick = double(now.QuadPart) + period;
        return;
    }

    // MW is back from a stop: its picture follows the last keep-alive one on the same beat.
    if (const LONGLONG ka = s_paceKeepAlive.exchange(0)) { nextTick = std::max(nextTick, double(ka) + period); }

    const double waitFrom = double(now.QuadPart);
    double until = nextTick;
    const bool early = !picture && s_picturePaced;    // this frame's picture had its deadline: nextTick is the next one's
    if (early) { until -= s_paceLead; s_picturePaced = false; }
    if (picture && s_paceWake > 0.0) {
        const double span = double(now.QuadPart) - s_paceWake + double(freq.QuadPart) / 1000.0;   // + 1 ms
        if (span < period) { s_paceLead = std::min(std::max(span, s_paceLead * 0.997), 0.75 * period); }   // longer = a stop, not a habit
        s_paceWake = 0.0;
    }

    for (;;) {
        QueryPerformanceCounter(&now);
        const double remain = until - double(now.QuadPart);
        if (remain <= 0.0) break;
        const double remMs = remain * 1000.0 / double(freq.QuadPart);
        if (remMs > 2.0) {
            Sleep((DWORD)(remMs - 1.0));   // coarse sleep to ~1ms short
        } else {
            YieldProcessor();              // fine spin to the exact mark
        }
    }

    s_paceWaited += double(now.QuadPart) - waitFrom;
    s_paceWake = picture ? 0.0 : double(now.QuadPart);
    if (early) { return; }
    s_picturePaced = picture;
    nextTick += period;                    // accumulator anchor (kills the beat)

    // Catch-up clamp: after a hitch/load-screen/alt-tab we may be many periods
    // behind. Resync instead of sprinting through catch-up frames.
    QueryPerformanceCounter(&now);
    if (double(now.QuadPart) - nextTick > period) {
        nextTick = double(now.QuadPart) + period;
    }
}

static void framePaceLimit() { framePaceWait(false); }

void framePaceNoteKeepAlive() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    s_paceKeepAlive.store(t.QuadPart);
}

double framePaceTakeWaited() {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    const double ms = 1000.0 * s_paceWaited / double(f.QuadPart);
    s_paceWaited = 0.0;
    return ms;
}

void framePacePicture() {
    static const bool s_on = [] {
        char v[4] = {};
        return !(GetEnvironmentVariableA("MGE_PACEPICTURE", v, sizeof v) > 0 && v[0] == '0');   // 0 = as before, for A/B
    }();
    if (s_on) { framePaceWait(true); }
}

// Present-cadence probe (2026-12-07). "Stuck at 24 fps" = G-Sync's low-framerate mode held at 2x
// the panel floor (dt 41.7 ms) by an uneven present cadence (see 647e22e6, the menu case). The user
// now sees it after loads. The fix must even the cadence, not raise the menu/load content rate (a
// 3D MWSE menu is planned), so first measure: every load-bar and menu episode is summarised, then
// the first 2 s of play after it, and a play window sitting at ~41.7 ms is flagged.
// TEST ONLY: read by DistantLand's menu freeze (distantland.cpp); set by MGE_STALL_TEST's fake menu below.
bool g_testFakeMenu = false;
// TEST ONLY: host GPU burn copies for the next kick (bridge.h devGpuBurn); MGE_STALL_TEST's 6th field, throttle phase only.
unsigned g_testHostBurn = 0;

// [mwstall] MW's own stops (cell crossings, doors): one line per Present-to-Present gap >= 25 ms outside a load screen's
// first frame, split into MW's off-screen drawing (the local-map tiles, fog of war), its CopyRects readbacks, and the
// span from Present's return to the next main scene (all of MW's work outside the frame). tasks/forge-mw-loader.md.
namespace MwStall {
    static LARGE_INTEGER s_freq = {}, s_last = {}, s_ret = {}, s_off = {};
    static double s_offMs = 0.0, s_copyMs = 0.0, s_startMs = -1.0;
    static unsigned s_offN = 0, s_copyN = 0;
    static LARGE_INTEGER now() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t; }
    static double ms(LARGE_INTEGER a, LARGE_INTEGER b) {
        if (s_freq.QuadPart == 0) { QueryPerformanceFrequency(&s_freq); }
        return 1000.0 * double(b.QuadPart - a.QuadPart) / double(s_freq.QuadPart);
    }
    static void target(bool backBuffer) {
        if (!backBuffer && s_off.QuadPart == 0) { s_off = now(); ++s_offN; }
        else if (backBuffer && s_off.QuadPart != 0) { s_offMs += ms(s_off, now()); s_off.QuadPart = 0; }
    }
    static void copy(double t) { s_copyMs += t; ++s_copyN; }
    static void mainScene() { if (s_startMs < 0.0 && s_ret.QuadPart) { s_startMs = ms(s_ret, now()); } }
    static void presentReturn() { s_ret = now(); s_startMs = -1.0; }
    static void present(bool loading, bool menu) {
        const LARGE_INTEGER t = now();
        const double gap = s_last.QuadPart ? ms(s_last, t) : 0.0;
        s_last = t;
        if (gap >= 25.0) {
            LOG::logline(">> [mwstall] gap %.1f ms | before the frame %.1f | off-screen %.1f ms in %u targets, readback %.1f ms in %u | %s",
                         gap, s_startMs, s_offMs, s_offN, s_copyMs, s_copyN, loading ? "load" : menu ? "menu" : "play");
        }
        s_offMs = s_copyMs = 0.0; s_offN = s_copyN = 0;
    }
}

static void notePresentCadence(bool loading, bool menu) {
    MwStall::present(loading, menu);
    static LARGE_INTEGER freq = {}, last = {};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (last.QuadPart == 0) { last = now; return; }
    const float dt = float(double(now.QuadPart - last.QuadPart) * 1000.0 / double(freq.QuadPart));
    last = now;

    enum { kPlay = 0, kMenu = 1, kLoad = 2 };
    static const char* const kName[] = { "play", "menu", "load" };
    const int phase = loading ? kLoad : (menu ? kMenu : kPlay);
    static int s_phase = kPlay, s_prevPhase = kPlay;
    static std::vector<float> s_dts;          // this episode (play: a rolling window)
    static unsigned s_playFrames = 0, s_logged = 0;
    static bool s_postLogged = true, s_lockLogged = false;

    auto summary = [](std::vector<float> v, char* out, size_t cap) {
        float total = 0.0f, maxStep = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) {
            total += v[i];
            if (i) maxStep = (std::max)(maxStep, std::fabs(v[i] - v[i - 1]));
        }
        std::sort(v.begin(), v.end());
        auto pct = [&](float p) { return v[(std::min)(v.size() - 1, size_t(p * float(v.size())))]; };
        const size_t n = v.size();
        size_t over100 = 0;
        for (float x : v) over100 += (x > 100.0f);
        snprintf(out, cap, "n=%zu %.2f s | dt min %.1f p10 %.1f p50 %.1f p90 %.1f max %.1f ms | >100 ms %zu | "
                 "max step %.1f ms", n, total * 0.001f, v[0], pct(0.1f), pct(0.5f), pct(0.9f), v[n - 1], over100, maxStep);
    };

    if (phase != s_phase) {
        if (s_phase != kPlay && !s_dts.empty() && s_logged < 64) {
            ++s_logged;
            char buf[256];
            summary(s_dts, buf, sizeof buf);
            char seq[400] = {};   // the first 40 present intervals, in whole ms
            size_t len = 0;
            for (size_t i = 0; i < s_dts.size() && i < 40 && len + 8 < sizeof seq; ++i)
                len += snprintf(seq + len, sizeof seq - len, "%s%.0f", i ? " " : "", s_dts[i]);
            // ...and the LAST 40 (2026-12-10): the 24 fps catch after a no-wait menu showed the pin forming at the
            // END of the menu (its last refreshes already waited 40 ms on MW's present), which "first" cannot show.
            char tail[400] = {};
            size_t tl = 0;
            const size_t t0 = s_dts.size() > 40 ? s_dts.size() - 40 : 0;
            for (size_t i = t0; i < s_dts.size() && tl + 8 < sizeof tail; ++i)
                tl += snprintf(tail + tl, sizeof tail - tl, "%s%.0f", i > t0 ? " " : "", s_dts[i]);
            LOG::logline(">> [cadence] %s episode ended: %s | first: %s | last: %s", kName[s_phase], buf, seq, tail);
        }
        s_prevPhase = s_phase;
        s_phase = phase;
        s_dts.clear();
        s_playFrames = 0;
        s_postLogged = (phase != kPlay);
        s_lockLogged = false;
    }

    s_dts.push_back(dt);
    if (phase != kPlay) {
        if (s_dts.size() > 8192) s_dts.erase(s_dts.begin(), s_dts.begin() + 4096);
        return;
    }

    ++s_playFrames;
    // TEST ONLY — MGE_STALL_TEST="start_s,dur_s,ms[,every[,menu_s[,burn]]]": the artificial 24 fps trigger. At start_s
    // seconds of cumulative play: first (menu_s > 0) a FAKE MENU for menu_s seconds — the client's menu-freeze path
    // with no menu open (host not kicked, last frame re-shown, 1-in-8 refresh; user 2026-12-07: "stop host for a
    // while to simulate the menu, then throttle the first frames"); then the THROTTLE: every `every`-th present
    // (default 1; 2 = slow, fast, slow) sleeps ms, for dur_s seconds (0 = one frame; negative = that many FRAMES,
    // so "15,-3,100,2,3" = 3 s fake menu, then slow, fast, slow), then stops. The probe above then says whether
    // the cadence came back or stayed LOCKED at ~41.7 ms.
    // burn (> 0) also makes the HOST's GPU slow on every throttle frame: that many 64 MB buffer copies at the top of
    // its frame (the lock's real trigger in LA3 was a few 25-28 ms host GPU frames right after the menu).
    // Several specs separated by ';' run in sequence; a later spec's start_s counts from the previous one's end.
    {
        struct Spec { float start, dur, ms, menuS; int every; unsigned burn; };
        static std::vector<Spec> s_specs;
        static size_t s_i = 0;
        static float s_playMs = 0.0f, s_t0 = 0.0f;
        static unsigned s_k = 0;
        enum { kWait, kMenu, kThrottle, kDone };
        static int s_st = kDone;
        static bool s_parsed = false;
        if (!s_parsed) {
            s_parsed = true;
            char v[512] = {};
            if (GetEnvironmentVariableA("MGE_STALL_TEST", v, sizeof v) > 0) {
                for (char* tok = strtok(v, ";"); tok; tok = strtok(nullptr, ";")) {
                    Spec sp = { -1.0f, 0.0f, 0.0f, 0.0f, 1, 0u };
                    if (sscanf(tok, "%f,%f,%f,%d,%f,%u", &sp.start, &sp.dur, &sp.ms, &sp.every, &sp.menuS, &sp.burn) >= 3) {
                        if (sp.every < 1) sp.every = 1;
                        s_specs.push_back(sp);
                        LOG::logline("!! [stall-test] spec %zu: +%.1f s, fake menu %.1f s, then %.0f ms on every %d. present for %.1f %s, host burn %u",
                                     s_specs.size(), sp.start, sp.menuS, sp.ms, sp.every, sp.dur, sp.dur < 0.0f ? "frames" : "s", sp.burn);
                    }
                }
                if (!s_specs.empty()) s_st = kWait;
            }
        }
        if (s_st != kDone) {
            const Spec& sp = s_specs[s_i];
            s_playMs += dt;
            if (s_st == kWait && s_playMs >= sp.start * 1000.0f) {
                s_t0 = s_playMs;
                s_k = 0;
                s_st = (sp.menuS > 0.0f) ? kMenu : kThrottle;
                g_testFakeMenu = (s_st == kMenu);
                LOG::logline("!! [stall-test] spec %zu %s (play frame %u)", s_i + 1,
                             s_st == kMenu ? "FAKE MENU on" : "THROTTLE on", s_playFrames);
            } else if (s_st == kMenu && s_playMs - s_t0 >= sp.menuS * 1000.0f) {
                g_testFakeMenu = false;
                s_t0 = s_playMs;
                s_st = kThrottle;
                LOG::logline("!! [stall-test] spec %zu FAKE MENU off, THROTTLE on (play frame %u)", s_i + 1, s_playFrames);
            }
            g_testHostBurn = (s_st == kThrottle) ? sp.burn : 0u;
            if (s_st == kThrottle) {
                if ((s_k++ % unsigned(sp.every)) == 0) Sleep(DWORD(sp.ms));
                const bool over = (sp.dur < 0.0f) ? (s_k >= unsigned(-sp.dur)) : (s_playMs - s_t0 >= sp.dur * 1000.0f);
                if (over) {
                    LOG::logline("!! [stall-test] spec %zu OFF (play frame %u) — watch [cadence] / [lowfps]", s_i + 1, s_playFrames);
                    g_testHostBurn = 0u;
                    if (++s_i < s_specs.size()) { s_st = kWait; s_playMs = 0.0f; } else { s_st = kDone; }
                }
            }
        }
    }
    float sum = 0.0f;
    for (float x : s_dts) sum += x;
    if (!s_postLogged && sum >= 2000.0f && s_logged < 64) {   // the first 2 s of play after a menu/load
        s_postLogged = true;
        ++s_logged;
        char buf[256];
        summary(s_dts, buf, sizeof buf);
        LOG::logline(">> [cadence] play, first 2 s after %s: %s", kName[s_prevPhase], buf);
    }
    constexpr size_t kWin = 96;
    if (s_postLogged && s_dts.size() > kWin) s_dts.erase(s_dts.begin(), s_dts.end() - kWin);
    if (!s_lockLogged && s_dts.size() == kWin) {
        size_t locked = 0;
        for (float x : s_dts) locked += (x > 40.5f && x < 43.0f);
        if (locked * 5 >= kWin * 4 && s_logged < 64) {   // 80% of the last 96 presents at ~41.7 ms
            s_lockLogged = true;
            ++s_logged;
            char buf[256];
            summary(s_dts, buf, sizeof buf);
            LOG::logline("!! [cadence] play LOCKED at ~41.7 ms (%zu/%zu presents), %u play frames after a %s: %s",
                         locked, kWin, s_playFrames, kName[s_prevPhase], buf);
        }
    }
}

static bool isTracyProfilerRunning() {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32 pe;
    pe.dwSize = sizeof(pe);
    bool found = false;
    if (Process32First(snap, &pe)) {
        do {
            if (_strnicmp(pe.szExeFile, "tracy", 5) == 0) {
                found = true;
                break;
            }
        } while (Process32Next(snap, &pe));
    }
    CloseHandle(snap);
    return found;
}

// [s0cost] scene-0 DIP probe (see DrawIndexedPrimitive): calls MW issued this frame, and the
// wall time spent inside our handler servicing them. Reset each frame in Present.
static unsigned  g_s0Draws = 0;
static long long g_s0DrawTicks = 0;

static int sceneCount;
static bool rendertargetNormal, isHUDready;
static bool isMainView, isStencilScene, isAmbientWhite;

#ifdef TRACY_ENABLE
static constexpr tracy::SourceLocationData s_sceneZoneLocs[] = {
    { "scene0", "BeginScene", __FILE__, 0, 0 },
    { "scene1", "BeginScene", __FILE__, 0, 0 },
    { "scene2+", "BeginScene", __FILE__, 0, 0 },
    { "UI",     "BeginScene", __FILE__, 0, 0 },
};
static tracy::ScopedZone* s_currentSceneZone = nullptr;

// ---------------------------------------------------------------------------
// GPU frame timer (diagnostic). The vendored Tracy has no D3D9 backend, so
// instead of a full GPU zone context this measures total GPU time per frame
// with D3D9 timestamp queries and emits it as the Tracy plot "GPU frame (ms)".
// Purpose: decide whether the frame is GPU-bound — if GPU ms ~= frame ms, the
// frame is GPU-bound. Read-back is deferred across a small ring so the CPU never
// blocks on GetData. The span for frame F is bracketed beginFrame() (at the
// first scene's BeginScene — start of frame F's GPU work) .. endFrame() (at
// Present F). This measures GPU BUSY time: inter-frame idle (the frame
// limiter's pace wait + present/back-buffer wait) falls between Present F's
// tsEnd and frame F+1's tsStart, OUTSIDE the span — so the plot stays honest
// when the limiter is active.
namespace {
struct GpuFrameTimer {
    static constexpr int N = 4;
    struct Slot {
        IDirect3DQuery9* tsStart  = nullptr;
        IDirect3DQuery9* tsEnd    = nullptr;
        IDirect3DQuery9* tsSky0   = nullptr;  // MW sky window start (within frame disjoint)
        IDirect3DQuery9* tsSky1   = nullptr;  // MW sky window end (= renderStage0)
        IDirect3DQuery9* disjoint = nullptr;
        IDirect3DQuery9* freq     = nullptr;
        bool inFlight = false;
        bool skyValid = false;   // both sky timestamps issued this frame → emit "GPU sky (ms)"
    };
    Slot slots[N];
    int  cur = -1;
    bool initialized = false;
    bool disabled = false;
    bool spanOpen = false;   // beginFrame opened a span this frame (endFrame closes it)
    bool skyOpen  = false;   // markSkyStart issued tsSky0, awaiting markSkyEnd

    void releaseAll() {
        for (auto& s : slots) {
            if (s.tsStart)  { s.tsStart->Release();  s.tsStart  = nullptr; }
            if (s.tsEnd)    { s.tsEnd->Release();    s.tsEnd    = nullptr; }
            if (s.tsSky0)   { s.tsSky0->Release();   s.tsSky0   = nullptr; }
            if (s.tsSky1)   { s.tsSky1->Release();   s.tsSky1   = nullptr; }
            if (s.disjoint) { s.disjoint->Release(); s.disjoint = nullptr; }
            if (s.freq)     { s.freq->Release();     s.freq     = nullptr; }
            s.inFlight = false;
            s.skyValid = false;
        }
        initialized = false;
        spanOpen = false;
        skyOpen  = false;
        cur = -1;
    }

    bool ensureInit(IDirect3DDevice9* dev) {
        if (initialized) return true;
        if (disabled || !dev) return false;
        for (auto& s : slots) {
            if (FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMP,         &s.tsStart))  ||
                FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMP,         &s.tsEnd))    ||
                FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMP,         &s.tsSky0))   ||
                FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMP,         &s.tsSky1))   ||
                FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMPDISJOINT, &s.disjoint)) ||
                FAILED(dev->CreateQuery(D3DQUERYTYPE_TIMESTAMPFREQ,     &s.freq))) {
                disabled = true;     // GPU lacks timestamp queries — give up silently
                releaseAll();
                return false;
            }
        }
        initialized = true;
        return true;
    }

    // Mark the GPU-side start of the MW sky window (called right after the sky
    // Tracy zone opens). Records a timestamp inside the live frame disjoint block.
    void markSkyStart() {
        if (!initialized || !spanOpen || skyOpen) return;
        slots[cur].tsSky0->Issue(D3DISSUE_END);
        skyOpen = true;
    }

    // Mark the GPU-side end of the MW sky window (= first world draw / renderStage0).
    // Idempotent: only the first call per frame records the end.
    void markSkyEnd() {
        if (!initialized || !skyOpen) return;
        slots[cur].tsSky1->Issue(D3DISSUE_END);
        slots[cur].skyValid = true;
        skyOpen = false;
    }

    // Close the current frame's span (before the real Present). No-op unless
    // beginFrame opened a span this frame (e.g. a present with no main scene).
    void endFrame() {
        if (!initialized || !spanOpen) return;
        Slot& s = slots[cur];
        s.tsEnd->Issue(D3DISSUE_END);
        s.freq->Issue(D3DISSUE_END);
        s.disjoint->Issue(D3DISSUE_END);
        s.inFlight = true;
        spanOpen = false;
    }

    // Non-blocking read-back of any completed slots → emit the plot.
    void readCompleted() {
        if (!initialized) return;
        for (auto& s : slots) {
            if (!s.inFlight) continue;
            BOOL   dis = FALSE;
            UINT64 f = 0, t0 = 0, t1 = 0;
            if (s.disjoint->GetData(&dis, sizeof(dis), 0) != S_OK) continue;
            if (s.freq->GetData(&f, sizeof(f), 0)         != S_OK) continue;
            if (s.tsStart->GetData(&t0, sizeof(t0), 0)    != S_OK) continue;
            if (s.tsEnd->GetData(&t1, sizeof(t1), 0)      != S_OK) continue;
            s.inFlight = false;
            if (!dis && f != 0 && t1 >= t0) {
                MGE_TracyPlot("GPU frame (ms)", double(t1 - t0) / double(f) * 1000.0);
                if (s.skyValid) {
                    UINT64 sk0 = 0, sk1 = 0;
                    if (s.tsSky0->GetData(&sk0, sizeof(sk0), 0) == S_OK &&
                        s.tsSky1->GetData(&sk1, sizeof(sk1), 0) == S_OK &&
                        sk1 >= sk0) {
                        MGE_TracyPlot("GPU sky (ms)", double(sk1 - sk0) / double(f) * 1000.0);
                    }
                }
            }
            s.skyValid = false;
        }
    }

    // Open this frame's span at the start of GPU work (first scene's BeginScene).
    void beginFrame() {
        if (!initialized || spanOpen) return;
        cur = (cur + 1) % N;
        Slot& s = slots[cur];
        s.inFlight = false;                  // drop any unread slot we're reusing
        s.skyValid = false;
        skyOpen = false;
        s.disjoint->Issue(D3DISSUE_BEGIN);
        s.tsStart->Issue(D3DISSUE_END);
        spanOpen = true;
    }
};
GpuFrameTimer g_gpuTimer;
} // namespace
#endif
static DWORD stencilRef;
static bool stage0Complete, isFrameComplete, isHUDComplete;
static bool isWaterMaterial, waterDrawn, distantWater;

// Takeover mode (tasks/forge-host-ui.md P3): the host presents and MW's back buffer is never shown, so a draw or clear
// into it is GPU work nobody sees (P3.0 census: 2 sky draws + 3 clears every game frame). Dropped at the device hand-off
// only: the scene capture for the host still runs. Offscreen targets (local map, doll, fog of war) are untouched.
static bool backBufferUnseen() {
    return rendertargetNormal && RenderProcess::forgeOwnsFrame() && (RenderProcess::seamProbe() & 4u);
}

static bool zoomSensSaved;
static float zoomSensX, zoomSensY;
static D3DXMATRIX camEffectsMatrix;
static float crosshairTimeout;

static RenderedState rs;
static FragmentState frs;
static LightState lightrs;

static void initOnLoad();
static bool detectMenu(const D3DMATRIX* m);
static void captureRenderState(D3DRENDERSTATETYPE a, DWORD b);
static void captureFragmentRenderState(DWORD a, D3DTEXTURESTAGESTATETYPE b, DWORD c);

static void captureTransform(D3DTRANSFORMSTATETYPE a, const D3DMATRIX* b);
static void captureLight(DWORD a, const D3DLIGHT8* b);
static void captureMaterial(const D3DMATERIAL8* a);
static float calcFPS();



MGEProxyDevice::MGEProxyDevice(IDirect3DDevice9* real, ProxyD3D* d3d) : ProxyDevice(real, d3d) {
    // Initialize state here, as the device is released and recreated on fullscreen Alt-Tab
    sceneCount = -1;
    rendertargetNormal = true;
    isHUDready = false;
    isMainView = isStencilScene = isAmbientWhite = stage0Complete = isFrameComplete = isHUDComplete = false;
    stencilRef = 0;
    isWaterMaterial = waterDrawn = false;
    D3DXMatrixIdentity(&camEffectsMatrix);

    Configuration.CameraEffects.zoom = 1.0;
    Configuration.CameraEffects.zoomRate = 0;
    Configuration.CameraEffects.zoomRateTarget = 0;

    // Initialize state recorder to D3D defaults
    memset(&rs, 0, sizeof(rs));
    rs.zWrite = true;
    rs.zEnable = D3DZB_TRUE;      // D3D default with an auto depth-stencil
    rs.zFunc = D3DCMP_LESSEQUAL;
    rs.diffuseMaterial.r = 1.0f;
    rs.diffuseMaterial.g = 1.0f;
    rs.diffuseMaterial.b = 1.0f;
    rs.diffuseMaterial.a = 1.0f;
    rs.cullMode = D3DCULL_CCW;
    rs.useLighting = true;

    rs.matSrcDiffuse = D3DMCS_COLOR1;
    rs.matSrcEmissive = D3DMCS_MATERIAL;
    rs.matSrcAmbient = D3DMCS_MATERIAL;   // the D3D defaults
    rs.colorVertex = TRUE;

    memset(&frs, 0, sizeof(frs));
    for (FragmentState::Stage* s = &frs.stage[0]; s != &frs.stage[8]; ++s) {
        s->colorOp = D3DTOP_DISABLE;
        s->alphaOp = D3DTOP_DISABLE;
        s->colorArg1 = s->alphaArg1 = D3DTA_TEXTURE;
        s->colorArg2 = s->alphaArg2 = D3DTA_CURRENT;
        s->colorArg0 = s->alphaArg0 = s->resultArg = D3DTA_CURRENT;
    }
    frs.stage[0].colorOp = D3DTOP_MODULATE;
    frs.stage[0].alphaOp = D3DTOP_SELECTARG1;

    lightrs.lights.clear();
    lightrs.active.clear();

    // Detect Tracy profiler for conditional zone activation
    g_tracyActive = isTracyProfilerRunning();
    LOG::logline("Tracy: profiler %s, zones %s", g_tracyActive ? "detected" : "not detected", g_tracyActive ? "enabled" : "disabled");

    // Store active device in distant land, occurs on startup and after fullscreen alt-tab
    DistantLand::device = realDevice;

    // Patch splash screen minor issues
    D3DVIEWPORT9 vp;
    realDevice->GetViewport(&vp);
    MWBridge::get()->patchSplashScreen(vp.Width, vp.Height);
}

// Present - End of MW frame
// MGE end of frame processing

// MW's own back buffer into the D3D11 presenter (the frames with no host). Resolved to single sample if needed, read
// back on the CPU (GetRenderTargetData) and uploaded: a few ms, on frames that are rare by design (startup, a dead host).
static bool presentOwnFrameD3D11(IDirect3DDevice9* dev) {
    static IDirect3DSurface9* s_rt = nullptr;
    static IDirect3DSurface9* s_sys = nullptr;
    static UINT s_w = 0, s_h = 0;
    static D3DFORMAT s_fmt = D3DFMT_UNKNOWN;
    static HWND s_wnd = nullptr;
    if (!s_wnd) {
        D3DDEVICE_CREATION_PARAMETERS cp = {};
        if (SUCCEEDED(dev->GetCreationParameters(&cp))) { s_wnd = cp.hFocusWindow; }
    }
    IDirect3DSurface9* back = nullptr;
    if (FAILED(dev->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &back)) || !back) { return false; }
    D3DSURFACE_DESC bd = {};
    back->GetDesc(&bd);
    if (bd.Format != D3DFMT_X8R8G8B8 && bd.Format != D3DFMT_A8R8G8B8) {
        static bool s_said = false;
        if (!s_said) { s_said = true; LOG::logline("!! [d3d11present] back buffer format %u is not BGRX8: MW's own frames not shown", (unsigned)bd.Format); }
        back->Release();
        return false;
    }
    if (bd.Width != s_w || bd.Height != s_h || bd.Format != s_fmt || !s_sys) {
        if (s_rt) { s_rt->Release(); s_rt = nullptr; }
        if (s_sys) { s_sys->Release(); s_sys = nullptr; }
        s_w = bd.Width; s_h = bd.Height; s_fmt = bd.Format;
        dev->CreateRenderTarget(s_w, s_h, s_fmt, D3DMULTISAMPLE_NONE, 0, FALSE, &s_rt, nullptr);
        dev->CreateOffscreenPlainSurface(s_w, s_h, s_fmt, D3DPOOL_SYSTEMMEM, &s_sys, nullptr);
    }
    bool ok = false;
    IDirect3DSurface9* src = back;
    if (bd.MultiSampleType != D3DMULTISAMPLE_NONE) {
        src = (s_rt && SUCCEEDED(dev->StretchRect(back, nullptr, s_rt, nullptr, D3DTEXF_NONE))) ? s_rt : nullptr;
    }
    if (src && s_sys && SUCCEEDED(dev->GetRenderTargetData(src, s_sys))) {
        D3DLOCKED_RECT lr = {};
        if (SUCCEEDED(s_sys->LockRect(&lr, nullptr, D3DLOCK_READONLY))) {
            ok = D3D11Present::presentPixels(s_wnd, lr.pBits, (UINT)lr.Pitch, s_w, s_h);
            s_sys->UnlockRect();
        }
    }
    back->Release();
    return ok;
}

HRESULT _stdcall MGEProxyDevice::Present(const RECT* a, const RECT* b, HWND c, const RGNDATA* d) {
    auto mwBridge = MWBridge::get();

    // Load Morrowind's dynamic memory pointers
    if (!mwBridge->IsLoaded() && mwBridge->CanLoad()) {
        mwBridge->Load();

        // Apply patch to load distant land before the main menu, and on renderer restart
        mwBridge->patchGameLoading(&initOnLoad);
        // Patch world rendering (on a branch without the water) to split alphas to their own scene
        mwBridge->patchWorldRenderingAccumulation();
        // Disable MW screenshot function to allow MGE to use the same key
        mwBridge->disableScreenshotFunc();
        // Mark water material to allow MGEProxyDevice to detect it
        mwBridge->markWaterNode(99999.0f);
    }

    if (mwBridge->IsLoaded()) {
        // Arm the cache's save-reload purge (see RenderProcess::noteLoadingBar). Present is the
        // only hook that is guaranteed to run while a load screen is up: frameSetupEarly sits
        // inside `sceneCount == 0` and behind DistantLand::ready, and checkCellEpochAndPurge runs
        // only on PRODUCED frames — a load produces none. MW presents the loading screen like any
        // other frame, so this sees every load, including the reload-in-place that changes neither
        // the cell pointer nor the eye position.
        RenderProcess::noteLoadingBar(mwBridge->isLoadingBar());
        notePresentCadence(mwBridge->isLoadingBar() || mwBridge->IsLoadScreen(), mwBridge->IsMenu());

        if (Configuration.Force3rdPerson && DistantLand::ready) {
            // Set 3rd person camera
            D3DXVECTOR3* camera = mwBridge->PCam3Offset();
            if (camera) {
                camera->x = Configuration.Offset3rdPerson.x;
                camera->y = Configuration.Offset3rdPerson.y;
                camera->z = Configuration.Offset3rdPerson.z;
            }
        }

        if ((Configuration.MGEFlags & CROSSHAIR_AUTOHIDE) && !mwBridge->IsLoadScreen()) {
            // Update crosshair visibility
            float t = mwBridge->simulationTime();

            // Turn on if Morrowind ray cast picks up a target
            if (mwBridge->getPlayerTarget()) {
                crosshairTimeout = t + 1.5f;
            }

            // Turn on short duration if the player requires aim
            if (mwBridge->isPlayerCasting() || mwBridge->isPlayerAimingWeapon()) {
                crosshairTimeout = t + 0.5f;
            }

            // Turn off in menu mode
            if (mwBridge->IsMenu()) {
                crosshairTimeout = t;
            }

            // Allow manual toggle of crosshair to work again from 0.5 seconds after timeout
            if (t < crosshairTimeout + 0.5) {
                mwBridge->SetCrosshairEnabled(t < crosshairTimeout);
            }
        }

        if (Configuration.CameraEffects.zoomRateTarget != 0 && !mwBridge->IsMenu()) {
            // Update zoom controller
            Configuration.CameraEffects.zoomRate += 0.25f * Configuration.CameraEffects.zoomRateTarget * mwBridge->frameTime();
            if (Configuration.CameraEffects.zoomRate / Configuration.CameraEffects.zoomRateTarget > 1.0) {
                Configuration.CameraEffects.zoomRate = Configuration.CameraEffects.zoomRateTarget;
            }

            Configuration.CameraEffects.zoom += Configuration.CameraEffects.zoomRate * mwBridge->frameTime();
            Configuration.CameraEffects.zoom = std::max(1.0f, Configuration.CameraEffects.zoom);
            Configuration.CameraEffects.zoom = std::min(Configuration.CameraEffects.zoom, 8.0f);
        }

        float* mwSens = mwBridge->getMouseSensitivityYX();
        if ((Configuration.MGEFlags & ZOOM_ASPECT) && !mwBridge->IsMenu()) {
            // Adjust sensitivity to accommodate zoom level
            if (!zoomSensSaved) {
                zoomSensY = mwSens[0];
                zoomSensX = mwSens[1];
                zoomSensSaved = true;
            }
            mwSens[0] = zoomSensY / Configuration.CameraEffects.zoom;
            mwSens[1] = zoomSensX / Configuration.CameraEffects.zoom;
        } else if (zoomSensSaved) {
            // Restore unzoomed sensitivity
            mwSens[0] = zoomSensY;
            mwSens[1] = zoomSensX;
            zoomSensSaved = false;
        }

        if (Configuration.CameraEffects.rotateUpdate) {
            Configuration.CameraEffects.rotation += Configuration.CameraEffects.rotationRate * mwBridge->frameTime();
            D3DXMatrixRotationZ(&camEffectsMatrix, Configuration.CameraEffects.rotation);
            if (Configuration.CameraEffects.rotationRate == 0) {
                Configuration.CameraEffects.rotateUpdate = false;
            }
        }
        if (Configuration.CameraEffects.shake) {
            // Update screen shake controller
            Configuration.CameraEffects.shakeMagnitude += Configuration.CameraEffects.shakeAccel * mwBridge->frameTime();
            Configuration.CameraEffects.shakeMagnitude = std::max(0.0f, std::min(100.0f, Configuration.CameraEffects.shakeMagnitude));
            camEffectsMatrix._41 = Configuration.CameraEffects.shakeMagnitude * sin(0.001f*GetTickCount());
        }

        // Main menu background video
        VideoPatch::monitor(realDevice);
    }

    // Reset scene identifiers
    sceneCount = -1;
    // Display-frame tick for the seam's once-per-frame dev-key poll dedup
    // (frame-ahead: the poll can run at the BeginScene(0) collect OR the
    // EndScene(0) finish — the serial makes whichever runs first this frame win).
    // [s0cost] Report the scene-0 DIP probe: how many calls MW issued and how much of the
    // "MW draws" zone was spent inside our handler. If inHandler is a small fraction of the
    // zone, the zone is engine/GPU time between draws and suppressing traversal cannot reach it.
    //
    // STEADY-STATE GATE: the first reading of this probe (in-handler=9.47ms/frame) was
    // garbage — its own window reported max feed=41.33 dt=69.97, i.e. it had averaged in
    // load-burst frames where MW streams a cell and issues thousands of draws. Those frames
    // are not what we are budgeting against. Drop any frame whose inter-Present delta
    // exceeds kSteadyDtMs, and report how many were dropped so a window that is mostly
    // bursts can't masquerade as a steady-state measurement.
    {
        static LARGE_INTEGER s_freq = {};
        if (s_freq.QuadPart == 0) QueryPerformanceFrequency(&s_freq);
        static long long s_prevPresent = 0;
        static unsigned s_n = 0, s_skipped = 0;
        static unsigned long long s_draws = 0;
        static long long s_ticks = 0;

        constexpr double kSteadyDtMs = 25.0;   // ~2x the 11ms steady frame; well under a burst
        LARGE_INTEGER now; QueryPerformanceCounter(&now);
        const double dtMs = s_prevPresent
            ? 1000.0 * (double)(now.QuadPart - s_prevPresent) / (double)s_freq.QuadPart
            : 0.0;
        s_prevPresent = now.QuadPart;

        if (dtMs > 0.0 && dtMs <= kSteadyDtMs) {
            s_draws += g_s0Draws; s_ticks += g_s0DrawTicks;
            ++s_n;
        } else if (dtMs > kSteadyDtMs) {
            ++s_skipped;
        }
        if (s_n >= 300) {
            LOG::logline("-- [s0cost] scene0 DIPs/frame=%.1f  in-handler=%.2fms/frame  "
                         "(%u steady frames, %u burst frames dropped)",
                         (double)s_draws / s_n,
                         1000.0 * (double)s_ticks / (double)s_freq.QuadPart / s_n,
                         s_n, s_skipped);
            s_n = 0; s_skipped = 0; s_draws = 0; s_ticks = 0;
        }
        g_s0Draws = 0; g_s0DrawTicks = 0;
    }

    RenderProcess::onFramePresented();
    // MW-ONLY-UI backstop: guarantee the world roots are un-culled at the frame boundary. The UI
    // transition normally restores them, but a frame that never reaches it (menu open, load,
    // race-menu extra scene) must not leave MW's world culled into the next frame.
    MGE::GeometryCache::restoreWorldSuppression();
    stage0Complete = false;
    waterDrawn = false;
    isFrameComplete = false;
    isHUDComplete = false;

#ifdef TRACY_ENABLE
    if (g_tracyActive) {
        // CPU frame period (Present -> Present) — shows the limiter beat directly.
        static LARGE_INTEGER s_periodFreq = {};
        static LARGE_INTEGER s_periodLast = {};
        if (s_periodFreq.QuadPart == 0) QueryPerformanceFrequency(&s_periodFreq);
        LARGE_INTEGER nowQpc; QueryPerformanceCounter(&nowQpc);
        if (s_periodLast.QuadPart != 0) {
            MGE_TracyPlot("CPU frame (ms)",
                1000.0 * double(nowQpc.QuadPart - s_periodLast.QuadPart) / double(s_periodFreq.QuadPart));
        }
        s_periodLast = nowQpc;

        // Engine frame-limiter probe: timer reads/frame (spin = thousands, sleep
        // = a handful) plus which engine call site does them (logged every 60
        // frames so we can localize the limiter loop for the fix).
        unsigned timerCalls = TimerProbe::takeFrameCallCount();
        MGE_TracyPlot("engine time() reads", (double)timerCalls);
        static int s_probeFrame = 0;
        if ((s_probeFrame++ % 60) == 0) {
            TimerProbe::CallerStat callers[8];
            int nc = TimerProbe::takeCallerStats(callers, 8);
            char buf[256];
            int off = _snprintf_s(buf, sizeof(buf), _TRUNCATE,
                                  "[timerprobe] reads(last frame)=%u  callers(60f):", timerCalls);
            for (int i = 0; i < nc && off > 0 && off < (int)sizeof(buf) - 24; ++i) {
                int w = _snprintf_s(buf + off, sizeof(buf) - off, _TRUNCATE,
                                    " %p=%u", callers[i].addr, callers[i].count);
                if (w <= 0) break;
                off += w;
            }
            LOG::logline("%s", buf);
        }

        g_gpuTimer.ensureInit(realDevice);
        g_gpuTimer.endFrame();       // close frame F's GPU span (before pace + present)
        g_gpuTimer.readCompleted();  // emit any finished frame's GPU ms
        // beginFrame() is issued at the first scene's BeginScene, not here, so
        // the limiter's inter-frame idle stays outside the measured span.
    }
#endif

    // MW's gamma slider, in software (swgamma.h). A frame with a Forge composite already has it:
    // the host applied it to the scene and the UI draws below applied it to themselves. Any other
    // frame (main menu, loading, video, F11 off, DX9 path) gets it here over the whole backbuffer.
    // Before the dev panels, which are not part of the game's picture.
    if (!RenderProcess::compositedThisFrame()) {
        SwGamma::presentPass(realDevice);
    }
    RenderProcess::clearCompositedThisFrame();

    // Dear ImGui dev panels (F10). Drawn onto the backbuffer after the scene, before
    // pacing/present. Lazily inits on the first call.
    ImGuiPanels::onPresent(realDevice);

    // Present-seam: the Forge composite now runs at the end of scene 0 (EndScene), not here —
    // so Forge's opaque world lands behind scene 1's sorted-alpha + first-person. See
    // RenderProcess::onStage0CompositeKickoff / onStage0CompositeFinish.

    // MGE frame limiter: pace to the target before presenting. Off when
    // Configuration.FPSLimit == 0.
    LARGE_INTEGER qPace0, qPace1, qPres1;
    QueryPerformanceCounter(&qPace0);
    {
        MGE_ZoneScopedN("framePace");
        // Nothing is shown while a new cell is held back: the sooner its frames are done, the shorter the hold.
        // Nor while MW's loading bar is up: MW presents it from inside the load, so every wait here made the load longer
        // (12-23: eleven bar steps x 33 ms = a 328 ms stop at one border).
        auto* mwb = MWBridge::get();
        const bool loading = mwb && mwb->IsLoaded() && mwb->isLoadingBar();
        if (!loading && !RenderProcess::pictureHeld()) { framePaceLimit(); }
    }
    QueryPerformanceCounter(&qPace1);

    RenderProcess::endUiFrame();   // this frame's captured UI ships with the next kick

    HRESULT hr;
    LARGE_INTEGER qPres0;
    QueryPerformanceCounter(&qPres0);
    {
        MGE_ZoneScopedN("engPresent");
        // MGE_SEAM_PROBE bit 2: measurement only. THE WARM HOLD (host knob pgiWarm): a new interior whose probe GI is still
        // building is not shown, so the screen keeps MW's last image (its loading screen or fade); MW's frame, input and
        // simulation run on, only the picture waits.
        const bool skip = RenderProcess::forgeOwnsFrame() && ((RenderProcess::seamProbe() & 4u) || RenderProcess::giHold()
                                                              || (!D3D11Present::enabled() && RenderProcess::loadHold()));
        // D3D11 present (d3d11present.h): Morrowind's process is the window's only presenter. A frame with no host
        // behind it (before the host's first frame, after it died) shows MW's own picture through it; DXVK's own
        // Present would only reach the hidden device window.
        // F11 off during a load (or a dead host): the host's first world picture, which takes the loading screen down, never comes.
        if (!skip && LoadPicture::up() && !RenderProcess::forgeOwnsFrame()) { LoadPicture::end("Morrowind draws its own picture"); }
        if (skip) { hr = D3D_OK; }
        else if (D3D11Present::enabled() && presentOwnFrameD3D11(realDevice)) { hr = D3D_OK; }
        else { hr = ProxyDevice::Present(a, b, c, d); }
    }
    QueryPerformanceCounter(&qPres1);
    {
        static LARGE_INTEGER s_qf = {};
        if (s_qf.QuadPart == 0) { QueryPerformanceFrequency(&s_qf); }
        const double k = 1000.0 / (double)s_qf.QuadPart;
        RenderProcess::notePresentTiming(k * (double)(qPace1.QuadPart - qPace0.QuadPart),
                                         k * (double)(qPres1.QuadPart - qPres0.QuadPart));
    }
    // A0 Cut-4 probe: stamp the engine-Present return; the span to the next
    // BeginScene(0) (MW input/sim/AI/animation — never zoned) lands in [hb] mwstart=.
    RenderProcess::noteEnginePresentReturn();
    MwStall::presentReturn();
    MwLine::hookSteps();
    MwLine::begin();

#ifdef TRACY_ENABLE
    if (g_tracyActive) g_gpuTimer.beginFrame();  // open frame F+1's GPU span
#endif
    DrawStats::logFrame();
    MGE_FrameMark;
    return hr;
}

static bool s_mapTileBound = false;   // a local-map tile the host draws instead is bound: MW leaves it undrawn

// SetRenderTarget
// Remember if MW is rendering to back buffer
HRESULT _stdcall MGEProxyDevice::SetRenderTarget(IDirect3DSurface8* a, IDirect3DSurface8* b) {
    if (a) {
        IDirect3DSurface9* back;
        realDevice->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &back);
        rendertargetNormal = (static_cast<ProxySurface*>(a)->realSurface == back);
        back->Release();
        DrawStats::g_offscreen = !rendertargetNormal;
        MwStall::target(rendertargetNormal);
        MwLine::target(static_cast<ProxySurface*>(a)->realSurface, rendertargetNormal);
        {
            D3DSURFACE_DESC sd = {};
            const bool tile = !rendertargetNormal && SUCCEEDED(static_cast<ProxySurface*>(a)->realSurface->GetDesc(&sd))
                              && sd.Width == 256 && sd.Height == 256;
            const bool skip = tile && MapTiles::tileBound();
            if (skip != s_mapTileBound) { MGE::GeometryCache::cullMapRoot(skip); s_mapTileBound = skip; }
        }
        if (!rendertargetNormal) {
            DrawStats::op(DrawStats::OpRtOff);
            // MW is about to draw into a texture (fog of war, doll, local-map tile): a new write, so the host-drawn
            // UI re-reads it at its next use (uiTextureSlot), after these draws.
            IDirect3DTexture9* t = nullptr;
            if (SUCCEEDED(static_cast<ProxySurface*>(a)->realSurface->GetContainer(IID_IDirect3DTexture9, (void**)&t)) && t) {
                proxyTexNoteWrite(t);
                t->Release();
            }
        }
    }

    return ProxyDevice::SetRenderTarget(a, b);
}

// BeginScene - Multiple scenes per frame, non-alpha / 2x stencil / post-stencil redraw / alpha / 1st person / UI
// Fogging needs to be set for Morrowind rendering at start of scene
HRESULT _stdcall MGEProxyDevice::BeginScene() {
    auto mwBridge = MWBridge::get();

    HRESULT hr;
    {
        MGE_ZoneScopedN("engBeginScene");
        hr = ProxyDevice::BeginScene();
    }
    if (hr != D3D_OK) {
        return hr;
    }

    if (mwBridge->IsLoaded() && rendertargetNormal) {
        if (!isHUDready) {
            // Initialize HUD
            StatusOverlay::init(realDevice);
            StatusOverlay::setStatus(XE_VERSION_STRING);
            MGEhud::init(realDevice);

            // Set scaling on Morrowind's UI system
            if (Configuration.UIScale != 1.0f) {
                mwBridge->setUIScale(Configuration.UIScale);
            }

            isHUDready = true;
        }

        if (isMainView) {
            // Track scene count here in BeginScene
            // isMainView is not always valid at EndScene if Morrowind draws sunglare
            ++sceneCount;

            // Tag the current draw-stats bucket for this Morrowind scene. The
            // distant-land passes triggered mid-scene0 push their own ScopedStage
            // and restore back to this on exit.
            DrawStats::g_stage = (DrawStats::Stage)(DrawStats::Scene0 + (sceneCount <= 2 ? sceneCount : 2));

#ifdef TRACY_ENABLE
            if (g_tracyActive) {
                int idx = sceneCount <= 1 ? sceneCount : 2;
                s_currentSceneZone = new tracy::ScopedZone(&s_sceneZoneLocs[idx], 0, true);
            }
#endif
            if (sceneCount == 0) {
#ifdef TRACY_ENABLE
                // Open the GPU-busy-time span at the start of the frame's GPU
                // work (paired with endFrame() at Present). ensureInit ran in a
                // prior Present, so this is live from frame 1.
                if (g_tracyActive) g_gpuTimer.beginFrame();
#endif
                // Numpad4: toggle the per-object light-count heatmap (FFE/PPL + cache).
                // Polled once per frame at frame start so it works in any scene.
                if (GetAsyncKeyState(VK_NUMPAD4) & 0x0001) {
                    FixedFunctionShader::debugLightHeatmap = !FixedFunctionShader::debugLightHeatmap;
                    StatusOverlay::setStatus(FixedFunctionShader::debugLightHeatmap
                                             ? "Light-count heatmap: ON" : "Light-count heatmap: OFF");
                }
            }

            // Set any custom FOV and check distant water state
            if (sceneCount == 0) {
                MwStall::mainScene();
                MwLine::end(MwStall::s_startMs);
                // Frame-ahead collect: consume LAST frame's deferred
                // host render NOW — dev-key poll + renderSceneFinish + RT copy — BEFORE
                // frameSetupEarly opens this frame's IPC traffic (setWorldSpace, culls,
                // flushes). No-op unless the previous kickoff deferred its finish; in
                // every mode it owns the once-per-frame dev-key poll, so it runs on all
                // scene-0 frames (before the earlyForgeKickoff latch reads the gates).
                RenderProcess::onFrameAheadCollect(realDevice);

                if (Configuration.ScreenFOV > 0) {
                    mwBridge->SetFOV(Configuration.ScreenFOV);
                }
                distantWater = (Configuration.MGEFlags & USE_DISTANT_LAND) || (Configuration.MGEFlags & USE_DISTANT_WATER);

                // Kick off the distant-statics cull now — the camera is already
                // this-frame-valid (after the FOV override above), so its ~4ms
                // server-side compute overlaps the engine's sky pass instead of
                // stalling cullDistantStatics_finish later. renderStage0 detects
                // this and skips the redundant setup + kickoff.
                if (DistantLand::ready) {
                    DistantLand::frameSetupEarly();

                    // Phase 2 async overlap: start the Forge host frame NOW, so its whole
                    // D3D12 frame (record + GPU) runs under MW's entire scene 0 (sky +
                    // residual draws + MGE stage work). frameSetupEarly just produced
                    // everything the kickoff feeds on (camera, cache walk, classify,
                    // visible set) and — when the latch is up — vacated the IPC channel
                    // (statics cull gated off, grass culled pre-kickoff). The paired
                    // Finish stays at the EndScene(0) composite point (UI constraint).
                    // Latch false (F11-off / seam down / fused mode) → the late kickoff at
                    // EndScene(0) runs instead. Menus and warm-up frames are NO LONGER excluded
                    // (S2): they are ordinary Forge frames and take this same early path.
                    //
                    // menuFreeze ("pause world during menus"): render NO host frame at all — the
                    // world is paused, so the composite below simply re-blits the last one from
                    // g_mainTex. frameSetupEarly already returned before every world step, so
                    // there is nothing here to feed a kickoff anyway. Falls to
                    // collectDeferredFinish, which is a no-op once the collect has drained
                    // (it keeps the not-ready/backstop paths correct if a finish is ever pending).
                    // Note this is the EARLY site only: the EndScene(0) late kickoff self-gates on
                    // earlyForgeKickoff, which stays TRUE on freeze frames, so it stays skipped and
                    // onFrameAheadBlit keeps running — the blit is what shows the frozen world.
                    if (DistantLand::earlyForgeKickoff && !DistantLand::menuFreeze) {
                        // Phase 0: the kickoff dispatcher finishes the PREVIOUS deferred frame
                        // late (host had the whole BeginScene window → exposed wait → ~0), then
                        // kicks this one. The IPC-free early window guarantees the deferral is safe.
                        RenderProcess::onStage0CompositeKickoff(realDevice);
                    } else {
                        // Non-early frame: the MGE scene-0 pipeline (selectDistantCell/culls/
                        // depth) will reuse the IPC channel, so finish the previous deferred frame
                        // NOW — at BeginScene, before that traffic — exactly as the old collect did.
                        RenderProcess::collectDeferredFinish(realDevice);
                    }
                } else {
                    // Not ready (menu/loading transition): no kickoff will run this frame — finish
                    // any pending deferred frame here so it can never orphan the host RPC.
                    RenderProcess::collectDeferredFinish(realDevice);
                }

                // Open the MW sky zone *after* frameSetupEarly so it brackets only
                // the engine's true sky pass — not our main-thread geometry-cache
                // walk / cull kickoff, which frameSetupEarly parks here to overlap
                // the cull worker. Closed at the top of renderStage0().
                DistantLand::beginSkyZone();
#ifdef TRACY_ENABLE
                if (g_tracyActive) g_gpuTimer.markSkyStart();
#endif
            }
        } else {
            DrawStats::g_stage = DrawStats::UI;
#ifdef TRACY_ENABLE
            if (g_tracyActive)
                s_currentSceneZone = new tracy::ScopedZone(&s_sceneZoneLocs[3], 0, true);
#endif
            // UI scene, apply post-process if there was anything drawn before it
            // Race menu will render an extra scene past this point
            if (DistantLand::ready && sceneCount > 0 && !isFrameComplete) {
                // After-first-person Forge composite (early-kickoff frames): this is the first
                // point past ALL of MW's main-view scenes (opaque, alpha, first-person, sunglare)
                // and before the HUD below — the correct order to lay the host frame, which
                // includes host-rendered hands, over MW's. BLIT ONLY: it reads g_mainTex, which
                // doDeferredFinish already finished + copied back at BeginScene(0), so it needs
                // no produce wait. The wait deliberately does NOT live here — with Phase 2 the
                // scenes between the kick and this point are empty (MW's 3D is rejected at the
                // proxy gate), so waiting here just parked the whole ~4.5ms produce inside the
                // Tracy UI zone (blocked≈workerRun, hidden≈0.3ms). It now drains at the NEXT
                // frame's onFrameAheadCollect instead, under Present + MW's ~5.5ms un-zoned
                // frame start (mwstart) — the only overlap window this frame shape still has.
                // onFrameAheadBlit self-gates on g_mainTexValid. Non-early frames composite at
                // EndScene(0) and skip this. postProcess() is a proven draw point here.
                if (DistantLand::earlyForgeKickoff) {
                    RenderProcess::onFrameAheadBlit(realDevice);
                }
                // MW-ONLY-UI: hand MW's world roots back BEFORE the UI/menu layer. Past this
                // point MW may render off the back buffer (local map at cell changes, inventory
                // previews) using these same roots — culled roots would draw them empty. The
                // main-view traversal we wanted to skip is already behind us.
                MGE::GeometryCache::restoreWorldSuppression();
                DistantLand::postProcess();
            }

            // Render user HUD before Morrowind HUD
            if (isHUDready && !isHUDComplete) {
                MGEhud::draw();
            }

            isFrameComplete = true;
        }
    }

    return D3D_OK;
}

// EndScene - Multiple scenes per frame, non-alpha / 2x stencil / post-stencil redraw / alpha / 1st person / UI
// MGE intercepts first scene to draw distant land before it finishes, others it applies shadows to
HRESULT _stdcall MGEProxyDevice::EndScene() {
    if (DistantLand::ready && rendertargetNormal) {
        // The following Morrowind scenes get past the filters:
        // ~ Opaque meshes, plus alpha meshes with 'No Sorter' property (which should use alpha test)
        // ~ If stencil shadows are active, then shadow casters are deferred to be drawn in a scene after
        //    shadows are fully applied to avoid self-shadowing problems with simplified shadow meshes
        // ~ If any alpha meshes are visible, they are sorted and drawn in another scene (except those with 'No Sorter' property)
        // ~ If 1st person or sunglare is visible, they are drawn in another scene after a Z clear
        if (sceneCount == 0) {
            // Edge case, render distant land even if Morrowind has culled everything
            if (!stage0Complete) {
#ifdef TRACY_ENABLE
                if (g_tracyActive) g_gpuTimer.markSkyEnd();
#endif
                DistantLand::renderStage0();
                stage0Complete = true;
            }

            // Close the scene-0 draw window (timing + record-list drain)
            DistantLand::renderStage1();

            // Forge present-seam composite (end of scene 0, before scene 1):
            // onStage0Composite drives the host + alpha-blends the Forge colour over the
            // sky/distant-land already on the backbuffer (self-gates on F11; also flushes
            // geometry independent of the toggle).
            //
            // S5a: a second part ran first — renderCacheDepthToMainZ, which re-drew the cache
            // set depth-only into MW's main depthstencil so scene 1's sorted-alpha occluded
            // against the Forge opaques. It cost ~3.5k depth draws/frame and had been gated
            // OFF by default (ForgeNearDepthReplay) since 2026-07-02, superseded by the host's
            // own sorted-alpha pass. It went with the rest of the DX9 depth layer.
            //
            // Async split: kick the host off FIRST so its D3D12 frame overlaps client work,
            // then wait+composite. Phase 2: when the early kickoff already fired at
            // BeginScene(0) (DistantLand::earlyForgeKickoff — the host has been rendering
            // under ALL of scene 0), skip the late kickoff and only Finish here. Otherwise
            // (F11-off / seam down) kick late — Phase 1 behaviour. The window between Kickoff
            // and Finish must stay IPC-free on both channels.
            //
            // Frame-ahead (early-kickoff frames only): the Finish moves to the NEXT frame's
            // BeginScene(0) collect and this composite point only blits the previous host
            // frame — the IPC-free window widens from scene 0 to the whole MW frame, which
            // the early-kickoff eligibility predicate already guarantees is RPC-free on both
            // channels.
            //
            // After-FP consume (early-kickoff frames): the produce wait + composite blit
            // move OUT of here to the first-person→UI transition (BeginScene UI branch,
            // the postProcess point). Phase 2 emptied scene 0, so waiting on the ~3ms
            // produce worker here just blocked exposed; deferring it to after scenes 1..FP
            // hides it under MW's alpha + first-person draws, and blitting there lays the
            // host frame (incl. host-rendered hands) in the correct order, before the HUD.
            // The N-1 host FINISH still ran at BeginScene (doDeferredFinish, ~0 — host is
            // hidden by frame-ahead) and already copied g_mainTex, so the relocated blit
            // needs no second g_kick holder. See mged3d8device BeginScene UI branch.
            //
            // Non-early frames (F11-off / seam down) never deferred and have no
            // after-FP overlap to gain — finish here exactly as before.
            if (!DistantLand::earlyForgeKickoff) {
                RenderProcess::waitProduce();
                if (!RenderProcess::kickoffPending()) {
                    RenderProcess::onStage0CompositeKickoff(realDevice);
                }
                RenderProcess::onStage0CompositeFinish(realDevice);
            }
        }
        // S5a: scenes 1+ used to call renderStage2 here, which replayed the recorded scene
        // draws into the depth texture (first-person / sorted alpha, for SSAO+DOF). Gone with
        // the depth texture. S3: the "MW's water plane never came into view, draw ours anyway"
        // fallback went with MGE's water renderer — the host's water is not tied to MW's grid
        // appearing, so it needs no such catch-up draw.
    }

    if (isFrameComplete && isHUDready && !isHUDComplete) {
        // Capture post-UI screenshots here
        DistantLand::checkCaptureScreenshot(true);

        // Render status overlay
        StatusOverlay::setFPS(calcFPS());
        StatusOverlay::show(realDevice);

        isHUDComplete = true;
    }

#ifdef TRACY_ENABLE
    delete s_currentSceneZone;
    s_currentSceneZone = nullptr;
#endif

    return ProxyDevice::EndScene();
}

// Clear - Occurs at start of frame, and also a z-clear before rendering 1st person and sunglare
// Skybox mesh doesn't extend over whole background; cleared background colour is visible at horizon
HRESULT _stdcall MGEProxyDevice::Clear(DWORD a, const D3DRECT* b, DWORD c, D3DCOLOR d, float e, DWORD f) {
    DistantLand::setHorizonColour(d);
    // FP cam diag: the z-only clear in scenes >= 1 is MW's pre-first-person depth clear —
    // arm the latch so the NEXT view/proj submitted (the arm scene's camera) get recorded.
    // Self-gates on wantsFPCapture inside; inert otherwise.
    if (isMainView && sceneCount >= 1 && (c & D3DCLEAR_ZBUFFER) && !(c & D3DCLEAR_TARGET)) {
        RenderProcess::noteFPZClear();
    }
    // The whole back buffer's colour cleared: a UI-only frame shows that colour, not the kept world (RenderProcess).
    if (rendertargetNormal && (c & D3DCLEAR_TARGET) && (a == 0 || !b)) {
        RenderProcess::noteBackBufferClear(d);
    }
    // Zone the clear during the scene-0 sky window — a Clear is a classic
    // point at which the CPU blocks on GPU backpressure, and that wait would
    // otherwise hide inside the "MW sky" zone.
    if (backBufferUnseen()) { return D3D_OK; }
    if (isMainView && sceneCount == 0 && !stage0Complete) {
        MGE_ZoneScopedN("MWsky:Clear");
        return ProxyDevice::Clear(a, b, c, d, e, f);
    }
    return ProxyDevice::Clear(a, b, c, d, e, f);
}

// SetTransform
// Projection needs modifying to allow room for distant land
// The projection MW last set, as MW set it. RenderedState does not track it; host-drawn UI needs it
// to put the menu camera's vertices in clip space (RenderProcess::captureUiDraw).
static D3DMATRIX s_lastProj = {};

HRESULT _stdcall MGEProxyDevice::SetTransform(D3DTRANSFORMSTATETYPE a, const D3DMATRIX* b) {
    captureTransform(a, b);
    if (a == D3DTS_PROJECTION && b) { s_lastProj = *b; }
    if ((a == D3DTS_TEXTURE0 || a == D3DTS_TEXTURE1) && b) {
        RenderProcess::noteUiTexMatrix(a == D3DTS_TEXTURE0 ? 0u : 1u, b);   // host-drawn UI (P3.5: video tiles)
    }

    if (rendertargetNormal) {
        if (a == D3DTS_VIEW) {
            // Check for UI view
            isMainView = !detectMenu(b);

            if (isMainView) {
                D3DXMATRIX view = *b;
                view *= camEffectsMatrix;
                RenderProcess::noteFPSceneTransform(false, &view);   // FP cam diag (submitted form)
                return ProxyDevice::SetTransform(a, &view);
            }
        } else if (a == D3DTS_PROJECTION) {
            // Only screw with main scene projection
            if (isMainView) {
                D3DXMATRIX proj = *b;
                DistantLand::setProjection(&proj);

                if (Configuration.MGEFlags & ZOOM_ASPECT) {
                    proj._11 *= Configuration.CameraEffects.zoom;
                    proj._22 *= Configuration.CameraEffects.zoom;
                }

                RenderProcess::noteFPSceneTransform(true, &proj);    // FP cam diag (submitted form)
                return ProxyDevice::SetTransform(a, &proj);
            }
        }
    }

    return ProxyDevice::SetTransform(a, b);
}

// SetMaterial
// Check for materials marked for hiding
HRESULT _stdcall MGEProxyDevice::SetMaterial(const D3DMATERIAL8* a) {
    captureMaterial(a);
    isWaterMaterial = (a->Power == 99999.0f);

    return ProxyDevice::SetMaterial(a);
}

// SetLight
// Capture what the sun is doing
HRESULT _stdcall MGEProxyDevice::SetLight(DWORD a, const D3DLIGHT8* b) {
    captureLight(a, b);

    // Exterior sunlight/interior "sun" appears to always be light 6
    if (a == 6 && DistantLand::ready) {
        DistantLand::setSunLight(b);
    }

    return ProxyDevice::SetLight(a, b);
}

// SetRenderState
// Ignore Morrowind fog settings, and run stage 0 rendering after lighting setup
HRESULT _stdcall MGEProxyDevice::SetRenderState(D3DRENDERSTATETYPE a, DWORD b) {
    captureRenderState(a, b);

    if (a == D3DRS_FOGVERTEXMODE || a == D3DRS_FOGTABLEMODE) {
        return D3D_OK;
    }
    // Drop MW's own fog ranges when MGE owns fog: with DL on (adjustFog sets DL-scale fog),
    // and equally when the Forge seam owns the frame with DL OFF — adjustFog then forces the
    // same DL-scale fog (forgeFog) so the horizon matches the host's DL.DrawDist-cell render,
    // and MW's per-frame vanilla-range sets would fight it right back to the short fog wall.
    if (((Configuration.MGEFlags & USE_DISTANT_LAND) || RenderProcess::forgeOwnsFrame())
        && (a == D3DRS_FOGSTART || a == D3DRS_FOGEND)) {
        return D3D_OK;
    }
    if (a == D3DRS_STENCILENABLE) {
        isStencilScene = b;
    }
    else if (a == D3DRS_STENCILREF) {
        stencilRef = b;
    }

    // Ambient is used for scene detection
    if (a == D3DRS_AMBIENT) {
        // Pure white ambient occurs with skydome and menu mode rendering
        // Ambient is also never set properly when high enough outside that Morrowind renders nothing
        isAmbientWhite = (b == 0xffffffff);
        {
            const RGBVECTOR dev = D3DCOLOR(b);
            lightrs.deviceAmbient.r = dev.r;
            lightrs.deviceAmbient.g = dev.g;
            lightrs.deviceAmbient.b = dev.b;
        }

        if (!isAmbientWhite) {
            // Save real ambient, can be used in future frames if no draw calls are provoked
            RGBVECTOR amb = D3DCOLOR(b);
            DistantLand::setAmbientColour(amb);
            lightrs.globalAmbient.r = amb.r;
            lightrs.globalAmbient.g = amb.g;
            lightrs.globalAmbient.b = amb.b;
        }
    }

    return ProxyDevice::SetRenderState(a, b);
}

// SetTextureStageState
// Override some sampler options
HRESULT _stdcall MGEProxyDevice::SetTextureStageState(DWORD a, D3DTEXTURESTAGESTATETYPE b, DWORD c) {
    // Whole-method lock: this override submits directly via realDevice->
    // SetSamplerState in two branches (bypassing the locked ProxyDevice base),
    // so the bare-forward lock in the base would miss those. Base
    // SetTextureStageState is intentionally left unlocked to avoid a re-lock.
    MGE_DEVLOCK();
    captureFragmentRenderState(a, b, c);
    if (a < 2 && (b == D3DTSS_ADDRESSU || b == D3DTSS_ADDRESSV)) {
        RenderProcess::noteUiTexAddress(a, b == D3DTSS_ADDRESSV, c);
    }

    // Sampler overrides to ensure trilinear/anisotropic filtering works
    // Note that DX8 had sampling state bound to texture stages instead of samplers
    if (b == D3DTSS_MINFILTER) {
        DWORD filter = (c != D3DTEXF_NONE) ? Configuration.ScaleFilter : D3DTEXF_NONE;
        return realDevice->SetSamplerState(a, D3DSAMP_MINFILTER, filter);
    } else if (b == D3DTSS_MIPFILTER) {
        DWORD filter = (c != D3DTEXF_NONE) ? D3DTEXF_LINEAR : D3DTEXF_NONE;
        return realDevice->SetSamplerState(a, D3DSAMP_MIPFILTER, filter);
    }

    return ProxyDevice::SetTextureStageState(a, b, c);
}

// DrawIndexedPrimitive - Where all the drawing happens
// Inspect draw calls for re-use later
HRESULT _stdcall MGEProxyDevice::DrawIndexedPrimitive(D3DPRIMITIVETYPE a, UINT b, UINT c, UINT d, UINT e) {
    // [s0cost] Is the ~2ms "MW draws" zone actually DRAWS? It stays ~2.1ms even with every world
    // root appCulled, which should leave almost nothing to draw — so either MW still issues a lot
    // of calls (our reject path is the cost) or it issues very few and the zone is engine/GPU time
    // between them (nothing here to attack). Count scene-0 DIPs and the wall time spent INSIDE
    // this handler; Present logs both against the zone. Handler-time << zone-time ⇒ not our draws.
    const bool s0probe = isMainView && sceneCount == 0;
    LARGE_INTEGER s0t0;
    if (s0probe) { QueryPerformanceCounter(&s0t0); ++g_s0Draws; }
    struct S0Probe {
        bool on; const LARGE_INTEGER* t0;
        ~S0Probe() {
            if (!on) return;
            LARGE_INTEGER t1; QueryPerformanceCounter(&t1);
            g_s0DrawTicks += (t1.QuadPart - t0->QuadPart);
        }
    } s0probeGuard{ s0probe, &s0t0 };

    // UI-stage draws into an OFFSCREEN target are not UI: MW's local-map tiles, fog of war, the inventory doll. They
    // stay on MW's device (until P3.2/P3.3 move them to the host); captured, the host replayed them over the screen
    // (the crossing frame's terrain rectangles) and the tiles stayed black.
    if (DrawStats::g_stage == DrawStats::UI && rendertargetNormal && RenderProcess::hostUiActive()) {
        // Host-drawn UI (tasks/forge-host-ui.md P1): captured for the host, never drawn here.
        rs.primType = a; rs.baseIndex = baseVertexIndex; rs.minIndex = b;
        rs.vertCount = c; rs.startIndex = d; rs.primCount = e;
        RenderProcess::captureUiDraw(&rs, &frs, &lightrs, &s_lastProj);
        return D3D_OK;
    }
    if (DrawStats::g_stage == DrawStats::UI && rendertargetNormal && (RenderProcess::seamProbe() & 4u)
        && RenderProcess::forgeOwnsFrame()) {
        return D3D_OK;   // MGE_SEAM_PROBE bit 2: the client draws no UI (measurement only)
    }
    if (DrawStats::g_stage == DrawStats::UI && uiCensusOn()) {
        rs.primType = a; rs.vertCount = c; rs.primCount = e;
        uiCensusRecord(rs, frs, isMainView, rendertargetNormal);
    }

    // Allow distant land to inspect draw calls
    bool isShadowStencil = isStencilScene && stencilRef <= 1;
    if (DistantLand::ready && rendertargetNormal && isMainView && !isShadowStencil) {
        rs.primType = a;
        rs.baseIndex = baseVertexIndex;
        rs.minIndex = b;
        rs.vertCount = c;
        rs.startIndex = d;
        rs.primCount = e;

        if (!stage0Complete && !isAmbientWhite) {
            // At this point, only the sky is rendered in exteriors, or nothing in interiors
#ifdef TRACY_ENABLE
            if (g_tracyActive) g_gpuTimer.markSkyEnd();
#endif
            DistantLand::renderStage0();
            stage0Complete = true;
            DistantLand::beginDrawsZone();
        }

        if (isWaterMaterial) {
            // S3: MGE's replacement water plane is gone, so the ONLY reason to swallow MW's
            // own water grid is that the Forge host draws that surface itself (WT1-WT3).
            // The gate moved from distantWater (an MGE-feature flag) to forgeOwnsFrame for
            // that reason: with the seam off there is no replacement to draw, so letting MW's
            // grid through is what keeps the F11-off side a true vanilla frame instead of a
            // waterless one.
            if (RenderProcess::forgeOwnsFrame()) {
                return D3D_OK;
            }
        } else {
            // Let distant land record call and skip if signalled
            if (!DistantLand::inspectIndexedPrimitive(sceneCount, &rs, &frs, &lightrs)) {
                return D3D_OK;
            }
        }
    }

    if (backBufferUnseen()) { return D3D_OK; }
    // Zone the engine's scene-0 sky draws (everything before the first world
    // draw triggers renderStage0). Localizes whether the long "MW sky" window
    // is spent in these draws vs. before the first draw (BeginScene/Clear).
    if (isMainView && sceneCount == 0 && !stage0Complete) {
        MGE_ZoneScopedN("MWsky:DIP");
        return ProxyDevice::DrawIndexedPrimitive(a, b, c, d, e);
    }
    // MW's UI over a Forge composite: the scene under it already carries MW's gamma (the host's
    // resolve), so the UI takes it per draw instead of from a full-screen pass (swgamma.h).
    if (DrawStats::g_stage == DrawStats::UI && rendertargetNormal && RenderProcess::compositedThisFrame()
        && SwGamma::uiDrawBegin(realDevice, frs, rs.texture)) {
        const HRESULT hr = ProxyDevice::DrawIndexedPrimitive(a, b, c, d, e);
        SwGamma::uiDrawEnd(realDevice);
        return hr;
    }
    return ProxyDevice::DrawIndexedPrimitive(a, b, c, d, e);
}

// The other draw calls (P3.5). MW's main menu, loading screens, cursor and videos draw through these, which went straight
// to the device: the host-drawn UI never saw them, so those screens were black under the takeover. Same rule as the DIP:
// a UI-stage draw into the back buffer is captured for the host; any other draw into the never-shown back buffer is
// dropped in takeover mode; everything else (offscreen targets, F11 off) reaches MW's device as before.
static bool uiCaptureNow() {
    return DrawStats::g_stage == DrawStats::UI && rendertargetNormal && RenderProcess::hostUiActive();
}

HRESULT _stdcall MGEProxyDevice::DrawPrimitive(D3DPRIMITIVETYPE a, UINT b, UINT c) {
    if (uiCaptureNow()) {
        RenderProcess::captureUiDrawPrim(&rs, &frs, &lightrs, &s_lastProj, a, b, c);
        return D3D_OK;
    }
    if (backBufferUnseen()) { return D3D_OK; }
    return ProxyDevice::DrawPrimitive(a, b, c);
}

HRESULT _stdcall MGEProxyDevice::DrawPrimitiveUP(D3DPRIMITIVETYPE a, UINT b, const void* c, UINT d) {
    if (uiCaptureNow()) {
        RenderProcess::captureUiDrawUP(&rs, &frs, &lightrs, &s_lastProj, a, b, c, d);
        return D3D_OK;
    }
    if (backBufferUnseen()) { return D3D_OK; }
    return ProxyDevice::DrawPrimitiveUP(a, b, c, d);
}

HRESULT _stdcall MGEProxyDevice::DrawIndexedPrimitiveUP(D3DPRIMITIVETYPE a, UINT b, UINT c, UINT d, const void* e,
                                                        D3DFORMAT f, const void* g, UINT h) {
    if (uiCaptureNow()) {
        RenderProcess::captureUiDrawIndexedUP(&rs, &frs, &lightrs, &s_lastProj, a, b, c, d, e, f == D3DFMT_INDEX16, g, h);
        return D3D_OK;
    }
    if (backBufferUnseen()) { return D3D_OK; }
    return ProxyDevice::DrawIndexedPrimitiveUP(a, b, c, d, e, f, g, h);
}

// Release - Free all resources when refcount hits 0
ULONG _stdcall MGEProxyDevice::Release() {
    // S5a: the MGE render thread was drained + joined here at refcount==1, before
    // ProxyDevice::Release freed the real device out from under a worker that could still
    // be mid-pass on the depth RT. Both the worker and that pass are gone.
    ULONG r = ProxyDevice::Release();

    if (r == 0) {
#ifdef TRACY_ENABLE
        g_gpuTimer.releaseAll();
#endif
        DistantLand::release();
        MGEhud::release();
        StatusOverlay::release();
        SwGamma::release();
    }

    return r;
}

// --------------------------------------------------------

// The first start under a new host program: the card's driver builds every shader, once, for a minute or more. The file says which
// program that was done for (its size and time).
static std::string hostProgram() {
    WIN32_FILE_ATTRIBUTE_DATA d = {};
    char t[64] = {};
    if (GetFileAttributesExA(XES_DIR XES_HOST ".exe", GetFileExInfoStandard, &d)) {
        std::snprintf(t, sizeof(t), "%lu %lu %lu", d.nFileSizeLow, d.ftLastWriteTime.dwHighDateTime, d.ftLastWriteTime.dwLowDateTime);
    }
    return t;
}
static bool shadersBuilt(bool write) {
    const char* const file = XES_DIR "shadersbuilt.txt";
    const std::string now = hostProgram();
    if (write) {
        if (FILE* f = std::fopen(file, "w")) { std::fputs(now.c_str(), f); std::fclose(f); }
        return true;
    }
    char was[64] = {};
    if (FILE* f = std::fopen(file, "r")) { if (!std::fgets(was, sizeof(was), f)) { was[0] = 0; } std::fclose(f); }
    return now == was;
}

// initOnLoad
// Initializes distant land
// Called after new game or load game is selected from the main menu
void initOnLoad() {
    // Frame-ahead backstop: a quickload can reach this re-init path
    // with the previous frame's deferred finish still pending — finish it before the
    // load path's blocking init RPCs (renderInit/allocVec) hit the window guard. Phase 0:
    // the FINISH lives in collectDeferredFinish now (onFrameAheadCollect only polls/probes).
    RenderProcess::collectDeferredFinish(nullptr);

    auto mwBridge = MWBridge::get();

    // Compose loading message from translated string
    char buffer[64];
    const char* loadingMessage = *(const char**)mwBridge->getGMSTPointer(602);
    int firstWordLength = 0;

    for (const char *c = loadingMessage; *c; ++c) {
        if (*c == ' ') { break; }
        ++firstWordLength;
    }

    std::snprintf(buffer, sizeof(buffer), "%.*s MGE XES...", firstWordLength, loadingMessage);
    const bool built = shadersBuilt(false);
    if (!built) {
        std::snprintf(buffer, sizeof(buffer), "MGE XES: first start, this takes a minute or two...");
    }
    const double tBar0 = LOG::sinceLaunchMs();
    LOG::logline(">> [startup] \"%s\" bar up at %.1f ms since launch", buffer, tBar0);
    mwBridge->showLoadingBar(buffer, 95.0);

    // Initialize distant land
    if (DistantLand::init()) {
        // Initially force view distance to max, required for full extent shadows and grass
        if (Configuration.MGEFlags & USE_DISTANT_LAND) {
            mwBridge->SetViewDistance(7168.0);
        }
    } else {
        Configuration.MGEFlags &= ~USE_DISTANT_LAND;
        StatusOverlay::setStatus("MGE XES serious error condition. Exit Morrowind and check mgexes.log for details.", StatusOverlay::PriorityError);
    }

    if (RenderProcess::started()) {
        if (!built) { shadersBuilt(true); }
        // The renderer draws the sun and its glow. Morrowind's own glare sprite would be added over it and comes out black.
        mwBridge->disableSunglare();
    } else {
        // There is no second renderer: Morrowind draws as it came. Say so once, in words a player can use.
        LOG::logline("!! [startup] the renderer did not start: Morrowind draws by itself");
        LOG::flush();
        static bool s_said = false;
        if (!s_said && GetEnvironmentVariableA("MGE_AUTODISMISS", nullptr, 0) == 0) {
            s_said = true;
            MessageBoxA(GetForegroundWindow(),
                "MGE XES could not start its renderer. Morrowind goes on as it came, without distant land and the other improvements.\n\n"
                "It needs Windows 10 or 11, a DirectX 12 graphics card (GTX 1660, RTX 2060, RX 5600 or better) and a current driver. "
                "For an older card please use MGE XE instead.\n\n"
                "mgexes\\mgexesHost64.log in the game's folder says more.",
                "MGE XES", MB_OK | MB_ICONWARNING | MB_SETFOREGROUND);
        }
    }

    // Clean up loading bar menu, otherwise it persists in the background
    mwBridge->destroyLoadingBar();

    const double tVideo0 = LOG::sinceLaunchMs();
    VideoPatch::start(DistantLand::device);
    const double tEnd = LOG::sinceLaunchMs();
    LOG::logline(">> [startup] \"MGE XE...\" bar total %.1f ms (VideoPatch %.1f ms), done at %.1f ms since launch",
                 tEnd - tBar0, tEnd - tVideo0, tEnd);
}

// detectMenu
// detects if view matrix is for UI / load bars
// the projection matrix is never set to ortho, making it unusable for detection
bool detectMenu(const D3DMATRIX* m) {
    if (m->_41 != 0.0f || !(m->_42 == 0.0f || m->_42 == -600.0f) || m->_43 != 0.0f) {
        return false;
    }

    if ((m->_11 == 0.0f || m->_11 == 1.0f) && m->_12 == 0.0f && (m->_13 == 0.0f || m->_13 == 1.0f) &&
            m->_21 == 0.0f && (m->_22 == 0.0f || m->_22 == 1.0f) && (m->_23 == 0.0f || m->_23 == 1.0f) &&
            (m->_31 == 0.0f || m->_31 == 1.0f) && (m->_32 == 0.0f || m->_32 == 1.0f) && m->_33 == 0.0f) {
        return true;
    }

    return false;
}

// --------------------------------------------------------
// State recording

HRESULT _stdcall MGEProxyDevice::SetTexture(DWORD a, IDirect3DBaseTexture8* b) {
    // Stages 1..3 matter to the AT3 captured-alpha path: MW folds a shape's dark/detail/glow maps
    // into extra stages of the same DIP, and a capture that reads stage 0 only draws it too bright.
    if (a < 4) {
        IDirect3DTexture9* real = b ? static_cast<ProxyTexture*>(b)->realTexture : NULL;
        rs.stageTexture[a] = real;
        if (a == 0) {
            rs.texture = real;
        }
    }
    return ProxyDevice::SetTexture(a, b);
}

// P3.1: a copy OUT of the back buffer is MW reading the picture (the save game's picture, its screenshot). Under the
// takeover nothing draws there, so the host's newest kept frame is put there first.
HRESULT _stdcall MGEProxyDevice::CopyRects(IDirect3DSurface8* a, const RECT* b, UINT c, IDirect3DSurface8* d, const POINT* e) {
    if (a && RenderProcess::forgeOwnsFrame() && (RenderProcess::seamProbe() & 4u)) {
        IDirect3DSurface9* back = nullptr;
        if (SUCCEEDED(realDevice->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &back)) && back) {
            IDirect3DSurface9* srcReal = static_cast<ProxySurface*>(a)->realSurface;
            const bool fromBack = srcReal == back;
            if (fromBack) { RenderProcess::fillBackBufferFromHost(realDevice); }
            else {
                // MW's SAVE PICTURE: it renders the world into its own 128x128 X8R8G8B8 target and copies that out (the
                // save file's screenshot record). Under the takeover that render is MW's own; the host's frame replaces it.
                D3DSURFACE_DESC sd = {};
                if (SUCCEEDED(srcReal->GetDesc(&sd)) && sd.Width == 128 && sd.Height == 128 && sd.Format == D3DFMT_X8R8G8B8
                    && (sd.Usage & D3DUSAGE_RENDERTARGET)) {
                    RenderProcess::fillSurfaceFromHost(realDevice, srcReal, false, true);
                }
            }
            back->Release();
            // [readback] which surfaces MW copies out of (the save picture is not the back buffer: find its target).
            static unsigned s_n = 0;
            if (s_n++ < 48) {
                D3DSURFACE_DESC sd = {}, dd = {};
                static_cast<ProxySurface*>(a)->realSurface->GetDesc(&sd);
                if (d) { static_cast<ProxySurface*>(d)->realSurface->GetDesc(&dd); }
                LOG::logline(">> [readback] CopyRects %s %ux%u fmt=%u usage=0x%X pool=%u -> %ux%u fmt=%u usage=0x%X pool=%u rects=%u%s",
                             fromBack ? "BACKBUFFER" : "surface", sd.Width, sd.Height, (unsigned)sd.Format, (unsigned)sd.Usage,
                             (unsigned)sd.Pool, dd.Width, dd.Height, (unsigned)dd.Format, (unsigned)dd.Usage, (unsigned)dd.Pool, c,
                             rendertargetNormal ? "" : " (offscreen RT bound)");
            }
        }
    }
    if (s_mapTileBound) {   // nothing was drawn: no copy, so the lock that follows waits for no GPU
        MapTiles::fillCopy(d ? static_cast<ProxySurface*>(d)->realSurface : nullptr);
        return D3D_OK;
    }
    const LARGE_INTEGER t0 = MwStall::now();
    const HRESULT hr = ProxyDevice::CopyRects(a, b, c, d, e);
    MwStall::copy(MwStall::ms(t0, MwStall::now()));
    return hr;
}

// The viewport, for the host-drawn UI (P3.5): MW draws the race menu's 3D head into a small viewport on the back buffer.
HRESULT _stdcall MGEProxyDevice::SetViewport(const D3DVIEWPORT8* a) {
    if (a) { RenderProcess::noteUiViewport(a->X, a->Y, a->Width, a->Height, a->MinZ, a->MaxZ); }
    return ProxyDevice::SetViewport(a);
}

HRESULT _stdcall MGEProxyDevice::SetVertexShader(DWORD a) {
    rs.fvf = a;
    return ProxyDevice::SetVertexShader(a);
}

HRESULT _stdcall MGEProxyDevice::SetStreamSource(UINT a, IDirect3DVertexBuffer8* b, UINT c) {
    if (a == 0) {
        rs.vb = (IDirect3DVertexBuffer9*)b;
        rs.vbOffset = 0;
        rs.vbStride = c;
    }
    return ProxyDevice::SetStreamSource(a, b, c);
}

HRESULT _stdcall MGEProxyDevice::SetIndices(IDirect3DIndexBuffer8* a, UINT b) {
    rs.ib = (IDirect3DIndexBuffer9*)a;
    return ProxyDevice::SetIndices(a, b);
}

HRESULT _stdcall MGEProxyDevice::LightEnable(DWORD a, BOOL b) {
    if (b) {
        if (std::find(lightrs.active.begin(), lightrs.active.end(), a) == lightrs.active.end()) {
            lightrs.active.push_back(a);
        }
    } else {
        if (std::remove(lightrs.active.begin(), lightrs.active.end(), a) != lightrs.active.end()) {
            lightrs.active.pop_back();
        }
    }
    return ProxyDevice::LightEnable(a, b);
}

void captureRenderState(D3DRENDERSTATETYPE a, DWORD b) {
    switch (a) {
    case D3DRS_VERTEXBLEND:
        rs.vertexBlendState = b;
        break;
    case D3DRS_ZWRITEENABLE:
        rs.zWrite = b;
        break;
    case D3DRS_ZENABLE:
        rs.zEnable = b;
        break;
    case D3DRS_ZFUNC:
        rs.zFunc = b;
        break;
    case D3DRS_CULLMODE:
        rs.cullMode = b;
        break;
    case D3DRS_ALPHABLENDENABLE:
        rs.blendEnable = (BYTE)b;
        break;
    case D3DRS_SRCBLEND:
        rs.srcBlend = (BYTE)b;
        break;
    case D3DRS_DESTBLEND:
        rs.destBlend = (BYTE)b;
        break;
    case D3DRS_ALPHATESTENABLE:
        rs.alphaTest = (BYTE)b;
        break;
    case D3DRS_ALPHAFUNC:
        rs.alphaFunc = (BYTE)b;
        break;
    case D3DRS_ALPHAREF:
        rs.alphaRef = (BYTE)b;
        break;
    case D3DRS_LIGHTING:
        rs.useLighting = (BYTE)b;
        break;
    case D3DRS_FOGENABLE:
        rs.useFog = (BYTE)b;
        break;
    case D3DRS_DIFFUSEMATERIALSOURCE:
        rs.matSrcDiffuse = (BYTE)b;
        break;
    case D3DRS_AMBIENTMATERIALSOURCE:
        rs.matSrcAmbient = (BYTE)b;
        break;
    case D3DRS_COLORVERTEX:
        rs.colorVertex = (BYTE)b;
        break;
    case D3DRS_EMISSIVEMATERIALSOURCE:
        rs.matSrcEmissive = (BYTE)b;
        break;
    }
}

void captureFragmentRenderState(DWORD a, D3DTEXTURESTAGESTATETYPE b, DWORD c) {
    FragmentState::Stage* s = &frs.stage[a];

    switch (b) {
    case D3DTSS_COLOROP:
        s->colorOp = (BYTE)c;
        break;
    case D3DTSS_COLORARG1:
        s->colorArg1 = (BYTE)c;
        break;
    case D3DTSS_COLORARG2:
        s->colorArg2 = (BYTE)c;
        break;
    case D3DTSS_ALPHAOP:
        s->alphaOp = (BYTE)c;
        break;
    case D3DTSS_ALPHAARG1:
        s->alphaArg1 = (BYTE)c;
        break;
    case D3DTSS_ALPHAARG2:
        s->alphaArg2 = (BYTE)c;
        break;
    case D3DTSS_BUMPENVMAT00:
        s->bumpEnvMat[0][0] = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_BUMPENVMAT01:
        s->bumpEnvMat[0][1] = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_BUMPENVMAT10:
        s->bumpEnvMat[1][0] = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_BUMPENVMAT11:
        s->bumpEnvMat[1][1] = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_TEXCOORDINDEX:
        s->texcoordIndex = c;
        break;
    case D3DTSS_BUMPENVLSCALE:
        s->bumpLumiScale = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_BUMPENVLOFFSET:
        s->bumpLumiBias = reinterpret_cast<float&>(c);
        break;
    case D3DTSS_TEXTURETRANSFORMFLAGS:
        s->texTransformFlags = c;
        break;
    case D3DTSS_COLORARG0:
        s->colorArg0 = (BYTE)c;
        break;
    case D3DTSS_ALPHAARG0:
        s->alphaArg0 = (BYTE)c;
        break;
    case D3DTSS_RESULTARG:
        s->resultArg = (BYTE)c;
        break;
    }
}

void captureTransform(D3DTRANSFORMSTATETYPE a, const D3DMATRIX* b) {
    switch (a) {
    case D3DTS_WORLDMATRIX(0):
        rs.worldTransforms[0] = *b;
        D3DXMatrixMultiply(&rs.worldViewTransforms[0], static_cast<const D3DXMATRIX*>(b), &rs.viewTransform);
        break;
    case D3DTS_WORLDMATRIX(1):
        rs.worldTransforms[1] = *b;
        D3DXMatrixMultiply(&rs.worldViewTransforms[1], static_cast<const D3DXMATRIX*>(b), &rs.viewTransform);
        break;
    case D3DTS_WORLDMATRIX(2):
        rs.worldTransforms[2] = *b;
        D3DXMatrixMultiply(&rs.worldViewTransforms[2], static_cast<const D3DXMATRIX*>(b), &rs.viewTransform);
        break;
    case D3DTS_WORLDMATRIX(3):
        rs.worldTransforms[3] = *b;
        D3DXMatrixMultiply(&rs.worldViewTransforms[3], static_cast<const D3DXMATRIX*>(b), &rs.viewTransform);
        break;
    case D3DTS_VIEW:
        rs.viewTransform = *b;
        lightrs.lightsTransformed.clear();
        break;
    }
}

void captureLight(DWORD a, const D3DLIGHT8* b) {
    // Morrowind uses non-contigous light IDs up to a large number (>512)
    LightState::Light* light = &lightrs.lights[a];

    // Copy values relevant to Morrowind
    // i.e. Morrowind has no spotlights and always sets range to FLT_MAX
    // The only light source with ambient is sunlight
    light->type = b->Type;
    light->diffuse = b->Diffuse;

    if (b->Type == D3DLIGHT_POINT) {
        light->position = b->Position;
        light->falloff.x = b->Attenuation0;
        light->falloff.y = b->Attenuation1;
        light->falloff.z = b->Attenuation2;
    } else {
        D3DXVec3Normalize((D3DXVECTOR3*)&light->position, (D3DXVECTOR3*)&b->Direction);
        light->ambient.x = b->Ambient.r;
        light->ambient.y = b->Ambient.g;
        light->ambient.z = b->Ambient.b;
    }
}

void captureMaterial(const D3DMATERIAL8* a) {
    // Morrowind does not use specular lighting
    rs.diffuseMaterial = a->Diffuse;
    frs.material.diffuse = a->Diffuse;
    frs.material.ambient = a->Ambient;
    frs.material.emissive = a->Emissive;
    frs.material.emissive.a = a->Power;
}

// --------------------------------------------------------
// FPS meter - Updates every 500ms. Morrowind's internal meter changes too fast and falsely clamps the fps.

float calcFPS() {
    static int lastMillis, framesSinceUpdate;
    static float fps = 0.0f;

    ++framesSinceUpdate;
    int millis = MWBridge::get()->getFrameBeginMillis();
    int diff = millis - lastMillis;

    if (diff >= 500) {
        fps = 1000.0f * framesSinceUpdate / diff;
        lastMillis = millis;
        framesSinceUpdate = 0;
    } else if (diff < 0) {
        lastMillis = millis;
    }

    return fps;
}
