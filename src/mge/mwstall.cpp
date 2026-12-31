#include "../support/xespaths.h"
#include "mwstall.h"
#include "maptiles.h"
#include "datahandler_view.h"
#include "support/log.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <intrin.h>
#include <string>
#include <vector>

namespace MwLine {

namespace {
    struct Span { int64_t t0, t1; UINT w, h; unsigned targets; int64_t opT[OpCount]; unsigned opN[OpCount]; };
    std::vector<Span> s_spans;
    DWORD   s_main = 0;
    bool    s_open = false;
    int64_t s_freq = 1;
    int64_t now() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
    double ms(int64_t d) { return 1000.0 * double(d) / double(s_freq); }
    struct Mark { const char* name; int64_t t0, t1; };
    std::vector<Mark> s_marks;
    struct MarkScope {
        size_t i = SIZE_MAX;
        explicit MarkScope(const char* n) { if (s_open && GetCurrentThreadId() == s_main) { i = s_marks.size(); s_marks.push_back({ n, now(), 0 }); } }
        ~MarkScope() { if (i < s_marks.size()) { s_marks[i].t1 = now(); } }
    };

    // Replace the target of the E8 call / E9 jump at `site`, returning the old target (0 = not a call there).
    uintptr_t retarget(uintptr_t site, const void* fn) {
        auto* p = reinterpret_cast<unsigned char*>(site);
        if (*p != 0xE8 && *p != 0xE9) { LOG::logline("!! [mwline] no call at 0x%X (0x%02X)", (unsigned)site, *p); return 0; }
        int32_t rel; std::memcpy(&rel, p + 1, 4);
        const uintptr_t old = site + 5 + rel;
        const int32_t r2 = (int32_t)((uintptr_t)fn - (site + 5));
        DWORD prot;
        VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &prot);
        std::memcpy(p + 1, &r2, 4);
        VirtualProtect(p, 5, prot, &prot);
        return old;
    }
    using This0 = void(__fastcall*)(void*, void*);
    using Loader = int(__fastcall*)(void*, void*, void*);
    using C0 = void(__cdecl*)();
    using Update = void(__fastcall*)(void*, void*, float, int, int);
    This0 s_relight, s_props, s_fx; Loader s_loader; C0 s_mapUi; Update s_update;
    void __fastcall hkRelight(void* t, void* d) { MarkScope m("relight"); s_relight(t, d); }
    void __fastcall hkProps(void* t, void* d)   { MarkScope m("tileProps"); s_props(t, d); }
    void __fastcall hkFx(void* t, void* d)      { MarkScope m("tileFx"); s_fx(t, d); }
    void __fastcall hkUpdate(void* t, void* d, float f, int a, int b) { MarkScope m("tileLandUpdate"); s_update(t, d, f, a, b); }
    std::atomic<int64_t> s_loaderT0{ 0 };

    // MGE_MWPROF=1: where MW's main thread is during a border crossing, once a millisecond, into mgexes\\mwprof.txt (tools/motion/mwprof.py).
    // =2: every frame instead, kept when it took over 60 ms. Addresses only: the names come from MWSE's sources.
    namespace Prof {
        constexpr int kMost = 1200, kStack = 1024;                 // samples of one crossing; stack words of one sample
        struct Sample { int64_t t; DWORD ip; int n; DWORD w[kStack]; };
        Sample* s_samples = nullptr;
        std::atomic<int> s_n{ 0 };
        std::atomic<bool> s_go{ false }, s_idle{ true };
        HANDLE s_thread = nullptr;
        DWORD  s_top = 0;                                           // the main thread's stack ends here
        ULONG64 s_cycles = 0;
        IO_COUNTERS s_io = {};
        FILE*  s_out = nullptr;
        int mode() {
            static const int s_m = [] { char v[4] = {}; return GetEnvironmentVariableA("MGE_MWPROF", v, sizeof v) ? std::atoi(v) : 0; }();
            return s_m;
        }
        DWORD WINAPI run(void*) {
            HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_ALL_ACCESS);
            for (;;) {
                if (!s_go) { s_idle = true; Sleep(1); continue; }
                s_idle = false;
                const int k = s_n;
                if (s_go && k < kMost && SuspendThread(s_thread) != (DWORD)-1) {   // nothing here may allocate or lock until it runs again
                    CONTEXT c;
                    c.ContextFlags = CONTEXT_CONTROL;
                    Sample& s = s_samples[k];
                    s.n = 0;
                    if (GetThreadContext(s_thread, &c)) {
                        s.t = now();
                        s.ip = c.Eip;
                        s.n = c.Esp < s_top ? (int)std::min<DWORD>(kStack, (s_top - c.Esp) / 4) : 0;
                        std::memcpy(s.w, (const void*)c.Esp, s.n * 4);
                    }
                    ResumeThread(s_thread);
                    s_n = k + 1;
                }
                LARGE_INTEGER due; due.QuadPart = -10000;
                if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) { WaitForSingleObject(timer, 20); } else { Sleep(1); }
            }
        }
        void begin(int which) {
            if (mode() != which) { return; }
            if (!s_thread) {
                DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &s_thread, 0, FALSE, DUPLICATE_SAME_ACCESS);
                s_top = (DWORD)(uintptr_t)reinterpret_cast<NT_TIB*>(NtCurrentTeb())->StackBase;
                s_samples = new Sample[kMost];
                s_out = std::fopen(XES_DIR "mwprof.txt", "w");
                HANDLE h = CreateThread(nullptr, 0, run, nullptr, 0, nullptr);
                SetThreadPriority(h, THREAD_PRIORITY_HIGHEST);
            }
            s_n = 0;
            GetProcessIoCounters(GetCurrentProcess(), &s_io);
            QueryThreadCycleTime(GetCurrentThread(), &s_cycles);
            s_go = true;
        }
        void end(int which, int64_t t0) {
            if (mode() != which) { return; }
            ULONG64 cy = 0;
            QueryThreadCycleTime(GetCurrentThread(), &cy);
            const double wall = ms(now() - t0);
            s_go = false;
            while (!s_idle) { Sleep(0); }
            if (wall < (which == 2 ? 60.0 : 5.0) || !s_out) { return; }
            IO_COUNTERS io = {};
            GetProcessIoCounters(GetCurrentProcess(), &io);
            static const double s_perMs = [] { const unsigned __int64 a = __rdtsc(); const int64_t q = now(); while (ms(now() - q) < 5.0) {} return double(__rdtsc() - a) / ms(now() - q); }();
            std::fprintf(s_out, "C %.1f %.1f %llu %llu %llu\n", wall, double(cy - s_cycles) / s_perMs, io.ReadOperationCount - s_io.ReadOperationCount,
                         io.ReadTransferCount - s_io.ReadTransferCount, io.OtherOperationCount - s_io.OtherOperationCount);
            auto put = [](DWORD a, bool code) {
                HMODULE m = nullptr;
                char f[MAX_PATH] = {};
                if (a < 0x10000 || !GetModuleHandleExA(6 /*from address, no reference*/, (LPCSTR)(uintptr_t)a, &m) || !m) { if (code) { std::fprintf(s_out, " ?+0"); } return; }
                static HMODULE s_mod[64]; static char s_name[64][40]; static int s_count = 0;
                int i = 0;
                while (i < s_count && s_mod[i] != m) { ++i; }
                if (i == s_count && s_count < 64) {
                    GetModuleFileNameA(m, f, sizeof f);
                    const char* b = std::strrchr(f, '\\');
                    std::snprintf(s_name[i], sizeof s_name[i], "%s", b ? b + 1 : f);
                    for (char* c = s_name[i]; *c; ++c) { if (*c == ' ') { *c = '_'; } }
                    s_mod[s_count++] = m;
                }
                std::fprintf(s_out, " %s+%X", i < 64 ? s_name[i] : "more", (unsigned)(a - (DWORD)(uintptr_t)m));
            };
            for (int k = 0; k < s_n; ++k) {
                const Sample& s = s_samples[k];
                std::fprintf(s_out, "S %.2f", ms(s.t - t0));
                put(s.ip, true);
                int put_ = 0;
                for (int i = 0; i < s.n && put_ < 60; ++i) {
                    MEMORY_BASIC_INFORMATION mb;
                    const DWORD a = s.w[i];
                    if (a < 0x401000 || (a >= 0x7C0000 && a < 0x10000000)) { continue; }
                    static DWORD s_lo = 1, s_hi = 0; static bool s_code = false;
                    if (a < s_lo || a >= s_hi) {
                        if (!VirtualQuery((LPCVOID)(uintptr_t)a, &mb, sizeof mb)) { continue; }
                        s_lo = (DWORD)(uintptr_t)mb.BaseAddress; s_hi = s_lo + (DWORD)mb.RegionSize;
                        s_code = mb.State == MEM_COMMIT && mb.Type == MEM_IMAGE && (mb.Protect & (PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY | PAGE_EXECUTE));
                    }
                    if (s_code) { put(a, false); ++put_; }
                }
                std::fputc('\n', s_out);
            }
            std::fflush(s_out);
        }
    }

    bool s_inLoader = false; int s_mapUiIn = 0;   // frames until the map menu's rebuild put off from a crossing
    // MW rebuilds the map menu from its current state (it does the same whenever the map opens), so late is only late.
    // Doors, teleports and loads reach it by other paths and stay as they were.
    const bool s_mapLater = [] {
        char v[8] = {};
        GetEnvironmentVariableA("MGE_MAPLATER", v, sizeof v);
        return v[0] != '0';
    }();
    // MW starts loading the next row in the background only when the player nears the border, and stops for it (loading bar) when it
    // is not ready in time. It judges by the position it is given: give it the one LEAD seconds ahead, kept inside the grid's middle
    // cell, so that the row is asked for earlier and no border is crossed earlier. MGE_LOADAHEAD=0 = the player's own position.
    const float* aheadOf(void* dh, const float* p) {
        static const bool s_on = [] { char v[4] = {}; return !GetEnvironmentVariableA("MGE_LOADAHEAD", v, sizeof v) || v[0] != '0'; }();
        constexpr float kLead = 1.5f, kCell = 8192.0f, kInside = 64.0f;
        static float s_at[2], s_vel[2], s_out[3];
        static int64_t s_t = 0;
        const int64_t t = now();
        const double dt = ms(t - s_t) / 1000.0;
        const float dx = p[0] - s_at[0], dy = p[1] - s_at[1];
        if (s_t && dt < 0.004) { return p; }                        // called twice in one frame
        const bool steady = s_t && dt < 0.5 && std::fabs(dx) + std::fabs(dy) < kCell / 2;   // not a load, a door or a teleport
        for (int i = 0; i < 2; ++i) {
            const float v = steady ? float((p[i] - s_at[i]) / dt) : 0.0f;
            s_vel[i] = steady ? s_vel[i] + (v - s_vel[i]) * 0.2f : 0.0f;
            s_at[i] = p[i];
        }
        s_t = t;
        if (!s_on || !steady || MGE::DataHandlerView::currentInteriorCell(dh)) { return p; }
        const int grid[2] = { MGE::DataHandlerView::centralGridX(dh), MGE::DataHandlerView::centralGridY(dh) };
        for (int i = 0; i < 2; ++i) {
            const float lo = grid[i] * kCell, hi = lo + kCell;
            if (p[i] < lo || p[i] >= hi) { return p; }              // a border is being crossed: MW's own business
            s_out[i] = std::min(std::max(p[i] + s_vel[i] * kLead, std::min(p[i], lo + kInside)), std::max(p[i], hi - kInside));
        }
        s_out[2] = p[2];
        return s_out;
    }

    // MW MOVES ITS SCENE INTO THE MAP AND BACK at every border (9 ms on foot in Narsis for the way back alone), to draw tiles that the
    // host draws (maptiles.cpp). So it goes in at the first tile that MW does draw, and back only if it went. The call sites and the
    // idea are StormAtronach's (MWSE 0ab61b83c3), there for crossings without a new tile. Indoors stays as it was. MGE_MAPSCENE=1 = always.
    using Tile = void*(__fastcall*)(void*, void*, int, int, void*, float, float, float, float, void*);
    This0 s_sceneIn, s_sceneBack; Tile s_mapTile;
    void* s_mapCtl = nullptr;   // a scene still to go in
    unsigned s_moves = 0, s_spared = 0;
    void sceneIn() {
        if (!s_mapCtl) { return; }
        MarkScope m("mapSceneIn");
        s_sceneIn(s_mapCtl, nullptr);
        s_mapCtl = nullptr;
        ++s_moves;
    }
    void __fastcall hkSceneIn(void* t, void*) { s_mapCtl = t; }
    void __fastcall hkSceneBack(void* t, void* d) {
        if (s_mapCtl) { s_mapCtl = nullptr; ++s_spared; } else { MarkScope m("mapSceneBack"); s_sceneBack(t, d); }
        static unsigned s_said = 0;
        if (s_said++ < 32) { LOG::logline(">> [mapscene] border %u: moved %u, spared %u", s_said, s_moves, s_spared); }
    }
    void* __fastcall hkMapTile(void* t, void* d, int y, int x, void* cell, float px, float py, float pz, float north, void* acc) {
        if (s_mapCtl && cell && !MapTiles::willSkip(MGE::DataHandlerView::cellExteriorGridX(cell), MGE::DataHandlerView::cellExteriorGridY(cell))) { sceneIn(); }
        MarkScope m("mapTileMade");
        return s_mapTile(t, d, y, x, cell, px, py, pz, north, acc);
    }
    void hookMapScene() {
        char v[4] = {};
        if (GetEnvironmentVariableA("MGE_MAPSCENE", v, sizeof v) && v[0] == '1') { return; }
        struct Site { uintptr_t at, to; const void* fn; };
        const void* const tile = (const void*)&hkMapTile;
        const Site sites[] = { { 0x486B09, 0x420DB0, (const void*)&hkSceneIn }, { 0x486F0F, 0x421100, (const void*)&hkSceneBack },
            { 0x486B7B, 0x41FEA0, tile }, { 0x486BF6, 0x41FEA0, tile }, { 0x486C8A, 0x41FEA0, tile }, { 0x486D06, 0x41FEA0, tile },
            { 0x486D8A, 0x41FEA0, tile }, { 0x486DE9, 0x41FEA0, tile }, { 0x486E5F, 0x41FEA0, tile }, { 0x486EBE, 0x41FEA0, tile } };
        for (const Site& s : sites) {   // all of them as documented, or none (an MWSE that does this itself has its own calls here)
            int32_t rel; std::memcpy(&rel, reinterpret_cast<const void*>(s.at + 1), 4);
            if (*reinterpret_cast<const unsigned char*>(s.at) != 0xE8 || s.at + 5 + rel != s.to) {
                LOG::logline(">> [mapscene] off: another call at 0x%X", (unsigned)s.at);
                return;
            }
        }
        s_sceneIn = (This0)0x420DB0; s_sceneBack = (This0)0x421100; s_mapTile = (Tile)0x41FEA0;
        for (const Site& s : sites) { retarget(s.at, s.fn); }
        LOG::logline(">> [mapscene] MW's scene goes into the map only for a tile MW draws");
    }

    int __fastcall hkLoader(void* t, void* d, void* p) {
        p = const_cast<float*>(aheadOf(t, static_cast<const float*>(p)));
        { MarkScope m("mapTile"); MapTiles::frame(); }
        if (s_mapUiIn > 0 && --s_mapUiIn == 0) { MarkScope m("mapUi(later)"); s_mapUi(); }
        MarkScope m("CROSSING");
        s_inLoader = true;
        const int64_t t0 = now();
        s_loaderT0.store(t0);
        Prof::begin(1);
        const int r = s_loader(t, d, p);
        Prof::end(1, t0);
        s_loaderT0.store(0);
        s_inLoader = false;
        MapTiles::afterLoader();
        return r;
    }
    void __cdecl hkMapUi() {
        if (s_inLoader && s_mapLater) { s_mapUiIn = 7; return; }   // ~0.2 s at 30 fps: clear of the frames right after the stop, which carry the new cells
        MarkScope m("mapUi"); s_mapUi();
    }

    void span(UINT w, UINT h) {
        const int64_t t = now();
        if (!s_spans.empty()) { s_spans.back().t1 = t; }
        Span s = {};
        s.t0 = s.t1 = t; s.w = w; s.h = h; s.targets = w ? 1 : 0;
        s_spans.push_back(s);
    }
}

bool on() {
    static const bool s_on = [] {
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); s_freq = f.QuadPart;
        char v[8] = {};
        GetEnvironmentVariableA("MGE_MWLINE", v, sizeof v);
        return v[0] == '1';
    }();
    return s_on;
}

void hookSteps() {
    static bool s_done = false;
    if (s_done) { return; }
    s_done = true;
    on();
    s_loader  = (Loader)retarget(0x41B771, (void*)&hkLoader);
    s_mapUi   = (C0)retarget(0x420415, (void*)&hkMapUi);
    LOG::logline(">> [mwline] map rebuild after a crossing: %s", s_mapLater ? "7 frames later" : "at once");
    hookMapScene();
    if (!on()) { return; }
    s_relight = (This0)retarget(0x486FBE, (void*)&hkRelight);
    s_props   = (This0)retarget(0x420089, (void*)&hkProps);
    s_fx      = (This0)retarget(0x420090, (void*)&hkFx);
    s_update  = (Update)retarget(0x42009E, (void*)&hkUpdate);
    LOG::logline(">> [mwline] step timers on MWSE's call sites");
}

bool inCrossing() { return s_inLoader; }
bool mapSceneAway() { return s_mapCtl != nullptr; }
double loaderMs() { const int64_t t = s_loaderT0.load(); return t ? ms(now() - t) : 0.0; }

void begin() {
    static int64_t s_frame = 0;
    if (s_frame) { Prof::end(2, s_frame); }
    s_frame = now();
    Prof::begin(2);
    if (!on()) { return; }
    s_main = GetCurrentThreadId();
    s_spans.clear();
    s_marks.clear();
    s_open = true;
    span(0, 0);
}

void target(IDirect3DSurface9* rt, bool back) {
    if (!on() || !s_open || GetCurrentThreadId() != s_main) { return; }
    if (back) { span(0, 0); return; }
    D3DSURFACE_DESC d = {};
    if (rt) { rt->GetDesc(&d); }
    span(d.Width, d.Height);
}

void end(double gapMs) {
    if (!on() || !s_open) { return; }
    s_open = false;
    if (s_spans.empty()) { return; }
    s_spans.back().t1 = now();
    if (gapMs < 20.0) { return; }
    // Neighbours of one kind become one entry: the targets of a size, with the short back-buffer spans between them.
    std::vector<Span> g;
    for (const Span& s : s_spans) {
        const bool shortGap = !s.w && ms(s.t1 - s.t0) < 0.5;
        if (!g.empty() && (shortGap || (s.w && s.w == g.back().w && s.h == g.back().h))) {
            Span& b = g.back();
            b.t1 = s.t1; b.targets += s.targets;
            for (int i = 0; i < OpCount; ++i) { b.opT[i] += s.opT[i]; b.opN[i] += s.opN[i]; }
        } else { g.push_back(s); }
    }
    static const char* const kOp[OpCount] = { "draw", "copy", "mktex", "mkbuf", "lock", "updtex", "clear" };
    const int64_t t0 = g.front().t0;
    std::string line;
    char b[160];
    for (const Span& s : g) {
        const double t = ms(s.t1 - s.t0);
        if (t < 0.3) { continue; }
        if (s.w) { std::snprintf(b, sizeof b, " | @%.1f %ux%u x%u: %.1f", ms(s.t0 - t0), s.w, s.h, s.targets, t); }
        else     { std::snprintf(b, sizeof b, " | @%.1f engine: %.1f", ms(s.t0 - t0), t); }
        line += b;
        for (int i = 0; i < OpCount; ++i) {
            if (s.opN[i]) { std::snprintf(b, sizeof b, " %s %u=%.1f", kOp[i], s.opN[i], ms(s.opT[i])); line += b; }
        }
    }
    std::string marks;
    for (const Mark& m : s_marks) {
        const double t = ms(m.t1 - m.t0);
        if (t < 0.15) { continue; }
        std::snprintf(b, sizeof b, " | %s @%.1f %.1f", m.name, ms(m.t0 - t0), t);
        marks += b;
    }
    if (!marks.empty()) { LOG::logline(">> [mwsteps]%s", marks.c_str()); }
    LOG::logline(">> [mwline] %.1f ms ending at clock %ld%s", gapMs, (long)std::clock(), line.c_str());
}

Timed::Timed(Op o) : t0(0), op(o) {
    if (on() && s_open && GetCurrentThreadId() == s_main) { t0 = now(); }
}
Timed::~Timed() {
    if (t0 && s_open && !s_spans.empty()) { s_spans.back().opT[op] += now() - t0; ++s_spans.back().opN[op]; }
}

}
