#include "mwstall.h"
#include "maptiles.h"
#include "support/log.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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
    bool s_inLoader = false; int s_mapUiIn = 0;   // frames until the map menu's rebuild put off from a crossing
    // MW rebuilds the map menu from its current state (it does the same whenever the map opens), so late is only late.
    // Doors, teleports and loads reach it by other paths and stay as they were.
    const bool s_mapLater = [] {
        char v[8] = {};
        GetEnvironmentVariableA("MGE_MAPLATER", v, sizeof v);
        return v[0] != '0';
    }();
    int __fastcall hkLoader(void* t, void* d, void* p) {
        { MarkScope m("mapTile"); MapTiles::frame(); }
        if (s_mapUiIn > 0 && --s_mapUiIn == 0) { MarkScope m("mapUi(later)"); s_mapUi(); }
        MarkScope m("CROSSING");
        s_inLoader = true;
        s_loaderT0.store(now());
        const int r = s_loader(t, d, p);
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
    if (!on()) { return; }
    s_relight = (This0)retarget(0x486FBE, (void*)&hkRelight);
    s_props   = (This0)retarget(0x420089, (void*)&hkProps);
    s_fx      = (This0)retarget(0x420090, (void*)&hkFx);
    s_update  = (Update)retarget(0x42009E, (void*)&hkUpdate);
    LOG::logline(">> [mwline] step timers on MWSE's call sites");
}

bool inCrossing() { return s_inLoader; }
double loaderMs() { const int64_t t = s_loaderT0.load(); return t ? ms(now() - t) : 0.0; }

void begin() {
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
