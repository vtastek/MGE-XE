#include "loadpicture.h"

#include "d3d11present.h"
#include "ipc/loadscreenlink.h"
#include "support/log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace LoadPicture {
namespace {
    using LoadScreenLink::Block;

    Block*            s_block = nullptr;
    std::atomic<bool> s_running{ false };   // the thread is in its loop
    HANDLE            s_work = nullptr, s_done = nullptr, s_go = nullptr;
    std::mutex&       s_presentMx = *new std::mutex;   // held from "still up?" through the present (never destroyed: the thread is detached)
    std::atomic<bool> s_up{ false };
    std::atomic<bool> s_saving{ false };
    std::atomic<float> s_nightEye{ 0.0f };
    std::atomic<bool> s_asks{ false };      // Morrowind asked the player something during this load
    double            s_savingMs = 0.0;
    std::atomic<bool> s_wait{ false };      // the player says when the world is shown
    HWND              s_window = nullptr;
    UINT              s_w = 0, s_h = 0;
    double            s_beginMs = 0.0, s_lastMs = 0.0, s_worstMs = 0.0;
    unsigned          s_pictures = 0;
    using LoadScreenLink::kBeatMs;

    double nowMs() {
        static const double k = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return 1000.0 / (double)f.QuadPart; }();
        LARGE_INTEGER t;
        QueryPerformanceCounter(&t);
        return (double)t.QuadPart * k;
    }

    std::string& s_document = *new std::string;   // what the mod sent last; waits here until the host is up
    bool         s_documentDue = false;

    std::atomic<long> s_reachK{ 0 }, s_reachAdd{ 0 };   // what the lightReach mod did to the lamps, for the distant ones
    void sendReach() {
        if (s_block) { s_block->reachAdd = s_reachAdd.load(); s_block->reachK = s_reachK.load(); }
    }

    void sendDocument() {
        if (!s_block || !s_documentDue) { return; }
        s_documentDue = false;
        InterlockedIncrement(&s_block->docSerial);
        std::memcpy(s_block->document, s_document.c_str(), s_document.size() + 1);
        InterlockedIncrement(&s_block->docSerial);
        SetEvent(s_work);
    }

    // The host makes the block when it starts; until then every Present looks again, twice a second.
    bool open() {
        if (s_block) { return true; }
        static double s_next = 0.0;
        if (nowMs() < s_next) { return false; }
        s_next = nowMs() + 500.0;
        char block[64], work[64], done[64];
        LoadScreenLink::names(GetCurrentProcessId(), block, work, done);
        HANDLE map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, block);
        if (!map) { return false; }
        auto* b = (Block*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Block));
        CloseHandle(map);
        s_work = OpenEventA(EVENT_ALL_ACCESS, FALSE, work);
        s_done = OpenEventA(EVENT_ALL_ACCESS, FALSE, done);
        if (!b || b->version != LoadScreenLink::kVersion || !s_work || !s_done) {
            if (b) { UnmapViewOfFile(b); }
            if (s_work) { CloseHandle(s_work); s_work = nullptr; }
            if (s_done) { CloseHandle(s_done); s_done = nullptr; }
            return false;
        }
        s_block = b;
        sendReach();
        LOG::logline(">> [loadscreen] line to the host open");
        return true;
    }

    void run() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2 /*CREATE_WAITABLE_TIMER_HIGH_RESOLUTION*/, TIMER_ALL_ACCESS);
        if (!timer) { timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS); }
        for (;;) {
            WaitForSingleObject(s_go, INFINITE);
            double beat = nowMs();
            LONG n = s_block->first - 1;   // on screen
            s_running.store(true);
            while (s_up.load() && s_block->ready) {
                const double t0 = nowMs();
                for (LONG ask = std::max(n, (LONG)s_block->request); ask < n + LoadScreenLink::kAhead; ) {
                    D3D11Present::waitLoadPictureCopy((unsigned)(++ask % LoadScreenLink::kPictures));
                    InterlockedExchange(&s_block->request, ask);
                    SetEvent(s_work);
                }
                ++n;
                while (s_up.load() && s_block->ready && s_block->done < n) { WaitForSingleObject(s_done, 100); }
                const double t1 = nowMs(), wait = beat - t1;
                if (wait > 0.3 && timer) {
                    LARGE_INTEGER rel;
                    rel.QuadPart = -(LONGLONG)(std::min(wait, 50.0) * 10000.0);
                    if (SetWaitableTimer(timer, &rel, 0, nullptr, nullptr, FALSE)) { WaitForSingleObject(timer, 100); }
                }
                const double t2 = nowMs();
                std::lock_guard<std::mutex> l(s_presentMx);
                if (!s_up.load() || s_block->done < n) { break; }
                HANDLE tex[LoadScreenLink::kPictures];
                for (int i = 0; i < LoadScreenLink::kPictures; ++i) { tex[i] = (HANDLE)(LONG_PTR)s_block->texture[i]; }
                if (!D3D11Present::presentLoadPicture(s_window, s_w, s_h, tex, (unsigned)s_block->texSerial, (unsigned)(n % LoadScreenLink::kPictures))) {
                    LOG::logline("!! [loadscreen] a picture could not be presented: Morrowind's own loading screen from here");
                    s_up.store(false);
                    break;
                }
                const double t = nowMs();
                if (t - s_lastMs > 2.0 * kBeatMs) {
                    LOG::logline(">> [loadscreen] %.1f ms between pictures: %.1f for the host, %.1f for the beat, %.1f to present",
                                 t - s_lastMs, t1 - t0, t2 - t1, t - t2);
                }
                s_worstMs = std::max(s_worstMs, t - s_lastMs);
                s_lastMs = t;
                ++s_pictures;
                beat = std::max(beat + kBeatMs, t);
            }
            s_running.store(false);
        }
    }
}

void note(HWND window, UINT w, UINT h) {
    if (!open()) { return; }
    sendDocument();
    if (window) { s_window = window; }
    if (w && h && (s_block->width != (LONG)w || s_block->height != (LONG)h)) {
        s_block->width = (LONG)w;
        s_block->height = (LONG)h;
        SetEvent(s_work);
    }
}

bool ready() { return s_block && s_block->ready; }
bool up() { return s_up.load(); }
bool waits() { return s_wait.load(); }
bool ripe() {
    if (!s_wait.load()) { return true; }
    if (!s_block->prompt) {   // Morrowind's bar goes, the words come
        D3D11Present::setLoadOverlay(false);
        InterlockedExchange(&s_block->prompt, 1);
        LOG::logline(">> [loadscreen] the world is ready; waiting for the player");
    }
    return false;
}
bool saving() { return s_saving.load(); }
bool asks() { return s_asks.load(); }
float nightEye() { return s_nightEye.load(); }
void noteWorldFrame() {
    // A save that failed never says it is over. (Not at once: Morrowind draws the world once more for the save's own little picture.)
    if (s_saving.load() && nowMs() - s_savingMs > 3000.0) { s_saving.store(false); }
}
    const Block* places() { return open() && s_block->placesReady ? s_block : nullptr; }
double sinceMs() { return up() ? nowMs() - s_beginMs : 0.0; }
double lastMs() { return s_lastMs; }

bool begin(HWND window, UINT w, UINT h, bool overVista) {
    if (s_up.load()) { return true; }
    if (s_saving.load()) { return false; }
    note(window, w, h);
    if (s_running.load() || !ready() || s_block->texW != (LONG)w || s_block->texH != (LONG)h) { return false; }
    if (!s_go) {
        s_go = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        std::thread(run).detach();
    }
    s_w = w; s_h = h;
    D3D11Present::setLoadOverlay(false);
    s_wait.store(false);
    InterlockedExchange(&s_block->prompt, 0);
    s_beginMs = s_lastMs = nowMs();
    s_worstMs = 0.0;
    s_pictures = 0;
    InterlockedExchange(&s_block->vista, overVista ? 1 : 0);
    InterlockedExchange(&s_block->first, s_block->request + 1);
    InterlockedExchange(&s_block->up, 1);
    s_up.store(true);
    SetEvent(s_go);
    LOG::logline(">> [loadscreen] up%s", overVista ? ", out of the vista" : "");
    return true;
}

void end(const char* why) {
    if (!s_up.exchange(false)) { return; }
    s_wait.store(false);
    SetEvent(s_done);   // the thread may be waiting for a picture nobody needs any more
    std::lock_guard<std::mutex> l(s_presentMx);
    InterlockedExchange(&s_block->up, 0);
    SetEvent(s_work);
    LOG::logline(">> [loadscreen] down (%s): %.0f ms, %u pictures, longest gap %.1f ms", why, nowMs() - s_beginMs, s_pictures, s_worstMs);
}
}

// For the MWSE mod "MGE XE Loading Screens" (LuaJIT ffi, main thread): its screens and hints, as text. "" = Morrowind's own.
// 0 = too long.
extern "C" int __cdecl MGELoadingScreens(const char* document) {
    const std::string text = document ? document : "";
    if (text.size() >= (std::size_t)LoadScreenLink::kDocument) { return 0; }
    LOG::logline(">> [loadscreen] the mod sent %zu bytes of screens and hints", text.size());
    char dump[MAX_PATH] = {};   // for the tools that draw one screen without the game
    if (GetEnvironmentVariableA("MGE_LOADSCREEN_DOC", dump, sizeof dump) && dump[0]) {
        if (FILE* f = std::fopen(dump, "wb")) { std::fwrite(text.data(), 1, text.size(), f); std::fclose(f); }
    }
    LoadPicture::s_document = text;
    LoadPicture::s_documentDue = true;
    LoadPicture::sendDocument();
    return 1;
}

// 1 = the screen that is up stays until 0: the world gets ready behind it, then the screen's prompt shows. -1 = only asks.
// Returns whether it waits. (Never in the test runs: nobody is there to press a key.)
extern "C" int __cdecl MGELoadingScreensHold(int on) {
    static const bool s_nobody = GetEnvironmentVariableA("MGE_AUTODISMISS", nullptr, 0) != 0 && GetEnvironmentVariableA("MGE_LOADSCREEN_HOLD", nullptr, 0) == 0;
    if (on >= 0) { LoadPicture::s_wait.store(on > 0 && LoadPicture::up() && !s_nobody); }
    return LoadPicture::waits() ? 1 : 0;
}

// The lightReach mod made every lamp's radius x scale + add: the lamps of the distant land, read from the plugins, follow.
extern "C" void __cdecl MGELampReach(float scale, float add) {
    LoadPicture::s_reachK = std::clamp((long)(scale * 1000.0f + 0.5f), 0L, 10000L);
    LoadPicture::s_reachAdd = std::clamp((long)add, 0L, 10000L);
    LoadPicture::sendReach();
}

// Night Eye on the player, its magnitude (0 = none).
extern "C" void __cdecl MGENightEye(float magnitude) { LoadPicture::s_nightEye = std::clamp(magnitude * 0.01f, 0.0f, 2.0f); }

// 1 = Morrowind put up a box that wants an answer, 0 = a save begins to load.
extern "C" void __cdecl MGELoadAsks(int on) { LoadPicture::s_asks = on != 0; }

// 1 = the game is about to save: the bar that comes up now is no load and stays Morrowind's own. 0 = it has saved.
extern "C" void __cdecl MGELoadingScreensSaving(int on) {
    LoadPicture::s_savingMs = LoadPicture::nowMs();
    LoadPicture::s_saving.store(on != 0);
}

// A load is about to begin and what the mod sent just now is for it: waits until the host has that screen ready, `ms` at most. 1 = it is.
extern "C" int __cdecl MGELoadingScreensWait(int ms) {
    LoadPicture::s_saving.store(false);
    LoadPicture::Block* b = LoadPicture::s_block;
    if (!b || LoadPicture::up()) { return 0; }   // (no host yet: the text waits on our side)
    const double until = LoadPicture::nowMs() + (double)std::clamp(ms, 0, 1000);
    while (b->docTaken != b->docSerial) {
        if (LoadPicture::nowMs() >= until) { LOG::logline(">> [loadscreen] the load goes on without the new screen: not ready in %d ms", ms); return 0; }
        SetEvent(LoadPicture::s_work);
        Sleep(2);
    }
    return 1;
}
