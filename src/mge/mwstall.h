#pragma once
// [mwline]: what MW's main thread does on the device while it is stopped (a cell crossing, a door), as a timeline.
// Log only; built with MGE_MWLINE=1. Device calls and MWSE's cell events (tools/mwse-dev-mods/crossclock) are the only
// sources: both stamp clock(), so the two logs line up to 1 ms. tasks/forge-mw-loader.md.
#include "proxydx/d3d8header.h"
#include <cstdint>

namespace MwLine {
    bool on();
    bool inCrossing();
    bool mapSceneAway();   // MW is making map tiles without its scene in the map (mwstall.cpp, hkMapTile): they must not be drawn
    double loaderMs();   // how long MW's cell loader has been running (any thread); 0 = not in it. An ordinary call takes 0.3 ms                              // MW is inside its border-crossing loader
    void begin();                                   // Present returned to MW
    void target(IDirect3DSurface9* rt, bool back);  // SetRenderTarget
    void end(double gapMs);                         // the next main scene: print if the stop was long
    // Wraps the call sites MWSE patches and documents (PatchUtil.cpp), over whatever MWSE put there; at the first frame.
    // Always: a border crossing's map-menu rebuild (~3-5 ms) runs a few frames later (MGE_MAPLATER=0 = at once).
    // MGE_MWLINE=1: timers on MW's steps as well.
    void hookSteps();
    // One device call of the main thread, timed into the span that is open.
    enum Op { Draw, Copy, CreateTex, CreateBuf, Lock, UpdateTex, Clear, OpCount };
    struct Timed {
        explicit Timed(Op op);
        ~Timed();
        int64_t t0; Op op;
    };
}
