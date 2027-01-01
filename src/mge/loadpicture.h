#pragma once
// THE LOADING SCREEN, Morrowind's side (tasks/forge-loading-screens.md step 3; host side mgeHost64/loadscreen.h, the line between them
// src/ipc/loadscreenlink.h). While Morrowind's main thread loads, a thread here asks the host for one picture after the other and
// presents it. Main only says when: begin() at Morrowind's first loading picture, end() when the world is ready to be shown.
#include <windows.h>
#include "ipc/loadscreenlink.h"

namespace LoadPicture {
    void note(HWND window, UINT w, UINT h);   // every Present: tells the host the window's size, so it is ready before the first load
    bool ready();                             // the host would answer
    bool begin(HWND window, UINT w, UINT h, bool overVista = false);  // false = not available, Morrowind's own loading screen shows
    bool up();
    bool waits();    // it stays until the player presses a key
    bool ripe();     // the world is ready to be shown: false = the player has not said so yet (the prompt is up from here on)
    bool saving();   // the game is writing a save: the bar on screen is no load
    float nightEye();   // the magnitude of Night Eye on the player / 100 (the nightEye mod)
    bool asks();     // Morrowind put up a box that wants an answer since this load began
    void noteWorldFrame();
    void end(const char* why);                // the last loading picture is out when this returns; nothing of ours follows it
    const LoadScreenLink::Block* places();    // the host's block once it has the places for the menu vistas, else null
    double sinceMs();                         // how long the loading screen has been up
    double lastMs();                          // when the newest loading picture was presented (QueryPerformanceCounter ms), 0 = none
}
