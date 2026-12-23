// THE LOADING SCREEN'S OWN LINE between Morrowind's process and the host (tasks/forge-loading-screens.md step 3). Not the RPC
// channel on purpose: during a load that one is busy for hundreds of milliseconds at a time. A named block of shared memory, made by
// the host at start; the client asks for pictures by number, a few ahead of the one on screen, and the host draws them in order.
// Picture n is in shared texture n % kPictures and shows the screen (n - first) beats after it came up.
// x86 and x64 read the same struct: fixed-size fields only.
#pragma once
#include <windows.h>
#include <cstdint>
#include <cstdio>

namespace LoadScreenLink {
    constexpr std::uint32_t kVersion = 2;
    constexpr LONG kPictures = 5;
    constexpr LONG kAhead = 3;                 // drawn ahead: what a load may hold the host up without a gap
    constexpr double kBeatMs = 1000.0 / 60.0;
    struct Block {
        std::uint32_t version;                 // host, last of its first writes
        // client -> host
        volatile LONG width, height;           // the window; known long before the first load, so the host can get ready
        volatile LONG first;                   // this load's first picture
        volatile LONG request;                 // the newest picture wanted; 0 = none yet
        volatile LONG up;                      // 1 = pictures are being asked for; 0 = the host may let its targets go
        // host -> client
        volatile LONG ready;                   // 1 = a request will be answered
        volatile LONG done;                    // the newest finished picture (its GPU work too)
        volatile LONG texSerial;               // counts up when the textures were made anew
        volatile LONG texture[kPictures];              // handles in the client's process
        volatile LONG texW, texH;
    };
    inline void names(DWORD clientPid, char (&block)[64], char (&work)[64], char (&done)[64]) {
        std::snprintf(block, sizeof block, "Local\\MGELoadScreen-%lu", clientPid);
        std::snprintf(work, sizeof work, "Local\\MGELoadScreen-%lu-work", clientPid);   // auto-reset: a request, or up changed
        std::snprintf(done, sizeof done, "Local\\MGELoadScreen-%lu-done", clientPid);   // auto-reset: `done` moved
    }
}
