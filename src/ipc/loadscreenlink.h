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
    constexpr std::uint32_t kVersion = 11;
    constexpr LONG kDocument = 256 * 1024;
    constexpr LONG kPictures = 5;
    constexpr LONG kAhead = 3;                 // drawn ahead: what a load may hold the host up without a gap
    constexpr LONG kPlaces = 200, kLandSpan = 512, kRiseSpan = 4 * kLandSpan;
    struct Place { float eye[3], at[3]; std::int32_t cell[2]; std::int32_t kind; };   // vistaplaces.h
    constexpr double kBeatMs = 1000.0 / 60.0;
    struct Block {
        std::uint32_t version;                 // host, last of its first writes
        // client -> host
        volatile LONG width, height;           // the window; known long before the first load, so the host can get ready
        volatile LONG first;                   // this load's first picture
        volatile LONG request;                 // the newest picture wanted; 0 = none yet
        volatile LONG up;                      // 1 = pictures are being asked for; 0 = the host may let its targets go
        volatile LONG prompt;                  // 1 = the world is ready behind the screen; it waits for the player's key
        volatile LONG vista;                   // 1 = this load came out of a main menu vista: the screen comes out of that picture
        volatile LONG reachK, reachAdd;        // the lightReach mod: a lamp's radius x reachK / 1000 + reachAdd; 0 = as it is
        volatile LONG docSerial;               // odd while `document` is being written
        char document[kDocument];              // the screens and hints, from the MWSE mod (readDocument in loadscreen.cpp); "" = no screens
        // host -> client
        volatile LONG ready;                   // 1 = a request will be answered
        volatile LONG done;                    // the newest finished picture (its GPU work too)
        volatile LONG texSerial;               // counts up when the textures were made anew
        volatile LONG texture[kPictures];              // handles in the client's process
        volatile LONG texW, texH;
        volatile LONG docTaken;                // the docSerial whose screen is ready
        // For the main menu vistas (mgeHost64/vistaplaces.h), written once.
        volatile LONG placesReady;             // 1 = the rest is there
        LONG placeCount;
        Place places[kPlaces];                 // best first
        std::uint8_t land[kLandSpan * kLandSpan / 8];   // a bit for every cell that has land; cell (0, 0) in the middle
        std::uint8_t rise[kRiseSpan * kRiseSpan];       // the highest thing on every quarter of a cell (2048 units), land, rock, tree or house, in 128 units, rounded up
    };
    inline void names(DWORD clientPid, char (&block)[64], char (&work)[64], char (&done)[64]) {
        std::snprintf(block, sizeof block, "Local\\MGEXESLoadScreen-%lu", clientPid);
        std::snprintf(work, sizeof work, "Local\\MGEXESLoadScreen-%lu-work", clientPid);   // auto-reset: a request, or up changed
        std::snprintf(done, sizeof done, "Local\\MGEXESLoadScreen-%lu-done", clientPid);   // auto-reset: `done` moved
    }
}
