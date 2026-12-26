#pragma once
// PLACES FOR THE MAIN MENU VISTAS (tasks/forge-menu-vistas.md), found in whatever land and buildings are installed: towns (where
// doors and lamps stand close together) and mountains, each with the best camera around it. The hour and the weather of such a
// view come from the saved views (src/mge/vista.*).
#include <cstdint>
#include <vector>

namespace VistaPlaces {
    struct Place { float eye[3], at[3]; std::int32_t cell[2]; std::int32_t kind; float score; };   // kind 0 = town, 1 = mountain, 2 = from above
    void beginAsync();            // a low-priority thread; waits for the land itself. Needs cwd = the install directory
    bool ready();
    int count();                  // best first, those from above last; valid once ready()
    const Place& place(int i);
    const std::vector<std::uint8_t>& rise();   // loadscreenlink.h Block::rise
    int census();                 // --vista-places: find them now and print them
}
