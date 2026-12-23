#pragma once
#include "ipc/geomwire.h"
#include "ipc/loadscreenlink.h"
#include "ipc/weatherwire.h"

#include <string>
#include <vector>

// MAIN MENU VISTAS (tasks/forge-menu-vistas.md): a view of the distant land behind Morrowind's main menu. A view is saved
// from the running game (camera, light, water, weather: everything a world frame carries besides its draw lists) and
// played back at the menu, where no game is loaded.
namespace Vista {
    struct View {
        std::string name, folder;
        bool found = false;        // a place found in the installed land (withPlaces), not a saved one
        float eye[3] = {};
        float right[3] = {}, up[3] = {}, fwd[3] = {};
        float scaleY = 1.0f;       // projection _22
        float zNear = 1.0f;
        float light[40] = {};      // RenderFrameParameters::lighting
        float water[14] = {};
        unsigned waterOn = 0;
        IPC::WeatherWire weather = {};
        struct Sky {                       // Morrowind's own sky shapes: clouds, sun, moons, stars
            IPC::SkyDrawWire draw = {};    // slot and texIndex are filled in at the menu
            std::string mesh, texture;     // path of the mesh, next to its vistas.txt: vertex count, index count, GeomVertexWire[], uint16[]
        };
        std::vector<Sky> sky;
    };

    // The views of every folder the MWSE mod named (MGEMenuVistas: <folder>\vistas.txt), read when they are first wanted.
    const std::vector<View>& views();
    unsigned revision();                 // counts up when the folders change: pointers into views() are void then
    std::string folder();                // the first of them, where new views are saved; "" = none
    void append(const View& v);          // to that folder; a view of the same name is replaced

    // What the installed land offers: the saved views whose land is there, and every place the host found (mgeHost64/vistaplaces.h)
    // under the sky, light and weather of one of the saved views, by chance. null = the saved views, unchecked.
    std::vector<View> withPlaces(const LoadScreenLink::Block* land, unsigned seed);
    std::size_t pick(const std::vector<View>& all, std::vector<std::string>& seen, unsigned chance);   // not a place in `seen` (emptied, but for the last, when all were)

    // The camera out of a camera-relative row-vector view-projection; eye and light are the caller's.
    void fromViewProj(View& v, const float vp[16]);
    void lookAt(View& v, const float eye[3], const float target[3]);   // level horizon
    // The view `seconds` after it came up (slow drift; moves v.eye) as a camera-relative view-projection.
    void at(const View& from, double seconds, float aspect, View& now, float vp[16]);
}
