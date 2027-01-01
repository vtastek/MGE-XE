// The loading screens: creatures as pen drawings on parchment that turn 3D and come alive (tasks/forge-loading-screens.md).
// Its own small D3D12 path on purpose: it must draw while the renderer's queue, thread and textures are busy with a load, and
// survive the scene being thrown away. Knows nothing of g_live.
#pragma once

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D12GraphicsCommandList;

namespace LoadScreen {
    // A main menu vista as a pen drawing (tasks/forge-menu-vistas.md), recorded into the renderer's own command list. The first
    // call only starts the pipeline's making on a thread; until that is done nothing is drawn. Leaves the list's heaps, root
    // signature and render target changed.
    struct InkFrame {
        ID3D12Resource* picture;       // BGRA8, in RENDER_TARGET before and after
        ID3D12Resource* depth;         // R32F device depth, shader-readable
        unsigned width, height;        // the picture's used part
        float depthU, depthV;          // the depth texture's used part
        float vista[16];               // bridge.h RenderFrameParameters::vista
    };
    // The finished vista, before the menu goes on it: a load that starts now comes out of this picture (loadscreenlink.h vista).
    void vistaKeep(ID3D12Device* dev, ID3D12GraphicsCommandList* cl, ID3D12Resource* picture, unsigned width, unsigned height);
    void vistaInk(ID3D12Device* dev, ID3D12GraphicsCommandList* cl, const InkFrame& f);

    // In the game (src/ipc/loadscreenlink.h): a thread of its own that draws the loading screens the client asks for. `device` is
    // asked until it gives the renderer's ID3D12Device. What is on them comes from the MWSE mod
    // "MGE XE Loading Screens"; without it Morrowind's own are shown. Off with MGE_LOADSCREEN=0.
    void serve(void* clientProcess, void* (*device)());
    // What the lightReach mod did to the lamps' radii (false = nothing).
    bool lampReach(float& scale, float& add);

    // mgexesHost64.exe --loadscreen <game dir> <shader> <layout file> <screen> <out.tga> [width height] [key=value ...]
    // One picture without the game; the keys override every figure's own (front=0.2 time=1.5 ...).
    int offline(int argc, char** argv);

    // mgexesHost64.exe --loadscreen-view <game dir> <shader> <layout file> <screen>
    // The same screen in a window with sliders. Space plays it from the start, R reads the layout and the shader again, S writes the slider values next to the
    // layout file (sliders.txt), Esc closes.
    int viewer(int argc, char** argv);
}
