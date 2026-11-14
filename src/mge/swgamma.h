#pragma once

// MW's Video-menu gamma, applied in SOFTWARE (the hardware ramp is never touched — see
// proxydx/d3d8device.cpp SetGammaRamp / g_displayGamma). Who applies it depends on who drew the pixel:
//
//   Forge composite frames  the host applies it to the scene in resolve.frag, before its 8-bit write;
//                           MW's UI, drawn by mgecore over the composite, goes through uiDrawBegin /
//                           uiDrawEnd: a pixel shader that reproduces the UI's one texture stage and
//                           raises the result to the gamma power. So the scene is never gamma'd twice.
//   every other frame       (main menu, loading, video, F11 off, the DX9 path) one full-screen pass at
//                           Present over the whole backbuffer — presentPass().

struct FragmentState;
struct IDirect3DDevice9;
struct IDirect3DBaseTexture9;

namespace SwGamma {
    bool active();   // MW's ramp is not the identity

    // Around one UI-stage draw on the main backbuffer. Begin returns false (and changes nothing) when
    // gamma is off or the texture-stage setup is not one the shader reproduces; the draw then runs
    // fixed-function, ungamma'd, and the first such setup is logged.
    bool uiDrawBegin(IDirect3DDevice9* dev, const FragmentState& frs, IDirect3DBaseTexture9* tex);
    void uiDrawEnd(IDirect3DDevice9* dev);

    // At Present, for a frame that had no Forge composite: gamma over the whole backbuffer.
    void presentPass(IDirect3DDevice9* dev);

    void release();
}
