#pragma once
// MW's local-map tiles, filled in after the crossing that made them (tasks/forge-mw-loader.md, step 4). Engine layouts are
// MWSE's (TES3Cell.h MappingVisuals, NIPixelData.h, NISourceTexture.h).
#include "proxydx/d3d9header.h"
#include <cstdint>

namespace MapTiles {
    struct Tile {
        void* cell = nullptr;
        int gx = 0, gy = 0;
        std::uint8_t* pixels = nullptr;   // the engine's own CPU copy: the world map paints from it
        unsigned w = 0, h = 0, bpp = 0;
        void* texture = nullptr;          // the NiSourceTexture
    };
    bool tileOf(void* cell, Tile& out);   // false: the cell has no tile
    int  loaded(Tile out[9]);             // the active exterior cells that have one

    // Copy the CPU pixels into the texture's GPU copy. MW marks its tiles static and never uploads one again.
    bool upload(const Tile& t);

    // A border crossing makes MW draw up to six tiles with the scene stopped. While the host can draw them (bridge.h
    // mapTile*), MW leaves them undrawn and the host's pictures go into the same tiles over the next frames. Loads, doors
    // and teleports keep MW's own. MGE_MAPTILES=0: MW draws them all; =compare: MW draws, the host as well, and both go
    // to F:\maptiles (nothing is written back).
    bool tileBound();       // MW bound its tile target, its map camera set: true = leave this one undrawn
    bool willSkip(int gx, int gy);   // before MW starts on a cell's tile: tileBound() is going to leave it undrawn
    void fillCopy(IDirect3DSurface9* dst);   // MW copies the tile left undrawn: hand it what the tile showed before
    void afterLoader();     // MW's crossing step returned
    void frame();           // once a frame, main thread: take a finished tile, ask for the next
}
