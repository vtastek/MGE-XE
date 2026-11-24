// mgeHost64 — THE WALL MAP (knob pgiWall, tasks/forge-gi.md "indirect shadows"): the room's opaque statics and
// doors voxelised into one byte per cell, over the probe field's own window at 4 cells per field voxel. The
// probes' depth can tell a voxel what the PROBE saw; this tells it what stands between them.
//
// A private graphics SRT, as objvelocity.srt.h: no colour target, the result leaves through a UAV. Three passes
// over the whole-cell list (pgiRecordEmitters' draws), one along each axis, so a surface always has an axis that
// sees it face on. Set instances 0-2 = the axes, 3 = the debug view (pgiDebug 512).
//
// gPgiWall: PGI_WALL_X x PGI_WALL_X x PGI_WALL_Z, slices = z, 0 = empty, 1 = rigid static, 2 = multi-map.
#pragma once

#define PGI_WALL_RATIO 4
#define PGI_WALL_X     128   // kPgiVX * PGI_WALL_RATIO
#define PGI_WALL_Z     64    // kPgiVZ * PGI_WALL_RATIO

STRUCT(PgiWallParams)
{
    // The view: clip -> the frame's relative world (the payload's space, as the world matrices below).
    DATA(float4x4, invVP, None);
    // xyz = the grid's first corner in that relative space, w = the cell size (u).
    DATA(float4, rel, None);
    // x = the axis looked along (0 x, 1 y, 2 z); y = the view's 1 / E; z = the debug view's mode (0 = the map, 1 = THE THREAD,
    // knob pgiThreadView: regions + the thread line + walk distance from the eye; gPgiThread below).
    DATA(float4, axis, None);
};

BEGIN_SRT(PgiWallSrtData)
    BEGIN_SRT_SET(PerDraw)
        DECL_CBUFFER  (PerDraw, CBUFFER(PgiWallParams), gPgiWallParams)
        DECL_BUFFER   (PerDraw, Buffer(float4),         gPgiWallWorlds)   // 4 per draw: the D3DX matrix's rows, relative
        DECL_RWTEXTURE(PerDraw, RWTex2DArray(uint),     gPgiWallOut)
        DECL_TEXTURE  (PerDraw, Tex2DArray(uint),       gPgiWall)
        // THE THREAD (knob pgiThreadView, forgerender pgiThreadStep; user 2026-11-23: "a tunnel shape represented by a single thread
        // line ... every probe belongs the volume"): per wall cell, x + 128 (y + 128 z). Bits 0-15 = the cell's REGION (0xFFFF = solid
        // or none), 16 = on the thread, 17 = a region's centre (node), 18 = a neck between regions (portal), 19-31 = walk distance
        // from the eye's cell in cells (8191 = not reached). Written by the CPU after a wall-map build; the debug view only reads it.
        DECL_BUFFER   (PerDraw, Buffer(uint),           gPgiThread)
    END_SRT_SET(PerDraw)
END_SRT(PgiWallSrtData)
