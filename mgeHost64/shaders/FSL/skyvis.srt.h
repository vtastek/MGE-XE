// mgeHost64 — SKY-VISIBILITY, SCREEN PASS (tasks/forge-skyao-oracle.md "TWISTER" S3).
//
// The K sky-visibility maps (one D16 reverse-Z depth map of the static world per fixed sky
// direction) are read ONCE PER PIXEL here, at half resolution, right after the depth prepass — not
// per fragment in every lit shader. Per fragment was +6 ms: every overdrawn layer and every
// statics/grass VERTEX paid 32 maps, and pixels past the maps' reach paid the loop AND the march.
// The lit paths then read this texture with four loads (skyamb.h.fsl skyAOTermPx).
//
// gSkyVisParams.tiles holds, per map, the three clip rows (xyz . r + w) and the map's eye relative to
// THIS frame's camera — uniform-indexed cbuffer reads, the cheap kind.
#pragma once

#define SKYVIS_MAX_DIRS 32
#define SKYVIS_LAMPS    32     // lampsky.comp: fixed lamps asked a frame

STRUCT(SkyVisParams)
{
    DATA(float4x4, invViewProj, None);   // device depth -> camera-relative world (the GTAO matrix)
    DATA(float4,   dims,        None);   // xy = full render w,h ; zw = half (output) w,h
    DATA(float4,   params,      None);   // x = K, y = map res, z = depth bias (map units), w = PCF radius (texels)
    DATA(float4,   params2,     None);   // x = reach: no map covers a point farther than this;
                                         // y = water plane Z, camera-relative; z = 1 if the cell has one; w spare
    DATA(float4,   tiles[SKYVIS_MAX_DIRS * 4], None);   // per map: 3 clip rows, then (eye rel, cos zenith)
    // Appended AFTER tiles so every float offset the host writes above is unchanged (it fills by index).
    // x = receiver NORMAL OFFSET, world units (0 = the oracle's point compare); y = the share of each map's box,
    // from its edge inward, over which it fades into the march (the old 1/16 = 0.0625); zw spare.
    DATA(float4,   params3,     None);
    // REUSE (skyvis.comp svReuse). The visibility belongs to a WORLD position, so last frame's value of the same
    // point is this frame's. prevInvViewProj / prevViewProj = last dispatch's matrices, relative to ITS eye.
    DATA(float4x4, prevViewProj,    None);
    DATA(float4x4, prevInvViewProj, None);
    DATA(float4,   reuse,       None);   // xyz = this eye - last eye; w = 0 off, else 1 + the 8x8 tile phase (0..3) to refresh
    DATA(float4,   prevCam,     None);   // xyz = where last dispatch's view rays start, relative to ITS eye (not 0 in motion)
    // LAMPS (lampsky.comp): xyz = the lamp, relative to this frame's eye; w = 1 asked, 0 empty.
    DATA(float4,   lamps[SKYVIS_LAMPS], None);
    DATA(float4,   lampMap,     None);   // the height map, for lamps past the maps: xy = its origin relative to the eye, z = eye z, w = 1 / texel (0 = none)
};

BEGIN_SRT(SkyVisSrtData)
    BEGIN_SRT_SET(PerBatch)
        DECL_CBUFFER  (PerBatch, CBUFFER(SkyVisParams), gSkyVisParams)
        DECL_TEXTURE  (PerBatch, Tex2D(float),          gSvDepth)   // = pLinearDepth (device depth)
        DECL_TEXTURE  (PerBatch, Tex2DArray(float),     gSvMaps)    // = pSvmDepth
        DECL_RWTEXTURE(PerBatch, WTex2D(float4),        gSvOut)     // (vis, distance, coverage, 0)
        // 1x1: the same visibility at the CAMERA, (vis, -1, coverage, 1) — the first-person meshes'
        // (skyvis.comp's eye texel; read as opaque.srt.h gSkyVisEye). Appended last.
        DECL_RWTEXTURE(PerBatch, WTex2D(float4),        gSvEye)
        DECL_TEXTURE  (PerBatch, Tex2D(float4),         gSvHist)    // gSvOut as the last dispatch left it (w = age)
        DECL_TEXTURE  (PerBatch, Tex2D(float),          gSvHigh)    // pSkyHeight: the highest surface (lampsky.comp)
        DECL_RWBUFFER (PerBatch, RWBuffer(uint),        gSvLampOut) // 2 words a lamp: 8 points round it, a byte each (0..254 vis, 255 = no map)
    END_SRT_SET(PerBatch)
END_SRT(SkyVisSrtData)
