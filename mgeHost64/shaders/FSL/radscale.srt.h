// mgeHost64 — PRE-EXPOSURE STEP (tasks/forge-moonlight.md P0b): multiply a store of SCENE RADIANCE by
// Pnew / Pold, in place, on the frame P steps.
//
// Every lane drawn this frame carries the new P by itself (it rides R or m). A store that remembers
// earlier frames does not: the probe GI's captured sky and emission, its field, volume, flow and cubes,
// the DDGI irradiance, SPECVIS's colour pyramid. Unscaled, each would light the frame 2^n off until it
// was next rewritten (a probe's captured sky: never, until its face is re-shot).
//
// One instance per (texture, mip); the host fills the list and picks the kind (radscale.comp.fsl).
// Resource names are unique across the merged compute SRTs; one SRT per header.
#pragma once

#define RADS_ARRAY  0   // Tex2DArray, rgb (the cubes: alpha is coverage or an inverse distance)
#define RADS_SH     1   // the probe field (pgi.srt.h gPgiSHOut): SH planes, metadata, the lanterns' L0
#define RADS_VOL    2   // the volume (opaque.srt.h gPgiVol): 9 planes x 2 windows, EYEVIS, LINKS
#define RADS_FLOW   3   // the flow field: the volume's 9 planes, then the priority
#define RADS_TEX2D  4   // Tex2D, rgb
#define RADS_PEEK   5   // the peek atlas: raw rows (albedo / emission checkerboard, sky) and lit rows
#define RADS_GBUF   6   // the G-buffer's sky lane (z) + its emission twin, both packed R11G11B10

STRUCT(RadScaleParams)
{
    DATA(float4, scale, None);   // x = Pnew / Pold, y = kind (RADS_*), z = 1: raw peek rows hold the emission checkerboard
    DATA(float4, dims,  None);   // xyz = width, height, slices; w = slices per plane (RADS_VOL, RADS_FLOW)
    DATA(float4, peek,  None);   // RADS_PEEK: x = peek face side, y = first near row's pixel y, z = near face side, w = near holds
};

BEGIN_SRT(RadScaleSrtData)
    BEGIN_SRT_SET(PerBatch)
        DECL_CBUFFER  (PerBatch, CBUFFER(RadScaleParams), gRadScale)
        DECL_RWTEXTURE(PerBatch, RWTex2DArray(float4),    gRadArr)
        DECL_RWTEXTURE(PerBatch, RWTex2D(float4),         gRadTex)
        DECL_RWTEXTURE(PerBatch, RWTex2D(uint4),          gRadGBuf)
        DECL_RWTEXTURE(PerBatch, RWTex2D(uint),           gRadGBufE)
    END_SRT_SET(PerBatch)
END_SRT(RadScaleSrtData)
