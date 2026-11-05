// mgeHost64 — THE VOXEL SURFACE CACHE's debug view (knob pgiDdgiDebug; pgiddgi.h.fsl has the layout). A private graphics
// SRT, as pgiwall.srt.h: one full-screen triangle into the scene colour, in the main pass.
#pragma once

STRUCT(PgiVoxViewParams)
{
    // clip -> the frame's relative world (the eye at the origin, as the wall view's).
    DATA(float4x4, invVP, None);
    // xyz = the window's first corner in that relative space, w = the voxel size (u).
    DATA(float4, rel, None);
    // xyz = the window's first voxel (absolute index: the toroidal storage's key), w = the view (pgiDdgiDebug).
    DATA(float4, org, None);
    // x = VX, y = VZ, z = the view's 1 / E, w = 0.
    DATA(float4, misc, None);
    // The COARSE cascade (gPgiVoxC): relC = its first corner in the relative space, w = its voxel size; orgC xyz = its first
    // voxel (absolute); miscC x = CX, y = CZ.
    DATA(float4, relC, None);
    DATA(float4, orgC, None);
    DATA(float4, miscC, None);
    // THE DDGI PROBES (views 2 / 3 / 6; pgiddgi.h.fsl "PHASE 1"): ddgi0 xyz = the probe window's first node, w = S (0 = no
    // probes: those views show albedo); ddgi1 xyz = its dims; ddgiEye xyz = the eye, absolute (the hit's absolute point).
    DATA(float4, ddgi0, None);
    DATA(float4, ddgi1, None);
    DATA(float4, ddgiEye, None);
};

BEGIN_SRT(PgiVoxSrtData)
    BEGIN_SRT_SET(PerDraw)
        DECL_CBUFFER(PerDraw, CBUFFER(PgiVoxViewParams), gPgiVoxViewParams)
        DECL_TEXTURE(PerDraw, Tex2DArray(uint),          gPgiVox)
        DECL_TEXTURE(PerDraw, Tex2DArray(uint),          gPgiVoxC)
        DECL_BUFFER (PerDraw, Buffer(float4),            gPgiDdgiProbeV)
        DECL_TEXTURE(PerDraw, Tex2D(float4),             gPgiDdgiIrrV)
        DECL_TEXTURE(PerDraw, Tex2D(float2),             gPgiDdgiDistV)
    END_SRT_SET(PerDraw)
END_SRT(PgiVoxSrtData)
