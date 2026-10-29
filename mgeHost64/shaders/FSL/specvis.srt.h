// mgeHost64 — SPECVIS pass 1: the HALF-RES march SRT (tasks/forge-specvis.md, v3 = traced rays
// injected into the probe lighting).
//
// Marches each half-res texel's MIRROR ray and a few COSINE rays through pLinearDepth, looks every hit
// up in LAST frame's colour and writes what those directions hold. Pass 2 (specvisup.srt.h) upsamples
// it to the full-res gSpecVis / gLocalVis / gLocalDir the colour frags read. The cbuffer and its
// gAOParams naming: specvisparams.h.fsl.
//
// PerDraw, the AO pass's frequency, in the AO pass's resource order (CBV, depth SRV, UAV, STBN SRV),
// then SPECVIS's own. The default root signature's tables are unbounded per kind at offset 0, so a
// slot's register is its declaration index and this set's layout is its own.
#pragma once

#include "specvisparams.h.fsl"

BEGIN_SRT(SpecVisSrtData)
    BEGIN_SRT_SET(PerDraw)
        DECL_CBUFFER(PerDraw, CBUFFER(SpecVisParams), gAOParams)
        DECL_TEXTURE(PerDraw, Tex2D(float), gLinearDepthIn)    // pLinearDepth (reverse-Z device depth, FULL res)
        DECL_RWTEXTURE(PerDraw, WTex2D(float4), gSpecVisOut)   // pSpecVisHalf: rgb = hit radiance, a = confidence
        DECL_TEXTURE(PerDraw, Tex2D(float4), gStbn)            // only read by the STBN dither rungs
        DECL_TEXTURE(PerDraw, Tex2D(float4), gPrevColor)       // pSpecVisColor: LAST frame's world, no arms, 1x
        // THE DIFFUSE HALF: the cosine rays that hit something. rgb = sum of their hits' radiance / n
        // (their cosine-MC share of the incident light), a = f = the blocked share.
        DECL_RWTEXTURE(PerDraw, WTex2D(float4), gLocalVisOut)  // pLocalVisHalf (RGBA16F)
        // ...and WHERE they hit: xyz = the blocked rays' mean direction, un-normalised, so its length
        // is their spread (1 = one direction). The frags look the probe up along it.
        DECL_RWTEXTURE(PerDraw, WTex2D(float4), gLocalDirOut)  // pLocalDirHalf (RGBA8_SNORM)
        // THE CONE (specVisCone): the mirror hit's uv in LAST frame's snapshot (0 = no hit), where the
        // frags read it from the colour pyramid at the lobe's width (svcolorpyr.srt.h).
        DECL_RWTEXTURE(PerDraw, WTex2D(float2), gSpecUvOut)    // pSpecVisUvHalf (R16G16_UNORM)
        // THE SMOOTH NORMAL (prepassNormal): the Z-prepass's interpolated vertex normal, sample 0,
        // FULL res; rgb = n * 0.5 + 0.5, a = 1 where a prepass draw wrote one. Read only while
        // svParams3.y is set; otherwise pLinearDepth stands in as a type-valid SRV.
        DECL_TEXTURE(PerDraw, Tex2D(float4), gNormalIn)        // pSceneNormal1x (R10G10B10A2_UNORM)
    END_SRT_SET(PerDraw)
END_SRT(SpecVisSrtData)
