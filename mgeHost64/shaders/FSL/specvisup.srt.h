// mgeHost64 — SPECVIS pass 2: the depth-aware upsample SRT (half res -> the full-res gSpecVis,
// gLocalVis and gLocalDir the colour frags read).
//
// PerFrame, deliberately NOT pass 1's PerDraw: the two dispatch back to back, and a different
// frequency is what gtao.srt.h records as the cure for the compute rebind cache. The head is in
// aoblur.srt.h's PerFrame order (CBV, SRV, SRV, UAV); gStbn is there only because aocommon.h.fsl names
// it (this pass never dithers).
#pragma once

#include "specvisparams.h.fsl"

BEGIN_SRT(SpecVisUpSrtData)
    BEGIN_SRT_SET(PerFrame)
        DECL_CBUFFER(PerFrame, CBUFFER(SpecVisParams), gAOParams)
        DECL_TEXTURE(PerFrame, Tex2D(float4), gSpecVisHalf)    // pSpecVisHalf (pass 1's output)
        DECL_TEXTURE(PerFrame, Tex2D(float), gLinearDepthIn)   // pLinearDepth (FULL res)
        DECL_RWTEXTURE(PerFrame, WTex2D(float4), gSpecVisOut)  // pSpecVis (FULL res) — the frags' gSpecVis
        DECL_TEXTURE(PerFrame, Tex2D(float4), gStbn)           // type-valid only (aocommon.h.fsl names it)
        DECL_TEXTURE(PerFrame, Tex2D(float4), gLocalVisHalf)   // pLocalVisHalf (the cosine rays' hits)
        DECL_RWTEXTURE(PerFrame, WTex2D(float4), gLocalVisOut) // pLocalVis (FULL res) — the frags' gLocalVis
        DECL_TEXTURE(PerFrame, Tex2D(float4), gLocalDirHalf)   // pLocalDirHalf (their mean direction)
        DECL_RWTEXTURE(PerFrame, WTex2D(float4), gLocalDirOut) // pLocalDir (FULL res) — the frags' gLocalDir
        // THE CONE (specVisCone): the mirror hit's uv in LAST frame's snapshot, where the frags read it
        // from the colour pyramid (svcolorpyr.srt.h).
        DECL_TEXTURE(PerFrame, Tex2D(float2), gSpecUvHalf)     // pSpecVisUvHalf (pass 1's output)
        DECL_RWTEXTURE(PerFrame, WTex2D(float2), gSpecUvOut)   // pSpecVisUv (FULL res) — the frags' gSpecVisUv
    END_SRT_SET(PerFrame)
END_SRT(SpecVisUpSrtData)
