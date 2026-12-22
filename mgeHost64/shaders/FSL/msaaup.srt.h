// mgeHost64 — MSAA 2x UPSAMPLE SRT (msaaup.comp.fsl). Its own set since the 2-FRAME option (2026-11-15):
// the pass reads its previous frame's samples and the motion vectors, which the resolve filter's SRT
// has no place for. Two instances, indexed by THIS frame's jitter parity: instance p writes
// gMuHistOut = history[p] and reads gMuHistIn = history[1 - p].
#pragma once

STRUCT(MuParams)
{
    DATA(float4, dims, None);   // xy = OUTPUT rect ; z = this frame's parity (0/1) ; w = 0 hard / 1 soft / 2 soft + wide
    DATA(float4, opts, None);   // x = firefly space on ; y > 0 = history usable (its scale: this frame's pre-exposure / its own) ; z = jPrev - jCur, x, SOURCE px ; w = still threshold, SOURCE px
    DATA(float4, rect, None);   // xy = SOURCE (render) rect
};

BEGIN_SRT(MsaaUpSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_CBUFFER(Persistent, CBUFFER(MuParams), gMuParams)
        DECL_TEXTURE(Persistent, Tex2DMS(float4, SAMPLE_COUNT), gMuSource)
        DECL_RWTEXTURE(Persistent, WTex2D(float4), gMuOut)
        DECL_TEXTURE(Persistent, Tex2D(float4), gMuHistIn)
        DECL_RWTEXTURE(Persistent, WTex2D(float4), gMuHistOut)
        DECL_TEXTURE(Persistent, Tex2D(float4), gMuMv)
    END_SRT_SET(Persistent)
END_SRT(MsaaUpSrtData)
