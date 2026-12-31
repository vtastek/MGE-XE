// mgeHost64 — BENT-NORMAL SMOOTHING SRT (bentsmooth.comp.fsl, user 2026-11-16).
//
// The bend (gAO.rgb) is wanted for its LOW-FREQUENCY part — the tilt that spreads out from a contact
// and ties two objects together — but it arrives carrying the AO pass's high-frequency content too:
// every grass blade in the depth bends the ground beside it, sampled at half res through a dither
// tile, and the blur gives rgb a stricter plane weight than it gives the AO, so the bend stays the
// noisier of the two. Once the bend drives DIRECT light, that noise multiplies the sun. This pass
// low-passes ONLY the rgb of pAOBlur, in place, with a wide separable depth-aware Gaussian; .a (the
// AO itself) is copied through untouched.
//
//   H pass: gBsAO (pAOBlur, read) -> gBsTmp (write)
//   V pass: gBsTmp (read)         -> gBsAO  (write rgb; .a re-read from gBsAO at the pixel's own texel)
// Both textures stay in UNORDERED_ACCESS; the host puts a UAV barrier between the passes.
#pragma once

STRUCT(BentSmoothParams)
{
    DATA(float4, dims, None);   // xy = render rect ; z = tap stride, px ; w = relative depth sigma
    DATA(float4, opts, None);   // x = 1 / (Gaussian sigma in taps)^2
};

BEGIN_SRT(BentSmoothSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_CBUFFER(Persistent, CBUFFER(BentSmoothParams), gBsParams)
        DECL_RWTEXTURE(Persistent, RWTex2D(float4), gBsAO)    // pAOBlur
        DECL_RWTEXTURE(Persistent, RWTex2D(float4), gBsTmp)   // pBentTmp
        DECL_TEXTURE(Persistent, Tex2D(float), gBsDepth)      // pLinearDepth (raw reverse-Z device depth)
    END_SRT_SET(Persistent)
END_SRT(BentSmoothSrtData)
