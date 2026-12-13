// mgeHost64 — the mirror's sky, smeared the way a rough sea smears it (2026-12-11).
//
// The far-fog melt (skydome.h.fsl apDomeTarget) turns the far sea into "the empty sea": the sea's own
// reflection with nothing on it but the sky. That reflection needs the sky's CLOUDS, smeared by the sea's
// roughness — user 2026-12-11, rain: "should smear enough that clouds don't look visible like that, but also
// not invisible". The clear-sky facet model has no clouds, and the mirror pass cannot be the source: every
// melting far fragment then reads the mirror, and the mirror water mask (reflmask.srt.h) can cull nothing.
// The MIRROR's sky snapshot (pReflectSkyColor) is the source: taken right after the mirror sky draws and
// before any mirrored geometry (or the water mask's near-depth fill), so it holds the whole reflected sky,
// clouds included, and it is laid out in MAIN-screen space (a sea pixel's reflection sits at its own screen
// point). The main view's own sky snapshot was tried first and fails from any raised viewpoint: the sky a
// mid-distance sea reflects is above the top of the screen (clouds only in a band at the horizon, cut by a
// hard line, 12-11 rainy-beach replay).
//
// ⚠ VERTICAL, NOT ISOTROPIC. A rough sea's facets tilt the reflected ray mostly IN the plane of incidence:
// at grazing a slope spread sigma moves the mirrored elevation by ~2 sigma but the azimuth by ~2 sigma sin(g),
// next to nothing. So a cloud becomes a vertical streak with its horizontal shape kept. A plain mip pyramid
// read at the taps' spacing erased the clouds sideways too (the rainy sea came out flat). Here the snapshot
// is reduced once ([1,3,3,1] tent, half size) and then convolved with a VERTICAL Gaussian whose width the
// host sets from the melt's slope (streak.x, texels), so the melt's lobe taps join into one streak.
// PREMULTIPLIED like the snapshot: all four channels, identical weights (rows the horizon scissor never
// drew are a = 0 and hand their share to the clear-sky model in the reader).
#pragma once

STRUCT(SkyMipParams)
{
    DATA(float4, streak, None);   // x = vertical Gaussian sigma (streak texels), y/z = cols/rows of the
                                  // streak, w = px per radian (logged only)
};

BEGIN_SRT(SkyMipSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_CBUFFER  (Persistent, CBUFFER(SkyMipParams), gSkyMipParams)
        DECL_TEXTURE  (Persistent, Tex2D(float4),  gSkyMipSnap)    // pReflectSkyColor (first pass only)
        DECL_RWTEXTURE(Persistent, RTex2D(float4), gSkyMipSrc)     // the half-size level (streak pass)
        DECL_RWTEXTURE(Persistent, WTex2D(float4), gSkyMipDst)     // the half-size level (first pass)
        DECL_RWTEXTURE(Persistent, WTex2D(float4), gSkyStreakDst)  // the streak (streak pass only)
    END_SRT_SET(Persistent)
END_SRT(SkyMipSrtData)
