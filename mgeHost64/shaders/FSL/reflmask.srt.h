#pragma once

// REFLECTION WATER MASK (tasks/forge-water.md "R1 mirror mask"). Two compute kernels share this set:
//   reflmask.comp      — every screen pixel that can show water stamps its VIEW AZIMUTH bin;
//   reflmaskscan.comp  — one group turns the stamped bins into an inclusive prefix count,
// and reflmaskfill.frag (opaque.srt.h, gReflMaskPrefix) reads that prefix inside the mirror pass.
//
// Why AZIMUTH: every read the water shader makes from the mirror lies on (or within a few texels
// of) the screen line of its own pixel's vertical view plane — the smear axis is
// (cosI*t_hat, sinI*n) and the facet taps are (hz*cos e, -sin e), both in the plane through the eye
// that contains the view ray. All such lines meet at the nadir vanishing point; the set of mirror
// texels the water can read is therefore "every texel whose azimuth is near a water azimuth".
//
// water.frag is the ONLY reader. The aerial fog's far melt used to read it too (seaMirrorReflect: three
// taps reaching ~28 deg below every far fragment, which kept the whole lower mirror alive on a land frame
// and let this mask cull nothing); since 2026-12-11 it melts into the empty facet sea (skydome.h
// apDomeTarget). And water.frag's own reflection is multiplied by (1 - wSea), where wSea =
// apSeaDomeFade is EXACTLY 1 from the dome radius R on: water that far reads the mirror and discards it.

#define REFLMASK_BINS 4096u

// THE TILE MAP (2026-12-29, knob reflMaskTiles; the idea is scene-walk-v2's cullReflectionSurvivors). An azimuth
// says nothing about HOW FAR DOWN the water sits, so everything mirrored above and below it was drawn. One stamp per
// REFLMASK_TILES^2 screen tile that shows water; reflmaskgrow widens it by the isotropic pad and then by
// the water lobe's reach along each tile's own vertical plane; the fill masks what is left out. Mirror texels and
// main-view pixels share screen uv. gRmBins: [BINS + step * T*T) = stamped / padded;
// gRmPrefix: [BINS + 2 + tile] = 0 blank, 1 needed, 2 sky alone (no geometry: the ray starts inside the ground or a rock), [BINS + 2 + T*T] = 1 the map is on.
#define REFLMASK_TILES 128u
#define REFLMASK_TT    (REFLMASK_TILES * REFLMASK_TILES)

STRUCT(ReflMaskParams)
{
    DATA(float4x4, invViewProj,  None);   //  0..15 inverse of the MAIN reverse-Z world->clip
    DATA(float4,   screenParams, None);   // 16..19 xy = render w,h ; zw = 1/w, 1/h
    DATA(float4,   eyeWater,     None);   // 20..23 xyz = eyePos (frame space), w = water level, frame space
    DATA(float4,   maskParams,   None);   // 24..27 x = height margin (u), y = steep sin (opposite bin),
                                          //        z = pad (mirror texels), w = stamp (asuint)
    DATA(float4,   seaParams,    None);   // 28..31 x = the sea dome's radius R (0 = no aerial melt this frame),
                                          //        y = |skyZenith.y| (the fade's ray origin offset, u),
                                          //        z = the lobe reach's share toward the shore
    DATA(float4,   liftParams,   None);   // 32..35 the mesh's vertical reach above the level: x = Chebyshev xy
                                          //        radius of the displaced rings (swell + sim), y = the flat
                                          //        mesh's offset beyond it (snap + bias + slack); maskParams.x
                                          //        is the reach INSIDE the radius; z = the lobe's reach
                                          //        (radians of elevation), w = the pad in tiles (0 = tile map off)
    DATA(float4,   landMap,      None);   // 36..39 the height maps: xy = origin (frame space), z = 1 / texel, w = side in texels (0 = none)
    DATA(float4,   landZ,        None);   // 40..43 x = frame z -> absolute z; the near cut (step 2): y = 2 x the mirror plane, z = parts, w = their first args index
    DATA(float4x4, viewProj,     None);   // 44..59 the MAIN world->clip
};

BEGIN_SRT(ReflMaskSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_CBUFFER  (Persistent, CBUFFER(ReflMaskParams), gRmParams)
        DECL_TEXTURE  (Persistent, Tex2D(float),            gRmDepth)    // pLinearDepth: raw device depth
        DECL_RWBUFFER (Persistent, RWBuffer(uint),          gRmBins)     // REFLMASK_BINS stamps
        DECL_RWBUFFER (Persistent, RWBuffer(uint),          gRmPrefix)   // [0]=0, [b+1]=#water bins <= b, [N+1]=pad
        DECL_TEXTURE  (Persistent, Tex2D(float),            gRmLand)     // pSkyHeightMin level 0: the land alone
        DECL_TEXTURE  (Persistent, Tex2D(float),            gRmHigh)     // pSkyHeight: the highest surface
        DECL_TEXTURE  (Persistent, Tex2D(float),            gRmLow)      // pSkyHeightLow: MINUS the lowest static surface
        DECL_RWTEXTURE(Persistent, RWTex2D(float),          gRmRows)     // 8 x T: 16 tiles a texel, a bit each where the tile is 1
        DECL_TEXTURE  (Persistent, Tex2D(float),            gRmRowsIn)   // ...and read (step 2)
        DECL_BUFFER   (Persistent, Buffer(uint),            gRmNear)     // 8 words a near part: sphere (frame space), then its draw
        DECL_RWBUFFER (Persistent, RWBuffer(uint),          gRmNearArgs) // 5 words a part: the indirect args the mirror draws it with
    END_SRT_SET(Persistent)
END_SRT(ReflMaskSrtData)
