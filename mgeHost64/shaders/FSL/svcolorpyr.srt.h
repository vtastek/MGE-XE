// mgeHost64 — SPECVIS's CONE: the mip pyramid of LAST frame's colour snapshot (pSpecVisColor), the
// image the mirror rays' hits are read from (tasks/forge-specvis.md, specVisCone).
//
// A rough lobe reflects a BLURRED scene: its cone, ~2.56 r^2 rad across, is 2.56 r^2 t wide where the
// ray lands t away. So the frags read the hit's colour from this pyramid at the cone's width there
// (specvis.h.fsl specVisHitCone) — the blur is of the reflected scene, at the hit, and never mixes the
// RECEIVERS (a blur over the receivers' own hit image did: a thin pipe took the bright wall's
// reflection from the pixels under it, 2026-10-27).
//
// pSpecVisColorPyr is RGBA16F regardless of sceneColorFormat (reflectmip.srt.h's reason: typed UAV
// loads of the source mip, and the HDR flip). The snapshot itself cannot carry mips — it is a
// CopyResource target, and CopyResource needs identical mip counts.
//
// One Persistent set, instance 0 = the copy (snapshot -> mip 0), instance m = mip m - 1 -> m.
// Resource names are unique across the merged compute SRTs; one SRT per header.
#pragma once

BEGIN_SRT(SvColorPyrSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_TEXTURE  (Persistent, Tex2D(float4),  gSvPyrSnap)   // pSpecVisColor (the copy only)
        DECL_RWTEXTURE(Persistent, RTex2D(float4), gSvPyrSrc)    // pyramid mip m - 1 (the reduce only)
        DECL_RWTEXTURE(Persistent, WTex2D(float4), gSvPyrDst)    // pyramid mip m
    END_SRT_SET(Persistent)
END_SRT(SvColorPyrSrtData)
