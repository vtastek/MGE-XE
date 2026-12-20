// mgeHost64 — P1 point-light shadows: screen-space shadow-mask compute SRT.
//
// Third consumer of the shared ComputeRootSignature (fsl.py unions it with linearizedepth/
// gtao/aoblur/cull/hiz — see [[project_forge_fsl_shader_compile]]). One dispatch per frame:
// reconstruct the camera-relative world position from the resolved prepass depth
// (gShadowLinDepth = pLinearDepth, raw reverse-Z device depth, single-sample so NO MSAA
// variants needed), run the analytic cube-face atlas test per ACTIVE shadow slot, and pack
// 4-bit visibilities into the R32G32B32A32_UINT mask (uint4 lanes of 8 slots each:
// x = 0-7, y = 8-15, z = 16-23, w = 24-31; 15 = fully lit).
//
// PerBatch frequency (proven multi-user root slot: LinDepthSrtData + CullSrtData both ride
// PerBatch with different layouts). Everything the pass needs lives in gShadowMaskParams —
// the forward gLights cbuffer is NOT read here; the host mirrors the slotted lights' pos/
// radius into slotPosRad so the two stay decoupled.
#pragma once

// ShadowMaskParams (per-slot atlas tile / pos / bias / flicker) is shared with the first-person
// direct-atlas path in opaque.frag — see shadowparams.h.fsl for the full field docs.
#include "shadowparams.h.fsl"

BEGIN_SRT(ShadowMaskSrtData)
    BEGIN_SRT_SET(PerBatch)
        DECL_CBUFFER(PerBatch, CBUFFER(ShadowMaskParams), gShadowMaskParams)
        DECL_TEXTURE(PerBatch, Tex2D(float), gShadowLinDepth)
        DECL_TEXTURE(PerBatch, Tex2D(float), gShadowAtlas)
        DECL_RWTEXTURE(PerBatch, WTex2D(uint4), gShadowMaskOut)
        // SHADOW ORIGIN GAP (SHADOW_ORIGIN variant only): per slot (direction to the nearest static caster, its distance u). Appended last.
        DECL_RWBUFFER(PerBatch, RWBuffer(float4), gShadowOriginOut)
        // THE CASTER MAP (flickParallax 1; shadowmask.comp.fsl SHADOW_CMAP_*): the static atlas at 1/8 per side, each texel the NEAREST
        // caster (largest reverse-Z) of its 8x8 block (Map0), then dilated over +-2 blocks inside its face (Map1). Rebuilt for a slot the
        // frame its static tile bakes; the mask reads Map1 for the flicker wobble's parallax. Kept UAV (read with LoadRWTex2D). Appended last.
        DECL_RWTEXTURE(PerBatch, RWTex2D(float), gShadowCasterMap0)
        DECL_RWTEXTURE(PerBatch, RWTex2D(float), gShadowCasterMap1)
        // THE SMOOTH NORMAL (pSceneNormal1x, R10G10B10A2: the Z-prepass's interpolated vertex normal, a = 0 where none),
        // read only when gShadowMaskParams.sunPcf1.w is set (resolved THIS frame); else pLinearDepth stands in. Appended last.
        DECL_TEXTURE(PerBatch, Tex2D(float4), gShadowNormal)
        // THE BOUND MAP (maskCull.x; shadowmask.comp.fsl SHADOW_BOUND_DOWN): per 8x8 block of each slot's STATIC tile, (min, max) stored
        // reverse-Z, rebuilt for a slot whenever its static tile re-bakes. Kept UAV (read with LoadRWTex2D). Appended last.
        DECL_RWTEXTURE(PerBatch, RWTex2D(float2), gShadowBoundMap)
        // The fixture gobo array (gobo.h.fsl; OCCLUSION, 0 = open) for a fading slot's start point (slotGobo). Bound by
        // the host once the gobo bake exists; read only for a lane with a gobo entry, which the host writes only then.
        DECL_TEXTURE(PerBatch, Tex2DArray(float), gShadowGoboArray)
        // LANES 32-63 (12-20): the second mask, same format and layout as gShadowMaskOut (uint4 = 32 x 4-bit), lanes 32-63.
        // Written only on a frame with a lane >= 32 (laneReq[1].z); the forward readers pick it by lane >> 5. Appended last.
        DECL_RWTEXTURE(PerBatch, WTex2D(uint4), gShadowMaskOut2)
    END_SRT_SET(PerBatch)
END_SRT(ShadowMaskSrtData)
