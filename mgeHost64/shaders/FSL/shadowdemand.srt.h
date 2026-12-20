// mgeHost64 — SHADOW DEMAND pass SRT (tasks/forge-shadow-demand.md).
//
// Another consumer of the shared ComputeRootSignature (fsl.py unions the compute SRTs). Reads the shadow mask's
// own params cbuffer (invViewProj, screen, budgetParams — same buffer, bound as-is), the near light cbuffer
// (pLightCbv, the forward gLights, bound as-is) and the resolved reverse-Z depth; writes per-light demand counts.
#pragma once

#include "shadowparams.h.fsl"

#define SD_MAX_LIGHTS 512   // MUST match MAX_POINT_LIGHTS (opaque.srt.h) / kMaxPointLights (forgerender.cpp)
#define SD_STEP       16    // one sample per SD_STEP x SD_STEP pixels — MUST match kDemandStep (forgerender.cpp)

// The PREFIX of opaque.srt.h's LightData (lightParams + lights[]): the same buffer, read only this far.
STRUCT(ShadowDemandLights)
{
    DATA(float4, lightParams, None);                 // x = count, y = light reach in radii
    DATA(float4, lights[SD_MAX_LIGHTS * 3], None);   // [i*3] pos.xyz radius | [i*3+1] rgb, packed id | [i*3+2] k0 k1 k2, slot
};

BEGIN_SRT(ShadowDemandSrtData)
    BEGIN_SRT_SET(PerBatch)
        DECL_CBUFFER(PerBatch, CBUFFER(ShadowMaskParams), gShadowMaskParams)
        DECL_CBUFFER(PerBatch, CBUFFER(ShadowDemandLights), gDemandLights)
        DECL_TEXTURE(PerBatch, Tex2D(float), gDemandDepth)
        // [0..SD_MAX_LIGHTS) = samples where light i is among the K+1 strongest; [SD_MAX_LIGHTS] = lit samples.
        DECL_RWBUFFER(PerBatch, RWBuffer(uint), gDemandOut)
    END_SRT_SET(PerBatch)
END_SRT(ShadowDemandSrtData)
