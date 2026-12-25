#pragma once

// The caustic map's smaller versions, one level per set instance (causticmip.comp.fsl).
BEGIN_SRT(CausticMipSrtData)
    BEGIN_SRT_SET(Persistent)
        DECL_RWTEXTURE(Persistent, RWTex2DArray(float), gCausticMipSrc)   // level i
        DECL_RWTEXTURE(Persistent, RWTex2DArray(float), gCausticMipDst)   // level i + 1
    END_SRT_SET(Persistent)
END_SRT(CausticMipSrtData)
