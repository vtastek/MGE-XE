#pragma once

// NIF FOG_MAP texture effects (NiTextureEffect, texture type 3, world-parallel projection).
//
// MW draws every shape in such an effect's scope a SECOND time: the effect's texture, at a UV
// generated from the shape's position through the effect's world projection, blended
// SRCALPHA/INVSRCALPHA over the first pass (logged from MW's own frame, fog save 2026-12-06:
// stage 0 SELECTARG1 texture for colour and alpha, TCI_CAMERASPACEPOSITION + a COUNT2 texture
// matrix, depth test and write on). The reactor's blue haze (xpc_imp_furn_reactor.nif) is one.
//
// The client ships one row pair per distinct effect visible this frame; each overlay draw rides
// the sorted alpha list (AlphaDrawWire::stageCount = kAlphaFogMapFlag | table index) and the
// host's alpha.frag reads its rows from ShadowMaskParams::fogMapRow.
//
// Shared BY LAYOUT across x86 (mgecore) and x64 (mgeHost64) — plain floats only.

#include <cstdint>

namespace IPC {
    constexpr std::uint32_t kFogMapMax = 4;

    // uv = dot(row.xyz, P) + row.w, with P the CAMERA-RELATIVE world position the draw wires use
    // (the client folds the build eye into .w), so the host applies it to the shader's WorldPos as is.
    struct FogMapWire {
        float uRow[4];
        float vRow[4];
    };
    static_assert(sizeof(FogMapWire) == 32, "FogMapWire is shared by layout across x86/x64");

    // AlphaDrawWire::stageCount marker: this alpha draw is a fog-map overlay; the low bits are its
    // index into the frame's fog-map table. Real stage counts are 0..3, so the bit cannot collide.
    constexpr std::uint32_t kAlphaFogMapFlag = 0x100u;
}
