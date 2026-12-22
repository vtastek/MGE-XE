#pragma once
// MW's local-map tile across the wire (RenderFrameParameters mapTile*): side in pixels, RGBA8, row 0 = north.
#include <cstdint>
namespace IPC {
    constexpr std::uint32_t kMapTileSide = 256;
}
