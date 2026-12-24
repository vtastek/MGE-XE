#include "mge_se_prelude.h"

#include "NIAVObject.h"
#include "NICamera.h"
#include "NIDX8TextureData.h"
#include "NIPixelData.h"
#include "NISourceTexture.h"

#include "datahandler_view.h"
#include "distantland.h"
#include "ipc/maptilewire.h"
#include "maptiles.h"
#include "mwbridge.h"
#include "mwstall.h"
#include "proxydx/d3d8texture.h"
#include "renderprocess.h"
#include "scenegraph.h"
#include "support/log.h"
#include "worldcontroller_view.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <set>
#include <utility>
#include <vector>

namespace MapTiles {

namespace {
    constexpr std::size_t OFF_cellMappingVisuals = 0x84;   // TES3::Cell::mappingVisuals
    constexpr std::size_t OFF_mapVisualsTexture  = 0x14;   // MappingVisuals::texture
    constexpr std::size_t OFF_mapCamera          = 0x22C + 0x10;   // WorldController::mapRenderTarget.cameraData.camera
}

bool tileOf(void* cell, Tile& out) {
    out = Tile{};
    if (!cell) { return false; }
    auto* mv = *reinterpret_cast<char**>(static_cast<char*>(cell) + OFF_cellMappingVisuals);
    if (!mv) { return false; }
    auto* tex = *reinterpret_cast<NI::SourceTexture**>(mv + OFF_mapVisualsTexture);
    if (!tex) { return false; }
    NI::PixelData* pd = tex->pixelData;
    if (!pd || !pd->pixels || pd->mipMapLevels == 0) { return false; }
    out.cell = cell;
    out.gx = MGE::DataHandlerView::cellExteriorGridX(cell);
    out.gy = MGE::DataHandlerView::cellExteriorGridY(cell);
    out.pixels = pd->pixels;
    out.w = pd->widths[0];
    out.h = pd->heights[0];
    out.bpp = pd->bytesPerPixel;
    out.texture = tex;
    return true;
}

int loaded(Tile out[9]) {
    void* dh = MGE::SceneGraph::getDataHandler();
    if (!dh || MGE::DataHandlerView::currentInteriorCell(dh)) { return 0; }
    int n = 0;
    for (std::size_t i = 0; i < MGE::DataHandlerView::EXT_CELL_DATA_COUNT; ++i) {
        void* ecd = MGE::DataHandlerView::exteriorCellData(dh, i);
        if (MGE::DataHandlerView::exteriorCellLoaded(ecd) && tileOf(MGE::DataHandlerView::exteriorCellRecord(ecd), out[n])) { ++n; }
    }
    return n;
}

bool upload(const Tile& t) {
    auto* tex = static_cast<NI::SourceTexture*>(t.texture);
    IDirect3DDevice9* dev = DistantLand::device;
    if (!dev || !tex || !tex->rendererData || t.bpp != 4) { return false; }   // not on the GPU yet: its first upload carries the pixels
    auto* srd = static_cast<NI::DX8SourceTextureData*>(static_cast<void*>(tex->rendererData));
    IDirect3DTexture9* dst = srd->d3dTexture ? static_cast<ProxyTexture*>(srd->d3dTexture)->realTexture : nullptr;
    D3DSURFACE_DESC d = {};
    if (!dst || FAILED(dst->GetLevelDesc(0, &d)) || d.Width != t.w || d.Height != t.h) { return false; }
    if ((d.Format != D3DFMT_A8R8G8B8 && d.Format != D3DFMT_X8R8G8B8) || dst->GetLevelCount() != 1) {
        LOG::logline("!! [maptile] texture format %u, %u levels: not handled", (unsigned)d.Format, (unsigned)dst->GetLevelCount());
        return false;
    }
    IDirect3DTexture9* src = nullptr;
    if (FAILED(dev->CreateTexture(d.Width, d.Height, 1, 0, d.Format, D3DPOOL_SYSTEMMEM, &src, nullptr)) || !src) { return false; }
    D3DLOCKED_RECT r = {};
    bool ok = SUCCEEDED(src->LockRect(0, &r, nullptr, 0));
    if (ok) {
        for (unsigned y = 0; y < t.h; ++y) {
            const std::uint8_t* s = t.pixels + (std::size_t)y * t.w * 4;
            auto* q = static_cast<std::uint8_t*>(r.pBits) + (std::size_t)y * r.Pitch;
            for (unsigned x = 0; x < t.w; ++x, s += 4, q += 4) { q[0] = s[2]; q[1] = s[1]; q[2] = s[0]; q[3] = 255; }
        }
        src->UnlockRect(0);
        ok = SUCCEEDED(dev->UpdateTexture(src, dst));
    }
    src->Release();
    if (ok) { proxyTexNoteWrite(dst); }   // the host-drawn UI reads it again
    return ok;
}

namespace {
    enum class Mode { Off, On, Compare };
    Mode mode() {
        static const Mode s_m = [] {
            char v[16] = {};
            GetEnvironmentVariableA("MGE_MAPTILES", v, sizeof v);
            return v[0] == '0' ? Mode::Off : std::strcmp(v, "compare") == 0 ? Mode::Compare : Mode::On;
        }();
        return s_m;
    }
    constexpr std::size_t kTileBytes = IPC::kMapTileSide * IPC::kMapTileSide * 4;

    struct Want { int gx, gy; std::vector<std::uint8_t> old; };
    std::vector<Want> s_skipped;                 // this crossing's undrawn tiles, with what the tile showed before
    std::deque<std::pair<int, int>> s_queue;     // tiles the host still has to draw
    std::set<std::pair<int, int>> s_fromHost;        // tiles that show the host's picture (never stale: distant land has every neighbour)
    std::uint32_t s_serial = 0;
    bool s_flying = false;                       // s_queue.front() is asked for

    bool find(int gx, int gy, Tile& out) {
        Tile t[9];
        const int n = loaded(t);
        for (int i = 0; i < n; ++i) {
            if (t[i].gx == gx && t[i].gy == gy) {
                out = t[i];
                return t[i].w == IPC::kMapTileSide && t[i].h == IPC::kMapTileSide && t[i].bpp == 4;
            }
        }
        return false;
    }
    void dump(const char* who, int gx, int gy, const std::uint8_t* p) {
        char f[96];
        std::snprintf(f, sizeof f, "F:\\maptiles\\%s_%d_%d.raw", who, gx, gy);
        if (FILE* o = std::fopen(f, "wb")) { std::fwrite(p, 1, kTileBytes, o); std::fclose(o); }
    }
    // Inside a crossing, the host draws all but one: MW paints the world map from the tile of the cell being entered. That cell came
    // in with an earlier crossing, so its picture is here; if not (faster than the host's queue), MW draws it.
    bool hostTakes(int gx, int gy, bool hasTile) {
        if (!MwLine::inCrossing() || !RenderProcess::mapTileReady()) { return false; }
        MWBridge* const mw = MWBridge::get();
        return !((int)std::floor(mw->PlayerPositionX() / 8192.0f) == gx && (int)std::floor(mw->PlayerPositionY() / 8192.0f) == gy
            && (!hasTile || std::find(s_queue.begin(), s_queue.end(), std::pair<int, int>{ gx, gy }) != s_queue.end()));
    }
}

bool willSkip(int gx, int gy) {
    void* dh = MGE::SceneGraph::getDataHandler();
    Tile t;
    return mode() == Mode::On && dh && !MGE::DataHandlerView::currentInteriorCell(dh) && hostTakes(gx, gy, find(gx, gy, t));
}

bool tileBound() {
    if (mode() == Mode::Off) { return false; }
    auto* wc = static_cast<char*>(MGE::WorldControllerView::worldController());
    auto* cam = wc ? *reinterpret_cast<NI::Camera**>(wc + OFF_mapCamera) : nullptr;
    void* dh = MGE::SceneGraph::getDataHandler();
    if (!cam || !dh || MGE::DataHandlerView::currentInteriorCell(dh)) { return false; }
    const auto& p = cam->worldTransform.translation;   // over the middle of the cell
    const int gx = (int)std::floor(p.x / 8192.0f), gy = (int)std::floor(p.y / 8192.0f);
    const bool away = MwLine::mapSceneAway();   // promised by willSkip: nothing there for MW to draw
    if (!away && (!MwLine::inCrossing() || !RenderProcess::mapTileReady())) {
        s_fromHost.erase({ gx, gy });   // MW draws this one
        return false;
    }
    Want w{ gx, gy, {} };
    Tile t;
    if (find(gx, gy, t)) { w.old.assign(t.pixels, t.pixels + kTileBytes); }
    if (!hostTakes(gx, gy, !w.old.empty())) {
        if (!away) {
            LOG::logline(">> [maptile] (%d, %d) entered before its picture: MW draws it", gx, gy);
            return false;
        }
        LOG::logline("!! [maptile] (%d, %d): the map has no scene for MW to draw", gx, gy);
    }
    s_skipped.push_back(std::move(w));
    return mode() == Mode::On;
}

void fillCopy(IDirect3DSurface9* dst) {
    D3DSURFACE_DESC d = {};
    D3DLOCKED_RECT r = {};
    if (s_skipped.empty() || !dst || FAILED(dst->GetDesc(&d)) || d.Width != IPC::kMapTileSide || d.Height != IPC::kMapTileSide
        || (d.Format != D3DFMT_X8R8G8B8 && d.Format != D3DFMT_A8R8G8B8) || FAILED(dst->LockRect(&r, nullptr, 0))) { return; }
    const std::vector<std::uint8_t>& old = s_skipped.back().old;
    for (unsigned y = 0; y < d.Height; ++y) {
        auto* q = static_cast<std::uint8_t*>(r.pBits) + (std::size_t)y * r.Pitch;
        if (old.empty()) { std::memset(q, 0, d.Width * 4); continue; }
        const std::uint8_t* p = old.data() + (std::size_t)y * d.Width * 4;
        for (unsigned x = 0; x < d.Width; ++x, p += 4, q += 4) { q[0] = p[2]; q[1] = p[1]; q[2] = p[0]; q[3] = 255; }
    }
    dst->UnlockRect();
}

void afterLoader() {
    for (const Want& w : s_skipped) {
        const std::pair<int, int> c{ w.gx, w.gy };
        if (!w.old.empty() && s_fromHost.count(c)) { continue; }   // drawn again only for its new neighbours: it had them
        if (std::find(s_queue.begin(), s_queue.end(), c) == s_queue.end()) { s_queue.push_back(c); }
    }
    s_skipped.clear();
}

void frame() {
    if (s_queue.empty()) { return; }
    void* dh = MGE::SceneGraph::getDataHandler();
    if (!dh || MGE::DataHandlerView::currentInteriorCell(dh)) { return; }   // indoors: the rest waits for the way out
    const auto c = s_queue.front();
    if (s_flying) {
        const std::uint8_t* px = RenderProcess::mapTileDone(s_serial);
        if (!px) { return; }
        Tile t;
        const bool have = find(c.first, c.second, t);
        if (mode() == Mode::Compare) {
            dump("host", c.first, c.second, px);
            if (have) { dump("mw", c.first, c.second, t.pixels); }
        } else if (have) {
            std::memcpy(t.pixels, px, kTileBytes);
            const bool up = upload(t);
            s_fromHost.insert(c);
            LOG::logline(">> [maptile] (%d, %d) from the host%s, %u waiting", c.first, c.second, up ? "" : " (NOT uploaded)", (unsigned)s_queue.size() - 1);
        } else {
            LOG::logline("!! [maptile] (%d, %d) left the grid before its picture came", c.first, c.second);
        }
        s_queue.pop_front();
        s_flying = false;
        if (s_queue.empty()) { return; }
    }
    s_flying = true;
    RenderProcess::requestMapTile(++s_serial, s_queue.front().first, s_queue.front().second);
}

}
