#include "vistaplaces.h"
#include "terrain.h"
#include "ipc/loadscreenlink.h"
#include "support/log.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace VistaPlaces {
    static std::vector<Place> s_places;
    static std::vector<std::uint8_t> s_rise;
    static std::atomic<bool> s_ready{ false };

    struct Vec { float x, y, z; };
    struct Solid { float x, y, top, r; };                 // a placed model's bound sphere, seen from the side
    struct Subject { Vec c; float spread, weight; int kind; std::vector<Vec> points; };

    static float ground(float x, float y) {               // land height; no land = deep sea floor
        const float s = Terrain::kCellSize, q = Terrain::kVertSpacing;
        const int cx = (int)std::floor(x / s), cy = (int)std::floor(y / s);
        const Terrain::LandCell* c = Terrain::cellAt(cx, cy);
        if (!c) { return (float)Terrain::kSeabedDeep; }
        const int ix = std::clamp((int)((x - cx * s) / q + 0.5f), 0, 64), iy = std::clamp((int)((y - cy * s) / q + 0.5f), 0, 64);
        return c->height[iy * Terrain::kCellVerts + ix] * Terrain::kHeightScale;
    }
    static float surface(float x, float y) { return std::max(0.0f, ground(x, y)); }

    static std::uint64_t key(int x, int y) { return (std::uint64_t)(std::uint32_t)x << 32 | (std::uint32_t)y; }
    static constexpr float kBin = 4096.0f;
    static int bin(float v) { return (int)std::floor(v / kBin); }

    struct World {
        std::unordered_map<std::uint64_t, std::vector<Solid>> solids;
        std::unordered_map<std::uint64_t, std::vector<Vec>> homes;     // doors, twice, and lamps
    };

    static std::vector<char> readFile(const char* name) {
        std::vector<char> out;                              // (no file streams: they clash with the NGX library's runtime)
        FILE* f = nullptr;
        if (fopen_s(&f, name, "rb") != 0 || !f) { return out; }
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::rewind(f);
        out.resize(n > 0 ? (std::size_t)n : 0);
        out.resize(std::fread(out.data(), 1, out.size(), f));
        std::fclose(f);
        return out;
    }

    // Each model's bound radius and centre height (static_meshes, some hundred MB: mapped, so only its headers are read).
    struct Box { float lo[3] = { 1e9f, 1e9f, 1e9f }, hi[3] = { -1e9f, -1e9f, -1e9f }; };

    // How high things reach, for the fly-by to keep off them.
    static void raise(float x0, float y0, float x1, float y1, float top) {
        constexpr float tile = 2048.0f;
        constexpr int span = LoadScreenLink::kRiseSpan, half = span / 2;
        const int a = std::max(0, (int)std::floor(x0 / tile) + half), b = std::min(span - 1, (int)std::floor(x1 / tile) + half);
        const int c = std::max(0, (int)std::floor(y0 / tile) + half), d = std::min(span - 1, (int)std::floor(y1 / tile) + half);
        const std::uint8_t h = (std::uint8_t)std::clamp(std::ceil(top / 128.0f), 0.0f, 255.0f);
        for (int y = c; y <= d; ++y) for (int x = a; x <= b; ++x) { std::uint8_t& t = s_rise[(std::size_t)y * span + x]; t = std::max(t, h); }
    }
    static void raiseLand() {
        for (std::uint32_t i = 0; i < Terrain::defaultSlot() && i < Terrain::cellCount(); ++i) {
            const Terrain::LandCell& c = Terrain::cells()[i];
            for (int q = 0; q < 16; ++q) {
                float top = 0.0f;
                for (int y = 0; y <= 16; ++y) for (int x = 0; x <= 16; ++x) {
                    top = std::max(top, c.height[(q / 4 * 16 + y) * Terrain::kCellVerts + q % 4 * 16 + x] * Terrain::kHeightScale);
                }
                const float x = c.cellX * 8192.0f + (q % 4 + 0.5f) * 2048.0f, y = c.cellY * 8192.0f + (q / 4 + 0.5f) * 2048.0f;
                raise(x, y, x, y, top);
            }
        }
    }
    // A placed model's box, turned as forgerender.cpp turns it: RotZ(-roll) * RotY(-pitch) * RotX(-yaw), row vectors.
    static void raiseModel(const Box& b, const float p[3], const float turn[3], float scale) {
        if (b.lo[0] > b.hi[0]) { return; }
        const float cz = std::cos(turn[2]), sz = -std::sin(turn[2]), cy = std::cos(turn[1]), sy = -std::sin(turn[1]), cx = std::cos(turn[0]), sx = -std::sin(turn[0]);
        float lo[2] = { 1e9f, 1e9f }, hi[3] = { -1e9f, -1e9f, -1e9f };
        for (int k = 0; k < 8; ++k) {
            const float x = scale * (k & 1 ? b.hi : b.lo)[0], y = scale * (k & 2 ? b.hi : b.lo)[1], z = scale * (k & 4 ? b.hi : b.lo)[2];
            const float x1 = x * cz - y * sz, y1 = x * sz + y * cz, x2 = x1 * cy + z * sy, z2 = z * cy - x1 * sy;
            const float o[3] = { p[0] + x2, p[1] + y1 * cx - z2 * sx, p[2] + y1 * sx + z2 * cx };
            for (int i = 0; i < 3; ++i) { hi[i] = std::max(hi[i], o[i]); if (i < 2) { lo[i] = std::min(lo[i], o[i]); } }
        }
        raise(lo[0], lo[1], hi[0], hi[1], hi[2]);
    }

    static bool modelBounds(std::vector<float>& radius, std::vector<float>& centreZ, std::vector<unsigned char>& type, std::vector<Box>& boxes, std::uint32_t n) {
        HANDLE f = CreateFileA("Data Files\\distantland\\statics\\static_meshes", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (f == INVALID_HANDLE_VALUE) { return false; }
        LARGE_INTEGER size = {};
        GetFileSizeEx(f, &size);
        HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        const char* const p = m ? (const char*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
        std::uint64_t at = 0;
        const std::uint64_t end = (std::uint64_t)size.QuadPart;
        bool ok = p != nullptr;
        for (std::uint32_t i = 0; ok && i < n; ++i) {
            if (at + 21 > end) { ok = false; break; }
            std::uint32_t subsets;
            float b[4];
            std::memcpy(&subsets, p + at, 4); std::memcpy(b, p + at + 4, 16);
            radius.push_back(b[0]); centreZ.push_back(b[3]); type.push_back((unsigned char)p[at + 20]);
            at += 21;
            boxes.emplace_back();
            for (std::uint32_t k = 0; ok && k < subsets; ++k) {
                std::int32_t v, t;
                std::uint16_t name;
                if (at + 48 > end) { ok = false; break; }
                float own[6];                       // (its sphere, then its box)
                std::memcpy(own, p + at + 16, 24);
                for (int c = 0; c < 3; ++c) { boxes.back().lo[c] = std::min(boxes.back().lo[c], own[c]); boxes.back().hi[c] = std::max(boxes.back().hi[c], own[3 + c]); }
                std::memcpy(&v, p + at + 40, 4); std::memcpy(&t, p + at + 44, 4);
                at += 48 + (std::uint64_t)v * 20 + (std::uint64_t)t * 6 + 2;
                if (v < 0 || t < 0 || at + 2 > end) { ok = false; break; }
                std::memcpy(&name, p + at, 2);
                at += 2 + name;
            }
        }
        if (p) { UnmapViewOfFile(p); }
        if (m) { CloseHandle(m); }
        CloseHandle(f);
        return ok;
    }

    static bool readWorld(World& w) {
        const std::vector<char> usage = readFile("Data Files\\distantland\\statics\\usage.data");
        if (usage.size() < 12) { return false; }
        std::uint32_t models, groups, placed;
        std::memcpy(&models, &usage[0], 4); std::memcpy(&groups, &usage[4], 4);
        const std::uint64_t at = 8 + (std::uint64_t)groups * 130;
        if (at + 4 > usage.size()) { return false; }
        std::memcpy(&placed, &usage[at], 4);
        if (at + 4 + (std::uint64_t)placed * 34 > usage.size()) { return false; }
        std::vector<float> radius, centreZ;
        std::vector<unsigned char> type;
        std::vector<Box> boxes;
        if (!modelBounds(radius, centreZ, type, boxes, models)) { return false; }
        std::vector<char> door(models, 0);
        const std::vector<char> names = readFile("Data Files\\distantland\\statics\\nifmap.txt");   // one model a line
        std::size_t from = 0;
        for (std::uint32_t i = 0; i < models && from < names.size(); ++i) {
            const std::size_t to = (std::size_t)(std::find(names.begin() + from, names.end(), '\n') - names.begin());
            std::string line(names.begin() + from, names.begin() + to);
            from = to + 1;
            for (char& c : line) { if (c >= 'A' && c <= 'Z') { c += 32; } }
            door[i] = line.find("door") != std::string::npos;
        }
        const char* r = &usage[at + 4];
        for (std::uint32_t i = 0; i < placed; ++i, r += 34) {
            std::uint32_t id;
            float p[3], scale;
            std::memcpy(&id, r, 4); std::memcpy(p, r + 6, 12); std::memcpy(&scale, r + 30, 4);
            if (id >= models || type[id] == 4) { continue; }           // 4 = grass
            const std::uint64_t k = key(bin(p[0]), bin(p[1]));
            if (door[id]) { w.homes[k].insert(w.homes[k].end(), 2, Vec{ p[0], p[1], p[2] }); }
            const float rad = radius[id] * scale;
            float turn[3];
            std::memcpy(turn, r + 18, 12);
            raiseModel(boxes[id], p, turn, scale);
            if (rad > 100.0f) { w.solids[k].push_back({ p[0], p[1], p[2] + centreZ[id] * scale + 0.7f * rad, rad }); }
        }
        const std::vector<char> lamps = readFile("Data Files\\distantland\\lights.data");
        for (std::size_t o = 8; o + 32 <= lamps.size(); o += 32) {
            Vec v;
            std::memcpy(&v, &lamps[o], 12);
            w.homes[key(bin(v.x), bin(v.y))].push_back(v);
        }
        return true;
    }

    static std::vector<Subject> towns(const World& w) {
        struct Spot { int x, y, n; };
        std::vector<Spot> spots;
        for (const auto& h : w.homes) {
            Spot s{ (int)(h.first >> 32), (int)(std::uint32_t)h.first, 0 };
            for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
                const auto it = w.homes.find(key(s.x + i, s.y + j));
                if (it != w.homes.end()) { s.n += (int)it->second.size(); }
            }
            if (s.n >= 14) { spots.push_back(s); }
        }
        std::sort(spots.begin(), spots.end(), [](const Spot& a, const Spot& b) { return a.n != b.n ? a.n > b.n : a.x != b.x ? a.x < b.x : a.y < b.y; });
        std::vector<Spot> taken;
        std::vector<Subject> out;
        for (const Spot& s : spots) {
            if (out.size() >= 90) { break; }
            if (std::any_of(taken.begin(), taken.end(), [&](const Spot& t) { return std::abs(t.x - s.x) < 5 && std::abs(t.y - s.y) < 5; })) { continue; }
            taken.push_back(s);
            Subject u = {};
            std::vector<Vec> all;
            for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
                const auto it = w.homes.find(key(s.x + i, s.y + j));
                if (it != w.homes.end()) { all.insert(all.end(), it->second.begin(), it->second.end()); }
            }
            for (const Vec& v : all) { u.c.x += v.x; u.c.y += v.y; u.c.z += v.z; }
            const float n = (float)all.size();
            u.c.x /= n; u.c.y /= n; u.c.z = u.c.z / n + 250.0f;
            for (const Vec& v : all) { u.spread += std::hypot(v.x - u.c.x, v.y - u.c.y); }
            u.spread = std::max(1200.0f, u.spread / n);
            u.weight = std::min(1.0f, std::log2(n / 10.0f) / 3.5f);
            for (std::size_t i = 0; i < all.size(); i += std::max<std::size_t>(1, all.size() / 30)) { u.points.push_back({ all[i].x, all[i].y, all[i].z + 250.0f }); }
            out.push_back(std::move(u));
        }
        return out;
    }

    static std::vector<Subject> mountains() {
        std::vector<Subject> out;
        const std::uint32_t n = Terrain::defaultSlot();
        for (std::uint32_t i = 0; i < n && i < Terrain::cellCount(); ++i) {
            const Terrain::LandCell& c = Terrain::cells()[i];
            float sum = 0.0f;
            bool best = true;
            int around = 0;
            for (int y = -5; best && y <= 5; ++y) for (int x = -5; best && x <= 5; ++x) {
                const Terrain::LandCell* o = Terrain::cellAt(c.cellX + x, c.cellY + y);
                if (!o) { continue; }
                best = o->maxHeight < c.maxHeight || (o->maxHeight == c.maxHeight && (x > 0 || (x == 0 && y >= 0)));
                sum += std::max<int>(0, o->minHeight); ++around;
            }
            const float top = c.maxHeight * Terrain::kHeightScale, rise = top - (around ? sum / around * Terrain::kHeightScale : 0.0f);
            if (!best || rise < 5000.0f) { continue; }
            int v = 0;
            while (c.height[v] != c.maxHeight) { ++v; }
            Subject u = {};
            u.kind = 1;
            u.c = { c.cellX * Terrain::kCellSize + (v % 65) * Terrain::kVertSpacing, c.cellY * Terrain::kCellSize + (v / 65) * Terrain::kVertSpacing, top - 0.35f * rise };
            u.spread = 1.1f * rise;
            u.weight = std::min(1.0f, rise / 14000.0f);
            for (int k = 0; k < 16; ++k) {
                const float a = k * 0.3927f, d = 0.35f * rise;
                const float x = u.c.x + d * std::cos(a), y = u.c.y + d * std::sin(a);
                u.points.push_back({ x, y, surface(x, y) + 200.0f });
            }
            out.push_back(std::move(u));
        }
        return out;
    }

    // What stands around a subject: the ground, and on it the models, as one height per 256 units.
    struct Tops {
        static constexpr int N = 256;
        static constexpr float kStep = 256.0f;
        float x0, y0;
        std::vector<float> h;
        Tops(const World& w, float cx, float cy) : x0(cx - 0.5f * N * kStep), y0(cy - 0.5f * N * kStep), h((std::size_t)N * N) {
            for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) { h[(std::size_t)j * N + i] = surface(x0 + i * kStep, y0 + j * kStep); }
            for (int by = bin(y0); by <= bin(y0 + N * kStep); ++by) for (int bx = bin(x0); bx <= bin(x0 + N * kStep); ++bx) {
                const auto it = w.solids.find(key(bx, by));
                if (it == w.solids.end()) { continue; }
                for (const Solid& s : it->second) {
                    const float r = 0.7f * s.r;
                    const int i0 = std::max(0, (int)std::ceil((s.x - r - x0) / kStep)), i1 = std::min(N - 1, (int)((s.x + r - x0) / kStep));
                    const int j0 = std::max(0, (int)std::ceil((s.y - r - y0) / kStep)), j1 = std::min(N - 1, (int)((s.y + r - y0) / kStep));
                    for (int j = j0; j <= j1; ++j) for (int i = i0; i <= i1; ++i) { float& t = h[(std::size_t)j * N + i]; t = std::max(t, s.top); }
                }
            }
        }
        float at(float x, float y) const {
            const int i = (int)((x - x0) / kStep + 0.5f), j = (int)((y - y0) / kStep + 0.5f);
            return i < 0 || j < 0 || i >= N || j >= N ? surface(x, y) : h[(std::size_t)j * N + i];
        }
    };

    static bool sees(const Tops& t, const Vec& e, const Vec& p, float shortOf) {
        const float d = std::hypot(p.x - e.x, p.y - e.y);
        for (float s = 400.0f; s < d - shortOf; s += 256.0f) {
            const float f = s / d;
            if (t.at(e.x + (p.x - e.x) * f, e.y + (p.y - e.y) * f) > e.z + (p.z - e.z) * f) { return false; }
        }
        return true;
    }

    // Dry land that ends in a straight wall, its next cell never made: anywhere across the picture (47 degrees to either side).
    static bool cutEdge(const Vec& e, float dir, float reach) {
        for (int k = -9; k <= 9; ++k) {
            const float c = std::cos(dir + k * 0.095f), q = std::sin(dir + k * 0.095f);
            bool dry = false, gone = false;
            for (float s = 400.0f; s < reach; s += 512.0f) {
                const float x = e.x + c * s, y = e.y + q * s;
                const bool land = ground(x, y) > 0.0f, none = !Terrain::cellAt((int)std::floor(x / Terrain::kCellSize), (int)std::floor(y / Terrain::kCellSize));
                if ((dry && none) || (gone && land)) { return true; }
                dry = land; gone = none;
            }
        }
        return false;
    }

    static bool bestCamera(const World& w, const Subject& u, Place& best, const Place* other = nullptr) {   // other: from quite another side than this one
        const Tops t(w, u.c.x, u.c.y);
        const bool town = u.kind == 0;
        const float base = town ? 3.2f * u.spread + 2500.0f : 2.6f * u.spread + 6000.0f;
        best.score = -1.0f;
        for (int az = 0; az < 24; ++az) for (int dk = 0; dk < 3; ++dk) for (int hk = 0; hk < 4; ++hk) {
            const float a = az * 0.261799f, dist = base * (0.8f + 0.35f * dk), ca = std::cos(a), sa = std::sin(a);
            if (other) {
                const float ox = other->eye[0] - u.c.x, oy = other->eye[1] - u.c.y;
                if (ox * ca + oy * sa > 0.0f) { continue; }                 // at least a quarter turn away
            }
            Vec e = { u.c.x + ca * dist, u.c.y + sa * dist, 0.0f };
            if (std::max(std::abs(e.x - u.c.x), std::abs(e.y - u.c.y)) > 31000.0f && town) { continue; }
            static const float kUp[2][4] = { { 450.0f, 900.0f, 1600.0f, 2600.0f }, { 700.0f, 1500.0f, 2800.0f, 4500.0f } };
            e.z = t.at(e.x, e.y) + kUp[u.kind][hk];
            const float pitch = (e.z - u.c.z) / dist;                       // looking down on it
            if (pitch > 0.45f || pitch < -0.45f) { continue; }
            // Nothing close in front or beside: distant models are coarse there.
            bool clear = true;
            for (int k = -4; clear && k <= 4; ++k) {
                const float r = a + 3.14159265f + k * 0.16f;
                for (float s = 0.0f; clear && s < 3000.0f; s += 256.0f) { clear = t.at(e.x + std::cos(r) * s, e.y + std::sin(r) * s) < e.z - (300.0f - 0.03f * s); }
            }
            // The camera drifts sideways to its right (Vista::at).
            for (float s = 0.0f; clear && s < 1700.0f; s += 256.0f) { clear = t.at(e.x - sa * s, e.y + ca * s) < e.z - 250.0f; }
            if (!clear) { continue; }
            int seen = 0;
            for (const Vec& p : u.points) { seen += sees(t, e, p, town ? 500.0f : 2500.0f); }
            const float share = (float)seen / (float)u.points.size();
            if (share < 0.35f) { continue; }
            // The line of the land against the sky, and how much water lies in view.
            float lo = 9.0f, hi = -9.0f;
            int wet = 0, looked = 0;
            for (int k = -4; k <= 4; ++k) {
                const float r = a + 3.14159265f + k * 0.12f, cr = std::cos(r), sr = std::sin(r);
                float line = -9.0f;
                for (float s = 1500.0f; s < 70000.0f; s *= 1.05f) {
                    const float x = e.x + cr * s, y = e.y + sr * s, g = ground(x, y);
                    const float slope = (std::max(0.0f, g) - e.z) / s;
                    if (slope > line) { line = slope; if (s < 3.0f * dist) { ++looked; wet += g < 0.0f; } }
                }
                lo = std::min(lo, line); hi = std::max(hi, line);
            }
            if (hi > 0.42f || cutEdge(e, a + 3.14159265f, 4.0f * dist)) { continue; }                                      // no sky left
            const float water = looked ? (float)wet / (float)looked : 0.0f;
            const float score = u.weight + 1.4f * share + 0.7f * std::min(1.0f, (hi - lo) / 0.12f)
                              + 0.8f * std::min(1.0f, std::min(water, 1.0f - water) / 0.3f)
                              - 1.8f * std::abs(pitch - (town ? 0.12f : 0.0f)) - 0.15f * dk - (hi > 0.25f ? 0.5f : 0.0f);
            if (score <= best.score) { continue; }
            best.score = score;
            const float slope = std::clamp(-0.55f * pitch, -0.2f, 0.12f);   // the subject below the middle, sky above
            best.eye[0] = e.x; best.eye[1] = e.y; best.eye[2] = e.z;
            best.at[0] = u.c.x; best.at[1] = u.c.y; best.at[2] = e.z + slope * dist;
        }
        best.kind = u.kind;
        best.cell[0] = (int)std::floor(u.c.x / Terrain::kCellSize);
        best.cell[1] = (int)std::floor(u.c.y / Terrain::kCellSize);
        return best.score > 0.0f;
    }

    // FROM ABOVE: steep down on it, a little sky-side slant so near and far still part. No horizon, so what counts is the drawing on
    // the ground: water and land in good shares and a long shore between them, high and low.
    static bool aboveCamera(const Vec& c, float reach, float height, float weight, Place& p) {   // reach = half of what the picture shows
        constexpr int N = 24;
        int wet = 0, none = 0, shore = 0, cut = 0;
        float sum = 0.0f, sq = 0.0f;
        bool row[N] = {}, last = false;
        for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
            const float x = c.x + ((i + 0.5f) / N * 2.0f - 1.0f) * reach, y = c.y + ((j + 0.5f) / N * 2.0f - 1.0f) * reach, g = ground(x, y);
            const int cx = (int)std::floor(x / Terrain::kCellSize), cy = (int)std::floor(y / Terrain::kCellSize);
            if (!Terrain::cellAt(cx, cy)) { ++none; }
            else if (g > -400.0f) {                                         // dry land that ends in a straight line: the next cell was never made
                const float s = Terrain::kCellSize, d = 0.07f * reach + 0.25f * s;
                for (int k = 0; k < 4; ++k) { cut += !Terrain::cellAt((int)std::floor((x + (k == 0 ? d : k == 1 ? -d : 0.0f)) / s), (int)std::floor((y + (k == 2 ? d : k == 3 ? -d : 0.0f)) / s)); }
            }
            const bool sea = g < 0.0f;
            shore += (i && sea != last) + (j && sea != row[i]);
            wet += sea; last = row[i] = sea;
            const float h = std::max(0.0f, g);
            sum += h; sq += h * h;
        }
        const float n = N * N, water = wet / n, rough = std::sqrt(std::max(0.0f, sq / n - sum * sum / (n * n)));
        if (water > 0.85f || none > 0.6f * n || cut > 3) { return false; }
        p.score = weight + 1.0f * std::min(1.0f, std::min(water, 1.0f - water) / 0.3f) + 0.8f * std::min(1.0f, shore / (0.22f * n)) + 0.6f * std::min(1.0f, rough / (0.05f * reach));
        // From the lower side: the high ground stands at the back.
        float gx = 0.0f, gy = 0.0f;
        for (int k = 0; k < 16; ++k) { const float a = k * 0.3927f, h = surface(c.x + 0.7f * reach * std::cos(a), c.y + 0.7f * reach * std::sin(a)); gx += h * std::cos(a); gy += h * std::sin(a); }
        const float l = std::hypot(gx, gy), back = height * 0.62f;               // 58 degrees down
        if (l > 1.0f) { gx /= l; gy /= l; } else { gx = 0.0f; gy = 1.0f; }
        p.eye[0] = c.x - gx * back; p.eye[1] = c.y - gy * back; p.eye[2] = c.z + height;
        p.at[0] = c.x; p.at[1] = c.y; p.at[2] = c.z;
        p.kind = 2;
        p.cell[0] = (int)std::floor(c.x / Terrain::kCellSize); p.cell[1] = (int)std::floor(c.y / Terrain::kCellSize);
        return true;
    }
    static std::vector<Place> fromAbove(const std::vector<Subject>& subjects) {
        std::vector<Place> town, land, out;
        for (const Subject& u : subjects) {
            Place p;
            const float height = std::clamp(3.4f * u.spread + 5000.0f, 10000.0f, 20000.0f);
            if (u.kind == 0 && u.weight > 0.4f && aboveCamera({ u.c.x, u.c.y, std::max(0.0f, u.c.z - 250.0f) }, 0.7f * height, height, 1.5f * u.weight, p)) { town.push_back(p); }
        }
        const std::uint32_t n = Terrain::defaultSlot();
        for (std::uint32_t i = 0; i < n && i < Terrain::cellCount(); ++i) {   // coasts and islands from high up
            const Terrain::LandCell& c = Terrain::cells()[i];
            if (c.cellX % 3 || c.cellY % 3) { continue; }
            const float x = (c.cellX + 0.5f) * Terrain::kCellSize, y = (c.cellY + 0.5f) * Terrain::kCellSize;
            Place p;
            if (aboveCamera({ x, y, surface(x, y) }, 38000.0f, 52000.0f, 0.0f, p)) { land.push_back(p); }
        }
        for (auto* from : { &town, &land }) {   // the best ones, well apart
            const std::size_t most = from == &town ? 6 : 4, first = out.size();
            const int apart = from == &town ? 4 : 11;
            std::sort(from->begin(), from->end(), [](const Place& a, const Place& b) { return a.score > b.score; });
            for (const Place& p : *from) {
                if (out.size() - first >= most) { break; }
                if (std::none_of(out.begin() + first, out.end(), [&](const Place& o) { return std::abs(o.cell[0] - p.cell[0]) < apart && std::abs(o.cell[1] - p.cell[1]) < apart; })) { out.push_back(p); }
            }
        }
        return out;
    }

    static void find() {
        const ULONGLONG t0 = GetTickCount64();
        if (!Terrain::waitLoaded(600000) || !Terrain::cellCount()) { s_ready = true; return; }
        const ULONGLONG t1 = GetTickCount64();
        World w;
        s_rise.assign((std::size_t)LoadScreenLink::kRiseSpan * LoadScreenLink::kRiseSpan, 0);
        raiseLand();
        if (!readWorld(w)) { LOG::logline("!! [vista] no places: the distant land files cannot be read"); s_ready = true; return; }
        std::vector<Subject> subjects = towns(w);
        const std::size_t nTowns = subjects.size();
        for (Subject& m : mountains()) { subjects.push_back(std::move(m)); }
        std::vector<Place> all;
        for (const Subject& u : subjects) { Place p; if (bestCamera(w, u, p)) { all.push_back(p); } }
        std::sort(all.begin(), all.end(), [](const Place& a, const Place& b) { return a.score > b.score; });
        std::vector<Place> both;                                            // and the other side of it, where that is worth a picture too
        for (const Place& p : all) {
            both.push_back(p);
            for (const Subject& u : subjects) {
                Place q;
                if (u.kind == p.kind && (int)std::floor(u.c.x / Terrain::kCellSize) == p.cell[0] && (int)std::floor(u.c.y / Terrain::kCellSize) == p.cell[1]
                    && bestCamera(w, u, q, &p) && q.score > 1.6f && q.score > 0.7f * p.score) { both.push_back(q); break; }
            }
        }
        all = std::move(both);
        const std::size_t level = all.size();
        for (const Place& p : fromAbove(subjects)) { all.push_back(p); }
        LOG::logline(">> [vista] %zu places in the installed land, %zu of them from above (%zu towns, %zu mountains looked at) in %llu ms, land after %llu",
                     all.size(), all.size() - level, nTowns, subjects.size() - nTowns, GetTickCount64() - t1, t1 - t0);
        s_places = std::move(all);
        s_ready = true;
    }

    void beginAsync() {
        std::thread t(find);
        SetThreadPriority(t.native_handle(), THREAD_PRIORITY_BELOW_NORMAL);
        t.detach();
    }
    bool ready() { return s_ready; }
    int count() { return (int)s_places.size(); }
    const std::vector<std::uint8_t>& rise() { return s_rise; }
    const Place& place(int i) { return s_places[(std::size_t)i]; }

    int census() {
        Terrain::beginLoadAsync();
        find();
        for (const Place& p : s_places) {
            LOG::logline("%s %d,%d score %.2f eye %.0f %.0f %.0f at %.0f %.0f %.0f", p.kind == 2 ? "above" : p.kind ? "mountain" : "town", p.cell[0], p.cell[1], p.score,
                         p.eye[0], p.eye[1], p.eye[2], p.at[0], p.at[1], p.at[2]);
        }
        LOG::flush();
        return s_places.empty() ? 1 : 0;
    }
}
