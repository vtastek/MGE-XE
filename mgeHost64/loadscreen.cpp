#include "support/xespaths.h"
#include "loadscreen.h"
#include "nifmodel.h"
#include "terrain.h"
#include "vistaplaces.h"
#include "ipc/loadscreenlink.h"
#include "support/log.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "comctl32.lib")

using Microsoft::WRL::ComPtr;

namespace {
    using NifModel::Bytes;
    using NifModel::Vec3;

    // ---- layout ------------------------------------------------------------------------------------------------------
    // One [screen] per section. "fig key=value ..." and "img key=value ..." lines; the values below are the defaults.
    struct FigDesc {
        std::string weapon;                       // a mesh in the right hand of a creature that has one (its poses with a weapon need it)
        std::string mesh, anim, group = "idle", then = "idle";   // no mesh: the screen's `body`
        float armed = 0.0f;                       // 1 = a body's weapon and shield are shown
        float time = 0.0f;                        // seconds into the group
        // Its life: `rate` = the speed it moves at first (0 = frozen, 0.1 = slow motion). From `wake` seconds on (-1 = never) the 3D
        // runs through the whole figure in `waking` seconds; once it is all in colour it eases into the group `then`, as slowly.
        // Everything is still for the first `hold` seconds, one beat as a drawing (a figure that wakes: until it has its colour).
        float rate = 0.0f, wake = -1.0f, waking = 3.0f, hold = 1.2f;
        float x = 0.5f, y = 0.5f, h = 0.8f;       // the figure's middle in screen fractions, its height in screen heights
        float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;   // degrees; 0 = facing the viewer
        float front = 0.0f, soft = 0.12f, noise = 0.25f, noiseSize = 0.22f;   // 3D before the front; -9 = all 3D, 9 = all ink
        float ax = 0.0f, ay = 0.35f, az = 1.0f, seed = 1.0f;                  // the front's direction: x right, y up, z to the eye
        float fade0 = -9.0f, fade1 = -10.0f, fadeNoise = 0.1f;                // into the paper below: y in figure heights
        float hatch = 3.6f, dark = 1.0f, wobble = 1.4f;
        float pen = 2.0f, fine = 1.0f, wide = 5.0f, bright = 0.0f;           // the texture's own drawing in the ink
        float lx = -0.55f, ly = 0.6f, lz = 0.55f, light = 1.25f, ambient = 0.12f, contrast = 0.6f, spec = 0.35f, sat = 0.85f;
        // On the dark stage (ScreenDesc.dark): the light above in colour, and a second one from the other side. The second is there from
        // the start; the first begins a third weaker, from the side, and comes round onto the figure at `dawn`, taking `dawning`.
        float lr = 1.0f, lg = 0.62f, lb = 0.3f, sx = 0.9f, sy = 0.15f, sz = -0.1f, sr = 0.15f, sg = 0.5f, sb = 0.8f, second = 1.6f, lying = 0.0f /* 1 = h is the length of the body, not its height */, dawn = 0.1f, dawning = 1.1f;
    };
    // THE PEN AND ITS TIMES, the same for every screen: made to be tuned by eye (--loadscreen-tune), kept in <game>\\mgexes\\loadscreens\\pen.txt.
    struct Tune { const char* label; const char* key; float lo, hi, v; };
    // (The fly-by's are the client's: src/mge/flyby.h; the world's fade d3d11present.cpp's.)
    enum { tInk, tHead, tColourAt, tColour, tWakeAt, tWaking, tHold, tRate, tHands, tTurns, tSlant, tFill, tThick, tSoft, tShaky, tApart, tFade, tFlyNear, tFlyFar, tFlySpeed, tFlyHeight, tFlyBack, tFlyDown, tFlyFade, tFlySky, tFlyStart, tCount };
    Tune g_tune[tCount] = {
        { "Drawing takes, seconds", "ink", 0.3f, 6.0f, 1.5f },
        { "Already drawn at the start", "head", 0.0f, 0.5f, 0.05f },
        { "Colour starts, seconds", "colourat", 0.0f, 6.0f, 0.68f },
        { "Colour takes, seconds", "colour", 0.3f, 6.0f, 1.35f },
        { "Coming alive: later by, seconds", "wakeat", -2.0f, 5.0f, 0.0f },
        { "Coming alive: takes x", "waking", 0.2f, 4.0f, 1.0f },
        { "Stands still first x", "hold", 0.0f, 4.0f, 1.0f },
        { "Movement speed x", "rate", 0.0f, 3.0f, 1.0f },
        { "Pen: hands at work", "hands", 1.0f, 8.0f, 1.0f },
        { "Pen: swings", "turns", 2.0f, 60.0f, 5.0f },
        { "Pen: slant, degrees", "slant", -90.0f, 90.0f, 20.0f },
        { "Pen: gaps fill after, swings", "fill", 0.0f, 80.0f, 1.2f },
        { "Pen: line thickness", "thick", 0.02f, 1.5f, 0.55f },
        { "Pen: softness", "soft", 0.02f, 3.0f, 0.3f },
        { "Pen: unsteady hand", "shaky", 0.0f, 0.4f, 0.16f },
        { "Pen: hands start apart", "apart", 0.0f, 1.0f, 0.1f },
        { "In game: fade into the world, seconds", "worldfade", 0.2f, 4.0f, 1.2f },
        { "Fly-by: from this far, cells", "flynear", 0.0f, 10.0f, 1.5f },
        { "Fly-by: up to this far, cells (0 = never)", "flyfar", 0.0f, 40.0f, 30.0f },
        { "Fly-by: top speed x", "flyspeed", 0.3f, 3.0f, 1.0f },
        { "Fly-by: circles this high above you", "flyheight", 500.0f, 6000.0f, 2200.0f },
        { "Fly-by: circles this far from you", "flyback", 300.0f, 6000.0f, 1500.0f },
        { "Fly-by: down into your head, seconds", "flydown", 0.5f, 12.0f, 5.5f },
        { "Fly-by: fade into the world, seconds", "flyfade", 0.1f, 4.0f, 0.8f },
        { "Fly-by: first to your hour and weather, seconds", "flysky", 0.0f, 10.0f, 3.5f },
        { "Fly-by: from rest to full speed, seconds", "flystart", 0.3f, 10.0f, 3.0f },
    };
    float tune(int i) { return g_tune[i].v; }
    void readTune(const std::string& path) {
        FILE* f = nullptr;
        if (fopen_s(&f, path.c_str(), "r") || !f) { return; }
        char key[32];
        float v;
        while (fscanf_s(f, "%31s %f", key, (unsigned)sizeof key, &v) == 2) { for (Tune& t : g_tune) { if (std::strcmp(t.key, key) == 0) { t.v = std::clamp(v, t.lo, t.hi); } } }
        std::fclose(f);
    }
    bool writeTune(const std::string& path) {
        FILE* f = nullptr;
        if (fopen_s(&f, path.c_str(), "w") || !f) { return false; }
        for (const Tune& t : g_tune) { std::fprintf(f, "%s %.3f\n", t.key, t.v); }
        return std::fclose(f) == 0;
    }
    struct ImgDesc { std::string file; float x = 0, y = 0, w = 0.2f, alpha = 1.0f, h = 0.0f; };   // h = 0: as the picture is; else stretched to this much of the screen
    // Handwriting: a name, or (no `say`) one of the hints, another one each time the screen comes up.
    struct TextDesc {
        std::string say, font = "Ash Quill";
        float x = 0, y = 0;                       // the first line's top left corner, screen fractions
        float size = 0.05f, wrap = 0.6f;          // letter height and longest line, in screen heights
        float tall = 0.0f;                        // no taller than this, or the letters get smaller until it is; 0 = as tall as it gets
        float narrow = 1.0f, track = 0.0f;        // letters this much narrower; extra space between them, in letter heights
        float mid = 0.0f, prompt = 0.0f;          // 1 = x is the middle of the text; 1 = only there once the player's key is waited for
        float step = 0.0f, alpha = 0.92f;         // every line starts this much further right than the one above, in letter heights
        float r = 0.07f, g = 0.05f, b = 0.035f, shadow = 0.0f, spread = 1.0f;   // shadow: how dark the soft drop shadow is; spread: how big its blobs are
        float glow = 0.42f;                       // the paper paler right around the letters
        float gap = 1.0f, bevel = 0.0f, lead = 1.0f, wear = 0.0f;   // the space between words; raised letters, lit from the upper right; the lines' distance in letter heights;
                                                  // wear: tone drifting in large patches over the relief, nibbled edges
    };
    struct ScreenDesc {
        std::string id, background;
        std::vector<FigDesc> figs;
        std::vector<ImgDesc> imgs;
        std::vector<TextDesc> texts;
        float line = 0.75f, depthEdge = 14.0f, normalEdge = 1.6f, lineWobble = 1.3f, inkR = 0.06f, inkG = 0.045f, inkB = 0.04f, ink = 1.0f;
        float dodge = 1.4f, dodgeSize = 0.035f;   // a pale rim on the paper around the figures; how far, in screen heights
        std::string body;       // a person: "skeleton|animation|slot:mesh|slot:mesh ...", under Data Files\Meshes (nifmodel.h, wear)
        float mist = 1.0f;      // the dark stage: how much of it drifts behind the figure
        float dark = 0.0f;      // 1 = no paper: one figure on black between two coloured lights, like the game's own wallpapers
        float shuffle = 0.0f;   // 1 = the figures that wake take each other's `wake` times by chance, anew for every load
    };

    bool set(FigDesc& f, const std::string& k, const std::string& v) {
        const struct { const char* n; float* p; } num[] = {
            { "armed", &f.armed }, { "lr", &f.lr }, { "lg", &f.lg }, { "lb", &f.lb }, { "sx", &f.sx }, { "sy", &f.sy }, { "sz", &f.sz }, { "sr", &f.sr }, { "sg", &f.sg }, { "sb", &f.sb }, { "second", &f.second }, { "lying", &f.lying }, { "dawn", &f.dawn }, { "dawning", &f.dawning }, { "time", &f.time }, { "rate", &f.rate }, { "wake", &f.wake }, { "waking", &f.waking }, { "hold", &f.hold }, { "x", &f.x }, { "y", &f.y }, { "h", &f.h }, { "yaw", &f.yaw }, { "pitch", &f.pitch }, { "roll", &f.roll },
            { "front", &f.front }, { "soft", &f.soft }, { "noise", &f.noise }, { "noisesize", &f.noiseSize }, { "ax", &f.ax }, { "ay", &f.ay },
            { "az", &f.az }, { "seed", &f.seed }, { "fade0", &f.fade0 }, { "fade1", &f.fade1 }, { "fadenoise", &f.fadeNoise },
            { "hatch", &f.hatch }, { "dark", &f.dark }, { "wobble", &f.wobble }, { "pen", &f.pen }, { "fine", &f.fine }, { "wide", &f.wide }, { "bright", &f.bright }, { "lx", &f.lx }, { "ly", &f.ly }, { "lz", &f.lz },
            { "light", &f.light }, { "ambient", &f.ambient }, { "contrast", &f.contrast }, { "spec", &f.spec }, { "sat", &f.sat },
        };
        for (const auto& e : num) { if (k == e.n) { *e.p = (float)std::atof(v.c_str()); return true; } }
        if (k == "mesh") { f.mesh = v; return true; }
        if (k == "weapon") { f.weapon = v; return true; }
        if (k == "anim") { f.anim = v; return true; }
        if (k == "group") { f.group = v; return true; }
        if (k == "then") { f.then = v; return true; }
        return false;
    }
    bool set(ScreenDesc& s, const std::string& k, const std::string& v) {
        const struct { const char* n; float* p; } num[] = {
            { "line", &s.line }, { "depthedge", &s.depthEdge }, { "normaledge", &s.normalEdge }, { "linewobble", &s.lineWobble },
            { "inkr", &s.inkR }, { "inkg", &s.inkG }, { "inkb", &s.inkB }, { "ink", &s.ink }, { "dodge", &s.dodge }, { "dodgesize", &s.dodgeSize }, { "shuffle", &s.shuffle }, { "dark", &s.dark }, { "mist", &s.mist },
        };
        for (const auto& e : num) { if (k == e.n) { *e.p = (float)std::atof(v.c_str()); return true; } }
        if (k == "background") { s.background = v; return true; }
        if (k == "body") { s.body = v; return true; }
        return false;
    }
    // "key=value" pairs; a value with spaces goes in quotes.
    std::vector<std::pair<std::string, std::string>> pairs(const std::string& s) {
        std::vector<std::pair<std::string, std::string>> out;
        for (std::size_t p = 0; p < s.size();) {
            p = s.find_first_not_of(" \t\r", p);
            const std::size_t eq = p == std::string::npos ? p : s.find('=', p);
            if (eq == std::string::npos) { break; }
            const bool q = eq + 1 < s.size() && s[eq + 1] == '"';
            std::size_t e = s.find_first_of(q ? "\"" : " \t\r", eq + (q ? 2 : 1));
            if (e == std::string::npos) { e = s.size(); }
            out.push_back({ s.substr(p, eq - p), s.substr(eq + (q ? 2 : 1), e - eq - (q ? 2 : 1)) });
            p = e + (q ? 1 : 0);
        }
        return out;
    }
    bool readFile(const std::string& path, Bytes& out) {
        FILE* f = nullptr;
        if (fopen_s(&f, path.c_str(), "rb") || !f) { return false; }
        std::uint8_t buf[65536];
        out.clear();
        for (std::size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0;) { out.insert(out.end(), buf, buf + n); }
        std::fclose(f);
        return !out.empty();
    }
    // The screens and hints as the MWSE mod sends them (mods/MGE XE Loading Screens: document.lua). "font file=" (under Data Files\Fonts)
    // and "hint <text>" lines first, then each screen: [id], and its "screen", "fig", "img" and "text" lines of key=value pairs.
    // Images are paths under Data Files\Textures. A screen with a line nobody understands is left out; the others stay.
    struct Document {
        std::vector<ScreenDesc> screens;
        std::vector<std::string> hints, fonts, errors;
        int hintOdds = 100;   // so many screens of a hundred show a hint
    };
    Document readDocument(const std::string& s) {
        Document doc;
        bool bad = false;
        for (std::size_t p = 0; p < s.size();) {
            std::size_t e = s.find('\n', p);
            if (e == std::string::npos) { e = s.size(); }
            std::string line = s.substr(p, e - p);
            p = e + 1;
            while (!line.empty() && (unsigned char)line.back() <= ' ') { line.pop_back(); }
            if (line.empty() || line[0] == '#') { continue; }
            if (line[0] == '[') {
                if (bad) { doc.screens.pop_back(); bad = false; }
                doc.screens.emplace_back();
                doc.screens.back().id = line.substr(1, line.find(']') - 1);
                continue;
            }
            if (line.rfind("hintodds ", 0) == 0) { doc.hintOdds = std::atoi(line.c_str() + 9); continue; }
            if (line.rfind("hint ", 0) == 0) { doc.hints.push_back(line.substr(5)); continue; }
            if (line.rfind("font ", 0) == 0) { for (const auto& kv : pairs(line.substr(5))) { doc.fonts.push_back(kv.second); } continue; }
            if (doc.screens.empty()) { doc.errors.push_back(line); continue; }
            ScreenDesc& out = doc.screens.back();
            bool ok = true;
            if (line.rfind("fig ", 0) == 0) {
                FigDesc f;
                for (const auto& kv : pairs(line.substr(4))) { ok &= set(f, kv.first, kv.second); }
                out.figs.push_back(f);
            } else if (line.rfind("img ", 0) == 0) {
                ImgDesc m;
                for (const auto& kv : pairs(line.substr(4))) {
                    if (kv.first == "file") { m.file = kv.second; } else if (kv.first == "x") { m.x = (float)std::atof(kv.second.c_str()); }
                    else if (kv.first == "y") { m.y = (float)std::atof(kv.second.c_str()); } else if (kv.first == "w") { m.w = (float)std::atof(kv.second.c_str()); }
                    else if (kv.first == "h") { m.h = (float)std::atof(kv.second.c_str()); }
                    else if (kv.first == "alpha") { m.alpha = (float)std::atof(kv.second.c_str()); } else { ok = false; }
                }
                out.imgs.push_back(m);
            } else if (line.rfind("text ", 0) == 0) {
                TextDesc t;
                const struct { const char* n; float* p; } num[] = { { "x", &t.x }, { "y", &t.y }, { "size", &t.size }, { "wrap", &t.wrap }, { "tall", &t.tall }, { "step", &t.step }, { "narrow", &t.narrow }, { "track", &t.track },
                                                                    { "alpha", &t.alpha }, { "r", &t.r }, { "g", &t.g }, { "b", &t.b }, { "shadow", &t.shadow }, { "spread", &t.spread }, { "gap", &t.gap }, { "bevel", &t.bevel }, { "lead", &t.lead }, { "wear", &t.wear }, { "glow", &t.glow }, { "mid", &t.mid }, { "prompt", &t.prompt } };
                for (const auto& kv : pairs(line.substr(5))) {
                    bool used = kv.first == "say" || kv.first == "font";
                    if (used) { (kv.first == "say" ? t.say : t.font) = kv.second; }
                    for (const auto& e : num) { if (kv.first == e.n) { *e.p = (float)std::atof(kv.second.c_str()); used = true; } }
                    ok &= used;
                }
                out.texts.push_back(t);
            } else if (line.rfind("screen ", 0) == 0) { for (const auto& kv : pairs(line.substr(7))) { ok &= set(out, kv.first, kv.second); }
            } else { ok = false; }
            if (!ok) { doc.errors.push_back(out.id + ": " + line); bad = true; }
        }
        if (bad) { doc.screens.pop_back(); }
        return doc;
    }
    // For the tools: one screen out of a file with such a document (MGE_LOADSCREEN_DOC=<file> writes it).
    bool readLayout(const std::string& path, const std::string& screen, ScreenDesc& out, std::vector<std::string>& fonts, std::string& error) {
        Bytes b;
        if (!readFile(path, b)) { error = "cannot read " + path; return false; }
        const Document doc = readDocument(std::string((const char*)b.data(), b.size()));
        if (!doc.errors.empty()) { error = "not understood: " + doc.errors.front(); return false; }
        fonts = doc.fonts;
        for (const ScreenDesc& d : doc.screens) { if (d.id == screen) { out = d; return true; } }
        error = "no screen [" + screen + "]";
        return false;
    }

    // ---- images ------------------------------------------------------------------------------------------------------
    struct Image { DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; UINT w = 0, h = 0, mips = 1; const std::uint8_t* data = nullptr; std::size_t size = 0; Bytes own; };
    constexpr std::uint32_t fourCC(char a, char b, char c, char d) {
        return (std::uint32_t)(std::uint8_t)a | (std::uint32_t)(std::uint8_t)b << 8 | (std::uint32_t)(std::uint8_t)c << 16 | (std::uint32_t)(std::uint8_t)d << 24;
    }
    bool parseImage(const Bytes& b, Image& o) {
        auto u32 = [&](std::size_t at) { std::uint32_t v; std::memcpy(&v, &b[at], 4); return v; };
        if (b.size() > 128 && !std::memcmp(b.data(), "DDS ", 4)) {
            o.h = u32(12); o.w = u32(16); o.mips = std::max(1u, u32(28));
            std::size_t at = 128;
            const std::uint32_t cc = u32(84);
            if (u32(80) & 4u) {
                if (cc == fourCC('D', 'X', 'T', '1')) { o.fmt = DXGI_FORMAT_BC1_UNORM; }
                else if (cc == fourCC('D', 'X', 'T', '3')) { o.fmt = DXGI_FORMAT_BC2_UNORM; }
                else if (cc == fourCC('D', 'X', 'T', '5')) { o.fmt = DXGI_FORMAT_BC3_UNORM; }
                else if (cc == fourCC('D', 'X', '1', '0') && b.size() > 148) {
                    at = 148;
                    switch (u32(128)) {
                        case 71: case 72: o.fmt = DXGI_FORMAT_BC1_UNORM; break;
                        case 74: case 75: o.fmt = DXGI_FORMAT_BC2_UNORM; break;
                        case 77: case 78: o.fmt = DXGI_FORMAT_BC3_UNORM; break;
                        case 98: case 99: o.fmt = DXGI_FORMAT_BC7_UNORM; break;
                        case 28: case 29: o.fmt = DXGI_FORMAT_R8G8B8A8_UNORM; break;
                        case 87: case 91: o.fmt = DXGI_FORMAT_B8G8R8A8_UNORM; break;
                        default: return false;
                    }
                } else { return false; }
            } else if (u32(88) == 32) { o.fmt = u32(92) == 0xFFu ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_B8G8R8A8_UNORM; }
            else if (u32(88) == 24) {
                o.fmt = DXGI_FORMAT_B8G8R8A8_UNORM; o.mips = 1;
                if (b.size() < at + 3ull * o.w * o.h) { return false; }
                for (std::size_t i = 0; i < (std::size_t)o.w * o.h; ++i) { const std::uint8_t* c = &b[at + 3 * i]; o.own.insert(o.own.end(), { c[0], c[1], c[2], 255 }); }
                o.data = o.own.data(); o.size = o.own.size();
                return true;
            } else { return false; }
            o.data = b.data() + at; o.size = b.size() - at;
            return o.w && o.h;
        }
        if (b.size() > 18 && (b[2] == 2 || b[2] == 10) && (b[16] == 24 || b[16] == 32)) {   // TGA, plain or run-length
            const unsigned bpp = b[16] / 8;
            o.w = b[12] | b[13] << 8; o.h = b[14] | b[15] << 8; o.fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
            o.own.assign(4ull * o.w * o.h, 255);
            const bool top = b[17] & 0x20;
            std::size_t p = 18 + b[0], n = (std::size_t)o.w * o.h, i = 0;
            auto put = [&](const std::uint8_t* c) {
                const std::size_t y = top ? i / o.w : o.h - 1 - i / o.w;
                std::memcpy(&o.own[4 * (y * o.w + i % o.w)], c, bpp);
                ++i;
            };
            while (i < n) {
                if (b[2] == 2) { if (p + bpp > b.size()) { return false; } put(&b[p]); p += bpp; continue; }
                if (p + 1 + bpp > b.size()) { return false; }
                const unsigned run = (b[p] & 127) + 1;
                const bool same = b[p++] & 128;
                for (unsigned k = 0; k < run && i < n; ++k) { if (p + bpp > b.size()) { return false; } put(&b[p]); if (!same) { p += bpp; } }
                if (same) { p += bpp; }
            }
            o.data = o.own.data(); o.size = o.own.size();
            return true;
        }
        return false;
    }

    // ---- handwriting -------------------------------------------------------------------------------------------------
    // The letters over their shadow; `letter` = the letter height in pixels. The fonts of the document are for this
    // process only. A font that is not there falls back to one of Windows' own handwriting fonts.
    bool drawText(const TextDesc& t, const std::string& say, int letter, Image& o) {
        struct IsThere { static int CALLBACK found(const LOGFONTA*, const TEXTMETRICA*, DWORD, LPARAM p) { *(bool*)p = true; return 0; } };
        HDC dc = CreateCompatibleDC(nullptr);
        if (!dc) { return false; }
        const char* face = "Segoe Script";
        for (const char* f : { t.font.c_str(), "Ink Free", "Segoe Script" }) {
            LOGFONTA lf = {};
            lf.lfCharSet = DEFAULT_CHARSET;
            strncpy_s(lf.lfFaceName, f, _TRUNCATE);
            bool there = false;
            EnumFontFamiliesExA(dc, &lf, IsThere::found, (LPARAM)&there, 0);
            if (there) { face = f; break; }
        }
        HFONT font = CreateFontA(-letter, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                                 ANTIALIASED_QUALITY, DEFAULT_PITCH, face);
        HGDIOBJ oldFont = SelectObject(dc, font);
        TEXTMETRICA tm = {};
        if (t.narrow != 1.0f && GetTextMetricsA(dc, &tm)) {
            HFONT slim = CreateFontA(-letter, (int)((float)tm.tmAveCharWidth * t.narrow + 0.5f), 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                     OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, face);
            SelectObject(dc, slim);
            DeleteObject(font);
            font = slim;
        }
        SetTextCharacterExtra(dc, (int)(t.track * (float)letter));
        // The mod's own words are UTF-8, names out of the game's records are in Windows' code page.
        auto wideText = [](const std::string& s) {
            for (UINT cp : { (UINT)CP_UTF8, (UINT)CP_ACP }) {
                const DWORD strict = cp == CP_UTF8 ? MB_ERR_INVALID_CHARS : 0;
                const int n = MultiByteToWideChar(cp, strict, s.data(), (int)s.size(), nullptr, 0);
                if (n <= 0) { continue; }
                std::wstring w((std::size_t)n, L' ');
                MultiByteToWideChar(cp, strict, s.data(), (int)s.size(), w.data(), n);
                return w;
            }
            return std::wstring();
        };
        auto extent = [&](const std::string& s) { SIZE z = {}; const std::wstring w = wideText(s); GetTextExtentPoint32W(dc, w.c_str(), (int)w.size(), &z); return (int)z.cx; };
        const int space = (int)((float)extent(" ") * t.gap + 0.5f);
        auto line = [&](const std::string& s, int x, int y, bool draw) {   // word by word; its width
            const int x0 = x;
            for (std::size_t p = 0; p < s.size();) {
                const std::size_t e = std::min(s.find(' ', p), s.size());
                const std::string word = s.substr(p, e - p);
                if (draw) { const std::wstring w = wideText(word); TextOutW(dc, x, y, w.c_str(), (int)w.size()); }
                x += extent(word) + (e < s.size() ? space : 0);
                p = e + 1;
            }
            return x - x0;
        };
        auto width = [&](const std::string& s) { return line(s, 0, 0, false); };
        const int pad = letter / 2, pitch = (int)(t.lead * (float)letter), step = (int)(t.step * (float)letter);   // (pad: the letters' swings)
        auto broken = [&](int longest) {
            std::vector<std::string> out(1);
            for (std::size_t p = 0; p < say.size();) {
                std::size_t e = say.find(' ', p);
                if (e == std::string::npos) { e = say.size(); }
                const std::string word = say.substr(p, e - p), more = out.back().empty() ? word : out.back() + " " + word;
                if (width(more) + ((int)out.size() - 1) * step > longest && !out.back().empty()) { out.push_back(word); } else { out.back() = more; }
                p = e + 1;
            }
            return out;
        };
        // The narrowest block with no more lines than the full width needs: no lone word at the end.
        int longest = (int)(t.wrap / t.size * (float)letter);
        std::vector<std::string> lines = broken(longest);
        while ((longest -= letter / 4) > letter) {
            std::vector<std::string> less = broken(longest);
            if (less.size() > lines.size()) { break; }
            lines = std::move(less);
        }
        int wide = 0;
        for (std::size_t i = 0; i < lines.size(); ++i) { wide = std::max(wide, width(lines[i]) + (int)i * step); }
        o.w = (UINT)(wide + 2 * pad); o.h = (UINT)((int)lines.size() * pitch + pad + letter);   // (below: the last line's tails)
        BITMAPINFO bi = {};
        bi.bmiHeader = { sizeof(BITMAPINFOHEADER), (LONG)o.w, -(LONG)o.h, 1, 32, BI_RGB };
        void* bits = nullptr;
        HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (bmp) {
            const HGDIOBJ oldBmp = SelectObject(dc, bmp);
            SetBkMode(dc, TRANSPARENT);
            SetTextAlign(dc, TA_BASELINE | TA_LEFT);   // (fonts disagree about where their top is)
            SetTextColor(dc, RGB(255, 255, 255));
            for (std::size_t i = 0; i < lines.size(); ++i) { line(lines[i], pad + (int)i * step, pad + (int)i * pitch + letter * 3 / 4, true); }
            GdiFlush();
            o.fmt = DXGI_FORMAT_R8G8B8A8_UNORM; o.mips = 1;
            o.own.assign(4ull * o.w * o.h, 255);
            const int W = (int)o.w, H = (int)o.h, offX = letter / 10, offY = letter / 11;
            std::vector<float> ink((std::size_t)W * H), dark(ink.size(), 0.0f), tmp(ink.size());
            for (std::size_t i = 0; i < ink.size(); ++i) { ink[i] = ((const std::uint8_t*)bits)[4 * i + 1] / 255.0f; }
            auto soften = [&](std::vector<float>& v, int rad, int times) {   // box blurs, each way
                auto blur = [&](int n, int m, int stepN, int stepM) {
                    for (int j = 0; j < m; ++j) {
                        float sum = 0.0f;
                        auto at = [&](int i) { return i < 0 || i >= n ? 0.0f : v[(std::size_t)j * stepM + (std::size_t)i * stepN]; };
                        for (int i = -rad; i < rad; ++i) { sum += at(i); }
                        for (int i = 0; i < n; ++i) { sum += at(i + rad); tmp[(std::size_t)j * stepM + (std::size_t)i * stepN] = sum / (float)(2 * rad + 1); sum -= at(i - rad); }
                    }
                    v.swap(tmp);
                };
                for (int k = 0; k < times; ++k) { blur(W, H, 1, W); blur(H, W, W, 1); }
            };
            std::vector<float> high, pale(ink.size(), 0.0f);
            if (t.glow > 0.0f) { pale = ink; soften(pale, letter / 8, 2); }   // (3 blurs' reach stays inside the margin)
            const auto noise = [](float x, float y, unsigned seed) {   // smooth, 0..1
                const auto at = [seed](int i, int j) {
                    unsigned h = (unsigned)i * 374761393u + (unsigned)j * 668265263u + seed * 2246822519u;
                    h = (h ^ (h >> 13)) * 1274126177u;
                    return (float)((h ^ (h >> 16)) & 0xffffu) / 65535.0f;
                };
                const float fx = std::floor(x), fy = std::floor(y);
                float u = x - fx, v = y - fy;
                u = u * u * (3.0f - 2.0f * u); v = v * v * (3.0f - 2.0f * v);
                const int i = (int)fx, j = (int)fy;
                return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v;
            };
            const float em = 1.0f / (float)letter;
            if (t.wear > 0.0f) {
                const int r = std::max(1, letter / 55);
                // Only the thick strokes are chipped: a hairline (the joins of an m, the loop of a g) would break.
                std::vector<float> hair = ink, thick = ink;
                soften(hair, r, 1);
                soften(thick, std::max(1, letter / 30), 1);
                for (float& v : thick) { v = std::clamp((v - 0.80f) * 8.0f, 0.0f, 1.0f); }
                soften(thick, std::max(1, letter / 22), 2);
                for (std::size_t i = 0; i < ink.size(); ++i) {
                    hair[i] = std::clamp(hair[i] * 2.0f - 0.25f, 0.0f, 1.0f) * (1.0f - std::clamp(thick[i] * 6.0f, 0.0f, 1.0f));
                }
                soften(ink, r, 1);
                for (std::size_t i = 0; i < ink.size(); ++i) {
                    if (ink[i] <= 0.12f) { ink[i] = hair[i]; continue; }
                    if (ink[i] >= 1.0f) { continue; }
                    const float x = (float)(i % W) * em, y = (float)(i / W) * em;
                    const float bite = 0.6f * noise(x * 16.0f, y * 16.0f, 1) + 0.4f * noise(x * 38.0f, y * 38.0f, 2) - 0.5f;
                    ink[i] = std::max(hair[i], std::clamp((ink[i] - 0.44f - 0.75f * t.wear * bite) * (float)(r + 1) + 0.5f, 0.0f, 1.0f));
                }
            }
            // As on the Xbox help screens (Nexus 46422, measured): one soft shadow to the lower left, no edge on the other side.
            if (t.bevel > 0.0f) { high = ink; soften(high, std::max(1, letter / 40), 2); }
            if (t.shadow > 0.0f) {
                for (int y = offY; y < H; ++y) { for (int x = 0; x < W - offX; ++x) { dark[(std::size_t)y * W + x] = ink[(std::size_t)(y - offY) * W + x + offX]; } }
                soften(dark, std::clamp((int)((float)letter / 11.0f * t.spread), 1, letter / 6), 2);
            }
            const float base[3] = { t.r, t.g, t.b }, deep[3] = { 0.72f, 0.64f, 0.44f }, lit[3] = { 0.17f, 0.20f, 0.24f }, rim[3] = { 0.78f, 0.64f, 0.46f };
            for (std::size_t i = 0; i < ink.size(); ++i) {
                float rgb[3] = { base[0], base[1], base[2] };
                const int x = (int)(i % W), y = (int)(i / W);
                if (t.bevel > 0.0f && x > 0 && y > 0 && x < W - 1 && y < H - 1) {   // the edge facing the light brighter, the far one darker
                    const float slope = 0.5f * (0.6f * (high[i - 1] - high[i + 1]) + 0.8f * (high[i + W] - high[i - W]));
                    float s = slope * t.bevel * (float)letter / 8.0f;
                    if (t.wear > 0.0f) {   // the relief comes and goes, and the light wanders over it
                        const float u = (float)x * em, v = (float)y * em;
                        const float drift = 0.7f * noise(u * 2.6f, v * 2.6f, 3) + 0.3f * noise(u * 8.0f, v * 8.0f, 4) - 0.5f;
                        s = s * (1.0f + t.wear * 2.0f * (noise(u * 3.7f, v * 3.7f, 5) - 0.6f)) + 2.4f * t.wear * drift;
                    }
                    s = std::clamp(s, -1.0f, 1.0f);
                    for (int c = 0; c < 3; ++c) { rgb[c] += s > 0.0f ? s * (std::min(1.0f, base[c] * 0.9f + lit[c]) - base[c]) : -s * (deep[c] - 1.0f) * base[c]; }
                }
                // A wide blur cut low: the gaps inside and between the letters fill, so the shadow is a block behind them, not their outline.
                float d = std::clamp((dark[i] - 0.06f) / 0.22f, 0.0f, 1.0f);
                d = d * d * (3.0f - 2.0f * d);
                const float a = ink[i], s = d * t.shadow * (1.0f - a),
                            g = std::min(1.0f, pale[i] * 2.5f) * t.glow * (1.0f - a - s), all = a + s + g;   // letter, shadow, rim
                for (int c = 0; c < 3; ++c) { o.own[4 * i + c] = (std::uint8_t)(255.0f * std::min(1.0f, all > 0.0f ? (rgb[c] * a + rim[c] * g) / all : rgb[c]) + 0.5f); }
                o.own[4 * i + 3] = (std::uint8_t)(255.0f * all + 0.5f);
            }
            o.data = o.own.data(); o.size = o.own.size();
            SelectObject(dc, oldBmp);
            DeleteObject(bmp);
        }
        SelectObject(dc, oldFont);
        DeleteObject(font);
        DeleteDC(dc);
        return bmp != nullptr;
    }

    // ---- maths: row-major, column vectors ----------------------------------------------------------------------------
    struct M4 { float m[4][4] = {}; };
    M4 mul(const M4& a, const M4& b) {
        M4 o;
        for (int i = 0; i < 4; ++i) { for (int j = 0; j < 4; ++j) { for (int k = 0; k < 4; ++k) { o.m[i][j] += a.m[i][k] * b.m[k][j]; } } }
        return o;
    }
    M4 rot(int axis, float deg) {
        const float a = deg * 0.01745329f, c = std::cos(a), s = std::sin(a);
        const int i = (axis + 1) % 3, j = (axis + 2) % 3;
        M4 o;
        o.m[axis][axis] = o.m[3][3] = 1; o.m[i][i] = c; o.m[j][j] = c; o.m[i][j] = -s; o.m[j][i] = s;
        return o;
    }

    struct Vertex { float pos[3], nrm[3], uv[2], rest[3]; };
    struct FrameCB { float out[4], ink[4], line[4], bg[4]; };
    struct PaperCB { FrameCB fr; float dodge[4], mist[4]; };
    struct FigureCB { M4 clip, view; float front[4], axis[4], fade[4], hatch[4], key[4], amb[4], pen[4], keyColor[4], second[4], secondColor[4], ground[4], ray[4], stroke[8]; };
    struct DrawCB { UINT tex; float alphaRef; UINT pad[2]; float color[4], rect[4]; };

    struct Figure {
        FigDesc d;
        NifModel::Model model;
        NifModel::Clip clip;
        float start = 0, stop = 0, thenStart = 0, thenStop = 0;
        bool loops = false, thenLoops = false;
        Vec3 centre, rootAt;
        int root = -1;                       // the skeleton's root: its travel (a walk) is the actor's to make, not ours
        float height = 1, bottom = 0;
        float coloured = 1;                  // the part of `waking` after which the front has passed all of it
        std::vector<UINT> tex, firstIndex;   // per part
        UINT firstVertex = 0, vertices = 0;
    };

    constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;   // vertex shaders too
    constexpr UINT kCoverW = 320, kCoverH = 200;   // (as in the shader)
    constexpr UINT kMaxTex = 128, kTargets = 3;   // the figure targets' views come after the textures in the heap
    constexpr UINT kViews = kTargets + 2;                      // those, the cover, the dark stage's shadows
    constexpr UINT kShadow = 2048;                             // a side; the two lights' maps lie side by side
    constexpr UINT64 kCbStride = 512;
    const DXGI_FORMAT kTargetFmt[kTargets] = { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM };

#define TRY(x) do { const HRESULT hr_ = (x); if (FAILED(hr_)) { char b_[300]; std::snprintf(b_, sizeof b_, "%s -> 0x%08lX", #x, (unsigned long)hr_); error = b_; return false; } } while (0)

    class Renderer {
    public:
        std::string error;

        bool init(ID3D12Device* dev, const std::string& shader, DXGI_FORMAT outFmt) {
            m_dev = dev;
            D3D12_COMMAND_QUEUE_DESC q = {};
            q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;   // ahead of the renderer, whose uploads and first frames fill the GPU during a load
            TRY(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&m_queue)));
            TRY(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_alloc)));
            TRY(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_alloc.Get(), nullptr, IID_PPV_ARGS(&m_cl)));
            TRY(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)));
            D3D12_DESCRIPTOR_HEAP_DESC hd = { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kMaxTex + kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
            TRY(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_srv)));
            hd = { D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kTargets + 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
            TRY(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_rtv)));
            hd = { D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
            TRY(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_dsv)));
            m_srvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            m_rtvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            m_dsvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
            shadowView(nullptr);
            return buffer(256 * kCbStride, D3D12_HEAP_TYPE_UPLOAD, m_cb) && pipelines(shader, outFmt);
        }

        // The picture's size; the figures are drawn larger (up to twice, up to 3840 wide) and averaged down.
        bool size(UINT w, UINT h) {
            if (m_depth && w == m_w && h == m_h) { return true; }
            m_w = w; m_h = h;
            m_ss = std::clamp(3840.0f / (float)w, 1.0f, 2.0f);
            m_hw = (UINT)((float)w * m_ss + 0.5f); m_hh = (UINT)((float)h * m_ss + 0.5f);
            for (UINT i = 0; i < kTargets; ++i) {
                const float zero[4] = {};
                if (!target(kTargetFmt[i], m_hw, m_hh, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, zero, m_rt[i])) { return false; }
                m_dev->CreateRenderTargetView(m_rt[i].Get(), nullptr, rtv(i));
                m_dev->CreateShaderResourceView(m_rt[i].Get(), nullptr, srv(kMaxTex + i));
            }
            const float none[4] = {};
            if (!target(DXGI_FORMAT_R16_FLOAT, kCoverW, kCoverH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, none, m_cover)) { return false; }
            D3D12_RESOURCE_BARRIER b = {};
            b.Transition = { m_cover.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kRead };
            m_cl->ResourceBarrier(1, &b);
            m_dev->CreateRenderTargetView(m_cover.Get(), nullptr, rtv(kTargets + 1));
            m_dev->CreateShaderResourceView(m_cover.Get(), nullptr, srv(kMaxTex + kTargets));
            const float one[4] = { 1, 0, 0, 0 };
            if (!target(DXGI_FORMAT_D32_FLOAT, m_hw, m_hh, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, one, m_depth)) { return false; }
            m_dev->CreateDepthStencilView(m_depth.Get(), nullptr, m_dsv->GetCPUDescriptorHandleForHeapStart());
            return true;
        }
        void dropTargets() { for (auto& t : m_rt) { t.Reset(); } m_cover.Reset(); m_depth.Reset(); m_shadow.Reset(); }   // nothing in flight (flush waits)

        bool load(const ScreenDesc& s, const NifModel::Files& files, const std::string& game, const std::vector<std::string>& fonts) {
            m_desc = s;
            m_figs.clear(); m_imgs.clear(); m_tex.clear(); m_texNames.clear();
            const std::uint32_t white = 0xFFFFFFFFu;
            Image w1; w1.fmt = DXGI_FORMAT_R8G8B8A8_UNORM; w1.w = w1.h = 1; w1.data = (const std::uint8_t*)&white; w1.size = 4;
            if (!texture("", w1)) { return false; }   // index 0
            Bytes b;
            Image im;
            if (s.dark <= 0.0f) {
                if (!files.read("textures\\" + s.background, b) || !parseImage(b, im)) { error = "background " + s.background; return false; }
                if (!texture("bg", im)) { return false; }
                m_bgAspect = (float)im.w / (float)im.h;
            } else if (files.read("textures\\mgexes\\loadingScreens\\Background01.dds", b) && parseImage(b, im)) {   // the blank sheet between two screens
                if (!texture("bg", im)) { return false; }
                m_bgAspect = (float)im.w / (float)im.h;
            }
            m_sheet = (UINT)m_tex.size() - 1;
            for (const ImgDesc& d : s.imgs) {
                Bytes fb;
                Image fi;
                if (!files.read("textures\\" + d.file, fb) || !parseImage(fb, fi)) { error = "image " + d.file; return false; }
                if (!texture(d.file, fi)) { return false; }
                m_imgs.push_back({ d, (UINT)m_tex.size() - 1, (float)fi.w / (float)fi.h });
            }
            static std::vector<std::string> s_fonts;   // (one thread loads screens)
            for (const std::string& f : fonts) {
                if (std::find(s_fonts.begin(), s_fonts.end(), f) != s_fonts.end()) { continue; }
                s_fonts.push_back(f);
                if (!AddFontResourceExA((game + "\\Data Files\\Fonts\\" + f).c_str(), FR_PRIVATE, nullptr)) { LOG::logline("!! [loadscreen] no font %s", f.c_str()); }
            }
            m_texts.clear();
            for (const TextDesc& d : s.texts) {
                Image white1 = w1;
                if (!texture("", white1)) { return false; }
                m_texts.push_back({ d, (UINT)m_tex.size() - 1, 0.0f, 0.0f });
                if (!d.say.empty() && !write(m_texts.back(), d.say)) { return false; }
            }
            std::vector<std::uint32_t> indices;
            UINT vertices = 0;
            NifModel::Model person;
            std::string personAnim;
            if (!s.body.empty() && !dress(s.body, files, person, personAnim)) { return false; }
            for (const FigDesc& d : s.figs) {
                Figure f;
                f.d = d;
                std::string why, kf = d.anim;
                if (d.mesh.empty()) {
                    f.model = person;
                    if (d.armed <= 0.0f) { auto& all = f.model.parts; all.erase(std::remove_if(all.begin(), all.end(), armament), all.end()); }
                    if (kf.empty()) { kf = personAnim; }
                } else {
                    if (!files.read("meshes\\" + d.mesh, b)) { error = "no mesh " + d.mesh; return false; }
                    if (!NifModel::parseMesh(b, f.model, why)) { error = d.mesh + ": " + why; return false; }
                    NifModel::Model held;
                    if (!d.weapon.empty() && !(files.read("meshes\\" + d.weapon, b) && NifModel::parseMesh(b, held, why) && NifModel::wear(f.model, 25, held))) {
                        std::printf("!! %s cannot hold %s\n", d.mesh.c_str(), d.weapon.c_str());
                    }
                }
                if (kf.empty()) {   // r\bonelord.nif -> r\xbonelord.kf, as the game does
                    const std::size_t at = d.mesh.find_last_of("\\/") + 1;
                    kf = d.mesh.substr(0, at) + "x" + d.mesh.substr(at, d.mesh.find_last_of('.') - at) + ".kf";
                }
                if (files.read("meshes\\" + kf, b)) { if (!NifModel::parseClip(b, f.clip, why)) { error = kf + ": " + why; return false; } }
                else { f.clip = f.model.own; }
                f.clip.group(d.then, f.thenStart, f.thenStop, f.thenLoops);
                if (!f.clip.group(d.group, f.start, f.stop, f.loops)) { std::printf("%s: no group '%s'\n", kf.c_str(), d.group.c_str()); for (const auto& n : f.clip.notes) { std::printf("  %.2f %s\n", n.first, n.second.c_str()); } }
                if (!f.loops && f.stop > f.start) { f.d.time = std::min(d.time, f.stop - f.start); }   // (a large time = its last pose)
                std::vector<NifModel::Xform> world;
                f.model.pose(f.clip, f.start + f.d.time, world);
                for (std::size_t i = 0; i < f.model.nodes.size() && f.root < 0; ++i) {
                    if (f.model.nodes[i].name == "bip01" || f.model.nodes[i].name == "root bone") { f.root = (int)i; f.rootAt = world[i].t; }
                }
                if (f.root < 0) { std::printf("%s: no root bone, a walk would travel\n", d.mesh.c_str()); }
                Vec3 lo{ 1e9f, 1e9f, 1e9f }, hi{ -1e9f, -1e9f, -1e9f };
                std::vector<Vec3> all;
                f.firstVertex = vertices;
                for (const NifModel::Part& p : f.model.parts) {
                    std::vector<Vec3> pos, nrm;
                    f.model.skin(p, world, pos, nrm);
                    if (!armament(p)) { for (const Vec3& v : pos) {   // (a spear must not make its bearer small)
                        lo = { std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z) };
                        hi = { std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z) };
                    } }
                    all.insert(all.end(), pos.begin(), pos.end());
                    f.firstIndex.push_back((UINT)indices.size());
                    for (std::uint16_t i : p.tris) { indices.push_back(vertices + i); }
                    vertices += (UINT)p.pos.size();
                    f.tex.push_back(modelTexture(p.texture, files));
                    if (!error.empty()) { return false; }
                }
                f.vertices = vertices - f.firstVertex;
                f.bottom = lo.z;
                f.centre = { (lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2 };
                f.height = std::max(1e-3f, d.lying > 0.0f ? std::hypot(hi.x - lo.x, hi.y - lo.y) : hi.z - lo.z);
                const M4 view = viewOf(f);
                float last = 1e9f;   // the place the front comes to last
                for (const Vec3& p : all) {
                    float at = 0.0f;
                    for (int r = 0; r < 3; ++r) { at += (r == 0 ? d.ax : r == 1 ? d.ay : d.az) * (view.m[r][0] * p.x + view.m[r][1] * p.y + view.m[r][2] * p.z + view.m[r][3]); }
                    last = std::min(last, at);
                }
                last /= std::max(1e-4f, std::sqrt(d.ax * d.ax + d.ay * d.ay + d.az * d.az));
                f.coloured = std::clamp((d.front - (last - d.soft - 0.8f * d.noise)) / std::max(1e-3f, d.front - frontEnd(d)), 0.0f, 1.0f);
                std::printf("%s: %zu parts, %u vertices, %zu tracks, group %s %.2f-%.2f s, height %.0f\n", d.mesh.c_str(), f.model.parts.size(),
                            f.vertices, f.clip.tracks.size(), d.group.c_str(), f.start, f.stop, f.height);
                m_figs.push_back(std::move(f));
            }
            if (!buffer(std::max<std::size_t>(4, indices.size() * 4), D3D12_HEAP_TYPE_UPLOAD, m_ib)
                || !buffer(std::max<std::size_t>(4, vertices * sizeof(Vertex)), D3D12_HEAP_TYPE_UPLOAD, m_vb)) { return false; }
            void* p = nullptr;
            TRY(m_ib->Map(0, nullptr, &p));
            std::memcpy(p, indices.data(), indices.size() * 4);
            m_ib->Unmap(0, nullptr);
            m_vertices = vertices;
            return true;
        }

        static constexpr float kNever = -1e9f;
        void prompt(float at) { m_promptAt = at; }   // when it came up, by record()'s clock (may be before 0); kNever = it is not there
        // The screen comes out of this picture (its used part); null = it does not. Between two pictures.
        void from(ID3D12Resource* picture, UINT usedW, UINT usedH) {
            m_from = picture;
            m_late = picture ? 0.3f : 0.0f;
            if (!picture) { return; }
            m_dev->CreateShaderResourceView(picture, nullptr, srv(kMaxTex - 1));
            const D3D12_RESOURCE_DESC d = picture->GetDesc();
            m_fromW = (float)d.Width / (float)usedW; m_fromH = (float)d.Height / (float)usedH;
        }
        void late(float s) { m_late = s; }   // the screen's own time begins this much later: what it comes out of takes nothing from it
        void blank(float v) { m_blank = v; }         // 1 = nothing but the paper (and the prompt)
        // The tips' places get this one. Between two pictures (nothing in flight); goes out with the next flush.
        bool tip(const std::string& say) {
            for (Txt& t : m_texts) { if (t.d.say.empty() && !write(t, say)) { return false; } }
            return true;
        }

        // `out` is in RENDER_TARGET before and after. `up` = seconds since the screen came up (0 = the layout's own poses, nothing drawn yet).
        bool record(ID3D12Resource* out, float up) {
            const float clock = std::max(0.0f, up - m_late);
            m_dev->CreateRenderTargetView(out, nullptr, rtv(kTargets));
            std::uint8_t* cb = nullptr;
            TRY(m_cb->Map(0, nullptr, (void**)&cb));
            const float aspect = (float)m_w / (float)m_h;
            FrameCB fr = { { (float)m_w, (float)m_h, m_ss, 1.0f }, { m_desc.inkR, m_desc.inkG, m_desc.inkB, m_desc.ink },
                           { m_desc.line, m_desc.depthEdge, m_desc.normalEdge, m_desc.lineWobble }, { 1, 1, 0, 0 } };
            coverSheet(aspect, fr.bg);
            const bool dark = m_desc.dark > 0.0f;
            const PaperCB pc = { fr, { dark ? 0.0f : m_desc.dodge, m_desc.dodgeSize, dark ? 1.0f : 0.0f, 0 }, { clock, m_desc.mist, 0, 0 } };
            static_assert(sizeof(PaperCB) <= kCbStride, "one constant slot");
            std::memcpy(cb, &pc, sizeof(pc));
            Vertex* vb = nullptr;
            TRY(m_vb->Map(0, nullptr, (void**)&vb));
            for (std::size_t i = 0; i < m_figs.size(); ++i) { pose(m_figs[i], clock, vb); fill(m_figs[i], clock, aspect, cb + (i + 1) * kCbStride); }
            if (m_figs.empty()) { std::memset(cb + kCbStride, 0, kCbStride); }   // the background reads the first figure's
            m_vb->Unmap(0, nullptr);
            m_cb->Unmap(0, nullptr);

            ID3D12DescriptorHeap* heaps[] = { m_srv.Get() };
            m_cl->SetDescriptorHeaps(1, heaps);
            m_cl->SetGraphicsRootSignature(m_root.Get());
            m_cl->SetGraphicsRootConstantBufferView(0, m_cb->GetGPUVirtualAddress());
            m_cl->SetGraphicsRootConstantBufferView(1, m_cb->GetGPUVirtualAddress() + kCbStride);
            D3D12_GPU_DESCRIPTOR_HANDLE g = m_srv->GetGPUDescriptorHandleForHeapStart();
            m_cl->SetGraphicsRootDescriptorTable(3, g);
            g.ptr += (UINT64)kMaxTex * m_srvStep;
            m_cl->SetGraphicsRootDescriptorTable(4, g);
            const D3D12_VERTEX_BUFFER_VIEW vv = { m_vb->GetGPUVirtualAddress(), m_vertices * (UINT)sizeof(Vertex), sizeof(Vertex) };
            const D3D12_INDEX_BUFFER_VIEW iv = { m_ib->GetGPUVirtualAddress(), (UINT)m_ib->GetDesc().Width, DXGI_FORMAT_R32_UINT };
            m_cl->IASetVertexBuffers(0, 1, &vv);
            m_cl->IASetIndexBuffer(&iv);
            m_cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            if (dark && !m_figs.empty() && !shadows()) { return false; }
            barrier(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            D3D12_CPU_DESCRIPTOR_HANDLE rt = rtv(0), ds = m_dsv->GetCPUDescriptorHandleForHeapStart();
            m_cl->OMSetRenderTargets(kTargets, &rt, TRUE, &ds);
            const float zero[4] = {};
            for (UINT i = 0; i < kTargets; ++i) { m_cl->ClearRenderTargetView(rtv(i), zero, 0, nullptr); }
            view(m_hw, m_hh);
            m_cl->SetPipelineState(m_psoFig.Get());
            for (std::size_t i = 0; i < m_figs.size(); ++i) {   // each figure over the ones before it, whatever its depth
                const Figure& f = m_figs[i];
                m_cl->ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
                m_cl->SetGraphicsRootConstantBufferView(1, m_cb->GetGPUVirtualAddress() + (i + 1) * kCbStride);
                drawParts(f, 0);
            }
            barrier(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            D3D12_RESOURCE_BARRIER cover = {};   // the figures' cover, small and averaged: what the pale rim spreads from
            cover.Transition = { m_cover.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, kRead, D3D12_RESOURCE_STATE_RENDER_TARGET };
            m_cl->ResourceBarrier(1, &cover);
            rt = rtv(kTargets + 1);
            m_cl->OMSetRenderTargets(1, &rt, FALSE, nullptr);
            view(kCoverW, kCoverH);
            m_cl->SetPipelineState(m_psoCover.Get());
            m_cl->DrawInstanced(3, 1, 0, 0);
            std::swap(cover.Transition.StateBefore, cover.Transition.StateAfter);
            m_cl->ResourceBarrier(1, &cover);
            rt = rtv(kTargets);
            m_cl->OMSetRenderTargets(1, &rt, FALSE, nullptr);
            view(m_w, m_h);
            m_cl->SetPipelineState(m_psoComp.Get());
            m_cl->DrawInstanced(6, 160 * 100, 0, 0);   // (CompVS's grid)
            m_cl->SetPipelineState(m_psoImg.Get());
            m_cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            for (const Img& m : m_imgs) {
                const DrawCB d = { m.tex, -1, {}, { 1, 1, 1, m.d.alpha }, { m.d.x, m.d.y, m.d.w, m.d.h > 0.0f ? m.d.h : m.d.w * aspect / m.aspect } };
                m_cl->SetGraphicsRoot32BitConstants(2, sizeof(d) / 4, &d, 0);
                m_cl->DrawInstanced(4, 1, 0, 0);
            }
            for (int last = 0; last < 2; ++last) {   // the prompt stays while everything else comes and goes
            if (last && m_blank > 0.0f && m_sheet) {
                const DrawCB d = { m_sheet, -1, {}, { 1, 1, 1, m_blank }, { -fr.bg[2] / fr.bg[0], -fr.bg[3] / fr.bg[1], 1.0f / fr.bg[0], 1.0f / fr.bg[1] } };   // as CompPS lays it
                m_cl->SetGraphicsRoot32BitConstants(2, sizeof(d) / 4, &d, 0);
                m_cl->DrawInstanced(4, 1, 0, 0);
            }
            for (const Txt& t : m_texts) {
                if (t.h <= 0.0f || (t.d.prompt > 0.0f) != (last == 1)) { continue; }
                const float pad = 0.5f * t.d.size;   // (drawText's margin)
                float alpha = t.d.alpha;
                if (t.d.prompt > 0.0f) {   // comes softly, then breathes
                    if (m_promptAt == kNever) { continue; }
                    const float s = std::max(0.0f, up - m_promptAt);
                    alpha *= std::min(1.0f, s / 0.5f) * (0.82f + 0.18f * std::cos(1.8f * s));
                }
                const float x = t.d.mid > 0.0f ? t.d.x - 0.5f * t.w / aspect : t.d.x - pad / aspect;
                const DrawCB d = { t.tex, -1, {}, { 1, 1, 1, alpha }, { x, t.d.y - pad, t.w / aspect, t.h } };
                m_cl->SetGraphicsRoot32BitConstants(2, sizeof(d) / 4, &d, 0);
                m_cl->DrawInstanced(4, 1, 0, 0);
            }
            }
            constexpr float kFrom = 0.45f;   // seconds; short, the load may be over soon
            if (m_from && up < kFrom) {
                const DrawCB d = { kMaxTex - 1, -1, {}, { up / kFrom, 0, 0, 1 }, { 0, 0, m_fromW, m_fromH } };
                m_cl->SetPipelineState(m_psoTurn.Get());
                m_cl->SetGraphicsRoot32BitConstants(2, sizeof(d) / 4, &d, 0);
                m_cl->DrawInstanced(4, 1, 0, 0);
            }
            return true;
        }

        void drawParts(const Figure& f, UINT light) {
            for (std::size_t p = 0; p < f.model.parts.size(); ++p) {
                const NifModel::Part& part = f.model.parts[p];
                const DrawCB d = { f.tex[p], part.alphaRef, { light, 0 }, { part.diffuse[0], part.diffuse[1], part.diffuse[2], 1 }, {} };
                m_cl->SetGraphicsRoot32BitConstants(2, sizeof(d) / 4, &d, 0);
                m_cl->DrawIndexedInstanced((UINT)part.tris.size(), 1, f.firstIndex[p], 0, 0);
            }
        }
        void shadowView(ID3D12Resource* r) {
            D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
            sd.Format = DXGI_FORMAT_R32_FLOAT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            m_dev->CreateShaderResourceView(r, &sd, srv(kMaxTex + kTargets + 1));
        }
        // The first figure as each of the two lights sees it (the dark stage has one figure).
        bool shadows() {
            D3D12_CPU_DESCRIPTOR_HANDLE ds = m_dsv->GetCPUDescriptorHandleForHeapStart();
            ds.ptr += m_dsvStep;
            if (!m_shadow) {
                const float one[4] = { 1, 0, 0, 0 };
                if (!target(DXGI_FORMAT_R32_TYPELESS, 2 * kShadow, kShadow, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, one, m_shadow)) { return false; }
                D3D12_DEPTH_STENCIL_VIEW_DESC dd = {};
                dd.Format = DXGI_FORMAT_D32_FLOAT; dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
                m_dev->CreateDepthStencilView(m_shadow.Get(), &dd, ds);
                shadowView(m_shadow.Get());
            } else {
                D3D12_RESOURCE_BARRIER b = {};
                b.Transition = { m_shadow.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE };
                m_cl->ResourceBarrier(1, &b);
            }
            m_cl->OMSetRenderTargets(0, nullptr, FALSE, &ds);
            m_cl->ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
            m_cl->SetPipelineState(m_psoShadow.Get());
            m_cl->SetGraphicsRootConstantBufferView(1, m_cb->GetGPUVirtualAddress() + kCbStride);
            for (UINT i = 0; i < 2; ++i) {
                const D3D12_VIEWPORT vp = { (float)(i * kShadow), 0, (float)kShadow, (float)kShadow, 0, 1 };
                const D3D12_RECT sc = { (LONG)(i * kShadow), 0, (LONG)((i + 1) * kShadow), (LONG)kShadow };
                m_cl->RSSetViewports(1, &vp);
                m_cl->RSSetScissorRects(1, &sc);
                drawParts(m_figs[0], i);
            }
            D3D12_RESOURCE_BARRIER b = {};
            b.Transition = { m_shadow.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE };
            m_cl->ResourceBarrier(1, &b);
            return true;
        }

        // The main menu's vista as a drawing (loadscreen.h InkFrame), into the caller's own list.
        bool paper(const std::string& path) {
            Bytes b;
            Image im;
            if (!readFile(path, b) || !parseImage(b, im)) { error = "paper " + path; return false; }
            m_bgAspect = (float)im.w / (float)im.h;
            return texture("paper", im);
        }
        bool vista(ID3D12GraphicsCommandList* cl, const LoadScreen::InkFrame& f) {
            const D3D12_RESOURCE_DESC pd = f.picture->GetDesc();
            if (!m_copy || m_copy->GetDesc().Width != pd.Width || m_copy->GetDesc().Height != pd.Height) {
                m_copy.Reset();
                D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
                D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, pd.Width, pd.Height, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, { 1, 0 } };
                TRY(m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, kRead, nullptr, IID_PPV_ARGS(&m_copy)));
                m_dev->CreateShaderResourceView(m_copy.Get(), nullptr, srv(kMaxTex));
                m_vistaDepth = nullptr;
            }
            if (m_vistaDepth != f.depth) {
                D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
                sd.Format = DXGI_FORMAT_R32_FLOAT; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                sd.Texture2D.MipLevels = 1;
                m_dev->CreateShaderResourceView(f.depth, &sd, srv(kMaxTex + 1));
                m_dev->CreateShaderResourceView(m_copy.Get(), nullptr, srv(kMaxTex + 2));
                m_vistaDepth = f.depth;
            }
            const UINT at = (UINT)(m_vistaN++ % 8u);
            std::uint8_t* cb = nullptr;
            TRY(m_cb->Map(0, nullptr, (void**)&cb));
            struct { FrameCB fr; float size[4], vista[16]; } v = {};
            const float aspect = (float)f.width / (float)f.height;
            v.fr = { { (float)f.width, (float)f.height, 1.0f, 0.0f }, { 0.10f, 0.10f, 0.05f, 1.0f }, {}, { 1, 1, 0, 0 } };
            coverSheet(aspect, v.fr.bg);
            const D3D12_RESOURCE_DESC dd = f.depth->GetDesc();
            v.size[0] = f.depthU * (float)dd.Width; v.size[1] = f.depthV * (float)dd.Height;
            std::memcpy(v.vista, f.vista, sizeof v.vista);
            static_assert(sizeof(v) <= kCbStride, "the vista's constants fit one slot");
            std::memcpy(cb + at * kCbStride, &v, sizeof v);
            m_cb->Unmap(0, nullptr);

            D3D12_RESOURCE_BARRIER b[2] = {};
            b[0].Transition = { f.picture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE };
            b[1].Transition = { m_copy.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, kRead, D3D12_RESOURCE_STATE_COPY_DEST };
            cl->ResourceBarrier(2, b);
            cl->CopyResource(m_copy.Get(), f.picture);
            for (auto& x : b) { std::swap(x.Transition.StateBefore, x.Transition.StateAfter); }
            cl->ResourceBarrier(2, b);

            ID3D12DescriptorHeap* heaps[] = { m_srv.Get() };
            cl->SetDescriptorHeaps(1, heaps);
            cl->SetGraphicsRootSignature(m_root.Get());
            cl->SetGraphicsRootConstantBufferView(0, m_cb->GetGPUVirtualAddress() + at * kCbStride);
            D3D12_GPU_DESCRIPTOR_HANDLE g = m_srv->GetGPUDescriptorHandleForHeapStart();
            cl->SetGraphicsRootDescriptorTable(3, g);
            g.ptr += (UINT64)kMaxTex * m_srvStep;
            cl->SetGraphicsRootDescriptorTable(4, g);
            m_dev->CreateRenderTargetView(f.picture, nullptr, rtv(kTargets));
            D3D12_CPU_DESCRIPTOR_HANDLE rt = rtv(kTargets);
            cl->OMSetRenderTargets(1, &rt, FALSE, nullptr);
            const D3D12_VIEWPORT vp = { 0, 0, (float)f.width, (float)f.height, 0, 1 };
            const D3D12_RECT sc = { 0, 0, (LONG)f.width, (LONG)f.height };
            cl->RSSetViewports(1, &vp);
            cl->RSSetScissorRects(1, &sc);
            cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cl->SetPipelineState(m_psoVista.Get());
            cl->DrawInstanced(3, 1, 0, 0);
            return true;
        }

        // Runs what was recorded and waits for it.
        bool flush() {
            TRY(m_cl->Close());
            ID3D12CommandList* l[] = { m_cl.Get() };
            m_queue->ExecuteCommandLists(1, l);
            TRY(m_queue->Signal(m_fence.Get(), ++m_value));
            if (m_fence->GetCompletedValue() < m_value) {
                HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                m_fence->SetEventOnCompletion(m_value, e);
                WaitForSingleObject(e, INFINITE);
                CloseHandle(e);
            }
            m_staging.clear();
            TRY(m_alloc->Reset());
            TRY(m_cl->Reset(m_alloc.Get(), nullptr));
            return true;
        }
        ID3D12GraphicsCommandList* list() { return m_cl.Get(); }
        ID3D12CommandQueue* queue() { return m_queue.Get(); }
        // Another order than last time's. Returns it: the first figure to wake, the second...
        std::string shuffleWakes(std::mt19937& dice) {
            std::vector<std::size_t> who;
            std::vector<float> now;
            for (std::size_t i = 0; i < m_figs.size(); ++i) { if (m_figs[i].d.wake >= 0) { who.push_back(i); now.push_back(m_figs[i].d.wake); } }
            if (m_desc.shuffle <= 0 || who.size() < 2) { return {}; }
            std::vector<float> then = now;
            for (int tries = 0; tries < 20 && then == now; ++tries) { std::shuffle(then.begin(), then.end(), dice); }
            for (std::size_t i = 0; i < who.size(); ++i) { m_figs[who[i]].d.wake = then[i]; }
            std::sort(who.begin(), who.end(), [&](std::size_t a, std::size_t b) { return m_figs[a].d.wake < m_figs[b].d.wake; });
            std::string said;
            for (std::size_t i : who) { said += (said.empty() ? "" : ", ") + std::to_string(i + 1); }
            return said;
        }
        void look(const ScreenDesc& s) {   // new values for the same figures; what is loaded stays
            m_desc = s;
            for (std::size_t i = 0; i < m_figs.size() && i < s.figs.size(); ++i) { m_figs[i].d = s.figs[i]; }
        }

        bool target(DXGI_FORMAT fmt, UINT w, UINT h, D3D12_RESOURCE_FLAGS flags, const float* clear, ComPtr<ID3D12Resource>& out) {
            const bool depth = flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, fmt, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, flags };
            D3D12_CLEAR_VALUE cv = { depth ? DXGI_FORMAT_D32_FLOAT : fmt, {} };
            if (depth) { cv.DepthStencil.Depth = clear[0]; } else { std::memcpy(cv.Color, clear, 16); }
            TRY(m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                               depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &cv, IID_PPV_ARGS(out.ReleaseAndGetAddressOf())));
            return true;
        }
        bool buffer(UINT64 size, D3D12_HEAP_TYPE type, ComPtr<ID3D12Resource>& out) {
            D3D12_HEAP_PROPERTIES hp = { type };
            D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
            TRY(m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                               type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, IID_PPV_ARGS(out.ReleaseAndGetAddressOf())));
            return true;
        }

    private:
        struct Img { ImgDesc d; UINT tex; float aspect; };
        struct Txt { TextDesc d; UINT tex; float w, h; };   // size in screen heights, 0 = nothing written

        D3D12_CPU_DESCRIPTOR_HANDLE srv(UINT i) { auto h = m_srv->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * m_srvStep; return h; }
        D3D12_CPU_DESCRIPTOR_HANDLE rtv(UINT i) { auto h = m_rtv->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * m_rtvStep; return h; }
        void view(UINT w, UINT h) {
            const D3D12_VIEWPORT v = { 0, 0, (float)w, (float)h, 0, 1 };
            const D3D12_RECT r = { 0, 0, (LONG)w, (LONG)h };
            m_cl->RSSetViewports(1, &v);
            m_cl->RSSetScissorRects(1, &r);
        }
        void barrier(D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
            D3D12_RESOURCE_BARRIER b[kTargets] = {};
            for (UINT i = 0; i < kTargets; ++i) { b[i].Transition = { m_rt[i].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to }; }
            m_cl->ResourceBarrier(kTargets, b);
        }

        void pose(const Figure& f, float clock, Vertex* vb) const {
            const auto inGroup = [](float start, float stop, bool loops, float t) {   // round the loop, or hold the last frame
                const float n = stop - start;
                return n <= 0 ? start + t : start + (loops ? std::fmod(t, n) : std::min(t, n));
            };
            const float moved = std::max(0.0f, clock - movesAt(f)), since = f.d.wake >= 0 ? moved : 0.0f, w = std::max(1e-3f, f.d.waking * tune(tWaking));
            const float u = std::min(1.0f, since / w), mix = u * u * (3 - 2 * u), run = moved < 0.8f ? moved * moved / 1.6f : moved - 0.4f;   // from rest
            // Both keep moving through the blend: the held pose at its own rate, the new one speeding up with the blend.
            const float held = inGroup(f.start, f.stop, f.loops, f.d.time + f.d.rate * tune(tRate) * run);
            const float eased = since < w ? w * (u * u * u - 0.5f * u * u * u * u) : since - 0.5f * w;
            std::vector<NifModel::Xform> world;
            f.model.pose(f.clip, held, world, inGroup(f.thenStart, f.thenStop, f.thenLoops, eased), f.thenStop > f.thenStart ? mix : 0.0f);
            if (f.root >= 0) {
                const float dx = world[(std::size_t)f.root].t.x - f.rootAt.x, dy = world[(std::size_t)f.root].t.y - f.rootAt.y;
                for (NifModel::Xform& w : world) { w.t.x -= dx; w.t.y -= dy; }
            }
            Vertex* v = vb + f.firstVertex;
            std::vector<Vec3> pos, nrm;
            for (const NifModel::Part& p : f.model.parts) {
                f.model.skin(p, world, pos, nrm);
                for (std::size_t i = 0; i < pos.size(); ++i, ++v) {
                    *v = { { pos[i].x, pos[i].y, pos[i].z }, { nrm[i].x, nrm[i].y, nrm[i].z }, { p.uv[2 * i], p.uv[2 * i + 1] }, { p.pos[i].x, p.pos[i].y, p.pos[i].z } };
                }
            }
        }
        static float wakes(const FigDesc& d) { return std::max(0.0f, d.wake + tune(tWakeAt)); }
        static float awake(const FigDesc& d, float clock) {   // 0 = as the layout has it, 1 = all in colour
            return d.wake < 0 ? 0.0f : std::clamp((clock - wakes(d)) / std::max(1e-3f, d.waking * tune(tWaking)), 0.0f, 1.0f);
        }
        static float frontEnd(const FigDesc& d) { return std::min(d.front, -(0.9f + d.noise + d.soft)); }
        // The pen: the figures in ink in tInk seconds, the left ones a little earlier; what has colour from the start gets it from tColourAt on.
        static float drawn(const FigDesc& d, float clock, float from, float takes) {
            const float s = clock - 0.1f * d.x - from;
            return s <= 0.0f ? 0.0f : std::min(1.0f, tune(tHead) + s / takes);
        }
        // Nothing moves before its colour is there (the dark stage has no ink: at once).
        float movesAt(const Figure& f) const {
            const FigDesc& d = f.d;
            if (m_desc.dark > 0.0f) { return d.wake >= 0 ? wakes(d) : d.hold * tune(tHold); }
            return std::max(d.wake >= 0 ? wakes(d) + d.waking * tune(tWaking) * f.coloured : d.hold * tune(tHold), 0.1f * d.x + tune(tColourAt) + (1.0f - tune(tHead)) * tune(tColour));
        }
        static M4 viewOf(const Figure& f) {
            const FigDesc& d = f.d;
            const float k = 1.0f / f.height;
            M4 base;   // the model faces +y with z up; the figure's view has x right, y up, z to the eye
            base.m[0][0] = -k; base.m[1][2] = k; base.m[2][1] = k; base.m[3][3] = 1;
            base.m[0][3] = k * f.centre.x; base.m[1][3] = -k * f.centre.z; base.m[2][3] = -k * f.centre.y;
            return mul(rot(2, d.roll), mul(rot(0, d.pitch), mul(rot(1, d.yaw), base)));
        }
        void fill(const Figure& f, float clock, float aspect, std::uint8_t* at) const {
            const FigDesc& d = f.d;
            const float k = 1.0f / f.height;
            FigureCB c = {};
            c.view = viewOf(f);
            const float eye = 3.4f, n = 0.3f, fr = eye + 6.0f, a = fr / (fr - n), b = -n * fr / (fr - n);
            M4 p;   // w = eye - z
            p.m[0][0] = 2 * d.h * eye / aspect; p.m[1][1] = 2 * d.h * eye;
            p.m[0][2] = -(2 * d.x - 1); p.m[0][3] = (2 * d.x - 1) * eye;
            p.m[1][2] = -(1 - 2 * d.y); p.m[1][3] = (1 - 2 * d.y) * eye;
            p.m[2][2] = -a; p.m[2][3] = a * eye + b;
            p.m[3][2] = -1; p.m[3][3] = eye;
            c.clip = mul(p, c.view);
            const float al = std::max(1e-4f, std::sqrt(d.ax * d.ax + d.ay * d.ay + d.az * d.az));
            // The front runs from where the layout has it to behind the whole figure.
            const float front = d.front + awake(d, clock) * (frontEnd(d) - d.front);
            // The dark stage's first light: from the side to its place, unsteady like a flame.
            const float lit = std::clamp((clock - d.dawn) / std::max(1e-3f, d.dawning), 0.0f, 1.0f), up = lit * lit * (3 - 2 * lit), side = d.lx < 0 ? -1.0f : 1.0f;
            const float flame = (0.7f + 0.3f * up) * (1.0f + 0.035f * std::sin(clock * 7.3f) * std::sin(clock * 3.1f + 1.0f) + 0.02f * std::sin(clock * 13.7f + 2.0f));
            const float key[3] = { d.lx + (1 - up) * side * 0.3f, d.ly + (1 - up) * 0.15f, d.lz - (1 - up) * 0.25f };
            // Whoever lies has ground under them: its plane in the figure's view space, and how a place on the screen becomes a ray to it.
            const float un = 1.0f / k, nx = un * c.view.m[0][2], ny = un * c.view.m[1][2], nz = un * c.view.m[2][2], at0 = k * (f.bottom - f.centre.z);
            const float v[12][4] = { { front, std::max(1e-3f, d.soft), d.noise, d.noiseSize }, { d.ax / al, d.ay / al, d.az / al, d.seed * 13.7f },
                                    { d.fade0, d.fade1, d.fadeNoise, drawn(d, clock, 0.0f, tune(tInk)) }, { d.hatch, d.dark, d.wobble, drawn(d, clock, tune(tColourAt), tune(tColour)) }, { key[0], key[1], key[2], d.light },
                                    { d.ambient, d.contrast, d.spec, d.sat }, { d.pen, d.fine, d.wide, d.bright },
                                    { d.lr * flame, d.lg * flame, d.lb * flame, m_desc.dark }, { d.sx, d.sy, d.sz, 1.0f / (float)kShadow },
                                    { d.sr * d.second, d.sg * d.second, d.sb * d.second, d.lying },
                                    { nx, ny, nz, at0 }, { 1.0f / p.m[0][0], 1.0f / p.m[1][1], 2 * d.x - 1, 1 - 2 * d.y } };
            std::memcpy(c.front, v, sizeof(v));
            const float pen[8] = { std::round(tune(tHands)), tune(tTurns), tune(tSlant) * 0.01745329f, tune(tFill), tune(tThick), tune(tSoft), tune(tShaky), tune(tApart) };
            std::memcpy(c.stroke, pen, sizeof(pen));
            static_assert(sizeof(FigureCB) <= kCbStride, "one figure per constant slot");
            std::memcpy(at, &c, sizeof(c));
        }

        static bool armament(const NifModel::Part& p) { return p.slot == 10 || p.slot == 25; }
        // A piece that cannot be read is left out: a person without a belt is still that person.
        bool dress(const std::string& body, const NifModel::Files& files, NifModel::Model& out, std::string& anim) {
            std::vector<std::string> list;
            for (std::size_t p = 0; p <= body.size();) {
                const std::size_t e = std::min(body.find('|', p), body.size());
                list.push_back(body.substr(p, e - p));
                p = e + 1;
            }
            Bytes b;
            std::string why;
            if (list.size() < 3 || !files.read("meshes\\" + list[0], b) || (!NifModel::parseMesh(b, out, why) && out.nodes.empty())) { error = "no skeleton " + list[0] + " " + why; return false; }
            out.parts.clear();   // (its own shapes, if any, only show where everything goes)
            anim = list[1];
            std::map<std::string, NifModel::Model> read;   // skins and shirts serve many places
            for (std::size_t i = 2; i < list.size(); ++i) {
                const std::string mesh = list[i].substr(std::min(list[i].find(':'), list[i].size() - 1) + 1);
                const auto [it, fresh] = read.try_emplace(mesh);
                if (fresh && (!files.read("meshes\\" + mesh, b) || !NifModel::parseMesh(b, it->second, why))) { std::printf("!! piece %s: %s\n", mesh.c_str(), why.c_str()); }
                if (!NifModel::wear(out, std::atoi(list[i].c_str()), it->second)) { std::printf("!! piece %s has no place\n", list[i].c_str()); }
            }
            if (out.parts.empty()) { error = "nobody in " + body; return false; }
            return true;
        }

        UINT modelTexture(const std::string& name, const NifModel::Files& files) {
            if (name.empty()) { return 0; }
            for (std::size_t i = 0; i < m_texNames.size(); ++i) { if (m_texNames[i] == name) { return (UINT)i; } }
            Bytes b;
            Image im;
            const std::size_t dot = name.find_last_of('.');
            if (!(files.read(name.substr(0, dot) + ".dds", b) || files.read(name, b)) || !parseImage(b, im)) {
                std::printf("texture %s: not found or unknown format, drawn white\n", name.c_str());
                return 0;
            }
            return texture(name, im) ? (UINT)m_tex.size() - 1 : 0;
        }
        bool write(Txt& t, const std::string& say) {
            TextDesc d = t.d;
            Image im;
            t.h = 0.0f;
            if (say.empty()) { return true; }
            for (int go = 0;; ++go) {
                const int letter = std::max(16, (int)(d.size * 1800.0f));   // sharp up to 1800 lines, no mips needed down to 900
                im = Image();
                if (!drawText(d, say, letter, im)) { error = "text " + say + " " + error; return false; }
                t.h = (float)im.h / (float)letter * d.size; t.w = (float)im.w / (float)letter * d.size;
                const float over = (t.h - d.size) / std::max(d.tall, 0.01f);   // (a letter's height of the picture is margin)
                if (d.tall <= 0.0f || over <= 1.0f || go == 5) { break; }
                d.size *= std::clamp(1.0f / std::sqrt(over), 0.85f, 0.97f);
            }
            if (!texture("", im, t.tex)) { error = "text " + say + " " + error; return false; }
            return true;
        }
        bool texture(const std::string& name, const Image& im, UINT at = ~0u) {   // `at` = in the place of an earlier one
            if (at == ~0u && m_tex.size() >= kMaxTex - 1) { error = "too many textures"; return false; }
            ComPtr<ID3D12Resource> t, up;
            D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, im.w, im.h, 1, (UINT16)im.mips, im.fmt, { 1, 0 } };
            TRY(m_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&t)));
            std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(im.mips);
            std::vector<UINT> rows(im.mips);
            std::vector<UINT64> rowBytes(im.mips);
            UINT64 total = 0;
            m_dev->GetCopyableFootprints(&rd, 0, im.mips, 0, fp.data(), rows.data(), rowBytes.data(), &total);
            if (!buffer(total, D3D12_HEAP_TYPE_UPLOAD, up)) { return false; }
            std::uint8_t* p = nullptr;
            TRY(up->Map(0, nullptr, (void**)&p));
            const std::uint8_t* src = im.data;
            UINT mips = 0;
            for (; mips < im.mips && (std::size_t)(src - im.data) + rows[mips] * rowBytes[mips] <= im.size; ++mips) {
                for (UINT r = 0; r < rows[mips]; ++r) { std::memcpy(p + fp[mips].Offset + (UINT64)r * fp[mips].Footprint.RowPitch, src, (size_t)rowBytes[mips]); src += rowBytes[mips]; }
                const D3D12_TEXTURE_COPY_LOCATION to = { t.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { {} } };
                D3D12_TEXTURE_COPY_LOCATION d = to, s = { up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, { fp[mips] } };
                d.SubresourceIndex = mips;
                m_cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
            }
            up->Unmap(0, nullptr);
            if (!mips) { error = "texture " + name + ": the file is too short"; return false; }
            D3D12_RESOURCE_BARRIER b = {};
            b.Transition = { t.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE };
            m_cl->ResourceBarrier(1, &b);
            D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
            sd.Format = im.fmt; sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = mips;
            m_dev->CreateShaderResourceView(t.Get(), &sd, srv(at == ~0u ? (UINT)m_tex.size() : at));
            m_staging.push_back(up);
            if (at == ~0u) { m_tex.push_back(t); m_texNames.push_back(name); } else { std::swap(m_tex[at], t); m_staging.push_back(t); }
            return true;
        }

        bool pipelines(const std::string& path, DXGI_FORMAT outFmt) {
            Bytes src;
            if (!readFile(path, src)) { error = "cannot read " + path; return false; }
            HMODULE dc = LoadLibraryA("d3dcompiler_47.dll"), dd = GetModuleHandleA("d3d12.dll");
            const auto compile = dc ? (pD3DCompile)GetProcAddress(dc, "D3DCompile") : nullptr;
            const auto serialize = dd ? (PFN_D3D12_SERIALIZE_ROOT_SIGNATURE)GetProcAddress(dd, "D3D12SerializeRootSignature") : nullptr;
            if (!compile || !serialize) { error = "no d3dcompiler_47.dll"; return false; }
            auto shader = [&](const char* entry, const char* model, ComPtr<ID3DBlob>& out) {
                ComPtr<ID3DBlob> msg;
                const HRESULT hr = compile(src.data(), src.size(), path.c_str(), nullptr, nullptr, entry, model,
                                           D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &out, &msg);
                if (FAILED(hr)) { error = std::string(entry) + ": " + (msg ? (const char*)msg->GetBufferPointer() : "compile failed"); }
                return SUCCEEDED(hr);
            };
            ComPtr<ID3DBlob> figV, figP, fullV, compV, compP, imgV, imgP, turnP, vistaV, vistaP, coverP, shadowV, shadowP;
            if (!shader("FigVS", "vs_5_1", figV) || !shader("FigPS", "ps_5_1", figP) || !shader("FullVS", "vs_5_1", fullV)
                || !shader("CompVS", "vs_5_1", compV) || !shader("CompPS", "ps_5_1", compP) || !shader("ImgVS", "vs_5_1", imgV) || !shader("ImgPS", "ps_5_1", imgP) || !shader("TurnPS", "ps_5_1", turnP)
                || !shader("VistaVS", "vs_5_1", vistaV) || !shader("VistaPS", "ps_5_1", vistaP) || !shader("CoverPS", "ps_5_1", coverP)
                || !shader("ShadowVS", "vs_5_1", shadowV) || !shader("ShadowPS", "ps_5_1", shadowP)) { return false; }

            const D3D12_DESCRIPTOR_RANGE all = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kMaxTex, 0, 1, 0 }, rts = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kViews, 0, 2, 0 };
            D3D12_ROOT_PARAMETER p[5] = {};
            p[0].ParameterType = p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
            p[1].Descriptor.ShaderRegister = 1;
            p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            p[2].Constants = { 2, 0, sizeof(DrawCB) / 4 };
            p[3].ParameterType = p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            p[3].DescriptorTable = { 1, &all };
            p[4].DescriptorTable = { 1, &rts };
            D3D12_STATIC_SAMPLER_DESC sm[2] = {};
            for (UINT i = 0; i < 2; ++i) {
                sm[i].Filter = D3D12_FILTER_ANISOTROPIC; sm[i].MaxAnisotropy = 8; sm[i].MaxLOD = D3D12_FLOAT32_MAX; sm[i].ShaderRegister = i;
                sm[i].AddressU = sm[i].AddressV = sm[i].AddressW = i ? D3D12_TEXTURE_ADDRESS_MODE_CLAMP : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
            }
            const D3D12_ROOT_SIGNATURE_DESC rs = { 5, p, 2, sm, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
            ComPtr<ID3DBlob> blob, msg;
            TRY(serialize(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &msg));
            TRY(m_dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&m_root)));

            const D3D12_INPUT_ELEMENT_DESC in[] = {
                { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
                { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
                { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
                { "TEXCOORD", 1, DXGI_FORMAT_R32G32B32_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            };
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
            d.pRootSignature = m_root.Get();
            d.VS = { figV->GetBufferPointer(), figV->GetBufferSize() };
            d.PS = { figP->GetBufferPointer(), figP->GetBufferSize() };
            for (auto& b : d.BlendState.RenderTarget) { b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL; }
            d.SampleMask = UINT_MAX;
            d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            d.RasterizerState.DepthClipEnable = TRUE;
            d.DepthStencilState.DepthEnable = TRUE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
            d.InputLayout = { in, 4 };
            d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            d.NumRenderTargets = kTargets;
            for (UINT i = 0; i < kTargets; ++i) { d.RTVFormats[i] = kTargetFmt[i]; }
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            d.SampleDesc.Count = 1;
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoFig)));
            {
                D3D12_GRAPHICS_PIPELINE_STATE_DESC s = d;
                s.VS = { shadowV->GetBufferPointer(), shadowV->GetBufferSize() };
                s.PS = { shadowP->GetBufferPointer(), shadowP->GetBufferSize() };
                s.NumRenderTargets = 0;
                for (auto& f : s.RTVFormats) { f = DXGI_FORMAT_UNKNOWN; }
                s.RasterizerState.SlopeScaledDepthBias = 2.0f;
                TRY(m_dev->CreateGraphicsPipelineState(&s, IID_PPV_ARGS(&m_psoShadow)));
            }
            d.VS = { compV->GetBufferPointer(), compV->GetBufferSize() };
            d.PS = { compP->GetBufferPointer(), compP->GetBufferSize() };
            d.InputLayout = {};
            d.DepthStencilState = {};
            d.DSVFormat = DXGI_FORMAT_UNKNOWN;
            d.NumRenderTargets = 1;
            d.RTVFormats[0] = outFmt; d.RTVFormats[1] = d.RTVFormats[2] = DXGI_FORMAT_UNKNOWN;
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoComp)));
            d.VS = { fullV->GetBufferPointer(), fullV->GetBufferSize() };
            d.PS = { coverP->GetBufferPointer(), coverP->GetBufferSize() };
            d.RTVFormats[0] = DXGI_FORMAT_R16_FLOAT;
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoCover)));
            d.RTVFormats[0] = outFmt;
            d.VS = { vistaV->GetBufferPointer(), vistaV->GetBufferSize() };
            d.PS = { vistaP->GetBufferPointer(), vistaP->GetBufferSize() };
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoVista)));
            d.VS = { imgV->GetBufferPointer(), imgV->GetBufferSize() };
            d.PS = { imgP->GetBufferPointer(), imgP->GetBufferSize() };
            auto& bl = d.BlendState.RenderTarget[0];
            bl.BlendEnable = TRUE;
            bl.SrcBlend = D3D12_BLEND_SRC_ALPHA; bl.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; bl.BlendOp = D3D12_BLEND_OP_ADD;
            bl.SrcBlendAlpha = D3D12_BLEND_ZERO; bl.DestBlendAlpha = D3D12_BLEND_ONE; bl.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoImg)));
            d.PS = { turnP->GetBufferPointer(), turnP->GetBufferSize() };
            TRY(m_dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&m_psoTurn)));
            return true;
        }

        ID3D12Device* m_dev = nullptr;
        float m_ss = 1.0f;
        UINT m_w = 0, m_h = 0, m_hw = 0, m_hh = 0, m_srvStep = 0, m_rtvStep = 0, m_dsvStep = 0, m_vertices = 0;
        UINT64 m_value = 0;
        float m_bgAspect = 1.0f;
        // The sheet over the whole screen: drawn a little wider or narrower (its burnt edges stay in view), the rest cut off.
        void coverSheet(float aspect, float (&bg)[4]) const {
            const float a = aspect / std::clamp(aspect / m_bgAspect, 1.0f / 1.35f, 1.12f);
            if (a > m_bgAspect) { bg[1] = m_bgAspect / a; bg[3] = 0.5f - 0.5f * bg[1]; }
            else { bg[0] = a / m_bgAspect; bg[2] = 0.5f - 0.5f * bg[0]; }
        }
        ScreenDesc m_desc;
        std::vector<Figure> m_figs;
        std::vector<Img> m_imgs;
        float m_promptAt = kNever, m_blank = 0.0f;
        UINT m_sheet = 0;
        ID3D12Resource* m_from = nullptr;
        float m_fromW = 1.0f, m_fromH = 1.0f, m_late = 0.0f;
        std::vector<Txt> m_texts;
        std::vector<ComPtr<ID3D12Resource>> m_tex, m_staging;
        std::vector<std::string> m_texNames;
        ComPtr<ID3D12CommandQueue> m_queue;
        ComPtr<ID3D12CommandAllocator> m_alloc;
        ComPtr<ID3D12GraphicsCommandList> m_cl;
        ComPtr<ID3D12Fence> m_fence;
        ComPtr<ID3D12DescriptorHeap> m_srv, m_rtv, m_dsv;
        ComPtr<ID3D12Resource> m_rt[kTargets], m_cover, m_depth, m_shadow, m_cb, m_vb, m_ib;
        ComPtr<ID3D12RootSignature> m_root;
        ComPtr<ID3D12PipelineState> m_psoFig, m_psoComp, m_psoImg, m_psoTurn, m_psoVista, m_psoCover, m_psoShadow;
        ComPtr<ID3D12Resource> m_copy;       // the vista: the picture it is drawn from
        ID3D12Resource* m_vistaDepth = nullptr;
        UINT64 m_vistaN = 0;
    };
}

namespace LoadScreen {
    int offline(int argc, char** argv) {
        if (argc < 7) { std::printf("--loadscreen <game dir> <shader> <layout> <screen> <out.tga> [w h] [key=value ...]\n"); return 2; }
        const std::string game = argv[2], shader = argv[3], layout = argv[4], screen = argv[5], outPath = argv[6];
        readTune(game + "\\" XES_DIR "loadscreens\\pen.txt");
        UINT w = 1920, h = 1080;
        int next = 7;
        if (argc > 8 && !std::strchr(argv[7], '=')) { w = (UINT)std::atoi(argv[7]); h = (UINT)std::atoi(argv[8]); next = 9; }
        ScreenDesc s;
        std::string error;
        std::vector<std::string> fonts;
        if (!readLayout(layout, screen, s, fonts, error)) { std::printf("!! %s\n", error.c_str()); return 1; }
        float clock = 0.0f;
        std::string tip;
        bool debug = false;
        int timing = 0, dice = 0;
        float prompt = Renderer::kNever, blank = 0.0f;
        for (; next < argc; ++next) {
            for (const auto& kv : pairs(argv[next])) {
                if (kv.first == "clock") { clock = (float)std::atof(kv.second.c_str()); continue; }
                if (kv.first == "timing") { timing = std::atoi(kv.second.c_str()); continue; }
                if (kv.first == "dice") { dice = std::atoi(kv.second.c_str()); continue; }
                if (kv.first == "tip") { tip = kv.second; continue; }
                if (kv.first == "prompt") { prompt = (float)std::atof(kv.second.c_str()); continue; }
                if (kv.first == "blank") { blank = (float)std::atof(kv.second.c_str()); continue; }
                if (kv.first == "debug") { debug = kv.second != "0"; continue; }
                if (kv.first.rfind("pen.", 0) == 0) { for (Tune& t : g_tune) { if (kv.first.substr(4) == t.key) { t.v = (float)std::atof(kv.second.c_str()); } } continue; }
                bool used = set(s, kv.first, kv.second);
                for (FigDesc& f : s.figs) { used |= set(f, kv.first, kv.second); }
                if (!used) { std::printf("!! unknown key %s\n", kv.first.c_str()); return 2; }
            }
        }
        HMODULE dll = LoadLibraryA("d3d12.dll");
        const auto create = dll ? (PFN_D3D12_CREATE_DEVICE)GetProcAddress(dll, "D3D12CreateDevice") : nullptr;
        const auto getDebug = dll ? (PFN_D3D12_GET_DEBUG_INTERFACE)GetProcAddress(dll, "D3D12GetDebugInterface") : nullptr;
        ComPtr<ID3D12Debug> dbg;
        if (debug && getDebug && SUCCEEDED(getDebug(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); }
        ComPtr<ID3D12Device> dev;
        if (!create || FAILED(create(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) { std::printf("!! no D3D12 device\n"); return 1; }
        if (debug) { ComPtr<ID3D12InfoQueue> iq; std::printf("debug layer %s\n", SUCCEEDED(dev.As(&iq)) ? "on" : "OFF"); }
        const auto t0 = GetTickCount64();
        NifModel::Files files(game);
        const auto t1 = GetTickCount64();
        auto r = std::make_unique<Renderer>();
        ComPtr<ID3D12Resource> out, back;
        const float zero[4] = {};
        const DXGI_FORMAT fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
        bool ok = r->init(dev.Get(), shader, fmt) && r->size(w, h) && r->target(fmt, w, h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, zero, out);
        const auto t2 = GetTickCount64();
        ok = ok && r->load(s, files, game, fonts) && r->tip(tip);
        r->prompt(prompt);
        r->blank(blank);
        if (ok && dice) { std::mt19937 d((unsigned)dice); std::printf("order %s\n", r->shuffleWakes(d).c_str()); }
        const auto t3 = GetTickCount64();
        if (ok && timing) {   // whole pictures one after the other, CPU and GPU together
            LARGE_INTEGER f, a, b;
            QueryPerformanceFrequency(&f);
            D3D12_RESOURCE_BARRIER b0 = {};
            b0.Transition = { out.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET };
            r->list()->ResourceBarrier(1, &b0);
            ok = r->flush();
            QueryPerformanceCounter(&a);
            for (int i = 0; i < timing && ok; ++i) { ok = r->record(out.Get(), i * 0.0167f) && r->flush(); }
            QueryPerformanceCounter(&b);
            std::printf("%d pictures %ux%u: %.2f ms each\n", timing, w, h, 1000.0 * (double)(b.QuadPart - a.QuadPart) / (double)f.QuadPart / timing);
            std::swap(b0.Transition.StateBefore, b0.Transition.StateAfter);
            r->list()->ResourceBarrier(1, &b0);
        }
        const UINT pitch = (w * 4 + 255) & ~255u;
        ok = ok && r->buffer((UINT64)pitch * h, D3D12_HEAP_TYPE_READBACK, back);
        if (ok) {
            D3D12_RESOURCE_BARRIER b = {};
            b.Transition = { out.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET };
            r->list()->ResourceBarrier(1, &b);
            ok = r->record(out.Get(), clock);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET; b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            r->list()->ResourceBarrier(1, &b);
            D3D12_TEXTURE_COPY_LOCATION from = { out.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, to = { back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
            to.PlacedFootprint.Footprint = { fmt, w, h, 1, pitch };
            r->list()->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            ok = ok && r->flush();
        }
        if (dbg) {
            ComPtr<ID3D12InfoQueue> iq;
            if (SUCCEEDED(dev.As(&iq))) {
                for (UINT64 i = 0; i < iq->GetNumStoredMessages(); ++i) {
                    SIZE_T n = 0;
                    iq->GetMessage(i, nullptr, &n);
                    Bytes m(n);
                    auto* msg = (D3D12_MESSAGE*)m.data();
                    if (SUCCEEDED(iq->GetMessage(i, msg, &n)) && msg->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) { std::printf("d3d12: %s\n", msg->pDescription); }
                }
            }
        }
        if (!ok) { std::printf("!! %s\n", r->error.c_str()); return 1; }
        std::uint8_t* p = nullptr;
        back->Map(0, nullptr, (void**)&p);
        FILE* f = nullptr;
        if (fopen_s(&f, outPath.c_str(), "wb") || !f) { std::printf("!! cannot write %s\n", outPath.c_str()); return 1; }
        const std::uint8_t head[18] = { 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, (std::uint8_t)w, (std::uint8_t)(w >> 8), (std::uint8_t)h, (std::uint8_t)(h >> 8), 32, 0x28 };
        std::fwrite(head, 1, 18, f);
        for (UINT y = 0; y < h; ++y) { std::fwrite(p + (std::size_t)y * pitch, 1, w * 4ull, f); }
        std::fclose(f);
        std::printf("%s %ux%u | archives %llu ms, pipelines %llu ms, models %llu ms\n", outPath.c_str(), w, h, t1 - t0, t2 - t1, t3 - t2);
        return 0;
    }

    // ---- the window with the sliders -----------------------------------------------------------------------------------
    namespace {
        struct Slider {
            const char* label; const char* key; float lo, hi, v;
            enum How { Set, Add, Scale } how;   // Set = the value itself, Add / Scale = on top of what each figure has in the layout
            HWND bar = nullptr, text = nullptr;
        };
        Slider g_sliders[] = {
            { "Ink to 3D (front position)", "front", -1.5f, 1.5f, 0.0f, Slider::Add },
            { "Front softness x", "soft", 0.0f, 4.0f, 1.0f, Slider::Scale },
            { "Front noise amount x", "noise", 0.0f, 4.0f, 1.0f, Slider::Scale },
            { "Front noise size x", "noisesize", 0.1f, 4.0f, 1.0f, Slider::Scale },
            { "Ink strength", "ink", 0.0f, 1.0f, 1.0f, Slider::Set },
            { "Outline width", "line", 0.0f, 3.0f, 0.75f, Slider::Set },
            { "Outline wobble", "linewobble", 0.0f, 5.0f, 1.3f, Slider::Set },
            { "Hatching spacing", "hatch", 2.0f, 12.0f, 3.6f, Slider::Set },
            { "Hatching darkness", "dark", 0.0f, 2.0f, 1.0f, Slider::Set },
            { "Hatching wobble", "wobble", 0.0f, 5.0f, 1.4f, Slider::Set },
            { "Texture lines in the ink", "pen", 0.0f, 5.0f, 2.0f, Slider::Set },
            { "Ink figure brightness", "bright", -0.3f, 0.5f, 0.0f, Slider::Set },
            { "3D light", "light", 0.0f, 3.0f, 1.25f, Slider::Set },
            { "3D ambient", "ambient", 0.0f, 0.6f, 0.12f, Slider::Set },
            { "3D contrast", "contrast", 0.0f, 1.0f, 0.6f, Slider::Set },
            { "3D shine", "spec", 0.0f, 1.0f, 0.35f, Slider::Set },
            { "3D colour", "sat", 0.0f, 1.5f, 0.85f, Slider::Set },
            { "Time (0 = stop, 1 = as in the game)", "speed", 0.0f, 1.0f, 1.0f, Slider::Set },
        };
        constexpr int kSliderSteps = 1000;
        std::vector<Slider> g_shown;   // the look of a screen, or (--loadscreen-tune) the pen and its times
        enum { bReplay = 1, bNext, bSave, bDefault };
        bool g_quit = false, g_reload = false, g_save = false, g_replay = false, g_next = false, g_default = false;

        LRESULT CALLBACK viewProc(HWND w, UINT m, WPARAM wp, LPARAM lp) {
            if (m == WM_CLOSE) { g_quit = true; return 0; }
            if (m == WM_HSCROLL) {
                if (LOWORD(wp) == TB_ENDTRACK) { g_replay = true; }
                for (Slider& s : g_shown) {
                    if (s.bar != (HWND)lp) { continue; }
                    s.v = s.lo + (s.hi - s.lo) * (float)SendMessageA(s.bar, TBM_GETPOS, 0, 0) / kSliderSteps;
                    char b[96];
                    std::snprintf(b, sizeof b, "%s: %.2f", s.label, s.v);
                    SetWindowTextA(s.text, b);
                }
                return 0;
            }
            if (m == WM_COMMAND && HIWORD(wp) == BN_CLICKED) {
                if (LOWORD(wp) == bReplay) { g_replay = true; }
                if (LOWORD(wp) == bNext) { g_next = true; }
                if (LOWORD(wp) == bSave) { g_save = true; }
                if (LOWORD(wp) == bDefault) { g_default = true; }
                SetFocus(GetWindow(w, GW_OWNER));   // (or the space bar would press the button again)
                return 0;
            }
            return DefWindowProcA(w, m, wp, lp);
        }
        void apply(ScreenDesc& s, bool tuning) {
            if (tuning) { for (std::size_t i = 0; i < tCount; ++i) { g_tune[i].v = g_shown[i].v; } return; }
            for (const Slider& k : g_shown) {
                const std::string key = k.key, val = std::to_string(k.v);
                if (key == "front") { for (FigDesc& f : s.figs) { f.front += k.v; } }
                else if (key == "soft") { for (FigDesc& f : s.figs) { f.soft *= k.v; } }
                else if (key == "noise") { for (FigDesc& f : s.figs) { f.noise *= k.v; } }
                else if (key == "noisesize") { for (FigDesc& f : s.figs) { f.noiseSize *= k.v; } }
                else if (key != "speed" && !set(s, key, val)) { for (FigDesc& f : s.figs) { set(f, key, val); } }
            }
        }
    }

    int viewer(int argc, char** argv) {
        const bool tuning = std::strcmp(argv[1], "--loadscreen-tune") == 0;
        if (argc < (tuning ? 5 : 6)) { std::printf("--loadscreen-view <game dir> <shader> <layout> <screen>\n--loadscreen-tune <game dir> <shader> <layout> [screen]\n"); return 2; }
        const std::string game = argv[2], shader = argv[3], layout = argv[4], penFile = game + "\\" XES_DIR "loadscreens\\pen.txt";
        std::vector<std::string> ids;   // the drawn ones (the dark stage has no pen)
        FILE* list = nullptr;
        if (!fopen_s(&list, layout.c_str(), "r") && list) {
            static char row[65536];
            while (std::fgets(row, sizeof row, list)) {
                std::string line = row;
                while (!line.empty() && std::strchr("\r\n ", line.back())) { line.pop_back(); }
                if (line.size() > 2 && line[0] == '[' && line.back() == ']') { ids.push_back(line.substr(1, line.size() - 2)); }
                if (!ids.empty() && line.rfind("screen ", 0) == 0 && line.find("dark=1") != std::string::npos) { ids.pop_back(); }
            }
            std::fclose(list);
        }
        std::string screen = argc > 5 ? argv[5] : ids.empty() ? "" : ids[0];
        const std::vector<Tune> defaults(std::begin(g_tune), std::end(g_tune));
        if (tuning) {
            readTune(penFile);
            for (const Tune& t : g_tune) { g_shown.push_back({ t.label, t.key, t.lo, t.hi, t.v, Slider::Set }); }
            g_shown.push_back({ "Watch it slower (1 = as in the game)", "speed", 0.0f, 1.0f, 1.0f, Slider::Set });
        } else { g_shown.assign(std::begin(g_sliders), std::end(g_sliders)); }
        SetProcessDPIAware();
        InitCommonControls();
        WNDCLASSA wc = {};
        wc.lpfnWndProc = viewProc; wc.hInstance = GetModuleHandleA(nullptr); wc.lpszClassName = "MGEXESLoadScreen";
        wc.hCursor = LoadCursorA(nullptr, (LPCSTR)IDC_ARROW); wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
        RegisterClassA(&wc);
        const int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN), barW = tuning ? 420 : 340;
        UINT w = (UINT)std::max(640, std::min(sw - barW - 40, (sh - 120) * 16 / 9)) & ~7u, h = w * 9 / 16;
        RECT rc = { 0, 0, (LONG)w, (LONG)h };
        AdjustWindowRect(&rc, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU, FALSE);
        const DWORD seen = GetEnvironmentVariableA("MGE_TUNE_HIDDEN", nullptr, 0) ? 0 : WS_VISIBLE;   // (tests)
        const int rowH = std::min(46, (sh - 200) / (int)g_shown.size());
        HWND win = CreateWindowA("MGEXESLoadScreen", "Loading screen    Space: from the start    R: read files again    S: save sliders    Esc: close", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | seen,
                                 0, 0, rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, wc.hInstance, nullptr);
        HWND bars = CreateWindowA("MGEXESLoadScreen", "Look", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | seen, rc.right - rc.left, 0, barW,
                                  (int)g_shown.size() * rowH + (tuning ? 96 : 50), win, nullptr, wc.hInstance, nullptr);
        int y = 4;
        if (tuning) {
            SetWindowTextA(win, "Loading screen    Space: replay    N: next screen    S: save    Esc: close");
            SetWindowTextA(bars, "The pen and its times");
            const char* const names[] = { "Replay", "Next screen", "Save", "Defaults" };
            for (int i = 0; i < 4; ++i) {
                CreateWindowA("BUTTON", names[i], WS_CHILD | WS_VISIBLE, 8 + i * 98, y, 94, 34, bars, (HMENU)(INT_PTR)(bReplay + i), wc.hInstance, nullptr);
            }
            y += 42;
        }
        for (Slider& s : g_shown) {
            s.text = CreateWindowA("STATIC", "", WS_CHILD | WS_VISIBLE, 10, y, barW - 30, 18, bars, nullptr, wc.hInstance, nullptr);
            s.bar = CreateWindowA(TRACKBAR_CLASSA, "", WS_CHILD | WS_VISIBLE | TBS_NOTICKS, 4, y + 18, barW - 24, 24, bars, nullptr, wc.hInstance, nullptr);
            SendMessageA(s.bar, TBM_SETRANGE, FALSE, MAKELPARAM(0, kSliderSteps));
            SendMessageA(s.bar, TBM_SETPOS, TRUE, (LPARAM)((s.v - s.lo) / (s.hi - s.lo) * kSliderSteps + 0.5f));
            const float v = s.v;
            SendMessageA(bars, WM_HSCROLL, 0, (LPARAM)s.bar);
            s.v = v;
            y += rowH;
        }

        HMODULE dll = LoadLibraryA("d3d12.dll"), dx = LoadLibraryA("dxgi.dll");
        const auto create = dll ? (PFN_D3D12_CREATE_DEVICE)GetProcAddress(dll, "D3D12CreateDevice") : nullptr;
        const auto factory = dx ? (HRESULT(WINAPI*)(UINT, REFIID, void**))GetProcAddress(dx, "CreateDXGIFactory2") : nullptr;
        ComPtr<ID3D12Device> dev;
        ComPtr<IDXGIFactory4> fac;
        if (!create || !factory || FAILED(factory(0, IID_PPV_ARGS(&fac))) || FAILED(create(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) {
            std::printf("!! no D3D12 device\n");
            return 1;
        }
        const DXGI_FORMAT fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
        NifModel::Files files(game);
        std::unique_ptr<Renderer> r;
        ComPtr<IDXGISwapChain3> chain;
        ScreenDesc base;
        auto open = [&]() -> bool {   // a broken edit keeps the picture that is up
            ScreenDesc s;
            std::string error;
            std::vector<std::string> fonts;
            if (!readLayout(layout, screen, s, fonts, error)) { MessageBoxA(win, error.c_str(), "Layout", MB_OK | MB_ICONWARNING); return false; }
            auto n = std::make_unique<Renderer>();
            if (!n->init(dev.Get(), shader, fmt) || !n->size(w, h) || !n->load(s, files, game, fonts) || !n->flush()) {
                MessageBoxA(win, n->error.c_str(), "Loading screen", MB_OK | MB_ICONWARNING);
                return false;
            }
            chain.Reset();   // (a window has one flip chain at a time, and it belongs to its queue)
            r = std::move(n);
            base = s;
            DXGI_SWAP_CHAIN_DESC1 d = {};
            d.Width = w; d.Height = h; d.Format = fmt; d.SampleDesc.Count = 1; d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; d.BufferCount = 2;
            d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            ComPtr<IDXGISwapChain1> c1;
            return SUCCEEDED(fac->CreateSwapChainForHwnd(r->queue(), win, &d, nullptr, nullptr, &c1)) && SUCCEEDED(c1.As(&chain));
        };
        if (!open()) { return 1; }
        float clock = 0.0f;
        ULONGLONG last = GetTickCount64();
        while (!g_quit) {
            MSG m;
            while (PeekMessageA(&m, nullptr, 0, 0, PM_REMOVE)) {
                if (m.message == WM_KEYDOWN) {
                    if (m.wParam == VK_ESCAPE) { g_quit = true; }
                    if (m.wParam == 'R') { g_reload = true; }
                    if (m.wParam == 'S') { g_save = true; }
                    if (m.wParam == VK_SPACE) { g_replay = true; }
                    if (m.wParam == 'N') { g_next = true; }
                }
                TranslateMessage(&m);
                DispatchMessageA(&m);
            }
            if (g_next && !ids.empty()) {   // one that cannot be shown is passed over
                const auto at = std::find(ids.begin(), ids.end(), screen);
                std::size_t i = at == ids.end() ? 0 : (std::size_t)(at - ids.begin()) + 1;
                screen = ids[i % ids.size()];
                g_reload = g_replay = true;
            }
            g_next = false;
            if (g_default && tuning) {
                for (std::size_t i = 0; i < tCount; ++i) {
                    Slider& s = g_shown[i];
                    SendMessageA(s.bar, TBM_SETPOS, TRUE, (LPARAM)((defaults[i].v - s.lo) / (s.hi - s.lo) * kSliderSteps + 0.5f));
                    SendMessageA(bars, WM_HSCROLL, 0, (LPARAM)s.bar);
                    s.v = defaults[i].v;
                }
                g_replay = true;
            }
            g_default = false;
            if (g_reload) { g_reload = false; if (!open() && !chain) { return 1; } }
            if (g_replay && tuning) { clock = 0.0f; last = GetTickCount64(); }
            if (g_replay && !tuning) { clock = GetFocus() == win ? 0.0f : clock; }
            g_replay = false;
            if (g_save && tuning) {
                g_save = false;
                SetWindowTextA(bars, writeTune(penFile) ? "The pen and its times (saved)" : "NOT SAVED: cannot write pen.txt");
            }
            if (g_save) {
                g_save = false;
                const std::string path = layout.substr(0, layout.find_last_of("\\/") + 1) + "sliders.txt";
                FILE* f = nullptr;
                if (!fopen_s(&f, path.c_str(), "w") && f) {
                    for (const Slider& s : g_shown) { std::fprintf(f, "%s %s %.3f\n", s.how == Slider::Set ? "set" : s.how == Slider::Add ? "add" : "scale", s.key, s.v); }
                    std::fclose(f);
                    SetWindowTextA(bars, "Look (saved)");
                }
            }
            const ULONGLONG now = GetTickCount64();
            clock += (float)(now - last) * 0.001f * g_shown.back().v;
            last = now;
            ScreenDesc s = base;
            apply(s, tuning);
            r->look(s);
            ComPtr<ID3D12Resource> back;
            chain->GetBuffer(chain->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back));
            D3D12_RESOURCE_BARRIER b = {};
            b.Transition = { back.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET };
            r->list()->ResourceBarrier(1, &b);
            const bool drawn = r->record(back.Get(), clock);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            r->list()->ResourceBarrier(1, &b);
            if (!drawn || !r->flush() || FAILED(chain->Present(1, 0))) { std::printf("!! %s\n", r->error.c_str()); return 1; }
        }
        return 0;
    }

    // ---- the main menu's last picture ----------------------------------------------------------------------------------
    // Written by the renderer's queue, read by the loading screen's: simultaneous access, so neither needs barriers. The menu waits for
    // each of its pictures, so by the time a load begins the last one is there.
    namespace {
        struct Kept { ComPtr<ID3D12Resource> tex; UINT w = 0, h = 0; };
        std::mutex g_keptMx;
        Kept& g_kept = *new Kept;   // never freed: at exit the device is gone before the program's own variables are (it crashed there)
    }
    void vistaKeep(ID3D12Device* dev, ID3D12GraphicsCommandList* cl, ID3D12Resource* picture, unsigned width, unsigned height) {
        std::lock_guard<std::mutex> l(g_keptMx);
        const D3D12_RESOURCE_DESC pd = picture->GetDesc();
        if (g_kept.tex && (g_kept.tex->GetDesc().Width != pd.Width || g_kept.tex->GetDesc().Height != pd.Height)) {
            static auto& s_old = *new std::vector<ComPtr<ID3D12Resource>>;   // (the last pictures may still be writing it; a menu's window hardly ever changes)
            s_old.push_back(g_kept.tex);
            g_kept.tex.Reset();
        }
        if (!g_kept.tex) {
            D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, pd.Width, pd.Height, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                       D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS };
            if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_kept.tex)))) { return; }
        }
        g_kept.w = width; g_kept.h = height;
        D3D12_RESOURCE_BARRIER b = {};
        b.Transition = { picture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE };
        cl->ResourceBarrier(1, &b);
        cl->CopyResource(g_kept.tex.Get(), picture);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        cl->ResourceBarrier(1, &b);
    }

    // ---- the main menu's vista -----------------------------------------------------------------------------------------
    void vistaInk(ID3D12Device* dev, ID3D12GraphicsCommandList* cl, const InkFrame& f) {
        static Renderer* s_r = nullptr;   // lives as long as the program: a pipeline and one parchment
        static std::atomic<int> s_state{ 0 };   // 1 = being made, 2 = ready, 3 = no
        if (s_state.load() == 0) {
            s_state = 1;
            dev->AddRef();
            std::thread([dev] {
                char dir[MAX_PATH] = {};
                GetCurrentDirectoryA(sizeof dir, dir);
                const std::string home = std::string(dir) + "\\" XES_DIR "loadscreens\\";
                const std::string art = std::string(dir) + "\\Data Files\\Textures\\mgexes\\loadingScreens\\";   // the mod's; without it no ink
                auto* r = new Renderer;
                const bool ok = r->init(dev, home + "loadscreen.hlsl", DXGI_FORMAT_B8G8R8A8_UNORM)
                    && r->paper(art + "Background01.dds") && r->flush();
                if (!ok) { LOG::logline("!! [vista] no ink: %s", r->error.c_str()); }
                s_r = r;
                s_state = ok ? 2 : 3;
            }).detach();
        }
        if (s_state.load() == 2 && !s_r->vista(cl, f)) { LOG::logline("!! [vista] ink off: %s", s_r->error.c_str()); s_state = 3; }
    }

    // ---- in the game ---------------------------------------------------------------------------------------------------
    static std::atomic<LoadScreenLink::Block*> s_line{ nullptr };
    bool lampReach(float& scale, float& add) {
        const LoadScreenLink::Block* b = s_line.load();
        if (!b || b->reachK <= 0) { return false; }
        scale = (float)b->reachK * 0.001f; add = (float)b->reachAdd;
        return true;
    }
    namespace {
        void serveThread(HANDLE client, void* (*device)()) {
            using namespace LoadScreenLink;
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // short work, on a machine every core of which is loading
            char block[64], work[64], done[64];
            const DWORD pid = GetProcessId(client);
            names(pid, block, work, done);
            HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Block), block);
            Block* b = map ? (Block*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Block)) : nullptr;
            HANDLE evWork = CreateEventA(nullptr, FALSE, FALSE, work), evDone = CreateEventA(nullptr, FALSE, FALSE, done);
            if (!b || !evWork || !evDone) { LOG::logline("!! [loadscreen] no shared memory (error %lu)", GetLastError()); return; }
            b->version = kVersion;
            s_line = b;

            ID3D12Device* dev = nullptr;
            while (!(dev = (ID3D12Device*)device())) { Sleep(20); }
            dev->AddRef();
            char dir[MAX_PATH] = {};
            GetCurrentDirectoryA(sizeof dir, dir);
            const std::string game = dir, home = game + "\\" XES_DIR "loadscreens\\";
            const ULONGLONG t0 = GetTickCount64();
            NifModel::Files files(game);
            Renderer r;
            const DXGI_FORMAT fmt = DXGI_FORMAT_B8G8R8A8_UNORM;
            readTune(home + "pen.txt");
            if (!r.init(dev, home + "loadscreen.hlsl", fmt) || !r.flush()) {
                LOG::logline("!! [loadscreen] off: %s", r.error.c_str());
                return;   // `ready` stays 0: Morrowind's own loading screen shows
            }
            LOG::logline(">> [loadscreen] pipelines in %llu ms", GetTickCount64() - t0);
            LARGE_INTEGER seed;
            QueryPerformanceCounter(&seed);
            std::mt19937 dice((unsigned)seed.QuadPart);
            // Everything below happens while no screen is up. The screens and the hints go round in shuffled orders of their own.
            Document doc;
            LONG docSerial = 0;
            std::string layoutText;                // the document without its hints
            std::size_t screenAt = 0, hintAt = 0;
            std::string lastHint;
            bool loaded = false;
            bool shown = false;                    // a screen has been up since the game was started
            auto nextHint = [&] {
                if (doc.hints.empty()) { return; }
                if (shown && (int)(dice() % 100u) >= doc.hintOdds) { r.tip(""); LOG::logline(">> [loadscreen] no hint this time"); return; }   // (the first one always has a hint)
                if (doc.hints.size() > 1 && doc.hints[hintAt % doc.hints.size()] == lastHint) { ++hintAt; }
                lastHint = doc.hints[hintAt++ % doc.hints.size()];
                LOG::logline(">> [loadscreen] hint: %s", lastHint.c_str());
                if (!(r.tip(lastHint) && r.flush())) { LOG::logline("!! [loadscreen] hint: %s", r.error.c_str()); r.error.clear(); }
            };
            std::string lastScreen;
            auto nextOrder = [&] {
                const std::string said = r.shuffleWakes(dice);
                if (!said.empty()) { LOG::logline(">> [loadscreen] next: %s, its figures wake in the order %s", lastScreen.c_str(), said.c_str()); }
            };
            std::size_t screenIs = 0;              // the loaded one
            auto nextScreen = [&] {
                readTune(home + "pen.txt");   // (tuned while the game runs)
                loaded = false;
                for (std::size_t tries = 0; tries < doc.screens.size() && !loaded; ++tries) {
                    screenIs = screenAt++ % doc.screens.size();
                    const ScreenDesc& s = doc.screens[screenIs];
                    loaded = r.load(s, files, game, doc.fonts) && r.flush();
                    lastScreen = s.id;
                    if (!loaded) { LOG::logline("!! [loadscreen] %s left out: %s", s.id.c_str(), r.error.c_str()); r.error.clear(); r.flush(); }
                }
                if (loaded) { nextOrder(); nextHint(); }
            };
            // While the player is away three screens take turns, so that nothing burns into the display and the others stay new:
            // one goes to blank paper, the next comes out of it.
            constexpr double kStay = 12.0, kTurn = 0.5;   // seconds
            constexpr std::size_t kRound = 3;
            std::vector<std::size_t> round;        // their places in doc.screens
            std::size_t turns = 0;
            double since = 0.0;                    // when the screen that is up came, by the pictures' clock
            double promptAt = 0.0;
            auto takeDocument = [&] {
                const LONG serial = b->docSerial;
                if (serial == docSerial || (serial & 1)) { return; }
                std::string text(b->document, strnlen(b->document, kDocument));
                MemoryBarrier();
                if (b->docSerial != serial) { return; }   // written again meanwhile: next time round
                docSerial = serial;
                const ULONGLONG t1 = GetTickCount64();
                Document d = readDocument(text);
                for (const std::string& e : d.errors) { LOG::logline("!! [loadscreen] not understood: %s", e.c_str()); }
                std::string layout;
                for (std::size_t p = 0; p < text.size();) {
                    const std::size_t e = std::min(text.find('\n', p), text.size());
                    if (text.compare(p, 5, "hint ") != 0) { layout.append(text, p, e - p + 1); }
                    p = e + 1;
                }
                std::shuffle(d.hints.begin(), d.hints.end(), dice);
                const bool screens = layout != layoutText, hintsGone = d.hints.empty() && !doc.hints.empty();
                if (screens) { std::shuffle(d.screens.begin(), d.screens.end(), dice); screenAt = 0; if (d.screens.size() > 1 && d.screens[0].id == lastScreen) { std::swap(d.screens.front(), d.screens.back()); }
                    if (!shown && !d.hints.empty()) {   // one with a place for the hint first
                        const auto place = [](const ScreenDesc& s) { return std::any_of(s.texts.begin(), s.texts.end(), [](const TextDesc& t) { return t.say.empty(); }); };
                        const auto at = std::find_if(d.screens.begin(), d.screens.end(), place);
                        if (at != d.screens.end()) { std::iter_swap(d.screens.begin(), at); }
                    }
                }
                else { d.screens = std::move(doc.screens); }
                doc = std::move(d);
                layoutText = layout;
                if (screens || hintsGone) { InterlockedExchange(&b->ready, 0); nextScreen(); } else { nextHint(); }
                LOG::logline(">> [loadscreen] %zu screens and %zu hints from the mod, ready in %llu ms", doc.screens.size(), doc.hints.size(), GetTickCount64() - t1);
            };
            ComPtr<ID3D12Resource> out[kPictures];
            UINT w = 0, h = 0;
            LONG last = 0;
            LARGE_INTEGER freq, now;
            QueryPerformanceFrequency(&freq);
            double worst = 0.0, sum = 0.0;
            unsigned pictures = 0;
            Kept from;                             // the vista this load came out of
            bool prompted = false;
            double leave = 1e9;                    // when it goes
            for (;;) {
                if (!b->placesReady && VistaPlaces::ready()) {
                    b->placeCount = std::min<LONG>(LoadScreenLink::kPlaces, VistaPlaces::count());
                    for (LONG i = 0; i < b->placeCount; ++i) {
                        const VistaPlaces::Place& p = VistaPlaces::place(i);
                        LoadScreenLink::Place& o = b->places[i];
                        for (int k = 0; k < 3; ++k) { o.eye[k] = p.eye[k]; o.at[k] = p.at[k]; }
                        o.cell[0] = p.cell[0]; o.cell[1] = p.cell[1]; o.kind = p.kind;
                    }
                    constexpr int half = LoadScreenLink::kLandSpan / 2;
                    for (int y = -half; y < half; ++y) for (int x = -half; x < half; ++x) {
                        const int bit = (y + half) * LoadScreenLink::kLandSpan + x + half;
                        if (Terrain::cellAt(x, y)) { b->land[bit >> 3] |= (std::uint8_t)(1 << (bit & 7)); }
                    }
                    if (VistaPlaces::rise().size() == sizeof b->rise) { std::memcpy(b->rise, VistaPlaces::rise().data(), sizeof b->rise); }
                    InterlockedExchange(&b->placesReady, 1);
                }
                if (!b->up) { takeDocument(); InterlockedExchange(&b->ready, loaded && w ? 1 : 0); InterlockedExchange(&b->docTaken, docSerial); }
                // The shared pictures follow the window; made as soon as its size is known, not at the first load.
                const UINT ww = (UINT)b->width, wh = (UINT)b->height;
                if (ww && wh && (ww != w || wh != h)) {
                    b->ready = 0;
                    bool ok = true;
                    for (int i = 0; i < kPictures && ok; ++i) {
                        D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
                        D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, ww, wh, 1, 1, fmt, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                                   D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS };
                        HANDLE mine = nullptr, theirs = nullptr;
                        ok = SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                                    IID_PPV_ARGS(out[i].ReleaseAndGetAddressOf())))
                          && SUCCEEDED(dev->CreateSharedHandle(out[i].Get(), nullptr, GENERIC_ALL, nullptr, &mine))
                          && DuplicateHandle(GetCurrentProcess(), mine, client, &theirs, 0, FALSE, DUPLICATE_SAME_ACCESS);
                        if (mine) { CloseHandle(mine); }
                        b->texture[i] = (LONG)(LONG_PTR)theirs;   // (the client closes it once opened)
                    }
                    if (!ok) { LOG::logline("!! [loadscreen] off: no shared pictures %ux%u", ww, wh); return; }
                    w = ww; h = wh;
                    b->texW = (LONG)w; b->texH = (LONG)h;
                    InterlockedIncrement(&b->texSerial);
                    InterlockedExchange(&b->ready, loaded ? 1 : 0);
                    LOG::logline(">> [loadscreen] shared pictures %ux%u", w, h);
                }
                if ((!b->up || last >= b->request) && WaitForSingleObject(evWork, 500) == WAIT_TIMEOUT && WaitForSingleObject(client, 0) == WAIT_OBJECT_0) { return; }
                if (!b->up) {
                    last = b->request;   // nobody wants the rest
                    if (pictures) {
                        shown = true;
                        round.clear(); turns = 0;
                        LOG::logline(">> [loadscreen] %u pictures, %.2f ms each, worst %.2f", pictures, sum / pictures, worst);
                        pictures = 0; sum = worst = 0.0;
                        r.dropTargets();
                        r.from(nullptr, 1, 1);
                        from = Kept();
                        { std::lock_guard<std::mutex> l(g_keptMx); g_kept = Kept(); }
                        r.prompt(Renderer::kNever); r.blank(0.0f); prompted = false; since = 0.0;
                        if (doc.screens.size() > 1) { InterlockedExchange(&b->ready, 0); nextScreen(); } else { nextOrder(); nextHint(); }
                    }
                    continue;
                }
                if (last >= b->request || !w) { continue; }
                const LONG want = ++last;
                QueryPerformanceCounter(&now);
                const double clock = 0.001 * kBeatMs * (double)std::max(0L, want - b->first);
                if (!pictures && b->vista) {
                    std::lock_guard<std::mutex> l(g_keptMx);
                    from = std::move(g_kept);              // (ours now: it goes when the load is over)
                    g_kept = Kept();
                    if (from.tex) { r.from(from.tex.Get(), from.w, from.h); }
                }
                if (b->prompt && !prompted) {
                    prompted = true;
                    promptAt = clock;
                    r.prompt((float)(clock - since));
                    leave = doc.screens.size() > 1 ? std::max(clock + 0.5 * kStay, kStay) : 1e9;
                }
                if (prompted && clock >= leave + kTurn) {   // (the paper is blank: nobody sees that this takes a moment)
                    LARGE_INTEGER a, z;
                    QueryPerformanceCounter(&a);
                    if (round.empty()) { round.push_back(screenIs); }
                    const std::size_t after = screenAt;
                    const bool known = round.size() >= std::min(kRound, doc.screens.size());
                    ++turns;
                    shown = true;
                    if (known) { screenAt = round[turns % round.size()]; }
                    nextScreen();
                    if (known) { screenAt = after; } else { round.push_back(screenIs); }
                    QueryPerformanceCounter(&z);
                    LOG::logline(">> [loadscreen] nobody there: on to %s (%.0f ms)", lastScreen.c_str(), 1000.0 * (double)(z.QuadPart - a.QuadPart) / (double)freq.QuadPart);
                    if (!loaded) { InterlockedExchange(&b->ready, 0); SetEvent(evDone); return; }
                    since = clock;
                    r.from(nullptr, 1, 1);   // only the load's first screen comes out of the vista, this one out of the paper
                    from = Kept();
                    r.late(0.3f);
                    leave = clock + kStay;
                    r.prompt((float)(promptAt - since));
                }
                const double turn = !prompted ? 0.0 : std::max((clock - leave) / kTurn, since > 0.0 ? 1.0 - (clock - since) / kTurn : 0.0);
                const float away = (float)std::clamp(turn, 0.0, 1.0);
                r.blank(away * away * (3.0f - 2.0f * away));
                ID3D12Resource* to = out[want % kPictures].Get();
                D3D12_RESOURCE_BARRIER bar = {};
                bar.Transition = { to, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET };
                LARGE_INTEGER recorded = now;
                bool ok = r.size(w, h);
                if (ok) {
                    r.list()->ResourceBarrier(1, &bar);
                    ok = r.record(to, (float)(clock - since));
                    std::swap(bar.Transition.StateBefore, bar.Transition.StateAfter);
                    r.list()->ResourceBarrier(1, &bar);
                    QueryPerformanceCounter(&recorded);
                    ok = ok && r.flush();
                }
                if (!ok) {
                    InterlockedExchange(&b->ready, 0);
                    LOG::logline("!! [loadscreen] off: %s", r.error.c_str());
                    SetEvent(evDone);
                    return;
                }
                LARGE_INTEGER end;
                QueryPerformanceCounter(&end);
                const double ms = 1000.0 * (double)(end.QuadPart - now.QuadPart) / (double)freq.QuadPart;
                if (ms > 16.0) {
                    LOG::logline(">> [loadscreen] picture %ld took %.1f ms: %.1f recording, the rest on the GPU", want, ms,
                                 1000.0 * (double)(recorded.QuadPart - now.QuadPart) / (double)freq.QuadPart);
                }
                ++pictures; sum += ms; worst = std::max(worst, ms);
                InterlockedExchange(&b->done, want);
                SetEvent(evDone);
            }
        }
    }

    void serve(void* clientProcess, void* (*device)()) {
        char v[8] = {};
        if (GetEnvironmentVariableA("MGE_LOADSCREEN", v, sizeof v) && v[0] == '0') { LOG::logline(">> [loadscreen] off (MGE_LOADSCREEN=0)"); return; }
        std::thread(serveThread, (HANDLE)clientProcess, device).detach();
    }
}
