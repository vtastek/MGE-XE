#include "vista.h"
#include "support/log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace Vista {
    static std::vector<std::string> s_folders;
    static unsigned s_revision = 0;
    static std::vector<View> s_views;
    static bool s_read = false;

    static bool readFloats(std::istream& in, float* p, int n) {
        for (int i = 0; i < n; ++i) { if (!(in >> p[i])) { return false; } }
        return true;
    }

    // One view = a "vista <name>" line, then its value lines, in any order; an unknown word is skipped.
    static void read(const std::string& folder);
    unsigned revision() { return s_revision; }
    std::string folder() { return s_folders.empty() ? std::string() : s_folders.front(); }
    const std::vector<View>& views() {
        if (!s_read) {
            s_read = true;
            for (const std::string& d : s_folders) { read(d); }
        }
        return s_views;
    }

    static void read(const std::string& folder) {
        const std::size_t first = s_views.size();
        std::ifstream f(folder + "\\vistas.txt");
        std::string line, word;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            if (!(in >> word) || word[0] == '#') { continue; }
            if (word == "vista") { s_views.emplace_back(); in >> s_views.back().name; s_views.back().folder = folder; continue; }
            if (s_views.size() == first) { continue; }
            View& v = s_views.back();
            bool ok = true;
            if (word == "eye")          { ok = readFloats(in, v.eye, 3); }
            else if (word == "right")   { ok = readFloats(in, v.right, 3); }
            else if (word == "up")      { ok = readFloats(in, v.up, 3); }
            else if (word == "forward") { ok = readFloats(in, v.fwd, 3); }
            else if (word == "lens")    { ok = readFloats(in, &v.scaleY, 1) && readFloats(in, &v.zNear, 1); }
            else if (word == "light")   { ok = readFloats(in, v.light, 40); }
            else if (word == "water")   { ok = bool(in >> v.waterOn) && readFloats(in, v.water, 14); }
            else if (word == "sky") {   // sky <mesh> <SkyDrawWire as hex> <texture name, may hold spaces, - = none>
                View::Sky s;
                std::string hex;
                ok = bool(in >> s.mesh >> hex) && hex.size() == 2 * sizeof(s.draw);
                for (std::size_t i = 0; ok && i < sizeof(s.draw); ++i) {
                    reinterpret_cast<unsigned char*>(&s.draw)[i] = (unsigned char)std::strtoul(hex.substr(2 * i, 2).c_str(), nullptr, 16);
                }
                std::getline(in >> std::ws, s.texture);
                while (!s.texture.empty() && (unsigned char)s.texture.back() <= ' ') { s.texture.pop_back(); }
                if (s.texture == "-") { s.texture.clear(); }
                s.mesh = folder + "\\" + s.mesh;
                if (ok) { v.sky.push_back(s); }
            }
            else if (word == "weather") {
                IPC::WeatherWire& w = v.weather;
                ok = bool(in >> w.valid >> w.cur >> w.next >> w.transition >> w.cloudsMaxPercent >> w.cloudsSpeed >> w.windSpeed
                             >> w.landFogDay >> w.landFogNight >> w.thunderFlash >> w.sunglareVis >> w.sunOccluded)
                  && readFloats(in, w.skyColRef, 3) && readFloats(in, w.fogColRef, 3)
                  && readFloats(in, w.secunda, 4) && readFloats(in, w.masser, 4) && bool(in >> w.moonFlags);
            }
            if (!ok) { LOG::logline("!! [vista] %s: bad \"%s\" line", v.name.c_str(), word.c_str()); }
        }
        LOG::logline(">> [vista] %zu views in %s", s_views.size() - first, folder.c_str());
    }

    constexpr unsigned kNightPercent = 15;   // of all vistas, however many night views there are
    static bool night(const View& v) { return v.name.find("night") != std::string::npos; }
    static int rarity(const View& v) {   // from above is rare
        return v.name.find("above") != std::string::npos ? 1 : 4;
    }

    std::vector<View> withPlaces(const LoadScreenLink::Block* b, unsigned seed) {
        std::vector<View> all;
        const std::vector<View>& saved = views();
        if (!b) { return saved; }
        constexpr int span = LoadScreenLink::kLandSpan, half = span / 2;
        auto hasLand = [&](int x, int y) {
            const int bit = (y + half) * span + x + half;
            return x >= -half && y >= -half && x < half && y < half && (b->land[bit >> 3] >> (bit & 7) & 1);
        };
        for (const View& v : saved) {
            const int cx = (int)std::floor(v.eye[0] / 8192.0f), cy = (int)std::floor(v.eye[1] / 8192.0f);
            bool land = false;
            for (int y = -4; y <= 4; ++y) for (int x = -4; x <= 4; ++x) { land = land || hasLand(cx + x, cy + y); }
            if (land) { all.push_back(v); } else { LOG::logline("   [vista] \"%s\" left out: its land is not installed", v.name.c_str()); }
        }
        std::vector<const View*> moods[2];   // the light of day and of night
        for (const View& v : saved) { if (rarity(v) > 1) { moods[night(v)].push_back(&v); } }
        std::mt19937 dice(seed);
        for (LONG i = 0; i < b->placeCount && !(moods[0].empty() && moods[1].empty()); ++i) {
            const LoadScreenLink::Place& p = b->places[i];
            const auto& light = moods[1].empty() || (!moods[0].empty() && dice() % 100 >= kNightPercent) ? moods[0] : moods[1];
            const View& mood = *light[dice() % light.size()];
            View v = mood;
            v.found = true;
            v.name = (p.kind ? "mountain_" : "town_") + std::to_string(p.cell[0]) + "_" + std::to_string(p.cell[1]) + "@" + mood.name;
            lookAt(v, p.eye, p.at);
            all.push_back(std::move(v));
        }
        LOG::logline(">> [vista] %zu views to choose from: %zu saved, %ld places in the installed land", all.size(), all.size() - (std::size_t)b->placeCount, b->placeCount);
        return all;
    }

    std::size_t pick(const std::vector<View>& all, std::vector<std::string>& seen, unsigned chance) {
        std::vector<std::size_t> hat[2];   // saved, found: as likely as each other, whatever their numbers
        auto place = [](const std::string& n) { return n.substr(0, n.find('@')); };
        for (;;) {
            for (std::size_t i = 0; i < all.size(); ++i) {
                if (std::any_of(seen.begin(), seen.end(), [&](const std::string& s) { return place(s) == place(all[i].name); })) { continue; }
                hat[all[i].found].insert(hat[all[i].found].end(), rarity(all[i]), i);
            }
            if (!hat[0].empty() || !hat[1].empty() || seen.empty()) { break; }
            if (seen.size() > 1 && all.size() > 1) { seen.erase(seen.begin(), seen.end() - 1); } else { seen.clear(); }
        }
        std::mt19937 dice(chance);
        const auto& h = hat[1].empty() || (!hat[0].empty() && dice() % 2) ? hat[0] : hat[1];
        std::vector<std::size_t> of[2];   // day, night
        for (std::size_t i : h) { of[night(all[i])].push_back(i); }
        const auto& k = of[1].empty() || (!of[0].empty() && dice() % 100 >= kNightPercent) ? of[0] : of[1];
        return k.empty() ? 0 : k[dice() % k.size()];
    }

    static void put(FILE* f, const char* word, const float* p, int n) {
        std::fprintf(f, "%s", word);
        for (int i = 0; i < n; ++i) { std::fprintf(f, " %.7g", p[i]); }
        std::fprintf(f, "\n");
    }

    void append(const View& v) {
        views();
        bool found = false;
        const std::string file = folder() + "\\vistas.txt";
        for (View& o : s_views) { if (o.name == v.name && o.folder == v.folder) { o = v; found = true; } }
        if (!found) { s_views.push_back(v); }
        FILE* f = std::fopen(file.c_str(), "w");
        if (!f) { LOG::logline("!! [vista] cannot write %s", file.c_str()); return; }
        std::fprintf(f, "# Main menu vistas. Saved from the running game; delete a block to drop a view.\n");
        for (const View& o : s_views) {
            if (o.folder != v.folder) { continue; }
            const IPC::WeatherWire& w = o.weather;
            std::fprintf(f, "\nvista %s\n", o.name.c_str());
            put(f, "eye", o.eye, 3); put(f, "right", o.right, 3); put(f, "up", o.up, 3); put(f, "forward", o.fwd, 3);
            std::fprintf(f, "lens %.7g %.7g\n", o.scaleY, o.zNear);
            put(f, "light", o.light, 40);
            std::fprintf(f, "water %u", o.waterOn); put(f, "", o.water, 14);
            std::fprintf(f, "weather %d %d %d %.7g %.7g %.7g %.7g %.7g %.7g %.7g %.7g %d", w.valid, w.cur, w.next, w.transition,
                         w.cloudsMaxPercent, w.cloudsSpeed, w.windSpeed, w.landFogDay, w.landFogNight, w.thunderFlash,
                         w.sunglareVis, w.sunOccluded);
            for (float x : w.skyColRef) { std::fprintf(f, " %.7g", x); }
            for (float x : w.fogColRef) { std::fprintf(f, " %.7g", x); }
            for (float x : w.secunda) { std::fprintf(f, " %.7g", x); }
            for (float x : w.masser) { std::fprintf(f, " %.7g", x); }
            std::fprintf(f, " %d\n", w.moonFlags);
            for (const View::Sky& s : o.sky) {
                std::fprintf(f, "sky %s ", s.mesh.substr(s.mesh.find_last_of('\\') + 1).c_str());
                for (std::size_t i = 0; i < sizeof(s.draw); ++i) { std::fprintf(f, "%02x", reinterpret_cast<const unsigned char*>(&s.draw)[i]); }
                std::fprintf(f, " %s\n", s.texture.empty() ? "-" : s.texture.c_str());
            }
        }
        std::fclose(f);
        LOG::logline(">> [vista] saved \"%s\" (%zu views)", v.name.c_str(), s_views.size());
    }

    void fromViewProj(View& v, const float m[16]) {
        // clip = p * M: x = p . column 0 = right * sx, y = column 1 = up * sy, w = column 3 = forward; z = w - zNear.
        float sx = 0.0f, sy = 0.0f;
        for (int i = 0; i < 3; ++i) { sx += m[i * 4] * m[i * 4]; sy += m[i * 4 + 1] * m[i * 4 + 1]; }
        sx = std::sqrt(sx); sy = std::sqrt(sy);
        for (int i = 0; i < 3; ++i) { v.right[i] = m[i * 4] / sx; v.up[i] = m[i * 4 + 1] / sy; v.fwd[i] = m[i * 4 + 3]; }
        v.scaleY = sy;
        v.zNear = m[15] - m[14];
    }

    void lookAt(View& v, const float eye[3], const float target[3]) {
        float len = 0.0f;
        for (int i = 0; i < 3; ++i) { v.eye[i] = eye[i]; v.fwd[i] = target[i] - eye[i]; len += v.fwd[i] * v.fwd[i]; }
        len = std::sqrt(len);
        for (float& x : v.fwd) { x /= len; }
        const float flat = std::sqrt(v.fwd[0] * v.fwd[0] + v.fwd[1] * v.fwd[1]);
        v.right[0] = v.fwd[1] / flat; v.right[1] = -v.fwd[0] / flat; v.right[2] = 0.0f;
        v.up[0] = v.right[1] * v.fwd[2]; v.up[1] = -v.right[0] * v.fwd[2]; v.up[2] = v.right[0] * v.fwd[1] - v.right[1] * v.fwd[0];
    }

    static void turn(float a[3], const float axis[3], float ang) {   // Rodrigues
        const float c = std::cos(ang), s = std::sin(ang);
        const float d = (a[0] * axis[0] + a[1] * axis[1] + a[2] * axis[2]) * (1.0f - c);
        const float x[3] = { axis[1] * a[2] - axis[2] * a[1], axis[2] * a[0] - axis[0] * a[2], axis[0] * a[1] - axis[1] * a[0] };
        for (int i = 0; i < 3; ++i) { a[i] = a[i] * c + x[i] * s + axis[i] * d; }
    }

    void at(const View& from, double t, float aspect, View& v, float m[16]) {
        v = from;
        // A slow swing that starts at rest: sideways, with the view turning back to the middle, so near and far part.
        const double w = 6.2831853 / 150.0;
        t = std::max(0.0, t);
        const float swing = (float)(0.5 - 0.5 * std::cos(w * t));
        const float side = 1400.0f * swing;
        const float zAxis[3] = { 0.0f, 0.0f, 1.0f };
        const float yaw = 0.035f * swing;
        for (int i = 0; i < 3; ++i) { v.eye[i] += from.right[i] * side; }
        turn(v.right, zAxis, yaw); turn(v.up, zAxis, yaw); turn(v.fwd, zAxis, yaw);
        std::memset(m, 0, 16 * sizeof(float));
        for (int i = 0; i < 3; ++i) {
            m[i * 4] = v.right[i] * v.scaleY / aspect;
            m[i * 4 + 1] = v.up[i] * v.scaleY;
            m[i * 4 + 2] = m[i * 4 + 3] = v.fwd[i];
        }
        m[14] = -v.zNear;
        for (int i = 0; i < 3; ++i) { v.light[24 + i] = v.eye[i]; v.light[20 + i] = 0.0f; v.water[8 + i] = v.fwd[i]; }
    }
}

// For the MWSE mod "MGE XE Loading Screens" (LuaJIT ffi, main thread): the folders with views, '|' between them. "" = no vistas.
extern "C" int __cdecl MGEMenuVistas(const char* folders) {
    std::vector<std::string> list;
    std::istringstream in(folders ? folders : "");
    for (std::string d; std::getline(in, d, '|');) { if (!d.empty()) { list.push_back(d); } }
    if (list == Vista::s_folders) { return 1; }
    Vista::s_folders = list;
    Vista::s_views.clear();
    Vista::s_read = false;
    ++Vista::s_revision;
    return 1;
}
