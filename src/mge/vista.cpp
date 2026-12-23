#include "vista.h"
#include "support/log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace Vista {
    static const char* const kFile = "mge3\\vistas\\vistas.txt";
    static std::vector<View> s_views;
    static bool s_read = false;

    static bool readFloats(std::istream& in, float* p, int n) {
        for (int i = 0; i < n; ++i) { if (!(in >> p[i])) { return false; } }
        return true;
    }

    // One view = a "vista <name>" line, then its value lines, in any order; an unknown word is skipped.
    const std::vector<View>& views() {
        if (s_read) { return s_views; }
        s_read = true;
        std::ifstream f(kFile);
        std::string line, word;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            if (!(in >> word) || word[0] == '#') { continue; }
            if (word == "vista") { s_views.emplace_back(); in >> s_views.back().name; continue; }
            if (s_views.empty()) { continue; }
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
        LOG::logline(">> [vista] %zu views in %s", s_views.size(), kFile);
        return s_views;
    }

    static void put(FILE* f, const char* word, const float* p, int n) {
        std::fprintf(f, "%s", word);
        for (int i = 0; i < n; ++i) { std::fprintf(f, " %.7g", p[i]); }
        std::fprintf(f, "\n");
    }

    void append(const View& v) {
        views();
        bool found = false;
        for (View& o : s_views) { if (o.name == v.name) { o = v; found = true; } }
        if (!found) { s_views.push_back(v); }
        FILE* f = std::fopen(kFile, "w");
        if (!f) { LOG::logline("!! [vista] cannot write %s", kFile); return; }
        std::fprintf(f, "# Main menu vistas. Saved from the running game; delete a block to drop a view.\n");
        for (const View& o : s_views) {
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
                std::fprintf(f, "sky %s ", s.mesh.c_str());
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
