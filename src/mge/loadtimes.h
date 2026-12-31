#pragma once
// How long a load will take: every load of a save is remembered by the cell it ended in (mgexes\loadtimes.txt), the fly-by (flyby.h)
// takes its time from it. Main thread only.
#include "../support/xespaths.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace LoadTimes {
    struct Place { int x, y; float seconds; int flight; };   // flight = measured under a fly-by, from the main menu; else behind the loading screen
    inline std::vector<Place>& all() {
        static std::vector<Place> s_all = [] {
            std::vector<Place> v;
            if (std::FILE* f = std::fopen(XES_DIR "loadtimes.txt", "r")) {
                Place p;
                while (v.size() < 400 && std::fscanf(f, "%d %d %f %d", &p.x, &p.y, &p.seconds, &p.flight) == 4) { if (p.seconds > 0.2f && p.seconds < 120.0f) { v.push_back(p); } }
                std::fclose(f);
            }
            return v;
        }();
        return s_all;
    }
    inline int cell(float at) { return (int)std::floor(at / 8192.0f); }
    // known = this very place, or a neighbour of it. Elsewhere the nearest three count, the nearer the more; before any load a guess.
    inline float guess(const float at[3], bool& known) {
        const int x = cell(at[0]), y = cell(at[1]);
        std::vector<std::pair<float, float>> near;   // distance, seconds
        for (const Place& p : all()) { near.push_back({ std::hypot((float)(p.x - x), (float)(p.y - y)), p.seconds }); }
        std::sort(near.begin(), near.end());
        known = !near.empty() && near[0].first < 1.5f;
        if (near.empty()) { return 5.0f; }
        float sum = 0.0f, w = 0.0f;
        for (std::size_t i = 0; i < near.size() && i < 3; ++i) {
            if (known && near[i].first >= 1.5f) { break; }
            const float k = 1.0f / (0.05f + near[i].first * near[i].first);
            sum += k * near[i].second; w += k;
        }
        return sum / w;
    }
    // A flight's own times count for more: other loads (from in play) take a little longer.
    inline void note(const float at[3], float seconds, bool flight) {
        if (!(seconds > 0.2f && seconds < 120.0f)) { return; }
        const int x = cell(at[0]), y = cell(at[1]);
        std::vector<Place>& v = all();
        Place now = { x, y, seconds, flight ? 1 : 0 };
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (v[i].x != x || v[i].y != y) { continue; }
            if (v[i].flight && !flight) { return; }
            if (v[i].flight == now.flight) { now.seconds = 0.4f * v[i].seconds + 0.6f * seconds; }
            v.erase(v.begin() + (std::ptrdiff_t)i);
            break;
        }
        v.push_back(now);   // the newest last
        if (v.size() > 300) { v.erase(v.begin()); }
        if (std::FILE* f = std::fopen(XES_DIR "loadtimes.txt", "w")) {
            for (const Place& p : v) { std::fprintf(f, "%d %d %.2f %d\n", p.x, p.y, p.seconds, p.flight); }
            std::fclose(f);
        }
    }
}
