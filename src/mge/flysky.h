#pragma once
// THE FLY-BY'S SKY (tasks/forge-menu-vistas.md): before the camera leaves the vista, its hour and weather run on to the save's. The
// light of any hour is computed as Morrowind does it, out of the weather controller, which is there at the main menu (offsets: MWSE,
// TES3Weather.h and TES3WeatherController.h; the moons' rounds: OpenMW, weather.cpp). It gives back what the saved vistas hold to two
// digits; what is left of a difference goes away on the way.
#include "configuration.h"
#include "vista.h"
#include "worldcontroller_view.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace FlyBy {
    struct Sky {
        bool on = false;
        float hour0 = 0, hours = 0, seconds = 0, day = 1;   // hours = how far the clock goes, back or on; day = the save's days passed
        int was = 0, will = 0;                              // the weathers
        int   after = -1;                                   // the save was in the middle of a change: the other one of its two (-1 = none),
        float share = 0.0f;                                 // and how much of that one there is
        float gone = 0;                                     // seconds of it
        float thin = 1.0f;                                  // what is left of the first weather's clouds at the end (settled: at the start)
        float stars = 1.0f;                                 // so much brighter than the night has them
        int   ownPhase = -1;                                // the end's moons stand in this phase (< 0 = the day's)
        float discs = -1.0f;                                // the end's moons are so far in, the vista's own out (< 0 = by the hour)
        bool still = false;                                 // the moons stand where the end has them, all the way
        bool settled = false;                               // the moons are the right ones from the start; stars and moons go as the clouds close
        Vista::View first;

        struct Tone { float sun[3], amb[3], fog[3], sky[3], sunMult, ambMult, sunDay, ambDay, fogStart, fogEnd, glare, wind; };

        static float at(const void* p, std::size_t offset) { return *reinterpret_cast<const float*>(static_cast<const char*>(p) + offset); }
        static const void* weather(int i) {
            const void* c = MGE::WorldControllerView::weatherController();
            return c && i >= 0 && i < 10 ? *reinterpret_cast<void* const*>(static_cast<const char*>(c) + 0x14 + 4 * i) : nullptr;
        }
        // How hard a weather rains (weatherwire.h rainAmount): the drops Rain and Thunderstorm carry.
        static float rains(int i) {
            const char* w = static_cast<const char*>(weather(i));
            return !w || (i != 4 && i != 5) ? 0.0f : std::clamp((float)*reinterpret_cast<const int*>(w + (i == 4 ? 0x430 : 0x860)) / 650.0f, 0.0f, 1.0f);
        }
        // Do the moons show in it? Not where the weather has no glare: Morrowind takes them away, and their light with them.
        static float moonsIn(int i) { const void* w = weather(i); return w && at(w, 0x0C) > 0.01f ? 1.0f : 0.0f; }
        static const char* clouds(int i) { const void* w = weather(i); return w ? static_cast<const char*>(w) + 0x104 : ""; }
        static float luma(const float c[3]) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }
        static float smooth(float x) { x = std::clamp(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }

        // One of a weather's colours at an hour. row = its sunrise colour, day, sunset and night follow; times = the controller's
        // four times around sunrise and sunset for this kind of colour.
        static void colour(const void* w, std::size_t row, std::size_t times, float hour, float out[3]) {
            const void* c = MGE::WorldControllerView::weatherController();
            const float rise = at(c, 0xDC), set = at(c, 0xE0);
            const float a = rise - at(c, times), b = rise + at(c, 0xE4) + at(c, times + 4), d = set - at(c, times + 8), e = set + at(c, 0xE8) + at(c, times + 12);
            int from = 3, to = 3;
            float t = 0.0f;
            const auto around = [&](float x0, float x1, int before, int mid, int after) {
                const float half = std::max(0.01f, 0.5f * (x1 - x0)), m = 0.5f * (x0 + x1);
                from = mid; to = hour <= m ? before : after; t = std::fabs(hour - m) / half;
            };
            if (hour >= a && hour <= b) { around(a, b, 3, 0, 1); }
            else if (hour > b && hour < d) { from = to = 1; }
            else if (hour >= d && hour <= e) { around(d, e, 1, 2, 3); }
            for (int i = 0; i < 3; ++i) { const float p = at(w, row + 12 * from + 4 * i), q = at(w, row + 12 * to + 4 * i); out[i] = p + (q - p) * t; }
        }
        static Tone tone(int i, float hour) {
            Tone t = {};
            const void* w = weather(i);
            colour(w, 0xA4, 0x120, hour, t.sun); colour(w, 0x14, 0xF0, hour, t.amb);
            colour(w, 0x44, 0x100, hour, t.fog); colour(w, 0x74, 0x110, hour, t.sky);
            t.sunMult = Configuration.Lighting.SunMult[i]; t.ambMult = Configuration.Lighting.AmbMult[i];
            const float day[2][3] = { { at(w, 0xB0), at(w, 0xB4), at(w, 0xB8) }, { at(w, 0x20), at(w, 0x24), at(w, 0x28) } };
            t.sunDay = luma(day[0]); t.ambDay = luma(day[1]);
            const float far = Configuration.DL.FogD[i];
            t.fogEnd = 8192.0f * std::max(0.875f, far * Configuration.DL.AboveWaterFogEnd);
            t.fogStart = 8192.0f * far * Configuration.DL.AboveWaterFogStart - 0.01f * Configuration.DL.FgOD[i] * t.fogEnd;
            t.glare = std::clamp(at(w, 0x0C), 0.0f, 1.0f);
            t.wind = at(w, 0x100);
            return t;
        }
        // What of the host's inputs hangs on hour and weather (renderprocess.cpp, `lighting` and `waterParams`).
        struct Look { float v[19]; };
        static constexpr int kLight[16] = { 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 28, 29, 30, 38, 39 };   // then the water's own colour
        static Tone between(const Tone& a, const Tone& b, float u) {
            static_assert(sizeof(Tone) % sizeof(float) == 0);
            Tone o;
            const float *p = reinterpret_cast<const float*>(&a), *q = reinterpret_cast<const float*>(&b);
            for (std::size_t i = 0; i < sizeof(Tone) / sizeof(float); ++i) { reinterpret_cast<float*>(&o)[i] = p[i] + (q[i] - p[i]) * u; }
            return o;
        }
        Look look(float hour, float t, float u) const {
            const Tone a = tone(was, hour), b = u > 0.0f ? between(tone(will, hour), tone(after, hour), u) : tone(will, hour);
            const auto mix = [t](float x, float y) { return x + (y - x) * t; };
            const float sm = mix(a.sunMult, b.sunMult), am = mix(a.ambMult, b.ambMult);
            float sun[3], amb[3], fog[3], sky[3];
            for (int i = 0; i < 3; ++i) { sun[i] = mix(a.sun[i], b.sun[i]); amb[i] = mix(a.amb[i], b.amb[i]); fog[i] = mix(a.fog[i], b.fog[i]); sky[i] = mix(a.sky[i], b.sky[i]); }
            const void* c = MGE::WorldControllerView::weatherController();
            const float up = std::clamp(0.5f * std::min(hour - at(c, 0xDC), at(c, 0xE0) + at(c, 0xE8) - hour), 0.0f, 1.0f) * mix(a.glare, b.glare);
            const float disc = 1.0f - (1.0f - up) * (1.0f - up);
            Look l = { { sm * sun[0], sm * sun[1], sm * sun[2], am * amb[0], am * amb[1], am * amb[2], fog[0], fog[1], fog[2],
                         mix(a.fogStart, b.fogStart), mix(a.fogEnd, b.fogEnd), sky[0], sky[1], sky[2],
                         luma(sun) * 0.986772f / std::max(1e-3f, mix(a.sunDay, b.sunDay)), luma(amb) * 0.552182f / std::max(1e-3f, mix(a.ambDay, b.ambDay)),
                         disc * sun[0] * 0.03f + fog[0] * 0.225f, disc * sun[1] * 0.04f + fog[1] * 0.24f, disc * sun[2] * 0.05f + fog[2] * 0.255f } };
            return l;
        }
        // The sun's way: x from -4 (rises) to 4 (sets) by day and back by night, its height what is left to 4, under the ground at night.
        static void sun(float hour, float& x, float& z) {
            const void* c = MGE::WorldControllerView::weatherController();
            const float rise = at(c, 0xDC), set = at(c, 0xE0) + at(c, 0xE8), day = std::max(1.0f, set - rise);
            const float h = hour < rise ? hour + 24.0f : hour;
            const bool night = h > set;
            x = night ? 4.0f - 8.0f * (h - set) / std::max(1.0f, 24.0f - day) : 8.0f * (h - rise) / day - 4.0f;
            z = (night ? -1.0f : 1.0f) * (4.0f - std::fabs(x));
        }
        // A moon at an hour: which = 0 Secunda, 1 Masser. shown = 0..1; phase as MWSE counts (0 new, 4 full).
        static void moon(int which, float days, float hour, float dir[3], float& shown, int& phase) {
            constexpr float rad = 0.0174532925f;
            const float add = which ? 1.0f : 1.2f, perHour = which ? 180.0f / 23.0f : 9.0f, axis = (which ? 35.0f : 50.0f) * rad, low = which ? 39.5f : 29.5f;
            const auto rises = [&](float d) { return add * (1.0f + std::fmod(d + 15.0f, 24.0f)); };   // (the days wrap, not the hours: measured on days 10 and 15)
            float a = 0.0f;
            const bool today = hour >= rises(days);
            if (today) { a = perHour * (hour - rises(days)); }
            else if (rises(days - 1.0f) < 24.0f) { a = perHour * (24.0f - rises(days - 1.0f) + hour); }
            if (a >= 180.0f) { a = 0.0f; }
            phase = (((int)days + (today ? 1 : 0)) / 3 + 4) % 8;
            dir[0] = -std::cos(a * rad) * std::sin(axis); dir[1] = std::cos(a * rad) * std::cos(axis); dir[2] = std::sin(a * rad);
            shown = smooth((std::min(a - low, 180.0f - low - a)) / 4.0f) * (hour < 14.0f ? smooth((10.0f - hour) / 3.0f) : smooth(hour - 14.0f));
        }

        bool begin(const Vista::View& from, float hour, int weatherThen, float days, float most, int other = -1, float ofOther = 0.0f) {
            after = -1; share = 0.0f;
            on = settled = still = false; discs = -1.0f; ownPhase = -1; stars = thin = 1.0f;
            first = from; gone = 0.0f; day = days;
            was = std::clamp(from.weather.cur, 0, 9); will = weatherThen;
            if (other >= 0 && other < 10 && other != will && weather(other)) {   // to the nearer of the two first, then as far as it was
                after = other; share = ofOther;
                if (after == was || (will != was && share > 0.5f)) { std::swap(will, after); share = 1.0f - share; }
            }
            hour0 = from.water[11];
            const void* c = MGE::WorldControllerView::weatherController();
            if (most <= 0.0f || !from.weather.valid || !c || !weather(was) || !weather(will) || !(at(c, 0xDC) > 0.0f && at(c, 0xE0) > at(c, 0xDC))) { return false; }
            hours = std::fmod(hour - hour0 + 36.0f, 24.0f) - 12.0f;   // the shorter way round
            const float far = std::max(std::fabs(hours) / 5.0f, was == will ? 0.0f : 0.7f);
            seconds = most * std::min(1.0f, 0.25f + 0.75f * far);
            if (std::fabs(hours) < 0.1f && was == will) { seconds = 0.1f; }
            turned[0] = 0.0f;
            pace();
            return on = true;
        }
        float part() const { return smooth(gone / std::max(0.01f, seconds)); }
        float weathered() const {   // how much of the next weather is there
            return settled ? smooth(1.6f * part()) : after >= 0 && was != will ? smooth(gone / std::max(0.01f, 0.65f * seconds)) : part();
        }
        float beyond() const {      // and how much of the one after it
            const float x = gone / std::max(0.01f, seconds);
            return after < 0 ? 0.0f : share * (was != will ? smooth((x - 0.65f) / 0.35f) : smooth(x));
        }
        // The world has its own weather now, and that goes on: after it.
        void follow(int cur, int next, float t, float dt) {
            if (after < 0) { return; }
            const float now = cur == will ? (next == after ? t : 0.0f) : cur == after ? (next == will ? 1.0f - t : 1.0f) : share;
            share += (std::clamp(now, 0.0f, 1.0f) - share) * (1.0f - std::exp(-2.0f * dt));
        }
        // The clock goes slower where the light changes most, around sunrise and sunset: turned[i] = how much of the time is over when
        // it has done i of its kTurns parts.
        static constexpr int kTurns = 64;
        float turned[kTurns + 1] = {};
        void pace() {
            const void* c = MGE::WorldControllerView::weatherController();
            const float dawn = at(c, 0xDC) + 0.2f, dusk = at(c, 0xE0) + at(c, 0xE8) - 0.2f;
            for (int i = 0; i < kTurns; ++i) {
                const float h = hour0 + hours * ((float)i + 0.5f) / kTurns;
                float w = 1.0f;
                for (float mid : { dawn, dusk }) { const float d = std::remainder(h - mid, 24.0f) / 1.3f; w += 7.0f * std::exp(-d * d); }
                if (still) {   // nothing but sky to see: the last of the dusk, a dozen stops in an hour, takes its time too
                    for (float mid : { dawn - 1.2f, dusk + 1.2f }) { const float d = std::remainder(h - mid, 24.0f) / 0.6f; w += 24.0f * std::exp(-d * d); }
                }
                turned[i + 1] = turned[i] + w;
            }
            const float all = turned[kTurns];
            for (float& x : turned) { x /= all; }
        }
        float hour() const {
            const float t = settled ? smooth(2.0f * part() - 1.0f) : part();   // (first the clouds close, then the hours run)
            int i = 0;
            while (i < kTurns - 1 && turned[i + 1] < t) { ++i; }
            const float h = hour0 + hours * ((float)i + (t - turned[i]) / std::max(1e-6f, turned[i + 1] - turned[i])) / kTurns; return h < 0.0f ? h + 24.0f : h >= 24.0f ? h - 24.0f : h;
        }

        // The day and the hour for the moons. The day is the end's, so that midnight on the way is only another minute.
        void moonTime(float& days, float& h) const {
            const float end = hour0 + hours;
            h = hour(); days = day;
            if (still) { h = end - 24.0f * std::floor(end / 24.0f); return; }
            const float last = end - 24.0f * std::floor(end / 24.0f);
            if (hours > 0.0f && h > last + 0.001f) { days -= 1.0f; } else if (hours < 0.0f && h < last - 0.001f) { days += 1.0f; }
        }
        void light(Vista::View& v) const {
            const float t = weathered(), u = beyond(), h = hour();
            const Look then = look(hour0, 0.0f, 0.0f), now = look(h, t, u);
            for (int i = 0; i < 19; ++i) {
                float& to = i < 16 ? v.light[kLight[i]] : v.water[3 + i - 16];
                const float own = i < 16 ? first.light[kLight[i]] : first.water[3 + i - 16];
                to = now.v[i] + (own - then.v[i]) * (1.0f - t);
                if (i != 9) { to = std::max(0.0f, to); }
            }
            float x, z;
            sun(h, x, z);
            const float len = std::sqrt(x * x + 0.75f * 0.75f + 1.0f), disc = std::sqrt(x * x + 0.75f * 0.75f + z * z);
            v.light[0] = x / len; v.light[1] = 0.75f / len; v.light[2] = -1.0f / len;
            v.light[3] = z / disc; v.light[11] = std::atan2(-0.75f, -x);
            const void* c = MGE::WorldControllerView::weatherController();
            v.light[35] = std::max(at(c, 0xDC) - at(c, 0x120) - h, h - at(c, 0xE0) - at(c, 0xE8) - at(c, 0x12C));   // (lit windows)
            v.water[11] = h;
            const void *a = weather(was), *b = weather(will), *e = after >= 0 ? weather(after) : b;
            const auto mix = [&](std::size_t offset) { const float to = at(b, offset) + (at(e, offset) - at(b, offset)) * u; return at(a, offset) + (to - at(a, offset)) * t; };
            const float blows = at(a, 0x100) > 0.001f ? mix(0x100) / at(a, 0x100) : 1.0f;
            v.light[36] = first.light[36] * blows; v.light[37] = first.light[37] * blows;
            IPC::WeatherWire& w = v.weather;
            w.cur = t < 1.0f ? was : will; w.next = will; w.transition = t < 1.0f && was != will ? t : 0.0f;
            if (u > 0.0f) { w.cur = will; w.next = after; w.transition = u; }
            w.cloudsMaxPercent = mix(0xF0); w.landFogDay = mix(0xF4); w.landFogNight = mix(0xF8); w.cloudsSpeed = mix(0xFC); w.windSpeed = mix(0x100);
            w.rainAmount = rains(was) * (1.0f - smooth(t / 0.6f)) + rains(will) * smooth((t - 0.6f) / 0.4f);
            if (u > 0.0f) { w.rainAmount = u < 0.5f ? rains(will) * (1.0f - 2.0f * u) : rains(after) * (2.0f * u - 1.0f); }
            w.rainFall = std::fabs(at(c, 0x17C));
            for (int i = 0; i < 3; ++i) { w.skyColRef[i] = v.light[28 + i]; w.fogColRef[i] = v.light[12 + i]; }
            for (int i = 0; i < 2; ++i) {
                float* lane = i ? w.masser : w.secunda;
                float shown = 0.0f;
                int phase = 0;
                // How much of their light is there: they go behind the clouds, or the vista's own go and the end's come.
                const float lit = settled ? 1.0f - smooth((t - 0.1f) / 0.85f) : t < kMoonsPart ? 1.0f - smooth(t / kMoonsPart) : smooth((t - kMoonsPart) / (0.98f - kMoonsPart)) * (moonsIn(will) + (after >= 0 ? (moonsIn(after) - moonsIn(will)) * u : 0.0f));
                w.moonFlags = (w.moonFlags & 0xFFFF00FF) | ((std::uint32_t)((1.0f - lit) * 255.0f + 0.5f) << 8);
                if (t < kMoonsPart && !settled) { continue; }   // (still the vista's own)
                float md, mh;
                moonTime(md, mh);
                moon(i, md, mh, lane, shown, phase);
                if (ownPhase >= 0) { phase = ownPhase; }
                lane[3] = shown > 0.05f ? (float)phase : -1.0f;
            }
        }

        // Morrowind's sky shapes: a vista has only those that stood in its own sky, so the others come from another one.
        enum Kind { kAsIs, kStar, kSunDisc, kMoonWas, kMoonOf, kCloudWas, kCloudWill };
        static constexpr float kMoonsPart = 0.35f;   // the vista's moons are gone here, the save's (another day's) come
        struct Shape { IPC::SkyDrawWire draw = {}; Kind kind = kAsIs; int which = 0; float from[3] = {}; };
        static const char* phaseName(int phase) {
            static const char* const n[8] = { "new", "one_wax", "half_wax", "three_wax", "full", "three_wan", "half_wan", "one_wan" };
            return n[phase & 7];
        }
        // How much of the stars is there: as much as the weather has glare (starprobe: all in clear and cloudy, 0.25 in fog, else none).
        static float starsIn(int i) { const void* w = weather(i); return w ? std::clamp(at(w, 0x0C), 0.0f, 1.0f) : 1.0f; }
        float opens(float t) const {
            const float then = starsIn(will) + (after >= 0 ? (starsIn(after) - starsIn(will)) * beyond() : 0.0f);
            return starsIn(was) + (then - starsIn(was)) * t;
        }
        // false = nothing to draw now.
        bool shape(const Shape& s, IPC::SkyDrawWire& d) const {
            const float t = weathered(), h = hour();
            d = s.draw;
            if (settled && (s.kind == kStar || s.kind == kMoonOf)) { d.matAlpha *= 1.0f - smooth((t - 0.5f) / 0.5f); }   // (behind the clouds)
            if (s.kind == kStar) { d.matAlpha *= settled ? stars : 1.0f + (stars - 1.0f) * t; }
            if (s.kind == kStar && !settled) { d.matAlpha *= opens(t); }   // (they went out where Morrowind's own sky took over, 12-28)
            if (s.kind == kStar) { d.matAlpha *= std::max(smooth((h - 18.7f) / 0.8f), 1.0f - smooth((h - 5.6f) / 0.8f)); }
            else if (s.kind == kCloudWas) { d.matAlpha *= (1.0f - t) * (settled ? thin : 1.0f); }
            else if (s.kind == kCloudWill && settled) {   // three decks, one after the other, each on its own way: they close in, they do not just appear
                const float k = (float)s.which;
                d.matAlpha *= smooth(2.0f * t - 0.5f * k);
                d.uvOffset[0] += 0.31f * k + 0.05f * k * gone; d.uvOffset[1] += 0.17f * k + (0.10f - 0.03f * k) * gone;
            }
            else if (s.kind == kCloudWill) { d.matAlpha *= t * (1.0f + (thin - 1.0f) * t); }
            else if (s.kind == kAsIs && d.skyClass == IPC::kSkyClassCloud) { d.matAlpha *= 1.0f + (thin - 1.0f) * t; }
            else if (s.kind == kMoonWas) { d.matAlpha *= discs >= 0.0f ? 1.0f - discs : 1.0f - smooth(t / kMoonsPart); }
            else if (s.kind == kSunDisc) {
                float x, z;
                sun(h, x, z);
                d.world[12] = -100.0f * x; d.world[13] = -75.0f; d.world[14] = 100.0f * std::fabs(z);
            } else if (s.kind == kMoonOf) {
                float dir[3], shown;
                int phase;
                float md, mh;
                moonTime(md, mh);
                moon(s.which, md, mh, dir, shown, phase);
                d.matAlpha *= shown * (settled ? 1.0f : discs >= 0.0f ? discs : smooth((t - kMoonsPart) / 0.3f) * (moonsIn(will) + (after >= 0 ? (moonsIn(after) - moonsIn(will)) * beyond() : 0.0f)));
                // The whole shape turned from where it stood: both places are on the same circle through the zenith.
                const float* a = s.from;
                const float cr[3] = { a[1] * dir[2] - a[2] * dir[1], a[2] * dir[0] - a[0] * dir[2], a[0] * dir[1] - a[1] * dir[0] };
                const float co = a[0] * dir[0] + a[1] * dir[1] + a[2] * dir[2], k = 1.0f / std::max(0.01f, 1.0f + co);
                for (int r = 0; r < 4; ++r) {
                    float* m = d.world + 4 * r;
                    const float p[3] = { m[0], m[1], m[2] }, dot = (cr[0] * p[0] + cr[1] * p[1] + cr[2] * p[2]) * k;
                    m[0] = p[0] * co + cr[1] * p[2] - cr[2] * p[1] + cr[0] * dot;
                    m[1] = p[1] * co + cr[2] * p[0] - cr[0] * p[2] + cr[1] * dot;
                    m[2] = p[2] * co + cr[0] * p[1] - cr[1] * p[0] + cr[2] * dot;
                }
            }
            return d.matAlpha > 0.004f;
        }
    };
}
