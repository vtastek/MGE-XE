#pragma once
// THE FLY-BY (tasks/forge-menu-vistas.md): a save that is loaded from the main menu, out of a vista not too near and not too far from
// where the player stands, is reached by air. This is the way: from the vista's eye over the land to the player, slower and slower short
// of them for as long as the world is not whole, then on, a little around them, and down in a spiral until the camera is behind them, faces
// what they face, and is in their head. It never stands still. Pure arithmetic; renderprocess.cpp draws it.
#include "../support/xespaths.h"
#include "ipc/loadscreenlink.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace FlyBy {
    // From mgexes\loadscreens\pen.txt, where the tuning window (mgeHost64 --loadscreen-tune) keeps them.
    struct Settings {
        float nearest = 1.5f, farthest = 30.0f;   // cells between the vista and the player; farthest 0 = never
        float speed = 1.0f;                        // x the usual
        float height = 2200.0f, back = 1500.0f;    // the circle around the player: over their eye, and away from it
        float clear = 2500.0f;                     // over the highest thing on the way, land or house
        float down = 5.5f;                         // seconds from there into the player's head, in the real world
        float fade = 0.0f;                         // seconds of blending into the world; 0 = none: it is seen first from as far as distant land ends in play
        float sky = 3.5f;                          // seconds from the vista's hour and weather to the save's (at most; 0 = never)
        float start = 3.0f;                        // seconds from rest to full speed
        void read() {
            FILE* f = std::fopen(XES_DIR "loadscreens\\pen.txt", "r");
            if (!f) { return; }
            char key[32];
            float v;
            while (std::fscanf(f, "%31s %f", key, &v) == 2) {
                const struct { const char* k; float* to; } all[] = { { "flynear", &nearest }, { "flyfar", &farthest }, { "flyspeed", &speed }, { "flyheight", &height },
                                                                      { "flyback", &back }, { "flyclear", &clear }, { "flydown", &down }, { "flyfade", &fade }, { "flysky", &sky }, { "flystart", &start } };
                for (const auto& a : all) { if (std::strcmp(a.k, key) == 0) { *a.to = v; } }
            }
            std::fclose(f);
        }
    };

    inline float ease(float x) { x = std::clamp(x, 0.0f, 1.0f); return x * x * x * (x * (6.0f * x - 15.0f) + 10.0f); }
    inline float turnTo(float from, float to) { return std::remainder(to - from, 6.2831853f); }

    struct Path {
        static constexpr int kN = 256;
        static constexpr float kOver = 900.0f;     // at the end no nearer than this over anything (on the way: Settings::clear)
        float from[3] = {}, to[3] = {}, z[kN + 1] = {}, land01[kN + 1] = {};   // z = the way's height
        float lift = 0, lifting = 1, low = 0;      // it rises this much, in so many seconds, over the vista; the nearest it comes to anything below
        float yaw0 = 0, pitch0 = 0, yaw1 = 0, pitch1 = 0, course = 0;   // radians; 0 = north, up positive
        float length = 0, gone = 0, speed = 0, top = 0;
        float wait = 0, rise = 3, clock = 0;   // it stays (nearly) at the vista this long, then takes this long to full speed

        void build(const float eye[3], const float right[3], const float fwd[3], const float player[3], float playerYaw, const Settings& s,
                   const LoadScreenLink::Block* land) {
            const float bx = std::sin(playerYaw), by = std::cos(playerYaw);
            for (int i = 0; i < 3; ++i) { from[i] = eye[i]; }
            to[0] = player[0] - bx * s.back; to[1] = player[1] - by * s.back; to[2] = player[2] + s.height;
            yaw0 = std::atan2(-right[1], right[0]); pitch0 = std::asin(std::clamp(fwd[2], -1.0f, 1.0f));
            yaw1 = playerYaw; pitch1 = -std::atan2(s.height, s.back);
            // The highest thing, land, rock, tree or house, within r of a place.
            const auto topAt = [&](float x, float y, float r) {
                constexpr int span = LoadScreenLink::kRiseSpan, half = span / 2;
                std::uint8_t t = 0;
                if (!land) { return 0.0f; }
                const int x0 = std::max(0, (int)std::floor((x - r) / 2048.0f) + half), x1 = std::min(span - 1, (int)std::floor((x + r) / 2048.0f) + half);
                const int y0 = std::max(0, (int)std::floor((y - r) / 2048.0f) + half), y1 = std::min(span - 1, (int)std::floor((y + r) / 2048.0f) + half);
                for (int j = y0; j <= y1; ++j) for (int i = x0; i <= x1; ++i) { t = std::max(t, land->rise[j * span + i]); }
                return 128.0f * (float)t;
            };
            for (int n = 0; n < 3; ++n) {   // the circle over what stands there too, and then as much wider
                to[2] = std::max(to[2], player[2] + std::min(topAt(to[0], to[1], 2000.0f) + kOver - player[2], 3.0f * s.height));
                const float back = s.back * (to[2] - player[2]) / std::max(1.0f, s.height);
                to[0] = player[0] - bx * back; to[1] = player[1] - by * back;
            }
            const float dx = to[0] - from[0], dy = to[1] - from[1];
            length = std::sqrt(dx * dx + dy * dy); course = std::atan2(dx, dy);
            // Its height: at every place the most that is needed within twice `soft` of it, and the mean of that within `soft`: never
            // lower than needed and never a jerk. `soft` closes at both ends.
            const float ds = std::max(1.0f, length) / kN;
            float need[kN + 1], top[kN + 1], soft[kN + 1];
            for (int i = 0; i <= kN; ++i) {
                const float u = (float)i / kN, end = (1.0f - u) * length;
                land01[i] = topAt(from[0] + dx * u, from[1] + dy * u, 1000.0f);
                need[i] = std::max(from[2] + (to[2] - from[2]) * u, land01[i] + kOver + (std::max(kOver, s.clear) - kOver) * ease(end / 12000.0f));
                soft[i] = std::min({ 9000.0f, 0.35f * end, 2500.0f + 0.5f * u * length }) / ds;
            }
            need[kN] = to[2];
            for (int i = 0; i <= kN; ++i) {
                top[i] = need[i];
                const int r = (int)std::ceil(2.0f * soft[i]);
                for (int k = std::max(0, i - r); k <= std::min(kN, i + r); ++k) { top[i] = std::max(top[i], need[k]); }
            }
            low = 1e9f;
            for (int i = 0; i <= kN; ++i) {
                float sum = 0.0f, w = 0.0f;
                const int r = (int)soft[i];
                for (int k = -r; k <= r; ++k) { const float g = 1.0f - std::fabs((float)k) / (soft[i] + 1.0f); sum += g * top[std::clamp(i + k, 0, kN)]; w += g; }
                z[i] = sum / w;
                low = std::min(low, z[i] - land01[i]);
            }
            z[kN] = to[2];
            lift = z[0] - from[2]; lifting = std::clamp(lift / 900.0f, 1.5f, 4.5f);   // up from the vista before it goes
            gone = speed = clock = turned = turning = 0.0f; wait = lift > 100.0f ? 0.6f * lifting : 0.0f; rise = std::max(0.3f, s.start);
        }
        // Morrowind's own world takes the camera over here, this far from the end: whole, and too far away to see it change.
        float gate() const { return length - std::min(2.5f * 8192.0f, 0.45f * length); }

        // As fast or as slow as the load needs: `plan` gets the seconds in which the gate is to be reached, every step what is left of
        // them (the load turns out shorter or longer), and the speed for that is found anew: up to it, on at it, down to `cross`.
        static constexpr float kLast = 3.4f;       // seconds from the gate to the end, if the way there was fast enough
        float cross = 0, brake = 1, most = 5.0f * 8192.0f;   // units a second at the gate; what it slows down by; the fastest it flies
        float turned = 0, turning = 0;             // how much of the turn from the vista's view to the way's own is done, and how fast it goes
        static constexpr float kTurn = 0.85f;      // radians a second at most, however fast it flies
        float up = 1;                              // what it gathers speed by
        float takes(float v, float rest) const {   // seconds to the gate with v on the way
            const float gain = v > speed ? up : brake, d0 = std::fabs(v * v - speed * speed) / (2.0f * gain), d1 = v > cross ? (v * v - cross * cross) / (2.0f * brake) : 0.0f;
            return d0 + d1 >= rest ? 0.0f : std::fabs(v - speed) / gain + (rest - d0 - d1) / std::max(1.0f, v) + (v > cross ? (v - cross) / brake : 0.0f);
        }
        float fastEnough(float rest, float seconds) const {
            float lo = 0.0f, hi = most;
            if (takes(hi, rest) > seconds) { return hi; }
            for (int i = 0; i < 24; ++i) { const float v = 0.5f * (lo + hi); (takes(v, rest) > seconds ? lo : hi) = v; }
            return lo;
        }
        // Returns the seconds it will take: more than asked when the way is too far for them.
        float plan(float seconds, float speedTimes) {
            most = 5.0f * 8192.0f * std::max(0.1f, speedTimes);
            const float rest = gate();
            cross = std::min(2.0f * (length - rest) / kLast, most);
            wait = std::min(wait, 0.3f * seconds);
            const float moves = std::max(1.0f, seconds - wait);
            const float mean = std::min(rest / moves, 0.7f * most);
            rise = std::min(rise, 0.5f * moves);
            up = 1.6f * mean / rise; brake = std::max(cross * cross / (2.0f * std::max(1.0f, length - rest)), 1.6f * mean / (0.4f * moves));
            float t = moves;
            while (takes(fastEnough(rest, t), rest) > t + 0.05f && t < 60.0f) { t += 0.1f; }
            return wait + t;
        }
        void step(float dt, float seconds, bool whole) {   // seconds = until the gate is to be reached; whole = the world is all there
            clock += dt;
            const float rest = gate() - gone, on = ease((clock - wait) / 1.2f);
            float want;
            if (rest > 0.0f) {
                top = fastEnough(rest, std::max(0.1f, seconds - std::max(0.0f, wait - clock)));
                if (whole) { top = std::max(top, seconds < 0.6f ? cross : std::min(speed, cross)); }   // (nothing to slow down for any more)
                want = std::min(top, std::sqrt((whole ? cross * cross : 0.0f) + 2.0f * brake * rest) + 20.0f);
                want = want * on + 0.004f * top * ease(clock);
            } else { want = std::min(std::max(cross, speed), std::sqrt(cross * cross / std::max(1.0f, length - gate()) * std::max(0.0f, length - gone)) + 1.0f); }
            speed += std::clamp(want - speed, -2.5f * brake * dt, (whole ? std::max(up, 0.4f * cross) : up) * (0.15f + 0.85f * on) * dt);
            gone = std::min(whole ? length : std::max(gone, gate() - 1.0f), gone + std::max(0.0f, speed) * dt);
            const float most = kTurn / std::max(0.2f, std::fabs(turnTo(yaw0, course))), to = ease(gone / std::max(1.0f, length) / 0.35f);
            turning += std::clamp(std::min(most, 5.0f * (to - turned)) - turning, -4.0f * most * dt, 2.5f * most * dt);
            turned = std::clamp(turned + turning * dt, 0.0f, 1.0f);
        }
        // Level ground for a picture that is shown from a little beside where it was taken: the highest land here, and never close under the
        // camera (too low only shifts it too little, too high tears it).
        float ground(float eyeZ) const { return std::min(land01[std::clamp((int)(kN * gone / std::max(1.0f, length)), 0, kN)], eyeZ - 1200.0f); }
        void at(float eye[3], float& yaw, float& pitch, float& landing) const {
            const float u = length > 0.0f ? gone / length : 1.0f;
            for (int i = 0; i < 2; ++i) { eye[i] = from[i] + (to[i] - from[i]) * u; }
            const float k = std::clamp(u, 0.0f, 1.0f) * kN;
            const int i = std::min(kN - 1, (int)k);
            eye[2] = z[i] + (z[i + 1] - z[i]) * (k - (float)i) - lift * (1.0f - ease(clock / lifting));
            const float out = turned;
            landing = ease((u - 0.6f) / 0.4f);
            yaw = yaw0 + turnTo(yaw0, course) * out;
            pitch = pitch0 + (-0.2f - pitch0) * out;
            yaw += turnTo(yaw, yaw1) * landing;
            pitch += (pitch1 - pitch) * landing;
        }
    };

    struct Way {
        Path path;
        float centre[3] = {}, az = 0, dist = 0, el = 0;      // the circle: where the camera is from the player (0 = north of them)
        float left = 0, most = 0, start[3] = {};             // of the turn to the player's back, what the circle may take of it
        float aim[3] = {}, aimYaw = 0, aimPitch = 0;   // where it ends
        static constexpr int kSlopes = 6;
        static constexpr float slope(int i) { return 0.17f + 0.23f * (float)i; }   // radians over level: 10 to 76 degrees
        float open[kSlopes] = { 1e6f, 1e6f, 1e6f, 1e6f, 1e6f, 1e6f };   // how far from the player's eye nothing is in the way there, behind them
        float x = -1.0f, down = 4.0f;                        // the way down, 0..1; < 0 = still circling
        float eye[3] = {}, yaw = 0, pitch = 0, landing = 0, away = 0;

        void build(const float from[3], const float right[3], const float fwd[3], const float player[3], float playerYaw, const Settings& s, const LoadScreenLink::Block* land) {
            const float in = std::atan2(player[0] - from[0], player[1] - from[1]);
            path.build(from, right, fwd, player, in, s, land);
            for (int i = 0; i < 3; ++i) { centre[i] = aim[i] = player[i]; start[i] = path.to[i]; }
            aimYaw = playerYaw; aimPitch = 0.0f;
            const float d[3] = { path.to[0] - player[0], path.to[1] - player[1], path.to[2] - player[2] }, flat = std::sqrt(d[0] * d[0] + d[1] * d[1]);
            az = std::atan2(d[0], d[1]); el = std::atan2(d[2], flat); dist = std::sqrt(flat * flat + d[2] * d[2]);
            left = turnTo(az, playerYaw + 3.14159265f); most = 0.6f * left;
            x = -1.0f; down = std::max(0.2f, s.down);
            const float all[kSlopes] = { 1e6f, 1e6f, 1e6f, 1e6f, 1e6f, 1e6f };
            slopes[0] = 0.0f;
            setRoom(all);
            place();
        }
        static constexpr float kDownFrom = 1500.0f;   // units before the way's end
        static constexpr float kBehind = 140.0f;   // over the player's shoulders first, then in
        static float down01(float f) { const float g = 0.08f + 0.92f * std::min(1.0f, f / 0.78f); return (ease(g) - ease(0.08f)) / (1.0f - ease(0.08f)); }   // (already on the move)
        float far(float f) const { return (kBehind + (dist - kBehind) * (1.0f - (f > 0.0f ? down01(f) : 0.0f))) * (1.0f - ease((f - 0.66f) / 0.34f)); }
        // The slope all the way down: at each place the flattest with room for the camera, the steepest of these a little before and
        // after it, and the mean of that: never flatter than there is room for, and without a jerk.
        static constexpr int kPlan = 100, kReach = 8;
        float slopes[kPlan + 1] = {};
        void setRoom(const float room[kSlopes]) {
            if (slopes[0] > 0.0f && !std::memcmp(open, room, sizeof open)) { return; }
            std::memcpy(open, room, sizeof open);
            float need[kPlan + 1], top[kPlan + 1];
            for (int i = 0; i <= kPlan; ++i) {
                const float r = 1.12f * far((float)i / kPlan);
                int k = 0;
                while (k + 1 < kSlopes && open[k] < r) { ++k; }
                need[i] = slope(k);
            }
            for (int i = 0; i <= kPlan; ++i) { top[i] = 0.0f; for (int k = -kReach; k <= kReach; ++k) { top[i] = std::max(top[i], need[std::clamp(i + k, 0, kPlan)]); } }
            for (int i = 0; i <= kPlan; ++i) {
                float sum = 0.0f, w = 0.0f;
                for (int k = -kReach; k <= kReach; ++k) { const float g = 1.0f - std::fabs((float)k) / (kReach + 1.0f); sum += g * top[std::clamp(i + k, 0, kPlan)]; w += g; }
                slopes[i] = sum / w;
            }
        }
        float lowest(float f) const {
            const float k = std::clamp(f, 0.0f, 1.0f) * kPlan;
            const int i = std::min(kPlan - 1, (int)k);
            return slopes[i] + (slopes[i + 1] - slopes[i]) * (k - (float)i);
        }
        // whole = the world is all there, shown = and it is what we see: only then the way down begins, before the way here ends.
        void step(float dt, float seconds, bool whole, bool shown) {
            path.step(dt, seconds, whole);
            if (shown && x < 0.0f && path.gone >= path.length - kDownFrom) { x = 0.0f; }
            const float on = ease((path.gone / std::max(1.0f, path.length) - 0.7f) / 0.3f);
            const float turn = std::copysign(std::min(std::fabs(most), 0.2f * dt * on * std::min(1.0f, std::fabs(most) / 0.15f)), most);
            az += turn; most -= turn;
            dist *= std::exp(-0.07f * dt * on);
            if (x >= 0.0f) { x = std::min(1.0f, x + dt / down); }
            place();
        }
        void place() {
            const float f = std::max(0.0f, x);
            const float a = az + turnTo(az, aimYaw + 3.14159265f) * ease((f - 0.05f) / 0.72f);
            const float r = far(f), l = el + (lowest(f) - el) * ease((f - 0.05f) / 0.45f);
            float c[3], o[3], p[3], py, pp;
            for (int i = 0; i < 3; ++i) { c[i] = centre[i] + (aim[i] - centre[i]) * ease(f / 0.5f); }
            o[0] = c[0] + r * std::cos(l) * std::sin(a); o[1] = c[1] + r * std::cos(l) * std::cos(a); o[2] = c[2] + r * std::sin(l);
            path.at(p, py, pp, landing);
            const float rest = 1.0f - ease(f / 0.6f);   // what is left of the way in
            for (int i = 0; i < 3; ++i) { eye[i] = o[i] + (p[i] - start[i]) * rest; }
            const float d[3] = { c[0] - eye[0], c[1] - eye[1], c[2] - eye[2] }, flat = std::sqrt(d[0] * d[0] + d[1] * d[1]);
            away = std::sqrt(flat * flat + d[2] * d[2]);
            // Looks at the player; at the end with them. (Close by the direction says nothing: there it is the way it came.)
            const float own = ease((f - 0.6f) / 0.38f);
            float ty = a + 3.14159265f, tp = -l;
            if (away > 100.0f) { ty = std::atan2(d[0], d[1]); tp = std::atan2(d[2], flat); }
            path.yaw1 = ty; path.pitch1 = tp;
            path.at(p, yaw, pitch, landing);
            yaw += turnTo(yaw, aimYaw) * own;
            pitch += (aimPitch - pitch) * own;
        }
    };
}
