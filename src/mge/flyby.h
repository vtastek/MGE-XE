#pragma once
// THE FLY-BY (tasks/forge-menu-vistas.md): a save that is loaded from the main menu, out of a vista not too near and not too far from
// where the player stands, is reached by air. This is the way: from the vista's eye over the land to the player, slowly around them until
// the world is ready, then down in a spiral until the camera is behind them, faces what they face, and is in their head. It never stands
// still. Pure arithmetic; renderprocess.cpp draws it.
#include "ipc/loadscreenlink.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace FlyBy {
    // From mge3\loadscreens\pen.txt, where the tuning window (mgeHost64 --loadscreen-tune) keeps them.
    struct Settings {
        float nearest = 1.5f, farthest = 14.0f;   // cells between the vista and the player; farthest 0 = never
        float speed = 1.0f;                        // x the speed that fits the last load's time
        float height = 2200.0f, back = 1500.0f;    // the circle around the player: over their eye, and away from it
        float clear = 1200.0f;                     // over the highest land on the way
        float down = 5.5f;                         // seconds from there into the player's head, in the real world
        float fade = 0.8f;                         // seconds from the vista's light to the world's
        float sky = 3.5f;                          // seconds from the vista's hour and weather to the save's (at most; 0 = never)
        float start = 3.0f;                        // seconds from rest to full speed
        void read() {
            FILE* f = std::fopen("mge3\\loadscreens\\pen.txt", "r");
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
        static constexpr int kN = 96;
        float from[3] = {}, to[3] = {}, z[kN + 1] = {};
        float yaw0 = 0, pitch0 = 0, yaw1 = 0, pitch1 = 0, course = 0;   // radians; 0 = north, up positive
        float length = 0, gone = 0, speed = 0, top = 0, hurry = 1;
        float wait = 0, rise = 3, clock = 0;   // it stays (nearly) at the vista this long, then takes this long to full speed

        void build(const float eye[3], const float right[3], const float fwd[3], const float player[3], float playerYaw, const Settings& s,
                   const LoadScreenLink::Block* land) {
            const float bx = std::sin(playerYaw), by = std::cos(playerYaw);
            for (int i = 0; i < 3; ++i) { from[i] = eye[i]; }
            to[0] = player[0] - bx * s.back; to[1] = player[1] - by * s.back; to[2] = player[2] + s.height;
            yaw0 = std::atan2(-right[1], right[0]); pitch0 = std::asin(std::clamp(fwd[2], -1.0f, 1.0f));
            yaw1 = playerYaw; pitch1 = -std::atan2(s.height, s.back);
            const float dx = to[0] - from[0], dy = to[1] - from[1];
            length = std::sqrt(dx * dx + dy * dy); course = std::atan2(dx, dy);
            const auto topAt = [&](float x, float y) {   // the highest land here and one cell around
                float t = 0.0f;
                constexpr int half = LoadScreenLink::kLandSpan / 2;
                const int cx = (int)std::floor(x / 8192.0f - 0.5f), cy = (int)std::floor(y / 8192.0f - 0.5f);
                for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {   // the four cells nearest
                    const int ix = cx + i + half, iy = cy + j + half;
                    if (land && ix >= 0 && iy >= 0 && ix < LoadScreenLink::kLandSpan && iy < LoadScreenLink::kLandSpan) { t = std::max(t, 8.0f * (float)land->top[iy * LoadScreenLink::kLandSpan + ix]); }
                }
                return t;
            };
            to[2] = std::max(to[2], std::min(topAt(to[0], to[1]) + 300.0f, player[2] + 2.0f * s.height));
            float raw[kN + 1];
            for (int i = 0; i <= kN; ++i) {
                const float u = (float)i / kN, line = from[2] + (to[2] - from[2]) * u;
                const float over = std::max(line, topAt(from[0] + dx * u, from[1] + dy * u) + s.clear) - line;
                raw[i] = over * ease(u / 0.2f) * ease((1.0f - u) / 0.25f);
            }
            for (int i = 0; i <= kN; ++i) {   // round: a mean over a sixth of the way
                float sum = 0.0f, w = 0.0f;
                for (int k = -8; k <= 8; ++k) { const float g = 1.0f - std::fabs((float)k) / 9.0f; sum += g * raw[std::clamp(i + k, 0, kN)]; w += g; }
                z[i] = sum / w * ease((float)i / 8.0f) * ease((float)(kN - i) / 8.0f);
            }
            gone = speed = clock = wait = 0.0f; hurry = 1.0f; rise = std::max(0.3f, s.start);
        }
        bool there() const { return gone >= length - 1.0f; }
        void step(float dt, float seconds, bool ready) {   // `seconds` = what the whole way should take; ready = the world waits for us
            clock += dt;
            hurry += ((ready ? 1.35f : 1.0f) - hurry) * std::min(1.0f, dt * 0.8f);
            top = 1.35f * length / std::max(1.5f, seconds) * hurry;
            const float rest = std::max(0.0f, length - gone), brake = top / (0.24f * std::max(1.5f, seconds));
            speed = std::min({ top * ease((clock - wait) / rise) + 0.004f * top * ease(clock), top, std::sqrt(2.0f * brake * rest) + 1.0f });
            gone = std::min(length, gone + speed * dt);
        }
        void at(float eye[3], float& yaw, float& pitch, float& landing) const {
            const float u = length > 0.0f ? gone / length : 1.0f;
            for (int i = 0; i < 3; ++i) { eye[i] = from[i] + (to[i] - from[i]) * u; }
            const float k = std::clamp(u, 0.0f, 1.0f) * kN;
            const int i = std::min(kN - 1, (int)k);
            eye[2] += z[i] + (z[i + 1] - z[i]) * (k - (float)i);
            const float out = ease(u / 0.35f);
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
        float eye[3] = {}, yaw = 0, pitch = 0, landing = 0, away = 0, pace = 1;

        void build(const float from[3], const float right[3], const float fwd[3], const float player[3], float playerYaw, const Settings& s, const LoadScreenLink::Block* land) {
            const float in = std::atan2(player[0] - from[0], player[1] - from[1]);
            path.build(from, right, fwd, player, in, s, land);
            for (int i = 0; i < 3; ++i) { centre[i] = aim[i] = player[i]; start[i] = path.to[i]; }
            aimYaw = playerYaw; aimPitch = 0.0f;
            const float d[3] = { path.to[0] - player[0], path.to[1] - player[1], path.to[2] - player[2] }, flat = std::sqrt(d[0] * d[0] + d[1] * d[1]);
            az = std::atan2(d[0], d[1]); el = std::atan2(d[2], flat); dist = std::sqrt(flat * flat + d[2] * d[2]);
            left = turnTo(az, playerYaw + 3.14159265f); most = 0.6f * left;
            x = -1.0f; pace = 1.0f; down = std::max(0.2f, s.down);
            const float all[kSlopes] = { 1e6f, 1e6f, 1e6f, 1e6f, 1e6f, 1e6f };
            slopes[0] = 0.0f;
            setRoom(all);
            place();
        }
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
        bool near() const { return path.gone >= path.length - 15.0f; }   // (what is left would be flown on a picture that stands still)
        void step(float dt, float seconds, bool ready) {
            if (x < 0.0f || path.there()) { path.step(dt, seconds, ready); } else { path.step(dt, seconds, true); }
            // Slow while the last picture stands in for the world: it knows no depth, and more than a little of this stretches it.
            pace += ((ready && x < 0.0f ? 0.15f : 1.0f) - pace) * std::min(1.0f, dt * (x < 0.0f ? 5.0f : 1.5f));
            const float on = ease((path.gone / std::max(1.0f, path.length) - 0.7f) / 0.3f);
            const float turn = std::copysign(std::min(std::fabs(most), 0.2f * dt * on * pace * std::min(1.0f, std::fabs(most) / 0.15f)), most);
            az += turn; most -= turn;
            dist *= std::exp(-0.07f * dt * on * pace);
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
