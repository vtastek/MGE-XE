#pragma once
// A NEW GAME (tasks/forge-menu-vistas.md): from whatever vista stands behind the menu the camera looks up to the moons, rests there, a
// storm closes over them, and it dives to the prison ship, on her way to Seyda Neen, in through her stern: there the game begins. While
// it looks at nothing but sky it changes places. Pure arithmetic; renderprocess.cpp draws it.
#include "flyby.h"

namespace FlyBy {
    struct Voyage {
        static constexpr float kLook = 4.2f, kBeat = 2.6f, kStorm = 3.4f, kDive = 7.0f, kBlack = 0.15f, kAfter = 0.4f;
        static constexpr float kLoad = 1.2f;                // so long before the end Morrowind may start to load: it needs a little less
        static constexpr float kHour = 2.4f, kDays = 2.0f;   // both moons high
        static constexpr int kPhase = 7;                    // ...and thin crescents, whatever the day says
        static constexpr float kLater = kHour;              // the storm comes in the deep of the night and stays there
        static constexpr float kFar = 8000.0f, kNear = 30.0f;    // where the dive begins, and where it hits her: all is black by then, nobody sees it stop
        static constexpr float kWall = 58.0f, kHit = 150.0f;       // the flat of her stern: so far before its end, and so high over the water. With kLens it is all we see
        static constexpr float kLens = 3.2f;                       // (the lens closes in on it in the last second: before the black begins)
        float shipAt[2] = { -44900.0f, -83800.0f }, port[2] = { -10500.0f, -71500.0f };   // open sea, 8000 from any land: the user's mark on a picture (2026-12-25), reached at the first lightning; the harbour
        float stern = 700.0f, high = 330.0f;   // where she is entered: behind her middle, over the water
        float eye0[3] = {}, yaw0 = 0, pitch0 = 0, yawMoon = 0, pitchMoon = 0, course = 0;
        float t = 0, black = 0;                // black = 0..1 on the picture
        bool skip = false;
        float eye[3] = {}, yaw = 0, pitch = 0, ship[16] = {}, wind = 0;

        static constexpr float storm() { return kLook + kBeat; }
        static constexpr float dive() { return storm() + kStorm; }
        static constexpr float in() { return dive() + kDive; }
        void begin(const float from[3], const float right[3], const float fwd[3], const float masser[3], const float secunda[3]) {
            std::memcpy(eye0, from, sizeof eye0);
            yaw0 = std::atan2(-right[1], right[0]); pitch0 = std::asin(std::clamp(fwd[2], -1.0f, 1.0f));
            const float m[3] = { masser[0] + secunda[0], masser[1] + secunda[1], masser[2] + secunda[2] };
            yawMoon = std::atan2(m[0], m[1]); pitchMoon = std::atan2(m[2], std::sqrt(m[0] * m[0] + m[1] * m[1]));
            course = std::atan2(port[0] - shipAt[0], port[1] - shipAt[1]);
            t = black = 0.0f; skip = false;
            place();
        }
        // The lightning: when (seconds into the dive: once we look down at her), how strong, and from where: the angle off her course, and
        // how high. It stands in the sun's place (bridge.h vista[4..6]), so everything is lit and throws shadows; one lightning strikes
        // three times, each from another side; the last one shows her right in front of us.
        static constexpr int kFlashes = 7;
        static constexpr float kFlash[kFlashes][4] = { { 2.20f, 0.7f, 0.8f, 0.50f }, { 2.34f, 1.0f, -1.5f, 0.62f }, { 2.52f, 0.8f, 2.5f, 0.75f },
                                                       { 4.20f, 0.35f, -0.9f, 0.45f },
                                                       { 5.95f, 0.8f, 2.6f, 0.45f }, { 6.07f, 0.6f, -1.2f, 0.70f }, { 6.24f, 1.0f, 2.2f, 0.55f } };
        int strikes() const { int n = 0; for (const auto& l : kFlash) { n += t >= dive() + l[0]; } return n; }
        float flash() const {
            const int n = strikes();
            if (n == 0) { return 0.0f; }
            const float s = t - dive() - kFlash[n - 1][0];
            return kFlash[n - 1][1] * (s < 0.07f ? 1.0f : std::exp(-(s - 0.07f) / 0.11f));
        }
        void flashFrom(float to[3]) const {
            const float* l = kFlash[std::max(0, strikes() - 1)];
            to[0] = std::sin(course + l[2]) * std::cos(l[3]); to[1] = std::cos(course + l[2]) * std::cos(l[3]); to[2] = std::sin(l[3]);
        }
        // How loud a sound is: moons, storm, hit = its level under the moons, in the storm, when we hit her. All go with the picture.
        static constexpr float kHush = 0.9f;
        float rush() const { const float u = std::clamp((t - dive()) / kDive, 0.0f, 1.0f); return u * u; }
        float loud(float moons, float inStorm, float hit) const {
            const float a = moons * ease(t / 2.0f), b = a + (inStorm - a) * ease((t - storm()) / 2.5f);
            return (b + (hit - b) * rush()) * (1.0f - black) * (skip ? 1.0f : 1.0f - ease((t - in() + kHush) / kHush));
        }
        // Where in the picture its glow in the clouds is.
        void where(float& x, float& y) const { const float a = turnTo(yaw, course + kFlash[std::max(0, strikes() - 1)][2]); x = std::clamp(0.5f + a / 1.6f, -0.3f, 1.3f); y = 0.1f; }
        // 1 = up to the moons, 2 = the beat, 3 = the storm, 4 = down, 0 = over: all is black.
        int part() const { return black >= 1.0f && t > (skip ? 0.0f : in()) ? 0 : t < kLook ? 1 : t < storm() ? 2 : t < dive() ? 3 : 4; }
        float lens(float scaleY) const { return scaleY + (std::max(scaleY, kLens) - scaleY) * ease((t - in() + kBlack + 1.0f) / 1.0f); }
        void step(float dt) {
            t += dt;
            if (skip || t > in() - kBlack) { black = std::min(1.0f, black + dt / (skip ? 0.35f : kBlack)); }
            place();
        }
        void place() {
            // She sails on, slowly, and works in the sea.
            const float on = 140.0f * t, sh = std::sin(course), ch = std::cos(course), roll = 0.045f * std::sin(t * 0.9f), trim = 0.025f * std::sin(t * 0.63f + 1.0f);
            const float at[3] = { shipAt[0] + sh * on, shipAt[1] + ch * on, -23.0f + 14.0f * std::sin(t * 0.63f) };
            const float a[3][3] = { { -ch, sh, 0 }, { -sh, -ch, 0 }, { 0, 0, 1 } };   // (her stern is the model's +y)
            for (int c = 0; c < 3; ++c) {
                ship[c] = a[0][c] + a[2][c] * roll; ship[4 + c] = a[1][c] + a[2][c] * trim; ship[8 + c] = a[2][c] - a[0][c] * roll - a[1][c] * trim;
                ship[12 + c] = at[c];
            }
            ship[3] = ship[7] = ship[11] = 0.0f; ship[15] = 1.0f;

            const float up = ease(t / (kLook - 0.4f));
            yaw = yaw0 + turnTo(yaw0, yawMoon) * up; pitch = pitch0 + (pitchMoon - pitch0) * up;
            std::memcpy(eye, eye0, sizeof eye);
            if (t < dive()) { return; }
            const float u = std::min(1.0f, (t - dive()) / kDive), wall = stern - kWall, aim[3] = { at[0] - sh * wall, at[1] - ch * wall, at[2] + 23.0f + kHit };
            // Down from the clouds on her seaward side, round behind her, and in: evenly faster and faster, until it hits her.
            const float way = kFar - (kFar - kNear) * u * u;
            const float az = course + 3.14159265f - 0.85f * (1.0f - ease(u / 0.8f)), el = 0.04f + 0.62f * (1.0f - ease(u / 0.85f));
            eye[0] = aim[0] + way * std::cos(el) * std::sin(az); eye[1] = aim[1] + way * std::cos(el) * std::cos(az); eye[2] = aim[2] + way * std::sin(el);
            const float to = ease(u / 0.42f), ty = az + 3.14159265f, tp = -el;
            yaw += turnTo(yaw, ty) * to; pitch += (tp - pitch) * to;
        }
    };
}
