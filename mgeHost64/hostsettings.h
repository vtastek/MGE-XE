#pragma once

// The player's settings as the renderer needs them: the few keys of mgexes\MGEXES.ini that decide something in this
// process. The game's side has its own, larger reader; both take the same section, key, default and limits.

struct HostSettings {
    // Distances in exterior cells (8192 units).
    float drawDistance = 16.0f;
    float nearStaticsEnd = 4.8f;
    float farStaticsEnd = 10.7f;
    float veryFarStaticsEnd = 15.7f;
    // Bounding radii that decide which of the three distances a distant object gets.
    float farStaticMinSize = 600.0f;
    float veryFarStaticMinSize = 800.0f;
    int minStaticSize = 150;        // what the distant land program left out

    int waterWaveHeight = 50;
    bool dynamicRipples = true;

    int antialiasing = 4;           // samples per pixel, 0 = none
    int anisotropy = 8;             // 1 = off
    float horizontalFov = 75.0f;    // degrees
    float uiScale = 1.0f;

    // Reads the file; what it does not say keeps the default above.
    void load();
};

extern HostSettings gHostSettings;
