#include "hostsettings.h"

#include "support/log.h"
#include "support/winheader.h"
#include "support/xespaths.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <string>

HostSettings gHostSettings;

namespace {
    const char* const kGraphics = "Global Graphics";
    const char* const kRender = "Render State";
    const char* const kDistantLand = "Distant Land";

    struct Word { const char* text; int value; };

    const char* const kMissing = "?";

    // The value as written, or kMissing.
    std::string text(const char* section, const char* key) {
        char value[256];
        const DWORD n = GetPrivateProfileStringA(section, key, kMissing, value, sizeof(value), XES_INI);
        return std::string(value, n);
    }

    float number(const char* section, const char* key, float fallback, float lowest, float highest) {
        const std::string s = text(section, key);   // a key with nothing after it is 0, as on the game's side
        char* rest = nullptr;
        const double v = std::strtod(s.c_str(), &rest);
        if (*rest != '\0' || std::isnan(v)) { return fallback; }
        return (float)std::clamp(v, (double)lowest, (double)highest);
    }

    int choice(const char* section, const char* key, int fallback, std::initializer_list<Word> words) {
        const std::string s = text(section, key);
        for (const Word& w : words) {
            if (_stricmp(s.c_str(), w.text) == 0) { return w.value; }
        }
        return fallback;
    }

    bool yes(const char* section, const char* key, bool fallback) {
        return choice(section, key, fallback, { {"True", 1}, {"Yes", 1}, {"On", 1}, {"1", 1},
                                                {"False", 0}, {"No", 0}, {"Off", 0}, {"0", 0} }) != 0;
    }
}

void HostSettings::load() {
    const HostSettings standard;
    if (GetFileAttributesA(XES_INI) == INVALID_FILE_ATTRIBUTES) {
        LOG::logline(">> [settings] no %s yet: every setting at its default", XES_INI);
    }

    drawDistance = number(kDistantLand, "Draw Distance", standard.drawDistance, 1.0f, 300.0f);
    nearStaticsEnd = number(kDistantLand, "Near Statics End", standard.nearStaticsEnd, 2.0f, 299.8f);
    farStaticsEnd = number(kDistantLand, "Far Statics End", standard.farStaticsEnd, 2.1f, 299.9f);
    veryFarStaticsEnd = number(kDistantLand, "Very Far Statics End", standard.veryFarStaticsEnd, 2.2f, 300.0f);
    // The three ends are for a view of 16 cells and move with it: a farther land has its buildings too.
    for (float* end : { &nearStaticsEnd, &farStaticsEnd, &veryFarStaticsEnd }) { *end *= drawDistance / standard.drawDistance; }
    farStaticMinSize = number(kDistantLand, "Far Static Min Size", standard.farStaticMinSize, 0.0f, 9999.0f);
    veryFarStaticMinSize = number(kDistantLand, "Very Far Static Min Size", standard.veryFarStaticMinSize, 0.0f, 9999.0f);
    minStaticSize = (int)number("DLWizard Settings", "Minimum static size", (float)standard.minStaticSize, 0.0f, 9999.0f);
    waterWaveHeight = (int)number(kDistantLand, "Water Wave Height", (float)standard.waterWaveHeight, 0.0f, 250.0f);
    dynamicRipples = yes(kDistantLand, "Dynamic Ripples", standard.dynamicRipples);

    antialiasing = choice(kGraphics, "Antialiasing Level", standard.antialiasing,
                          { {"None", 0}, {"2x", 2}, {"4x", 4}, {"8x", 8} });
    anisotropy = choice(kRender, "Anisotropic Filtering Level", standard.anisotropy,
                        { {"Off", 1}, {"2x", 2}, {"4x", 4}, {"8x", 8}, {"16x", 16} });
    horizontalFov = number(kRender, "Horizontal Screen FOV", standard.horizontalFov, 5.0f, 150.0f);
    uiScale = number(kRender, "UI Scaling", standard.uiScale, 0.5f, 5.0f);

    // Field of view and menu size follow the window unless the player says otherwise.
    const int width = (int)number(kGraphics, "Screen Width", 0.0f, 0.0f, 16384.0f);
    const int height = (int)number(kGraphics, "Screen Height", 0.0f, 0.0f, 16384.0f);
    bool fovFromWindow = false, scaleFromWindow = false;
    if (width > 0 && height > 0) {
        fovFromWindow = yes(kRender, "Match FOV To Aspect Ratio", true);
        scaleFromWindow = yes(kRender, "Match UI Scaling To Resolution", true);
        if (fovFromWindow) {
            // 75 degrees on a 4:3 screen, the same height of view on any other.
            const double degree = 3.14159265358979 / 180.0;
            const double halfWidth = std::tan(37.5 * degree) * 0.75 * width / height;
            horizontalFov = (float)std::min(150.0, 2.0 * std::atan(halfWidth) / degree);
        }
        if (scaleFromWindow) {
            // Morrowind draws its menus for 768 lines. Two decimals, as the settings program shows them.
            uiScale = (float)std::clamp(std::round(height / 7.68) / 100.0, 0.5, 5.0);
        }
    }
    LOG::logline(">> [settings] FOV %.1f%s, UI scale %.2f%s", horizontalFov, fovFromWindow ? " (from the window's shape)" : "",
                 uiScale, scaleFromWindow ? " (from its height)" : "");
}
