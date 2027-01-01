#define _CONF

#pragma setlocale("C")

#include <stdlib.h>
#include <algorithm>
#include <cmath>
#include "support/winheader.h"
#include "support/log.h"

#include "configuration.h"
#include "inidata.h"


ConfigurationStruct Configuration;

// MW's gamma lives in MGE.ini, not the registry (mwinitpatch.cpp hooks the game's registry calls for
// it): one value, so a slider move writes one line rather than the whole file.
bool ConfigurationStruct::SaveGamma() {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.4f", Gamma);
    return WritePrivateProfileString(siniRendState, "Gamma", buffer, mgeini) != 0;
}

bool ConfigurationStruct::SaveScreenSize() {
    char w[16], h[16];
    std::snprintf(w, sizeof(w), "%d", ScreenWidth);
    std::snprintf(h, sizeof(h), "%d", ScreenHeight);
    return WritePrivateProfileString(siniGlobGraph, "Screen Width", w, mgeini) != 0
        && WritePrivateProfileString(siniGlobGraph, "Screen Height", h, mgeini) != 0;
}

// "Match FOV To Aspect Ratio" and "Match UI Scaling To Resolution": both follow the window's size at every start, so
// a player who never opens the settings program gets a picture that fits their screen.
void ConfigurationStruct::MatchScreen() {
    if (ScreenWidth <= 0 || ScreenHeight <= 0) { return; }
    if (AutoFOV) {
        const double aspect = double(ScreenWidth) / ScreenHeight;   // Morrowind: 75 degrees at 4:3
        const double half = std::atan(aspect / (4.0 / 3.0) * std::tan(75.0 * 3.14159265358979 / 360.0));
        ScreenFOV = (float)std::min(150.0, half * 360.0 / 3.14159265358979);
    }
    if (AutoUIScale) {
        const double s = std::round(ScreenHeight / 768.0 * 100.0) / 100.0;        // Morrowind's menus: 768 lines
        UIScale = (float)std::min(5.0, std::max(0.5, s));
    }
    LOG::logline(">> [settings] FOV %.1f%s, UI scale %.2f%s", ScreenFOV, AutoFOV ? " (from the window's shape)" : "",
                 UIScale, AutoUIScale ? " (from its height)" : "");
}

double getSettingValue(char* sval, const iniSetting& set) {
    const tdictionary* dict = set.dictionary;

    if (dict) {
        for (unsigned int i = 0; i < dict->length; ++i) {
            tdictent dictent = dict->dictent[i];
            if (!_stricmp(sval, dictent.key)) {
                if (set.flags & MINMAX) {
                    if (dictent.value > set.max) {
                        return set.max;
                    }
                    if (dictent.value < set.min) {
                        return set.min;
                    }
                }
                return dictent.value;
            }
        }
    }
    if (!(set.flags & DICTONLY)) {
        char* endptr;
        double temp = strtod(sval, &endptr);
        if (sval + strlen(sval) != endptr) {
            return atof(set.defval);
        } else {
            if (set.flags & MINMAX) {
                if (temp > set.max) {
                    return set.max;
                }
                if (temp < set.min) {
                    return set.min;
                }
            }
            return temp;
        }
    } else if (dict) {
        for (unsigned int i = 0; i < dict->length; ++i) {
            tdictent dictent = dict->dictent[i];
            if (!_stricmp(set.defval, dictent.key)) {
                return dictent.value;
            }
        }
    }
    return NAN;
}

const char* dictValueToString(double value, const iniSetting& set) {
    const tdictionary* dict = set.dictionary;

    for (unsigned int i = 0; i < dict->length; ++i) {
        tdictent dictent = dict->dictent[i];
        if (value == dictent.value) {
            return dictent.key;
        }
    }

    return nullptr;
}

void utf8cpyToA_s(char* _Dst, size_t _SizeInBytes, const char* _Src) {
    size_t size = MultiByteToWideChar(CP_UTF8, 0, _Src, -1, NULL, 0);
    WCHAR* buffer = new WCHAR[size];
    MultiByteToWideChar(CP_UTF8, 0, _Src, -1, buffer, static_cast<int>(size));
    WideCharToMultiByte(CP_ACP, 0, buffer, -1, _Dst, static_cast<int>(_SizeInBytes), NULL, NULL);
    delete [] buffer;
}

bool ConfigurationStruct::LoadSettings() {
    char buffer[4096];

    // No file, or a file with only some of the keys, is fine: a missing key has its default from inidata.h.
    if (GetFileAttributesA(mgeini) == INVALID_FILE_ATTRIBUTES) {
        LOG::logline(">> [settings] no %s yet: every setting at its default", mgeini);
    }
    MGEFlags = 0;

    for (int i = 0; i != countof(iniSettings); ++i) {
        const iniSetting& set = iniSettings[i];
        GetPrivateProfileString(set.section, set.key, set.defval, buffer, countof(buffer), mgeini);

        if (set.type == t_string) {
            utf8cpyToA_s((char*)set.variable, set.bit_size, buffer);
        } else if (set.type == t_set) {
            size_t sz = std::min(set.bit_size, countof(buffer));
            GetPrivateProfileSection(set.section, buffer, static_cast<int>(sz), mgeini);
            memcpy(set.variable, buffer, sz);
        } else {
            double value = getSettingValue(buffer, set);
            switch (set.type) {
            case t_bit:
                if (value == 1) {
                    *(int*)set.variable |= (1 << set.bit_size);
                } else {
                    *(int*)set.variable &= ~(1 << set.bit_size);
                }
                break;
            case t_bool:
                *(bool*)set.variable = (value == 1);
                break;
            case t_uint8:
                *(unsigned __int8*)set.variable = (unsigned __int8)value;
                break;
            case t_int8:
                *(signed __int8*)set.variable = (signed __int8)value;
                break;
            case t_uint16:
                *(unsigned __int16*)set.variable = (unsigned __int16)value;
                break;
            case t_int16:
                *(signed __int16*)set.variable = (signed __int16)value;
                break;
            case t_uint32:
                *(unsigned __int32*)set.variable = (unsigned __int32)value;
                break;
            case t_int32:
                *(signed __int32*)set.variable = (signed __int32)value;
                break;
            case t_float:
                *(float*)set.variable = (float)value;
                break;
            case t_double:
                *(double*)set.variable = value;
                break;
            }
        }
    }
    MatchScreen();
    // These are for a view of 16 cells and move with it (the renderer does the same, hostsettings.cpp).
    for (float* d : { &DL.NearStaticEnd, &DL.FarStaticEnd, &DL.VeryFarStaticEnd, &DL.AboveWaterFogStart, &DL.AboveWaterFogEnd }) {
        *d *= DL.DrawDist / 16.0f;
    }

    return true;
}

bool ConfigurationStruct::SaveSettings() {
    char buffer[4096];

    for (int i = 0; i != countof(iniSettings); ++i) {
        const iniSetting& set = iniSettings[i];
        int strSize = 0;
        double value;

        if (set.flags & DONT_SAVE) {
            continue;
        }

        switch (set.type) {
        case t_bit:
            value = (((*(int*)set.variable) >> set.bit_size) & 1) ? 1 : 0;
            break;
        case t_bool:
            value = *(bool*)set.variable;
            break;
        case t_uint8:
            value = *(unsigned __int8*)set.variable;
            break;
        case t_int8:
            value = *(signed __int8*)set.variable;
            break;
        case t_uint16:
            value = *(unsigned __int16*)set.variable;
            break;
        case t_int16:
            value = *(signed __int16*)set.variable;
            break;
        case t_uint32:
            value = *(unsigned __int32*)set.variable;
            break;
        case t_int32:
            value = *(signed __int32*)set.variable;
            break;
        case t_float:
            value = *(float*)set.variable;
            break;
        case t_double:
            value = *(double*)set.variable;
            break;
        case t_set:
        case t_string:
            // Do not save these types
            break;
        }

        if (set.flags & DICTONLY) {
            // Use dictionary mapping for output
            const char* sval = dictValueToString(value, set);
            if (sval) {
                strSize = std::snprintf(buffer, sizeof(buffer), "%s", sval);
            }
        }
        else {
            switch (set.type) {
            case t_bit:
            case t_bool:
                // Should be covered by the DICTONLY branch
                break;
            case t_uint8:
            case t_int8:
            case t_uint16:
            case t_int16:
            case t_uint32:
            case t_int32:
                strSize = std::snprintf(buffer, sizeof(buffer), "%.0f", value);
                break;
            case t_float:
            case t_double:
                strSize = std::snprintf(buffer, sizeof(buffer), "%.2f", value);
                break;
            case t_set:
            case t_string:
                // Do not save these types
                break;
            }
        }

        // Only write if a valid output string was produced
        if (strSize > 0) {
            if (WritePrivateProfileString(set.section, set.key, buffer, mgeini) == 0) {
                return false;
            }
        }
    }
    return true;
}
