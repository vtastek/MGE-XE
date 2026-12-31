#pragma once
// MATERIAL MAPS FOR WHAT IS ALREADY INSTALLED (release step 5). Reads the material maps other renderers use, writes <texture>_paramh.dds into
// a folder of our own, Data Files\Textures\mgexes\pbr. No file of the player is changed, and what is written can be taken away again.
#include <string>
#include <vector>

namespace bake {
    enum class Shine { Auto, AsIs, Invert, Ignore };   // what the roughness maps mean: judge, roughness, gloss, leave them out
    struct PbrSettings {
        std::string mw;                      // the game's folder
        std::vector<std::string> folders;    // which of the scan's folders to convert; empty = all
        Shine shine = Shine::Auto;
        std::string out;                     // tests: another folder to write to
        bool verbose = false;
    };
    int pbrScan(const PbrSettings& s);
    int pbrConvert(const PbrSettings& s);
    int pbrRemove(const PbrSettings& s);
}
