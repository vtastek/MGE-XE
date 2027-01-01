#include "dlplaces.h"

#include "support/log.h"
#include "support/xespaths.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>

namespace {
    // statics\usage.data: u32 number of meshes; u32 number of visibility groups and their records; then one block per
    // place: u32 number of objects, for every place but the first its name, and the objects. A block of 0 objects ends
    // the file, except the first, the outside world, which may be empty.
    constexpr long kGroupBytes = 130, kObjectBytes = 34;
    constexpr std::size_t kNameBytes = 64;

    std::unordered_set<std::string> readPlaces() {
        std::unordered_set<std::string> places;
        std::FILE* f = nullptr;
        if (fopen_s(&f, XES_DL "\\statics\\usage.data", "rb") != 0) { return places; }

        const auto count = [f](std::uint32_t& n) { return std::fread(&n, sizeof(n), 1, f) == 1; };
        const auto skip = [f](std::uint32_t n, long bytes) { return _fseeki64(f, (long long)n * bytes, SEEK_CUR) == 0; };

        std::uint32_t n = 0;
        if (count(n) && count(n) && skip(n, kGroupBytes) && count(n)) {
            places.insert(std::string());
            while (skip(n, kObjectBytes) && count(n) && n != 0) {
                char name[kNameBytes + 1] = {};
                if (std::fread(name, kNameBytes, 1, f) != 1) { break; }
                places.insert(name);
            }
        }
        std::fclose(f);
        LOG::logline(">> [dl] %zu places have distant land", places.size());
        return places;
    }
}

bool DlPlaces::has(const char* interior) {
    static const std::unordered_set<std::string> places = readPlaces();
    return places.count(interior) != 0;
}
