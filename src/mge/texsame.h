#pragma once
// ONE TEXTURE UNDER SEVERAL NAMES (user 2026-12-26: "seemingly same buildings repeated with same textures"). Replacers copy a file for
// every name Morrowind uses: Old Ebonheart's wood is there nine times, with its _paramh nine times more, 342 MB of the card for nothing.
// A thread finds the loose files that are the same, byte for byte, and every name of such a file is looked up as one of them. Only
// the NAME is changed, right before the slot table (renderprocess.cpp, sameFile): loading, streaming and freeing know nothing of it.
// The hashes are kept in mgexes\sametextures.txt with size and time of each file, so only new files are read again. MGE_TEX_SAME=0 = off.
#include "../support/xespaths.h"
#include "support/log.h"

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace TexSame {
    using Names = std::unordered_map<std::string, std::string>;   // "wood\\b.dds" -> "wood\\a.dds", as normalizeTextureName writes them
    inline std::atomic<const Names*> s_names{ nullptr };          // set once, never freed

    struct Hash { std::uint64_t a = 0, b = 0; bool operator<(const Hash& o) const { return std::tie(a, b) < std::tie(o.a, o.b); } };
    struct File { std::string name, path; std::uint64_t size = 0, time = 0; Hash hash; bool known = false; };
    constexpr std::uint64_t kSmallest = 256 * 1024;               // below this it saves nothing
    constexpr const char* kFolder = "Data Files\\Textures\\";

    inline void list(const std::string& sub, std::vector<File>& out, int depth) {
        WIN32_FIND_DATAA d;
        HANDLE h = FindFirstFileExA((kFolder + sub + "*").c_str(), FindExInfoBasic, &d, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (h == INVALID_HANDLE_VALUE) { return; }
        do {
            std::string n = d.cFileName;
            for (char& c : n) { c = (char)std::tolower((unsigned char)c); }
            if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                if (n != "." && n != ".." && depth < 8) { list(sub + n + "\\", out, depth + 1); }
                continue;
            }
            const std::uint64_t size = (std::uint64_t)d.nFileSizeHigh << 32 | d.nFileSizeLow;
            if (size < kSmallest || n.size() < 5 || n.compare(n.size() - 4, 4, ".dds") != 0) { continue; }
            // A made map (XES_PBR) goes by the name it is asked for.
            out.push_back({ sub.compare(0, sizeof XES_PBR, XES_PBR "\\") == 0 ? sub.substr(sizeof XES_PBR) + n : sub + n, sub + n, size, (std::uint64_t)d.ftLastWriteTime.dwHighDateTime << 32 | d.ftLastWriteTime.dwLowDateTime });
        } while (FindNextFileA(h, &d));
        FindClose(h);
    }
    // The whole file, two ways at once: 128 bits.
    inline bool read(File& f, std::vector<char>& room) {
        HANDLE h = CreateFileA((kFolder + f.path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) { return false; }
        std::uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, got = 0;
        DWORD n = 0;
        bool ok = true;
        while ((ok = ReadFile(h, room.data(), (DWORD)room.size(), &n, nullptr) != 0) && n) {
            got += n;
            while (n % 8) { room[n++] = 0; }
            for (DWORD i = 0; i < n; i += 8) {
                std::uint64_t v;
                std::memcpy(&v, &room[i], 8);
                a = (a ^ v) * 0x100000001B3ull; a ^= a >> 29;
                b = (b + v) * 0xFF51AFD7ED558CCDull; b ^= b >> 32;
            }
        }
        CloseHandle(h);
        f.hash = { a, b };
        return f.known = ok && got == f.size;
    }
    // A picture and a material map are never one, nor a _paramh and a _paramh_np: what the name says still counts.
    inline int kindOf(const std::string& n) {
        const auto ends = [&n](const char* e) { const std::size_t l = std::strlen(e); return n.size() >= l && n.compare(n.size() - l, l, e) == 0; };
        return ends("_paramh.dds") ? 1 : ends("_paramh_np.dds") ? 2 : 0;
    }

    inline void find() {
        const ULONGLONG t0 = GetTickCount64();
        std::vector<File> files;
        list("", files, 0);
        std::unordered_map<std::string, File> kept;
        if (FILE* f = std::fopen(XES_DIR "sametextures.txt", "r")) {
            char line[600], name[512];
            while (std::fgets(line, sizeof line, f)) {
                File k;
                unsigned long long s, t, a, b;
                if (std::sscanf(line, "%llu %llu %llx %llx %511[^\r\n]", &s, &t, &a, &b, name) != 5) { continue; }
                k.name = name; k.size = s; k.time = t; k.hash = { a, b }; k.known = true;
                kept[k.name] = k;
            }
            std::fclose(f);
        }
        std::map<std::pair<std::uint64_t, int>, std::vector<File*>> bySize;
        for (File& f : files) { bySize[{ f.size, kindOf(f.name) }].push_back(&f); }
        std::vector<char> room(1 << 20);
        std::uint64_t bytes = 0;
        unsigned readNow = 0;
        // Most sizes are shared by many different files (every 4K map has one of two): a piece from the middle tells those apart.
        const auto middle = [&room](const File& f) {
            HANDLE h = CreateFileA((kFolder + f.path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
            std::uint64_t a = 0;
            if (h == INVALID_HANDLE_VALUE) { return a; }
            for (int part = 1; part <= 3; ++part) {
                LARGE_INTEGER at;
                at.QuadPart = (LONGLONG)(f.size * part / 4);
                DWORD n = 0;
                if (!SetFilePointerEx(h, at, nullptr, FILE_BEGIN) || !ReadFile(h, room.data(), 4096, &n, nullptr)) { break; }
                for (DWORD i = 0; i < n; ++i) { a = (a ^ (unsigned char)room[i]) * 0x100000001B3ull; }
            }
            CloseHandle(h);
            return a;
        };
        auto* names = new Names;
        std::uint64_t saved = 0;
        for (auto& group : bySize) {
            if (group.second.size() < 2) { continue; }
            std::vector<File*> open;
            for (File* f : group.second) {
                const auto k = kept.find(f->name);
                if (k != kept.end() && k->second.size == f->size && k->second.time == f->time) { f->hash = k->second.hash; f->known = true; }
                else { open.push_back(f); }
            }
            if (!open.empty()) {   // a new file: alone in its look = never read whole, but remembered as such (hash of its own)
                std::map<std::uint64_t, std::vector<File*>> looks;
                for (File* f : group.second) { looks[middle(*f)].push_back(f); }
                for (auto& l : looks) {
                    for (File* f : l.second) {
                        if (l.second.size() < 2) { if (!f->known) { f->hash = { l.first, 0 }; f->known = true; } continue; }
                        if ((!f->known || f->hash.b == 0) && read(*f, room)) { bytes += f->size; ++readNow; }
                    }
                }
            }
            std::map<Hash, std::vector<File*>> same;
            for (File* f : group.second) { if (f->known && f->hash.b != 0) { same[f->hash].push_back(f); } }
            for (auto& s : same) {
                if (s.second.size() < 2) { continue; }
                // The one that has a distant-land copy stands for all: that is what is shown until the file is in.
                File* one = s.second[0];
                for (File* f : s.second) {
                    if (GetFileAttributesA((XES_DL "\\statics\\textures\\" + f->name).c_str()) != INVALID_FILE_ATTRIBUTES) { one = f; break; }
                }
                for (File* f : s.second) { if (f != one) { names->emplace(f->name, one->name); saved += f->size; } }
            }
        }
        if (readNow || kept.empty()) {
            if (FILE* f = std::fopen(XES_DIR "sametextures.txt", "w")) {
                for (const File& k : files) { if (k.known) { std::fprintf(f, "%llu %llu %llx %llx %s\n", k.size, k.time, k.hash.a, k.hash.b, k.name.c_str()); } }
                std::fclose(f);
            }
        }
        LOG::logline(">> [tex-same] %zu names are copies of another file (%llu MB) among %zu large textures; %u read (%llu MB), %llu ms",
                     names->size(), saved >> 20, files.size(), readNow, bytes >> 20, GetTickCount64() - t0);
        s_names.store(names, std::memory_order_release);
    }
    inline void begin() {
        char v[8] = {};
        if (GetEnvironmentVariableA("MGE_TEX_SAME", v, sizeof v) && v[0] == '0') { LOG::logline(">> [tex-same] off"); return; }
        std::thread t(find);
        SetThreadPriority(t.native_handle(), THREAD_PRIORITY_BELOW_NORMAL);
        t.detach();
    }
    // The name to look a texture up by. Files are read as .dds whatever the name ends in (morrowindbsa.cpp).
    inline std::string one(std::string name) {
        const Names* n = s_names.load(std::memory_order_acquire);
        if (!n || name.size() < 5 || name[name.size() - 4] != '.') { return name; }
        std::string key = name;
        key.replace(key.size() - 3, 3, "dds");
        const auto it = n->find(key);
        return it == n->end() ? name : it->second;
    }
    inline bool shared(const std::string& name) {   // does it stand for others too?
        const Names* n = s_names.load(std::memory_order_acquire);
        if (!n) { return false; }
        static const std::unordered_map<std::string, int> s_ones = [n] { std::unordered_map<std::string, int> o; for (const auto& k : *n) { ++o[k.second]; } return o; }();
        return s_ones.count(name) != 0;
    }
}
