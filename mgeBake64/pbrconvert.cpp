#define _CRT_SECURE_NO_WARNINGS
// The rules are those of the devkit's omwpbr2paramh.py, normalheight.py and pbrscan/score.py, which made the packs; the numbers in
// them were measured on about a thousand maps. The format: R metal, G roughness, B 0.5 x sqrt(AO), A height, BC3, all mips.
#include "pbrconvert.h"
#include "../src/support/xespaths.h"

#define BCDEC_IMPLEMENTATION
#include "../3rdparty/bcdec/bcdec.h"
#define STB_DXT_IMPLEMENTATION
#include "../3rdparty/stb/stb_dxt.h"

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

namespace bake {
namespace {
    constexpr double kPi = 3.14159265358979323846;
    constexpr float  kRoughDefault = 0.8f;      // no roughness map: rough
    constexpr double kPbrDepth = 0.025;         // forgerender.cpp g_pbrDepth: black to white as a part of the texture's size
    constexpr double kMinRange = 0.2;           // below ~50 of 255 levels an 8-bit height makes terraces
    constexpr double kHpCycles = 2.0, kHpAtlas = 16.0;
    constexpr int    kMaxTexels = 4096 * 4096;   // and 8192 on a side
    using Bytes = std::vector<std::uint8_t>;
    using Cf = std::complex<float>;

    std::string lower(std::string s) { for (char& c : s) { c = (char)std::tolower((unsigned char)c); } return s; }
    bool ends(const std::string& s, const char* e) { const std::size_t n = std::strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }
    std::string slashes(std::string s) { for (char& c : s) { if (c == '/') { c = '\\'; } } return s; }
    int pow2(int v) { int p = 4; while (p < v) { p <<= 1; } return p; }

    // ---- files ---------------------------------------------------------------------------------------------------------
    struct FileInfo { std::string path; std::uint64_t size = 0, time = 0; };
    using Files = std::unordered_map<std::string, FileInfo>;   // "sub\name.dds" in small letters

    void list(const std::string& dir, const std::string& rel, Files& out, int depth) {
        WIN32_FIND_DATAA d;
        HANDLE h = FindFirstFileExA((dir + "\\*").c_str(), FindExInfoBasic, &d, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (h == INVALID_HANDLE_VALUE) { return; }
        do {
            const std::string n = d.cFileName;
            if (n == "." || n == "..") { continue; }
            const std::string r = rel + lower(n);
            if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                if (depth < 10 && r != "mgexes") { list(dir + "\\" + n, r + "\\", out, depth + 1); }
                continue;
            }
            out.emplace(r, FileInfo{ dir + "\\" + n, (std::uint64_t)d.nFileSizeHigh << 32 | d.nFileSizeLow,
                                     (std::uint64_t)d.ftLastWriteTime.dwHighDateTime << 32 | d.ftLastWriteTime.dwLowDateTime });
        } while (FindNextFileA(h, &d));
        FindClose(h);
    }
    bool read(const std::string& path, Bytes& out, std::uint64_t at = 0, std::uint64_t most = ~0ull) {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) { return false; }
        LARGE_INTEGER sz, p;
        bool ok = GetFileSizeEx(h, &sz) && (std::uint64_t)sz.QuadPart >= at;
        if (ok) {
            out.resize((std::size_t)std::min<std::uint64_t>(sz.QuadPart - at, most));
            p.QuadPart = (LONGLONG)at;
            DWORD n = 0;
            ok = out.size() < 0x7fffffffu && SetFilePointerEx(h, p, nullptr, FILE_BEGIN) && ReadFile(h, out.data(), (DWORD)out.size(), &n, nullptr) && n == out.size();
        }
        CloseHandle(h);
        return ok;
    }
    void makeFolders(const std::string& file) {
        for (std::size_t i = file.find('\\', 3); i != std::string::npos; i = file.find('\\', i + 1)) { CreateDirectoryA(file.substr(0, i).c_str(), nullptr); }
    }
    // The pictures in the game's archives: a texture's own picture often is only there.
    struct Packed { std::string archive; std::uint64_t at; std::uint32_t size; };
    using PackedFiles = std::unordered_map<std::string, Packed>;   // "tx_a.dds", without "textures\"
    void listArchives(const std::string& data, PackedFiles& out) {
        WIN32_FIND_DATAA d;
        HANDLE h = FindFirstFileA((data + "\\*.bsa").c_str(), &d);
        if (h == INVALID_HANDLE_VALUE) { return; }
        do {
            const std::string path = data + "\\" + d.cFileName;
            Bytes b;
            if (!read(path, b, 0, 12)) { continue; }
            std::uint32_t head[3];
            std::memcpy(head, b.data(), 12);
            const std::uint64_t n = head[2], dir = head[1];
            if (head[0] != 0x100 || !read(path, b, 12, dir) || b.size() < n * 12) { continue; }
            const std::uint64_t dataAt = 12 + dir + n * 8;
            for (std::uint64_t i = 0; i < n; ++i) {
                std::uint32_t size, at, name;
                std::memcpy(&size, &b[i * 8], 4); std::memcpy(&at, &b[i * 8 + 4], 4); std::memcpy(&name, &b[n * 8 + i * 4], 4);
                std::string s;
                for (std::uint64_t c = n * 12 + name; c < b.size() && b[c]; ++c) { s += (char)b[c]; }
                s = slashes(lower(s));
                if (s.compare(0, 9, "textures\\") == 0) { out.emplace(s.substr(9), Packed{ path, dataAt + at, size }); }
            }
        } while (FindNextFileA(h, &d));
        FindClose(h);
    }

    // ---- pictures ------------------------------------------------------------------------------------------------------
    struct Image { int w = 0, h = 0; Bytes px; };   // RGBA8
    struct Head { bool ok = false; int w = 0, h = 0, mips = 1, block = 0, bits = 0; char kind = 0; std::uint32_t mask[4] = {}; std::size_t data = 128; };
    Head headOf(const Bytes& b) {
        Head r;
        if (b.size() < 128 || std::memcmp(b.data(), "DDS ", 4) != 0) { return r; }
        auto u = [&b](std::size_t at) { std::uint32_t v; std::memcpy(&v, &b[at], 4); return v; };
        r.h = (int)u(12); r.w = (int)u(16); r.mips = std::max(1, (int)u(28));
        if (r.w < 1 || r.h < 1 || r.w > 16384 || r.h > 16384 || (u(112) & 0x200)) { return r; }
        if (u(80) & 4) {
            switch (u(84)) {
            case '1TXD': r.kind = '1'; r.block = 8; break;
            case '2TXD': case '3TXD': r.kind = '3'; r.block = 16; break;
            case '4TXD': case '5TXD': r.kind = '5'; r.block = 16; break;
            case '1ITA': case 'U4CB': r.kind = '4'; r.block = 8; break;
            case '2ITA': case 'U5CB': r.kind = 'n'; r.block = 16; break;
            case '01XD': {
                if (b.size() < 148) { return r; }
                r.data = 148;
                const std::uint32_t f = u(128);
                if (f >= 70 && f <= 72) { r.kind = '1'; r.block = 8; }
                else if (f >= 73 && f <= 75) { r.kind = '3'; r.block = 16; }
                else if (f >= 76 && f <= 78) { r.kind = '5'; r.block = 16; }
                else if (f >= 79 && f <= 80) { r.kind = '4'; r.block = 8; }
                else if (f >= 82 && f <= 83) { r.kind = 'n'; r.block = 16; }
                else if (f >= 97 && f <= 99) { r.kind = '7'; r.block = 16; }
                else if (f >= 27 && f <= 29) { r.kind = 'm'; r.bits = 32; r.mask[0] = 0xff; r.mask[1] = 0xff00; r.mask[2] = 0xff0000; r.mask[3] = 0xff000000; }
                else if (f == 87 || f == 91) { r.kind = 'm'; r.bits = 32; r.mask[2] = 0xff; r.mask[1] = 0xff00; r.mask[0] = 0xff0000; r.mask[3] = 0xff000000; }
                else { return r; }
                break;
            }
            default: return r;
            }
        } else {
            r.kind = 'm';
            r.bits = (int)u(88);
            if (r.bits != 8 && r.bits != 16 && r.bits != 24 && r.bits != 32) { return r; }
            for (int c = 0; c < 4; ++c) { r.mask[c] = u(92 + c * 4); }
            if (!(u(80) & 1)) { r.mask[3] = 0; }
            if (!r.mask[1] && !r.mask[2]) { r.mask[1] = r.mask[2] = r.mask[0]; }   // grey
        }
        r.ok = true;
        return r;
    }
    std::uint64_t mipBytes(const Head& h, int w, int t) {
        return h.kind == 'm' ? (std::uint64_t)w * t * h.bits / 8 : (std::uint64_t)((w + 3) / 4) * ((t + 3) / 4) * h.block;
    }
    bool decode(const Head& h, const std::uint8_t* src, std::size_t size, int w, int t, Image& out) {
        if (mipBytes(h, w, t) > size) { return false; }
        out.w = w; out.h = t;
        out.px.assign((std::size_t)w * t * 4, 255);
        if (h.kind == 'm') {
            int shift[4]; std::uint32_t top[4];
            for (int c = 0; c < 4; ++c) {
                shift[c] = 0;
                while (h.mask[c] && !((h.mask[c] >> shift[c]) & 1)) { ++shift[c]; }
                top[c] = h.mask[c] >> shift[c];
            }
            const int step = h.bits / 8;
            for (std::size_t i = 0; i < (std::size_t)w * t; ++i) {
                std::uint32_t v = 0;
                std::memcpy(&v, src + i * step, step);
                for (int c = 0; c < 4; ++c) { if (top[c]) { out.px[i * 4 + c] = (std::uint8_t)((((v & h.mask[c]) >> shift[c]) * 255u + top[c] / 2) / top[c]); } }
            }
            return true;
        }
        for (int y = 0; y < t; y += 4) {
            for (int x = 0; x < w; x += 4, src += h.block) {
                std::uint8_t b[64];
                if (h.kind == '1') { bcdec_bc1(src, b, 16); }
                else if (h.kind == '3') { bcdec_bc2(src, b, 16); }
                else if (h.kind == '5') { bcdec_bc3(src, b, 16); }
                else if (h.kind == '7') { bcdec_bc7(src, b, 16); }
                else {   // one channel, or a normal's X and Y
                    std::uint8_t q[32];
                    const bool two = h.kind == 'n';
                    if (two) { bcdec_bc5(src, q, 8); } else { bcdec_bc4(src, q, 4); }
                    for (int i = 0; i < 16; ++i) {
                        const std::uint8_t r = two ? q[i * 2] : q[i], g = two ? q[i * 2 + 1] : q[i];
                        const float nx = r / 127.5f - 1, ny = g / 127.5f - 1;
                        b[i * 4] = r; b[i * 4 + 1] = g; b[i * 4 + 3] = 255;
                        b[i * 4 + 2] = two ? (std::uint8_t)std::lround(127.5f + 127.5f * std::sqrt(std::max(0.0f, 1 - nx * nx - ny * ny))) : q[i];
                    }
                }
                for (int j = 0; j < 4 && y + j < t; ++j) { std::memcpy(&out.px[((std::size_t)(y + j) * w + x) * 4], b + j * 16, 4 * (std::size_t)std::min(4, w - x)); }
            }
        }
        return true;
    }
    // Uncompressed or run-length TGA, 24 or 32 bits.
    bool decodeTga(const Bytes& b, Image& out) {
        if (b.size() < 18 || (b[2] != 2 && b[2] != 10) || (b[16] != 24 && b[16] != 32)) { return false; }
        const int w = b[12] | b[13] << 8, h = b[14] | b[15] << 8, step = b[16] / 8;
        if (w < 1 || h < 1 || w > 16384 || h > 16384) { return false; }
        out.w = w; out.h = h; out.px.assign((std::size_t)w * h * 4, 255);
        std::size_t at = 18 + (std::size_t)b[0], n = (std::size_t)w * h, i = 0;
        const bool topDown = (b[17] & 0x20) != 0;
        auto put = [&](const std::uint8_t* p) {
            const std::size_t y = i / w, x = i % w, o = ((topDown ? y : h - 1 - y) * w + x) * 4;
            out.px[o] = p[2]; out.px[o + 1] = p[1]; out.px[o + 2] = p[0]; if (step == 4) { out.px[o + 3] = p[3]; }
            ++i;
        };
        while (i < n) {
            int count = 1; bool same = false;
            if (b[2] == 10) { if (at >= b.size()) { return false; } same = (b[at] & 0x80) != 0; count = (b[at++] & 0x7f) + 1; }
            for (int k = 0; k < count && i < n; ++k) {
                if (at + step > b.size()) { return false; }
                put(&b[at]);
                if (!same || k == count - 1) { at += step; }
            }
        }
        return true;
    }
    // small = one of the lower mips, about 128 wide, read alone: enough to judge a map by.
    bool load(const std::string& path, Image& out, bool small = false, std::uint64_t base = 0, std::uint64_t size = ~0ull) {
        Bytes b;
        if (!small) {
            if (!read(path, b, base, size)) { return false; }
            const Head h = headOf(b);
            return h.ok ? decode(h, b.data() + h.data, b.size() - h.data, h.w, h.h, out) : decodeTga(b, out);
        }
        if (!read(path, b, base, 148)) { return false; }
        const Head h = headOf(b);
        if (!h.ok) { return false; }
        std::uint64_t at = h.data;
        int w = h.w, t = h.h;
        for (int m = 1; m < h.mips && std::min(w, t) > 128; ++m) { at += mipBytes(h, w, t); w = std::max(1, w / 2); t = std::max(1, t / 2); }
        return read(path, b, base + at, mipBytes(h, w, t)) && decode(h, b.data(), b.size(), w, t, out);
    }

    struct Plane {   // one channel, 0..1
        int w = 0, h = 0; std::vector<float> v;
        Plane() {}
        Plane(int W, int H, float x = 0) : w(W), h(H), v((std::size_t)W * H, x) {}
        float& at(int x, int y) { return v[(std::size_t)y * w + x]; }
        float at(int x, int y) const { return v[(std::size_t)y * w + x]; }
    };
    Plane channel(const Image& i, int c) {
        Plane p(i.w, i.h);
        for (std::size_t k = 0; k < p.v.size(); ++k) { p.v[k] = i.px[k * 4 + c] / 255.0f; }
        return p;
    }
    Plane luma(const Image& i) {
        Plane p(i.w, i.h);
        for (std::size_t k = 0; k < p.v.size(); ++k) { const std::uint8_t* q = &i.px[k * 4]; p.v[k] = (0.2126f * q[0] + 0.7152f * q[1] + 0.0722f * q[2]) / 255.0f; }
        return p;
    }
    // One direction at a time, over the edge = the other side (textures tile). Smaller: every source texel counts. Larger: cubic.
    Plane resizeX(const Plane& s, int W) {
        if (s.w == W) { return s; }
        Plane d(W, s.h);
        const double k = (double)s.w / W, wide = std::max(1.0, k);
        std::vector<std::vector<std::pair<int, float>>> taps(W);
        for (int x = 0; x < W; ++x) {
            const double c = (x + 0.5) * k - 0.5;
            double sum = 0;
            for (int i = (int)std::ceil(c - 2 * wide); i <= (int)std::floor(c + 2 * wide); ++i) {
                const double t = std::fabs(i - c) / wide;   // Catmull-Rom, a = -0.5, as Pillow's
                const double f = t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
                taps[x].push_back({ ((i % s.w) + s.w) % s.w, (float)f });
                sum += f;
            }
            for (auto& t : taps[x]) { t.second = (float)(t.second / sum); }
        }
        for (int y = 0; y < s.h; ++y) {
            for (int x = 0; x < W; ++x) { float a = 0; for (const auto& t : taps[x]) { a += t.second * s.at(t.first, y); } d.at(x, y) = a; }
        }
        return d;
    }
    Plane turned(const Plane& s) { Plane d(s.h, s.w); for (int y = 0; y < s.h; ++y) { for (int x = 0; x < s.w; ++x) { d.at(y, x) = s.at(x, y); } } return d; }
    Plane resize(const Plane& s, int W, int H) { return s.w == W && s.h == H ? s : turned(resizeX(turned(resizeX(s, W)), H)); }

    // ---- height from a normal map --------------------------------------------------------------------------------------
    struct Fft {   // one length, a power of two
        int n; std::vector<Cf> w; std::vector<int> rev;
        explicit Fft(int N) : n(N), w(N / 2 + 1), rev(N) {
            for (int i = 0; i < N / 2; ++i) { w[i] = Cf((float)std::cos(2 * kPi * i / N), (float)-std::sin(2 * kPi * i / N)); }
            for (int i = 0, j = 0; i < N; ++i) { rev[i] = j; int m = N >> 1; while (m && (j & m)) { j ^= m; m >>= 1; } j |= m; }
        }
        void run(Cf* a) const {
            for (int i = 0; i < n; ++i) { if (i < rev[i]) { std::swap(a[i], a[rev[i]]); } }
            for (int len = 2; len <= n; len <<= 1) {
                const int half = len / 2, step = n / len;
                for (int i = 0; i < n; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const Cf t = w[(std::size_t)k * step], u = a[i + k + half];
                        const Cf v(t.real() * u.real() - t.imag() * u.imag(), t.real() * u.imag() + t.imag() * u.real());
                        a[i + k + half] = a[i + k] - v;
                        a[i + k] += v;
                    }
                }
            }
        }
    };
    struct Grid { int w = 0, h = 0; std::vector<Cf> v; };
    void fft2(Grid& g, bool back = false) {
        if (back) { for (Cf& c : g.v) { c = std::conj(c); } }
        const Fft fx(g.w), fy(g.h);
        for (int y = 0; y < g.h; ++y) { fx.run(&g.v[(std::size_t)y * g.w]); }
        constexpr int kTogether = 16;   // columns at once: the memory is read along its lines
        std::vector<Cf> col((std::size_t)g.h * kTogether);
        for (int x = 0; x < g.w; x += kTogether) {
            const int n = std::min(kTogether, g.w - x);
            for (int y = 0; y < g.h; ++y) { for (int i = 0; i < n; ++i) { col[(std::size_t)i * g.h + y] = g.v[(std::size_t)y * g.w + x + i]; } }
            for (int i = 0; i < n; ++i) { fy.run(&col[(std::size_t)i * g.h]); }
            for (int y = 0; y < g.h; ++y) { for (int i = 0; i < n; ++i) { g.v[(std::size_t)y * g.w + x + i] = col[(std::size_t)i * g.h + y]; } }
        }
        if (back) { const float k = 1.0f / ((float)g.w * g.h); for (Cf& c : g.v) { c = std::conj(c) * k; } }
    }
    // Slopes in x and y as the two halves of one complex picture; their spectra are read back out of it.
    struct Slopes {
        Grid g;
        std::vector<float> sx, sy;
        Slopes(const Plane& p, const Plane& q) {
            g.w = p.w; g.h = p.h; g.v.resize(p.v.size());
            for (std::size_t i = 0; i < p.v.size(); ++i) { g.v[i] = Cf(p.v[i], q.v[i]); }
            fft2(g);
            sx.resize(g.w); sy.resize(g.h);
            for (int x = 0; x < g.w; ++x) { sx[x] = (float)std::sin(2 * kPi * x / g.w); }
            for (int y = 0; y < g.h; ++y) { sy[y] = (float)std::sin(2 * kPi * y / g.h); }
        }
        void at(int x, int y, Cf& P, Cf& Q) const {
            const Cf a = g.v[(std::size_t)y * g.w + x], b = std::conj(g.v[(std::size_t)((g.h - y) % g.h) * g.w + (g.w - x) % g.w]);
            P = (a + b) * 0.5f; Q = (a - b) * Cf(0, -0.5f);
        }
        // How badly the best surface misses the slopes, with y as it is and with y turned.
        void misfit(double& up, double& down) const {
            double e[2] = {}, all = 0;
            for (int y = 0; y < g.h; ++y) {
                for (int x = 0; x < g.w; ++x) {
                    Cf P, Q; at(x, y, P, Q);
                    double den = (double)sx[x] * sx[x] + (double)sy[y] * sy[y];
                    if (x == 0 && y == 0) { den = 1; }
                    all += (double)std::norm(P) + std::norm(Q);
                    for (int s = 0; s < 2; ++s) {   // |(dx,dy) Z - (P,Q)|, Z the least-squares surface
                        const Cf q = s ? -Q : Q;
                        const Cf Z = Cf(0, -1) * (sx[x] * P + sy[y] * q) / (float)std::max(den, 1e-20);
                        e[s] += std::norm(Cf(0, sx[x]) * Z - P) + std::norm(Cf(0, sy[y]) * Z - q);
                    }
                }
            }
            up = all > 0 ? std::sqrt(e[0] / all) : 1; down = all > 0 ? std::sqrt(e[1] / all) : 1;
        }
    };
    double part(std::vector<float> v, double p) {   // percentile
        const std::size_t k = (std::size_t)std::min<double>(v.size() - 1.0, std::max(0.0, p / 100 * (v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return v[k];
    }
    // A blank map with a few dots in it.
    bool emptyHeight(const Plane& h) {
        const auto m = std::minmax_element(h.v.begin(), h.v.end());
        const double range = *m.second - *m.first;
        return range < 2 / 255.0 || part(h.v, 99) - part(h.v, 1) < 0.15 * range;
    }
    // The height in texels. atlas = a sheet of separate pieces: only its small relief is kept.
    Plane integrate(const Image& n, bool& atlas, bool& down, double& misfit) {
        const int W = n.w, H = n.h;
        Plane x = channel(n, 0), y = channel(n, 1);
        for (float& v : x.v) { v = -(v * 2 - 1); }
        for (float& v : y.v) { v = -(v * 2 - 1); }   // green up; rows run down
        Plane x4(W / 4, H / 4), y4(W / 4, H / 4);
        for (int j = 0; j < H / 4; ++j) { for (int i = 0; i < W / 4; ++i) { x4.at(i, j) = x.at(i * 4, j * 4); y4.at(i, j) = y.at(i * 4, j * 4); } }
        double up, dn;
        Slopes(x4, y4).misfit(up, dn);
        down = dn * 1.15 < up;
        atlas = !(up * 1.15 < dn) && !down;
        if (atlas) { double u, d; Slopes(x, y).misfit(u, d); down = d * 1.05 < u; }   // no clear answer: whole size; a tie = green up
        for (std::size_t i = 0; i < x.v.size(); ++i) {
            const float z = std::max(n.px[i * 4 + 2] / 127.5f - 1, 0.2f);
            x.v[i] /= z; y.v[i] = (down ? -y.v[i] : y.v[i]) / z;
        }
        Slopes s(x, y);
        double other;
        s.misfit(misfit, other);
        Grid z; z.w = W; z.h = H; z.v.resize(x.v.size());
        const double hp = atlas ? kHpAtlas : kHpCycles;
        for (int j = 0; j < H; ++j) {
            const double fy = j <= H / 2 ? j : j - H;
            for (int i = 0; i < W; ++i) {
                Cf P, Q; s.at(i, j, P, Q);
                const double den = (double)s.sx[i] * s.sx[i] + (double)s.sy[j] * s.sy[j], fx = i <= W / 2 ? i : i - W;
                const Cf Z = (i == 0 && j == 0) ? Cf(0, 0) : Cf(0, -1) * (s.sx[i] * P + s.sy[j] * Q) / (float)std::max(den, 1e-20);
                z.v[(std::size_t)j * W + i] = Z * (float)(1 - std::exp(-(fx * fx + fy * fy) / (hp * hp)));
            }
        }
        fft2(z, true);
        Plane h(W, H);
        for (std::size_t i = 0; i < h.v.size(); ++i) { h.v[i] = z.v[i].real(); }
        return h;
    }
    // 0..1 round 0.5, as deep as the author made it.
    void encodeHeight(Plane& h) {
        const double lo = part(h.v, 0.1), hi = part(h.v, 99.9), depth = (hi - lo) / std::sqrt((double)h.w * h.h);
        const double k = std::min(1.0, std::max(kMinRange, depth / kPbrDepth));
        for (float& v : h.v) { v = (float)(0.5 + k * (std::min(1.0, std::max(0.0, (v - lo) / std::max(hi - lo, 1e-9))) - 0.5)); }
    }
    // How far the height is a copy of the picture's brightness, 0..1 (coherence over windows).
    double sameAs(const Plane& a, const Plane& b) {
        const int n = a.w, T = n >= 128 ? 64 : 32;
        std::vector<double> xx((std::size_t)T * T), yy(xx.size()); std::vector<std::complex<double>> xy(xx.size());
        std::vector<float> win(T);
        for (int i = 0; i < T; ++i) { win[i] = (float)(0.5 - 0.5 * std::cos(2 * kPi * i / (T - 1))); }
        for (int i = 0; i + T <= n; i += T / 2) {
            for (int j = 0; j + T <= n; j += T / 2) {
                double ma = 0, mb = 0;
                for (int y = 0; y < T; ++y) { for (int x = 0; x < T; ++x) { ma += a.at(j + x, i + y); mb += b.at(j + x, i + y); } }
                ma /= T * T; mb /= T * T;
                Grid A, B; A.w = A.h = B.w = B.h = T; A.v.resize(xx.size()); B.v.resize(xx.size());
                for (int y = 0; y < T; ++y) { for (int x = 0; x < T; ++x) {
                    A.v[y * T + x] = Cf((float)(a.at(j + x, i + y) - ma) * win[y] * win[x], 0);
                    B.v[y * T + x] = Cf((float)(b.at(j + x, i + y) - mb) * win[y] * win[x], 0);
                } }
                fft2(A); fft2(B);
                for (std::size_t k = 0; k < xx.size(); ++k) { xx[k] += std::norm(A.v[k]); yy[k] += std::norm(B.v[k]); xy[k] += std::complex<double>(std::conj(A.v[k]) * B.v[k]); }
            }
        }
        double up = 0, all = 0;
        for (std::size_t k = 1; k < xx.size(); ++k) { up += std::norm(xy[k]) / std::max(xx[k], 1e-30); all += yy[k]; }
        return all > 0 ? up / all : 0;
    }
    Plane ranks(const Plane& a) {
        std::vector<std::uint32_t> o(a.v.size());
        for (std::uint32_t i = 0; i < o.size(); ++i) { o[i] = i; }
        std::stable_sort(o.begin(), o.end(), [&a](std::uint32_t x, std::uint32_t y) { return a.v[x] < a.v[y]; });
        Plane r(a.w, a.h);
        for (std::uint32_t i = 0; i < o.size(); ++i) { r.v[o[i]] = (float)i / o.size(); }
        return r;
    }

    // ---- what there is -------------------------------------------------------------------------------------------------
    struct Item {
        std::string stem;                        // "sub\tx_a", in small letters
        std::string folder;                      // the scan's row
        std::string normal, param, wide;         // files; wide = a _diffusespec beside a _spec
        std::string picture; std::uint64_t pictureAt = 0, pictureSize = ~0ull;
        bool alphaHeight = false;                // _nh
        char kind = 0;                           // 'p' _param, 's' _spec, 'd' _diffusespec, 'm' old MGE XE's _parameters, 0 = none
        bool classic = false;                    // a _spec that is a colour
        float rough = kRoughDefault, metal = 0;  // constants (old MGE XE)
        bool v1 = false, roughMap = false, metalMap = false, occlusionMap = false, roughNormal = false, occlusionNormal = false;   // the same
        std::uint64_t time = 0, bytes = 0;       // newest source; guess of the result's size
        float mean = -1;                         // the roughness map's average
        bool gloss = false;
        std::string note;
    };
    struct Scan { std::vector<Item> items; unsigned own = 0, noPicture = 0, notNormal = 0; };

    float roughOf(const Item& it, const std::uint8_t* p) {
        if (it.kind == 'd') { return p[3] / 255.0f; }
        if (it.kind == 's' && it.classic) { return it.roughMap ? p[3] / 255.0f : (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) / 255.0f; }
        return p[1] / 255.0f;
    }
    // A _spec whose three colours move together is the old specular colour: no metal and no occlusion in it, roughness in its alpha.
    void judgeSpec(Item& it, const Image& s) {
        double m[4] = {}, d[4] = {}, c01 = 0, c02 = 0, c12 = 0, grey = 0;
        const std::size_t n = (std::size_t)s.w * s.h;
        for (std::size_t i = 0; i < n; ++i) { for (int c = 0; c < 4; ++c) { m[c] += s.px[i * 4 + c] / 255.0; } }
        for (double& v : m) { v /= (double)n; }
        int lo = 255, hi = 0; std::vector<float> alpha(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* p = &s.px[i * 4];
            const double a[4] = { p[0] / 255.0 - m[0], p[1] / 255.0 - m[1], p[2] / 255.0 - m[2], p[3] / 255.0 - m[3] }, mean = (p[0] + p[1] + p[2]) / 765.0;
            for (int c = 0; c < 4; ++c) { d[c] += a[c] * a[c]; }
            c01 += a[0] * a[1]; c02 += a[0] * a[2]; c12 += a[1] * a[2];
            for (int c = 0; c < 3; ++c) { grey += std::fabs(p[c] / 255.0 - mean); }
            lo = std::min<int>(lo, p[3]); hi = std::max<int>(hi, p[3]); alpha[i] = p[3] / 255.0f;
        }
        for (double& v : d) { v = std::sqrt(v / (double)n); }
        if (std::min({ d[0], d[1], d[2] }) <= 1e-3) { it.classic = false; }
        else if (grey / (3.0 * n) < 0.02) { it.classic = true; }
        else { it.classic = std::min({ c01 / (n * d[0] * d[1]), c02 / (n * d[0] * d[2]), c12 / (n * d[1] * d[2]) }) >= 0.9; }
        if (it.classic) { it.roughMap = hi - lo > 2 && part(alpha, 50) < 0.99; }
    }
    // Is a file called _n a normal map? Something else may end the same way.
    bool looksNormal(const Image& i) {
        double m[3] = {};
        for (std::size_t k = 0; k < i.px.size(); k += 4) { for (int c = 0; c < 3; ++c) { m[c] += i.px[k + c]; } }
        for (double& v : m) { v /= i.px.size() / 4 * 255.0; }
        return m[2] > 0.55 && std::fabs(m[0] - 0.5) < 0.2 && std::fabs(m[1] - 0.5) < 0.2;
    }
    // Things that are rough in any world: a pack that says they shine has its maps the other way round. 0 = says nothing, 1 = it shines, 2 = rough.
    // Walls and doors can be of metal: only a very low value counts there.
    int vote(const Item& it) {
        static const char* const strong[] = { "brick", "cobble", "rock", "stone", "dirt", "mud", "wood", "plank", "rope", "plaster", "thatch", "sand", "grass", "bark", "straw", "cloth", "rug", "carpet", "stucco", "road", "gravel", "roof", "concrete" };
        static const char* const weak[] = { "wall", "door", "floor" };
        const std::string n = it.stem.substr(it.stem.find_last_of('\\') + 1);
        for (const char* s : strong) { if (n.find(s) != std::string::npos) { return it.mean < 0.35f ? 1 : it.mean > 0.5f ? 2 : 0; } }
        for (const char* s : weak) { if (n.find(s) != std::string::npos) { return it.mean < 0.15f ? 1 : it.mean > 0.5f ? 2 : 0; } }
        return 0;
    }
    std::string setOf(const Item& it) {   // folder + the name's first two words: what one author made in one go
        const std::string n = it.stem.substr(it.stem.find_last_of('\\') + 1);
        std::size_t p = n.find('_');
        if (p != std::string::npos) { p = n.find('_', p + 1); }
        return it.folder + "|" + it.kind + (it.classic ? "c|" : "|") + n.substr(0, p);
    }
    std::map<std::string, std::string> readMaterial(const std::string& path) {
        std::map<std::string, std::string> kv;
        Bytes b;
        if (!read(path, b, 0, 65536)) { return kv; }
        std::string line;
        b.push_back('\n');
        for (const std::uint8_t c : b) {
            if (c != '\n' && c != '\r') { line += (char)c; continue; }
            const std::size_t e = line.find('=');
            auto trim = [](std::string s) { while (!s.empty() && (unsigned char)s.back() <= ' ') { s.pop_back(); } std::size_t i = 0; while (i < s.size() && (unsigned char)s[i] <= ' ') { ++i; } return s.substr(i); };
            if (e != std::string::npos) { kv[lower(trim(line.substr(0, e)))] = lower(trim(line.substr(e + 1))); }
            line.clear();
        }
        return kv;
    }

    void inThreads(std::size_t n, unsigned threads, const std::function<void(std::size_t)>& f) {
        std::atomic<std::size_t> next{ 0 };
        std::vector<std::thread> t;
        for (unsigned i = 0; i < threads; ++i) { t.emplace_back([&] { for (std::size_t k; (k = next++) < n;) { f(k); } }); }
        for (auto& x : t) { x.join(); }
    }

    Scan scan(const PbrSettings& s) {
        const std::string data = s.mw + "\\Data Files";
        Files tex, mats;
        PackedFiles packed;
        list(data + "\\Textures", "", tex, 0);
        list(data + "\\Materials", "", mats, 0);
        listArchives(data, packed);
        Scan r;
        std::map<std::string, Item> found;
        auto has = [&tex](const std::string& n) -> const FileInfo* { const auto i = tex.find(n); return i == tex.end() ? nullptr : &i->second; };
        auto note = [](Item& it, const FileInfo& f, std::string& where) { where = f.path; it.time = std::max(it.time, f.time); };
        for (const auto& f : tex) {
            static const char* const kinds[] = { "_nh.dds", "_n.dds", "_param.dds", "_spec.dds", "_diffusespec.dds" };
            for (const char* k : kinds) {
                if (!ends(f.first, k) || f.first.compare(0, 6, "grass\\") == 0) { continue; }
                const std::string stem = f.first.substr(0, f.first.size() - std::strlen(k));
                if (!stem.empty() && stem.back() != '\\') { found[stem].stem = stem; }
            }
        }
        for (auto& f : found) {
            Item& it = f.second;
            const std::string& n = f.first;
            if (const FileInfo* p = has(n + "_nh.dds")) { note(it, *p, it.normal); it.alphaHeight = true; }
            else if (const FileInfo* q = has(n + "_n.dds")) { note(it, *q, it.normal); }
            if (const FileInfo* p = has(n + "_param.dds")) { note(it, *p, it.param); it.kind = 'p'; }
            else if (const FileInfo* q = has(n + "_spec.dds")) { note(it, *q, it.param); it.kind = 's'; if (const FileInfo* d = has(n + "_diffusespec.dds")) { note(it, *d, it.wide); } }
            else if (const FileInfo* d = has(n + "_diffusespec.dds")) { note(it, *d, it.param); it.kind = 'd'; }
            const std::size_t cut = n.find('\\');
            it.folder = cut == std::string::npos ? "Textures" : "Textures\\" + n.substr(0, cut);
        }
        // Old MGE XE: materials\<texture>.txt.
        for (const auto& f : mats) {
            if (!ends(f.first, ".txt")) { continue; }
            const std::string stem = f.first.substr(0, f.first.size() - 4);
            auto kv = readMaterial(f.second.path);
            auto file = [&](const char* key) -> const FileInfo* {
                std::string v = slashes(kv[key]);
                if (v.compare(0, 10, "materials\\") == 0) { const auto i = mats.find(v.substr(10)); return i == mats.end() ? nullptr : &i->second; }
                if (v.compare(0, 9, "textures\\") == 0) { return has(v.substr(9)); }
                return nullptr;
            };
            const FileInfo* nm = file("normalstexture");
            if (!nm || found.count(stem)) { continue; }
            Item it;
            it.stem = stem; it.folder = "Materials (made for old MGE XE)"; it.time = f.second.time;
            note(it, *nm, it.normal);
            std::string rough = kv["roughness"];
            std::replace(rough.begin(), rough.end(), ',', '.');
            it.rough = rough.empty() ? 0.6f : std::min(1.0f, std::max(0.0f, (float)std::atof(rough.c_str())));
            const std::string rs = kv["roughnesssource"], fs = kv["fresnelsource"], ss = kv["specocclusionsource"];
            it.metal = fs == "metallic" ? 1.0f : 0.0f;
            it.v1 = kv["materialversion"] == "1";
            const FileInfo* pt = file("parameterstexture");
            if (pt && (rs == "parameters_map" || fs == "parameters_map" || ss == "parameters_map")) {
                note(it, *pt, it.param); it.kind = 'm';
                it.roughMap = rs == "parameters_map"; it.metalMap = fs == "parameters_map"; it.occlusionMap = ss == "parameters_map";
            }
            it.roughNormal = rs == "normals_alpha"; it.occlusionNormal = ss == "normals_alpha";
            found.emplace(stem, it);
        }
        for (auto& f : found) {
            Item& it = f.second;
            if (has(f.first + "_paramh.dds") || has(f.first + "_paramh_np.dds")) { ++r.own; continue; }   // made for us already
            for (const char* e : { ".dds", ".tga" }) {
                if (it.picture.empty()) {
                    if (const FileInfo* p = has(f.first + e)) { it.picture = p->path; }
                    else { const auto a = packed.find(f.first + e); if (a != packed.end()) { it.picture = a->second.archive; it.pictureAt = a->second.at; it.pictureSize = a->second.size; } }
                }
            }
            if (it.picture.empty() && !has(f.first + ".bmp")) { ++r.noPicture; continue; }
            r.items.push_back(std::move(it));
        }
        // A look at each map's small version.
        std::vector<char> drop(r.items.size());
        inThreads(r.items.size(), std::max(2u, std::min(8u, std::thread::hardware_concurrency())), [&](std::size_t i) {
            Item& it = r.items[i];
            Image m;
            Bytes head;
            int side = 0;
            auto big = [&](const std::string& p) { if (read(p, head, 0, 148)) { const Head h = headOf(head); if (h.ok) { side = std::max(side, h.w * h.h); } } };
            if (!it.normal.empty()) {
                if (!load(it.normal, m, true)) { it.note = "unreadable normal map"; it.normal.clear(); }
                else if (!looksNormal(m)) { it.note = "not a normal map"; it.normal.clear(); }
                else { big(it.normal); }
            }
            if (!it.param.empty()) {
                if (!load(it.param, m, true)) { it.note += " unreadable material map"; it.param.clear(); it.kind = 0; }
                else {
                    big(it.param);
                    if (it.kind == 's') { judgeSpec(it, m); }
                    double sum = 0;
                    for (std::size_t k = 0; k < m.px.size(); k += 4) { sum += roughOf(it, &m.px[k]); }
                    it.mean = (float)(sum / (m.px.size() / 4));
                }
            }
            if (it.normal.empty() && it.param.empty()) { drop[i] = 1; }
            it.bytes = (std::uint64_t)side * 4 / 3 + 128;
        });
        std::vector<Item> kept;
        for (std::size_t i = 0; i < r.items.size(); ++i) { if (drop[i]) { ++r.notNormal; } else { kept.push_back(std::move(r.items[i])); } }
        r.items.swap(kept);
        // Roughness or gloss? The names and pages of the packs mislead; the rough things of a set tell, else those of its folder.
        if (s.shine == Shine::Auto) {
            std::map<std::string, std::pair<int, int>> set, folder;
            for (const Item& it : r.items) {
                if (it.kind == 0 || it.kind == 'm') { continue; }
                const int v = vote(it);
                if (v == 1) { ++set[setOf(it)].first; ++folder[it.folder].first; }
                if (v == 2) { ++set[setOf(it)].second; ++folder[it.folder].second; }
            }
            for (Item& it : r.items) {
                if (it.kind == 0 || it.kind == 'm') { continue; }
                const auto v = set.find(setOf(it));
                if (v != set.end() && v->second.first != v->second.second) { it.gloss = v->second.first > v->second.second; continue; }
                const auto& w = folder[it.folder];   // several packs may be in it: it must be clear
                it.gloss = w.first >= 3 && w.first > 4 * w.second;
            }
        } else if (s.shine == Shine::Invert) { for (Item& it : r.items) { it.gloss = it.kind != 0 && it.kind != 'm'; } }
        else if (s.shine == Shine::Ignore) { for (Item& it : r.items) { if (it.kind != 'm') { it.param.clear(); it.wide.clear(); it.kind = 0; } } }
        return r;
    }

    // ---- one texture ---------------------------------------------------------------------------------------------------
    bool squeeze(const Bytes& px, int W, int H, Bytes& dds) {
        int mips = 1;
        for (int m = std::max(W, H); m > 1; m >>= 1) { ++mips; }
        dds.assign(128, 0);
        auto put = [&dds](std::size_t at, std::uint32_t v) { std::memcpy(&dds[at], &v, 4); };
        std::memcpy(&dds[0], "DDS ", 4);
        put(4, 124); put(8, 0xA1007); put(12, H); put(16, W); put(20, (std::uint32_t)((W + 3) / 4 * ((H + 3) / 4) * 16)); put(28, mips);
        put(76, 32); put(80, 4); std::memcpy(&dds[84], "DXT5", 4); put(108, 0x401008);
        std::vector<float> f;
        Bytes cur = px;
        for (int m = 0, w = W, h = H; m < mips; ++m) {
            const std::size_t at = dds.size();
            dds.resize(at + (std::size_t)((w + 3) / 4) * ((h + 3) / 4) * 16);
            std::uint8_t* o = &dds[at];
            for (int y = 0; y < h; y += 4) {
                for (int x = 0; x < w; x += 4, o += 16) {
                    std::uint8_t b[64];
                    for (int j = 0; j < 4; ++j) { for (int i = 0; i < 4; ++i) { std::memcpy(b + (j * 4 + i) * 4, &cur[((std::size_t)std::min(y + j, h - 1) * w + std::min(x + i, w - 1)) * 4], 4); } }
                    stb_compress_dxt_block(o, b, 1, STB_DXT_HIGHQUAL);
                }
            }
            if (m + 1 == mips) { break; }
            const int nw = std::max(1, w / 2), nh = std::max(1, h / 2);
            std::vector<float> n((std::size_t)nw * nh * 4);
            for (int y = 0; y < nh; ++y) {
                for (int x = 0; x < nw; ++x) {
                    for (int c = 0; c < 4; ++c) {
                        float a = 0;
                        for (int k = 0; k < 4; ++k) {
                            const std::size_t i = ((std::size_t)std::min(y * 2 + (k >> 1), h - 1) * w + std::min(x * 2 + (k & 1), w - 1)) * 4 + c;
                            a += f.empty() ? (float)px[i] : f[i];
                        }
                        n[((std::size_t)y * nw + x) * 4 + c] = a / 4;
                    }
                }
            }
            f.swap(n); w = nw; h = nh;
            cur.resize(f.size());
            for (std::size_t i = 0; i < f.size(); ++i) { cur[i] = (std::uint8_t)std::lround(f[i]); }
        }
        return true;
    }

    bool convert(const Item& it, Bytes& dds, std::string& said) {
        Image par, nm, wide;
        if (!it.param.empty() && !load(it.param, par)) { said = "cannot read " + it.param; return false; }
        if (!it.normal.empty() && !load(it.normal, nm)) { said = "cannot read " + it.normal; return false; }
        int W = 0, H = 0;
        for (const Image* i : { &par, &nm }) { if (i->w * i->h > W * H) { W = i->w; H = i->h; } }
        W = pow2(W); H = pow2(H);
        while (std::max(W, H) > 8192 || W * H > kMaxTexels) { W = std::max(4, W / 2); H = std::max(4, H / 2); }
        Plane metal(W, H, it.metal), rough(W, H, it.rough), ao(W, H, 1.0f), height(W, H, 0.5f);
        if (it.kind) {
            Plane r(par.w, par.h);
            for (std::size_t i = 0; i < r.v.size(); ++i) { r.v[i] = roughOf(it, &par.px[i * 4]); }
            if (it.kind != 'm' || it.roughMap) { rough = resize(r, W, H); }
            if (it.kind == 'p' || (it.kind == 's' && !it.classic)) {
                metal = resize(channel(par, 0), W, H);
                Plane a = channel(par, it.kind == 'p' ? 3 : 2);
                double m = 0, q = 0;
                for (const float v : a.v) { m += v; q += (double)v * v; }
                m /= (double)a.v.size(); q = q / (double)a.v.size() - m * m;
                if (q > 1 / 255.0 / 255.0) { ao = resize(a, W, H); }   // one value everywhere is no occlusion
            }
            if (it.kind == 'm') {
                if (it.metalMap) { Plane a = channel(par, 0); if (!it.v1) { for (float& v : a.v) { v = 1 - v; } } metal = resize(a, W, H); }
                if (it.occlusionMap) { ao = resize(channel(par, 3), W, H); }
            }
            if (!it.wide.empty() && load(it.wide, wide) && wide.w * wide.h > par.w * par.h) { rough = resize(channel(wide, 3), W, H); }
        }
        if (it.roughNormal && nm.w) { rough = resize(channel(nm, 3), W, H); }
        if (it.occlusionNormal && nm.w) { ao = resize(channel(nm, 3), W, H); }
        if (it.gloss) { for (float& v : rough.v) { v = 1 - v; } }
        std::string how = "no relief";
        if (nm.w) {
            bool flat = false;
            Plane h;
            if (it.alphaHeight) { h = channel(nm, 3); if (!emptyHeight(h)) { how = "its own height"; } else { h = Plane(); } }
            if (!h.w) {
                int w2 = pow2(nm.w), h2 = pow2(nm.h);
                while (std::max(w2, h2) > 8192 || w2 * h2 > kMaxTexels) { w2 = std::max(4, w2 / 2); h2 = std::max(4, h2 / 2); }
                if (w2 != nm.w || h2 != nm.h) {
                    Image n; n.w = w2; n.h = h2; n.px.assign((std::size_t)w2 * h2 * 4, 255);
                    for (int c = 0; c < 3; ++c) { const Plane p = resize(channel(nm, c), w2, h2); for (std::size_t i = 0; i < p.v.size(); ++i) { n.px[i * 4 + c] = (std::uint8_t)std::lround(255 * std::min(1.0f, std::max(0.0f, p.v[i]))); } }
                    nm = std::move(n);
                }
                bool atlas, down; double miss;
                h = integrate(nm, atlas, down, miss);
                const double relief = part(h.v, 99.9) - part(h.v, 0.1);
                if (emptyHeight(h)) { flat = true; how = "flat: an empty normal map"; }
                else if (miss > 0.7 && relief < 4) { flat = true; how = "flat: a normal map of noise"; }
                else {
                    encodeHeight(h);
                    char t[96]; std::snprintf(t, sizeof t, "from the normal map%s%s, relief %.1f texels", atlas ? ", a sheet of pieces" : "", down ? ", green down" : "", relief);
                    how = t;
                }
            }
            nm = Image();
            if (!flat && !it.picture.empty()) {
                Image pic;
                if (load(it.picture, pic, false, it.pictureAt, it.pictureSize)) {
                    int n = 512;
                    for (const int v : { pic.w, pic.h, h.w, h.h }) { n = std::min(n, v); }
                    if (n >= 64) {
                        const Plane l = resize(luma(pic), n, n), q = resize(h, n, n);
                        const double c = std::max(sameAs(l, q), sameAs(ranks(l), q));
                        if (c >= 0.9) { flat = true; how = "flat: that height is only the picture's brightness"; }
                    }
                }
            }
            if (!flat) { height = resize(h, W, H); }
        }
        Bytes px((std::size_t)W * H * 4);
        auto u8 = [](float v) { return (std::uint8_t)std::lround(255 * std::min(1.0f, std::max(0.0f, v))); };
        double mr = 0;
        for (std::size_t i = 0; i < height.v.size(); ++i) {
            px[i * 4] = u8(metal.v[i]); px[i * 4 + 1] = u8(rough.v[i]); px[i * 4 + 3] = u8(height.v[i]);
            px[i * 4 + 2] = u8(0.5f * std::sqrt(std::max(0.0f, std::min(1.0f, ao.v[i]))));
            mr += rough.v[i];
        }
        char t[256];
        std::snprintf(t, sizeof t, "%dx%d, roughness %.2f%s, %s", W, H, mr / (double)height.v.size(), it.gloss ? " (turned round)" : "", how.c_str());
        said = t;
        return squeeze(px, W, H, dds);
    }

    // ---- our folder ----------------------------------------------------------------------------------------------------
    std::string outOf(const PbrSettings& s) { return s.out.empty() ? s.mw + "\\Data Files\\Textures\\" XES_PBR : s.out; }
    // List of what we wrote: "<size> <newest source's time> <how the shine was read> <name>".
    struct Made { unsigned long long size = 0, time = 0; int shine = 0; };
    std::map<std::string, Made> readMade(const std::string& out) {
        std::map<std::string, Made> m;
        if (FILE* f = std::fopen((out + "\\made.txt").c_str(), "r")) {
            char line[700], name[600];
            Made k;
            while (std::fgets(line, sizeof line, f)) { if (std::sscanf(line, "%llu %llu %d %599[^\r\n]", &k.size, &k.time, &k.shine, name) == 4) { m[name] = k; } }
            std::fclose(f);
        }
        return m;
    }
    std::uint64_t sizeOf(const std::string& p) {
        WIN32_FILE_ATTRIBUTE_DATA d;
        return GetFileAttributesExA(p.c_str(), GetFileExInfoStandard, &d) ? (std::uint64_t)d.nFileSizeHigh << 32 | d.nFileSizeLow : 0;
    }
}

int pbrScan(const PbrSettings& s) {
    const Scan r = scan(s);
    const auto made = readMade(outOf(s));
    struct Row { unsigned n = 0, done = 0, gloss = 0, rough = 0; std::uint64_t bytes = 0; };
    std::map<std::string, Row> rows;
    for (const Item& it : r.items) {
        Row& w = rows[it.folder];
        ++w.n; w.gloss += it.gloss; w.rough += it.kind != 0;
        const auto m = made.find(it.stem + "_paramh.dds");
        if (m != made.end() && m->second.time >= it.time) { ++w.done; } else { w.bytes += it.bytes; }
        if (s.verbose) { std::printf("item\t%s\t%c%s\t%.2f\t%s\t%s\n", it.stem.c_str(), it.kind ? it.kind : '-', it.classic ? "c" : "", it.mean, it.gloss ? "gloss" : "", it.note.c_str()); }
    }
    // folder, textures, already made, MB still to write, with a roughness map, of them read as gloss
    for (const auto& w : rows) { std::printf("folder\t%s\t%u\t%u\t%.0f\t%u\t%u\n", w.first.c_str(), w.second.n, w.second.done, w.second.bytes / 1048576.0, w.second.rough, w.second.gloss); }
    std::printf("left\t%u\t%u\t%u\n", r.own, r.noPicture, r.notNormal);
    std::uint64_t bytes = 0;
    for (const auto& m : made) { bytes += m.second.size; }
    std::printf("made\t%zu\t%.0f\n", made.size(), bytes / 1048576.0);
    return 0;
}

int pbrConvert(const PbrSettings& s) {
    const std::string out = outOf(s);
    Scan r = scan(s);
    auto made = readMade(out);
    const std::set<std::string> want(s.folders.begin(), s.folders.end());
    std::vector<const Item*> todo;
    for (const Item& it : r.items) {
        if (!want.empty() && !want.count(it.folder)) { continue; }
        const auto m = made.find(it.stem + "_paramh.dds");
        if (m != made.end() && m->second.time >= it.time && m->second.shine == (int)s.shine && sizeOf(out + "\\" + it.stem + "_paramh.dds") == m->second.size) { continue; }
        todo.push_back(&it);
    }
    std::printf("todo\t%zu\n", todo.size());
    std::fflush(stdout);
    if (todo.empty()) { return 0; }
    makeFolders(out + "\\x");
    FILE* listFile = std::fopen((out + "\\made.txt").c_str(), "a");   // written as it goes: what a stopped run made is known too
    if (!listFile) { std::printf("error\tcannot write to %s\n", out.c_str()); return 1; }
    std::mutex mx, large;
    unsigned done = 0, bad = 0;
    bool full = false;
    inThreads(todo.size(), std::max(1u, std::min(4u, std::thread::hardware_concurrency() / 2)), [&](std::size_t i) {
        { std::lock_guard<std::mutex> l(mx); if (full) { return; } }
        const Item& it = *todo[i];
        std::unique_lock<std::mutex> one(large, std::defer_lock);
        if (it.bytes > (6u << 20)) { one.lock(); }   // 4096 x 4096: about 1.5 GB while it works, so one at a time
        Bytes dds;
        std::string said;
        bool ok = false;
        try { ok = convert(it, dds, said); } catch (const std::bad_alloc&) { said = "not enough memory"; }
        const std::string name = it.stem + "_paramh.dds", path = out + "\\" + name;
        if (ok) {
            makeFolders(path);
            FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
            ok = f && std::fwrite(dds.data(), 1, dds.size(), f) == dds.size();
            ok = f && std::fclose(f) == 0 && ok;
            if (!ok) { DeleteFileA((path + ".tmp").c_str()); said = "cannot write (disk full?)"; std::lock_guard<std::mutex> l(mx); full = true; }
            else { ok = MoveFileExA((path + ".tmp").c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0; }
        }
        std::lock_guard<std::mutex> l(mx);
        ++done; bad += !ok;
        if (ok) { std::fprintf(listFile, "%zu %llu %d %s\n", dds.size(), (unsigned long long)it.time, (int)s.shine, name.c_str()); std::fflush(listFile); }
        std::printf("%s\t%u\t%zu\t%s\t%s\n", ok ? "ok" : "bad", done, todo.size(), it.stem.c_str(), said.c_str());
        std::fflush(stdout);
    });
    std::fclose(listFile);
    std::printf("done\t%u\t%u\n", done - bad, bad);
    return full ? 1 : 0;
}

// Only what is on our list, only where its size is still what we wrote; then the folders that are empty.
int pbrRemove(const PbrSettings& s) {
    const std::string out = outOf(s);
    const auto made = readMade(out);
    unsigned gone = 0, kept = 0;
    std::set<std::string> dirs;
    for (const auto& m : made) {
        const std::string p = out + "\\" + m.first;
        if (m.first.find("..") != std::string::npos || m.first.find(':') != std::string::npos) { ++kept; continue; }
        DeleteFileA((p + ".tmp").c_str());
        const std::uint64_t now = sizeOf(p);
        if (now == 0 || now != m.second.size || !DeleteFileA(p.c_str())) { kept += now != 0; continue; }
        ++gone;
        for (std::size_t i = m.first.find_last_of('\\'); i != std::string::npos && i > 0; i = m.first.find_last_of('\\', i - 1)) { dirs.insert(m.first.substr(0, i)); }
    }
    for (auto d = dirs.rbegin(); d != dirs.rend(); ++d) { RemoveDirectoryA((out + "\\" + *d).c_str()); }
    if (!kept) { DeleteFileA((out + "\\made.txt").c_str()); RemoveDirectoryA(out.c_str()); }
    std::printf("removed\t%u\t%u\n", gone, kept);
    return 0;
}
}
