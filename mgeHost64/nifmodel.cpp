#include "nifmodel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace NifModel {
    namespace {
        std::string lower(std::string s) {
            for (char& c : s) { c = c == '/' ? '\\' : (char)std::tolower((unsigned char)c); }
            return s;
        }
        bool readWhole(const std::string& path, Bytes& out) {
            FILE* f = nullptr;
            if (fopen_s(&f, path.c_str(), "rb") || !f) { return false; }
            _fseeki64(f, 0, SEEK_END);
            const long long n = _ftelli64(f);
            _fseeki64(f, 0, SEEK_SET);
            out.resize(n > 0 ? (std::size_t)n : 0);
            const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
            std::fclose(f);
            return ok;
        }
    }

    // ---- files -------------------------------------------------------------------------------------------------------
    Files::Files(const std::string& gameDir) : m_data(gameDir + "\\Data Files\\") {
        // Morrowind.ini names the add-on archives in load order; Morrowind.bsa is always there. The later one wins.
        std::vector<std::string> names{ "Morrowind.bsa" };
        Bytes ini;
        if (readWhole(gameDir + "\\Morrowind.ini", ini)) {
            const std::string s((const char*)ini.data(), ini.size());
            for (std::size_t p = 0; p < s.size();) {
                std::size_t e = s.find('\n', p);
                if (e == std::string::npos) { e = s.size(); }
                std::string line = s.substr(p, e - p);
                p = e + 1;
                while (!line.empty() && (unsigned char)line.back() <= ' ') { line.pop_back(); }
                const std::size_t eq = line.find('=');
                if (eq != std::string::npos && lower(line).rfind("archive ", 0) == 0) { names.push_back(line.substr(eq + 1)); }
            }
        }
        for (const std::string& name : names) {
            FILE* f = nullptr;
            const std::string path = m_data + name;
            if (fopen_s(&f, path.c_str(), "rb") || !f) { continue; }
            std::uint32_t head[3] = {};   // version, hash table offset (from byte 12), file count
            if (std::fread(head, 4, 3, f) == 3 && head[0] == 0x100 && head[2] < 1000000u && head[1] >= 12ull * head[2]) {
                Bytes table(head[1]);
                if (std::fread(table.data(), 1, table.size(), f) == table.size()) {
                    const std::uint32_t n = head[2];
                    const std::uint32_t* rec = (const std::uint32_t*)table.data();
                    const std::size_t names0 = 12ull * n;
                    for (std::uint32_t i = 0; i < n; ++i) {
                        const std::size_t at = names0 + rec[2ull * n + i];
                        const void* end = at < table.size() ? std::memchr(&table[at], 0, table.size() - at) : nullptr;
                        if (!end) { continue; }
                        m_index[lower((const char*)&table[at])] = { (unsigned)m_archives.size(), rec[2 * i], 12ull + head[1] + 8ull * n + rec[2 * i + 1] };
                    }
                    m_archives.push_back(path);
                }
            }
            std::fclose(f);
        }
    }

    bool Files::read(std::string path, Bytes& out) const {
        path = lower(path);
        if (readWhole(m_data + path, out)) { return true; }
        const auto it = m_index.find(path);
        if (it == m_index.end()) { return false; }
        FILE* f = nullptr;
        if (fopen_s(&f, m_archives[it->second.archive].c_str(), "rb") || !f) { return false; }
        out.resize(it->second.size);
        const bool ok = _fseeki64(f, (long long)it->second.offset, SEEK_SET) == 0
                     && std::fread(out.data(), 1, out.size(), f) == out.size();
        std::fclose(f);
        return ok;
    }

    // ---- maths -------------------------------------------------------------------------------------------------------
    Vec3 Xform::dir(const Vec3& p) const {
        return { r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z, r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z,
                 r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z };
    }
    Vec3 Xform::point(const Vec3& p) const {
        const Vec3 d = dir(p);
        return { d.x * s + t.x, d.y * s + t.y, d.z * s + t.z };
    }
    Xform mul(const Xform& a, const Xform& b) {
        Xform o;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) { o.r[i][j] = a.r[i][0] * b.r[0][j] + a.r[i][1] * b.r[1][j] + a.r[i][2] * b.r[2][j]; }
        }
        o.t = a.point(b.t);
        o.s = a.s * b.s;
        return o;
    }

    namespace {
        void fromQuat(const Quat& q, float r[3][3]) {
            const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z), k = n > 0 ? 1.0f / n : 0.0f;
            const float w = q.w * k, x = q.x * k, y = q.y * k, z = q.z * k;
            r[0][0] = 1 - 2 * (y * y + z * z); r[0][1] = 2 * (x * y - w * z);     r[0][2] = 2 * (x * z + w * y);
            r[1][0] = 2 * (x * y + w * z);     r[1][1] = 1 - 2 * (x * x + z * z); r[1][2] = 2 * (y * z - w * x);
            r[2][0] = 2 * (x * z - w * y);     r[2][1] = 2 * (y * z + w * x);     r[2][2] = 1 - 2 * (x * x + y * y);
        }
        Quat slerp(const Quat& a, Quat b, float u) {
            float d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
            if (d < 0) { b = { -b.w, -b.x, -b.y, -b.z }; d = -d; }
            float ka = 1 - u, kb = u;
            if (d < 0.9995f) {
                const float th = std::acos(d), sn = std::sin(th);
                ka = std::sin((1 - u) * th) / sn;
                kb = std::sin(u * th) / sn;
            }
            return { ka * a.w + kb * b.w, ka * a.x + kb * b.x, ka * a.y + kb * b.y, ka * a.z + kb * b.z };
        }
        // The key pair around `time` and how far between them; clamped at the ends.
        template <class K> const K* span(const std::vector<K>& k, float time, const K*& next, float& u) {
            auto it = std::upper_bound(k.begin(), k.end(), time, [](float t, const K& e) { return t < e.t; });
            const K* b = it == k.end() ? &k.back() : &*it;
            const K* a = it == k.begin() ? &k.front() : &*(it - 1);
            next = b;
            u = b->t > a->t ? std::clamp((time - a->t) / (b->t - a->t), 0.0f, 1.0f) : 0.0f;
            return a;
        }
        Vec3 sample(const std::vector<Track::Key>& k, unsigned type, float time) {
            const Track::Key* b = nullptr;
            float u = 0;
            const Track::Key* a = span(k, time, b, u);
            float ha = 1 - u, hb = u, ta = 0, tb = 0;
            if (type == 2) {   // quadratic: a Hermite span on the keys' own tangents
                const float u2 = u * u, u3 = u2 * u;
                ha = 2 * u3 - 3 * u2 + 1; hb = -2 * u3 + 3 * u2; ta = u3 - 2 * u2 + u; tb = u3 - u2;
            }
            return { ha * a->v.x + hb * b->v.x + ta * a->bwd.x + tb * b->fwd.x, ha * a->v.y + hb * b->v.y + ta * a->bwd.y + tb * b->fwd.y,
                     ha * a->v.z + hb * b->v.z + ta * a->bwd.z + tb * b->fwd.z };
        }
    }

    void Track::apply(float time, Xform& local) const {
        if (!rot.empty()) {
            const Rot* b = nullptr;
            float u = 0;
            const Rot* a = span(rot, time, b, u);
            fromQuat(slerp(a->q, b->q, u), local.r);
        } else if (!euler[0].empty() || !euler[1].empty() || !euler[2].empty()) {
            float e[3] = {};
            for (int i = 0; i < 3; ++i) { if (!euler[i].empty()) { e[i] = sample(euler[i], eulerType[i], time).x; } }
            const Quat qx{ std::cos(e[0] / 2), std::sin(e[0] / 2), 0, 0 }, qy{ std::cos(e[1] / 2), 0, std::sin(e[1] / 2), 0 },
                       qz{ std::cos(e[2] / 2), 0, 0, std::sin(e[2] / 2) };
            Xform x, y, z;
            fromQuat(qx, x.r); fromQuat(qy, y.r); fromQuat(qz, z.r);
            const Xform m = mul(z, mul(y, x));
            std::memcpy(local.r, m.r, sizeof(m.r));
        }
        if (!pos.empty()) { local.t = sample(pos, posType, time); }
        if (!scale.empty()) { local.s = sample(scale, scaleType, time).x; }
    }

    bool Clip::group(const std::string& name, float& start, float& stop, bool& loops) const {
        const std::string n = lower(name) + ":";
        float s = -1, e = -1, ls = -1, le = -1, first = -1, last = -1;
        for (const auto& k : notes) {
            if (k.second.rfind(n, 0) != 0) { continue; }
            first = first < 0 ? k.first : std::min(first, k.first); last = std::max(last, k.first);
            std::string what = k.second.substr(n.size());
            what.erase(0, what.find_first_not_of(' ') == std::string::npos ? what.size() : what.find_first_not_of(' '));
            if (what == "start") { s = k.first; } else if (what == "stop") { e = k.first; }
            else if (what == "loop start") { ls = k.first; } else if (what == "loop stop") { le = k.first; }
        }
        loops = ls >= 0 && le > ls;
        if (loops) { s = ls; e = le; }
        if (s < 0 || e < s) { s = first; e = last; }
        if (s < 0) { return false; }
        start = s; stop = e;
        return true;
    }

    namespace {
        Quat toQuat(const float r[3][3]) {
            const float tr = r[0][0] + r[1][1] + r[2][2];
            if (tr > 0) {
                const float s = std::sqrt(tr + 1.0f) * 2.0f;
                return { s / 4, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s };
            }
            const int i = r[0][0] > r[1][1] && r[0][0] > r[2][2] ? 0 : r[1][1] > r[2][2] ? 1 : 2, j = (i + 1) % 3, k = (i + 2) % 3;
            const float s = std::sqrt(std::max(1e-12f, 1.0f + r[i][i] - r[j][j] - r[k][k])) * 2.0f;
            float v[3];
            v[i] = s / 4; v[j] = (r[j][i] + r[i][j]) / s; v[k] = (r[k][i] + r[i][k]) / s;
            return { (r[k][j] - r[j][k]) / s, v[0], v[1], v[2] };
        }
    }

    void Model::pose(const Clip& clip, float time, std::vector<Xform>& world, float time2, float mix) const {
        world.resize(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            Xform l = nodes[i].local;
            const auto it = clip.tracks.find(nodes[i].name);
            if (it != clip.tracks.end()) {
                it->second.apply(time, l);
                if (mix > 0.0f) {
                    Xform b = nodes[i].local;
                    it->second.apply(time2, b);
                    fromQuat(slerp(toQuat(l.r), toQuat(b.r), mix), l.r);
                    l.t = { l.t.x + mix * (b.t.x - l.t.x), l.t.y + mix * (b.t.y - l.t.y), l.t.z + mix * (b.t.z - l.t.z) };
                    l.s += mix * (b.s - l.s);
                }
            }
            world[i] = nodes[i].parent >= 0 ? mul(world[(std::size_t)nodes[i].parent], l) : l;
        }
    }

    void Model::skin(const Part& part, const std::vector<Xform>& world, std::vector<Vec3>& pos, std::vector<Vec3>& nrm) const {
        const std::size_t n = part.pos.size();
        pos.assign(n, {}); nrm.assign(n, {});
        if (part.bones.empty()) {
            const Xform& w = world[(std::size_t)part.node];
            for (std::size_t i = 0; i < n; ++i) { pos[i] = w.point(part.pos[i]); nrm[i] = w.dir(part.nrm[i]); }
            return;
        }
        for (const Part::Bone& b : part.bones) {
            if (b.node < 0) { continue; }
            const Xform m = mul(world[(std::size_t)b.node], b.bind);
            for (const auto& [v, k] : b.weights) {
                if (v >= n) { continue; }
                const Vec3 p = m.point(part.pos[v]), q = m.dir(part.nrm[v]);
                pos[v].x += k * p.x; pos[v].y += k * p.y; pos[v].z += k * p.z;
                nrm[v].x += k * q.x; nrm[v].y += k * q.y; nrm[v].z += k * q.z;
            }
        }
    }

    // ---- NIF 4.0.0.2 -------------------------------------------------------------------------------------------------
    // The format gives no block sizes: every block must be read to find the next. A type we have no use for is skipped to the
    // next place that reads as a known block name, so particles, morphs and mod-made blocks never lose the rest of the file.
    namespace {
        const char* const kTypes[] = {
            "NiNode", "NiBSAnimationNode", "NiBSParticleNode", "NiBillboardNode", "NiSwitchNode", "NiLODNode", "NiSortAdjustNode",
            "NiCollisionSwitch", "RootCollisionNode", "AvoidNode", "NiTriShape", "NiTriStrips", "NiTriShapeData", "NiTriStripsData",
            "NiTexturingProperty", "NiSourceTexture", "NiMaterialProperty", "NiAlphaProperty", "NiZBufferProperty",
            "NiVertexColorProperty", "NiWireframeProperty", "NiShadeProperty", "NiDitherProperty", "NiSpecularProperty",
            "NiStencilProperty", "NiFogProperty", "NiExtraData", "NiStringExtraData", "NiTextKeyExtraData", "NiVertWeightsExtraData",
            "NiKeyframeController", "NiKeyframeData", "NiVisController", "NiVisData", "NiGeomMorpherController", "NiMorphData",
            "NiAlphaController", "NiMaterialColorController", "NiPosData", "NiFloatData", "NiColorData", "NiUVController", "NiUVData",
            "NiFlipController", "NiPathController", "NiRollController", "NiLookAtController", "NiParticleSystemController",
            "NiBSPArrayController", "NiAutoNormalParticles", "NiAutoNormalParticlesData", "NiRotatingParticles",
            "NiRotatingParticlesData", "NiParticles", "NiParticlesData", "NiGravity", "NiParticleGrowFade", "NiParticleColorModifier",
            "NiParticleRotation", "NiParticleBomb", "NiPlanarCollider", "NiSphericalCollider", "NiSkinInstance", "NiSkinData",
            "NiSequenceStreamHelper", "NiCamera", "NiAmbientLight", "NiDirectionalLight", "NiPointLight", "NiSpotLight",
            "NiTextureEffect", "NiPixelData", "NiPalette", "NiLinesData", "NiLines", "NiScreenPolygon",
        };
        struct Reader {
            const Bytes& b;
            std::size_t p = 0;
            bool bad = false;
            bool has(std::size_t n) { if (n > b.size() - std::min(p, b.size())) { bad = true; } return !bad; }
            template <class T> T get() { T v{}; if (has(sizeof(T))) { std::memcpy(&v, &b[p], sizeof(T)); p += sizeof(T); } return v; }
            std::uint32_t u32() { return get<std::uint32_t>(); }
            std::uint16_t u16() { return get<std::uint16_t>(); }
            float f() { return get<float>(); }
            Vec3 v3() { Vec3 v; v.x = f(); v.y = f(); v.z = f(); return v; }
            void skip(std::size_t n) { if (has(n)) { p += n; } }
            std::string str() {
                const std::uint32_t n = u32();
                if (n > 4096 || !has(n)) { bad = true; return {}; }
                std::string s((const char*)b.data() + p, n);
                p += n;
                return s;
            }
            bool blockHere(std::size_t at) const {
                if (at + 8 > b.size()) { return false; }
                std::uint32_t n;
                std::memcpy(&n, &b[at], 4);
                if (n < 5 || n > 40 || at + 4 + n > b.size()) { return false; }
                for (const char* t : kTypes) { if (std::strlen(t) == n && !std::memcmp(t, &b[at + 4], n)) { return true; } }
                return false;
            }
            void resync() { while (p < b.size() && !blockHere(p)) { ++p; } }
        };
        struct Block {
            std::string type, name;
            int extra = -1, ctrl = -1, next = -1, data = -1, skin = -1, target = -1, root = -1;
            std::uint16_t flags = 0;
            Xform x;
            std::vector<int> props, kids, bones;
            std::string text;                            // string extra data, a source texture's file
            std::vector<std::pair<float, std::string>> notes;
            int baseTex = -1;
            float diffuse[3] = { 1, 1, 1 };
            std::uint8_t threshold = 0;
            std::vector<Vec3> pos, nrm;
            std::vector<float> uv;
            std::vector<std::uint16_t> tris;
            std::vector<Part::Bone> bind;
            Xform skinX;
            Track track;
        };

        void readXform33(Reader& r, float m[3][3]) { for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) { m[i][j] = r.f(); } } }
        void readKeys(Reader& r, std::vector<Track::Key>& out, unsigned& type, bool vec) {
            const std::uint32_t n = r.u32();
            if (!n || n > 1000000) { r.bad |= n != 0; return; }
            type = r.u32();
            out.reserve(n);
            for (std::uint32_t i = 0; i < n && !r.bad; ++i) {
                Track::Key k{};
                k.t = r.f();
                auto val = [&] { Vec3 v; if (vec) { v = r.v3(); } else { v.x = r.f(); } return v; };
                k.v = val();
                if (type == 2) { k.fwd = val(); k.bwd = val(); } else if (type == 3) { r.skip(12); }
                out.push_back(k);
            }
        }

        bool readBlocks(const Bytes& file, std::vector<Block>& out, std::string& error) {
            Reader r{ file };
            while (r.p < file.size() && r.p < 128 && file[r.p] != '\n') { ++r.p; }
            ++r.p;
            const std::uint32_t version = r.u32(), count = r.u32();
            if (r.bad || version != 0x04000002u || count > 200000) { error = "not a NIF 4.0.0.2 file"; return false; }
            out.resize(count);
            for (std::uint32_t i = 0; i < count; ++i) {
                Block& k = out[i];
                if (!r.blockHere(r.p)) { r.resync(); }
                if (r.p >= file.size()) { error = "the file ends at block " + std::to_string(i); return false; }
                k.type = r.str();
                const std::string& t = k.type;
                auto refs = [&](std::vector<int>& v) { const std::uint32_t n = r.u32(); if (n > 100000) { r.bad = true; return; }
                                                       for (std::uint32_t j = 0; j < n && !r.bad; ++j) { v.push_back((int)r.u32()); } };
                auto net = [&] { k.name = lower(r.str()); k.extra = (int)r.u32(); k.ctrl = (int)r.u32(); };
                auto av = [&] {
                    net();
                    k.flags = r.u16(); k.x.t = r.v3(); readXform33(r, k.x.r); k.x.s = r.f();
                    r.skip(12);
                    refs(k.props);
                    if (r.u32()) { r.skip(4 + 12 + 36 + 12); }
                };
                auto ctrl = [&] { k.next = (int)r.u32(); k.flags = r.u16(); r.skip(16); k.target = (int)r.u32(); };
                bool known = true;
                if (t == "NiNode" || t == "NiBSAnimationNode" || t == "NiBSParticleNode" || t == "NiBillboardNode" || t == "RootCollisionNode"
                    || t == "AvoidNode" || t == "NiCollisionSwitch") {
                    av(); refs(k.kids); std::vector<int> fx; refs(fx);
                } else if (t == "NiSwitchNode") {
                    av(); refs(k.kids); std::vector<int> fx; refs(fx); r.skip(4);
                } else if (t == "NiTriShape" || t == "NiTriStrips") {
                    av(); k.data = (int)r.u32(); k.skin = (int)r.u32();
                } else if (t == "NiTriShapeData" || t == "NiTriStripsData") {
                    const std::uint16_t n = r.u16();
                    if (r.u32()) { for (unsigned v = 0; v < n && !r.bad; ++v) { k.pos.push_back(r.v3()); } }
                    if (r.u32()) { for (unsigned v = 0; v < n && !r.bad; ++v) { k.nrm.push_back(r.v3()); } }
                    r.skip(16);
                    if (r.u32()) { r.skip(16ull * n); }
                    const std::uint16_t sets = r.u16();
                    if (r.u32()) {
                        for (unsigned s = 0; s < sets && !r.bad; ++s) {
                            for (unsigned v = 0; v < n && !r.bad; ++v) { const float a = r.f(), b = r.f(); if (!s) { k.uv.push_back(a); k.uv.push_back(b); } }
                        }
                    }
                    k.pos.resize(n); k.nrm.resize(n, { 0, 0, 1 }); k.uv.resize(2ull * n);
                    const std::uint16_t nt = r.u16();
                    if (t == "NiTriShapeData") {
                        const std::uint32_t np = r.u32();
                        for (std::uint32_t v = 0; v < np && !r.bad; ++v) { k.tris.push_back(r.u16()); }
                        const std::uint16_t groups = r.u16();
                        for (unsigned g = 0; g < groups && !r.bad; ++g) { r.skip(2ull * r.u16()); }
                    } else {
                        const std::uint16_t ns = r.u16();
                        std::vector<std::uint16_t> len;
                        for (unsigned s = 0; s < ns && !r.bad; ++s) { len.push_back(r.u16()); }
                        for (std::uint16_t l : len) {
                            std::vector<std::uint16_t> s;
                            for (unsigned v = 0; v < l && !r.bad; ++v) { s.push_back(r.u16()); }
                            for (std::size_t v = 2; v < s.size(); ++v) {
                                if (s[v] == s[v - 1] || s[v] == s[v - 2] || s[v - 1] == s[v - 2]) { continue; }
                                k.tris.insert(k.tris.end(), { s[v - 2], s[v - 1 + (v & 1)], s[v - (v & 1)] });
                            }
                        }
                    }
                    (void)nt;
                } else if (t == "NiTexturingProperty") {
                    net(); r.skip(2 + 4);
                    const std::uint32_t n = r.u32();
                    for (std::uint32_t s = 0; s < n && s < 32 && !r.bad; ++s) {
                        if (!r.u32()) { continue; }
                        const int src = (int)r.u32();
                        if (s == 0) { k.baseTex = src; }
                        r.skip(12 + 4 + 2);
                        if (s == 5) { r.skip(24); }
                    }
                } else if (t == "NiSourceTexture") {
                    net();
                    if (r.get<std::uint8_t>()) { k.text = r.str(); } else { r.skip(1); r.skip(4); }
                    r.skip(13);
                } else if (t == "NiMaterialProperty") {
                    net(); r.skip(2 + 12);
                    for (float& c : k.diffuse) { c = r.f(); }
                    r.skip(12 + 12 + 8);
                } else if (t == "NiAlphaProperty") {
                    net(); k.flags = r.u16(); k.threshold = r.get<std::uint8_t>();
                } else if (t == "NiZBufferProperty" || t == "NiWireframeProperty" || t == "NiShadeProperty" || t == "NiDitherProperty" || t == "NiSpecularProperty") {
                    net(); r.skip(2);
                } else if (t == "NiVertexColorProperty") {
                    net(); r.skip(2 + 8);
                } else if (t == "NiStringExtraData") {
                    k.extra = (int)r.u32(); r.skip(4); k.text = lower(r.str());
                } else if (t == "NiTextKeyExtraData") {
                    k.extra = (int)r.u32(); r.skip(4);
                    const std::uint32_t n = r.u32();
                    for (std::uint32_t j = 0; j < n && !r.bad; ++j) {
                        const float at = r.f();
                        const std::string s = lower(r.str());
                        for (std::size_t p = 0; p < s.size();) {   // one key may hold several lines
                            std::size_t e = s.find_first_of("\r\n", p);
                            if (e == std::string::npos) { e = s.size(); }
                            if (e > p) { k.notes.push_back({ at, s.substr(p, e - p) }); }
                            p = e + 1;
                        }
                    }
                } else if (t == "NiExtraData" || t == "NiVertWeightsExtraData") {
                    k.extra = (int)r.u32(); r.skip(r.u32());
                } else if (t == "NiKeyframeController") {
                    ctrl(); k.data = (int)r.u32();
                } else if (t == "NiKeyframeData") {
                    const std::uint32_t n = r.u32();
                    if (n) {
                        const std::uint32_t kind = r.u32();
                        if (kind == 4) {
                            r.skip(4);
                            for (int a = 0; a < 3; ++a) { readKeys(r, k.track.euler[a], k.track.eulerType[a], false); }
                        } else {
                            for (std::uint32_t j = 0; j < n && !r.bad; ++j) {
                                Track::Rot q;
                                q.t = r.f(); q.q.w = r.f(); q.q.x = r.f(); q.q.y = r.f(); q.q.z = r.f();
                                if (kind == 3) { r.skip(12); }
                                k.track.rot.push_back(q);
                            }
                        }
                    }
                    readKeys(r, k.track.pos, k.track.posType, true);
                    readKeys(r, k.track.scale, k.track.scaleType, false);
                } else if (t == "NiSkinInstance") {
                    k.data = (int)r.u32(); k.root = (int)r.u32(); refs(k.bones);
                } else if (t == "NiSkinData") {
                    readXform33(r, k.skinX.r); k.skinX.t = r.v3(); k.skinX.s = r.f();
                    const std::uint32_t n = r.u32();
                    r.skip(4);
                    for (std::uint32_t j = 0; j < n && j < 1024 && !r.bad; ++j) {
                        Part::Bone bone;
                        bone.node = -1;
                        readXform33(r, bone.bind.r); bone.bind.t = r.v3(); bone.bind.s = r.f();
                        r.skip(16);
                        const std::uint16_t nv = r.u16();
                        for (unsigned v = 0; v < nv && !r.bad; ++v) { const std::uint16_t at = r.u16(); bone.weights.push_back({ at, r.f() }); }
                        k.bind.push_back(std::move(bone));
                    }
                } else if (t == "NiSequenceStreamHelper") {
                    net();
                } else { known = false; }
                if (r.bad) { error = "block " + std::to_string(i) + " (" + t + ") runs past the end"; return false; }
                if (!known || (i + 1 < count && !r.blockHere(r.p))) { r.resync(); }
            }
            return true;
        }

        std::string texturePath(const std::string& name) {
            std::string s = lower(name);
            if (s.rfind("textures\\", 0) != 0) { s = "textures\\" + s; }
            return s;
        }
    }

    bool parseMesh(const Bytes& file, Model& out, std::string& error) {
        std::vector<Block> b;
        if (!readBlocks(file, b, error)) { return false; }
        const int n = (int)b.size();
        auto at = [&](int i) -> const Block* { return i >= 0 && i < n ? &b[(std::size_t)i] : nullptr; };
        std::vector<int> nodeOf(b.size(), -1);
        struct State { int tex = -1, mat = -1, alpha = -1; };
        struct Todo { int block, parent; State st; bool hidden; };
        std::vector<Todo> todo{ { 0, -1, {}, false } }, shapes;
        std::vector<char> seen(b.size(), 0);
        while (!todo.empty()) {
            Todo q = todo.back();
            todo.pop_back();
            const Block* k = at(q.block);
            if (!k || seen[(std::size_t)q.block]) { continue; }
            const bool shape = k->type == "NiTriShape" || k->type == "NiTriStrips";
            if (!shape && k->kids.empty() && k->type.find("Node") == std::string::npos && k->type != "NiCollisionSwitch") { continue; }
            seen[(std::size_t)q.block] = 1;
            for (int p : k->props) {   // properties pass down the tree
                const Block* pr = at(p);
                if (!pr) { continue; }
                if (pr->type == "NiTexturingProperty") { q.st.tex = p; }
                else if (pr->type == "NiMaterialProperty") { q.st.mat = p; }
                else if (pr->type == "NiAlphaProperty") { q.st.alpha = p; }
            }
            // Not for the eye: collision, the shadow box, particles, anything the artist left hidden.
            q.hidden = q.hidden || (k->flags & 1u) || k->type == "RootCollisionNode" || k->type == "AvoidNode" || k->type == "NiBSParticleNode"
                    || k->name.find("shadow") != std::string::npos || k->name == "bounding box";
            Node node;
            node.name = k->name; node.parent = q.parent; node.local = k->x; node.hidden = q.hidden;
            const int id = (int)out.nodes.size();
            nodeOf[(std::size_t)q.block] = id;
            out.nodes.push_back(node);
            if (shape) { q.parent = id; if (!q.hidden) { shapes.push_back(q); } }
            else { for (auto it = k->kids.rbegin(); it != k->kids.rend(); ++it) { todo.push_back({ *it, id, q.st, q.hidden }); } }
            for (int c = k->ctrl, guard = 0; at(c) && guard < 16; c = at(c)->next, ++guard) {
                if (at(c)->type == "NiKeyframeController" && at(at(c)->data)) { out.own.tracks[k->name] = at(at(c)->data)->track; break; }
            }
            for (int e = k->extra, guard = 0; at(e) && guard < 64; e = at(e)->extra, ++guard) {
                if (!at(e)->notes.empty()) { out.own.notes = at(e)->notes; }
            }
        }
        for (const Todo& q : shapes) {
            const Block* k = at(q.block);
            const Block* d = at(k->data);
            if (!d || d->pos.empty() || d->tris.empty()) { continue; }
            Part p;
            p.node = q.parent; p.name = k->name;
            p.pos = d->pos; p.nrm = d->nrm; p.uv = d->uv; p.tris = d->tris;
            p.tris.resize(p.tris.size() / 3 * 3);
            for (std::uint16_t& v : p.tris) { if (v >= p.pos.size()) { v = 0; } }
            if (const Block* t = at(q.st.tex)) { if (const Block* s = at(t->baseTex)) { if (!s->text.empty()) { p.texture = texturePath(s->text); } } }
            if (const Block* m = at(q.st.mat)) { std::memcpy(p.diffuse, m->diffuse, sizeof(p.diffuse)); }
            if (const Block* a = at(q.st.alpha)) { if (a->flags & 0x200u) { p.alphaRef = a->threshold / 255.0f; } else if (a->flags & 1u) { p.alphaRef = 0.5f; } }
            if (const Block* s = at(k->skin)) {
                if (const Block* sd = at(s->data)) {
                    for (std::size_t j = 0; j < sd->bind.size() && j < s->bones.size(); ++j) {
                        Part::Bone bone = sd->bind[j];
                        bone.node = at(s->bones[j]) ? nodeOf[(std::size_t)s->bones[j]] : -1;
                        p.bones.push_back(std::move(bone));
                    }
                }
            }
            out.parts.push_back(std::move(p));
        }
        if (out.parts.empty()) { error = "no visible shapes"; return false; }
        return true;
    }

    bool wear(Model& body, int slot, const Model& piece) {
        static const char* const kBones[] = { "head", "head", "neck", "chest", "groin", "groin", "right hand", "left hand", "right wrist", "left wrist",
            "shield bone", "right forearm", "left forearm", "right upper arm", "left upper arm", "right foot", "left foot", "right ankle", "left ankle",
            "right knee", "left knee", "right upper leg", "left upper leg", "right clavicle", "left clavicle", "weapon bone", "tail" };
        if (slot < 0 || slot >= (int)std::size(kBones)) { return false; }
        const std::string bone = kBones[slot];
        auto find = [&](const std::string& name) {
            for (std::size_t i = 0; i < body.nodes.size(); ++i) { if (body.nodes[i].name == name) { return (int)i; } }
            return -1;
        };
        const int at = find(bone);
        if (at < 0) { return false; }
        auto ours = [&](const Part& p) { return p.name.rfind(bone, 0) == 0 || p.name.rfind("tri " + bone, 0) == 0; };
        bool any = false, skinned = false;
        for (const Part& p : piece.parts) { skinned |= !p.bones.empty(); any |= !p.bones.empty() && ours(p); }
        std::vector<Xform> rest;
        piece.pose({}, 0.0f, rest);
        Vec3 off;   // where the artist wants a rigid piece on its bone
        for (const Node& n : piece.nodes) { if (n.name == "boneoffset") { off = n.local.t; } }
        const bool mirror = bone.rfind("left", 0) == 0;   // rigid pieces are made for the right side
        for (Part p : piece.parts) {
            if (skinned && (p.bones.empty() || (any && !ours(p)))) { continue; }
            p.slot = slot;
            if (p.bones.empty()) {
                std::vector<Vec3> pos, nrm;
                piece.skin(p, rest, pos, nrm);
                for (Vec3& v : pos) { v.x += off.x; v.y += off.y; v.z += off.z; }
                if (mirror) { for (Vec3& v : pos) { v.x = -v.x; } for (Vec3& v : nrm) { v.x = -v.x; } }
                p.pos = std::move(pos); p.nrm = std::move(nrm);
                p.node = at;
            } else {
                for (Part::Bone& b : p.bones) {
                    const int to = b.node >= 0 ? find(piece.nodes[(std::size_t)b.node].name) : -1;
                    b.node = to >= 0 ? to : at;
                }
            }
            body.parts.push_back(std::move(p));
        }
        return true;
    }

    bool parseClip(const Bytes& file, Clip& out, std::string& error) {
        std::vector<Block> b;
        if (!readBlocks(file, b, error)) { return false; }
        const int n = (int)b.size();
        auto at = [&](int i) -> const Block* { return i >= 0 && i < n ? &b[(std::size_t)i] : nullptr; };
        const Block* root = at(0);
        if (!root || root->type != "NiSequenceStreamHelper") { error = "not an animation file"; return false; }
        // One controller per name, both chains in the same order; the text keys come first in the extra data.
        int e = root->extra, c = root->ctrl;
        for (int guard = 0; at(e) && guard < 100000; e = at(e)->extra, ++guard) {
            const Block* x = at(e);
            if (x->type == "NiTextKeyExtraData") { out.notes = x->notes; continue; }
            if (x->type != "NiStringExtraData" || !at(c)) { continue; }
            if (const Block* d = at(at(c)->data)) { out.tracks[x->text] = d->track; }
            c = at(c)->next;
        }
        if (out.tracks.empty()) { error = "no tracks"; return false; }
        return true;
    }
}
