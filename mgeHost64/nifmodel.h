// A small reader for Morrowind's models: NIF 4.0.0.2 meshes with their node tree, .kf animations, and the files themselves
// (loose under Data Files, else the BSAs). For the loading screens (loadscreen.h), which must animate creatures while
// Morrowind is busy loading and so cannot ask it for anything. Reads only; keeps no file open between calls.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace NifModel {
    using Bytes = std::vector<std::uint8_t>;

    // Data Files: a loose file wins over the archives, as in the game. Paths as Morrowind writes them ("meshes\\r\\x.nif").
    class Files {
    public:
        explicit Files(const std::string& gameDir);
        bool read(std::string path, Bytes& out) const;
    private:
        struct Entry { unsigned archive; std::uint32_t size; std::uint64_t offset; };
        std::string m_data;
        std::vector<std::string> m_archives;
        std::unordered_map<std::string, Entry> m_index;
    };

    struct Vec3 { float x = 0, y = 0, z = 0; };
    struct Quat { float w = 1, x = 0, y = 0, z = 0; };
    struct Xform {   // column vectors: p' = r * p * s + t
        float r[3][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
        Vec3 t;
        float s = 1.0f;
        Vec3 point(const Vec3& p) const;
        Vec3 dir(const Vec3& p) const;   // rotation only
    };
    Xform mul(const Xform& a, const Xform& b);   // b first, then a

    struct Track {
        struct Rot { float t; Quat q; };
        struct Key { float t; Vec3 v, fwd, bwd; };   // scale and Euler keys use v.x
        std::vector<Rot> rot;
        std::vector<Key> euler[3], pos, scale;
        unsigned eulerType[3] = { 1, 1, 1 }, posType = 1, scaleType = 1;
        void apply(float time, Xform& local) const;  // a channel without keys leaves the node's own value
    };
    struct Clip {
        std::map<std::string, Track> tracks;                    // by node name, lower case
        std::vector<std::pair<float, std::string>> notes;       // text keys, lower case, one line each
        // "idle" -> its start and stop, the loop points where it has them. Without them (an attack: "chop min attack" ...) from the group's
        // first key to its last. False = no such group.
        bool group(const std::string& name, float& start, float& stop, bool& loops) const;
    };

    struct Node { std::string name; int parent = -1; Xform local; bool hidden = false; };
    struct Part {
        int node = -1;
        std::string name, texture;                               // "textures\\x.dds"-style path, may be empty
        float alphaRef = -1.0f;                                  // < 0 = no alpha test
        float diffuse[3] = { 1, 1, 1 };
        std::vector<Vec3> pos, nrm;
        std::vector<float> uv;                                   // 2 per vertex
        std::vector<std::uint16_t> tris;
        struct Bone { int node; Xform bind; std::vector<std::pair<std::uint16_t, float>> weights; };
        std::vector<Bone> bones;                                 // empty = rigid on `node`
        int slot = -1;                                           // a dressed person's: which body part (tes3.activeBodyPart)
    };
    struct Model {
        std::vector<Node> nodes;                                 // parents before children
        std::vector<Part> parts;
        Clip own;                                                // controllers inside the mesh file
        // The pose at `time`; `mix` > 0 blends it towards the pose at `time2` (a figure easing out of a held pose).
        void pose(const Clip& clip, float time, std::vector<Xform>& world, float time2 = 0.0f, float mix = 0.0f) const;
        // One part's vertices under a pose, in model space.
        void skin(const Part& part, const std::vector<Xform>& world, std::vector<Vec3>& pos, std::vector<Vec3>& nrm) const;
    };

    bool parseMesh(const Bytes& file, Model& out, std::string& error);
    bool parseClip(const Bytes& file, Clip& out, std::string& error);
    // People are a skeleton and some twenty meshes hung on it: head, hair, skin, clothes, armour. `slot` 0..26 as in
    // tes3.activeBodyPart. A mesh made for several places (skins, shirts) gives only the shapes named after this one.
    bool wear(Model& body, int slot, const Model& piece);
}
