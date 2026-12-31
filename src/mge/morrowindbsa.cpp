
#include "../support/xespaths.h"
#include "morrowindbsa.h"
#include "proxydx/d3d8header.h"
#include "proxydx/devicelock.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include <memory>



namespace BSA {

using std::unordered_map;

struct CacheEntry {
    HANDLE file;
    DWORD position;
    DWORD size;
};

struct BSAHash3 {
    union {
        struct {
            DWORD value1, value2;
        };
        __int64 LValue;
    };
};

struct EntryData {
    std::unique_ptr<char[]> data;
    unsigned int size;

    bool valid() const { return bool(data); }
};

// Note: loadedTextures would ideally store weakRefs, but COM doesn't support those.
static unordered_map<__int64, CacheEntry> cacheMap;
static unordered_map<__int64, IDirect3DTexture9*> loadedTextures;



// hashString - TES3 BSA Hash function
static BSAHash3 hashString(const char* str) {
    BSAHash3 result;

    unsigned int len = (unsigned int)strlen(str);

    // Use GhostWheel's code to hash the string
    unsigned int l = len >> 1;
    unsigned int sum, off, temp, i, n;

    for (sum = off = i = 0; i < l; i++) {
        sum ^= ((unsigned int)(str[i])) << (off & 0x1F);
        off += 8;
    }
    result.value1 = sum;

    for (sum = off = 0; i < len; i++) {
        temp = ((unsigned int)(str[i])) << (off & 0x1F);
        sum ^= temp;
        n = temp & 0x1F;
        sum = (sum << (32-n)) | (sum >> n);  // binary rotate right
        off += 8;
    }
    result.value2 = sum;
    return result;
}

// open - Read and store a BSA's index
static void open(const char* path) {
    HANDLE bsa = CreateFile(path, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    if (bsa == INVALID_HANDLE_VALUE) {
        return;
    }

    DWORD hashOffset, numFiles, bytesRead, unused;
    ReadFile(bsa, &hashOffset, 4, &bytesRead, 0);
    if (bytesRead != 4 || hashOffset != 0x100) {
        CloseHandle(bsa);
        return;
    }

    ReadFile(bsa, &hashOffset, 4, &unused, 0);
    ReadFile(bsa, &numFiles, 4, &unused, 0);
    for (DWORD i = 0; i < numFiles; i++) {
        CacheEntry entry;
        __int64 hash;

        entry.file = bsa;
        SetFilePointer(bsa, 12 + i*8, 0, FILE_BEGIN);
        ReadFile(bsa, &entry.size, 4, &unused, 0);
        ReadFile(bsa, &entry.position, 4, &unused, 0);
        entry.position += 12 + hashOffset + numFiles*8;

        SetFilePointer(bsa, 12 + hashOffset + i*8, 0, FILE_BEGIN);
        ReadFile(bsa, &hash, 8, &unused, 0);
        cacheMap[hash] = entry;
    }
}

// init - Scan and index all BSA files
void init() {
    char path[MAX_PATH];
    WIN32_FIND_DATA data;

    HANDLE h = FindFirstFile("Data Files\\*.bsa", &data);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }

    do {
        std::snprintf(path, sizeof(path), "Data Files\\%s", data.cFileName);
        open(path);
    } while (FindNextFile(h, &data));

    FindClose(h);
}

// readAt - Read `size` bytes at `position` of an archive. POSITIONAL: the offset rides the OVERLAPPED,
// so no seek pointer is shared between callers and concurrent reads of one archive handle are safe
// (on a synchronous handle the call still completes before returning). The old SetFilePointer +
// ReadFile pair raced on the handle's file position, which is why every caller had to hold
// RenderProcess's g_texResidencyMx around a read (tasks/forge-crossing-frame.md P1).
static bool readAt(HANDLE file, DWORD position, void* dst, DWORD size) {
    OVERLAPPED ov = {};
    ov.Offset = position;
    DWORD bytesRead = 0;
    return ReadFile(file, dst, size, &bytesRead, &ov) && bytesRead == size;
}

// loadFile - Read a single file into memory, identified by hash only
static EntryData BSALoadFile(BSAHash3 hash) {
    auto it = cacheMap.find(hash.LValue);
    if (it == cacheMap.end()) {
        return EntryData();
    }

    const CacheEntry& entry = it->second;
    auto buf = std::make_unique<char[]>(entry.size);
    if (readAt(entry.file, entry.position, buf.get(), entry.size)) {
        return EntryData { std::move(buf), entry.size };
    } else {
        return EntryData();
    }
}

// BSALoadFileMalloc - The same read, straight into a malloc'd buffer the caller frees: the raw-bytes
// loaders used to read into BSALoadFile's buffer and then copy all of it again (a 21 MB 4K map: a
// second 21 MB allocation and copy per read).
static bool BSALoadFileMalloc(BSAHash3 hash, void** outData, unsigned* outSize) {
    auto it = cacheMap.find(hash.LValue);
    if (it == cacheMap.end()) {
        return false;
    }
    const CacheEntry& entry = it->second;
    void* buf = std::malloc(entry.size);
    if (!buf) {
        return false;
    }
    if (!readAt(entry.file, entry.position, buf, entry.size)) {
        std::free(buf);
        return false;
    }
    *outData = buf;
    *outSize = entry.size;
    return true;
}

// loadTextureExact - Attempt to load a texture from a prioritized list of sources.
static IDirect3DTexture9* loadTextureExact(IDirect3DDevice9* dev, const char* filename) {
    char pathbuf[MAX_PATH];
    BSAHash3 hash = hashString(filename);
    IDirect3DTexture9* tex = nullptr;

    // First check if the texture is already loaded
    auto it = loadedTextures.find(hash.LValue);
    if (it != loadedTextures.end()) {
        it->second->AddRef();
        return it->second;
    }

    // Next check the distant land folder
    std::snprintf(pathbuf, sizeof(pathbuf), XES_DL "\\statics\\%s", filename);
    if (GetFileAttributes(pathbuf) != INVALID_FILE_ATTRIBUTES) {
        HRESULT hr = D3DXCreateTextureFromFileEx(dev, pathbuf, D3DX_FROM_FILE, D3DX_FROM_FILE, D3DX_FROM_FILE, 0, D3DFMT_UNKNOWN,
                     D3DPOOL_DEFAULT, D3DX_FILTER_NONE, D3DX_FILTER_NONE, 0, 0, 0, &tex);

        if (hr == D3D_OK) {
            loadedTextures[hash.LValue] = tex;
            return tex;
        }
    }

    // Then check the normal folder
    std::snprintf(pathbuf, sizeof(pathbuf), "Data Files\\%s", filename);
    if (GetFileAttributes(pathbuf) != INVALID_FILE_ATTRIBUTES) {
        HRESULT hr = D3DXCreateTextureFromFileEx(dev, pathbuf, D3DX_FROM_FILE, D3DX_FROM_FILE, D3DX_FROM_FILE, 0, D3DFMT_UNKNOWN,
                     D3DPOOL_DEFAULT, D3DX_FILTER_NONE, D3DX_FILTER_NONE, 0, 0, 0, &tex);

        if (hr == D3D_OK) {
            loadedTextures[hash.LValue] = tex;
            return tex;
        }
    }

    // Finally check the BSAs
    EntryData ed = BSALoadFile(hash);
    if (ed.valid()) {
        D3DXCreateTextureFromFileInMemoryEx(dev, ed.data.get(), ed.size, D3DX_FROM_FILE, D3DX_FROM_FILE, D3DX_FROM_FILE,
                                            0, D3DFMT_UNKNOWN, g_spikeForceDefaultPool ? D3DPOOL_DEFAULT : D3DPOOL_MANAGED, D3DX_DEFAULT, D3DX_DEFAULT, 0, 0, 0, &tex);

        // Cache even if the texture load failed
        loadedTextures[hash.LValue] = tex;
        return tex;
    }

    // File not found
    return nullptr;
}

// loadTexture -  Attempt to load a texture from a prioritized list of sources, with extension substitution.
IDirect3DTexture9* loadTexture(IDirect3DDevice9* dev, const char* filename) {
    char pathbuf[MAX_PATH];

    // Prefer loading file with DDS extension first
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    std::strcpy(pathbuf + strlen(pathbuf) - 3, "dds");

    IDirect3DTexture9* tex = loadTextureExact(dev, pathbuf);
    if (tex) {
        return tex;
    }

    // Load file with original extension
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    return loadTextureExact(dev, pathbuf);
}

// readWholeFileMalloc - Read an open file fully into a malloc'd buffer (caller frees).
static bool readWholeFileMalloc(HANDLE h, void** outData, unsigned* outSize) {
    DWORD sz = GetFileSize(h, nullptr);
    if (sz == INVALID_FILE_SIZE || sz == 0) {
        return false;
    }
    void* buf = std::malloc(sz);
    if (!buf) {
        return false;
    }
    DWORD bytesRead = 0;
    SetFilePointer(h, 0, nullptr, FILE_BEGIN);
    if (!ReadFile(h, buf, sz, &bytesRead, nullptr) || bytesRead != sz) {
        std::free(buf);
        return false;
    }
    *outData = buf;
    *outSize = sz;
    return true;
}

// A material map (textures\\<name>_paramh.dds) that no mod ships may have been made from what is installed: XES_PBR.
static bool madeMapPath(const char* filename, char (&pathbuf)[MAX_PATH]) {
    static const bool s_any = GetFileAttributes("Data Files\\Textures\\" XES_PBR) != INVALID_FILE_ATTRIBUTES;   // most lookups are misses
    static const char kEnd[] = "_paramh.dds";
    const size_t len = strlen(filename);
    if (!s_any || len < sizeof(kEnd) + 8 || _stricmp(filename + len - (sizeof(kEnd) - 1), kEnd) != 0 || _strnicmp(filename, "textures\\", 9) != 0) { return false; }
    std::snprintf(pathbuf, sizeof(pathbuf), "Data Files\\Textures\\" XES_PBR "\\%s", filename + 9);
    return true;
}

// loadFileBytesExact - Resolve a path to raw bytes via the same source priority as
// loadTextureExact (distantland_xes\statics -> loose Data Files -> BSA). No D3D9 texture.
// skipDistantStatics: the distantland_xes\statics folder holds MGE-generated DOWNSCALED LOD
// copies for distant statics. The Forge NEAR-geometry path must NOT pick those up (it would
// sample a low-res LOD for near objects — visible blur); pass true to match the engine's near
// renderer (loose Data Files -> BSA only). Distant-land callers leave it false.
static bool loadFileBytesExact(const char* filename, void** outData, unsigned* outSize,
                               bool skipDistantStatics = false) {
    char pathbuf[MAX_PATH];
    HANDLE h = INVALID_HANDLE_VALUE;

    // Distant land folder (downscaled LOD copies — skipped for the near path)
    if (!skipDistantStatics) {
        std::snprintf(pathbuf, sizeof(pathbuf), XES_DL "\\statics\\%s", filename);
        h = CreateFile(pathbuf, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
        if (h != INVALID_HANDLE_VALUE) {
            bool ok = readWholeFileMalloc(h, outData, outSize);
            CloseHandle(h);
            if (ok) { return true; }
        }
    }

    // Loose Data Files folder
    std::snprintf(pathbuf, sizeof(pathbuf), "Data Files\\%s", filename);
    h = CreateFile(pathbuf, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    if (h != INVALID_HANDLE_VALUE) {
        bool ok = readWholeFileMalloc(h, outData, outSize);
        CloseHandle(h);
        if (ok) { return true; }
    }

    // BSAs
    if (BSALoadFileMalloc(hashString(filename), outData, outSize)) { return true; }

    if (!madeMapPath(filename, pathbuf)) { return false; }
    h = CreateFile(pathbuf, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
    if (h == INVALID_HANDLE_VALUE) { return false; }
    const bool ok = readWholeFileMalloc(h, outData, outSize);
    CloseHandle(h);
    return ok;
}

// loadFileBytes - Public raw-bytes loader, mirrors loadTexture's prefix + .dds substitution.
// skipDistantStatics: pass true for near-geometry texturing (the Forge host) so the
// distantland_xes\statics downscaled-LOD copies are NOT preferred over the full-res loose/BSA
// source — see loadFileBytesExact.
static bool loadFileBytesNamed(const char* filename, void** outData, unsigned* outSize, bool skipDistantStatics) {
    char pathbuf[MAX_PATH];

    // Prefer the .dds extension first (matches loadTexture).
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    size_t len = strlen(pathbuf);
    if (len >= 3) {
        std::strcpy(pathbuf + len - 3, "dds");
        if (loadFileBytesExact(pathbuf, outData, outSize, skipDistantStatics)) {
            return true;
        }
    }

    // Original extension
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    return loadFileBytesExact(pathbuf, outData, outSize, skipDistantStatics);
}

// existsExact - loadFileBytesExact's source order, by attribute and BSA index only.
static bool existsExact(const char* filename, bool skipDistantStatics) {
    char pathbuf[MAX_PATH];
    if (!skipDistantStatics) {
        std::snprintf(pathbuf, sizeof(pathbuf), XES_DL "\\statics\\%s", filename);
        if (GetFileAttributes(pathbuf) != INVALID_FILE_ATTRIBUTES) { return true; }
    }
    std::snprintf(pathbuf, sizeof(pathbuf), "Data Files\\%s", filename);
    if (GetFileAttributes(pathbuf) != INVALID_FILE_ATTRIBUTES) { return true; }
    if (cacheMap.find(hashString(filename).LValue) != cacheMap.end()) { return true; }
    return madeMapPath(filename, pathbuf) && GetFileAttributes(pathbuf) != INVALID_FILE_ATTRIBUTES;
}

static bool fileExistsNamed(const char* filename, bool skipDistantStatics) {
    char pathbuf[MAX_PATH];
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    size_t len = strlen(pathbuf);
    if (len >= 3) {
        std::strcpy(pathbuf + len - 3, "dds");
        if (existsExact(pathbuf, skipDistantStatics)) { return true; }
    }
    std::snprintf(pathbuf, sizeof(pathbuf), "textures\\%s", filename);
    return existsExact(pathbuf, skipDistantStatics);
}

static bool loadDistantLodBytesNamed(const char* filename, void** outData, unsigned* outSize) {
    char pathbuf[MAX_PATH];
    for (int pass = 0; pass < 2; ++pass) {
        std::snprintf(pathbuf, sizeof(pathbuf), XES_DL "\\statics\\textures\\%s", filename);
        size_t len = strlen(pathbuf);
        if (pass == 0) {
            if (len < 3) { continue; }
            std::strcpy(pathbuf + len - 3, "dds");
        }
        HANDLE h = CreateFile(pathbuf, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);
        if (h != INVALID_HANDLE_VALUE) {
            bool ok = readWholeFileMalloc(h, outData, outSize);
            CloseHandle(h);
            if (ok) { return true; }
        }
    }
    return false;
}

// MW's OWN FALLBACK: a texture path the data does not have resolves to its bare file name in textures\.
// towershield_glass.nif names "armor\texture\tx_a_glass_towershield.dds", which exists only as
// textures\TX_A_Glass_towershield.dds: MW drew the shield, the Forge near path took the path literally
// and drew it white. Every name-keyed read (first sight, the full stream, the LOD stand-in) goes through
// these three, so they all resolve alike.
static const char* bareName(const char* filename) {
    const char* s = std::strrchr(filename, '\\');
    return (s && s[1]) ? s + 1 : nullptr;
}

bool loadFileBytes(const char* filename, void** outData, unsigned* outSize, bool skipDistantStatics) {
    if (loadFileBytesNamed(filename, outData, outSize, skipDistantStatics)) { return true; }
    const char* bare = bareName(filename);
    return bare && loadFileBytesNamed(bare, outData, outSize, skipDistantStatics);
}

bool fileExists(const char* filename, bool skipDistantStatics) {
    if (fileExistsNamed(filename, skipDistantStatics)) { return true; }
    const char* bare = bareName(filename);
    return bare && fileExistsNamed(bare, skipDistantStatics);
}

bool loadDistantLodBytes(const char* filename, void** outData, unsigned* outSize) {
    if (loadDistantLodBytesNamed(filename, outData, outSize)) { return true; }
    const char* bare = bareName(filename);
    return bare && loadDistantLodBytesNamed(bare, outData, outSize);
}

// clearTextureCache - Clear texture cache.
void clearTextureCache() {
    loadedTextures.clear();
}

// cacheStats - Returns number of textures cached, and approximate memory use in MB.
void cacheStats(int* total, int* memuse) {
    __int64 texMemUsage = 0;

    const auto& loadedTextures_const = loadedTextures;
    for (const auto& i : loadedTextures_const) {
        D3DSURFACE_DESC texdesc;
        i.second->GetLevelDesc(0, &texdesc);

        int bpp = 32;
        if (texdesc.Format == D3DFMT_DXT1) {
            bpp = 4;
        }
        if (texdesc.Format == D3DFMT_DXT3 || texdesc.Format == D3DFMT_DXT5) {
            bpp = 8;
        }

        texMemUsage += (texdesc.Width * texdesc.Height * bpp / 8) * 4 / 3;
    }

    *total = loadedTextures.size();
    *memuse = (int)(texMemUsage / 1048576.0);
}

}
