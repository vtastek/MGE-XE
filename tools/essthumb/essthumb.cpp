// essthumb: Explorer thumbnails for Morrowind saves (.ess).
// A save starts with a TES3 record holding the screenshot the load menu shows: subrecord SCRS, 128x128, 4 bytes a
// pixel (B, G, R, 255), top row first. Explorer hands us the file as a stream, in its own helper process
// (dllhost), so nothing here runs inside Explorer itself. Registered per user (HKCU): no administrator rights.
#include <windows.h>
#include <shlwapi.h>
#include <shlobj.h>
#include <thumbcache.h>
#include <new>

// {7B0E4C52-5D0B-4C0B-9C39-3F6A5E1D8A41}
static const CLSID CLSID_EssThumb = { 0x7b0e4c52, 0x5d0b, 0x4c0b, { 0x9c, 0x39, 0x3f, 0x6a, 0x5e, 0x1d, 0x8a, 0x41 } };
static const wchar_t kClsid[]  = L"{7B0E4C52-5D0B-4C0B-9C39-3F6A5E1D8A41}";
static const wchar_t kClsKey[] = L"Software\\Classes\\CLSID\\{7B0E4C52-5D0B-4C0B-9C39-3F6A5E1D8A41}";
static const wchar_t kExtKey[] = L"Software\\Classes\\.ess\\ShellEx\\{E357FCCD-A995-4576-B01F-234630154E96}";   // IThumbnailProvider

static HMODULE g_module;
static long    g_refs;

static const UINT kSide = 128, kBytes = kSide * kSide * 4;

static bool readAll(IStream* s, void* p, ULONG n)
{
    ULONG got = 0;
    return SUCCEEDED(s->Read(p, n, &got)) && got == n;
}
static bool skip(IStream* s, ULONG n)
{
    LARGE_INTEGER d; d.QuadPart = n;
    return SUCCEEDED(s->Seek(d, STREAM_SEEK_CUR, nullptr));
}
// Walks the header record's subrecords to the screenshot. Every size is checked against the record's own.
static bool readShot(IStream* s, BYTE* out)
{
    LARGE_INTEGER zero = {};
    DWORD h[4];
    if (FAILED(s->Seek(zero, STREAM_SEEK_SET, nullptr)) || !readAll(s, h, 16) || memcmp(h, "TES3", 4) != 0) return false;
    for (ULONGLONG left = h[1]; left >= 8; ) {
        DWORD sub[2];
        if (!readAll(s, sub, 8)) return false;
        left -= 8;
        if (sub[1] > left) return false;
        if (memcmp(sub, "SCRS", 4) == 0) return sub[1] == kBytes && readAll(s, out, kBytes);
        if (!skip(s, sub[1])) return false;
        left -= sub[1];
    }
    return false;
}

class EssThumb : public IInitializeWithStream, public IThumbnailProvider {
    long     refs = 1;
    IStream* stream = nullptr;
    ~EssThumb() { if (stream) stream->Release(); InterlockedDecrement(&g_refs); }
public:
    EssThumb() { InterlockedIncrement(&g_refs); }
    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override
    {
        static const QITAB t[] = { QITABENT(EssThumb, IInitializeWithStream), QITABENT(EssThumb, IThumbnailProvider), { 0 } };
        return QISearch(this, t, riid, ppv);
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return InterlockedIncrement(&refs); }
    IFACEMETHODIMP_(ULONG) Release() override { const long r = InterlockedDecrement(&refs); if (!r) delete this; return r; }

    IFACEMETHODIMP Initialize(IStream* s, DWORD) override
    {
        if (stream) return HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED);
        return s->QueryInterface(IID_PPV_ARGS(&stream));
    }
    IFACEMETHODIMP GetThumbnail(UINT cx, HBITMAP* out, WTS_ALPHATYPE* alpha) override
    {
        if (!out || !alpha) return E_POINTER;
        *out = nullptr; *alpha = WTSAT_RGB;
        if (!stream || cx == 0) return E_UNEXPECTED;
        BYTE* px = new (std::nothrow) BYTE[kBytes];
        if (!px) return E_OUTOFMEMORY;
        HRESULT hr = E_FAIL;
        if (readShot(stream, px)) {
            // The game squeezes the whole screen into a square. The save does not say which shape the screen was,
            // so it is opened out to this monitor's own.
            int w = GetSystemMetrics(SM_CXSCREEN), h = GetSystemMetrics(SM_CYSCREEN);
            if (w <= 0 || h <= 0) { w = 4; h = 3; }
            const int tw = w >= h ? (int)cx : max(1, MulDiv(cx, w, h));
            const int th = w >= h ? max(1, MulDiv(cx, h, w)) : (int)cx;
            BITMAPINFO src = {}, dst = {};
            src.bmiHeader = { sizeof(BITMAPINFOHEADER), (LONG)kSide, -(LONG)kSide, 1, 32, BI_RGB };
            dst.bmiHeader = { sizeof(BITMAPINFOHEADER), tw, -th, 1, 32, BI_RGB };
            void* bits = nullptr;
            HDC dc = CreateCompatibleDC(nullptr);
            HBITMAP bmp = dc ? CreateDIBSection(dc, &dst, DIB_RGB_COLORS, &bits, nullptr, 0) : nullptr;
            if (bmp) {
                HGDIOBJ old = SelectObject(dc, bmp);
                SetStretchBltMode(dc, HALFTONE);
                SetBrushOrgEx(dc, 0, 0, nullptr);
                const int ok = StretchDIBits(dc, 0, 0, tw, th, 0, 0, kSide, kSide, px, &src, DIB_RGB_COLORS, SRCCOPY);
                GdiFlush();
                SelectObject(dc, old);
                if (ok && ok != (int)GDI_ERROR) { *out = bmp; hr = S_OK; } else DeleteObject(bmp);
            }
            if (dc) DeleteDC(dc);
        }
        delete[] px;
        return hr;
    }
};

class Factory : public IClassFactory {   // one static instance
public:
    IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) override
    {
        static const QITAB t[] = { QITABENT(Factory, IClassFactory), { 0 } };
        return QISearch(this, t, riid, ppv);
    }
    IFACEMETHODIMP_(ULONG) AddRef() override { return 2; }
    IFACEMETHODIMP_(ULONG) Release() override { return 1; }
    IFACEMETHODIMP CreateInstance(IUnknown* outer, REFIID riid, void** ppv) override
    {
        *ppv = nullptr;
        if (outer) return CLASS_E_NOAGGREGATION;
        EssThumb* t = new (std::nothrow) EssThumb;
        if (!t) return E_OUTOFMEMORY;
        const HRESULT hr = t->QueryInterface(riid, ppv);
        t->Release();
        return hr;
    }
    IFACEMETHODIMP LockServer(BOOL lock) override
    {
        if (lock) InterlockedIncrement(&g_refs); else InterlockedDecrement(&g_refs);
        return S_OK;
    }
};
static Factory g_factory;

BOOL APIENTRY DllMain(HMODULE m, DWORD reason, void*)
{
    if (reason == DLL_PROCESS_ATTACH) { g_module = m; DisableThreadLibraryCalls(m); }
    return TRUE;
}
STDAPI DllCanUnloadNow() { return g_refs == 0 ? S_OK : S_FALSE; }
STDAPI DllGetClassObject(REFCLSID clsid, REFIID riid, void** ppv)
{
    if (!IsEqualCLSID(clsid, CLSID_EssThumb)) { *ppv = nullptr; return CLASS_E_CLASSNOTAVAILABLE; }
    return g_factory.QueryInterface(riid, ppv);
}

static LSTATUS put(const wchar_t* key, const wchar_t* name, const wchar_t* value)
{
    return RegSetKeyValueW(HKEY_CURRENT_USER, key, name, REG_SZ, value, (DWORD)(wcslen(value) + 1) * sizeof(wchar_t));
}
STDAPI DllRegisterServer()
{
    wchar_t path[MAX_PATH], inproc[200];
    const DWORD n = GetModuleFileNameW(g_module, path, MAX_PATH);
    if (n == 0 || n == MAX_PATH) return E_FAIL;
    wsprintfW(inproc, L"%s\\InprocServer32", kClsKey);
    LSTATUS e = put(kClsKey, nullptr, L"Morrowind save thumbnails");
    if (!e) e = put(inproc, nullptr, path);
    if (!e) e = put(inproc, L"ThreadingModel", L"Apartment");
    if (!e) e = put(kExtKey, nullptr, kClsid);
    SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
    return HRESULT_FROM_WIN32(e);
}
STDAPI DllUnregisterServer()
{
    // Only our own keys; the .ess entry only while it still points at us.
    wchar_t cur[64] = {}; DWORD cb = sizeof(cur);
    if (RegGetValueW(HKEY_CURRENT_USER, kExtKey, nullptr, RRF_RT_REG_SZ, nullptr, cur, &cb) == ERROR_SUCCESS && !lstrcmpiW(cur, kClsid))
        RegDeleteKeyW(HKEY_CURRENT_USER, kExtKey);
    RegDeleteTreeW(HKEY_CURRENT_USER, kClsKey);
    SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, nullptr, nullptr);
    return S_OK;
}
