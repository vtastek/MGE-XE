// test.exe <essthumb.dll> <size> <out.bmp> <file>: asks the DLL for a thumbnail the way Explorer does, without registering it
#include <windows.h>
#include <shlwapi.h>
#include <thumbcache.h>
#include <stdio.h>
int wmain(int c, wchar_t** v)
{
    if (c < 5) return 2;
    CoInitialize(nullptr);
    HMODULE m = LoadLibraryW(v[1]);
    auto get = (HRESULT(__stdcall*)(REFCLSID, REFIID, void**))GetProcAddress(m, "DllGetClassObject");
    CLSID id; CLSIDFromString(L"{7B0E4C52-5D0B-4C0B-9C39-3F6A5E1D8A41}", &id);
    IClassFactory* f = nullptr; IInitializeWithStream* i = nullptr; IThumbnailProvider* t = nullptr; IStream* s = nullptr;
    if (!get || FAILED(get(id, IID_PPV_ARGS(&f))) || FAILED(f->CreateInstance(nullptr, IID_PPV_ARGS(&i)))) { puts("no object"); return 1; }
    if (FAILED(SHCreateStreamOnFileEx(v[4], STGM_READ | STGM_SHARE_DENY_NONE, 0, FALSE, nullptr, &s))) { puts("no file"); return 1; }
    i->Initialize(s, STGM_READ); i->QueryInterface(IID_PPV_ARGS(&t));
    HBITMAP b = nullptr; WTS_ALPHATYPE a; const HRESULT hr = t->GetThumbnail(_wtoi(v[2]), &b, &a);
    printf("GetThumbnail %08lx", hr);
    if (b) {
        DIBSECTION d; GetObject(b, sizeof(d), &d);
        printf(" %ldx%ld", d.dsBm.bmWidth, d.dsBm.bmHeight);
        BITMAPINFOHEADER h = { sizeof(h), d.dsBm.bmWidth, -d.dsBm.bmHeight, 1, 32, BI_RGB };
        BITMAPFILEHEADER fh = { 0x4d42, 0, 0, 0, sizeof(fh) + sizeof(h) };
        FILE* o = _wfopen(v[3], L"wb"); fwrite(&fh, sizeof(fh), 1, o); fwrite(&h, sizeof(h), 1, o);
        fwrite(d.dsBm.bmBits, d.dsBm.bmWidthBytes, d.dsBm.bmHeight, o); fclose(o); DeleteObject(b);
    }
    t->Release(); i->Release(); s->Release(); f->Release();
    auto can = (HRESULT(__stdcall*)())GetProcAddress(m, "DllCanUnloadNow");
    printf(" unload=%s\n", can() == S_OK ? "ok" : "LEAK");
    return FAILED(hr);
}
